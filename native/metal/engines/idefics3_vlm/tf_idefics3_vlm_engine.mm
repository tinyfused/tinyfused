// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Idefics3 VLM engine (granite-docling-258M class models), C ABI.
// Zero PyTorch / MLX / CoreML dependencies: Metal + MetalPerformanceShaders + Foundation.
//
// Pipeline:
//   1. Vision tower (SigLIP, 512x512 tiles -> 1024 patches, no CLS): runs the vit engine's
//      kernels (patch extraction, fused residual+bias+LayerNorm, GELU-tanh) and the shared
//      attention (tf_metal_attn.metal) with MPS FP16 GEMMs accumulating into an FP32
//      residual stream.
//   2. Connector: 4x4 pixel shuffle gather + bias-free projection -> FP32 image rows.
//   3. Text decoder prefill (Llama, GQA): image rows injected at <image> token positions,
//      MPS GEMMs, NeoX RoPE + KV-cache write, the shared attention over the cache, SwiGLU.
//   4. Zero-sync decode: every step is encoded without CPU reads (state lives on the GPU);
//      fused RMSNorm+GEMV in FP16, Q8_g32 or BF12 (2-plane + CSR escapes, honoring
//      TF_METAL_DISABLE_BF12=1), split-K GQA attention, on-GPU greedy / top-k / top-p sampler.
//   Command buffers are paced for a 60 Hz UI in interactive mode (one tile-layer or one
//   token per buffer, one buffer in flight).

#import "tf_metal_core.h"
#include "tf_metal_attn.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using tfmetal::TiledAttnParams;

constexpr int kMaxEos = 4;
constexpr int kAttnChunk = 128;
constexpr int kMaxGemvK = 1536;
constexpr float kSwigluScale = 0.125f;  // SwiGLU stored x1/8 in FP16 (|x| reaches 2.8e4)

// ---- Param structs (must match tf_idefics3_vlm.metal / tf_vit.metal / tf_metal_common.metal)
struct NormParams         { int M, D; float eps; };
struct PatchExtractParams {
    int B, H, W, P;
    int H_p, W_p, K_raw, K_pad;
    int H_in, W_in;
    float mean0, mean1, mean2;
    float inv_std0, inv_std1, inv_std2;
    int pad;  // tf_vit's patch-embedding padding; 0 here
};
struct EmbedAssembleParams { int B, S, N_p, D, has_cls, has_patch_bias, num_regs, has_pos_embed; };
struct ResLnParams        { int M, D; float eps; int bias_fused; };
struct BiasActParams      { int M, N; };
struct I3ShuffleParams    { int n_tiles, G, s, C; };
struct I3RowsParams       { int T, D, n_img, vocab; };
struct I3NormParams       { int M, D; float eps; };
struct I3RopeParams       { int T, pos0, H, KVH, max_pos, layer_off; };
struct I3ActParams        { int M, F; float out_scale; };
struct I3GemvParams       { int N, K, n_esc, pad; };
struct I3DecRopeParams    { int H, KVH, max_pos; };
struct I3DecAttnParams    { int H, KVH, max_pos, max_chunks; float scale; };
struct I3SampleParams     { int vocab, steps_cap; };
constexpr int kDoneNoToken = 2;  // matches I3_DONE_NO_TOKEN in the sampler

struct I3State {
    int pos, step, max_steps, done, cur_tok, max_pos, n_eos;
    int eos[kMaxEos];
    int do_sample, top_k;
    float temperature, top_p;
    uint32_t seed_lo, seed_hi;
    float rms_eps;
};

struct Config {
    int vis_dim = 768, vis_layers = 12, vis_heads = 12, vis_ffn = 3072;
    float vis_eps = 1e-6f;
    int image_size = 512, patch = 16, scale = 4;
    int dim = 576, layers = 30, heads = 9, kv_heads = 3, head_dim = 64, ffn = 1536, vocab = 100352;
    float rms_eps = 1e-5f, rope_theta = 0.0f;
    int max_pos = 8192, image_token_id = 100270, eos_id = 100257;
    int grid() const { return image_size / patch; }
    int n_patch() const { return grid() * grid(); }
    int img_seq() const { return (grid() / scale) * (grid() / scale); }
    int qkv_rows() const { return (heads + 2 * kv_heads) * head_dim; }
};

struct DecMat { NSUInteger f16 = 0, q8 = 0, s8 = 0; int N = 0, K = 0, bf12 = -1; };

struct VisLayer {
    NSUInteger ln1_w, ln1_b, qkv_b, o_b, ln2_w, ln2_b, fc1_b, fc2_b;
    MPSMatrix *qkv_w, *o_w, *fc1_w, *fc2_w;
};
struct TextLayer { NSUInteger in_norm, post_norm; DecMat qkv, o, gu, down; MPSMatrix *m_qkv, *m_o, *m_gu, *m_down; };

struct MmKey {
    int M, N, K, beta; float alpha;
    bool operator==(const MmKey& o) const { return M == o.M && N == o.N && K == o.K && beta == o.beta && alpha == o.alpha; }
};
struct MmHash {
    size_t operator()(const MmKey& k) const {
        return ((size_t)k.M * 1315423911u) ^ ((size_t)k.N * 2654435761u) ^ ((size_t)k.K * 97531u) ^ (size_t)k.beta;
    }
};

static thread_local std::string g_last_error;

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

static MPSMatrix* wrap_mps(id<MTLBuffer> buf, NSUInteger off, int rows, int cols, MPSDataType dt) {
    NSUInteger rb = [MPSMatrixDescriptor rowBytesForColumns:(NSUInteger)cols dataType:dt];
    MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)rows columns:(NSUInteger)cols
                                                                  rowBytes:rb dataType:dt];
    return [[MPSMatrix alloc] initWithBuffer:buf offset:off descriptor:d];
}

// Command stream: lazily opened encoder, MPS-safe, optional 1-in-flight pacing for 60 Hz UIs.
struct CmdStream {
    id<MTLCommandQueue> queue = nil;
    bool paced = false;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    id<MTLCommandBuffer> inflight = nil;
    std::vector<id<MTLCommandBuffer>> sent;

    id<MTLComputeCommandEncoder> compute() {
        if (!cb) cb = [queue commandBuffer];
        if (!enc) enc = [cb computeCommandEncoder];
        return enc;
    }
    id<MTLCommandBuffer> raw() {
        end();
        if (!cb) cb = [queue commandBuffer];
        return cb;
    }
    void end() {
        if (enc) { [enc endEncoding]; enc = nil; }
    }
    void flush() {
        end();
        if (!cb) return;
        if (paced && inflight) tfmetal::wait_until_done(inflight);
        [cb commit];
        sent.push_back(cb);
        inflight = cb;
        cb = nil;
    }
    bool finish(std::string& err) {
        flush();
        inflight = nil;
        if (sent.empty()) return true;
        id<MTLCommandBuffer> last = sent.back();
        sent.pop_back();
        tfmetal::wait_until_done(last);
        return !tfmetal::cb_chain_failed(last, sent, err);
    }
};

struct Engine {
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    tfmetal::MappedWeights weights;
    Config cfg;
    std::unordered_map<std::string, NSUInteger> offsets;
    mutable std::string missing;
    NSUInteger off(const std::string& k) const { return (NSUInteger)tfmetal::tfw_require(offsets, k, missing); }

    // Weights
    NSUInteger v_patch_b = 0, v_pos = 0, v_post_w = 0, v_post_b = 0, t_norm = 0, t_rope = 0;
    MPSMatrix *m_patch_w = nil, *m_conn_w = nil;
    DecMat embed;
    std::vector<VisLayer> vis;
    std::vector<TextLayer> txt;

    // Pipelines
    id<MTLComputePipelineState> pso_patches, pso_embed_asm, pso_ln_f16, pso_vit_fa, pso_res_ln, pso_bias_gelu;
    id<MTLComputePipelineState> pso_shuffle, pso_f16_f32, pso_rows, pso_rms, pso_rope, pso_causal, pso_swiglu;
    id<MTLComputePipelineState> pso_sg, pso_fused_rms, pso_scatter;
    id<MTLComputePipelineState> pso_dec_embed, pso_dec_rope, pso_attn_split, pso_attn_merge, pso_sample, pso_pack;
    tfmetal::TiledAttention attn;
    id<MTLComputePipelineState> pso_gemv[3][3];  // [fmt][0 = norm+store, 1 = add, 2 = norm+swiglu]

    std::unordered_map<MmKey, MPSMatrixMultiplication*, MmHash> mm_cache;
    tfmetal::Bf12Pool bf12;
    bool bf12_tried = false;

    // Vision workspace (sized for cap_tiles tiles)
    int cap_tiles = 0;
    id<MTLBuffer> b_pix = nil, b_patches, b_pout, b_vres, b_vxn, b_vqkv, b_vattn, b_vmlp, b_vpost, b_shuf;
    size_t cap_pix = 0;
    id<MTLBuffer> b_img = nil;
    int cap_img_rows = 0, n_img_rows = 0;

    // Text workspace
    int cap_T = 0;
    id<MTLBuffer> b_src, b_res, b_delta, b_hidden, b_xn, b_qkv, b_q, b_attn, b_gu, b_act;
    id<MTLBuffer> b_kc = nil, b_vc = nil;
    int max_ctx = 0;
    // Decode workspace
    id<MTLBuffer> b_state, b_dx, b_dqkv, b_dq, b_dattn, b_dact, b_logits, b_part, b_tokens;
    int cap_tokens = 0, max_chunks = 0;
    int last_pos = -1;  // last position written to the KV cache (-1: empty)

    ~Engine() {
        m4.destroy();
        tfmetal::destroy_bf12_pool(bf12);
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    id<MTLBuffer> buf(size_t bytes, bool shared = false) {
        return [ctx.device newBufferWithLength:std::max<size_t>(bytes, 256)
                                       options:(shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate)];
    }
    MPSMatrix* wrap_w(NSUInteger o, int rows, int cols) { return wrap_mps(weights.buf, o, rows, cols, MPSDataTypeFloat16); }
    I3State* state() { return (I3State*)b_state.contents; }

    // C[M, N] = alpha * A[M, K] @ W[N, K]^T + beta * C
    void gemm(CmdStream& cs, id<MTLBuffer> A, NSUInteger a_off, int M, int K, MPSMatrix* W, int N,
              id<MTLBuffer> C, NSUInteger c_off, bool c_f32, bool accumulate, float alpha = 1.0f,
              bool force_mps = false) {
        const auto output_type = c_f32 ? MPSDataTypeFloat32 : MPSDataTypeFloat16;
        if (!force_mps && m4.ready && M >= 4 && (accumulate ? c_f32 : alpha == 1.0f) &&
            W.rowBytes == (NSUInteger)K * sizeof(uint16_t) &&
            [MPSMatrixDescriptor rowBytesForColumns:K dataType:MPSDataTypeFloat16] == (NSUInteger)K * sizeof(uint16_t) &&
            [MPSMatrixDescriptor rowBytesForColumns:N dataType:output_type] == (NSUInteger)N * (c_f32 ? 4 : 2)) {
            const auto epi = accumulate ? tfmetal::M4_EPI_RESIDUAL
                                       : c_f32 ? tfmetal::M4_EPI_FLOAT : tfmetal::M4_EPI_STORE;
            if (m4.encode(cs.compute(), A, a_off, W.data, W.offset, nil, 0, false, C, c_off,
                          M, N, K, epi, alpha)) return;
        }
        if (!force_mps && !c_f32 && !accumulate && alpha == 1.0f && W.rowBytes == (NSUInteger)K * 2) {
            struct { int M, N, K; float scale; } params{M, N, K, 1.0f};
            auto enc = cs.compute();
            [enc setComputePipelineState:pso_sg];
            [enc setBuffer:A offset:a_off atIndex:0];
            [enc setBuffer:W.data offset:W.offset atIndex:1];
            [enc setBuffer:C offset:c_off atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 15) / 16, 1)
                 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return;
        }
        MmKey key{M, N, K, accumulate ? 1 : 0, alpha};
        MPSMatrixMultiplication* mm = nil;
        auto it = mm_cache.find(key);
        if (it != mm_cache.end()) {
            mm = it->second;
        } else {
            mm = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device transposeLeft:NO transposeRight:YES
                                                      resultRows:(NSUInteger)M resultColumns:(NSUInteger)N
                                                 interiorColumns:(NSUInteger)K alpha:alpha beta:(accumulate ? 1.0 : 0.0)];
            mm_cache[key] = mm;
        }
        MPSMatrix* mA = wrap_mps(A, a_off, M, K, MPSDataTypeFloat16);
        MPSMatrix* mC = wrap_mps(C, c_off, M, N, output_type);
        [mm encodeToCommandBuffer:cs.raw() leftMatrix:mA rightMatrix:W resultMatrix:mC];
    }

    bool grow(id<MTLBuffer> __strong& target, size_t bytes, bool shared = false) {
        id<MTLBuffer> fresh = buf(bytes, shared);
        if (!fresh) { g_last_error = "No memory for a buffer of " + std::to_string(bytes) + " bytes"; return false; }
        target = fresh;
        return true;
    }

    bool ensure_vision(int tiles) {
        if (tiles <= cap_tiles) return true;
        const size_t M = (size_t)tiles * cfg.n_patch(), D = cfg.vis_dim;
        const bool ok =
            grow(b_patches, M * (size_t)(3 * cfg.patch * cfg.patch) * 2) &&
            grow(b_pout, M * D * 4) && grow(b_vres, M * D * 4) && grow(b_vxn, M * D * 2) &&
            grow(b_vqkv, M * 3 * D * 2) && grow(b_vattn, M * D * 2) && grow(b_vmlp, M * cfg.vis_ffn * 2) &&
            grow(b_vpost, M * D * 2) &&
            grow(b_shuf, (size_t)tiles * cfg.img_seq() * D * cfg.scale * cfg.scale * 2);
        if (ok) cap_tiles = tiles;
        return ok;
    }

    bool ensure_text(int T) {
        if (T <= cap_T) return true;
        const size_t M = T, D = cfg.dim;
        struct Growth {
            id<MTLBuffer> __strong* target;
            size_t bytes;
            bool shared = false;
            id<MTLBuffer> fresh = nil;
        };
        Growth buffers[] = {
            {&b_src, M * 4, true}, {&b_res, M * D * 4}, {&b_delta, M * D * 4}, {&b_hidden, M * D * 4, true},
            {&b_xn, M * D * 2}, {&b_qkv, M * cfg.qkv_rows() * 2}, {&b_q, M * D * 2}, {&b_attn, M * D * 2},
            {&b_gu, M * 2 * cfg.ffn * 2}, {&b_act, M * cfg.ffn * 2},
        };
        for (auto& b : buffers) {
            if (!grow(b.fresh, b.bytes, b.shared)) return false;
        }
        for (auto& b : buffers) *b.target = b.fresh;
        cap_T = T;
        return true;
    }

    bool ensure_tokens(int n) {
        if (n <= cap_tokens) return true;
        if (!grow(b_tokens, (size_t)n * 4, true)) return false;
        cap_tokens = n;
        return true;
    }

    bool bind_weights();
    bool build_pipelines();
    void ensure_bf12();
    int effective_fmt(const DecMat& m, int quant) const;

    void vision_tiles(CmdStream& cs, int t0, int nt, bool split);
    bool encode_images(const float* pix, int n_tiles, float* out_post, float* out_embeds, bool interactive);
    bool prefill(const int* ids, int T, int stop_layer, float* out_logits, float* out_hidden, bool interactive);
    void enc_gemv(id<MTLComputeCommandEncoder> e, const DecMat& m, int quant, int variant, id<MTLBuffer> x,
                  NSUInteger x_off, NSUInteger norm_off, id<MTLBuffer> y, int N);
    void enc_decode_step(CmdStream& cs, int quant, int pos);
    void enc_sample(CmdStream& cs);
    bool generate(int max_new, int quant, const I3State& init, int steps_per_cb, bool interactive, int* out, int* n_out);
    bool step_logits(int token, int quant, float* out_logits);
};

// ------------------------------------------------------------------------------------------
// Manifest parsing (validated at the boundary; failure keeps the engine from being created)
// ------------------------------------------------------------------------------------------
static bool parse_manifest(const std::string& path, Config& c, std::unordered_map<std::string, NSUInteger>& offs,
                           std::string& err) {
    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
        if (!data) { err = "Failed to read manifest: " + path; return false; }
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![root isKindOfClass:[NSDictionary class]]) { err = "Invalid JSON manifest: " + path; return false; }
        NSDictionary* r = root;
        if (![r[@"format"] isEqual:@"tfw_idefics3_vlm"]) { err = "Manifest format is not tfw_idefics3_vlm"; return false; }
        NSDictionary* cf = r[@"config"];
        NSDictionary* ofs = r[@"offsets"];
        if (![cf isKindOfClass:[NSDictionary class]] || ![ofs isKindOfClass:[NSDictionary class]]) {
            err = "Manifest missing config/offsets"; return false;
        }
        NSDictionary* vc = cf[@"vision"];
        NSDictionary* tc = cf[@"text"];
        if (![vc isKindOfClass:[NSDictionary class]] || ![tc isKindOfClass:[NSDictionary class]]) {
            err = "Manifest config missing vision/text"; return false;
        }
        auto gi = [](NSDictionary* d, NSString* k, int def) -> int {
            id v = d[k]; return [v isKindOfClass:[NSNumber class]] ? [v intValue] : def;
        };
        auto gf = [](NSDictionary* d, NSString* k, float def) -> float {
            id v = d[k]; return [v isKindOfClass:[NSNumber class]] ? [v floatValue] : def;
        };
        c.vis_dim = gi(vc, @"hidden_size", 0); c.vis_layers = gi(vc, @"num_layers", 0);
        c.vis_heads = gi(vc, @"num_heads", 0); c.vis_ffn = gi(vc, @"ffn", 0);
        c.vis_eps = gf(vc, @"ln_eps", 1e-6f); c.image_size = gi(vc, @"image_size", 0); c.patch = gi(vc, @"patch_size", 0);
        c.scale = gi(cf, @"scale_factor", 0);
        c.dim = gi(tc, @"hidden_size", 0); c.layers = gi(tc, @"num_layers", 0); c.heads = gi(tc, @"num_heads", 0);
        c.kv_heads = gi(tc, @"num_kv_heads", 0); c.head_dim = gi(tc, @"head_dim", 0); c.ffn = gi(tc, @"ffn", 0);
        c.vocab = gi(tc, @"vocab_size", 0); c.rms_eps = gf(tc, @"rms_eps", 1e-5f);
        c.rope_theta = gf(tc, @"rope_theta", 0.0f);
        c.max_pos = gi(tc, @"max_position_embeddings", 0);
        c.image_token_id = gi(cf, @"image_token_id", -1); c.eos_id = gi(cf, @"eos_token_id", -1);
        bool ok = c.vis_dim == 64 * c.vis_heads && c.vis_layers > 0 && c.vis_ffn % 64 == 0 && c.patch > 0 &&
                  c.image_size % c.patch == 0 && c.scale > 0 && c.grid() % c.scale == 0 &&
                  (3 * c.patch * c.patch) % 8 == 0 && c.head_dim == 64 && c.heads * 64 == c.dim &&
                  c.kv_heads > 0 && c.heads % c.kv_heads == 0 && c.heads / c.kv_heads <= 4 &&
                  c.dim % 32 == 0 && c.ffn % 32 == 0 && c.ffn <= kMaxGemvK && c.dim <= kMaxGemvK &&
                  c.layers > 0 && c.vocab > 0 && c.max_pos > 0;
        if (!ok) { err = "Unsupported idefics3 geometry in manifest"; return false; }
        for (NSString* k in ofs) {
            NSNumber* v = ofs[k];
            if (![v isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)v) == CFBooleanGetTypeID()) {
                err = "Non-integer offset in manifest"; return false;
            }
            const NSUInteger offset = v.unsignedLongLongValue;
            if ([v compare:@(offset)] != NSOrderedSame || offset % 256 != 0) {
                err = "Offset in manifest must be a nonnegative integer aligned to 256 bytes"; return false;
            }
            offs[std::string([k UTF8String])] = offset;
        }
        return true;
    }
}

// Old packs can carry custom tables. Only recompute RoPE when the stored rows
// match the canonical packer, including its FP32 angle rounding.
static bool canonical_rope(const float* table, int positions, int width, float theta) {
    for (int d = 0; d < width / 2; ++d) {
        const float inv = static_cast<float>(1.0 / std::pow(double(theta), double(2 * d) / width));
        for (int pos = 0; pos < positions; ++pos) {
            const double angle = static_cast<float>(pos) * inv;
            const float* pair = table + (size_t)pos * width + 2 * d;
            if (pair[0] != static_cast<float>(std::cos(angle)) ||
                pair[1] != static_cast<float>(std::sin(angle))) return false;
        }
    }
    return true;
}

bool Engine::bind_weights() {
    const Config& c = cfg;
    const size_t D = c.dim, Dv = c.vis_dim;
    std::string bad_range;
    auto need = [&](const std::string& name, size_t bytes) {
        const NSUInteger offset = off(name);
        if (!tfmetal::tfw_range_ok(weights, offset, bytes) && bad_range.empty()) bad_range = name;
        return offset;
    };
    struct View { MPSMatrix* __strong* target; NSUInteger offset; int rows, cols; };
    std::vector<View> views;
    auto matrix = [&](MPSMatrix* __strong& target, NSUInteger offset, int rows, int cols) {
        views.push_back({&target, offset, rows, cols});
    };
    auto half_matrix = [&](MPSMatrix* __strong& target, const std::string& name, int rows, int cols) {
        matrix(target, need(name, (size_t)rows * cols * 2), rows, cols);
    };
    auto dec = [&](const std::string& name, int rows, int cols) {
        const size_t count = (size_t)rows * cols;
        DecMat m;
        m.f16 = need(name, count * 2);
        m.q8 = need(name + ".q8", count);
        m.s8 = need(name + ".s8", count / 16);
        m.N = rows; m.K = cols;
        return m;
    };
    auto norm = [&](const std::string& name, size_t width) { return need(name, width * sizeof(float)); };

    half_matrix(m_patch_w, "v.patch_w", c.vis_dim, 3 * c.patch * c.patch);
    v_patch_b = norm("v.patch_b", Dv);
    v_pos = norm("v.pos", (size_t)c.n_patch() * Dv);
    vis.resize((size_t)c.vis_layers);
    for (int l = 0; l < c.vis_layers; ++l) {
        const std::string p = "v." + std::to_string(l) + ".";
        VisLayer& L = vis[(size_t)l];
        L.ln1_w = norm(p + "ln1_w", Dv); L.ln1_b = norm(p + "ln1_b", Dv);
        half_matrix(L.qkv_w, p + "qkv_w", 3 * c.vis_dim, c.vis_dim);
        L.qkv_b = norm(p + "qkv_b", 3 * Dv);
        half_matrix(L.o_w, p + "o_w", c.vis_dim, c.vis_dim);
        L.o_b = norm(p + "o_b", Dv);
        L.ln2_w = norm(p + "ln2_w", Dv); L.ln2_b = norm(p + "ln2_b", Dv);
        half_matrix(L.fc1_w, p + "fc1_w", c.vis_ffn, c.vis_dim);
        L.fc1_b = norm(p + "fc1_b", c.vis_ffn);
        half_matrix(L.fc2_w, p + "fc2_w", c.vis_dim, c.vis_ffn);
        L.fc2_b = norm(p + "fc2_b", Dv);
    }
    v_post_w = norm("v.post_w", Dv); v_post_b = norm("v.post_b", Dv);
    half_matrix(m_conn_w, "c.proj_w", c.dim, c.vis_dim * c.scale * c.scale);

    embed = dec("t.embed", c.vocab, c.dim);
    txt.resize((size_t)c.layers);
    for (int l = 0; l < c.layers; ++l) {
        const std::string p = "t." + std::to_string(l) + ".";
        TextLayer& L = txt[(size_t)l];
        L.in_norm = norm(p + "in_norm", D); L.post_norm = norm(p + "post_norm", D);
        L.qkv = dec(p + "qkv_w", c.qkv_rows(), c.dim);
        L.o = dec(p + "o_w", c.dim, c.dim);
        L.gu = dec(p + "gu_w", 2 * c.ffn, c.dim);
        L.down = dec(p + "down_w", c.dim, c.ffn);
        matrix(L.m_qkv, L.qkv.f16, L.qkv.N, L.qkv.K);
        matrix(L.m_o, L.o.f16, L.o.N, L.o.K);
        matrix(L.m_gu, L.gu.f16, L.gu.N, L.gu.K);
        matrix(L.m_down, L.down.f16, L.down.N, L.down.K);
    }
    t_norm = norm("t.norm", D);
    t_rope = norm("t.rope", (size_t)c.max_pos * c.head_dim);
    if (!missing.empty()) { g_last_error = "Manifest is missing tensor '" + missing + "'"; return false; }
    if (!bad_range.empty()) { g_last_error = "Tensor range outside the .tfw file: " + bad_range; return false; }

    for (const View& v : views) *v.target = wrap_w(v.offset, v.rows, v.cols);
    if (std::isfinite(c.rope_theta) && c.rope_theta > 0) {
        const auto* table = reinterpret_cast<const float*>(static_cast<const char*>(weights.ptr) + t_rope);
        if (!canonical_rope(table, c.max_pos, c.head_dim, c.rope_theta)) cfg.rope_theta = 0;
    }
    return true;
}

bool Engine::build_pipelines() {
    auto mk = [&](NSString* name, std::vector<std::pair<int, int>> ints = {}, std::vector<std::pair<int, bool>> bools = {}) {
        @autoreleasepool {
            NSError* err = nil;
            id<MTLFunction> fn = nil;
            if (ints.empty() && bools.empty()) {
                fn = [ctx.lib newFunctionWithName:name];
            } else {
                MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
                for (auto& kv : ints) { int v = kv.second; [cv setConstantValue:&v type:MTLDataTypeInt atIndex:(NSUInteger)kv.first]; }
                for (auto& kv : bools) { bool v = kv.second; [cv setConstantValue:&v type:MTLDataTypeBool atIndex:(NSUInteger)kv.first]; }
                fn = [ctx.lib newFunctionWithName:name constantValues:cv error:&err];
            }
            if (!fn) { g_last_error = "Missing Metal function " + std::string([name UTF8String]); return (id<MTLComputePipelineState>)nil; }
            MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
            desc.computeFunction = fn;
            if (ctx.archive) desc.binaryArchives = @[ctx.archive];
            id<MTLComputePipelineState> pso = [ctx.device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone
                                                                                      reflection:nil error:&err];
            if (!pso) {
                g_last_error = "Pipeline failed for " + std::string([name UTF8String]) + ": " +
                               (err ? std::string([[err localizedDescription] UTF8String]) : "unknown");
                return (id<MTLComputePipelineState>)nil;
            }
            if (ctx.archive && [ctx.archive addComputePipelineFunctionsWithDescriptor:desc error:nil]) ctx.archive_dirty = true;
            return pso;
        }
    };
    pso_patches = mk(@"vit_nchw_to_patches_f16");
    pso_embed_asm = mk(@"vit_embed_assemble_f32");
    pso_ln_f16 = mk(@"layernorm_f32_to_f16");
    pso_vit_fa = attn.pipeline(ctx, 64, TiledAttnParams::packed(1, 2, 1, 64, 1.0f, true));
    pso_res_ln = mk(@"vit_res_bias_ln", {}, {{11, false}, {12, true}});
    pso_bias_gelu = mk(@"vit_bias_act_f16", {{10, 2}});
    pso_shuffle = mk(@"i3_pixel_shuffle_f16");
    pso_f16_f32 = mk(@"i3_f16_to_f32");
    pso_rows = mk(@"i3_embed_rows");
    pso_rms = mk(@"i3_rmsnorm_f16");
    pso_fused_rms = mk(@"fused_residual_rmsnorm_f32_to_f16");
    pso_scatter = mk(@"fused_qkv_rope_kv_scatter_f16");
    pso_sg = mk(@"gemm_sg_f16_16x32", {{0, 0}}, {{1, false}});
    pso_rope = mk(@"i3_rope_kv_prefill");
    pso_causal = attn.pipeline(ctx, 64, TiledAttnParams::cached(1, 2, 2, 1, 1, 64, 2, 0, 1, 1.0f));
    pso_swiglu = mk(@"i3_swiglu_f16");
    pso_dec_embed = mk(@"i3_dec_embed");
    pso_dec_rope = mk(@"i3_dec_rope_kv");
    pso_attn_split = mk(@"i3_dec_attn_split");
    pso_attn_merge = mk(@"i3_dec_attn_merge");
    pso_sample = mk(@"i3_sample");
    pso_pack = mk(@"i3_pack_bf12");
    const int epi[3] = {0, 1, 2};
    const bool norm[3] = {true, false, true};
    for (int f = 0; f < 3; ++f) {
        for (int v = 0; v < 3; ++v) pso_gemv[f][v] = mk(@"i3_dec_gemv", {{40, f}, {41, epi[v]}}, {{42, norm[v]}});
    }
    id<MTLComputePipelineState> all[] = {pso_patches, pso_embed_asm, pso_ln_f16, pso_vit_fa, pso_res_ln, pso_bias_gelu,
        pso_shuffle, pso_f16_f32, pso_rows, pso_rms, pso_fused_rms, pso_sg, pso_scatter, pso_rope, pso_causal, pso_swiglu, pso_dec_embed, pso_dec_rope,
        pso_attn_split, pso_attn_merge, pso_sample, pso_pack};
    for (auto p : all) if (!p) return false;
    for (int f = 0; f < 3; ++f) for (int v = 0; v < 3; ++v) if (!pso_gemv[f][v]) return false;
    tfmetal::save_archive(ctx);
    return true;
}

// BF12 pool for every decode matrix (+ tied LM head); a matrix that cannot be packed
// (too many escapes, or TF_METAL_DISABLE_BF12=1) keeps decoding in FP16.
void Engine::ensure_bf12() {
    if (bf12_tried) return;
    bf12_tried = true;
    std::vector<tfmetal::Bf12Spec> specs;
    std::vector<DecMat*> mats;
    for (auto& L : txt) for (DecMat* m : {&L.qkv, &L.o, &L.gu, &L.down}) mats.push_back(m);
    mats.push_back(&embed);
    for (DecMat* m : mats) {
        tfmetal::Bf12Spec s; s.src_off = m->f16; s.N = m->N; s.K = m->K;
        specs.push_back(s);
    }
    if (!tfmetal::pack_bf12_pool(ctx, pso_pack, weights.buf, specs, tfmetal::Bf12Policy::Rounded, bf12)) return;
    for (size_t i = 0; i < mats.size(); ++i) {
        mats[i]->bf12 = (i < bf12.mats.size() && bf12.mats[i].valid) ? (int)i : -1;
    }
}

int Engine::effective_fmt(const DecMat& m, int quant) const {
    if (quant == 2) return (m.bf12 >= 0) ? 2 : 0;
    return quant == 1 ? 1 : 0;
}

void Engine::enc_gemv(id<MTLComputeCommandEncoder> e, const DecMat& m, int quant, int variant, id<MTLBuffer> x,
                      NSUInteger x_off, NSUInteger norm_off, id<MTLBuffer> y, int N) {
    int fmt = effective_fmt(m, quant);
    I3GemvParams gp{N, m.K, 0, 0};
    [e setComputePipelineState:pso_gemv[fmt][variant]];
    [e setBuffer:b_state offset:0 atIndex:0];
    [e setBuffer:x offset:x_off atIndex:1];
    [e setBuffer:weights.buf offset:norm_off atIndex:2];
    if (fmt == 2) {
        const auto& bm = bf12.mats[(size_t)m.bf12];
        gp.n_esc = bm.n_esc;
        [e setBuffer:bf12.b_hi8 offset:bm.hi8_off atIndex:3];
        [e setBuffer:bf12.b_lo4 offset:bm.lo4_off atIndex:4];
        [e setBuffer:bf12.b_esc_ptr offset:bm.esc_ptr_off atIndex:5];
        [e setBuffer:bf12.b_esc_col offset:bm.esc_col_off atIndex:6];
        [e setBuffer:bf12.b_esc_val offset:bm.esc_val_off atIndex:7];
    } else {
        [e setBuffer:weights.buf offset:(fmt == 1 ? m.q8 : m.f16) atIndex:3];
        [e setBuffer:weights.buf offset:(fmt == 1 ? m.s8 : m.f16) atIndex:4];
        [e setBuffer:weights.buf offset:0 atIndex:5];
        [e setBuffer:weights.buf offset:0 atIndex:6];
        [e setBuffer:weights.buf offset:0 atIndex:7];
    }
    [e setBuffer:y offset:0 atIndex:8];
    [e setBytes:&gp length:sizeof(gp) atIndex:9];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + 15) / 16), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// ------------------------------------------------------------------------------------------
// Vision tower + connector for tiles [t0, t0 + nt)
// ------------------------------------------------------------------------------------------
void Engine::vision_tiles(CmdStream& cs, int t0, int nt, bool split) {
    const Config& c = cfg;
    int D = c.vis_dim, G = c.grid(), Np = c.n_patch(), M = nt * Np, P = c.patch, Kp = 3 * P * P;
    size_t pix_off = (size_t)t0 * 3 * c.image_size * c.image_size * 4;
    {
        auto e = cs.compute();
        // pixel_values arrive normalized (Idefics3 image processor output); the kernel only gathers.
        PatchExtractParams pp{nt, c.image_size, c.image_size, P, G, G, Kp, Kp, c.image_size, c.image_size,
                              0.f, 0.f, 0.f, 1.f, 1.f, 1.f, 0};
        [e setComputePipelineState:pso_patches];
        [e setBuffer:b_pix offset:pix_off atIndex:0];
        [e setBuffer:b_patches offset:0 atIndex:1];
        [e setBytes:&pp length:sizeof(pp) atIndex:2];
        [e dispatchThreads:MTLSizeMake((NSUInteger)Kp, (NSUInteger)M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    }
    gemm(cs, b_patches, 0, M, Kp, m_patch_w, D, b_pout, 0, true, false);
    {
        auto e = cs.compute();
        EmbedAssembleParams ep{nt, Np, Np, D, 0, 1, 0, 1};
        [e setComputePipelineState:pso_embed_asm];
        [e setBuffer:b_pout offset:0 atIndex:0];
        [e setBuffer:weights.buf offset:v_patch_b atIndex:1];
        [e setBuffer:weights.buf offset:v_patch_b atIndex:2];
        [e setBuffer:weights.buf offset:v_patch_b atIndex:3];
        [e setBuffer:weights.buf offset:v_pos atIndex:4];
        [e setBuffer:b_vres offset:0 atIndex:5];
        [e setBytes:&ep length:sizeof(ep) atIndex:6];
        [e dispatchThreads:MTLSizeMake((NSUInteger)D, (NSUInteger)M, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        NormParams np{M, D, c.vis_eps};
        [e setComputePipelineState:pso_ln_f16];
        [e setBuffer:b_vres offset:0 atIndex:0];
        [e setBuffer:weights.buf offset:vis[0].ln1_w atIndex:1];
        [e setBuffer:weights.buf offset:vis[0].ln1_b atIndex:2];
        [e setBuffer:b_vxn offset:0 atIndex:3];
        [e setBytes:&np length:sizeof(np) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    auto res_ln = [&](NSUInteger bias, NSUInteger lw, NSUInteger lb, id<MTLBuffer> out) {
        auto e = cs.compute();
        ResLnParams rp{M, D, c.vis_eps, 0};
        [e setComputePipelineState:pso_res_ln];
        [e setBuffer:b_vres offset:0 atIndex:0];
        [e setBuffer:b_vattn offset:0 atIndex:1];
        [e setBuffer:weights.buf offset:bias atIndex:2];
        [e setBuffer:weights.buf offset:bias atIndex:3];
        [e setBuffer:weights.buf offset:lw atIndex:4];
        [e setBuffer:weights.buf offset:lb atIndex:5];
        [e setBuffer:out offset:0 atIndex:6];
        [e setBytes:&rp length:sizeof(rp) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };
    for (int l = 0; l < c.vis_layers; ++l) {
        const VisLayer& L = vis[(size_t)l];
        gemm(cs, b_vxn, 0, M, D, L.qkv_w, 3 * D, b_vqkv, 0, false, false);
        {
            auto e = cs.compute();
            const auto ap = TiledAttnParams::packed(nt, Np, c.vis_heads, 64, 0.125f, true);
            const NSUInteger part = (NSUInteger)D * 2;
            tfmetal::TiledAttention::encode(e, pso_vit_fa, 64, ap, {b_vqkv}, {b_vqkv, part}, {b_vqkv, 2 * part}, {b_vattn}, weights.buf, {}, {},
                                            {weights.buf, L.qkv_b});
        }
        gemm(cs, b_vattn, 0, M, D, L.o_w, D, b_vres, 0, true, true);
        res_ln(L.o_b, L.ln2_w, L.ln2_b, b_vxn);
        if (split) cs.flush();
        gemm(cs, b_vxn, 0, M, D, L.fc1_w, c.vis_ffn, b_vmlp, 0, false, false);
        {
            auto e = cs.compute();
            BiasActParams bp{M, c.vis_ffn};
            [e setComputePipelineState:pso_bias_gelu];
            [e setBuffer:b_vmlp offset:0 atIndex:0];
            [e setBuffer:weights.buf offset:L.fc1_b atIndex:1];
            [e setBytes:&bp length:sizeof(bp) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(c.vis_ffn / 4), (NSUInteger)M, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        }
        gemm(cs, b_vmlp, 0, M, c.vis_ffn, L.fc2_w, D, b_vres, 0, true, true);
        bool last = (l + 1 == c.vis_layers);
        res_ln(L.fc2_b, last ? v_post_w : vis[(size_t)l + 1].ln1_w, last ? v_post_b : vis[(size_t)l + 1].ln1_b,
               last ? b_vpost : b_vxn);
        if (split) cs.flush();
    }
    // Pixel shuffle -> projection into FP32 image rows [t0*64, (t0+nt)*64)
    int Fs = D * c.scale * c.scale, rows = nt * c.img_seq();
    {
        auto e = cs.compute();
        I3ShuffleParams sp{nt, G, c.scale, D};
        [e setComputePipelineState:pso_shuffle];
        [e setBuffer:b_vpost offset:0 atIndex:0];
        [e setBuffer:b_shuf offset:0 atIndex:1];
        [e setBytes:&sp length:sizeof(sp) atIndex:2];
        [e dispatchThreads:MTLSizeMake((NSUInteger)(Fs / 4), (NSUInteger)rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }
    gemm(cs, b_shuf, 0, rows, Fs, m_conn_w, c.dim, b_img, (size_t)t0 * c.img_seq() * c.dim * 4, true, false);
}

bool Engine::encode_images(const float* pix, int n_tiles, float* out_post, float* out_embeds, bool interactive) {
    const Config& c = cfg;
    size_t tile_bytes = (size_t)3 * c.image_size * c.image_size * 4;
    if (n_tiles <= 0 || n_tiles > 64) { g_last_error = "n_tiles must be in [1, 64]"; return false; }
    if (n_tiles * c.img_seq() > max_ctx) { g_last_error = "Image rows exceed the KV-cache capacity"; return false; }
    const size_t pixel_bytes = tile_bytes * n_tiles;
    const int rows = n_tiles * c.img_seq(), batch = interactive ? 1 : n_tiles;
    if (!ensure_vision(batch)) return false;
    id<MTLBuffer> post_all = nil;
    if (out_post && !grow(post_all, (size_t)n_tiles * c.n_patch() * c.vis_dim * 4, true)) return false;
    if (pixel_bytes > cap_pix) {
        if (!grow(b_pix, pixel_bytes, true)) return false;
        cap_pix = pixel_bytes;
    }
    if (rows > cap_img_rows) {
        if (!grow(b_img, (size_t)rows * c.dim * 4, true)) return false;
        cap_img_rows = rows;
    }
    n_img_rows = 0;
    std::memcpy(b_pix.contents, pix, pixel_bytes);
    CmdStream cs; cs.queue = ctx.queue; cs.paced = interactive;
    for (int t0 = 0; t0 < n_tiles; t0 += batch) {
        int nt = std::min(batch, n_tiles - t0);
        vision_tiles(cs, t0, nt, interactive);
        if (post_all) {
            auto e = cs.compute();
            int n = nt * c.n_patch() * c.vis_dim;
            [e setComputePipelineState:pso_f16_f32];
            [e setBuffer:b_vpost offset:0 atIndex:0];
            [e setBuffer:post_all offset:(size_t)t0 * c.n_patch() * c.vis_dim * 4 atIndex:1];
            [e setBytes:&n length:sizeof(n) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        cs.flush();
    }
    std::string err;
    if (!cs.finish(err)) { g_last_error = "Vision command buffer failed: " + err; n_img_rows = 0; return false; }
    n_img_rows = rows;
    if (out_post) std::memcpy(out_post, post_all.contents, (size_t)n_tiles * c.n_patch() * c.vis_dim * 4);
    if (out_embeds) std::memcpy(out_embeds, b_img.contents, (size_t)rows * c.dim * 4);
    return true;
}

// ------------------------------------------------------------------------------------------
// Text prefill: positions [0, T); leaves last-row logits in b_logits and the KV cache filled
// ------------------------------------------------------------------------------------------
bool Engine::prefill(const int* ids, int T, int stop_layer, float* out_logits, float* out_hidden, bool interactive) {
    const Config& c = cfg;
    if (T <= 0 || T > max_ctx) { g_last_error = "Prompt length must be in [1, max_ctx]"; return false; }
    if (!ensure_text(T)) return false;
    int* src = (int*)b_src.contents;
    int img = 0;
    for (int t = 0; t < T; ++t) {
        int id = ids[t];
        if (id < 0 || id >= c.vocab) { g_last_error = "Token id out of range"; return false; }
        if (id == c.image_token_id) {
            if (img >= n_img_rows) { g_last_error = "More <image> tokens than encoded image rows"; return false; }
            src[t] = -1 - img++;
        } else {
            src[t] = id;
        }
    }
    if (img != n_img_rows) { g_last_error = "Encoded image rows were not all consumed by <image> tokens"; return false; }
    int D = c.dim, H = c.heads, KVH = c.kv_heads, NL = (stop_layer >= 0 && stop_layer < c.layers) ? stop_layer : c.layers;
    size_t layer_kv = (size_t)KVH * max_ctx * 64 * 2;
    CmdStream cs; cs.queue = ctx.queue; cs.paced = interactive;
    {
        auto e = cs.compute();
        I3RowsParams rp{T, D, n_img_rows, c.vocab};
        [e setComputePipelineState:pso_rows];
        [e setBuffer:b_src offset:0 atIndex:0];
        [e setBuffer:weights.buf offset:embed.f16 atIndex:1];
        [e setBuffer:(b_img ? b_img : b_src) offset:0 atIndex:2];
        [e setBuffer:b_res offset:0 atIndex:3];
        [e setBytes:&rp length:sizeof(rp) atIndex:4];
        [e dispatchThreads:MTLSizeMake((NSUInteger)(D / 4), (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(36, 4, 1)];
    }
    auto rms = [&](NSUInteger w) {
        auto e = cs.compute();
        I3NormParams np{T, D, c.rms_eps};
        [e setComputePipelineState:pso_rms];
        [e setBuffer:b_res offset:0 atIndex:0];
        [e setBuffer:weights.buf offset:w atIndex:1];
        [e setBuffer:b_xn offset:0 atIndex:2];
        [e setBytes:&np length:sizeof(np) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    };
    auto residual_rms = [&](NSUInteger w) {
        auto e = cs.compute();
        tfmetal::FusedNormParams params{T, D, c.rms_eps, 0};
        [e setComputePipelineState:pso_fused_rms];
        [e setBuffer:b_delta offset:0 atIndex:0];
        [e setBuffer:b_res offset:0 atIndex:1];
        [e setBuffer:weights.buf offset:w atIndex:2];
        [e setBuffer:weights.buf offset:w atIndex:3];  // bias disabled, but the shader binding is required
        [e setBuffer:b_res offset:0 atIndex:4];
        [e setBuffer:b_xn offset:0 atIndex:5];
        [e setBytes:&params length:sizeof(params) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(T, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(D >= 768 ? 256 : 128, 1, 1)];
    };
    // On pre-Metal 4 GPUs, MPS wins for these long, wide projections. Its
    // FP32 beta=1 path also avoids a separate residual read and write.
    const bool long_mps = !m4.ready && T >= 512;
    auto project_norm = [&](id<MTLBuffer> input, int K, MPSMatrix* w, NSUInteger norm, float alpha = 1.0f) {
        gemm(cs, input, 0, T, K, w, D, long_mps ? b_res : b_delta, 0, true, long_mps, alpha);
        if (long_mps) rms(norm);
        else residual_rms(norm);
    };
    const bool scatter = std::isfinite(c.rope_theta) && c.rope_theta > 0;
    for (int l = 0; l < NL; ++l) {
        const TextLayer& L = txt[(size_t)l];
        if (l == 0) rms(L.in_norm);
        gemm(cs, b_xn, 0, T, D, L.m_qkv, c.qkv_rows(), b_qkv, 0, false, false, 1.0f, long_mps);
        {
            auto e = cs.compute();
            if (scatter) {
                tfmetal::QkvRopeParams params{1, T, H, KVH, 64, 64, max_ctx, 0, 0, std::log2(c.rope_theta)};
                [e setComputePipelineState:pso_scatter];
                [e setBuffer:b_qkv offset:0 atIndex:0];
                [e setBuffer:b_q offset:0 atIndex:1];
                [e setBuffer:b_kc offset:layer_kv * l atIndex:2];
                [e setBuffer:b_vc offset:layer_kv * l atIndex:3];
                [e setBytes:&params length:sizeof(params) atIndex:4];
                [e dispatchThreads:MTLSizeMake(16, H + 2 * KVH, T)
                     threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];
            } else {
                I3RopeParams rp{T, 0, H, KVH, max_ctx, 0};
                [e setComputePipelineState:pso_rope];
                [e setBuffer:b_qkv offset:0 atIndex:0];
                [e setBuffer:weights.buf offset:t_rope atIndex:1];
                [e setBuffer:b_q offset:0 atIndex:2];
                [e setBuffer:b_kc offset:layer_kv * l atIndex:3];
                [e setBuffer:b_vc offset:layer_kv * l atIndex:4];
                [e setBytes:&rp length:sizeof(rp) atIndex:5];
                [e dispatchThreads:MTLSizeMake(32, (NSUInteger)(H + 2 * KVH), (NSUInteger)T) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            auto ap = TiledAttnParams::cached(1, T, T, H, KVH, 64, max_ctx, 0, 1, 0.125f);
            ap.q_row = scatter ? 64 : H * 64;  // the scatter kernel leaves Q as [head][position]
            ap.q_head = scatter ? T * 64 : 64;
            const tfmetal::Bound k{b_kc, layer_kv * l}, v{b_vc, layer_kv * l};
            tfmetal::TiledAttention::encode(e, pso_causal, 64, ap, {b_q}, k, v, {b_attn}, b_q);
        }
        project_norm(b_attn, D, L.m_o, L.post_norm);
        gemm(cs, b_xn, 0, T, D, L.m_gu, 2 * c.ffn, b_gu, 0, false, false, 1.0f, long_mps);
        {
            auto e = cs.compute();
            I3ActParams ap{T, c.ffn, kSwigluScale};
            [e setComputePipelineState:pso_swiglu];
            [e setBuffer:b_gu offset:0 atIndex:0];
            [e setBuffer:b_act offset:0 atIndex:1];
            [e setBytes:&ap length:sizeof(ap) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(c.ffn / 4), (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        }
        if (l + 1 == NL) {
            gemm(cs, b_act, 0, T, c.ffn, L.m_down, D, b_res, 0, true, true, 1.0f / kSwigluScale);
        } else {
            project_norm(b_act, c.ffn, L.m_down, txt[(size_t)l + 1].in_norm, 1.0f / kSwigluScale);
        }
        if (interactive) cs.flush();
    }
    I3State* st = state();
    std::memset(st, 0, sizeof(I3State));
    st->rms_eps = c.rms_eps;
    st->max_pos = max_ctx;
    st->pos = T - 1;
    if (NL == c.layers) {
        auto e = cs.compute();
        enc_gemv(e, embed, 0, 0, b_res, (size_t)(T - 1) * D * 4, t_norm, b_logits, c.vocab);
    }
    id<MTLBuffer> hid = out_hidden ? b_hidden : nil;
    if (hid) {
        id<MTLBlitCommandEncoder> bl = [cs.raw() blitCommandEncoder];
        [bl copyFromBuffer:b_res sourceOffset:0 toBuffer:hid destinationOffset:0 size:(size_t)T * D * 4];
        [bl endEncoding];
    }
    std::string err;
    if (!cs.finish(err)) { g_last_error = "Prefill command buffer failed: " + err; last_pos = -1; return false; }
    last_pos = NL == c.layers ? T - 1 : -1;
    if (out_logits && NL == c.layers) std::memcpy(out_logits, b_logits.contents, (size_t)c.vocab * 4);
    if (hid) std::memcpy(out_hidden, hid.contents, (size_t)T * D * 4);
    return true;
}

// ------------------------------------------------------------------------------------------
// Zero-sync decode
// ------------------------------------------------------------------------------------------
void Engine::enc_decode_step(CmdStream& cs, int quant, int pos) {
    const Config& c = cfg;
    int D = c.dim, H = c.heads, KVH = c.kv_heads;
    size_t layer_kv = (size_t)KVH * max_ctx * 64 * 2;
    int n_chunks = std::min(max_chunks, (pos + kAttnChunk) / kAttnChunk);
    auto e = cs.compute();
    [e setComputePipelineState:pso_dec_embed];
    [e setBuffer:b_state offset:0 atIndex:0];
    [e setBuffer:weights.buf offset:embed.f16 atIndex:1];
    [e setBuffer:b_dx offset:0 atIndex:2];
    [e setBytes:&D length:sizeof(D) atIndex:3];
    [e dispatchThreads:MTLSizeMake((NSUInteger)D, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    I3DecRopeParams rp{H, KVH, max_ctx};
    I3DecAttnParams ap{H, KVH, max_ctx, max_chunks, 0.125f};
    for (int l = 0; l < c.layers; ++l) {
        const TextLayer& L = txt[(size_t)l];
        enc_gemv(e, L.qkv, quant, 0, b_dx, 0, L.in_norm, b_dqkv, c.qkv_rows());
        [e setComputePipelineState:pso_dec_rope];
        [e setBuffer:b_state offset:0 atIndex:0];
        [e setBuffer:b_dqkv offset:0 atIndex:1];
        [e setBuffer:weights.buf offset:t_rope atIndex:2];
        [e setBuffer:b_dq offset:0 atIndex:3];
        [e setBuffer:b_kc offset:layer_kv * l atIndex:4];
        [e setBuffer:b_vc offset:layer_kv * l atIndex:5];
        [e setBytes:&rp length:sizeof(rp) atIndex:6];
        [e dispatchThreads:MTLSizeMake(32, (NSUInteger)(H + 2 * KVH), 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e setComputePipelineState:pso_attn_split];
        [e setBuffer:b_state offset:0 atIndex:0];
        [e setBuffer:b_dq offset:0 atIndex:1];
        [e setBuffer:b_kc offset:layer_kv * l atIndex:2];
        [e setBuffer:b_vc offset:layer_kv * l atIndex:3];
        [e setBuffer:b_part offset:0 atIndex:4];
        [e setBytes:&ap length:sizeof(ap) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)n_chunks, (NSUInteger)KVH, 1) threadsPerThreadgroup:MTLSizeMake(kAttnChunk, 1, 1)];
        [e setComputePipelineState:pso_attn_merge];
        [e setBuffer:b_state offset:0 atIndex:0];
        [e setBuffer:b_part offset:0 atIndex:1];
        [e setBuffer:b_dattn offset:0 atIndex:2];
        [e setBytes:&ap length:sizeof(ap) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)H, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_gemv(e, L.o, quant, 1, b_dattn, 0, 0, b_dx, D);
        enc_gemv(e, L.gu, quant, 2, b_dx, 0, L.post_norm, b_dact, c.ffn);
        enc_gemv(e, L.down, quant, 1, b_dact, 0, 0, b_dx, D);
    }
    enc_gemv(e, embed, quant, 0, b_dx, 0, t_norm, b_logits, c.vocab);
}

void Engine::enc_sample(CmdStream& cs) {
    auto e = cs.compute();
    I3SampleParams sp{cfg.vocab, cap_tokens};
    [e setComputePipelineState:pso_sample];
    [e setBuffer:b_state offset:0 atIndex:0];
    [e setBuffer:b_logits offset:0 atIndex:1];
    [e setBuffer:b_tokens offset:0 atIndex:2];
    [e setBytes:&sp length:sizeof(sp) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
}

// Continues from the current cache (last fed position last_pos, logits of that position in
// b_logits): samples, then decodes until EOS / max_new / cache end. The CPU only waits on
// whole command buffers; two buffers stay in flight so the GPU never idles on encoding.
bool Engine::generate(int max_new, int quant, const I3State& init, int steps_per_cb, bool interactive, int* out, int* n_out) {
    if (last_pos < 0) { g_last_error = "generate() needs a prefill first"; return false; }
    if (max_new <= 0) { *n_out = 0; return true; }
    if (last_pos + max_new > max_ctx) { g_last_error = "Prompt + max_new_tokens exceeds the KV-cache capacity"; return false; }
    if (quant == 2) ensure_bf12();
    if (!ensure_tokens(max_new)) return false;
    I3State* st = state();
    *st = init;
    st->pos = last_pos;
    st->step = 0;
    st->max_steps = max_new;
    st->done = 0;
    st->max_pos = max_ctx;
    st->rms_eps = cfg.rms_eps;
    int spc = interactive ? 1 : std::max(1, steps_per_cb);
    CmdStream cs; cs.queue = ctx.queue; cs.paced = interactive;
    std::deque<id<MTLCommandBuffer>> live;
    std::string err;
    enc_sample(cs);
    int s = 1;  // next step index to encode (step s feeds position last_pos + s)
    bool failed = false;
    while (s < max_new && !failed) {
        int s_end = std::min(max_new, s + spc);
        for (; s < s_end; ++s) {
            enc_decode_step(cs, quant, last_pos + s);
            enc_sample(cs);
        }
        id<MTLCommandBuffer> cb = cs.raw();
        cs.flush();
        live.push_back(cb);
        if (live.size() >= 2 || interactive) {
            id<MTLCommandBuffer> old = live.front();
            live.pop_front();
            tfmetal::wait_until_done(old);
            if (tfmetal::cb_failed(old, err)) failed = true;
            else if (st->done) break;
        }
    }
    if (s == 1 && live.empty() && !failed) {
        id<MTLCommandBuffer> cb = cs.raw();
        cs.flush();
        live.push_back(cb);
    }
    for (id<MTLCommandBuffer> cb : live) {
        tfmetal::wait_until_done(cb);
        if (!failed && tfmetal::cb_failed(cb, err)) failed = true;
    }
    cs.sent.clear();
    if (failed) { g_last_error = "Decode command buffer failed: " + err; last_pos = -1; return false; }
    int n = std::min(st->step, max_new);
    std::memcpy(out, b_tokens.contents, (size_t)n * 4);
    *n_out = n;
    // A regular stop leaves the last sampled token pending. A no-token stop
    // leaves pos on the token that produced the invalid distribution.
    last_pos = st->pos - (st->done == kDoneNoToken ? 0 : 1);
    return true;
}

// Teacher-forced single step: feeds `token` at last_pos + 1 and returns its logits.
bool Engine::step_logits(int token, int quant, float* out_logits) {
    if (last_pos < 0) { g_last_error = "step() needs a prefill first"; return false; }
    if (token < 0 || token >= cfg.vocab) { g_last_error = "Token id out of range"; return false; }
    if (last_pos + 1 >= max_ctx) { g_last_error = "KV cache is full"; return false; }
    if (quant == 2) ensure_bf12();
    I3State* st = state();
    std::memset(st, 0, sizeof(I3State));
    st->pos = last_pos + 1;
    st->cur_tok = token;
    st->max_pos = max_ctx;
    st->rms_eps = cfg.rms_eps;
    CmdStream cs; cs.queue = ctx.queue;
    enc_decode_step(cs, quant, last_pos + 1);
    std::string err;
    if (!cs.finish(err)) { g_last_error = "Decode command buffer failed: " + err; return false; }
    last_pos += 1;
    std::memcpy(out_logits, b_logits.contents, (size_t)cfg.vocab * 4);
    return true;
}

} // namespace

// ==========================================================================================
// C ABI
// ==========================================================================================
extern "C" {

const char* tf_idefics3_vlm_last_error() { return g_last_error.c_str(); }

void tf_idefics3_vlm_destroy(void* handle) {
    @autoreleasepool {
        delete static_cast<Engine*>(handle);
    }
}

void* tf_idefics3_vlm_create(const char* common_msl, const char* vit_msl, const char* engine_msl, const char* tfw_path,
                             int max_ctx) {
    @autoreleasepool {
        g_last_error.clear();
        if (!tfw_path || !tfw_path[0]) { g_last_error = "Invalid .tfw path"; return nullptr; }
        const std::string p_common = tfmetal::resolve_shader_path(common_msl, "tf_metal_common.metal", "idefics3_vlm");
        const std::string paths[] = {
            tfmetal::resolve_shader_path(vit_msl, "tf_vit.metal", "vit"),
            tfmetal::resolve_shader_path(engine_msl, "tf_idefics3_vlm.metal", "idefics3_vlm"),
        };
        std::string src;
        for (const auto& p : paths) {
            std::string text, err;
            if (p.empty() || !tfmetal::read_text_file(p, text, err)) {
                g_last_error = "Failed to read Metal source " + p + (err.empty() ? "" : (": " + err));
                return nullptr;
            }
            src += text + "\n";
        }
        if (!tfmetal::add_shaders(src, {"tf_metal_attn.metal", "tf_metal_blocks.metal"}, g_last_error, p_common)) return nullptr;
        auto* eng = new Engine();
        char arch[64];
        snprintf(arch, sizeof(arch), "idefics3_vlm_%016llx.metallib", (unsigned long long)fnv1a64(src));
        if (!tfmetal::init_context(eng->ctx, src, tfmetal::archive_cache_path(arch))) {
            g_last_error = eng->ctx.last_error;
            delete eng;
            return nullptr;
        }
        std::string tfw(tfw_path), err;
        if (!parse_manifest(tfw + ".json", eng->cfg, eng->offsets, err)) {
            g_last_error = err;
            delete eng;
            return nullptr;
        }
        eng->m4.init(eng->ctx);
        if (!tfmetal::mmap_weights(eng->ctx, tfw, eng->weights)) {
            g_last_error = eng->ctx.last_error;
            delete eng;
            return nullptr;
        }
        if (!eng->bind_weights() || !eng->build_pipelines()) {
            delete eng;
            return nullptr;
        }
        const Config& c = eng->cfg;
        int cap = (max_ctx > 0) ? std::min(max_ctx, c.max_pos) : c.max_pos;
        cap = (cap + kAttnChunk - 1) / kAttnChunk * kAttnChunk;
        eng->max_ctx = std::min(cap, c.max_pos);
        eng->max_chunks = (eng->max_ctx + kAttnChunk - 1) / kAttnChunk;
        size_t kv = (size_t)c.layers * c.kv_heads * eng->max_ctx * 64 * 2;
        eng->b_kc = eng->buf(kv);
        eng->b_vc = eng->buf(kv);
        eng->b_state = eng->buf(sizeof(I3State), true);
        eng->b_dx = eng->buf((size_t)c.dim * 4);
        eng->b_dqkv = eng->buf((size_t)c.qkv_rows() * 4);
        eng->b_dq = eng->buf((size_t)c.dim * 4);
        eng->b_dattn = eng->buf((size_t)c.dim * 4);
        eng->b_dact = eng->buf((size_t)c.ffn * 4);
        eng->b_logits = eng->buf((size_t)c.vocab * 4, true);
        eng->b_part = eng->buf((size_t)c.heads * eng->max_chunks * 66 * 4);
        if (!eng->b_kc || !eng->b_vc || !eng->b_state || !eng->b_dx || !eng->b_dqkv || !eng->b_dq || !eng->b_dattn ||
            !eng->b_dact || !eng->b_logits || !eng->b_part || !eng->ensure_tokens(256)) {
            g_last_error = "No memory for the KV cache";
            delete eng;
            return nullptr;
        }
        std::memset(eng->b_state.contents, 0, sizeof(I3State));
        return eng;
    }
}

// info[0..11] = vis_dim, vis_layers, image_size, patch, scale, dim, layers, heads, kv_heads, ffn, vocab, max_ctx
int tf_idefics3_vlm_get_info(void* handle, int* info, int n) {
    if (!handle || !info) return -1;
    const Engine* e = static_cast<Engine*>(handle);
    const Config& c = e->cfg;
    int v[12] = {c.vis_dim, c.vis_layers, c.image_size, c.patch, c.scale, c.dim, c.layers, c.heads, c.kv_heads, c.ffn,
                 c.vocab, e->max_ctx};
    for (int i = 0; i < n && i < 12; ++i) info[i] = v[i];
    return 0;
}

// BF12 pool status: out[0] = matrices packed, out[1] = matrices total, out[2] = escapes.
int tf_idefics3_vlm_bf12_stats(void* handle, int* out) {
    @autoreleasepool {
        if (!handle || !out) return -1;
        Engine* e = static_cast<Engine*>(handle);
        e->ensure_bf12();
        int valid = 0, esc = 0;
        for (const auto& m : e->bf12.mats) { valid += m.valid ? 1 : 0; esc += m.valid ? m.n_esc : 0; }
        out[0] = valid;
        out[1] = (int)e->txt.size() * 4 + 1;
        out[2] = esc;
        return 0;
    }
}

int tf_idefics3_vlm_encode_images(void* handle, const float* pixel_values, int n_tiles, float* out_post,
                                  float* out_embeds, int interactive, double* out_ms) {
    @autoreleasepool {
        if (!handle || !pixel_values) { g_last_error = "Null argument"; return -1; }
        double t0 = now_ms();
        bool ok = static_cast<Engine*>(handle)->encode_images(pixel_values, n_tiles, out_post, out_embeds, interactive != 0);
        if (out_ms) *out_ms = now_ms() - t0;
        return ok ? 0 : -1;
    }
}

int tf_idefics3_vlm_clear_images(void* handle) {
    if (!handle) return -1;
    static_cast<Engine*>(handle)->n_img_rows = 0;
    return 0;
}

int tf_idefics3_vlm_prefill(void* handle, const int* ids, int n_ids, int stop_layer, float* out_logits,
                            float* out_hidden, int interactive, double* out_ms) {
    @autoreleasepool {
        if (!handle || !ids) { g_last_error = "Null argument"; return -1; }
        double t0 = now_ms();
        bool ok = static_cast<Engine*>(handle)->prefill(ids, n_ids, stop_layer, out_logits, out_hidden, interactive != 0);
        if (out_ms) *out_ms = now_ms() - t0;
        return ok ? 0 : -1;
    }
}

int tf_idefics3_vlm_step(void* handle, int token, int quant, float* out_logits) {
    @autoreleasepool {
        if (!handle || !out_logits || quant < 0 || quant > 2) { g_last_error = "Invalid argument"; return -1; }
        return static_cast<Engine*>(handle)->step_logits(token, quant, out_logits) ? 0 : -1;
    }
}

// Logits of the last decoded position (after generate / step / prefill).
int tf_idefics3_vlm_last_logits(void* handle, float* out_logits) {
    if (!handle || !out_logits) { g_last_error = "Invalid argument"; return -1; }
    Engine* e = static_cast<Engine*>(handle);
    std::memcpy(out_logits, e->b_logits.contents, (size_t)e->cfg.vocab * 4);
    return 0;
}

// sample_cfg: do_sample, top_k, steps_per_cb, interactive; fparams: temperature, top_p; seed (64-bit)
int tf_idefics3_vlm_generate(void* handle, int max_new, int quant, const int* sample_cfg, const float* fparams,
                             unsigned long long seed, const int* eos_ids, int n_eos, int* out_tokens, int* out_n,
                             double* out_ms) {
    @autoreleasepool {
        if (!handle || !out_tokens || !out_n || !sample_cfg || !fparams || quant < 0 || quant > 2 || n_eos < 0 ||
            n_eos > kMaxEos || (n_eos > 0 && !eos_ids)) {
            g_last_error = "Invalid argument";
            return -1;
        }
        I3State init{};
        init.do_sample = sample_cfg[0] ? 1 : 0;
        init.top_k = std::max(0, sample_cfg[1]);
        init.temperature = fparams[0];
        init.top_p = std::min(1.0f, std::max(0.0f, fparams[1]));
        init.seed_lo = (uint32_t)(seed & 0xffffffffULL);
        init.seed_hi = (uint32_t)(seed >> 32);
        init.n_eos = n_eos;
        for (int i = 0; i < n_eos; ++i) init.eos[i] = eos_ids[i];
        double t0 = now_ms();
        bool ok = static_cast<Engine*>(handle)->generate(max_new, quant, init, sample_cfg[2], sample_cfg[3] != 0, out_tokens, out_n);
        if (out_ms) *out_ms = now_ms() - t0;
        return ok ? 0 : -1;
    }
}

} // extern "C"
