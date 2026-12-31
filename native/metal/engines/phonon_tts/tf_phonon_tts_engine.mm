// SPDX-License-Identifier: MIT
// tinyfused bare-Metal phonon_tts engine (gradium/phonon-31m-en, 24 kHz streaming TTS).
// Zero PyTorch / MLX / CoreML / ONNX dependencies: Metal + Foundation only.
//
// Pipeline per audio frame (12.5 Hz, 1920 samples), encoded into ONE command buffer:
//   flow LM step (6 pre-LN causal RoPE layers, GEMV decode) -> EOS logit
//   1-step LSD flow head (adaLN residual MLP, z + v(z | h))
//   Mimi decoder chunk (latent proj + depthwise upsample, 2-layer windowed transformer, SEANet)
// Decode GEMVs run FP16, BF12 (device-packed at load) or group-32 int8 weights; prefill and the
// Mimi decoder use the tiled simdgroup GEMM on FP16 weights with FP32 activations.

#import "tf_metal_core.h"
#include "engines/tf_phonon_frames.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" {
struct PhononInfo {
    int32_t d_model;
    int32_t num_layers;
    int32_t vocab_size;
    int32_t latent_dim;
    int32_t voice_dim;
    int32_t default_voice_frames;
    int32_t frame_size;
    int32_t sample_rate;
    int32_t max_ctx;
    int32_t max_chunk_frames;
    int32_t precision;          // 0 fp16, 1 bf12, 2 q8
    int32_t bf12_matrices;      // decode matrices served from BF12 planes
    int32_t audio_bos_token_id;
    int32_t pad0;
    float eos_threshold;
    float temperature;
};
}

namespace {

static thread_local std::string g_last_error;

constexpr int PREC_F16 = 0;
constexpr int PREC_BF12 = 1;
constexpr int PREC_Q8 = 2;
constexpr int ACT_NONE = 0;
constexpr int ACT_GELU = 1;
constexpr int ACT_SILU = 2;
constexpr int kMaxChunk = 16;   // Mimi frames per command buffer
constexpr int kSlots = phonon::max_running;  // of noise, latent and EOS logit, one per running frame
constexpr int kMimiRing = 512;  // Mimi KV ring slots (>= window - 1 + kMaxChunk * stride)
constexpr int kHeadDim = 64;
// Mimi ph_gemm split-K chunk (multiple of the 32-wide k-tile). A function of K only, so a Mimi chunk of F frames
// sums every output element in the same order for any F. The flow-LM prefill (large M) does not split (0).
constexpr int kGemmKChunk = 128;

struct GemmP { int M, N, K, lda, ldy, ldr, act_in, act_out, has_bias, has_res, has_scale, kchunk, splits, pad0; };
struct LnP { int M, D, ldx, ldy; float eps; int has_affine, has_mod, pad0; };
struct RopeP { int M, D, pos0, cap; };
struct AttnP { int M, D, H, pos0, cap, window; float scale; int pad0; };
struct EmbedP { int n_text, D, row0, vocab; };
struct MimiInP { int F, C, L, S; };
struct CarryDesc { uint32_t src, dst, n, pad0; };
struct ConvOutP { int T, Cin, K; float bias; };

static uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

struct Cfg {
    int D = 0, H = 0, L = 0, F = 0, V = 0, voice_dim = 0, latent = 0;
    float theta = 10000.0f, eps = 1e-5f;
    int fdepth = 0, fdim = 0;
    float feps = 1e-6f;
    int mD = 0, mH = 0, mL = 0, mF = 0, mwin = 0;
    float mtheta = 10000.0f;
    std::vector<int> ratios;
    int nfilt = 0, mkernel = 0, mlast = 0, mres = 0, compress = 0, stride = 0, frame = 0, sr = 0;
    int voice_frames = 0, bos_id = 4;
    float eos_thr = 4.0f, temperature = 0.3f;
};

// A device buffer plus byte offset
struct Ref {
    id<MTLBuffer> buf = nil;
    NSUInteger off = 0;
};

// One weight matrix [N, K] in its stored variants (byte offsets into the mapped .tfw)
struct Mat {
    NSUInteger f16 = 0, q8 = 0, s8 = 0;
    int N = 0, K = 0;
    int pool = -1;  // index into the BF12 pool
};

struct TfLayer {
    NSUInteger ln1_w = 0, ln1_b = 0, ln2_w = 0, ln2_b = 0, ls1 = 0, ls2 = 0;
    Mat qkv, out, fc1, fc2;
    id<MTLBuffer> kc = nil, vc = nil;
};

struct FlowBlock {
    NSUInteger ln_w = 0, ln_b = 0, fc1_b = 0, fc2_b = 0;
    Mat fc1, fc2;
};

struct Stage {
    int r = 0, cin = 0, cout = 0;
    Mat up, res1, res2;
    NSUInteger up_b = 0, res1_b = 0, res2_b = 0;
    NSUInteger in_off = 0, x_off = 0, t_off = 0;  // float offsets in the Mimi arena
};

// Transformer scratch for M rows
struct TfScratch {
    id<MTLBuffer> a = nil, qkv = nil, o = nil, ff = nil;
    int rows = 0;
};

struct Epi {
    Ref bias, res, scale;
    int ldr = 0;
    int act = ACT_NONE;
};

struct Engine {
    tfmetal::Context ctx;
    tfmetal::MappedWeights weights;
    Cfg cfg;
    std::unordered_map<std::string, NSUInteger> offsets;
    mutable std::string missing_key;
    mutable std::string bounds_err;
    int precision = PREC_F16;
    int max_ctx = 0;

    id<MTLComputePipelineState> pso_gemm = nil, pso_gemv_f16 = nil, pso_gemv_q8 = nil, pso_gemv_bf12 = nil;
    id<MTLComputePipelineState> pso_pack = nil, pso_ln = nil, pso_rope = nil, pso_attn = nil, pso_embed = nil;
    id<MTLComputePipelineState> pso_eos = nil, pso_denorm = nil, pso_mimi_in = nil, pso_carry = nil, pso_conv_out = nil;
    id<MTLComputePipelineState> pso_gemm_reduce = nil;

    tfmetal::Bf12Pool pool;
    int bf12_mats = 0;

    // weights
    NSUInteger text_emb = 0, voice_proj = 0, cond = 0, bos = 0, out_norm_w = 0, out_norm_b = 0;
    NSUInteger eos_w = 0, eos_b = 0, emb_mean = 0, emb_std = 0, voice_default = 0;
    Mat latent_proj;
    std::vector<TfLayer> lm;
    Mat f_in, f_cond, f_ada, f_final;
    NSUInteger f_in_b = 0, f_cond_b = 0, f_ada_b = 0, f_final_b = 0;
    std::vector<FlowBlock> fblocks;
    NSUInteger m_in_proj = 0, m_up = 0, m_conv0_b = 0, m_out = 0;
    Mat m_conv0;
    float m_out_bias = 0.0f;
    std::vector<TfLayer> mimi;
    std::vector<Stage> stages;

    // activations
    id<MTLBuffer> b_dummy = nil, b_invf = nil, b_minvf = nil;
    id<MTLBuffer> b_x = nil, b_h = nil, b_eos = nil, b_lat = nil, b_z = nil;
    id<MTLBuffer> b_fx = nil, b_fa = nil, b_ft = nil, b_fc = nil, b_mod = nil;
    TfScratch dec, pre, msc;
    id<MTLBuffer> b_pre_x = nil, b_ids = nil, b_voice = nil;
    int pre_rows = 0, voice_rows = 0;
    id<MTLBuffer> b_arena = nil, b_carry = nil;
    id<MTLBuffer> b_part = nil;  // split-K partial sums, sized by a create-time sizing pass over every chunk size
    size_t part_need = 0;        // floats: largest split-K workspace any encoded Mimi GEMM asked for
    bool sizing = false;         // gemm() records part_need and encodes nothing
    bool encode_failed = false;  // an encode helper refused a dispatch; g_last_error holds the reason
    NSUInteger attn_threads = 0; // ph_attn threadgroup size (its max_total_threads_per_threadgroup)
    NSUInteger a_den_hist = 0, a_den = 0, a_c0 = 0, a_fin = 0, a_audio = 0;
    std::vector<std::pair<NSUInteger, NSUInteger>> hist_regions;  // (float offset, count) zeroed on reset

    // generation state
    int pos = 0;
    int step_idx = 0;
    int slot = 0;  // of the last frame in b_z, b_lat and b_eos
    bool prefilled = false;
    int mimi_pos = 0;

    NSUInteger req(const std::string& k, size_t nbytes) const {
        size_t off = tfmetal::tfw_require(offsets, k, missing_key);
        if (!missing_key.empty()) return 0;
        if (!tfmetal::tfw_range_ok(weights, off, nbytes)) {
            if (bounds_err.empty()) bounds_err = "Tensor '" + k + "' exceeds mapped .tfw file size";
            return 0;
        }
        return (NSUInteger)off;
    }

    Mat req_mat(const std::string& k, int N, int K, bool quant) const {
        Mat m;
        m.N = N;
        m.K = K;
        size_t nk = (size_t)N * (size_t)K;
        m.f16 = req(quant ? k + ".f16" : k, nk * 2);
        if (quant) {
            m.q8 = req(k + ".q8", nk);
            m.s8 = req(k + ".s8", nk / 32 * 2);
        }
        return m;
    }

    Ref w(NSUInteger off) const { return Ref{weights.buf, off}; }

    int next_slot() const { return step_idx > 0 ? (slot + 1) % kSlots : slot; }  // frame 0 uses the prefill's EOS logit
    size_t latent_at(int s) const { return (size_t)s * (((size_t)cfg.latent + 63) / 64 * 64); }  // floats
    float* host_latent(id<MTLBuffer> b, int s) const { return (float*)b.contents + latent_at(s); }
    float host_eos() const { return ((const float*)b_eos.contents)[slot]; }
};

// ---------------------------------------------------------------------------
// Manifest
// ---------------------------------------------------------------------------
static bool parse_manifest(const std::string& json_path, Cfg& cfg,
                           std::unordered_map<std::string, NSUInteger>& offsets, std::string& err) {
    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:json_path.c_str()]];
        if (!data) {
            err = "Failed to read manifest: " + json_path;
            return false;
        }
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![root isKindOfClass:[NSDictionary class]]) {
            err = "Invalid JSON in manifest: " + json_path;
            return false;
        }
        NSDictionary* c = root[@"config"];
        NSDictionary* t = root[@"offsets"];
        if (![c isKindOfClass:[NSDictionary class]] || ![t isKindOfClass:[NSDictionary class]]) {
            err = "Manifest missing config or offsets table";
            return false;
        }
        auto gi = [&](NSString* k) -> int {
            id v = c[k];
            return [v isKindOfClass:[NSNumber class]] ? [v intValue] : 0;
        };
        auto gf = [&](NSString* k, float def) -> float {
            id v = c[k];
            return [v isKindOfClass:[NSNumber class]] ? [v floatValue] : def;
        };
        cfg.D = gi(@"d_model");
        cfg.H = gi(@"num_heads");
        cfg.L = gi(@"num_layers");
        cfg.F = gi(@"ffn_dim");
        cfg.V = gi(@"vocab_size");
        cfg.voice_dim = gi(@"voice_dim");
        cfg.latent = gi(@"latent_dim");
        cfg.theta = gf(@"rope_theta", 10000.0f);
        cfg.eps = gf(@"ln_eps", 1e-5f);
        cfg.fdepth = gi(@"flow_depth");
        cfg.fdim = gi(@"flow_dim");
        cfg.feps = gf(@"flow_ln_eps", 1e-6f);
        cfg.mD = gi(@"mimi_dim");
        cfg.mH = gi(@"mimi_heads");
        cfg.mL = gi(@"mimi_layers");
        cfg.mF = gi(@"mimi_ffn_dim");
        cfg.mwin = gi(@"mimi_window");
        cfg.mtheta = gf(@"mimi_rope_theta", 10000.0f);
        cfg.nfilt = gi(@"mimi_n_filters");
        cfg.mkernel = gi(@"mimi_kernel");
        cfg.mlast = gi(@"mimi_last_kernel");
        cfg.mres = gi(@"mimi_res_kernel");
        cfg.compress = gi(@"mimi_compress");
        cfg.stride = gi(@"latent_stride");
        cfg.frame = gi(@"frame_size");
        cfg.sr = gi(@"sample_rate");
        cfg.voice_frames = gi(@"default_voice_frames");
        cfg.bos_id = gi(@"audio_bos_token_id");
        cfg.eos_thr = gf(@"eos_threshold", 4.0f);
        cfg.temperature = gf(@"temperature", 0.3f);
        NSArray* ratios = c[@"mimi_ratios"];
        if ([ratios isKindOfClass:[NSArray class]]) {
            for (id r in ratios) {
                if ([r isKindOfClass:[NSNumber class]]) cfg.ratios.push_back([r intValue]);
            }
        }
        for (NSString* key in t) {
            id v = t[key];
            if ([key isKindOfClass:[NSString class]] && [v isKindOfClass:[NSNumber class]]) {
                long long o = [v longLongValue];
                if (o >= 0) offsets[std::string([key UTF8String])] = (NSUInteger)o;
            }
        }
        return true;
    }
}

static bool cfg_supported(const Cfg& c, std::string& err) {
    int up = c.stride;
    for (int r : c.ratios) up *= r;
    bool ok = c.D > 0 && c.D % 64 == 0 && c.H * kHeadDim == c.D && c.L > 0 && c.F > 0 && c.F % 32 == 0 &&
              c.V > 0 && c.voice_dim > 0 && c.voice_dim % 32 == 0 && c.latent == 32 && c.fdepth > 0 &&
              c.fdim > 0 && c.fdim % 32 == 0 && c.mD > 0 && c.mH * kHeadDim == c.mD && c.mL > 0 && c.mF > 0 &&
              c.mwin > 0 && c.mwin - 1 + kMaxChunk * c.stride <= kMimiRing && c.ratios.size() == 3 &&
              c.nfilt > 0 && c.mkernel > 1 && c.mlast > 1 && c.mres == 3 && c.compress == 2 && c.stride > 0 &&
              up == c.frame && c.mlast - 1 <= 2 && c.mkernel - 1 <= c.stride &&
              (c.mD >> c.ratios.size()) == c.nfilt && c.mD % (1 << (c.ratios.size() + 1)) == 0;
    if (!ok) err = "Unsupported phonon_tts config in manifest";
    return ok;
}

// ---------------------------------------------------------------------------
// Encoding helpers
// ---------------------------------------------------------------------------
static void set_buf(id<MTLComputeCommandEncoder> e, const Ref& r, NSUInteger idx, id<MTLBuffer> dummy) {
    [e setBuffer:(r.buf ? r.buf : dummy) offset:(r.buf ? r.off : 0) atIndex:idx];
}

static Ref at(id<MTLBuffer> b, NSUInteger float_off) { return Ref{b, float_off * 4}; }

static void bind_epi(Engine& g, id<MTLComputeCommandEncoder> e, const Epi& ep, GemmP& p) {
    p.has_bias = ep.bias.buf ? 1 : 0;
    p.has_res = ep.res.buf ? 1 : 0;
    p.has_scale = ep.scale.buf ? 1 : 0;
    p.ldr = ep.ldr;
    p.act_out = ep.act;
    set_buf(e, ep.bias, 2, g.b_dummy);
    set_buf(e, ep.res, 3, g.b_dummy);
    set_buf(e, ep.scale, 4, g.b_dummy);
}

// Y[M, N] (row stride ldy) = epi(act_in(A)[M, K] (row stride lda) x W^T), FP16 weights
// kchunk > 0 splits K into chunks of kchunk (partials + ph_gemm_reduce); 0 runs one pass over K
static void gemm(Engine& g, id<MTLComputeCommandEncoder> e, Ref A, int lda, int M, const Mat& W, int act_in,
                 const Epi& ep, Ref Y, int ldy, int kchunk) {
    GemmP p{};
    p.M = M;
    p.N = W.N;
    p.K = W.K;
    p.lda = lda;
    p.ldy = ldy;
    p.act_in = act_in;
    p.kchunk = kchunk > 0 ? kchunk : W.K;
    p.splits = (W.K + p.kchunk - 1) / p.kchunk;
    if (p.splits > 1) {
        const size_t need = (size_t)p.splits * (size_t)M * (size_t)W.N;
        g.part_need = std::max(g.part_need, need);
        if (g.sizing) return;
        if (!g.b_part || need * 4 > g.b_part.length) {
            // unreachable when the sizing pass covered every chunk size; fail loudly instead of overrunning
            g_last_error = "split-K workspace too small for a Mimi GEMM";
            g.encode_failed = true;
            return;
        }
    } else if (g.sizing) {
        return;
    }
    [e setComputePipelineState:g.pso_gemm];
    set_buf(e, A, 0, g.b_dummy);
    [e setBuffer:g.weights.buf offset:W.f16 atIndex:1];
    bind_epi(g, e, ep, p);
    set_buf(e, Y, 5, g.b_dummy);
    [e setBytes:&p length:sizeof(p) atIndex:6];
    [e setBuffer:(p.splits > 1 ? g.b_part : g.b_dummy) offset:0 atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(W.N + 31) / 32, (NSUInteger)(M + 31) / 32, (NSUInteger)p.splits)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (p.splits > 1) {
        [e setComputePipelineState:g.pso_gemm_reduce];
        [e setBuffer:g.b_part offset:0 atIndex:0];
        [e dispatchThreads:MTLSizeMake((NSUInteger)M * (NSUInteger)W.N, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

// y[N] = epi(W x) in the engine precision (falls back to FP16 when a variant is unavailable)
static void gemv(Engine& g, id<MTLComputeCommandEncoder> e, Ref X, const Mat& W, const Epi& ep, Ref Y) {
    GemmP p{};
    p.M = 1;
    p.N = W.N;
    p.K = W.K;
    p.lda = W.K;
    p.ldy = W.N;
    set_buf(e, X, 0, g.b_dummy);
    bind_epi(g, e, ep, p);
    set_buf(e, Y, 5, g.b_dummy);
    const tfmetal::Bf12Matrix* bm =
        (g.precision == PREC_BF12 && W.pool >= 0 && W.pool < (int)g.pool.mats.size() && g.pool.mats[W.pool].valid)
            ? &g.pool.mats[W.pool]
            : nullptr;
    if (bm) {
        [e setComputePipelineState:g.pso_gemv_bf12];
        [e setBuffer:g.pool.b_hi8 offset:bm->hi8_off atIndex:1];
        [e setBuffer:g.pool.b_lo4 offset:bm->lo4_off atIndex:7];
        [e setBuffer:(g.pool.b_esc_ptr ? g.pool.b_esc_ptr : g.b_dummy) offset:(g.pool.b_esc_ptr ? bm->esc_ptr_off : 0)
              atIndex:8];
        [e setBuffer:(g.pool.b_esc_col ? g.pool.b_esc_col : g.b_dummy) offset:(g.pool.b_esc_col ? bm->esc_col_off : 0)
              atIndex:9];
        [e setBuffer:(g.pool.b_esc_val ? g.pool.b_esc_val : g.b_dummy) offset:(g.pool.b_esc_val ? bm->esc_val_off : 0)
              atIndex:10];
        int n_esc = bm->n_esc;
        [e setBytes:&n_esc length:sizeof(n_esc) atIndex:11];
    } else if (g.precision == PREC_Q8 && W.q8 != 0) {
        [e setComputePipelineState:g.pso_gemv_q8];
        [e setBuffer:g.weights.buf offset:W.q8 atIndex:1];
        [e setBuffer:g.weights.buf offset:W.s8 atIndex:7];
    } else {
        [e setComputePipelineState:g.pso_gemv_f16];
        [e setBuffer:g.weights.buf offset:W.f16 atIndex:1];
    }
    [e setBytes:&p length:sizeof(p) atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(W.N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// LayerNorm of M rows; optional affine (w, b) and adaLN modulation (shift, scale)
static void layernorm(Engine& g, id<MTLComputeCommandEncoder> e, Ref X, int M, int D, float eps, Ref w, Ref b,
                      Ref shift, Ref scale, Ref Y) {
    LnP p{M, D, D, D, eps, w.buf ? 1 : 0, shift.buf ? 1 : 0, 0};
    [e setComputePipelineState:g.pso_ln];
    set_buf(e, X, 0, g.b_dummy);
    set_buf(e, w, 1, g.b_dummy);
    set_buf(e, b, 2, g.b_dummy);
    set_buf(e, shift, 3, g.b_dummy);
    set_buf(e, scale, 4, g.b_dummy);
    set_buf(e, Y, 5, g.b_dummy);
    [e setBytes:&p length:sizeof(p) atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

struct AttnSpec {
    int pos0 = 0, cap = 0, window = 0;
    id<MTLBuffer> invf = nil;
};

// One pre-LN transformer layer over M rows of X (in place). M == 1 uses the precision GEMVs.
static void tf_layer(Engine& g, id<MTLComputeCommandEncoder> e, const TfLayer& L, Ref X, int M, int D, int H,
                     float eps, const AttnSpec& as, const TfScratch& s, int kchunk) {
    Ref A{s.a, 0}, QKV{s.qkv, 0}, O{s.o, 0}, FF{s.ff, 0};
    auto mm = [&](Ref in, const Mat& W, const Epi& ep, Ref out) {
        if (M == 1) {
            gemv(g, e, in, W, ep, out);
        } else {
            gemm(g, e, in, W.K, M, W, 0, ep, out, W.N, kchunk);
        }
    };
    layernorm(g, e, X, M, D, eps, g.w(L.ln1_w), g.w(L.ln1_b), Ref{}, Ref{}, A);
    mm(A, L.qkv, Epi{}, QKV);

    RopeP rp{M, D, as.pos0, as.cap};
    [e setComputePipelineState:g.pso_rope];
    [e setBuffer:s.qkv offset:0 atIndex:0];
    [e setBuffer:L.kc offset:0 atIndex:1];
    [e setBuffer:L.vc offset:0 atIndex:2];
    [e setBuffer:as.invf offset:0 atIndex:3];
    [e setBytes:&rp length:sizeof(rp) atIndex:4];
    [e dispatchThreads:MTLSizeMake((NSUInteger)D / 2, (NSUInteger)M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    AttnP ap{M, D, H, as.pos0, as.cap, as.window, 1.0f / std::sqrt((float)kHeadDim), 0};
    [e setComputePipelineState:g.pso_attn];
    [e setBuffer:s.qkv offset:0 atIndex:0];
    [e setBuffer:L.kc offset:0 atIndex:1];
    [e setBuffer:L.vc offset:0 atIndex:2];
    [e setBuffer:s.o offset:0 atIndex:3];
    [e setBytes:&ap length:sizeof(ap) atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(M * H), 1, 1) threadsPerThreadgroup:MTLSizeMake(g.attn_threads, 1, 1)];

    Epi res1;
    res1.res = X;
    res1.ldr = D;
    if (L.ls1) res1.scale = g.w(L.ls1);
    mm(O, L.out, res1, X);

    layernorm(g, e, X, M, D, eps, g.w(L.ln2_w), g.w(L.ln2_b), Ref{}, Ref{}, A);
    Epi up;
    up.act = ACT_GELU;
    mm(A, L.fc1, up, FF);
    Epi res2;
    res2.res = X;
    res2.ldr = D;
    if (L.ls2) res2.scale = g.w(L.ls2);
    mm(FF, L.fc2, res2, X);
}

static void eos_logit(Engine& g, id<MTLComputeCommandEncoder> e) {
    int D = g.cfg.D;
    [e setComputePipelineState:g.pso_eos];
    [e setBuffer:g.b_h offset:0 atIndex:0];
    [e setBuffer:g.weights.buf offset:g.eos_w atIndex:1];
    [e setBuffer:g.weights.buf offset:g.eos_b atIndex:2];
    [e setBuffer:g.b_eos offset:(NSUInteger)g.slot * 4 atIndex:3];
    [e setBytes:&D length:sizeof(D) atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

// One flow-LM decode step on the latent of slot `from`: h, EOS
static void lm_step(Engine& g, id<MTLComputeCommandEncoder> e, int from) {
    const Cfg& c = g.cfg;
    Epi ep;
    ep.bias = g.w(g.cond);
    gemv(g, e, at(g.b_lat, g.latent_at(from)), g.latent_proj, ep, Ref{g.b_x, 0});
    AttnSpec as{g.pos, g.max_ctx, 0, g.b_invf};
    for (const TfLayer& L : g.lm) tf_layer(g, e, L, Ref{g.b_x, 0}, 1, c.D, c.H, c.eps, as, g.dec, 0);
    layernorm(g, e, Ref{g.b_x, 0}, 1, c.D, c.eps, g.w(g.out_norm_w), g.w(g.out_norm_b), Ref{}, Ref{}, Ref{g.b_h, 0});
    eos_logit(g, e);
}

// 1-step LSD flow head: b_lat = z + v(z | h)
static void flow_step(Engine& g, id<MTLComputeCommandEncoder> e) {
    const Cfg& c = g.cfg;
    const int FD = c.fdim;
    Ref fx{g.b_fx, 0}, fa{g.b_fa, 0}, ft{g.b_ft, 0}, fc{g.b_fc, 0}, z = at(g.b_z, g.latent_at(g.slot));
    Epi in_ep;
    in_ep.bias = g.w(g.f_in_b);
    gemv(g, e, z, g.f_in, in_ep, fx);
    Epi cond_ep;
    cond_ep.bias = g.w(g.f_cond_b);
    cond_ep.act = ACT_SILU;
    gemv(g, e, Ref{g.b_h, 0}, g.f_cond, cond_ep, fc);
    Epi ada_ep;
    ada_ep.bias = g.w(g.f_ada_b);
    gemv(g, e, fc, g.f_ada, ada_ep, Ref{g.b_mod, 0});
    for (int b = 0; b < c.fdepth; ++b) {
        const FlowBlock& B = g.fblocks[(size_t)b];
        NSUInteger m0 = (NSUInteger)b * 3 * FD;
        layernorm(g, e, fx, 1, FD, c.feps, g.w(B.ln_w), g.w(B.ln_b), at(g.b_mod, m0), at(g.b_mod, m0 + FD), fa);
        Epi e1;
        e1.bias = g.w(B.fc1_b);
        e1.act = ACT_SILU;
        gemv(g, e, fa, B.fc1, e1, ft);
        Epi e2;
        e2.bias = g.w(B.fc2_b);
        e2.res = fx;
        e2.ldr = FD;
        e2.scale = at(g.b_mod, m0 + 2 * FD);
        gemv(g, e, ft, B.fc2, e2, fx);
    }
    NSUInteger mf = (NSUInteger)c.fdepth * 3 * FD;
    layernorm(g, e, fx, 1, FD, c.feps, Ref{}, Ref{}, at(g.b_mod, mf), at(g.b_mod, mf + FD), fa);
    Epi fin;
    fin.bias = g.w(g.f_final_b);
    fin.res = z;
    fin.ldr = c.latent;
    gemv(g, e, fa, g.f_final, fin, at(g.b_lat, g.latent_at(g.slot)));
}

// The next latent. Moves to its slot; the caller advances pos and step_idx.
static void frame_step(Engine& g, id<MTLComputeCommandEncoder> e) {
    const int from = g.slot;
    g.slot = g.next_slot();
    if (g.step_idx > 0) lm_step(g, e, from);
    flow_step(g, e);
}

// Denormalise n latent rows: arena[den + i] = src[i] * std + mean
static void denorm(Engine& g, id<MTLComputeCommandEncoder> e, Ref src, int n_frames) {
    int n = n_frames * g.cfg.latent;
    [e setComputePipelineState:g.pso_denorm];
    set_buf(e, src, 0, g.b_dummy);
    [e setBuffer:g.weights.buf offset:g.emb_std atIndex:1];
    [e setBuffer:g.weights.buf offset:g.emb_mean atIndex:2];
    [e setBuffer:g.b_arena offset:g.a_den * 4 atIndex:3];
    [e setBytes:&n length:sizeof(n) atIndex:4];
    [e dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

// Mimi decoder on F denormalised latents already in arena[den]; audio -> arena[audio]
static void mimi_chunk(Engine& g, id<MTLComputeCommandEncoder> e, int F) {
    const Cfg& c = g.cfg;
    const int D = c.mD, S = c.stride, hist0 = c.mkernel - 1;
    int T = F * S;

    MimiInP mp{F, D, c.latent, S};
    [e setComputePipelineState:g.pso_mimi_in];
    [e setBuffer:g.b_arena offset:g.a_den * 4 atIndex:0];
    [e setBuffer:g.b_arena offset:g.a_den_hist * 4 atIndex:1];
    [e setBuffer:g.weights.buf offset:g.m_in_proj atIndex:2];
    [e setBuffer:g.weights.buf offset:g.m_up atIndex:3];
    [e setBuffer:g.b_arena offset:(g.a_c0 + (NSUInteger)hist0 * D) * 4 atIndex:4];
    [e setBytes:&mp length:sizeof(mp) atIndex:5];
    [e dispatchThreads:MTLSizeMake((NSUInteger)D, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    Ref X = at(g.b_arena, g.a_c0 + (NSUInteger)hist0 * D);
    AttnSpec as{g.mimi_pos, kMimiRing, c.mwin, g.b_minvf};
    for (const TfLayer& L : g.mimi) tf_layer(g, e, L, X, T, D, c.mH, c.eps, as, g.msc, kGemmKChunk);

    Epi e0;
    e0.bias = g.w(g.m_conv0_b);
    gemm(g, e, at(g.b_arena, g.a_c0), D, T, g.m_conv0, 0, e0, at(g.b_arena, g.stages[0].in_off + (NSUInteger)D), D,
         kGemmKChunk);

    for (size_t s = 0; s < g.stages.size(); ++s) {
        const Stage& st = g.stages[s];
        Epi eu;
        eu.bias = g.w(st.up_b);
        gemm(g, e, at(g.b_arena, st.in_off), st.cin, T, st.up, 1, eu,
             at(g.b_arena, st.x_off + 2 * (NSUInteger)st.cout), st.r * st.cout, kGemmKChunk);
        T *= st.r;
        Epi e1;
        e1.bias = g.w(st.res1_b);
        gemm(g, e, at(g.b_arena, st.x_off), st.cout, T, st.res1, 1, e1, at(g.b_arena, st.t_off), st.cout / 2,
             kGemmKChunk);
        Epi e2;
        e2.bias = g.w(st.res2_b);
        e2.res = at(g.b_arena, st.x_off + 2 * (NSUInteger)st.cout);
        e2.ldr = st.cout;
        NSUInteger next = (s + 1 < g.stages.size()) ? g.stages[s + 1].in_off + (NSUInteger)st.cout
                                                     : g.a_fin + 2 * (NSUInteger)st.cout;
        gemm(g, e, at(g.b_arena, st.t_off), st.cout / 2, T, st.res2, 1, e2, at(g.b_arena, next), st.cout,
             kGemmKChunk);
    }

    ConvOutP cp{T, c.nfilt, c.mlast * c.nfilt, g.m_out_bias};
    [e setComputePipelineState:g.pso_conv_out];
    [e setBuffer:g.b_arena offset:g.a_fin * 4 atIndex:0];
    [e setBuffer:g.weights.buf offset:g.m_out atIndex:1];
    [e setBuffer:g.b_arena offset:g.a_audio * 4 atIndex:2];
    [e setBytes:&cp length:sizeof(cp) atIndex:3];
    [e dispatchThreads:MTLSizeMake((NSUInteger)T * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    NSUInteger n_desc = 0, max_n = 0;
    const CarryDesc* descs = (const CarryDesc*)g.b_carry.contents + (size_t)(F - 1) * kMaxChunk;
    while (n_desc < (NSUInteger)kMaxChunk && descs[n_desc].n != 0) {
        max_n = std::max<NSUInteger>(max_n, descs[n_desc].n);
        ++n_desc;
    }
    [e setComputePipelineState:g.pso_carry];
    [e setBuffer:g.b_arena offset:0 atIndex:0];
    [e setBuffer:g.b_carry offset:(NSUInteger)(F - 1) * kMaxChunk * sizeof(CarryDesc) atIndex:1];
    [e dispatchThreads:MTLSizeMake(max_n, n_desc, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    g.mimi_pos += F * S;
}

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------
static id<MTLBuffer> new_buf(Engine& g, NSUInteger bytes, bool shared) {
    return [g.ctx.device newBufferWithLength:std::max<NSUInteger>(bytes, 16)
                                     options:(shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate)];
}

static bool alloc_scratch(Engine& g, TfScratch& s, int rows, int D, int F) {
    s.rows = rows;
    s.a = new_buf(g, (NSUInteger)rows * D * 4, false);
    s.qkv = new_buf(g, (NSUInteger)rows * 3 * D * 4, false);
    s.o = new_buf(g, (NSUInteger)rows * D * 4, false);
    s.ff = new_buf(g, (NSUInteger)rows * F * 4, false);
    return s.a && s.qkv && s.o && s.ff;
}

static id<MTLBuffer> rope_table(Engine& g, float theta) {
    float inv[kHeadDim / 2];
    for (int i = 0; i < kHeadDim / 2; ++i) inv[i] = (float)std::pow((double)theta, -2.0 * i / kHeadDim);
    return [g.ctx.device newBufferWithBytes:inv length:sizeof(inv) options:MTLResourceStorageModeShared];
}

static void load_weights(Engine& g) {
    const Cfg& c = g.cfg;
    const int D = c.D, FD = c.fdim;
    g.text_emb = g.req("lm.text_emb", (size_t)c.V * D * 2);
    g.voice_proj = g.req("lm.voice_proj", (size_t)D * c.voice_dim * 2);
    g.latent_proj = g.req_mat("lm.latent_proj", D, c.latent, true);
    g.cond = g.req("lm.cond", (size_t)D * 4);
    g.bos = g.req("lm.bos_embed", (size_t)D * 4);
    g.out_norm_w = g.req("lm.out_norm_w", (size_t)D * 4);
    g.out_norm_b = g.req("lm.out_norm_b", (size_t)D * 4);
    g.eos_w = g.req("lm.eos_w", (size_t)D * 4);
    g.eos_b = g.req("lm.eos_b", 4);
    g.emb_mean = g.req("lm.emb_mean", (size_t)c.latent * 4);
    g.emb_std = g.req("lm.emb_std", (size_t)c.latent * 4);
    g.voice_default = g.req("voice.default", (size_t)c.voice_frames * c.voice_dim * 4);
    g.lm.resize((size_t)c.L);
    for (int i = 0; i < c.L; ++i) {
        TfLayer& L = g.lm[(size_t)i];
        std::string q = "lm.layer" + std::to_string(i) + ".";
        L.ln1_w = g.req(q + "ln1_w", (size_t)D * 4);
        L.ln1_b = g.req(q + "ln1_b", (size_t)D * 4);
        L.ln2_w = g.req(q + "ln2_w", (size_t)D * 4);
        L.ln2_b = g.req(q + "ln2_b", (size_t)D * 4);
        L.qkv = g.req_mat(q + "qkv", 3 * D, D, true);
        L.out = g.req_mat(q + "out", D, D, true);
        L.fc1 = g.req_mat(q + "fc1", c.F, D, true);
        L.fc2 = g.req_mat(q + "fc2", D, c.F, true);
    }
    g.f_in = g.req_mat("flow.in_proj", FD, c.latent, true);
    g.f_in_b = g.req("flow.in_proj_b", (size_t)FD * 4);
    g.f_cond = g.req_mat("flow.cond", FD, D, true);
    g.f_cond_b = g.req("flow.cond_b", (size_t)FD * 4);
    int n_ada = c.fdepth * 3 * FD + 2 * FD;
    g.f_ada = g.req_mat("flow.ada", n_ada, FD, true);
    g.f_ada_b = g.req("flow.ada_b", (size_t)n_ada * 4);
    g.f_final = g.req_mat("flow.final", c.latent, FD, true);
    g.f_final_b = g.req("flow.final_b", (size_t)c.latent * 4);
    g.fblocks.resize((size_t)c.fdepth);
    for (int b = 0; b < c.fdepth; ++b) {
        FlowBlock& B = g.fblocks[(size_t)b];
        std::string q = "flow.block" + std::to_string(b) + ".";
        B.ln_w = g.req(q + "ln_w", (size_t)FD * 4);
        B.ln_b = g.req(q + "ln_b", (size_t)FD * 4);
        B.fc1 = g.req_mat(q + "fc1", FD, FD, true);
        B.fc1_b = g.req(q + "fc1_b", (size_t)FD * 4);
        B.fc2 = g.req_mat(q + "fc2", FD, FD, true);
        B.fc2_b = g.req(q + "fc2_b", (size_t)FD * 4);
    }
    const int mD = c.mD;
    g.m_in_proj = g.req("mimi.in_proj", (size_t)mD * c.latent * 4);
    g.m_up = g.req("mimi.up", (size_t)mD * 2 * c.stride * 4);
    g.mimi.resize((size_t)c.mL);
    for (int i = 0; i < c.mL; ++i) {
        TfLayer& L = g.mimi[(size_t)i];
        std::string q = "mimi.layer" + std::to_string(i) + ".";
        L.ln1_w = g.req(q + "ln1_w", (size_t)mD * 4);
        L.ln1_b = g.req(q + "ln1_b", (size_t)mD * 4);
        L.ln2_w = g.req(q + "ln2_w", (size_t)mD * 4);
        L.ln2_b = g.req(q + "ln2_b", (size_t)mD * 4);
        L.ls1 = g.req(q + "ls1", (size_t)mD * 4);
        L.ls2 = g.req(q + "ls2", (size_t)mD * 4);
        L.qkv = g.req_mat(q + "qkv", 3 * mD, mD, false);
        L.out = g.req_mat(q + "out", mD, mD, false);
        L.fc1 = g.req_mat(q + "fc1", c.mF, mD, false);
        L.fc2 = g.req_mat(q + "fc2", mD, c.mF, false);
    }
    g.m_conv0 = g.req_mat("mimi.conv0", mD, c.mkernel * mD, false);
    g.m_conv0_b = g.req("mimi.conv0_b", (size_t)mD * 4);
    int cin = mD;
    g.stages.resize(c.ratios.size());
    for (size_t s = 0; s < c.ratios.size(); ++s) {
        Stage& st = g.stages[s];
        st.r = c.ratios[s];
        st.cin = cin;
        st.cout = cin / 2;
        std::string q = "mimi.stage" + std::to_string(s) + ".";
        st.up = g.req_mat(q + "up", st.r * st.cout, 2 * st.cin, false);
        st.up_b = g.req(q + "up_b", (size_t)st.r * st.cout * 4);
        st.res1 = g.req_mat(q + "res1", st.cout / 2, c.mres * st.cout, false);
        st.res1_b = g.req(q + "res1_b", (size_t)st.cout / 2 * 4);
        st.res2 = g.req_mat(q + "res2", st.cout, st.cout / 2, false);
        st.res2_b = g.req(q + "res2_b", (size_t)st.cout * 4);
        cin = st.cout;
    }
    g.m_out = g.req("mimi.out", (size_t)c.mlast * c.nfilt * 4);
    NSUInteger out_b = g.req("mimi.out_b", 4);
    if (g.missing_key.empty() && g.bounds_err.empty()) {
        std::memcpy(&g.m_out_bias, (const uint8_t*)g.weights.ptr + out_b, 4);
    }
}

// Mimi arena: every SEANet layer input keeps its causal history rows in front of the chunk rows
static bool alloc_mimi(Engine& g) {
    const Cfg& c = g.cfg;
    const int D = c.mD, hist0 = c.mkernel - 1, hres = c.mres - 1, hout = c.mlast - 1;
    NSUInteger off = 0;
    auto take = [&](NSUInteger n) {
        NSUInteger o = off;
        off += (n + 63) & ~(NSUInteger)63;
        return o;
    };
    int T = kMaxChunk * c.stride;
    g.a_den_hist = take((NSUInteger)c.latent);
    g.a_den = take((NSUInteger)kMaxChunk * c.latent);
    g.a_c0 = take((NSUInteger)(hist0 + T) * D);
    for (Stage& st : g.stages) {
        st.in_off = take((NSUInteger)(1 + T) * st.cin);
        T *= st.r;
        st.x_off = take((NSUInteger)(hres + T) * st.cout);
        st.t_off = take((NSUInteger)T * (st.cout / 2));
    }
    g.a_fin = take((NSUInteger)(hout + T) * c.nfilt);
    g.a_audio = take((NSUInteger)T);
    g.b_arena = new_buf(g, off * 4, true);

    g.hist_regions.clear();
    g.hist_regions.push_back({g.a_den_hist, (NSUInteger)c.latent});
    g.hist_regions.push_back({g.a_c0, (NSUInteger)hist0 * D});
    for (const Stage& st : g.stages) {
        g.hist_regions.push_back({st.in_off, (NSUInteger)st.cin});
        g.hist_regions.push_back({st.x_off, (NSUInteger)hres * st.cout});
    }
    g.hist_regions.push_back({g.a_fin, (NSUInteger)hout * c.nfilt});

    // carry descriptors per chunk size F: tail rows -> history rows
    std::vector<CarryDesc> descs((size_t)kMaxChunk * kMaxChunk, CarryDesc{0, 0, 0, 0});
    for (int F = 1; F <= kMaxChunk; ++F) {
        CarryDesc* d = descs.data() + (size_t)(F - 1) * kMaxChunk;
        int n = 0;
        auto add = [&](NSUInteger base, int hist, int rows, int ch) {
            d[n++] = CarryDesc{(uint32_t)(base + (NSUInteger)rows * ch), (uint32_t)base, (uint32_t)(hist * ch), 0};
        };
        d[n++] = CarryDesc{(uint32_t)(g.a_den + (NSUInteger)(F - 1) * c.latent), (uint32_t)g.a_den_hist,
                           (uint32_t)c.latent, 0};
        int rows = F * c.stride;
        add(g.a_c0, hist0, rows, D);
        for (const Stage& st : g.stages) {
            add(st.in_off, 1, rows, st.cin);
            rows *= st.r;
            add(st.x_off, hres, rows, st.cout);
        }
        add(g.a_fin, hout, rows, c.nfilt);
    }
    g.b_carry = [g.ctx.device newBufferWithBytes:descs.data()
                                          length:descs.size() * sizeof(CarryDesc)
                                         options:MTLResourceStorageModeShared];
    for (TfLayer& L : g.mimi) {
        L.kc = new_buf(g, (NSUInteger)kMimiRing * D * 4, false);
        L.vc = new_buf(g, (NSUInteger)kMimiRing * D * 4, false);
        if (!L.kc || !L.vc) return false;
    }
    return g.b_arena && g.b_carry && alloc_scratch(g, g.msc, kMaxChunk * c.stride, D, c.mF);
}

static void mimi_reset(Engine& g) {
    float* a = (float*)g.b_arena.contents;
    for (const auto& r : g.hist_regions) std::memset(a + r.first, 0, r.second * 4);
    g.mimi_pos = 0;
}

static bool build_bf12(Engine& g) {
    std::vector<Mat*> mats{&g.latent_proj, &g.f_in, &g.f_cond, &g.f_ada, &g.f_final};
    for (TfLayer& L : g.lm) {
        for (Mat* m : {&L.qkv, &L.out, &L.fc1, &L.fc2}) mats.push_back(m);
    }
    for (FlowBlock& B : g.fblocks) {
        mats.push_back(&B.fc1);
        mats.push_back(&B.fc2);
    }
    std::vector<tfmetal::Bf12Spec> specs;
    for (size_t i = 0; i < mats.size(); ++i) {
        tfmetal::Bf12Spec sp;
        sp.src_off = mats[i]->f16;
        sp.N = mats[i]->N;
        sp.K = mats[i]->K;
        specs.push_back(sp);
        mats[i]->pool = (int)i;
    }
    if (!tfmetal::pack_bf12_pool(g.ctx, g.pso_pack, g.weights.buf, specs, tfmetal::Bf12Policy::Rounded, g.pool)) {
        g_last_error = "BF12 weight packing failed: " + g.ctx.last_error;
        return false;
    }
    g.bf12_mats = 0;
    for (const auto& m : g.pool.mats) g.bf12_mats += m.valid ? 1 : 0;
    return true;
}

static bool ensure_rows(Engine& g, int P) {
    if (P <= g.pre_rows) return true;
    int rows = std::max(P, 64);
    const Cfg& c = g.cfg;
    g.b_pre_x = new_buf(g, (NSUInteger)rows * c.D * 4, false);
    g.b_ids = new_buf(g, (NSUInteger)rows * 4, true);
    if (!g.b_pre_x || !g.b_ids || !alloc_scratch(g, g.pre, rows, c.D, c.F)) {
        g.pre_rows = 0;
        g_last_error = "Failed to allocate prefill buffers";
        return false;
    }
    g.pre_rows = rows;
    return true;
}

// Records and commits a command buffer without waiting for it; nil if an encode helper refused.
template <class Fn>
static id<MTLCommandBuffer> submit(Engine& g, Fn&& body) {
    id<MTLCommandBuffer> cb = [g.ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    g.encode_failed = false;
    body(e);
    [e endEncoding];
    if (g.encode_failed) return nil;  // never committed: nothing of this recording runs
    [cb commit];
    return cb;
}

template <class Fn>
static int run_cb(Engine& g, double* ms, Fn&& body) {
    auto t0 = std::chrono::steady_clock::now();
    id<MTLCommandBuffer> cb = submit(g, body);
    if (!cb) return -1;
    tfmetal::wait_until_done(cb);
    if (tfmetal::cb_failed(cb, g_last_error)) return -1;
    if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return 0;
}

}  // namespace

// ---------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------
extern "C" {

const char* tf_phonon_last_error() { return g_last_error.c_str(); }

void tf_phonon_destroy(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        auto* g = static_cast<Engine*>(handle);
        tfmetal::destroy_bf12_pool(g->pool);
        tfmetal::unmap_weights(g->weights);
        tfmetal::destroy_context(g->ctx);
        delete g;
    }
}

// precision: 0 fp16, 1 bf12, 2 q8_g32 decode GEMVs. max_ctx bounds prompt + generated frames.
void* tf_phonon_create(const char* msl_path, const char* tfw_path, int precision, int max_ctx) {
    @autoreleasepool {
        if (!tfw_path || tfw_path[0] == '\0') {
            g_last_error = "Invalid .tfw path passed to tf_phonon_create";
            return nullptr;
        }
        if (precision < PREC_F16 || precision > PREC_Q8 || max_ctx < 16 || max_ctx > 65536) {
            g_last_error = "Invalid precision (0 fp16, 1 bf12, 2 q8) or max_ctx (16..65536)";
            return nullptr;
        }
        std::string p_msl = tfmetal::resolve_shader_path(msl_path, "tf_phonon_tts.metal", "phonon_tts");
        std::string msl;
        if (!tfmetal::read_text_file(p_msl, msl, g_last_error)) return nullptr;

        auto* g = new Engine();
        g->precision = precision;
        g->max_ctx = max_ctx;
        if (!parse_manifest(std::string(tfw_path) + ".json", g->cfg, g->offsets, g_last_error) ||
            !cfg_supported(g->cfg, g_last_error)) {
            delete g;
            return nullptr;
        }
        char archive[96];
        snprintf(archive, sizeof(archive), "phonon_tts_%016llx.metallib", (unsigned long long)fnv1a64(msl));
        if (!tfmetal::init_context(g->ctx, msl, tfmetal::archive_cache_path(archive))) {
            g_last_error = g->ctx.last_error;
            delete g;
            return nullptr;
        }
        if (!tfmetal::mmap_weights(g->ctx, tfw_path, g->weights)) {
            g_last_error = g->ctx.last_error;
            tfmetal::destroy_context(g->ctx);
            delete g;
            return nullptr;
        }
        load_weights(*g);
        if (!g->missing_key.empty() || !g->bounds_err.empty()) {
            g_last_error = !g->missing_key.empty() ? "Missing tensor in .tfw manifest: " + g->missing_key : g->bounds_err;
            tf_phonon_destroy(g);
            return nullptr;
        }
        struct {
            id<MTLComputePipelineState> __strong* pso;
            NSString* fn;
        } psos[] = {
            {&g->pso_gemm, @"ph_gemm"},         {&g->pso_gemv_f16, @"ph_gemv_f16"}, {&g->pso_gemv_q8, @"ph_gemv_q8"},
            {&g->pso_gemv_bf12, @"ph_gemv_bf12"}, {&g->pso_pack, @"ph_pack_bf12"},  {&g->pso_ln, @"ph_layernorm"},
            {&g->pso_rope, @"ph_rope_kv"},      {&g->pso_attn, @"ph_attn"},         {&g->pso_embed, @"ph_embed_prompt"},
            {&g->pso_eos, @"ph_eos"},           {&g->pso_denorm, @"ph_denorm"},     {&g->pso_mimi_in, @"ph_mimi_in"},
            {&g->pso_carry, @"ph_carry"},       {&g->pso_conv_out, @"ph_conv_out"},
            {&g->pso_gemm_reduce, @"ph_gemm_reduce"},
        };
        for (auto& p : psos) {
            *p.pso = tfmetal::make_pipeline(g->ctx, p.fn);
            if (!*p.pso) {
                g_last_error = g->ctx.last_error;
                tf_phonon_destroy(g);
                return nullptr;
            }
        }
        tfmetal::save_archive(g->ctx);
        g->attn_threads = g->pso_attn.maxTotalThreadsPerThreadgroup;

        const Cfg& c = g->cfg;
        g->b_dummy = new_buf(*g, 256, false);
        g->b_invf = rope_table(*g, c.theta);
        g->b_minvf = rope_table(*g, c.mtheta);
        g->b_x = new_buf(*g, (NSUInteger)c.D * 4, false);
        g->b_h = new_buf(*g, (NSUInteger)c.D * 4, true);
        g->b_eos = new_buf(*g, kSlots * 4, true);
        g->b_lat = new_buf(*g, g->latent_at(kSlots) * 4, true);
        g->b_z = new_buf(*g, g->latent_at(kSlots) * 4, true);
        g->b_fx = new_buf(*g, (NSUInteger)c.fdim * 4, false);
        g->b_fa = new_buf(*g, (NSUInteger)c.fdim * 4, false);
        g->b_ft = new_buf(*g, (NSUInteger)c.fdim * 4, false);
        g->b_fc = new_buf(*g, (NSUInteger)c.fdim * 4, false);
        g->b_mod = new_buf(*g, (NSUInteger)(c.fdepth * 3 + 2) * c.fdim * 4, false);
        bool ok = g->b_dummy && g->b_invf && g->b_minvf && g->b_x && g->b_h && g->b_eos && g->b_lat && g->b_z &&
                  g->b_fx && g->b_fa && g->b_ft && g->b_fc && g->b_mod && alloc_scratch(*g, g->dec, 1, c.D, c.F);
        for (TfLayer& L : g->lm) {
            L.kc = new_buf(*g, (NSUInteger)max_ctx * c.D * 4, false);
            L.vc = new_buf(*g, (NSUInteger)max_ctx * c.D * 4, false);
            ok = ok && L.kc && L.vc;
        }
        if (!ok || !alloc_mimi(*g)) {
            g_last_error = "Failed to allocate phonon_tts device buffers";
            tf_phonon_destroy(g);
            return nullptr;
        }
        // split-K workspace: encode the Mimi recording for every chunk size into a command buffer that is never
        // committed, with gemm() only recording its request
        {
            id<MTLCommandBuffer> cb = [g->ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            g->sizing = true;
            for (int F = 1; F <= kMaxChunk; ++F) mimi_chunk(*g, e, F);
            g->sizing = false;
            [e endEncoding];
            g->mimi_pos = 0;
        }
        if (g->part_need > 0) g->b_part = new_buf(*g, (NSUInteger)g->part_need * 4, false);
        if (g->part_need > 0 && !g->b_part) {
            g_last_error = "Failed to allocate phonon_tts split-K workspace";
            tf_phonon_destroy(g);
            return nullptr;
        }
        if (precision == PREC_BF12 && !build_bf12(*g)) {
            tf_phonon_destroy(g);
            return nullptr;
        }
        mimi_reset(*g);
        return g;
    }
}

int tf_phonon_get_info(void* handle, PhononInfo* out) {
    if (!handle || !out) {
        g_last_error = "tf_phonon_get_info: null argument";
        return -1;
    }
    const auto* g = static_cast<const Engine*>(handle);
    const Cfg& c = g->cfg;
    *out = PhononInfo{c.D,        c.L,        c.V,          c.latent,       c.voice_dim,   c.voice_frames,
                      c.frame,    c.sr,       g->max_ctx,   kMaxChunk,      g->precision,  g->bf12_mats,
                      c.bos_id,   0,          c.eos_thr,    c.temperature};
    return 0;
}

// Resets the utterance (flow-LM cache and Mimi stream) and runs the prompt:
// [voice rows (n_voice x voice_dim; voice == NULL selects the packed default voice), text, BOS].
int tf_phonon_prefill(void* handle, const float* voice, int n_voice, const int32_t* text_ids, int n_text,
                      float* out_hidden, float* out_eos, double* ms) {
    if (!handle || n_voice < 0 || n_text < 0 || (n_text > 0 && !text_ids)) {
        g_last_error = "tf_phonon_prefill: invalid arguments";
        return -1;
    }
    @autoreleasepool {
        auto& g = *static_cast<Engine*>(handle);
        const Cfg& c = g.cfg;
        if (!voice && n_voice != 0 && n_voice != c.voice_frames) {
            g_last_error = "tf_phonon_prefill: the default voice has " + std::to_string(c.voice_frames) + " frames";
            return -1;
        }
        int P = n_voice + n_text + 1;
        if (P >= g.max_ctx) {
            g_last_error = "tf_phonon_prefill: prompt exceeds max_ctx";
            return -1;
        }
        if (!ensure_rows(g, P)) return -1;
        Ref vref = g.w(g.voice_default);
        if (voice && n_voice > 0) {
            if (n_voice > g.voice_rows) {
                g.b_voice = new_buf(g, (NSUInteger)n_voice * c.voice_dim * 4, true);
                g.voice_rows = g.b_voice ? n_voice : 0;
                if (!g.b_voice) {
                    g_last_error = "Failed to allocate voice buffer";
                    return -1;
                }
            }
            std::memcpy(g.b_voice.contents, voice, (size_t)n_voice * c.voice_dim * 4);
            vref = Ref{g.b_voice, 0};
        }
        if (n_text > 0) std::memcpy(g.b_ids.contents, text_ids, (size_t)n_text * 4);
        g.prefilled = false;
        mimi_reset(g);
        int rc = run_cb(g, ms, [&](id<MTLComputeCommandEncoder> e) {
            Ref X{g.b_pre_x, 0};
            if (n_voice > 0) {
                Mat vp;
                vp.f16 = g.voice_proj;
                vp.N = c.D;
                vp.K = c.voice_dim;
                gemm(g, e, vref, c.voice_dim, n_voice, vp, 0, Epi{}, X, c.D, 0);
            }
            EmbedP ep{n_text, c.D, n_voice, c.V};
            [e setComputePipelineState:g.pso_embed];
            [e setBuffer:g.b_ids offset:0 atIndex:0];
            [e setBuffer:g.weights.buf offset:g.text_emb atIndex:1];
            [e setBuffer:g.weights.buf offset:g.bos atIndex:2];
            [e setBuffer:g.b_pre_x offset:0 atIndex:3];
            [e setBytes:&ep length:sizeof(ep) atIndex:4];
            [e dispatchThreads:MTLSizeMake((NSUInteger)c.D, (NSUInteger)n_text + 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            AttnSpec as{0, g.max_ctx, 0, g.b_invf};
            for (const TfLayer& L : g.lm) tf_layer(g, e, L, X, P, c.D, c.H, c.eps, as, g.pre, 0);
            layernorm(g, e, Ref{g.b_pre_x, (NSUInteger)(P - 1) * c.D * 4}, 1, c.D, c.eps, g.w(g.out_norm_w),
                      g.w(g.out_norm_b), Ref{}, Ref{}, Ref{g.b_h, 0});
            eos_logit(g, e);
        });
        if (rc != 0) return rc;
        g.pos = P;
        g.step_idx = 0;
        g.prefilled = true;
        if (out_hidden) std::memcpy(out_hidden, g.b_h.contents, (size_t)c.D * 4);
        if (out_eos) *out_eos = g.host_eos();
        return 0;
    }
}

// One audio frame in one command buffer. Step k > 0 first advances the flow LM on latent k - 1;
// out_eos is the EOS logit of the hidden state that conditions this frame. z: [latent] noise
// (N(0, 1) * sqrt(temperature)). force_latent (optional) replaces the latent fed to the next step.
// out_audio (optional, frame_size samples) runs the Mimi decoder on this frame in the same buffer.
int tf_phonon_step(void* handle, const float* z, const float* force_latent, float* out_latent, float* out_eos,
                   float* out_audio, float* out_hidden, double* ms) {
    if (!handle || !z) {
        g_last_error = "tf_phonon_step: invalid arguments";
        return -1;
    }
    @autoreleasepool {
        auto& g = *static_cast<Engine*>(handle);
        const Cfg& c = g.cfg;
        if (!g.prefilled) {
            g_last_error = "tf_phonon_step: call tf_phonon_prefill first";
            return -1;
        }
        bool advance = g.step_idx > 0;
        if (advance && g.pos >= g.max_ctx) {
            g_last_error = "tf_phonon_step: max_ctx reached";
            return -1;
        }
        std::memcpy(g.host_latent(g.b_z, g.next_slot()), z, (size_t)c.latent * 4);
        int rc = run_cb(g, ms, [&](id<MTLComputeCommandEncoder> e) {
            frame_step(g, e);
            if (out_audio) {
                denorm(g, e, at(g.b_lat, g.latent_at(g.slot)), 1);
                mimi_chunk(g, e, 1);
            }
        });
        g.prefilled = rc == 0;  // a failed frame leaves half of its state behind
        if (rc != 0) return rc;
        if (advance) ++g.pos;
        ++g.step_idx;
        if (out_eos) *out_eos = g.host_eos();
        if (out_hidden) std::memcpy(out_hidden, g.b_h.contents, (size_t)c.D * 4);
        if (out_latent) std::memcpy(out_latent, g.host_latent(g.b_lat, g.slot), (size_t)c.latent * 4);
        if (out_audio) std::memcpy(out_audio, (const float*)g.b_arena.contents + g.a_audio, (size_t)c.frame * 4);
        if (force_latent) std::memcpy(g.host_latent(g.b_lat, g.slot), force_latent, (size_t)c.latent * 4);
        return 0;
    }
}

// Generates latents from the noise z [n_frames, latent] and returns how many, or -1. The last one follows `tail`
// frames after the first frame with an EOS logit above eos_threshold, not counting frames before min_frames.
// A frame is submitted while earlier ones run if it is needed whatever their logits are.
int tf_phonon_generate(void* handle, const float* z, int n_frames, int min_frames, double eos_threshold, int tail,
                       float* out_latents, double* ms) {
    if (!handle || !z || !out_latents || n_frames <= 0 || min_frames < 0 || tail < 0) {
        g_last_error = "tf_phonon_generate: invalid arguments";
        return -1;
    }
    @autoreleasepool {
        auto& g = *static_cast<Engine*>(handle);
        const size_t latent = (size_t)g.cfg.latent;
        if (!g.prefilled) {
            g_last_error = "tf_phonon_generate: call tf_phonon_prefill first";
            return -1;
        }
        if (n_frames - (g.step_idx == 0) > g.max_ctx - g.pos) {
            g_last_error = "tf_phonon_generate: max_ctx reached";
            return -1;
        }
        auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> running[kSlots] = {};
        int slots[kSlots] = {};
        const int frames = phonon::generate(
            n_frames, min_frames, eos_threshold, tail,
            [&](int k) {
                std::memcpy(g.host_latent(g.b_z, g.next_slot()), z + (size_t)k * latent, latent * 4);
                running[k % kSlots] = submit(g, [&](id<MTLComputeCommandEncoder> e) { frame_step(g, e); });
                slots[k % kSlots] = g.slot;
                if (g.step_idx++ > 0) ++g.pos;
                return running[k % kSlots] != nil;
            },
            [&](int k, float& eos) {
                tfmetal::wait_until_done(running[k % kSlots]);
                if (tfmetal::cb_failed(running[k % kSlots], g_last_error)) return false;
                const int slot = slots[k % kSlots];
                eos = ((const float*)g.b_eos.contents)[slot];
                std::memcpy(out_latents + (size_t)k * latent, g.host_latent(g.b_lat, slot), latent * 4);
                return true;
            });
        if (frames < 0) {
            for (id<MTLCommandBuffer> cb : running) tfmetal::wait_until_done(cb);
            g.prefilled = false;
            return -1;
        }
        if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return frames;
    }
}

int tf_phonon_mimi_reset(void* handle) {
    if (!handle) {
        g_last_error = "tf_phonon_mimi_reset: null handle";
        return -1;
    }
    mimi_reset(*static_cast<Engine*>(handle));
    return 0;
}

// Streams n_frames normalised latents [n_frames, latent] through the Mimi decoder (state carries
// across calls). frames_per_cb (1..16) bounds the work per command buffer (UI-friendly at 1).
int tf_phonon_mimi_decode(void* handle, const float* latents, int n_frames, float* out_audio, int frames_per_cb,
                          double* ms) {
    if (!handle || !latents || !out_audio || n_frames <= 0 || frames_per_cb <= 0) {
        g_last_error = "tf_phonon_mimi_decode: invalid arguments";
        return -1;
    }
    @autoreleasepool {
        auto& g = *static_cast<Engine*>(handle);
        const Cfg& c = g.cfg;
        int per = std::min(frames_per_cb, kMaxChunk);
        double total = 0.0;
        for (int f0 = 0; f0 < n_frames; f0 += per) {
            int F = std::min(per, n_frames - f0);
            float* staging = (float*)g.b_arena.contents + g.a_den;
            std::memcpy(staging, latents + (size_t)f0 * c.latent, (size_t)F * c.latent * 4);
            double t = 0.0;
            int rc = run_cb(g, &t, [&](id<MTLComputeCommandEncoder> e) {
                denorm(g, e, at(g.b_arena, g.a_den), F);
                mimi_chunk(g, e, F);
            });
            if (rc != 0) return rc;
            total += t;
            std::memcpy(out_audio + (size_t)f0 * c.frame, (const float*)g.b_arena.contents + g.a_audio,
                        (size_t)F * c.frame * 4);
        }
        if (ms) *ms = total;
        return 0;
    }
}

}  // extern "C"
