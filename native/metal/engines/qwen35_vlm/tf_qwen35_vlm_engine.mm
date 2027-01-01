// SPDX-License-Identifier: MIT
// tinyfused bare-Metal qwen35_vlm engine: Qwen3.5 hybrid OCR VLMs
// (ATH-MaaS/OvisOCR3, datalab-to/surya-ocr-2.5, openbmb/MiniCPM-OCR-1.0).
//
//   encode_image : patch embed + learned positions + ViT / SigLIP blocks (compact FA-2) +
//                  optional MiniCPM layer-6 window merger + 2x2 MLP merger -> features on GPU.
//   prefill      : embedding / image-row splice, 18 Gated DeltaNet + 6 gated full-attention
//                  layers (simdgroup GEMMs, fused GDN prep / register-resident scan, FA-2 Dh=256).
//   generate     : GPU-resident greedy decode (FP16 / BF12 / Q8_g32 GEMVs with fused RMSNorm,
//                  fused logits argmax, EOS bookkeeping on the GPU), chunked command buffers.
//
// Weights: tinyfused-qwen35-vlm .tfw (packers/qwen35_vlm.py). Every dimension comes from the
// manifest; every tensor size is checked against it before the first dispatch.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "tf_metal_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

static thread_local std::string g_last_error;

// ---- structs mirrored from tf_qwen35_vlm.metal ----------------------------------------------
struct Q35State {
    int n_ctx, rope_pos, cur_tok, done, n_gen, max_new, max_ctx, n_eos;
    int eos[8];
};
struct Q35ArgPart { float v; int i; };
struct GemmParams { int M, N, K; float scale; };
struct PatchCastParams { int N, K, Kpad; };
struct PosParams { int N, D, side; };
struct LnParams { int M, D; float eps; int out_f16; };
struct VisRopeParams { int N, H, Dh; };
struct VisAttnParams { int H, Dh, stride, n_seg; float scale_log2; };
struct WinAttnParams { int n_win, H, Dh; float scale; };
struct ActParams { uint32_t n; int kind; };
struct GatherParams { int N, D; };
struct EmbedParams { int T, D; };
struct GdnPrepParams { int T, P, Hk, Hv, dk, dv, conv_k, use_state; };
struct ConvHistParams { int T, P, C, km1, use_state; };
struct GdnScanParams { int T, Hk, Hv, use_state; };
struct GatedNormParams { int T, Hv, dv, P, z_off, out_f16, use_state; float eps; };
struct FaPrepParams { int T, P, H, KVH, Dh, rot, sec_h, sec_w, max_ctx, cache_off, use_state, q_f16; float eps; };
struct LmAttnParams { int T, H, KVH, max_ctx, cache_off, P, gate_off; float scale_log2; };
struct DecAttnParams { int H, KVH, max_ctx, P, gate_off; float scale; };
struct Q35GemvParams { int N, K, epi, has_norm, write_logits, n_esc; float eps; int tg0; };
struct ArgFinParams { int n_part, first; };

constexpr int kEpiStore = 0, kEpiResidual = 4, kEpiFloat = 5;
constexpr int kGemvStore = 0, kGemvAdd = 1, kGemvSwiglu = 2, kGemvLogits = 3;
constexpr int kFmtF16 = 0, kFmtBf12 = 1, kFmtQ8 = 2;
constexpr int kMaxEos = 8;
constexpr float kLog2e = 1.4426950408889634f;

uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}

struct TensorInfo { size_t off = 0, nbytes = 0; };

struct Cfg {
    int vision_kind = 0;
    int D = 0, layers = 0, inter = 0, vocab = 0, heads = 0, kv_heads = 0, head_dim = 0, rot = 0;
    float rope_theta = 0.0f, eps = 0.0f;
    int sec_h = 0, sec_w = 0;
    int lk_heads = 0, lv_heads = 0, lk_dim = 0, lv_dim = 0, conv_k = 0;
    std::vector<int> layer_types;
    int vD = 0, v_layers = 0, v_heads = 0, v_inter = 0, patch_k = 0, patch_k_pad = 0, pos_side = 0;
    float v_rope_theta = 0.0f, v_eps = 0.0f;
    int merge = 0, merger_in = 0, merger_hidden = 0, vis_out = 0, insert_layer = -1, vm_inter = 0;
};

struct Lin {
    size_t w = 0, q8 = 0, q8s = 0;
    bool has_q8 = false;
    int N = 0, K = 0;  // rows, cols in the file
    int bf = -1;       // BF12 pool index
};

struct LmLayer {
    bool full = false;
    int sub = 0;  // index among GDN or full-attention layers
    size_t in_norm = 0, post_norm = 0;
    Lin gate_up, down, proj, out;
    size_t conv_w = 0, neg_a = 0, dt_bias = 0, gnorm = 0, q_norm = 0, k_norm = 0;
};

struct VisBlock {
    size_t ln1_w = 0, ln1_b = 0, qkv_w = 0, qkv_b = 0, proj_w = 0, proj_b = 0;
    size_t ln2_w = 0, ln2_b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
};

bool cfg_int(NSDictionary* d, const char* key, int& out, std::string& err) {
    id v = d[[NSString stringWithUTF8String:key]];
    if (![v isKindOfClass:[NSNumber class]]) { err = std::string("manifest config missing integer: ") + key; return false; }
    double x = [(NSNumber*)v doubleValue];
    if (!(x >= -2147483648.0 && x <= 2147483647.0) || x != std::floor(x)) {
        err = std::string("manifest config value is not an int32: ") + key;
        return false;
    }
    out = (int)x;
    return true;
}

bool cfg_float(NSDictionary* d, const char* key, float& out, std::string& err) {
    id v = d[[NSString stringWithUTF8String:key]];
    if (![v isKindOfClass:[NSNumber class]]) { err = std::string("manifest config missing number: ") + key; return false; }
    out = [(NSNumber*)v floatValue];
    if (!std::isfinite(out)) { err = std::string("manifest config value not finite: ") + key; return false; }
    return true;
}

// ---- command submission (optional splitting for the 60 Hz UI guard) -------------------------
struct Submit {
    id<MTLCommandQueue> queue = nil;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    std::vector<id<MTLCommandBuffer>> earlier;
    // TF_Q35_PROFILE=1: every mark() closes a command buffer; GPU time is summed per label.
    bool profile = false;
    // fine: every mark() closes a command buffer (layers_per_commit -2, 60 Hz UI mode), so no
    // command buffer holds the GPU longer than one op (~1.6 ms for a 350-token prefill on M3 Pro).
    bool fine = false;
    std::vector<std::string> labels;

    void mark(const char* label) {
        if (profile) labels.push_back(label);
        if (profile || fine) split();
    }
    void report() const {
        if (!profile) return;
        std::map<std::string, double> acc, worst;
        std::map<std::string, int> cnt;
        double tot = 0.0;
        for (size_t i = 0; i < labels.size() && i < earlier.size(); ++i) {
            double t = (earlier[i].GPUEndTime - earlier[i].GPUStartTime) * 1e3;
            acc[labels[i]] += t;
            worst[labels[i]] = std::max(worst[labels[i]], t);
            cnt[labels[i]] += 1;
            tot += t;
        }
        fprintf(stderr, "[q35 profile] total %.2f ms\n", tot);
        for (const auto& kv : acc)
            fprintf(stderr, "  %-12s %8.3f ms  x%-4d max one %6.3f ms\n", kv.first.c_str(), kv.second, cnt[kv.first],
                    worst[kv.first]);
    }

    void begin() {
        cb = [queue commandBuffer];
        enc = [cb computeCommandEncoder];
    }
    void split() {
        [enc endEncoding];
        [cb commit];
        earlier.push_back(cb);
        begin();
    }
    // Returns true on success; err receives the first failure of the chain.
    bool finish(std::string& err) {
        [enc endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        std::vector<id<MTLCommandBuffer>> kept = earlier;
        bool ok = !tfmetal::cb_chain_failed(cb, earlier, err);
        earlier = kept;
        report();
        earlier.clear();
        return ok;
    }
};

struct Engine : tfmetal::Room {
    tfmetal::Context ctx, ctx_dec;
    tfmetal::M4Gemm m4;
    tfmetal::MappedWeights wts;
    Cfg c;
    std::map<std::string, TensorInfo> tens;
    std::string missing;

    // tensor offsets
    Lin embed;
    size_t lm_norm = 0;
    std::vector<LmLayer> L;
    int n_gdn = 0, n_fa = 0;
    size_t patch_w = 0, patch_b = 0, vpos = 0, post_ln_w = 0, post_ln_b = 0;
    std::vector<VisBlock> VB;
    VisBlock vm;
    size_t vm_pre_w = 0, vm_pre_b = 0;
    size_t mg_ln_w = 0, mg_ln_b = 0, mg_fc1_w = 0, mg_fc1_b = 0, mg_fc2_w = 0, mg_fc2_b = 0;
    bool has_vm = false;

    // pipelines
    std::map<int, id<MTLComputePipelineState>> gemm_pso;
    id<MTLComputePipelineState> p_patch_cast, p_pos_bilinear, p_pos_gather, p_ln, p_rms, p_vis_rope;
    id<MTLComputePipelineState> p_fa2_vis64, p_fa2_vis72, p_win4, p_act, p_swiglu, p_gather, p_mean4;
    id<MTLComputePipelineState> p_embed_rows, p_embed_state, p_gdn_prep, p_conv_hist, p_gdn_scan, p_gated_norm;
    id<MTLComputePipelineState> p_fa_prep, p_fa2_lm, p_fa_dec, p_gemv[3], p_argmax, p_pack_bf12;

    tfmetal::Bf12Pool bf12;
    int wfmt = kFmtF16;
    int max_ctx = 4096;
    int layers_per_commit = 0;
    int steps_per_commit = 8;
    bool profile = false;

    // persistent buffers
    id<MTLBuffer> st_buf, inv_lm, inv_vis, kcache, vcache, gdn_state, conv_hist, dummy;
    // decode scratch
    id<MTLBuffer> d_h, d_proj, d_q, d_k, d_v, d_g, d_b, d_y, d_o, d_act, d_logits, d_part, d_tokens;
    int n_part = 0, cap_tokens = 0;
    // prefill scratch
    int cap_T = 0;
    id<MTLBuffer> t_h, t_xn, t_proj, t_q, t_k, t_v, t_g, t_b, t_y, t_o16, t_q16, t_act, t_ids, t_rows, t_pos3;
    size_t cap_logits = 0;
    id<MTLBuffer> t_logits;
    // vision scratch
    int cap_N = 0;
    id<MTLBuffer> v_p32, v_p16, v_x, v_x2, v_xn, v_qkv32, v_qkv16, v_attn, v_mlp, v_aux, v_cu, v_cu2, v_perm, v_perm2;
    size_t cap_feat = 0;
    id<MTLBuffer> feat;
    int n_feat = 0;

    int P_gdn() const { return 2 * c.lk_heads * c.lk_dim + 2 * c.lv_heads * c.lv_dim + 2 * c.lv_heads; }
    int P_fa() const { return 2 * c.heads * c.head_dim + 2 * c.kv_heads * c.head_dim; }
    int KD() const { return c.lk_heads * c.lk_dim; }
    int VD() const { return c.lv_heads * c.lv_dim; }
    int AD() const { return c.heads * c.head_dim; }
    int vDh() const { return c.vD / c.v_heads; }

    id<MTLBuffer> buf(size_t bytes) {
        return kept([ctx.device newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared]);
    }

    // After a text or vision call that failed, the next one makes its buffers again.
    int no_text() {
        cap_tokens = cap_T = 0;
        cap_logits = 0;
        ((Q35State*)st_buf.contents)->n_ctx = 0;
        drop({ &d_tokens, &t_h, &t_xn, &t_proj, &t_q, &t_k, &t_v, &t_g, &t_b, &t_y, &t_o16, &t_q16, &t_act, &t_ids,
               &t_rows, &t_pos3, &t_logits });
        return -1;
    }
    int no_vision() {
        cap_N = n_feat = 0;
        cap_feat = 0;
        drop({ &v_p32, &v_p16, &v_x, &v_x2, &v_xn, &v_qkv32, &v_qkv16, &v_attn, &v_mlp, &v_aux, &v_cu, &v_cu2, &v_perm,
               &v_perm2, &feat });
        return -1;
    }

    // ---------------------------------------------------------------------------------------
    // Manifest
    // ---------------------------------------------------------------------------------------
    bool parse_manifest(const std::string& json_path, std::string& err) {
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:json_path.c_str()]];
        if (!data) { err = "cannot read manifest: " + json_path; return false; }
        NSError* jerr = nil;
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&jerr];
        if (![root isKindOfClass:[NSDictionary class]]) { err = "manifest is not a JSON object"; return false; }
        NSDictionary* meta = root[@"metadata"];
        if (![meta isKindOfClass:[NSDictionary class]]) meta = root;
        id fmt = meta[@"format"];
        if (![fmt isKindOfClass:[NSString class]] || ![(NSString*)fmt isEqualToString:@"tinyfused-qwen35-vlm"]) {
            err = "manifest format is not tinyfused-qwen35-vlm";
            return false;
        }
        NSDictionary* cfg = meta[@"config"];
        if (![cfg isKindOfClass:[NSDictionary class]]) { err = "manifest has no config object"; return false; }
        NSDictionary* tj = root[@"tensors"];
        if (![tj isKindOfClass:[NSDictionary class]]) tj = meta[@"tensors"];
        if (![tj isKindOfClass:[NSDictionary class]]) { err = "manifest has no tensors object"; return false; }
        for (NSString* k in tj) {
            NSDictionary* e = tj[k];
            if (![e isKindOfClass:[NSDictionary class]]) { err = "tensor entry is not an object"; return false; }
            NSNumber* off = e[@"offset"];
            NSNumber* nb = e[@"nbytes"];
            if (![off isKindOfClass:[NSNumber class]] || ![nb isKindOfClass:[NSNumber class]]) {
                err = "tensor entry missing offset/nbytes: " + std::string(k.UTF8String);
                return false;
            }
            tens[k.UTF8String] = TensorInfo{(size_t)off.unsignedLongLongValue, (size_t)nb.unsignedLongLongValue};
        }
        return parse_cfg(cfg, err);
    }

    bool parse_cfg(NSDictionary* d, std::string& err) {
        int interleaved = 0, mrope_t = 0, vis_merge = 0, vis_patch = 0, downsample = 0;
        bool ok = cfg_int(d, "vision_kind", c.vision_kind, err) && cfg_int(d, "lm_hidden", c.D, err) &&
                  cfg_int(d, "lm_layers", c.layers, err) && cfg_int(d, "lm_inter", c.inter, err) &&
                  cfg_int(d, "lm_vocab", c.vocab, err) && cfg_int(d, "lm_heads", c.heads, err) &&
                  cfg_int(d, "lm_kv_heads", c.kv_heads, err) && cfg_int(d, "lm_head_dim", c.head_dim, err) &&
                  cfg_int(d, "lm_rotary_dim", c.rot, err) && cfg_float(d, "lm_rope_theta", c.rope_theta, err) &&
                  cfg_int(d, "mrope_t", mrope_t, err) && cfg_int(d, "mrope_h", c.sec_h, err) &&
                  cfg_int(d, "mrope_w", c.sec_w, err) && cfg_int(d, "mrope_interleaved", interleaved, err) &&
                  cfg_float(d, "lm_eps", c.eps, err) && cfg_int(d, "lin_k_heads", c.lk_heads, err) &&
                  cfg_int(d, "lin_v_heads", c.lv_heads, err) && cfg_int(d, "lin_k_dim", c.lk_dim, err) &&
                  cfg_int(d, "lin_v_dim", c.lv_dim, err) && cfg_int(d, "lin_conv", c.conv_k, err) &&
                  cfg_int(d, "vis_hidden", c.vD, err) && cfg_int(d, "vis_layers", c.v_layers, err) &&
                  cfg_int(d, "vis_heads", c.v_heads, err) && cfg_int(d, "vis_inter", c.v_inter, err) &&
                  cfg_int(d, "vis_patch", vis_patch, err) && cfg_int(d, "vis_patch_k", c.patch_k, err) &&
                  cfg_int(d, "vis_patch_k_pad", c.patch_k_pad, err) && cfg_int(d, "vis_pos_side", c.pos_side, err) &&
                  cfg_float(d, "vis_rope_theta", c.v_rope_theta, err) && cfg_float(d, "vis_eps", c.v_eps, err) &&
                  cfg_int(d, "vis_merge", vis_merge, err) && cfg_int(d, "merger_in", c.merger_in, err) &&
                  cfg_int(d, "merger_hidden", c.merger_hidden, err) && cfg_int(d, "vis_out", c.vis_out, err) &&
                  cfg_int(d, "insert_layer", c.insert_layer, err) && cfg_int(d, "vm_inter", c.vm_inter, err) &&
                  cfg_int(d, "downsample", downsample, err);
        if (!ok) return false;
        c.merge = vis_merge;
        NSArray* lt = d[@"layer_types"];
        if (![lt isKindOfClass:[NSArray class]] || (int)lt.count != c.layers) { err = "layer_types length != lm_layers"; return false; }
        for (id v in lt) {
            if (![v isKindOfClass:[NSNumber class]]) { err = "layer_types entry not a number"; return false; }
            c.layer_types.push_back([(NSNumber*)v intValue] ? 1 : 0);
        }
        // Kernel shape contracts (fixed tile shapes in tf_qwen35_vlm.metal).
        const char* bad = nullptr;
        if (c.vision_kind != 0 && c.vision_kind != 1) bad = "vision_kind must be 0 (qwen35 vit) or 1 (siglip)";
        else if (c.D <= 0 || c.D % 32 != 0) bad = "lm_hidden must be a positive multiple of 32";
        else if (c.inter <= 0 || c.inter % 32 != 0) bad = "lm_inter must be a positive multiple of 32";
        else if (c.vocab <= 0) bad = "lm_vocab must be positive";
        else if (c.head_dim != 256) bad = "lm_head_dim must be 256";
        else if (c.heads <= 0 || c.kv_heads <= 0 || c.heads % c.kv_heads != 0) bad = "lm_heads must be a multiple of lm_kv_heads";
        else if (c.rot <= 0 || c.rot > c.head_dim || c.rot % 2 != 0) bad = "lm_rotary_dim must be even and <= head_dim";
        else if (c.lk_dim != 128 || c.lv_dim != 128) bad = "lin_k_dim and lin_v_dim must be 128";
        else if (c.lk_heads <= 0 || c.lv_heads % c.lk_heads != 0) bad = "lin_v_heads must be a multiple of lin_k_heads";
        else if (c.conv_k < 2 || c.conv_k > 9) bad = "lin_conv must be in [2, 9]";
        else if (c.v_heads <= 0 || c.vD % c.v_heads != 0 || (vDh() != 64 && vDh() != 72)) bad = "vision head dim must be 64 or 72";
        else if (c.v_layers <= 0 || c.v_inter <= 0 || c.v_inter % 4 != 0) bad = "invalid vision depth / width";
        else if (c.patch_k <= 0 || c.patch_k_pad < c.patch_k || c.patch_k_pad % 32 != 0) bad = "invalid vis_patch_k_pad";
        else if (c.pos_side <= 0) bad = "invalid vis_pos_side";
        else if (c.merge != 2 || c.merger_in != 4 * c.vD) bad = "merger must be 2x2 (merger_in = 4 * vis_hidden)";
        else if (c.merger_hidden <= 0 || c.merger_hidden % 4 != 0 || c.vis_out != c.D) bad = "merger output must equal lm_hidden";
        else if (c.insert_layer >= c.v_layers) bad = "insert_layer out of range";
        if (bad) { err = bad; return false; }
        if (!interleaved) c.sec_h = c.sec_w = 0;  // all rotary pairs follow the temporal axis
        (void)mrope_t; (void)vis_patch; (void)downsample;
        return true;
    }

    size_t req(const std::string& name, size_t nbytes) {
        auto it = tens.find(name);
        if (it == tens.end()) {
            if (missing.empty()) missing = "missing tensor: " + name;
            return 0;
        }
        if (it->second.nbytes != nbytes) {
            if (missing.empty())
                missing = "tensor " + name + " has " + std::to_string(it->second.nbytes) + " bytes, expected " + std::to_string(nbytes);
            return 0;
        }
        if (!tfmetal::tfw_range_ok(wts, it->second.off, nbytes) || it->second.off % 16 != 0) {
            if (missing.empty()) missing = "tensor out of range or misaligned: " + name;
            return 0;
        }
        return it->second.off;
    }

    Lin lin(const std::string& name, int N, int K) {
        Lin l;
        l.N = N; l.K = K;
        l.w = req(name, (size_t)N * K * 2);
        if (tens.count(name + ".q8")) {
            l.q8 = req(name + ".q8", (size_t)N * K);
            l.q8s = req(name + ".q8s", (size_t)N * (K / 32) * 2);
            l.has_q8 = true;
        }
        return l;
    }

    void resolve_vis_block(VisBlock& b, const std::string& pre, int inter, bool mlp) {
        size_t D = (size_t)c.vD;
        b.ln1_w = req(pre + "ln1_w", D * 4); b.ln1_b = req(pre + "ln1_b", D * 4);
        b.qkv_w = req(pre + "qkv_w", 3 * D * D * 2); b.qkv_b = req(pre + "qkv_b", 3 * D * 4);
        b.proj_w = req(pre + "proj_w", D * D * 2); b.proj_b = req(pre + "proj_b", D * 4);
        if (!mlp) return;
        b.ln2_w = req(pre + "ln2_w", D * 4); b.ln2_b = req(pre + "ln2_b", D * 4);
        b.fc1_w = req(pre + "fc1_w", (size_t)inter * D * 2); b.fc1_b = req(pre + "fc1_b", (size_t)inter * 4);
        b.fc2_w = req(pre + "fc2_w", D * inter * 2); b.fc2_b = req(pre + "fc2_b", D * 4);
    }

    bool resolve_tensors(std::string& err) {
        size_t D = (size_t)c.D;
        embed = lin("lm.embed", c.vocab, c.D);
        lm_norm = req("lm.norm", D * 4);
        L.resize(c.layers);
        for (int i = 0; i < c.layers; ++i) {
            LmLayer& l = L[i];
            std::string p = "lm." + std::to_string(i) + ".";
            l.full = c.layer_types[i] != 0;
            l.sub = l.full ? n_fa++ : n_gdn++;
            l.in_norm = req(p + "in_norm", D * 4);
            l.post_norm = req(p + "post_norm", D * 4);
            l.gate_up = lin(p + "gate_up", 2 * c.inter, c.D);
            l.down = lin(p + "down", c.D, c.inter);
            if (l.full) {
                l.proj = lin(p + "qkvg", P_fa(), c.D);
                l.out = lin(p + "o_proj", c.D, AD());
                l.q_norm = req(p + "q_norm", (size_t)c.head_dim * 4);
                l.k_norm = req(p + "k_norm", (size_t)c.head_dim * 4);
            } else {
                int C = 2 * KD() + VD();
                l.proj = lin(p + "in_proj", P_gdn(), c.D);
                l.out = lin(p + "out_proj", c.D, VD());
                l.conv_w = req(p + "conv_w", (size_t)C * c.conv_k * 4);
                l.neg_a = req(p + "neg_a", (size_t)c.lv_heads * 4);
                l.dt_bias = req(p + "dt_bias", (size_t)c.lv_heads * 4);
                l.gnorm = req(p + "gnorm", (size_t)c.lv_dim * 4);
            }
        }
        size_t vD = (size_t)c.vD;
        patch_w = req("vis.patch_w", vD * c.patch_k_pad * 2);
        patch_b = req("vis.patch_b", vD * 4);
        vpos = req("vis.pos", (size_t)c.pos_side * c.pos_side * vD * 4);
        VB.resize(c.v_layers);
        for (int j = 0; j < c.v_layers; ++j) resolve_vis_block(VB[j], "vis." + std::to_string(j) + ".", c.v_inter, true);
        size_t mln = c.vision_kind == 0 ? vD : (size_t)c.merger_in;
        mg_ln_w = req("vis.mg.ln_w", mln * 4); mg_ln_b = req("vis.mg.ln_b", mln * 4);
        mg_fc1_w = req("vis.mg.fc1_w", (size_t)c.merger_hidden * c.merger_in * 2);
        mg_fc1_b = req("vis.mg.fc1_b", (size_t)c.merger_hidden * 4);
        mg_fc2_w = req("vis.mg.fc2_w", (size_t)c.vis_out * c.merger_hidden * 2);
        mg_fc2_b = req("vis.mg.fc2_b", (size_t)c.vis_out * 4);
        if (c.vision_kind == 1) {
            post_ln_w = req("vis.post_ln_w", vD * 4); post_ln_b = req("vis.post_ln_b", vD * 4);
            has_vm = c.insert_layer >= 0 && tens.count("vis.vm.qkv_w") != 0;
            if (has_vm) {
                if (c.vm_inter <= 0 || c.vm_inter % 4 != 0) { err = "invalid vm_inter"; return false; }
                resolve_vis_block(vm, "vis.vm.", 0, false);
                vm_pre_w = req("vis.vm.pre_w", 4 * vD * 4); vm_pre_b = req("vis.vm.pre_b", 4 * vD * 4);
                vm.fc1_w = req("vis.vm.fc1_w", (size_t)c.vm_inter * 4 * vD * 2);
                vm.fc1_b = req("vis.vm.fc1_b", (size_t)c.vm_inter * 4);
                vm.fc2_w = req("vis.vm.fc2_w", vD * c.vm_inter * 2);
                vm.fc2_b = req("vis.vm.fc2_b", vD * 4);
            }
        }
        if (!missing.empty()) { err = missing; return false; }
        return true;
    }

    // ---------------------------------------------------------------------------------------
    // Init
    // ---------------------------------------------------------------------------------------
    bool init(const std::string& s_common, const std::string& s_q35, const std::string& s_dec,
              const std::string& tfw_path, int weight_mode, int ctx_len, std::string& err) {
        const char* prof = std::getenv("TF_Q35_PROFILE");
        profile = prof && prof[0] == '1';
        if (ctx_len < 16 || ctx_len > (1 << 20)) { err = "max_ctx must be in [16, 1048576]"; return false; }
        max_ctx = ctx_len;
        std::string src = s_common + "\n" + s_q35;
        char n1[64], n2[64];
        snprintf(n1, sizeof(n1), "q35_main_%016llx.metallib", (unsigned long long)fnv1a64(src));
        snprintf(n2, sizeof(n2), "q35_dec_%016llx.metallib", (unsigned long long)fnv1a64(s_dec));
        if (!tfmetal::init_context(ctx, src, tfmetal::archive_cache_path(n1))) { err = "MSL compile failed: " + ctx.last_error; return false; }
        if (!tfmetal::init_context(ctx_dec, s_dec, tfmetal::archive_cache_path(n2))) { err = "BF12 MSL compile failed: " + ctx_dec.last_error; return false; }
        ctx_dec.queue = ctx.queue;
        if (!tfmetal::mmap_weights(ctx, tfw_path, wts)) { err = "mmap weights failed: " + ctx.last_error; return false; }
        if (!parse_manifest(tfw_path + ".json", err)) return false;
        if (!resolve_tensors(err)) return false;
        if (!build_pipelines(err)) return false;
        if (!setup_weights(weight_mode, err)) return false;
        if (!alloc_persistent(err)) return false;
        m4.init(ctx);
        tfmetal::save_archive(ctx);
        tfmetal::save_archive(ctx_dec);
        return true;
    }

    bool build_pipelines(std::string& err) {
        auto mk = [&](NSString* n) { return tfmetal::make_pipeline(ctx, n); };
        p_patch_cast = mk(@"q35_patch_cast"); p_pos_bilinear = mk(@"q35_vis_pos_bilinear"); p_pos_gather = mk(@"q35_vis_pos_gather");
        p_ln = mk(@"q35_layernorm"); p_rms = mk(@"q35_rmsnorm"); p_vis_rope = mk(@"q35_vis_rope_qkv");
        p_fa2_vis64 = mk(@"q35_fa2_vis_d64"); p_fa2_vis72 = mk(@"q35_fa2_vis_d72"); p_win4 = mk(@"q35_window_attn4");
        p_act = mk(@"q35_act_f16"); p_swiglu = mk(@"q35_swiglu_rows"); p_gather = mk(@"q35_gather_rows"); p_mean4 = mk(@"q35_mean4");
        p_embed_rows = mk(@"q35_embed_rows"); p_embed_state = mk(@"q35_embed_state");
        p_gdn_prep = mk(@"q35_gdn_prep"); p_conv_hist = mk(@"q35_gdn_conv_hist"); p_gdn_scan = mk(@"q35_gdn_scan");
        p_gated_norm = mk(@"q35_gdn_gated_norm"); p_fa_prep = mk(@"q35_fa_prep"); p_fa2_lm = mk(@"q35_fa2_lm");
        p_fa_dec = mk(@"q35_fa_decode"); p_gemv[0] = mk(@"q35_gemv_f16"); p_gemv[1] = mk(@"q35_gemv_bf12");
        p_gemv[2] = mk(@"q35_gemv_q8"); p_argmax = mk(@"q35_argmax_commit");
        p_pack_bf12 = tfmetal::make_pipeline(ctx_dec, @"tf_dec_pack_bf12");
        id<MTLComputePipelineState> all[] = {p_patch_cast, p_pos_bilinear, p_pos_gather, p_ln, p_rms, p_vis_rope, p_fa2_vis64,
                                             p_fa2_vis72, p_win4, p_act, p_swiglu, p_gather, p_mean4, p_embed_rows, p_embed_state,
                                             p_gdn_prep, p_conv_hist, p_gdn_scan, p_gated_norm, p_fa_prep, p_fa2_lm, p_fa_dec,
                                             p_gemv[0], p_gemv[1], p_gemv[2], p_argmax, p_pack_bf12};
        for (id<MTLComputePipelineState> p : all) {
            if (!p) { err = "pipeline build failed: " + ctx.last_error + " " + ctx_dec.last_error; return false; }
        }
        if (p_fa_dec.maxTotalThreadsPerThreadgroup < 512 || p_argmax.maxTotalThreadsPerThreadgroup < 1024) {
            err = "device threadgroup limit too small for decode attention / argmax";
            return false;
        }
        return true;
    }

    bool setup_weights(int weight_mode, std::string& err) {
        // weight_mode: 0 auto (BF12 where it loses no FP16 bit, otherwise FP16), 1 FP16, 2 BF12, 3 Q8_g32
        if (weight_mode < 0 || weight_mode > 3) { err = "weight_mode must be 0..3"; return false; }
        wfmt = weight_mode == 1 ? kFmtF16 : weight_mode == 3 ? kFmtQ8 : kFmtBf12;
        std::vector<Lin*> lins = {&embed};
        for (LmLayer& l : L) { lins.push_back(&l.proj); lins.push_back(&l.out); lins.push_back(&l.gate_up); lins.push_back(&l.down); }
        if (wfmt == kFmtQ8) {
            for (Lin* x : lins) {
                if (!x->has_q8) { err = "weight_mode q8 needs a pack made with quant='q8'"; return false; }
            }
            return true;
        }
        if (wfmt != kFmtBf12) return true;
        std::vector<tfmetal::Bf12Spec> specs;
        for (Lin* x : lins) {
            x->bf = (int)specs.size();
            tfmetal::Bf12Spec s;
            s.src_off = x->w; s.N = x->N; s.K = x->K;
            specs.push_back(s);
        }
        const auto policy = weight_mode == 0 ? tfmetal::Bf12Policy::Exact : tfmetal::Bf12Policy::Rounded;
        if (!tfmetal::pack_bf12_pool(ctx, p_pack_bf12, wts.buf, specs, policy, bf12)) {
            for (Lin* x : lins) x->bf = -1;  // FP16 fallback for every matrix
        }
        return true;
    }

    bool alloc_persistent(std::string& err) {
        st_buf = buf(sizeof(Q35State));
        dummy = buf(256);
        std::vector<float> inv(c.rot / 2);
        for (int j = 0; j < c.rot / 2; ++j) inv[j] = (float)std::pow((double)c.rope_theta, -2.0 * j / (double)c.rot);
        inv_lm = buf(inv.size() * 4);
        int q = vDh() / 4;
        std::vector<float> iv(std::max(q, 1));
        for (int j = 0; j < q; ++j) iv[j] = (float)(1.0 / std::pow((double)c.v_rope_theta, (2.0 * j) / (double)(vDh() / 2)));
        inv_vis = buf(iv.size() * 4);
        size_t kv = (size_t)std::max(n_fa, 1) * c.kv_heads * max_ctx * c.head_dim * 2;
        kcache = buf(kv);
        vcache = buf(kv);
        gdn_state = buf((size_t)std::max(n_gdn, 1) * c.lv_heads * c.lv_dim * c.lk_dim * 4);
        conv_hist = buf((size_t)std::max(n_gdn, 1) * (2 * KD() + VD()) * (c.conv_k - 1) * 4);
        int P = std::max(P_gdn(), P_fa());
        d_h = buf((size_t)c.D * 4); d_proj = buf((size_t)P * 4);
        d_q = buf((size_t)std::max(KD(), AD()) * 4); d_k = buf((size_t)KD() * 4); d_v = buf((size_t)VD() * 4);
        d_g = buf((size_t)c.lv_heads * 4); d_b = buf((size_t)c.lv_heads * 4);
        d_y = buf((size_t)VD() * 4); d_o = buf((size_t)std::max(VD(), AD()) * 4); d_act = buf((size_t)c.inter * 4);
        d_logits = buf((size_t)c.vocab * 4);
        n_part = (c.vocab + 15) / 16;
        d_part = buf((size_t)n_part * sizeof(Q35ArgPart));
        cap_tokens = 0;
        if (!has_room(err)) return false;
        std::memset(st_buf.contents, 0, sizeof(Q35State));
        std::memcpy(inv_lm.contents, inv.data(), inv.size() * 4);
        std::memcpy(inv_vis.contents, iv.data(), iv.size() * 4);
        return true;
    }

    void ensure_tokens(int n) {
        if (n <= cap_tokens) return;
        cap_tokens = n;
        d_tokens = buf((size_t)n * 4);
    }

    void ensure_T(int T) {
        if (T <= cap_T) return;
        cap_T = T;
        size_t t = (size_t)T;
        int P = std::max({P_gdn(), P_fa(), 2 * c.inter});
        t_h = buf(t * c.D * 4); t_xn = buf(t * c.D * 2); t_proj = buf(t * P * 4);
        t_q = buf(t * KD() * 4); t_k = buf(t * KD() * 4); t_v = buf(t * VD() * 4);
        t_g = buf(t * c.lv_heads * 4); t_b = buf(t * c.lv_heads * 4); t_y = buf(t * VD() * 4);
        t_o16 = buf(t * std::max(VD(), AD()) * 2); t_q16 = buf(t * AD() * 2); t_act = buf(t * c.inter * 2);
        t_ids = buf(t * 4); t_rows = buf(t * 4); t_pos3 = buf(t * 3 * 4);
    }

    void ensure_N(int N) {
        if (N <= cap_N) return;
        cap_N = N;
        size_t n = (size_t)N, D = (size_t)c.vD;
        size_t wide = std::max({(size_t)c.v_inter, (size_t)c.merger_hidden, (size_t)c.vm_inter / 4 + 1});
        v_p32 = buf(n * c.patch_k * 4); v_p16 = buf(n * c.patch_k_pad * 2);
        v_x = buf(n * D * 4); v_x2 = buf(n * D * 4); v_xn = buf(n * D * 2);
        v_qkv32 = buf(n * 3 * D * 4); v_qkv16 = buf(n * 3 * D * 2); v_attn = buf(n * D * 2);
        v_mlp = buf(n * wide * 2 + (size_t)c.vm_inter * 2);
        v_aux = buf(n * 16); v_cu = buf((n + 2) * 4); v_cu2 = buf((n + 2) * 4); v_perm = buf(n * 4); v_perm2 = buf(n * 4);
    }

    // ---------------------------------------------------------------------------------------
    // Encoding helpers
    // ---------------------------------------------------------------------------------------
    id<MTLComputePipelineState> gemm_pipeline(int tile, int epi, bool bias) {
        int key = tile * 100 + epi * 2 + (bias ? 1 : 0);
        auto it = gemm_pso.find(key);
        if (it != gemm_pso.end()) return it->second;
        static const char* tiles[] = {"16x32", "32x32", "32x64", "64x64"};
        NSString* name = [NSString stringWithFormat:@"gemm_sg_f16_%s", tiles[tile]];
        int ic = epi;
        bool bc = bias;
        id<MTLComputePipelineState> p = tfmetal::make_pipeline(ctx, name, &ic, 1, &bc, 1, 1, 0);
        gemm_pso[key] = p;
        return p;
    }

    // out[M, N] (+)= X[M, K] (f16) * W[N, K]^T (f16 weights at w_off); bias f32 optional.
    bool gemm(id<MTLComputeCommandEncoder> e, id<MTLBuffer> X, size_t xoff, size_t w_off, const size_t* bias_off,
              id<MTLBuffer> out, size_t ooff, int M, int N, int K, int epi) {
        if (m4.ready && M >= 4 &&
            m4.encode(e, X, xoff, wts.buf, w_off, wts.buf, bias_off ? *bias_off : 0,
                      bias_off != nullptr, out, ooff, M, N, K, epi)) return true;
        int tile = M <= 16 ? 0 : M <= 32 ? 1 : M <= 128 ? 2 : 3;
        static const int BM[] = {16, 32, 32, 64}, BN[] = {32, 32, 64, 64}, TPG[] = {64, 128, 128, 128};
        id<MTLComputePipelineState> p = gemm_pipeline(tile, epi, bias_off != nullptr);
        if (!p) return false;
        GemmParams gp{M, N, K, 1.0f};
        [e setComputePipelineState:p];
        [e setBuffer:X offset:xoff atIndex:0];
        [e setBuffer:wts.buf offset:w_off atIndex:1];
        if (bias_off) [e setBuffer:wts.buf offset:*bias_off atIndex:2];
        else [e setBuffer:dummy offset:0 atIndex:2];
        [e setBuffer:out offset:ooff atIndex:3];
        [e setBytes:&gp length:sizeof(gp) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((N + BN[tile] - 1) / BN[tile], (M + BM[tile] - 1) / BM[tile], 1)
          threadsPerThreadgroup:MTLSizeMake(TPG[tile], 1, 1)];
        return true;
    }

    static void grid2(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, int nx, int ny) {
        [e setComputePipelineState:p];
        NSUInteger tx = (NSUInteger)std::min(nx, 256);
        [e dispatchThreads:MTLSizeMake(nx, ny, 1) threadsPerThreadgroup:MTLSizeMake(std::max<NSUInteger>(tx, 1), 1, 1)];
    }

    void norm_rows(id<MTLComputeCommandEncoder> e, bool layer, id<MTLBuffer> x, size_t w_off, size_t b_off,
                   id<MTLBuffer> y, int M, int D, float eps, bool out_f16) {
        LnParams lp{M, D, eps, out_f16 ? 1 : 0};
        [e setComputePipelineState:layer ? p_ln : p_rms];
        [e setBuffer:x offset:0 atIndex:0];
        [e setBuffer:wts.buf offset:w_off atIndex:1];
        int i = 2;
        if (layer) [e setBuffer:wts.buf offset:b_off atIndex:i++];
        [e setBuffer:y offset:0 atIndex:i++];
        [e setBytes:&lp length:sizeof(lp) atIndex:i];
        [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void act(id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, size_t n, int kind) {
        ActParams ap{(uint32_t)n, kind};
        [e setComputePipelineState:p_act];
        [e setBuffer:x offset:0 atIndex:0];
        [e setBytes:&ap length:sizeof(ap) atIndex:1];
        [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    bool gemm_gelu(id<MTLComputeCommandEncoder> e, size_t w_off, size_t bias_off,
                   int M, int N, int K, bool exact) {
        const auto epi = exact ? tfmetal::M4_EPI_GELU_EXACT : tfmetal::M4_EPI_GELU_TANH;
        // Large tanh-GELU dispatches can drop rows in the shared epilogue.
        if (m4.ready && M >= 4 && (exact || M <= 8) &&
            m4.encode(e, v_xn, 0, wts.buf, w_off, wts.buf, bias_off, true,
                      v_mlp, 0, M, N, K, epi)) return true;
        if (!gemm(e, v_xn, 0, w_off, &bias_off, v_mlp, 0, M, N, K, kEpiStore)) return false;
        act(e, v_mlp, (size_t)M * N, exact ? 1 : 0);
        return true;
    }

    void gather(id<MTLComputeCommandEncoder> e, id<MTLBuffer> src, id<MTLBuffer> dst, id<MTLBuffer> perm, int N, int D) {
        GatherParams gp{N, D};
        [e setBuffer:src offset:0 atIndex:0];
        [e setBuffer:dst offset:0 atIndex:1];
        [e setBuffer:perm offset:0 atIndex:2];
        [e setBytes:&gp length:sizeof(gp) atIndex:3];
        grid2(e, p_gather, D, N);
    }

    // ---------------------------------------------------------------------------------------
    // Vision
    // ---------------------------------------------------------------------------------------
    bool check_perm(const int* perm, int n, std::string& err) {
        std::vector<char> seen(n, 0);
        for (int i = 0; i < n; ++i) {
            if (perm[i] < 0 || perm[i] >= n || seen[perm[i]]) { err = "merge/window permutation is not a permutation"; return false; }
            seen[perm[i]] = 1;
        }
        return true;
    }

    bool check_vision_inputs(int N, const int* aux, const int* cu, int n_seg, const int* win_perm,
                             const int* merge_perm, std::string& err) {
        if (N <= 0 || N > (1 << 22) || n_seg <= 0 || n_seg > N) { err = "invalid patch / segment count"; return false; }
        if (cu[0] != 0 || cu[n_seg] != N) { err = "cu_seqlens must start at 0 and end at n_patches"; return false; }
        for (int s = 0; s < n_seg; ++s) {
            int len = cu[s + 1] - cu[s];
            int quantum = win_perm ? 16 : 4;
            if (len <= 0 || len % quantum != 0) { err = "segment length must be a positive multiple of the merge window"; return false; }
        }
        for (int t = 0; t < N; ++t) {
            const int* a = aux + 4 * t;
            if (c.vision_kind == 0) {
                if (a[2] <= 0 || a[3] <= 0 || a[0] < 0 || a[0] >= a[2] || a[1] < 0 || a[1] >= a[3]) { err = "invalid patch (row, col, h, w)"; return false; }
            } else if (a[0] < 0 || a[0] >= c.pos_side * c.pos_side) {
                err = "position id out of range";
                return false;
            }
        }
        if (c.vision_kind == 0 && (merge_perm || win_perm)) { err = "qwen35 vision takes block-major patches (no permutations)"; return false; }
        if (c.vision_kind == 1 && !merge_perm) { err = "siglip vision needs merge_perm"; return false; }
        if (win_perm && !has_vm) { err = "window merger tensors are not in this pack"; return false; }
        if (win_perm && !check_perm(win_perm, N, err)) return false;
        if (merge_perm && !check_perm(merge_perm, win_perm ? N / 4 : N, err)) return false;
        return true;
    }

    void vis_attention(id<MTLComputeCommandEncoder> e, id<MTLBuffer> cu, int n_seg, int max_seg) {
        VisAttnParams ap{c.v_heads, vDh(), 3 * c.vD, n_seg, kLog2e / std::sqrt((float)vDh())};
        [e setComputePipelineState:vDh() == 64 ? p_fa2_vis64 : p_fa2_vis72];
        [e setBuffer:v_qkv16 offset:0 atIndex:0];
        [e setBuffer:v_attn offset:0 atIndex:1];
        [e setBuffer:cu offset:0 atIndex:2];
        [e setBytes:&ap length:sizeof(ap) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((max_seg + 31) / 32, c.v_heads, n_seg) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    bool vis_block(Submit& sub, const VisBlock& b, int N, id<MTLBuffer> cu, int n_seg, int max_seg) {
        int D = c.vD;
        id<MTLComputeCommandEncoder> e = sub.enc;
        norm_rows(e, true, v_x, b.ln1_w, b.ln1_b, v_xn, N, D, c.v_eps, true);
        if (c.vision_kind == 0) {
            if (!gemm(e, v_xn, 0, b.qkv_w, &b.qkv_b, v_qkv32, 0, N, 3 * D, D, kEpiFloat)) return false;
            VisRopeParams rp{N, c.v_heads, vDh()};
            [e setBuffer:v_qkv32 offset:0 atIndex:0];
            [e setBuffer:v_qkv16 offset:0 atIndex:1];
            [e setBuffer:v_aux offset:0 atIndex:2];
            [e setBuffer:inv_vis offset:0 atIndex:3];
            [e setBytes:&rp length:sizeof(rp) atIndex:4];
            grid2(e, p_vis_rope, 3 * D, N);
        } else if (!gemm(e, v_xn, 0, b.qkv_w, &b.qkv_b, v_qkv16, 0, N, 3 * D, D, kEpiStore)) {
            return false;
        }
        sub.mark("vis_qkv");
        e = sub.enc;
        vis_attention(e, cu, n_seg, max_seg);
        sub.mark("vis_attn");
        e = sub.enc;
        if (!gemm(e, v_attn, 0, b.proj_w, &b.proj_b, v_x, 0, N, D, D, kEpiResidual)) return false;
        norm_rows(e, true, v_x, b.ln2_w, b.ln2_b, v_xn, N, D, c.v_eps, true);
        if (!gemm_gelu(e, b.fc1_w, b.fc1_b, N, c.v_inter, D, false)) return false;
        sub.mark("vis_fc1");
        e = sub.enc;
        bool ok = gemm(e, v_mlp, 0, b.fc2_w, &b.fc2_b, v_x, 0, N, D, c.v_inter, kEpiResidual);
        sub.mark("vis_fc2");
        return ok;
    }

    // MiniCPM layer-6 window merger: N tokens (window order) -> N/4 tokens in v_x.
    bool window_merger(Submit& sub, int N) {
        int D = c.vD, N4 = N / 4;
        id<MTLComputeCommandEncoder> e = sub.enc;
        gather(e, v_x, v_x2, v_perm2, N, D);
        norm_rows(e, true, v_x2, vm.ln1_w, vm.ln1_b, v_xn, N, D, c.v_eps, true);
        if (!gemm(e, v_xn, 0, vm.qkv_w, &vm.qkv_b, v_qkv16, 0, N, 3 * D, D, kEpiStore)) return false;
        WinAttnParams wp{N4, c.v_heads, vDh(), 1.0f / std::sqrt((float)vDh())};
        [e setComputePipelineState:p_win4];
        [e setBuffer:v_qkv16 offset:0 atIndex:0];
        [e setBuffer:v_attn offset:0 atIndex:1];
        [e setBytes:&wp length:sizeof(wp) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(N4, c.v_heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        sub.mark("vm_attn");
        e = sub.enc;
        if (!gemm(e, v_attn, 0, vm.proj_w, &vm.proj_b, v_x2, 0, N, D, D, kEpiResidual)) return false;
        GatherParams mp{N4, D};
        [e setComputePipelineState:p_mean4];
        [e setBuffer:v_x2 offset:0 atIndex:0];
        [e setBuffer:v_x offset:0 atIndex:1];
        [e setBytes:&mp length:sizeof(mp) atIndex:2];
        [e dispatchThreads:MTLSizeMake(D, N4, 1) threadsPerThreadgroup:MTLSizeMake(std::min(D, 256), 1, 1)];
        norm_rows(e, true, v_x2, vm_pre_w, vm_pre_b, v_xn, N4, 4 * D, c.v_eps, true);
        if (!gemm_gelu(e, vm.fc1_w, vm.fc1_b, N4, c.vm_inter, 4 * D, false)) return false;
        sub.mark("vm_fc1");
        e = sub.enc;
        bool ok = gemm(e, v_mlp, 0, vm.fc2_w, &vm.fc2_b, v_x, 0, N4, D, c.vm_inter, kEpiResidual);
        sub.mark("vm_fc2");
        return ok;
    }

    bool vis_merger(id<MTLComputeCommandEncoder> e, int N) {
        int D = c.vD, N4 = N / 4;
        if (c.vision_kind == 0) {
            norm_rows(e, true, v_x, mg_ln_w, mg_ln_b, v_xn, N, D, c.v_eps, true);
        } else {
            norm_rows(e, true, v_x, post_ln_w, post_ln_b, v_x2, N, D, c.v_eps, false);
            gather(e, v_x2, v_x, v_perm, N, D);
            norm_rows(e, true, v_x, mg_ln_w, mg_ln_b, v_xn, N4, 4 * D, c.v_eps, true);
        }
        if (!gemm_gelu(e, mg_fc1_w, mg_fc1_b, N4, c.merger_hidden, c.merger_in, true)) return false;
        return gemm(e, v_mlp, 0, mg_fc2_w, &mg_fc2_b, feat, 0, N4, c.vis_out, c.merger_hidden, kEpiFloat);
    }

    // Returns rows written to out (features, or hidden after stop_block blocks), -1 on error.
    int encode_image(const float* patches, int N, const int* aux, const int* cu, int n_seg, const int* win_perm,
                     const int* merge_perm, int stop_block, float* out, long long out_cap, float* ms, std::string& err) {
        if (!patches || !aux || !cu) { err = "null vision input"; return -1; }
        if (!check_vision_inputs(N, aux, cu, n_seg, win_perm, merge_perm, err)) return -1;
        if (stop_block > c.v_layers) { err = "stop_block beyond vision depth"; return -1; }
        auto t0 = std::chrono::steady_clock::now();
        ensure_N(N);
        size_t fcap = (size_t)(N / 4) * c.vis_out * 4;
        if (fcap > cap_feat) { feat = buf(fcap); cap_feat = fcap; }
        n_feat = 0;
        if (!has_room(err)) return no_vision();
        std::memcpy(v_p32.contents, patches, (size_t)N * c.patch_k * 4);
        std::memcpy(v_aux.contents, aux, (size_t)N * 16);
        std::memcpy(v_cu.contents, cu, (size_t)(n_seg + 1) * 4);
        int max_seg = 0;
        for (int s = 0; s < n_seg; ++s) max_seg = std::max(max_seg, cu[s + 1] - cu[s]);
        if (win_perm) {
            std::memcpy(v_perm2.contents, win_perm, (size_t)N * 4);
            int* cu2 = (int*)v_cu2.contents;
            for (int s = 0; s <= n_seg; ++s) cu2[s] = cu[s] / 4;
        }
        if (merge_perm) std::memcpy(v_perm.contents, merge_perm, (size_t)(win_perm ? N / 4 : N) * 4);

        Submit sub;
        sub.queue = ctx.queue;
        sub.profile = profile;
        sub.fine = layers_per_commit == -2;
        sub.begin();
        id<MTLComputeCommandEncoder> e = sub.enc;
        PatchCastParams pc{N, c.patch_k, c.patch_k_pad};
        [e setBuffer:v_p32 offset:0 atIndex:0];
        [e setBuffer:v_p16 offset:0 atIndex:1];
        [e setBytes:&pc length:sizeof(pc) atIndex:2];
        grid2(e, p_patch_cast, c.patch_k_pad, N);
        if (!gemm(e, v_p16, 0, patch_w, &patch_b, v_x, 0, N, c.vD, c.patch_k_pad, kEpiFloat)) { err = "gemm pipeline failed"; return -1; }
        PosParams pp{N, c.vD, c.pos_side};
        [e setBuffer:v_x offset:0 atIndex:0];
        [e setBuffer:wts.buf offset:vpos atIndex:1];
        [e setBuffer:v_aux offset:0 atIndex:2];
        [e setBytes:&pp length:sizeof(pp) atIndex:3];
        grid2(e, c.vision_kind == 0 ? p_pos_bilinear : p_pos_gather, c.vD, N);
        int n_cur = N, seg_cur = max_seg;
        id<MTLBuffer> cu_cur = v_cu;
        int out_rows = -1, out_width = c.vD;
        for (int j = 0; j < c.v_layers; ++j) {
            if (stop_block == j) { out_rows = n_cur; break; }
            if (!vis_block(sub, VB[j], n_cur, cu_cur, n_seg, seg_cur)) { err = "gemm pipeline failed"; return -1; }
            e = sub.enc;
            if (win_perm && j == c.insert_layer) {
                if (!window_merger(sub, n_cur)) { err = "gemm pipeline failed"; return -1; }
                e = sub.enc;
                n_cur /= 4; seg_cur /= 4; cu_cur = v_cu2;
            }
            if (!profile && !sub.fine && layers_per_commit != 0 && (layers_per_commit < 0 || (j + 1) % layers_per_commit == 0)) {
                sub.split();
                e = sub.enc;
            }
        }
        if (stop_block == c.v_layers) out_rows = n_cur;
        bool full = out_rows < 0;
        if (full) {
            if (!vis_merger(e, n_cur)) { err = "gemm pipeline failed"; return -1; }
            out_rows = n_cur / 4;
            out_width = c.vis_out;
        }
        if (!sub.finish(err)) return no_vision();
        if (full) n_feat = out_rows;
        if (out) {
            if ((long long)out_rows * out_width > out_cap) { err = "output buffer too small"; return -1; }
            std::memcpy(out, full ? feat.contents : v_x.contents, (size_t)out_rows * out_width * 4);
        }
        if (ms) *ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return out_rows;
    }

    // ---------------------------------------------------------------------------------------
    // LM prefill
    // ---------------------------------------------------------------------------------------
    void gdn_prefill(Submit& sub, const LmLayer& l, int T) {
        id<MTLComputeCommandEncoder> e = sub.enc;
        int P = P_gdn(), C = 2 * KD() + VD();
        size_t ho = (size_t)l.sub * C * (c.conv_k - 1) * 4;
        GdnPrepParams gp{T, P, c.lk_heads, c.lv_heads, c.lk_dim, c.lv_dim, c.conv_k, 0};
        [e setComputePipelineState:p_gdn_prep];
        [e setBuffer:t_proj offset:0 atIndex:0];
        [e setBuffer:wts.buf offset:l.conv_w atIndex:1];
        [e setBuffer:conv_hist offset:ho atIndex:2];
        [e setBuffer:wts.buf offset:l.neg_a atIndex:3];
        [e setBuffer:wts.buf offset:l.dt_bias atIndex:4];
        [e setBuffer:t_q offset:0 atIndex:5];
        [e setBuffer:t_k offset:0 atIndex:6];
        [e setBuffer:t_v offset:0 atIndex:7];
        [e setBuffer:t_g offset:0 atIndex:8];
        [e setBuffer:t_b offset:0 atIndex:9];
        [e setBuffer:st_buf offset:0 atIndex:10];
        [e setBytes:&gp length:sizeof(gp) atIndex:11];
        [e dispatchThreadgroups:MTLSizeMake(T, c.lk_heads, 1) threadsPerThreadgroup:MTLSizeMake(c.lk_dim, 1, 1)];
        sub.mark("gdn_prep");
        conv_update(sub.enc, l, t_proj, T, 0);
        sub.mark("gdn_conv");
        scan(sub.enc, l, t_q, t_k, t_v, t_g, t_b, t_y, T, 0);
        sub.mark("gdn_scan");
        GatedNormParams np{T, c.lv_heads, c.lv_dim, P, 2 * KD() + VD(), 1, 0, c.eps};
        gated_norm(sub.enc, l, t_y, t_proj, t_o16, np);
        sub.mark("gdn_gnorm");
    }

    void conv_update(id<MTLComputeCommandEncoder> e, const LmLayer& l, id<MTLBuffer> proj, int T, int use_state) {
        int C = 2 * KD() + VD();
        ConvHistParams cp{T, P_gdn(), C, c.conv_k - 1, use_state};
        [e setBuffer:proj offset:0 atIndex:0];
        [e setBuffer:conv_hist offset:(size_t)l.sub * C * (c.conv_k - 1) * 4 atIndex:1];
        [e setBuffer:st_buf offset:0 atIndex:2];
        [e setBytes:&cp length:sizeof(cp) atIndex:3];
        grid2(e, p_conv_hist, C, 1);
    }

    void scan(id<MTLComputeCommandEncoder> e, const LmLayer& l, id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v,
              id<MTLBuffer> g, id<MTLBuffer> b, id<MTLBuffer> y, int T, int use_state) {
        GdnScanParams sp{T, c.lk_heads, c.lv_heads, use_state};
        [e setComputePipelineState:p_gdn_scan];
        [e setBuffer:q offset:0 atIndex:0];
        [e setBuffer:k offset:0 atIndex:1];
        [e setBuffer:v offset:0 atIndex:2];
        [e setBuffer:g offset:0 atIndex:3];
        [e setBuffer:b offset:0 atIndex:4];
        [e setBuffer:gdn_state offset:(size_t)l.sub * c.lv_heads * c.lv_dim * c.lk_dim * 4 atIndex:5];
        [e setBuffer:y offset:0 atIndex:6];
        [e setBuffer:st_buf offset:0 atIndex:7];
        [e setBytes:&sp length:sizeof(sp) atIndex:8];
        // 4 simdgroups x 4 value columns per threadgroup -> 16 columns.
        [e dispatchThreadgroups:MTLSizeMake(c.lv_heads, c.lv_dim / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void gated_norm(id<MTLComputeCommandEncoder> e, const LmLayer& l, id<MTLBuffer> y, id<MTLBuffer> proj,
                    id<MTLBuffer> out, const GatedNormParams& np) {
        [e setComputePipelineState:p_gated_norm];
        [e setBuffer:y offset:0 atIndex:0];
        [e setBuffer:proj offset:0 atIndex:1];
        [e setBuffer:wts.buf offset:l.gnorm atIndex:2];
        [e setBuffer:out offset:0 atIndex:3];
        [e setBuffer:st_buf offset:0 atIndex:4];
        [e setBytes:&np length:sizeof(np) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(np.T, c.lv_heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void fa_prep(id<MTLComputeCommandEncoder> e, const LmLayer& l, id<MTLBuffer> proj, id<MTLBuffer> pos3,
                 id<MTLBuffer> qout, int T, int use_state) {
        FaPrepParams fp{T, P_fa(), c.heads, c.kv_heads, c.head_dim, c.rot, c.sec_h, c.sec_w, max_ctx, 0, use_state,
                        use_state ? 0 : 1, c.eps};
        size_t co = (size_t)l.sub * c.kv_heads * max_ctx * c.head_dim * 2;
        [e setComputePipelineState:p_fa_prep];
        [e setBuffer:proj offset:0 atIndex:0];
        [e setBuffer:wts.buf offset:l.q_norm atIndex:1];
        [e setBuffer:wts.buf offset:l.k_norm atIndex:2];
        [e setBuffer:pos3 offset:0 atIndex:3];
        [e setBuffer:inv_lm offset:0 atIndex:4];
        [e setBuffer:qout offset:0 atIndex:5];
        [e setBuffer:kcache offset:co atIndex:6];
        [e setBuffer:vcache offset:co atIndex:7];
        [e setBuffer:st_buf offset:0 atIndex:8];
        [e setBytes:&fp length:sizeof(fp) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(T, c.heads + 2 * c.kv_heads, 1) threadsPerThreadgroup:MTLSizeMake(c.head_dim, 1, 1)];
    }

    void fa_prefill(Submit& sub, const LmLayer& l, int T) {
        fa_prep(sub.enc, l, t_proj, t_pos3, t_q16, T, 0);
        sub.mark("fa_prep");
        id<MTLComputeCommandEncoder> e = sub.enc;
        size_t co = (size_t)l.sub * c.kv_heads * max_ctx * c.head_dim * 2;
        LmAttnParams ap{T, c.heads, c.kv_heads, max_ctx, 0, P_fa(), AD() + 2 * c.kv_heads * c.head_dim,
                        kLog2e / std::sqrt((float)c.head_dim)};
        [e setComputePipelineState:p_fa2_lm];
        [e setBuffer:t_q16 offset:0 atIndex:0];
        [e setBuffer:kcache offset:co atIndex:1];
        [e setBuffer:vcache offset:co atIndex:2];
        [e setBuffer:t_proj offset:0 atIndex:3];
        [e setBuffer:t_o16 offset:0 atIndex:4];
        [e setBytes:&ap length:sizeof(ap) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((T + 15) / 16, c.heads, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        sub.mark("fa_attn");
    }

    bool lm_layer_prefill(Submit& sub, const LmLayer& l, int T) {
        int D = c.D;
        norm_rows(sub.enc, false, t_h, l.in_norm, 0, t_xn, T, D, c.eps, true);
        sub.mark("rmsnorm");
        if (!gemm(sub.enc, t_xn, 0, l.proj.w, nullptr, t_proj, 0, T, l.proj.N, D, kEpiFloat)) return false;
        sub.mark(l.full ? "gemm_qkvg" : "gemm_inproj");
        if (l.full) fa_prefill(sub, l, T);
        else gdn_prefill(sub, l, T);
        if (!gemm(sub.enc, t_o16, 0, l.out.w, nullptr, t_h, 0, T, D, l.out.K, kEpiResidual)) return false;
        sub.mark("gemm_out");
        norm_rows(sub.enc, false, t_h, l.post_norm, 0, t_xn, T, D, c.eps, true);
        sub.mark("rmsnorm");
        // Keep paired SwiGLU to small dispatches and use FP32 gate/up rows otherwise.
        if (m4.ready && T >= 4 && T <= 8 &&
            m4.encode(sub.enc, t_xn, 0, wts.buf, l.gate_up.w, nil, 0, false,
                      t_act, 0, T, c.inter, D, tfmetal::M4_EPI_SWIGLU)) {
            sub.mark("gemm_gateup");
        } else {
            if (!gemm(sub.enc, t_xn, 0, l.gate_up.w, nullptr, t_proj, 0, T, 2 * c.inter, D, kEpiFloat)) return false;
            sub.mark("gemm_gateup");
            GatherParams sp{T, c.inter};
            [sub.enc setBuffer:t_proj offset:0 atIndex:0];
            [sub.enc setBuffer:t_act offset:0 atIndex:1];
            [sub.enc setBytes:&sp length:sizeof(sp) atIndex:2];
            grid2(sub.enc, p_swiglu, c.inter, T);
            sub.mark("swiglu");
        }
        bool ok = gemm(sub.enc, t_act, 0, l.down.w, nullptr, t_h, 0, T, D, c.inter, kEpiResidual);
        sub.mark("gemm_down");
        return ok;
    }

    bool check_prompt(const int* ids, int T, const int* img_row, const int* pos3, std::string& err) {
        if (!ids || !pos3 || T <= 0) { err = "empty prompt"; return false; }
        if (T + 1 >= max_ctx) { err = "prompt does not fit max_ctx"; return false; }
        for (int t = 0; t < T; ++t) {
            if (ids[t] < 0 || ids[t] >= c.vocab) { err = "token id out of vocabulary"; return false; }
            int r = img_row ? img_row[t] : -1;
            if (r < -1 || r >= n_feat) { err = "image row out of range (encode the image first)"; return false; }
        }
        return true;
    }

    void reset_state(id<MTLCommandBuffer> cb, int T, int next_rope) {
        id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
        [b fillBuffer:gdn_state range:NSMakeRange(0, gdn_state.length) value:0];
        [b fillBuffer:conv_hist range:NSMakeRange(0, conv_hist.length) value:0];
        [b endEncoding];
        Q35State* st = (Q35State*)st_buf.contents;
        std::memset(st, 0, sizeof(*st));
        st->n_ctx = T;
        st->rope_pos = next_rope;
        st->max_ctx = max_ctx;
        st->max_new = 1;
    }

    // Encodes embedding + layers [0, n_layers) of the prompt into sub. Also makes room for n_tokens
    // generated tokens and logits_bytes of logits, as nothing can be refused once the pass is open.
    bool encode_prefill(Submit& sub, const int* ids, int T, const int* img_row, const int* pos3, int next_rope,
                        int n_layers, int n_tokens, size_t logits_bytes, std::string& err) {
        if (!check_prompt(ids, T, img_row, pos3, err)) return false;
        ensure_T(T);
        ensure_tokens(n_tokens);
        if (logits_bytes > cap_logits) { t_logits = buf(logits_bytes); cap_logits = logits_bytes; }
        if (!has_room(err)) { no_text(); return false; }
        std::memcpy(t_ids.contents, ids, (size_t)T * 4);
        int* rows = (int*)t_rows.contents;
        for (int t = 0; t < T; ++t) rows[t] = img_row ? img_row[t] : -1;
        std::memcpy(t_pos3.contents, pos3, (size_t)T * 3 * 4);
        sub.queue = ctx.queue;
        sub.profile = profile;
        sub.fine = layers_per_commit == -2;
        sub.cb = [ctx.queue commandBuffer];
        reset_state(sub.cb, T, next_rope);
        sub.enc = [sub.cb computeCommandEncoder];
        id<MTLComputeCommandEncoder> e = sub.enc;
        EmbedParams ep{T, c.D};
        [e setBuffer:t_ids offset:0 atIndex:0];
        [e setBuffer:t_rows offset:0 atIndex:1];
        [e setBuffer:wts.buf offset:embed.w atIndex:2];
        [e setBuffer:(feat ? feat : dummy) offset:0 atIndex:3];
        [e setBuffer:t_h offset:0 atIndex:4];
        [e setBytes:&ep length:sizeof(ep) atIndex:5];
        grid2(e, p_embed_rows, c.D, T);
        sub.mark("embed");
        for (int i = 0; i < n_layers; ++i) {
            if (!lm_layer_prefill(sub, L[i], T)) { err = "gemm pipeline failed"; return false; }
            if (!profile && !sub.fine && layers_per_commit != 0 && (layers_per_commit < 0 || (i + 1) % layers_per_commit == 0)) sub.split();
        }
        return true;
    }

    // ---------------------------------------------------------------------------------------
    // Decode
    // ---------------------------------------------------------------------------------------
    int lin_fmt(const Lin& w) const {
        if (wfmt == kFmtBf12) return (w.bf >= 0 && w.bf < (int)bf12.mats.size() && bf12.mats[w.bf].valid) ? kFmtBf12 : kFmtF16;
        if (wfmt == kFmtQ8 && w.has_q8) return kFmtQ8;
        return kFmtF16;
    }

    void gemv(id<MTLComputeCommandEncoder> e, const Lin& w, id<MTLBuffer> X, size_t xoff, const size_t* norm_off,
              id<MTLBuffer> Y, int epi, int write_logits, int tg0 = 0, int n_tg = -1) {
        int f = lin_fmt(w);
        int N = epi == kGemvSwiglu ? w.N / 2 : w.N;
        int n_esc = 0;
        [e setComputePipelineState:p_gemv[f]];
        [e setBuffer:X offset:xoff atIndex:0];
        if (norm_off) [e setBuffer:wts.buf offset:*norm_off atIndex:1];
        else [e setBuffer:dummy offset:0 atIndex:1];
        [e setBuffer:wts.buf offset:w.w atIndex:2];
        if (f == kFmtBf12) {
            const tfmetal::Bf12Matrix& m = bf12.mats[w.bf];
            n_esc = m.n_esc;
            [e setBuffer:bf12.b_hi8 offset:m.hi8_off atIndex:3];
            [e setBuffer:bf12.b_lo4 offset:m.lo4_off atIndex:4];
            [e setBuffer:(bf12.b_esc_ptr ? bf12.b_esc_ptr : dummy) offset:(bf12.b_esc_ptr ? m.esc_ptr_off : 0) atIndex:5];
            [e setBuffer:(bf12.b_esc_col ? bf12.b_esc_col : dummy) offset:(bf12.b_esc_col ? m.esc_col_off : 0) atIndex:6];
            [e setBuffer:(bf12.b_esc_val ? bf12.b_esc_val : dummy) offset:(bf12.b_esc_val ? m.esc_val_off : 0) atIndex:7];
        } else {
            for (int i = 3; i <= 7; ++i) [e setBuffer:dummy offset:0 atIndex:i];
        }
        if (f == kFmtQ8) {
            [e setBuffer:wts.buf offset:w.q8 atIndex:8];
            [e setBuffer:wts.buf offset:w.q8s atIndex:9];
        } else {
            [e setBuffer:dummy offset:0 atIndex:8];
            [e setBuffer:dummy offset:0 atIndex:9];
        }
        [e setBuffer:Y offset:0 atIndex:10];
        [e setBuffer:d_part offset:0 atIndex:11];
        [e setBuffer:st_buf offset:0 atIndex:12];
        Q35GemvParams gp{N, w.K, epi, norm_off ? 1 : 0, write_logits, n_esc, c.eps, tg0};
        [e setBytes:&gp length:sizeof(gp) atIndex:13];
        int rows_per_tg = epi == kGemvSwiglu ? 8 : 16;  // 4 simdgroups x (2 SwiGLU outputs | 4 rows)
        if (n_tg < 0) n_tg = (N + rows_per_tg - 1) / rows_per_tg - tg0;
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void argmax_commit(id<MTLComputeCommandEncoder> e, int first) {
        ArgFinParams ap{n_part, first};
        [e setComputePipelineState:p_argmax];
        [e setBuffer:d_part offset:0 atIndex:0];
        [e setBuffer:st_buf offset:0 atIndex:1];
        [e setBuffer:d_tokens offset:0 atIndex:2];
        [e setBytes:&ap length:sizeof(ap) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }

    // Tied-embedding logits GEMV over the whole vocabulary (~3.5 ms in FP16 for 248k rows on M3 Pro).
    // In the 60 Hz UI mode it is issued as 4 dispatches in separate command buffers.
    void logits_last(Submit& sub, id<MTLBuffer> h, size_t hoff, int write_logits) {
        const int n_tg = (c.vocab + 15) / 16;
        const int chunks = layers_per_commit == -2 ? 4 : 1;
        const int per = (n_tg + chunks - 1) / chunks;
        for (int t0 = 0; t0 < n_tg; t0 += per) {
            if (t0 > 0 && profile) sub.mark("gemv_logits");
            else if (t0 > 0) sub.split();
            gemv(sub.enc, embed, h, hoff, &lm_norm, d_logits, kGemvLogits, write_logits, t0, std::min(per, n_tg - t0));
        }
    }

    void decode_layer(Submit& sub, const LmLayer& l) {
        gemv(sub.enc, l.proj, d_h, 0, &l.in_norm, d_proj, kGemvStore, 0);
        sub.mark(l.full ? "gemv_qkvg" : "gemv_inproj");
        id<MTLComputeCommandEncoder> e = sub.enc;
        if (l.full) {
            fa_prep(e, l, d_proj, dummy, d_q, 1, 1);
            size_t co = (size_t)l.sub * c.kv_heads * max_ctx * c.head_dim * 2;
            DecAttnParams ap{c.heads, c.kv_heads, max_ctx, P_fa(), AD() + 2 * c.kv_heads * c.head_dim, 1.0f / std::sqrt((float)c.head_dim)};
            [e setComputePipelineState:p_fa_dec];
            [e setBuffer:d_q offset:0 atIndex:0];
            [e setBuffer:kcache offset:co atIndex:1];
            [e setBuffer:vcache offset:co atIndex:2];
            [e setBuffer:d_proj offset:0 atIndex:3];
            [e setBuffer:d_o offset:0 atIndex:4];
            [e setBuffer:st_buf offset:0 atIndex:5];
            [e setBytes:&ap length:sizeof(ap) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(c.heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            sub.mark("fa_decode");
        } else {
            int P = P_gdn();
            GdnPrepParams gp{1, P, c.lk_heads, c.lv_heads, c.lk_dim, c.lv_dim, c.conv_k, 1};
            [e setComputePipelineState:p_gdn_prep];
            [e setBuffer:d_proj offset:0 atIndex:0];
            [e setBuffer:wts.buf offset:l.conv_w atIndex:1];
            [e setBuffer:conv_hist offset:(size_t)l.sub * (2 * KD() + VD()) * (c.conv_k - 1) * 4 atIndex:2];
            [e setBuffer:wts.buf offset:l.neg_a atIndex:3];
            [e setBuffer:wts.buf offset:l.dt_bias atIndex:4];
            [e setBuffer:d_q offset:0 atIndex:5];
            [e setBuffer:d_k offset:0 atIndex:6];
            [e setBuffer:d_v offset:0 atIndex:7];
            [e setBuffer:d_g offset:0 atIndex:8];
            [e setBuffer:d_b offset:0 atIndex:9];
            [e setBuffer:st_buf offset:0 atIndex:10];
            [e setBytes:&gp length:sizeof(gp) atIndex:11];
            [e dispatchThreadgroups:MTLSizeMake(1, c.lk_heads, 1) threadsPerThreadgroup:MTLSizeMake(c.lk_dim, 1, 1)];
            conv_update(e, l, d_proj, 1, 1);
            scan(e, l, d_q, d_k, d_v, d_g, d_b, d_y, 1, 1);
            GatedNormParams np{1, c.lv_heads, c.lv_dim, P, 2 * KD() + VD(), 0, 1, c.eps};
            gated_norm(e, l, d_y, d_proj, d_o, np);
            sub.mark("gdn_step");
        }
        gemv(sub.enc, l.out, d_o, 0, nullptr, d_h, kGemvAdd, 0);
        sub.mark("gemv_out");
        gemv(sub.enc, l.gate_up, d_h, 0, &l.post_norm, d_act, kGemvSwiglu, 0);
        sub.mark("gemv_glu");
        gemv(sub.enc, l.down, d_act, 0, nullptr, d_h, kGemvAdd, 0);
        sub.mark("gemv_down");
    }

    void decode_step(Submit& sub, int write_logits) {
        id<MTLComputeCommandEncoder> e = sub.enc;
        EmbedParams ep{1, c.D};
        [e setComputePipelineState:p_embed_state];
        [e setBuffer:st_buf offset:0 atIndex:0];
        [e setBuffer:wts.buf offset:embed.w atIndex:1];
        [e setBuffer:d_h offset:0 atIndex:2];
        [e setBytes:&ep length:sizeof(ep) atIndex:3];
        [e dispatchThreads:MTLSizeMake(c.D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        sub.mark("embed");
        for (int i = 0; i < c.layers; ++i) {
            decode_layer(sub, L[i]);
            if (!profile && layers_per_commit != 0 && (layers_per_commit < 0 || (i + 1) % layers_per_commit == 0)) sub.split();
        }
        logits_last(sub, d_h, 0, write_logits);
        sub.mark("gemv_logits");
        argmax_commit(sub.enc, 0);
        sub.mark("argmax");
    }

    // ---------------------------------------------------------------------------------------
    // Public operations
    // ---------------------------------------------------------------------------------------
    int prefill(const int* ids, int T, const int* img_row, const int* pos3, int next_rope, int stop_layer,
                int logits_mode, float* out, long long out_cap, float* ms, std::string& err) {
        auto t0 = std::chrono::steady_clock::now();
        int n_layers = stop_layer >= 0 ? std::min(stop_layer, c.layers) : c.layers;
        if (logits_mode < 0 || logits_mode > 2) { err = "logits_mode must be 0, 1 or 2"; return -1; }
        if (stop_layer >= 0 && logits_mode != 0) { err = "stop_layer returns hidden states; use logits_mode 0"; return -1; }
        const size_t logits_bytes = logits_mode == 2 ? (size_t)T * c.vocab * 4 : 0;
        Submit sub;
        if (!encode_prefill(sub, ids, T, img_row, pos3, next_rope, n_layers, logits_mode == 1, logits_bytes, err)) return -1;
        long long need = stop_layer >= 0 ? (long long)T * c.D : logits_mode == 1 ? c.vocab : logits_mode == 2 ? (long long)T * c.vocab : 0;
        if (need > 0 && (!out || out_cap < need)) { err = "output buffer too small"; return -1; }
        if (logits_mode == 1) {
            logits_last(sub, t_h, (size_t)(T - 1) * c.D * 4, 1);
            argmax_commit(sub.enc, 1);
        } else if (logits_mode == 2) {
            norm_rows(sub.enc, false, t_h, lm_norm, 0, t_xn, T, c.D, c.eps, true);
            if (!gemm(sub.enc, t_xn, 0, embed.w, nullptr, t_logits, 0, T, c.vocab, c.D, kEpiFloat)) { err = "gemm pipeline failed"; return -1; }
        }
        if (!sub.finish(err)) return no_text();
        if (stop_layer >= 0) std::memcpy(out, t_h.contents, (size_t)T * c.D * 4);
        else if (logits_mode == 1) std::memcpy(out, d_logits.contents, (size_t)c.vocab * 4);
        else if (logits_mode == 2) std::memcpy(out, t_logits.contents, (size_t)T * c.vocab * 4);
        if (ms) *ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return T;
    }

    // One decode step on `token` at the current position; returns the greedy next token.
    int decode_logits(int token, float* out, long long out_cap, std::string& err) {
        Q35State* st = (Q35State*)st_buf.contents;
        if (token < 0 || token >= c.vocab) { err = "token id out of vocabulary"; return -1; }
        if (st->max_ctx != max_ctx || st->n_ctx <= 0) { err = "run prefill before decode"; return -1; }
        if (st->n_ctx + 1 >= max_ctx) { err = "context full"; return -1; }
        if (out && out_cap < c.vocab) { err = "output buffer too small"; return -1; }
        ensure_tokens(1);
        if (!has_room(err)) return no_text();
        st->cur_tok = token; st->done = 0; st->n_gen = 0; st->max_new = 1; st->n_eos = 0;
        Submit sub;
        sub.queue = ctx.queue;
        sub.profile = profile;
        sub.begin();
        decode_step(sub, out ? 1 : 0);
        if (!sub.finish(err)) return no_text();
        if (out) std::memcpy(out, d_logits.contents, (size_t)c.vocab * 4);
        return ((int*)d_tokens.contents)[0];
    }

    int generate(const int* ids, int T, const int* img_row, const int* pos3, int next_rope, int max_new,
                 const int* eos, int n_eos, int* out_tokens, float* ms2, std::string& err) {
        if (max_new <= 0 || !out_tokens) { err = "max_new must be positive"; return -1; }
        if (n_eos < 0 || n_eos > kMaxEos || (n_eos > 0 && !eos)) { err = "at most 8 eos ids"; return -1; }
        auto t0 = std::chrono::steady_clock::now();
        Submit sub;
        if (!encode_prefill(sub, ids, T, img_row, pos3, next_rope, c.layers, max_new, 0, err)) return -1;
        Q35State* st = (Q35State*)st_buf.contents;
        st->max_new = max_new;
        st->n_eos = n_eos;
        for (int i = 0; i < n_eos; ++i) st->eos[i] = eos[i];
        logits_last(sub, t_h, (size_t)(T - 1) * c.D * 4, 0);
        argmax_commit(sub.enc, 1);
        if (!sub.finish(err)) return no_text();
        auto t1 = std::chrono::steady_clock::now();
        int steps_left = max_new - 1;
        int chunk = layers_per_commit != 0 ? 1 : std::max(1, steps_per_commit);
        id<MTLCommandBuffer> prev = nil;
        std::vector<id<MTLCommandBuffer>> prev_chain;
        while (steps_left > 0 && !st->done) {
            Submit s;
            s.queue = ctx.queue;
            s.begin();
            int n = std::min(chunk, steps_left);
            for (int k = 0; k < n; ++k) decode_step(s, 0);
            steps_left -= n;
            [s.enc endEncoding];
            [s.cb commit];
            if (prev) {
                tfmetal::wait_until_done(prev);
                if (tfmetal::cb_chain_failed(prev, prev_chain, err)) { tfmetal::wait_until_done(s.cb); return no_text(); }
            }
            prev = s.cb;
            prev_chain = s.earlier;
        }
        if (prev) {
            tfmetal::wait_until_done(prev);
            if (tfmetal::cb_chain_failed(prev, prev_chain, err)) return no_text();
        }
        int n = std::min(st->n_gen, max_new);
        std::memcpy(out_tokens, d_tokens.contents, (size_t)n * 4);
        if (ms2) {
            ms2[0] = std::chrono::duration<float, std::milli>(t1 - t0).count();
            ms2[1] = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t1).count();
        }
        return n;
    }

    ~Engine() {
        m4.destroy();
        tfmetal::destroy_bf12_pool(bf12);
        tfmetal::unmap_weights(wts);
        tfmetal::destroy_context(ctx_dec);
        tfmetal::destroy_context(ctx);
    }
};

bool read_shader(const char* provided, const char* file, std::string& out, std::string& err) {
    std::string p = tfmetal::resolve_shader_path(provided, file, "qwen35_vlm");
    if (p.empty()) { err = std::string("shader not found: ") + file; return false; }
    return tfmetal::read_text_file(p, out, err);
}

}  // namespace

// =============================================================================================
// C ABI
// =============================================================================================
extern "C" {

const char* tf_q35_last_error() { return g_last_error.c_str(); }

void* tf_q35_create(const char* common_msl, const char* q35_msl, const char* dec_msl, const char* tfw_path,
                    int weight_mode, int max_ctx) {
    @autoreleasepool {
        try {
            g_last_error.clear();
            if (!tfw_path) { g_last_error = "tfw_path is null"; return nullptr; }
            std::string s_common, s_q35, s_dec;
            if (!read_shader(common_msl, "tf_metal_common.metal", s_common, g_last_error) ||
                !read_shader(q35_msl, "tf_qwen35_vlm.metal", s_q35, g_last_error) ||
                !read_shader(dec_msl, "tf_transformer_dec.metal", s_dec, g_last_error)) {
                return nullptr;
            }
            auto e = std::make_unique<Engine>();
            if (!e->init(s_common, s_q35, s_dec, tfw_path, weight_mode, max_ctx, g_last_error)) {
                return nullptr;
            }
            return e.release();
        } catch (const std::exception& ex) {
            g_last_error = std::string("create failed: ") + ex.what();
            return nullptr;
        }
    }
}

void tf_q35_destroy(void* h) {
    @autoreleasepool {
        delete static_cast<Engine*>(h);
    }
}

// info[0..13]: vision_kind, lm_hidden, vocab, lm_layers, vis_hidden, vis_out, patch_k, max_ctx,
//              active decode format (0 fp16, 1 bf12, 2 q8), bf12 matrices valid, bf12 matrices total,
//              window merger available, vision layers, n_feat rows currently on the GPU.
int tf_q35_get_info(void* h, int* info, int n) {
    if (!h || !info) return -1;
    Engine* e = static_cast<Engine*>(h);
    int valid = 0;
    for (const auto& m : e->bf12.mats) valid += m.valid ? 1 : 0;
    int active = e->wfmt == kFmtBf12 ? (valid > 0 ? kFmtBf12 : kFmtF16) : e->wfmt;
    int vals[] = {e->c.vision_kind, e->c.D, e->c.vocab, e->c.layers, e->c.vD, e->c.vis_out, e->c.patch_k, e->max_ctx,
                  active, valid, (int)e->bf12.mats.size(), e->has_vm ? 1 : 0, e->c.v_layers, e->n_feat};
    int k = std::min(n, (int)(sizeof(vals) / sizeof(vals[0])));
    for (int i = 0; i < k; ++i) info[i] = vals[i];
    return k;
}

// layers_per_commit: 0 = one command buffer per call, N > 0 = commit every N layers, -1 = every
// layer, -2 = every op of the vision encoder and prefill and every layer of decode (60 Hz UI guard). steps_per_commit: decode steps per command buffer when not splitting.
int tf_q35_set_commit(void* h, int layers_per_commit, int steps_per_commit) {
    if (!h) return -1;
    Engine* e = static_cast<Engine*>(h);
    e->layers_per_commit = layers_per_commit;
    e->steps_per_commit = std::max(1, steps_per_commit);
    return 0;
}

int tf_q35_encode_image(void* h, const float* patches, int n_patches, const int* aux, const int* cu, int n_seg,
                        const int* win_perm, const int* merge_perm, int stop_block, float* out, long long out_cap,
                        float* ms) {
    @autoreleasepool {
        if (!h) { g_last_error = "null engine"; return -1; }
        try {
            return static_cast<Engine*>(h)->encode_image(patches, n_patches, aux, cu, n_seg, win_perm, merge_perm,
                                                         stop_block, out, out_cap, ms, g_last_error);
        } catch (const std::exception& ex) {
            g_last_error = std::string("encode_image failed: ") + ex.what();
            return -1;
        }
    }
}

int tf_q35_prefill(void* h, const int* ids, int T, const int* img_row, const int* pos3, int next_rope,
                   int stop_layer, int logits_mode, float* out, long long out_cap, float* ms) {
    @autoreleasepool {
        if (!h) { g_last_error = "null engine"; return -1; }
        try {
            return static_cast<Engine*>(h)->prefill(ids, T, img_row, pos3, next_rope, stop_layer, logits_mode, out,
                                                    out_cap, ms, g_last_error);
        } catch (const std::exception& ex) {
            g_last_error = std::string("prefill failed: ") + ex.what();
            return -1;
        }
    }
}

int tf_q35_decode_logits(void* h, int token, float* out, long long out_cap) {
    @autoreleasepool {
        if (!h) { g_last_error = "null engine"; return -1; }
        try {
            return static_cast<Engine*>(h)->decode_logits(token, out, out_cap, g_last_error);
        } catch (const std::exception& ex) {
            g_last_error = std::string("decode failed: ") + ex.what();
            return -1;
        }
    }
}

int tf_q35_generate(void* h, const int* ids, int T, const int* img_row, const int* pos3, int next_rope,
                    int max_new, const int* eos, int n_eos, int* out_tokens, float* ms2) {
    @autoreleasepool {
        if (!h) { g_last_error = "null engine"; return -1; }
        try {
            return static_cast<Engine*>(h)->generate(ids, T, img_row, pos3, next_rope, max_new, eos, n_eos, out_tokens,
                                                     ms2, g_last_error);
        } catch (const std::exception& ex) {
            g_last_error = std::string("generate failed: ") + ex.what();
            return -1;
        }
    }
}

}  // extern "C"
