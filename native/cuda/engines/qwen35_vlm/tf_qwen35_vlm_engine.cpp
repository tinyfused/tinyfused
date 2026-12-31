// SPDX-License-Identifier: MIT
// tinyfused bare-CUDA qwen35_vlm engine: Qwen3.5 hybrid OCR VLMs (ATH-MaaS/OvisOCR3,
// datalab-to/surya-ocr-2.5, openbmb/MiniCPM-OCR-1.0), C ABI.
// Zero PyTorch / ONNX / cuDNN: CUDA driver + runtime, NVRTC and cuBLASLt only.
//
// Same .tfw and C ABI semantics as native/metal/engines/qwen35_vlm (tf_q35_*):
//   1. Vision: Qwen3.5 ViT (bilinear learned positions + axial 2-D RoPE) or SigLIP (nearest-bucket
//      positions, optional MiniCPM layer-6 window merger); autotuned cuBLASLt FP16 GEMMs with FP32
//      bias epilogues into an FP32 residual stream; mma.sync FlashAttention-2 over cu_seqlens.
//   2. Prefill: image rows injected at image tokens; 18 Gated DeltaNet + 6 gated full-attention
//      layers (cuBLASLt projections, register-resident recurrent scan, causal mma.sync FA-2 at
//      Dh = 256 with the sigmoid output gate fused); KV cache + recurrent state + conv ring filled.
//   3. Decode: per token one embed, per layer fused RMSNorm+GEMV (FP16 / BF12 2-plane + CSR /
//      zero-I2F Q8_g32), the fused Gated DeltaNet step or q/k-norm MRoPE prep + split-warp
//      attention, logits GEMV with argmax partials and the GPU argmax/EOS commit. All positions
//      live in device Q35State, so `steps_per_commit` decode steps are captured once into a CUDA
//      Graph per weight format and replayed with one host sync per graph.

#include "tf_cuda_core.h"
#include "engines/tf_vlm_q4.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr int kFmtF16 = 0, kFmtBf12 = 1, kFmtQ8 = 2, kFmtQ4 = 3;
constexpr int kEpiStore = 0, kEpiAdd = 1, kEpiGlu = 2, kEpiLogits = 3;
constexpr int kMaxEos = 8;
constexpr int kMaxGemvK = 4096;  // Q35_MAX_K in tf_qwen35_vlm_cuda.cuh
constexpr int kMaxGraphSteps = 64;
constexpr int kDk = 128;         // Gated DeltaNet head dim (Q35_DK)
constexpr float kLog2e = 1.4426950408889634f;

// ---- Param structs (must match tf_qwen35_vlm_cuda.cuh)
struct Q35State {
    int n_ctx, rope_pos, cur_tok, done, n_gen, max_new, max_ctx, n_eos;
    int eos[kMaxEos];
};
struct Q35ArgPart { float v; int i; };
struct PatchCastParams { int N, K, Kpad; };
struct PosParams       { int N, D, side; };
struct LnParams        { int M, D; float eps; int out_f16; };
struct VisCastParams   { int N, H, Dh, rope; };
struct VisAttnParams   { int H, stride, n_seg; float scale_log2; };
struct WinAttnParams   { int n_win, H, Dh; float scale; };
struct ActParams       { int n, kind; };
struct RowsParams      { int N, D; };
struct GdnPrepParams   { int T, P, Hk, Hv, conv_k; };
struct RingParams      { int T, P, C, km1, R; };
struct GdnScanParams   { int T, Hk, Hv; };
struct GatedNormParams { int T, Hv, P, z_off; float eps; };
struct GdnStepParams   { int P, Hk, Hv, conv_k, R, z_off; float eps; };
struct FaPrepParams    { int T, P, H, KVH, rot, sec_h, sec_w, max_ctx, use_state; float eps; };
struct LmAttnParams    { int T, H, KVH, max_ctx, P, gate_off; float scale_log2; };
struct DecAttnParams   { int H, KVH, max_ctx, P, gate_off; float scale; };
struct Q35GemvParams   { int N, K, has_norm, write_logits, n_esc; float eps; };
struct ArgFinParams    { int n_part, first; };

static thread_local std::string g_last_error;

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct TensorInfo { uint64_t off = 0, nbytes = 0; };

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
    uint64_t w = 0, q8 = 0, q8s = 0;
    bool has_q8 = false;
    int N = 0, K = 0;  // rows, cols in the file
    int bf = -1;       // BF12 pool index
    uint8_t* d_q4 = nullptr;
    __half* d_s4 = nullptr;
};

struct LmLayer {
    bool full = false;
    int sub = 0;  // index among GDN or full-attention layers
    uint64_t in_norm = 0, post_norm = 0;
    Lin gate_up, down, proj, out;
    uint64_t conv_w = 0, neg_a = 0, dt_bias = 0, gnorm = 0, q_norm = 0, k_norm = 0;
};

struct VisBlock {
    uint64_t ln1_w = 0, ln1_b = 0, qkv_w = 0, qkv_b = 0, proj_w = 0, proj_b = 0;
    uint64_t ln2_w = 0, ln2_b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
};

bool cfg_int(const tfcuda::JsonVal& d, const char* key, int& out, std::string& err) {
    const tfcuda::JsonVal* v = d.get(key);
    if (!v || v->type != tfcuda::JsonVal::J_NUM) { err = std::string("manifest config missing integer: ") + key; return false; }
    double x = v->as_double();
    if (!(x >= -2147483648.0 && x <= 2147483647.0) || x != std::floor(x)) {
        err = std::string("manifest config value is not an int32: ") + key;
        return false;
    }
    out = (int)x;
    return true;
}

bool cfg_float(const tfcuda::JsonVal& d, const char* key, float& out, std::string& err) {
    const tfcuda::JsonVal* v = d.get(key);
    if (!v || v->type != tfcuda::JsonVal::J_NUM) { err = std::string("manifest config missing number: ") + key; return false; }
    out = v->as_float();
    if (!std::isfinite(out)) { err = std::string("manifest config value not finite: ") + key; return false; }
    return true;
}

struct Engine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights w;
    Cfg c;
    std::unordered_map<std::string, TensorInfo> tens;
    std::string missing;
    CUmodule mod = nullptr;

    // tensor offsets
    Lin embed;
    uint64_t lm_norm = 0;
    std::vector<LmLayer> L;
    int n_gdn = 0, n_fa = 0;
    uint64_t patch_w = 0, patch_b = 0, vpos = 0, post_ln_w = 0, post_ln_b = 0;
    std::vector<VisBlock> VB;
    VisBlock vm;
    uint64_t vm_pre_w = 0, vm_pre_b = 0;
    uint64_t mg_ln_w = 0, mg_ln_b = 0, mg_fc1_w = 0, mg_fc1_b = 0, mg_fc2_w = 0, mg_fc2_b = 0;
    bool has_vm = false;

    // kernels
    CUfunction k_patch_cast = nullptr, k_pos_bilinear = nullptr, k_pos_gather = nullptr, k_ln = nullptr, k_rms = nullptr;
    CUfunction k_qkv_cast = nullptr, k_fa2_vis64 = nullptr, k_fa2_vis72 = nullptr, k_win4 = nullptr, k_act = nullptr;
    CUfunction k_swiglu = nullptr, k_gather = nullptr, k_mean4 = nullptr, k_embed_rows = nullptr, k_embed_state = nullptr;
    CUfunction k_gdn_prep = nullptr, k_ring_store = nullptr, k_gdn_scan = nullptr, k_gated_norm = nullptr, k_gdn_step = nullptr;
    CUfunction k_fa_prep = nullptr, k_fa2_lm = nullptr, k_fa_dec = nullptr, k_argmax = nullptr, k_pack_bf12 = nullptr, k_pack_q4 = nullptr;
    CUfunction k_gemv[4][4] = {};
    CUfunction k_gemv4[4][3] = {};

    tfcuda::Bf12Pool bf12;
    int wfmt = kFmtF16;
    int max_ctx = 4096;
    int graph_steps = 8;
    bool use_graph = true;

    // persistent device buffers
    std::vector<void*> allocs;
    Q35State* d_st = nullptr;
    Q35State* h_st = nullptr;  // pinned host mirror, current after every synchronized call
    void* dummy = nullptr;
    float *inv_lm = nullptr, *inv_vis = nullptr, *gdn_state = nullptr, *ring = nullptr;
    __half *kcache = nullptr, *vcache = nullptr;
    // decode scratch (fixed addresses: captured by the decode graphs)
    float *d_h = nullptr, *d_proj = nullptr, *d_q = nullptr, *d_o = nullptr, *d_act = nullptr, *d_logits = nullptr;
    Q35ArgPart* d_part = nullptr;
    int* d_tokens = nullptr;
    int n_part = 0;
    // prefill scratch
    int cap_T = 0;
    float *t_h = nullptr, *t_proj = nullptr, *t_q = nullptr, *t_k = nullptr, *t_v = nullptr, *t_g = nullptr;
    float *t_b = nullptr, *t_y = nullptr;
    __half *t_xn = nullptr, *t_o16 = nullptr, *t_q16 = nullptr, *t_act = nullptr;
    int *t_ids = nullptr, *t_rows = nullptr, *t_pos3 = nullptr;
    size_t cap_logits = 0;
    float* t_logits = nullptr;
    // vision scratch
    int cap_N = 0;
    float *v_p32 = nullptr, *v_x = nullptr, *v_x2 = nullptr, *v_qkv32 = nullptr, *v_mlp32 = nullptr;
    __half *v_p16 = nullptr, *v_xn = nullptr, *v_qkv16 = nullptr, *v_attn = nullptr, *v_mlp16 = nullptr;
    int *v_aux = nullptr, *v_cu = nullptr, *v_cu2 = nullptr, *v_perm = nullptr, *v_perm2 = nullptr;
    size_t cap_feat = 0;
    float* feat = nullptr;
    int n_feat = 0;

    int P_gdn() const { return 2 * c.lk_heads * c.lk_dim + 2 * c.lv_heads * c.lv_dim + 2 * c.lv_heads; }
    int P_fa() const { return 2 * c.heads * c.head_dim + 2 * c.kv_heads * c.head_dim; }
    int KD() const { return c.lk_heads * c.lk_dim; }
    int VD() const { return c.lv_heads * c.lv_dim; }
    int AD() const { return c.heads * c.head_dim; }
    int CC() const { return 2 * KD() + VD(); }
    int vDh() const { return c.vD / c.v_heads; }

    ~Engine() {
        if (ctx.stream) cudaStreamSynchronize(ctx.stream);
        tfcuda::graph_clear(ctx);
        bf12.destroy();
        for (void* p : allocs) cudaFree(p);
        if (h_st) cudaFreeHost(h_st);
        tfcuda::free_tfw_raw(w);
        tfcuda::destroy_context(ctx);
    }

    // (Re)allocates p with at least `bytes`; the old block is released first.
    template <class T>
    bool alloc(T*& p, size_t bytes) {
        if (p) {
            cudaFree(p);
            allocs.erase(std::remove(allocs.begin(), allocs.end(), (void*)p), allocs.end());
            p = nullptr;
        }
        allocs.reserve(allocs.size() + 1);
        void* raw = nullptr;
        if (cudaMalloc(&raw, std::max<size_t>(bytes, 256)) != cudaSuccess) {
            cudaGetLastError();
            ctx.last_error = "cudaMalloc failed (" + std::to_string(bytes) + " bytes)";
            return false;
        }
        try {
            allocs.push_back(raw);
        } catch (...) {
            cudaFree(raw);
            throw;
        }
        p = static_cast<T*>(raw);
        return true;
    }

    const void* wp(uint64_t o) const { return w.at(o); }

    bool launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, void** args) {
        return tfcuda::launch_kernel(ctx, f, gx, gy, gz, bx, 1, 1, 0, args);
    }

    bool sync(const char* what, std::string& err) {
        cudaError_t ce = cudaStreamSynchronize(ctx.stream);
        if (ce != cudaSuccess) {
            err = std::string(what) + " failed: " + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    bool h2d(void* dst, const void* src, size_t bytes) {
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess;
    }
    bool d2h(void* dst, const void* src, size_t bytes) {
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, ctx.stream) == cudaSuccess;
    }

    // ---------------------------------------------------------------------------------------
    // Manifest
    // ---------------------------------------------------------------------------------------
    bool parse_manifest(const std::string& json_path, std::string& err) {
        tfcuda::JsonVal root;
        if (!tfcuda::parse_json_file(json_path, root, err)) return false;
        if (root.type != tfcuda::JsonVal::J_OBJ) { err = "manifest is not a JSON object"; return false; }
        const tfcuda::JsonVal& meta = root.has("metadata") ? root.at("metadata") : root;
        if (meta.get_str("format") != "tinyfused-qwen35-vlm") { err = "manifest format is not tinyfused-qwen35-vlm"; return false; }
        const tfcuda::JsonVal& cfg = meta.at("config");
        if (cfg.type != tfcuda::JsonVal::J_OBJ) { err = "manifest has no config object"; return false; }
        const tfcuda::JsonVal& tj = root.has("tensors") ? root.at("tensors") : meta.at("tensors");
        if (tj.type != tfcuda::JsonVal::J_OBJ) { err = "manifest has no tensors object"; return false; }
        for (const auto& kv : tj.oval) {
            const tfcuda::JsonVal* e = kv.second.get();
            if (!e || e->type != tfcuda::JsonVal::J_OBJ) { err = "tensor entry is not an object"; return false; }
            const tfcuda::JsonVal* off = e->get("offset");
            const tfcuda::JsonVal* nb = e->get("nbytes");
            if (!off || !nb || off->type != tfcuda::JsonVal::J_NUM || nb->type != tfcuda::JsonVal::J_NUM ||
                !off->is_int || !nb->is_int || off->ival < 0 || nb->ival < 0) {
                err = "tensor entry missing integer offset/nbytes: " + kv.first;
                return false;
            }
            tens[kv.first] = TensorInfo{off->as_u64(), nb->as_u64()};
        }
        return parse_cfg(cfg, err);
    }

    bool parse_cfg(const tfcuda::JsonVal& d, std::string& err) {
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
        const tfcuda::JsonVal& lt = d.at("layer_types");
        if (lt.type != tfcuda::JsonVal::J_ARR || (int)lt.aval.size() != c.layers) { err = "layer_types length != lm_layers"; return false; }
        for (const auto& v : lt.aval) {
            if (v.type != tfcuda::JsonVal::J_NUM) { err = "layer_types entry not a number"; return false; }
            c.layer_types.push_back(v.as_int() ? 1 : 0);
        }
        // Kernel shape contracts (fixed tile shapes in tf_qwen35_vlm_cuda.cuh).
        const char* bad = nullptr;
        if (c.vision_kind != 0 && c.vision_kind != 1) bad = "vision_kind must be 0 (qwen35 vit) or 1 (siglip)";
        else if (c.D <= 0 || c.D % 32 != 0 || c.D > kMaxGemvK) bad = "lm_hidden must be a positive multiple of 32 <= 4096";
        else if (c.inter <= 0 || c.inter % 32 != 0 || c.inter > kMaxGemvK) bad = "lm_inter must be a positive multiple of 32 <= 4096";
        else if (c.vocab <= 0) bad = "lm_vocab must be positive";
        else if (c.head_dim != 256) bad = "lm_head_dim must be 256";
        else if (c.heads <= 0 || c.kv_heads <= 0 || c.heads % c.kv_heads != 0) bad = "lm_heads must be a multiple of lm_kv_heads";
        else if (c.heads * c.head_dim > kMaxGemvK) bad = "lm_heads * lm_head_dim must be <= 4096";
        else if (c.rot <= 0 || c.rot > c.head_dim || c.rot % 2 != 0) bad = "lm_rotary_dim must be even and <= head_dim";
        else if (c.lk_dim != kDk || c.lv_dim != kDk) bad = "lin_k_dim and lin_v_dim must be 128";
        else if (c.lk_heads <= 0 || c.lv_heads % c.lk_heads != 0) bad = "lin_v_heads must be a multiple of lin_k_heads";
        else if (c.lv_heads * kDk > kMaxGemvK) bad = "lin_v_heads * 128 must be <= 4096";
        else if (c.conv_k < 2 || c.conv_k > 9) bad = "lin_conv must be in [2, 9]";
        else if (c.v_heads <= 0 || c.vD % c.v_heads != 0 || (vDh() != 64 && vDh() != 72)) bad = "vision head dim must be 64 or 72";
        else if (c.v_layers <= 0 || c.v_inter <= 0 || c.v_inter % 8 != 0) bad = "invalid vision depth / width";
        else if (c.patch_k <= 0 || c.patch_k_pad < c.patch_k || c.patch_k_pad % 32 != 0) bad = "invalid vis_patch_k_pad";
        else if (c.pos_side <= 0) bad = "invalid vis_pos_side";
        else if (c.merge != 2 || c.merger_in != 4 * c.vD) bad = "merger must be 2x2 (merger_in = 4 * vis_hidden)";
        else if (c.merger_hidden <= 0 || c.merger_hidden % 8 != 0 || c.vis_out != c.D) bad = "merger output must equal lm_hidden";
        else if (c.insert_layer >= c.v_layers) bad = "insert_layer out of range";
        if (bad) { err = bad; return false; }
        if (!interleaved) c.sec_h = c.sec_w = 0;  // all rotary pairs follow the temporal axis
        (void)mrope_t; (void)vis_patch; (void)downsample;
        return true;
    }

    uint64_t req(const std::string& name, uint64_t nbytes) {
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
        if (!w.range_ok(it->second.off, nbytes) || it->second.off % 16 != 0) {
            if (missing.empty()) missing = "tensor out of range or misaligned: " + name;
            return 0;
        }
        return it->second.off;
    }

    Lin lin(const std::string& name, int N, int K) {
        Lin l;
        l.N = N; l.K = K;
        l.w = req(name, (uint64_t)N * K * 2);
        if (tens.count(name + ".q8")) {
            l.q8 = req(name + ".q8", (uint64_t)N * K);
            l.q8s = req(name + ".q8s", (uint64_t)N * (K / 32) * 2);
            l.has_q8 = true;
        }
        return l;
    }

    void resolve_vis_block(VisBlock& b, const std::string& pre, int inter, bool mlp) {
        uint64_t D = (uint64_t)c.vD;
        b.ln1_w = req(pre + "ln1_w", D * 4); b.ln1_b = req(pre + "ln1_b", D * 4);
        b.qkv_w = req(pre + "qkv_w", 3 * D * D * 2); b.qkv_b = req(pre + "qkv_b", 3 * D * 4);
        b.proj_w = req(pre + "proj_w", D * D * 2); b.proj_b = req(pre + "proj_b", D * 4);
        if (!mlp) return;
        b.ln2_w = req(pre + "ln2_w", D * 4); b.ln2_b = req(pre + "ln2_b", D * 4);
        b.fc1_w = req(pre + "fc1_w", (uint64_t)inter * D * 2); b.fc1_b = req(pre + "fc1_b", (uint64_t)inter * 4);
        b.fc2_w = req(pre + "fc2_w", D * inter * 2); b.fc2_b = req(pre + "fc2_b", D * 4);
    }

    bool resolve_tensors(std::string& err) {
        uint64_t D = (uint64_t)c.D;
        embed = lin("lm.embed", c.vocab, c.D);
        lm_norm = req("lm.norm", D * 4);
        L.resize((size_t)c.layers);
        for (int i = 0; i < c.layers; ++i) {
            LmLayer& l = L[(size_t)i];
            std::string p = "lm." + std::to_string(i) + ".";
            l.full = c.layer_types[(size_t)i] != 0;
            l.sub = l.full ? n_fa++ : n_gdn++;
            l.in_norm = req(p + "in_norm", D * 4);
            l.post_norm = req(p + "post_norm", D * 4);
            l.gate_up = lin(p + "gate_up", 2 * c.inter, c.D);
            l.down = lin(p + "down", c.D, c.inter);
            if (l.full) {
                l.proj = lin(p + "qkvg", P_fa(), c.D);
                l.out = lin(p + "o_proj", c.D, AD());
                l.q_norm = req(p + "q_norm", (uint64_t)c.head_dim * 4);
                l.k_norm = req(p + "k_norm", (uint64_t)c.head_dim * 4);
            } else {
                l.proj = lin(p + "in_proj", P_gdn(), c.D);
                l.out = lin(p + "out_proj", c.D, VD());
                l.conv_w = req(p + "conv_w", (uint64_t)CC() * c.conv_k * 4);
                l.neg_a = req(p + "neg_a", (uint64_t)c.lv_heads * 4);
                l.dt_bias = req(p + "dt_bias", (uint64_t)c.lv_heads * 4);
                l.gnorm = req(p + "gnorm", (uint64_t)c.lv_dim * 4);
            }
        }
        uint64_t vD = (uint64_t)c.vD;
        patch_w = req("vis.patch_w", vD * c.patch_k_pad * 2);
        patch_b = req("vis.patch_b", vD * 4);
        vpos = req("vis.pos", (uint64_t)c.pos_side * c.pos_side * vD * 4);
        VB.resize((size_t)c.v_layers);
        for (int j = 0; j < c.v_layers; ++j) resolve_vis_block(VB[(size_t)j], "vis." + std::to_string(j) + ".", c.v_inter, true);
        uint64_t mln = c.vision_kind == 0 ? vD : (uint64_t)c.merger_in;
        mg_ln_w = req("vis.mg.ln_w", mln * 4); mg_ln_b = req("vis.mg.ln_b", mln * 4);
        mg_fc1_w = req("vis.mg.fc1_w", (uint64_t)c.merger_hidden * c.merger_in * 2);
        mg_fc1_b = req("vis.mg.fc1_b", (uint64_t)c.merger_hidden * 4);
        mg_fc2_w = req("vis.mg.fc2_w", (uint64_t)c.vis_out * c.merger_hidden * 2);
        mg_fc2_b = req("vis.mg.fc2_b", (uint64_t)c.vis_out * 4);
        if (c.vision_kind == 1) {
            post_ln_w = req("vis.post_ln_w", vD * 4); post_ln_b = req("vis.post_ln_b", vD * 4);
            has_vm = c.insert_layer >= 0 && tens.count("vis.vm.qkv_w") != 0;
            if (has_vm) {
                if (c.vm_inter <= 0 || c.vm_inter % 8 != 0) { err = "invalid vm_inter"; return false; }
                resolve_vis_block(vm, "vis.vm.", 0, false);
                vm_pre_w = req("vis.vm.pre_w", 4 * vD * 4); vm_pre_b = req("vis.vm.pre_b", 4 * vD * 4);
                vm.fc1_w = req("vis.vm.fc1_w", (uint64_t)c.vm_inter * 4 * vD * 2);
                vm.fc1_b = req("vis.vm.fc1_b", (uint64_t)c.vm_inter * 4);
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
    bool init(const std::string& src, const std::string& tfw_path, int weight_mode, int ctx_len, std::string& err) {
        if (weight_mode < 0 || weight_mode > 3) { err = "weight_mode must be 0..3"; return false; }
        if (ctx_len < 16 || ctx_len > (1 << 20)) { err = "max_ctx must be in [16, 1048576]"; return false; }
        max_ctx = ctx_len;
        if (!tfcuda::init_context(ctx, 0, 32)) { err = ctx.last_error; return false; }
        if (ctx.sm_arch < 80) {
            err = "qwen35_vlm needs an Ampere-or-newer GPU (sm_80+) for mma.sync FlashAttention; found sm_" +
                  std::to_string(ctx.sm_arch) + " (" + ctx.device_name + ")";
            return false;
        }
        if (!parse_manifest(tfw_path + ".json", err)) return false;
        mod = tfcuda::compile_or_load_module(ctx, "tf_qwen35_vlm_cuda", src, {}, false);
        if (!mod) { err = "NVRTC compile failed: " + ctx.last_error; return false; }
        if (!tfcuda::load_tfw_raw(ctx, tfw_path, w)) { err = "weight upload failed: " + ctx.last_error; return false; }
        if (!resolve_tensors(err)) return false;
        if (!bind_kernels(err)) return false;
        if (!alloc_persistent(err)) return false;
        setup_weights(weight_mode);
        return true;
    }

    bool bind_kernels(std::string& err) {
        auto gk = [&](const char* n) { return tfcuda::get_kernel(ctx, mod, n); };
        k_patch_cast = gk("q35_patch_cast"); k_pos_bilinear = gk("q35_vis_pos_bilinear"); k_pos_gather = gk("q35_vis_pos_gather");
        k_ln = gk("q35_layernorm"); k_rms = gk("q35_rmsnorm"); k_qkv_cast = gk("q35_vis_qkv_cast");
        k_fa2_vis64 = gk("q35_fa2_vis_d64"); k_fa2_vis72 = gk("q35_fa2_vis_d72"); k_win4 = gk("q35_window_attn4");
        k_act = gk("q35_act_f16"); k_swiglu = gk("q35_swiglu_rows"); k_gather = gk("q35_gather_rows"); k_mean4 = gk("q35_mean4");
        k_embed_rows = gk("q35_embed_rows"); k_embed_state = gk("q35_embed_state");
        k_gdn_prep = gk("q35_gdn_prep"); k_ring_store = gk("q35_gdn_ring_store"); k_gdn_scan = gk("q35_gdn_scan");
        k_gated_norm = gk("q35_gdn_gated_norm"); k_gdn_step = gk("q35_gdn_step");
        k_fa_prep = gk("q35_fa_prep"); k_fa2_lm = gk("q35_fa2_lm"); k_fa_dec = gk("q35_fa_decode");
        k_argmax = gk("q35_argmax_commit"); k_pack_bf12 = gk("q35_pack_bf12"); k_pack_q4 = gk("q35_pack_q8_to_q4_g32");
        static const char* fmt[4] = {"f16", "bf12", "q8", "q4"};
        static const char* epi[4] = {"st", "add", "glu", "lgt"};
        for (int f = 0; f < 4; ++f)
            for (int e = 0; e < 4; ++e) {
                std::string n = std::string("q35_gemv_") + fmt[f] + "_" + epi[e];
                k_gemv[f][e] = gk(n.c_str());
                if (!k_gemv[f][e]) { err = "missing CUDA kernel " + n + ": " + ctx.last_error; return false; }
            }
        for (int f = 0; f < 4; ++f)
            for (int e = 0; e < 3; ++e) {
                std::string n = std::string("q35_gemv4_") + fmt[f] + "_" + epi[e];
                k_gemv4[f][e] = gk(n.c_str());
            }
        for (const auto& kv : kernel_list()) {
            if (!kv.second) { err = std::string("missing CUDA kernel ") + kv.first + ": " + ctx.last_error; return false; }
        }
        return true;
    }

    std::vector<std::pair<const char*, CUfunction>> kernel_list() const {
        std::vector<std::pair<const char*, CUfunction>> v = {
            {"q35_patch_cast", k_patch_cast}, {"q35_vis_pos_bilinear", k_pos_bilinear}, {"q35_vis_pos_gather", k_pos_gather},
            {"q35_layernorm", k_ln}, {"q35_rmsnorm", k_rms}, {"q35_vis_qkv_cast", k_qkv_cast},
            {"q35_fa2_vis_d64", k_fa2_vis64}, {"q35_fa2_vis_d72", k_fa2_vis72}, {"q35_window_attn4", k_win4},
            {"q35_act_f16", k_act}, {"q35_swiglu_rows", k_swiglu}, {"q35_gather_rows", k_gather}, {"q35_mean4", k_mean4},
            {"q35_embed_rows", k_embed_rows}, {"q35_embed_state", k_embed_state}, {"q35_gdn_prep", k_gdn_prep},
            {"q35_gdn_ring_store", k_ring_store}, {"q35_gdn_scan", k_gdn_scan}, {"q35_gdn_gated_norm", k_gated_norm},
            {"q35_gdn_step", k_gdn_step}, {"q35_fa_prep", k_fa_prep}, {"q35_fa2_lm", k_fa2_lm}, {"q35_fa_decode", k_fa_dec},
            {"q35_argmax_commit", k_argmax}, {"q35_pack_bf12", k_pack_bf12},
        };
        static const char* names[3][4] = {{"q35_gemv_f16_st", "q35_gemv_f16_add", "q35_gemv_f16_glu", "q35_gemv_f16_lgt"},
                                          {"q35_gemv_bf12_st", "q35_gemv_bf12_add", "q35_gemv_bf12_glu", "q35_gemv_bf12_lgt"},
                                          {"q35_gemv_q8_st", "q35_gemv_q8_add", "q35_gemv_q8_glu", "q35_gemv_q8_lgt"}};
        for (int f = 0; f < 3; ++f)
            for (int e = 0; e < 4; ++e) v.emplace_back(names[f][e], k_gemv[f][e]);
        return v;
    }

    // weight_mode: 0 auto (FP16), 1 FP16, 2 BF12 (mantissas rounded to 7 bits), 3 Q8_g32.
    // A matrix the BF12 pool cannot pack (> 4096 escapes) keeps decoding in FP16.
    void setup_weights(int weight_mode) {
        wfmt = weight_mode == 2 ? kFmtBf12 : weight_mode == 3 ? kFmtQ8 : kFmtF16;
        if (wfmt == kFmtQ8) {
            if (tf_vlm_q4::enabled()) {
                std::vector<Lin*> lins;
                if (tf_vlm_q4::includes_lm_head()) lins.push_back(&embed);
                for (LmLayer& l : L) { lins.push_back(&l.proj); lins.push_back(&l.out); lins.push_back(&l.gate_up); lins.push_back(&l.down); }
                std::vector<tf_vlm_q4::Matrix> list;
                for (Lin* x : lins)
                    if (x->has_q8) list.push_back({w.at(x->q8), w.at(x->q8s), x->N, x->K, &x->d_q4, &x->d_s4});
                if (tf_vlm_q4::pack(ctx, k_pack_q4, list, [&](uint8_t*& p, size_t bytes) { return alloc(p, bytes); })) wfmt = kFmtQ4;
            }
            return;
        }
        if (wfmt != kFmtBf12) return;
        std::vector<Lin*> lins = {&embed};
        for (LmLayer& l : L) { lins.push_back(&l.proj); lins.push_back(&l.out); lins.push_back(&l.gate_up); lins.push_back(&l.down); }
        std::vector<tfcuda::Bf12Spec> specs;
        for (Lin* x : lins) {
            x->bf = (int)specs.size();
            specs.push_back(tfcuda::Bf12Spec{x->w, x->N, x->K});
        }
        if (!bf12.build(ctx, k_pack_bf12, w, specs)) {
            for (Lin* x : lins) x->bf = -1;  // FP16 fallback for every matrix
        }
    }

    bool alloc_persistent(std::string& err) {
        bool ok = alloc(d_st, sizeof(Q35State)) && alloc(dummy, 256);
        std::vector<float> inv((size_t)c.rot / 2);
        for (int j = 0; j < c.rot / 2; ++j) inv[(size_t)j] = (float)std::pow((double)c.rope_theta, -2.0 * j / (double)c.rot);
        int q = vDh() / 4;
        std::vector<float> iv((size_t)std::max(q, 1));
        for (int j = 0; j < q; ++j) iv[(size_t)j] = (float)(1.0 / std::pow((double)c.v_rope_theta, (2.0 * j) / (double)(vDh() / 2)));
        size_t kv = (size_t)std::max(n_fa, 1) * c.kv_heads * max_ctx * c.head_dim * 2;
        int P = std::max(P_gdn(), P_fa());
        n_part = (c.vocab + 15) / 16;
        ok = ok && alloc(inv_lm, inv.size() * 4) && alloc(inv_vis, iv.size() * 4) && alloc(kcache, kv) && alloc(vcache, kv) &&
             alloc(gdn_state, (size_t)std::max(n_gdn, 1) * c.lv_heads * kDk * kDk * 4) &&
             alloc(ring, (size_t)std::max(n_gdn, 1) * CC() * c.conv_k * 4) &&
             alloc(d_h, (size_t)c.D * 4) && alloc(d_proj, (size_t)P * 4) && alloc(d_q, (size_t)AD() * 4) &&
             alloc(d_o, (size_t)std::max(VD(), AD()) * 4) && alloc(d_act, (size_t)c.inter * 4) &&
             alloc(d_logits, (size_t)c.vocab * 4) && alloc(d_part, (size_t)n_part * sizeof(Q35ArgPart)) &&
             alloc(d_tokens, (size_t)max_ctx * 4);
        if (!ok) { err = ctx.last_error; return false; }
        if (cudaMallocHost(reinterpret_cast<void**>(&h_st), sizeof(Q35State)) != cudaSuccess) {
            h_st = nullptr;
            err = "cudaMallocHost failed";
            return false;
        }
        std::memset(h_st, 0, sizeof(Q35State));
        ok = h2d(inv_lm, inv.data(), inv.size() * 4) && h2d(inv_vis, iv.data(), iv.size() * 4) &&
             cudaMemsetAsync(d_st, 0, sizeof(Q35State), ctx.stream) == cudaSuccess &&
             cudaMemsetAsync(ring, 0, (size_t)std::max(n_gdn, 1) * CC() * c.conv_k * 4, ctx.stream) == cudaSuccess;
        if (!ok) { err = "device initialization failed"; return false; }
        return sync("init", err);
    }

    bool ensure_T(int T) {
        if (T <= cap_T) return true;
        size_t t = (size_t)T;
        size_t P = (size_t)std::max({P_gdn(), P_fa(), 2 * c.inter});
        bool ok = alloc(t_h, t * c.D * 4) && alloc(t_xn, t * c.D * 2) && alloc(t_proj, t * P * 4) &&
                  alloc(t_q, t * KD() * 4) && alloc(t_k, t * KD() * 4) && alloc(t_v, t * VD() * 4) &&
                  alloc(t_g, t * c.lv_heads * 4) && alloc(t_b, t * c.lv_heads * 4) && alloc(t_y, t * VD() * 4) &&
                  alloc(t_o16, t * std::max(VD(), AD()) * 2) && alloc(t_q16, t * AD() * 2) && alloc(t_act, t * c.inter * 2) &&
                  alloc(t_ids, t * 4) && alloc(t_rows, t * 4) && alloc(t_pos3, t * 3 * 4);
        cap_T = ok ? T : 0;
        return ok;
    }

    bool ensure_N(int N) {
        if (N <= cap_N) return true;
        size_t n = (size_t)N, D = (size_t)c.vD;
        size_t wide = std::max({n * c.v_inter, (n / 4) * c.merger_hidden, (n / 4) * (size_t)std::max(c.vm_inter, 1)});
        bool ok = alloc(v_p32, n * c.patch_k * 4) && alloc(v_p16, n * c.patch_k_pad * 2) && alloc(v_x, n * D * 4) &&
                  alloc(v_x2, n * D * 4) && alloc(v_xn, n * D * 2) && alloc(v_qkv32, n * 3 * D * 4) &&
                  alloc(v_qkv16, n * 3 * D * 2) && alloc(v_attn, n * D * 2) && alloc(v_mlp32, wide * 4) &&
                  alloc(v_mlp16, wide * 2) && alloc(v_aux, n * 16) && alloc(v_cu, (n + 2) * 4) && alloc(v_cu2, (n + 2) * 4) &&
                  alloc(v_perm, n * 4) && alloc(v_perm2, n * 4);
        cap_N = ok ? N : 0;
        return ok;
    }

    // ---------------------------------------------------------------------------------------
    // Launch helpers
    // ---------------------------------------------------------------------------------------
    // C[M, N] (= | +=) A[M, K] (f16) @ W[N, K]^T (+ FP32 bias); FP32 or FP16 output.
    bool gemm(const void* A, int M, int N, int K, uint64_t w_off, void* C, bool f32, float beta, const uint64_t* bias) {
        if (bias) {
            return tfcuda::lt_gemm_nt(ctx, M, N, K, CUDA_R_16F, A, CUDA_R_16F, wp(w_off), f32 ? CUDA_R_32F : CUDA_R_16F, C,
                                      1.0f, beta, CUBLASLT_EPILOGUE_BIAS, wp(*bias), CUDA_R_32F);
        }
        return tfcuda::lt_gemm_nt(ctx, M, N, K, CUDA_R_16F, A, CUDA_R_16F, wp(w_off), f32 ? CUDA_R_32F : CUDA_R_16F, C,
                                  1.0f, beta);
    }

    bool norm_rows(bool layer, const float* x, uint64_t w_off, const uint64_t* b_off, void* y, int M, int D, float eps,
                   bool out_f16) {
        LnParams lp{M, D, eps, out_f16 ? 1 : 0};
        const void* wv = wp(w_off);
        if (layer) {
            const void* bv = wp(*b_off);
            void* a[] = {&x, &wv, &bv, &y, &lp};
            return launch(k_ln, (unsigned)M, 1, 1, 256, a);
        }
        void* a[] = {&x, &wv, &y, &lp};
        return launch(k_rms, (unsigned)M, 1, 1, 256, a);
    }

    bool act(const float* x, __half* y, size_t n, int kind) {
        ActParams ap{(int)n, kind};
        void* a[] = {&x, &y, &ap};
        return launch(k_act, (unsigned)((n + 255) / 256), 1, 1, 256, a);
    }

    // Rows along x: y has room for 65,535, and one picture of 4096 x 4096 pixels has 65,536 patches.
    bool rows_kernel(CUfunction f, void** args, int D, int N) {
        return launch(f, (unsigned)N, (unsigned)((D + 255) / 256), 1, 256, args);
    }

    bool gather(const float* src, float* dst, const int* perm, int N, int D) {
        RowsParams rp{N, D};
        void* a[] = {&src, &dst, &perm, &rp};
        return rows_kernel(k_gather, a, D, N);
    }

    // ---------------------------------------------------------------------------------------
    // Vision
    // ---------------------------------------------------------------------------------------
    bool check_perm(const int* perm, int n, std::string& err) {
        std::vector<char> seen((size_t)n, 0);
        for (int i = 0; i < n; ++i) {
            if (perm[i] < 0 || perm[i] >= n || seen[(size_t)perm[i]]) { err = "merge/window permutation is not a permutation"; return false; }
            seen[(size_t)perm[i]] = 1;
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

    bool vis_block(const VisBlock& b, int N, const int* cu, int n_seg, int max_seg) {
        int D = c.vD, H = c.v_heads, Dh = vDh();
        bool ok = norm_rows(true, v_x, b.ln1_w, &b.ln1_b, v_xn, N, D, c.v_eps, true);
        ok = ok && gemm(v_xn, N, 3 * D, D, b.qkv_w, v_qkv32, true, 0.0f, &b.qkv_b);
        {
            VisCastParams cp{N, H, Dh, c.vision_kind == 0 ? 1 : 0};
            void* a[] = {&v_qkv32, &v_qkv16, &v_aux, &inv_vis, &cp};
            ok = ok && rows_kernel(k_qkv_cast, a, 3 * D, N);
        }
        {
            VisAttnParams ap{H, 3 * D, n_seg, kLog2e / std::sqrt((float)Dh)};
            void* a[] = {&v_qkv16, &v_attn, &cu, &ap};
            ok = ok && launch(Dh == 64 ? k_fa2_vis64 : k_fa2_vis72, (unsigned)((max_seg + 63) / 64), (unsigned)H, (unsigned)n_seg, 128, a);
        }
        ok = ok && gemm(v_attn, N, D, D, b.proj_w, v_x, true, 1.0f, &b.proj_b);
        ok = ok && norm_rows(true, v_x, b.ln2_w, &b.ln2_b, v_xn, N, D, c.v_eps, true);
        ok = ok && gemm(v_xn, N, c.v_inter, D, b.fc1_w, v_mlp32, true, 0.0f, &b.fc1_b);
        ok = ok && act(v_mlp32, v_mlp16, (size_t)N * c.v_inter, 0);
        return ok && gemm(v_mlp16, N, D, c.v_inter, b.fc2_w, v_x, true, 1.0f, &b.fc2_b);
    }

    // MiniCPM layer-6 window merger: N tokens (window order) -> N/4 tokens in v_x.
    bool window_merger(int N) {
        int D = c.vD, N4 = N / 4, H = c.v_heads, Dh = vDh();
        bool ok = gather(v_x, v_x2, v_perm2, N, D);
        ok = ok && norm_rows(true, v_x2, vm.ln1_w, &vm.ln1_b, v_xn, N, D, c.v_eps, true);
        ok = ok && gemm(v_xn, N, 3 * D, D, vm.qkv_w, v_qkv32, true, 0.0f, &vm.qkv_b);
        {
            VisCastParams cp{N, H, Dh, 0};
            void* a[] = {&v_qkv32, &v_qkv16, &v_aux, &inv_vis, &cp};
            ok = ok && rows_kernel(k_qkv_cast, a, 3 * D, N);
        }
        {
            WinAttnParams wpar{N4, H, Dh, 1.0f / std::sqrt((float)Dh)};
            void* a[] = {&v_qkv16, &v_attn, &wpar};
            ok = ok && launch(k_win4, (unsigned)N4, (unsigned)H, 1, 32, a);
        }
        ok = ok && gemm(v_attn, N, D, D, vm.proj_w, v_x2, true, 1.0f, &vm.proj_b);
        {
            RowsParams rp{N4, D};
            void* a[] = {&v_x2, &v_x, &rp};
            ok = ok && rows_kernel(k_mean4, a, D, N4);
        }
        ok = ok && norm_rows(true, v_x2, vm_pre_w, &vm_pre_b, v_xn, N4, 4 * D, c.v_eps, true);
        ok = ok && gemm(v_xn, N4, c.vm_inter, 4 * D, vm.fc1_w, v_mlp32, true, 0.0f, &vm.fc1_b);
        ok = ok && act(v_mlp32, v_mlp16, (size_t)N4 * c.vm_inter, 0);
        return ok && gemm(v_mlp16, N4, D, c.vm_inter, vm.fc2_w, v_x, true, 1.0f, &vm.fc2_b);
    }

    bool vis_merger(int N) {
        int D = c.vD, N4 = N / 4;
        bool ok = true;
        if (c.vision_kind == 0) {
            ok = norm_rows(true, v_x, mg_ln_w, &mg_ln_b, v_xn, N, D, c.v_eps, true);
        } else {
            ok = norm_rows(true, v_x, post_ln_w, &post_ln_b, v_x2, N, D, c.v_eps, false);
            ok = ok && gather(v_x2, v_x, v_perm, N, D);
            ok = ok && norm_rows(true, v_x, mg_ln_w, &mg_ln_b, v_xn, N4, 4 * D, c.v_eps, true);
        }
        ok = ok && gemm(v_xn, N4, c.merger_hidden, c.merger_in, mg_fc1_w, v_mlp32, true, 0.0f, &mg_fc1_b);
        ok = ok && act(v_mlp32, v_mlp16, (size_t)N4 * c.merger_hidden, 1);
        return ok && gemm(v_mlp16, N4, c.vis_out, c.merger_hidden, mg_fc2_w, feat, true, 0.0f, &mg_fc2_b);
    }

    // Returns rows written to out (features, or hidden after stop_block blocks), -1 on error.
    int encode_image(const float* patches, int N, const int* aux, const int* cu, int n_seg, const int* win_perm,
                     const int* merge_perm, int stop_block, float* out, long long out_cap, float* ms, std::string& err) {
        if (!patches || !aux || !cu) { err = "null vision input"; return -1; }
        if (!check_vision_inputs(N, aux, cu, n_seg, win_perm, merge_perm, err)) return -1;
        if (stop_block > c.v_layers) { err = "stop_block beyond vision depth"; return -1; }
        double t0 = now_ms();
        if (!ensure_N(N)) { err = ctx.last_error; return -1; }
        size_t fcap = (size_t)(N / 4) * c.vis_out * 4;
        if (fcap > cap_feat) {
            if (!alloc(feat, fcap)) { cap_feat = 0; err = ctx.last_error; return -1; }
            cap_feat = fcap;
        }
        n_feat = 0;
        int max_seg = 0;
        for (int s = 0; s < n_seg; ++s) max_seg = std::max(max_seg, cu[s + 1] - cu[s]);
        std::vector<int> cu2((size_t)n_seg + 1);
        for (int s = 0; s <= n_seg; ++s) cu2[(size_t)s] = cu[s] / 4;
        bool ok = h2d(v_p32, patches, (size_t)N * c.patch_k * 4) && h2d(v_aux, aux, (size_t)N * 16) &&
                  h2d(v_cu, cu, (size_t)(n_seg + 1) * 4);
        if (win_perm) ok = ok && h2d(v_perm2, win_perm, (size_t)N * 4) && h2d(v_cu2, cu2.data(), cu2.size() * 4);
        if (merge_perm) ok = ok && h2d(v_perm, merge_perm, (size_t)(win_perm ? N / 4 : N) * 4);
        {
            PatchCastParams pc{N, c.patch_k, c.patch_k_pad};
            void* a[] = {&v_p32, &v_p16, &pc};
            ok = ok && rows_kernel(k_patch_cast, a, c.patch_k_pad, N);
        }
        ok = ok && gemm(v_p16, N, c.vD, c.patch_k_pad, patch_w, v_x, true, 0.0f, &patch_b);
        {
            PosParams pp{N, c.vD, c.pos_side};
            const void* pos = wp(vpos);
            void* a[] = {&v_x, &pos, &v_aux, &pp};
            ok = ok && rows_kernel(c.vision_kind == 0 ? k_pos_bilinear : k_pos_gather, a, c.vD, N);
        }
        int n_cur = N, seg_cur = max_seg;
        const int* cu_cur = v_cu;
        int out_rows = -1, out_width = c.vD;
        for (int j = 0; j < c.v_layers && ok; ++j) {
            if (stop_block == j) { out_rows = n_cur; break; }
            ok = vis_block(VB[(size_t)j], n_cur, cu_cur, n_seg, seg_cur);
            if (ok && win_perm && j == c.insert_layer) {
                ok = window_merger(n_cur);
                n_cur /= 4; seg_cur /= 4; cu_cur = v_cu2;
            }
        }
        if (ok && stop_block == c.v_layers) out_rows = n_cur;
        bool full = out_rows < 0;
        if (ok && full) {
            ok = vis_merger(n_cur);
            out_rows = n_cur / 4;
            out_width = c.vis_out;
        }
        if (ok && out) {
            if ((long long)out_rows * out_width > out_cap) {
                cudaStreamSynchronize(ctx.stream);
                err = "output buffer too small";
                return -1;
            }
            ok = d2h(out, full ? (const void*)feat : (const void*)v_x, (size_t)out_rows * out_width * 4);
        }
        if (!sync("vision", err)) return -1;
        if (!ok) { err = "vision launch failed: " + ctx.last_error; return -1; }
        tfcuda::flush_autotune_cache(ctx);
        if (full) n_feat = out_rows;
        if (ms) *ms = (float)(now_ms() - t0);
        return out_rows;
    }

    // ---------------------------------------------------------------------------------------
    // LM prefill
    // ---------------------------------------------------------------------------------------
    bool gdn_prefill(const LmLayer& l, int T) {
        int P = P_gdn(), C = CC();
        float* st = gdn_state + (size_t)l.sub * c.lv_heads * kDk * kDk;
        float* rg = ring + (size_t)l.sub * C * c.conv_k;
        const void *cw = wp(l.conv_w), *na = wp(l.neg_a), *db = wp(l.dt_bias), *gw = wp(l.gnorm);
        GdnPrepParams gp{T, P, c.lk_heads, c.lv_heads, c.conv_k};
        void* a0[] = {&t_proj, &cw, &na, &db, &t_q, &t_k, &t_v, &t_g, &t_b, &gp};
        bool ok = launch(k_gdn_prep, (unsigned)T, (unsigned)c.lk_heads, 1, 128, a0);
        RingParams rp{T, P, C, c.conv_k - 1, c.conv_k};
        void* a1[] = {&t_proj, &rg, &rp};
        ok = ok && launch(k_ring_store, (unsigned)((C + 255) / 256), 1, 1, 256, a1);
        GdnScanParams sp{T, c.lk_heads, c.lv_heads};
        void* a2[] = {&t_q, &t_k, &t_v, &t_g, &t_b, &st, &t_y, &sp};
        ok = ok && launch(k_gdn_scan, (unsigned)c.lv_heads, kDk / 16, 1, 128, a2);
        GatedNormParams np{T, c.lv_heads, P, 2 * KD() + VD(), c.eps};
        void* a3[] = {&t_y, &t_proj, &gw, &t_o16, &np};
        return ok && launch(k_gated_norm, (unsigned)T, (unsigned)c.lv_heads, 1, 32, a3);
    }

    bool fa_prep(const LmLayer& l, const float* proj, const int* pos3, void* qout, int T, int use_state) {
        FaPrepParams fp{T, P_fa(), c.heads, c.kv_heads, c.rot, c.sec_h, c.sec_w, max_ctx, use_state, c.eps};
        size_t co = (size_t)l.sub * c.kv_heads * max_ctx * c.head_dim;
        __half* kc = kcache + co;
        __half* vc = vcache + co;
        const void *qn = wp(l.q_norm), *kn = wp(l.k_norm);
        void* a[] = {&proj, &qn, &kn, &pos3, &inv_lm, &qout, &kc, &vc, &d_st, &fp};
        return launch(k_fa_prep, (unsigned)T, (unsigned)(c.heads + 2 * c.kv_heads), 1, 256, a);
    }

    bool fa_prefill(const LmLayer& l, int T) {
        bool ok = fa_prep(l, t_proj, t_pos3, t_q16, T, 0);
        size_t co = (size_t)l.sub * c.kv_heads * max_ctx * c.head_dim;
        const __half* kc = kcache + co;
        const __half* vc = vcache + co;
        LmAttnParams ap{T, c.heads, c.kv_heads, max_ctx, P_fa(), AD() + 2 * c.kv_heads * c.head_dim,
                        kLog2e / std::sqrt((float)c.head_dim)};
        void* a[] = {&t_q16, &kc, &vc, &t_proj, &t_o16, &ap};
        return ok && launch(k_fa2_lm, (unsigned)((T + 15) / 16), (unsigned)c.heads, 1, 128, a);
    }

    bool lm_layer_prefill(const LmLayer& l, int T) {
        int D = c.D;
        bool ok = norm_rows(false, t_h, l.in_norm, nullptr, t_xn, T, D, c.eps, true);
        ok = ok && gemm(t_xn, T, l.proj.N, D, l.proj.w, t_proj, true, 0.0f, nullptr);
        ok = ok && (l.full ? fa_prefill(l, T) : gdn_prefill(l, T));
        ok = ok && gemm(t_o16, T, D, l.out.K, l.out.w, t_h, true, 1.0f, nullptr);
        ok = ok && norm_rows(false, t_h, l.post_norm, nullptr, t_xn, T, D, c.eps, true);
        ok = ok && gemm(t_xn, T, 2 * c.inter, D, l.gate_up.w, t_proj, true, 0.0f, nullptr);
        {
            RowsParams sp{T, c.inter};
            void* a[] = {&t_proj, &t_act, &sp};
            ok = ok && rows_kernel(k_swiglu, a, c.inter, T);
        }
        return ok && gemm(t_act, T, D, c.inter, l.down.w, t_h, true, 1.0f, nullptr);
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

    // Enqueues state reset + embedding + layers [0, n_layers) of the prompt.
    bool encode_prefill(const int* ids, int T, const int* img_row, const int* pos3, int next_rope, int n_layers,
                        int max_new, const int* eos, int n_eos, std::string& err) {
        if (!check_prompt(ids, T, img_row, pos3, err)) return false;
        if (!ensure_T(T)) { err = ctx.last_error; return false; }
        std::vector<int> rows((size_t)T);
        for (int t = 0; t < T; ++t) rows[(size_t)t] = img_row ? img_row[t] : -1;
        std::memset(h_st, 0, sizeof(Q35State));
        h_st->n_ctx = T;
        h_st->rope_pos = next_rope;
        h_st->max_ctx = max_ctx;
        h_st->max_new = max_new;
        h_st->n_eos = n_eos;
        for (int i = 0; i < n_eos; ++i) h_st->eos[i] = eos[i];
        bool ok = h2d(t_ids, ids, (size_t)T * 4) && h2d(t_rows, rows.data(), (size_t)T * 4) &&
                  h2d(t_pos3, pos3, (size_t)T * 3 * 4) && h2d(d_st, h_st, sizeof(Q35State)) &&
                  cudaMemsetAsync(gdn_state, 0, (size_t)std::max(n_gdn, 1) * c.lv_heads * kDk * kDk * 4, ctx.stream) == cudaSuccess;
        // The pinned mirror is reused for read-back only after this copy completes (next sync).
        {
            RowsParams ep{T, c.D};
            const void* emb = wp(embed.w);
            const float* img = feat ? feat : static_cast<const float*>(dummy);
            void* a[] = {&t_ids, &t_rows, &emb, &img, &t_h, &ep};
            ok = ok && rows_kernel(k_embed_rows, a, c.D, T);
        }
        for (int i = 0; i < n_layers && ok; ++i) ok = lm_layer_prefill(L[(size_t)i], T);
        if (!ok) err = "prefill launch failed: " + ctx.last_error;
        return ok;
    }

    // ---------------------------------------------------------------------------------------
    // Decode
    // ---------------------------------------------------------------------------------------
    int lin_fmt(const Lin& l) const {
        if (wfmt == kFmtBf12)
            return (l.bf >= 0 && l.bf < (int)bf12.mats.size() && bf12.mats[(size_t)l.bf].valid) ? kFmtBf12 : kFmtF16;
        if (wfmt == kFmtQ4) {
            if (l.d_q4 && l.d_s4) return kFmtQ4;
            if (l.has_q8) return kFmtQ8;
        }
        if (wfmt == kFmtQ8 && l.has_q8) return kFmtQ8;
        return kFmtF16;
    }

    bool gemv(const Lin& l, const float* x, const uint64_t* norm_off, float* y, int epi, int write_logits) {
        int f = lin_fmt(l);
        int N = epi == kEpiGlu ? l.N / 2 : l.N;
        Q35GemvParams gp{N, l.K, norm_off ? 1 : 0, write_logits, 0, c.eps};
        const void *w0 = wp(l.w), *w1 = w0;
        const void *ep = dummy, *ec = dummy, *ev = dummy;
        if (f == kFmtBf12) {
            const tfcuda::Bf12Mat& m = bf12.mats[(size_t)l.bf];
            w0 = bf12.d_hi8 + m.hi8_off;
            w1 = bf12.d_lo4 + m.lo4_off;
            if (m.n_esc > 0) {
                gp.n_esc = m.n_esc;
                ep = bf12.d_esc_ptr + m.esc_ptr_off;
                ec = bf12.d_esc_col + m.esc_col_off;
                ev = bf12.d_esc_val + m.esc_val_off;
            }
        } else if (f == kFmtQ8) {
            w0 = wp(l.q8);
            w1 = wp(l.q8s);
        } else if (f == kFmtQ4) {
            w0 = l.d_q4;
            w1 = l.d_s4;
        }
        const void* nw = norm_off ? wp(*norm_off) : dummy;
        void* a[] = {&d_st, &x, &nw, &w0, &w1, &ep, &ec, &ev, &y, &d_part, &gp};
        if (epi < 3 && N <= 4096 && k_gemv4[f][epi]) {
            return launch(k_gemv4[f][epi], (unsigned)((N + 3) / 4), 1, 1, 128, a);
        }
        int rows = epi == kEpiGlu ? 8 : 16;
        return launch(k_gemv[f][epi], (unsigned)((N + rows - 1) / rows), 1, 1, 128, a);
    }

    bool argmax_commit(int first) {
        ArgFinParams ap{n_part, first};
        void* a[] = {&d_part, &d_st, &d_tokens, &ap};
        return launch(k_argmax, 1, 1, 1, 1024, a);
    }

    bool decode_layer(const LmLayer& l) {
        bool ok = gemv(l.proj, d_h, &l.in_norm, d_proj, kEpiStore, 0);
        if (l.full) {
            ok = ok && fa_prep(l, d_proj, static_cast<const int*>(dummy), d_q, 1, 1);
            size_t co = (size_t)l.sub * c.kv_heads * max_ctx * c.head_dim;
            const __half* kc = kcache + co;
            const __half* vc = vcache + co;
            DecAttnParams ap{c.heads, c.kv_heads, max_ctx, P_fa(), AD() + 2 * c.kv_heads * c.head_dim,
                             1.0f / std::sqrt((float)c.head_dim)};
            void* a[] = {&d_q, &kc, &vc, &d_proj, &d_o, &d_st, &ap};
            ok = ok && launch(k_fa_dec, (unsigned)c.heads, 1, 1, 512, a);
        } else {
            float* st = gdn_state + (size_t)l.sub * c.lv_heads * kDk * kDk;
            float* rg = ring + (size_t)l.sub * CC() * c.conv_k;
            const void *cw = wp(l.conv_w), *na = wp(l.neg_a), *db = wp(l.dt_bias), *gw = wp(l.gnorm);
            GdnStepParams sp{P_gdn(), c.lk_heads, c.lv_heads, c.conv_k, c.conv_k, 2 * KD() + VD(), c.eps};
            void* a[] = {&d_st, &d_proj, &cw, &rg, &na, &db, &st, &gw, &d_o, &sp};
            ok = ok && launch(k_gdn_step, (unsigned)c.lv_heads, 1, 1, 512, a);
        }
        ok = ok && gemv(l.out, d_o, nullptr, d_h, kEpiAdd, 0);
        ok = ok && gemv(l.gate_up, d_h, &l.post_norm, d_act, kEpiGlu, 0);
        return ok && gemv(l.down, d_act, nullptr, d_h, kEpiAdd, 0);
    }

    bool decode_step(int write_logits) {
        const void* emb = wp(embed.w);
        int D = c.D;
        void* a[] = {&d_st, &emb, &d_h, &D};
        bool ok = launch(k_embed_state, (unsigned)((D + 255) / 256), 1, 1, 256, a);
        for (int i = 0; i < c.layers && ok; ++i) ok = decode_layer(L[(size_t)i]);
        ok = ok && gemv(embed, d_h, &lm_norm, d_logits, kEpiLogits, write_logits);
        return ok && argmax_commit(0);
    }

    bool read_state(std::string& err) {
        if (!d2h(h_st, d_st, sizeof(Q35State))) { err = "state read-back failed"; return false; }
        return sync("decode", err);
    }

    // ---------------------------------------------------------------------------------------
    // Public operations
    // ---------------------------------------------------------------------------------------
    int prefill(const int* ids, int T, const int* img_row, const int* pos3, int next_rope, int stop_layer,
                int logits_mode, float* out, long long out_cap, float* ms, std::string& err) {
        double t0 = now_ms();
        int n_layers = stop_layer >= 0 ? std::min(stop_layer, c.layers) : c.layers;
        if (logits_mode < 0 || logits_mode > 2) { err = "logits_mode must be 0, 1 or 2"; return -1; }
        if (stop_layer >= 0 && logits_mode != 0) { err = "stop_layer returns hidden states; use logits_mode 0"; return -1; }
        long long need = stop_layer >= 0 ? (long long)T * c.D : logits_mode == 1 ? c.vocab : logits_mode == 2 ? (long long)T * c.vocab : 0;
        if (need > 0 && (!out || out_cap < need)) { err = "output buffer too small"; return -1; }
        bool ok = encode_prefill(ids, T, img_row, pos3, next_rope, n_layers, 1, nullptr, 0, err);
        if (ok && logits_mode == 1) {
            ok = gemv(embed, t_h + (size_t)(T - 1) * c.D, &lm_norm, d_logits, kEpiLogits, 1) && argmax_commit(1);
        } else if (ok && logits_mode == 2) {
            size_t nb = (size_t)T * c.vocab * 4;
            if (nb > cap_logits) {
                ok = alloc(t_logits, nb);
                cap_logits = ok ? nb : 0;
            }
            ok = ok && norm_rows(false, t_h, lm_norm, nullptr, t_xn, T, c.D, c.eps, true);
            ok = ok && gemm(t_xn, T, c.vocab, c.D, embed.w, t_logits, true, 0.0f, nullptr);
        }
        if (ok && stop_layer >= 0) ok = d2h(out, t_h, (size_t)T * c.D * 4);
        else if (ok && logits_mode == 1) ok = d2h(out, d_logits, (size_t)c.vocab * 4);
        else if (ok && logits_mode == 2) ok = d2h(out, t_logits, (size_t)T * c.vocab * 4);
        ok = ok && d2h(h_st, d_st, sizeof(Q35State));
        if (!sync("prefill", err)) return -1;
        if (!ok) { if (err.empty()) err = "prefill launch failed: " + ctx.last_error; return -1; }
        tfcuda::flush_autotune_cache(ctx);
        if (ms) *ms = (float)(now_ms() - t0);
        return T;
    }

    // One decode step on `token` at the current position; returns the greedy next token.
    int decode_logits(int token, float* out, long long out_cap, std::string& err) {
        if (token < 0 || token >= c.vocab) { err = "token id out of vocabulary"; return -1; }
        if (h_st->max_ctx != max_ctx || h_st->n_ctx <= 0) { err = "run prefill before decode"; return -1; }
        if (h_st->n_ctx + 1 >= max_ctx) { err = "context full"; return -1; }
        if (out && out_cap < c.vocab) { err = "output buffer too small"; return -1; }
        h_st->cur_tok = token; h_st->done = 0; h_st->n_gen = 0; h_st->max_new = 1; h_st->n_eos = 0;
        int tok = -1;
        bool ok = h2d(d_st, h_st, sizeof(Q35State)) && decode_step(out ? 1 : 0);
        if (ok && out) ok = d2h(out, d_logits, (size_t)c.vocab * 4);
        ok = ok && d2h(&tok, d_tokens, 4) && d2h(h_st, d_st, sizeof(Q35State));
        if (!sync("decode", err)) return -1;
        if (!ok) { err = "decode launch failed: " + ctx.last_error; return -1; }
        return tok;
    }

    int generate(const int* ids, int T, const int* img_row, const int* pos3, int next_rope, int max_new,
                 const int* eos, int n_eos, int* out_tokens, float* ms2, std::string& err) {
        if (max_new <= 0 || !out_tokens) { err = "max_new must be positive"; return -1; }
        if (n_eos < 0 || n_eos > kMaxEos || (n_eos > 0 && !eos)) { err = "at most 8 eos ids"; return -1; }
        // The context ends before max_ctx tokens are generated, so the token buffer (max_ctx) never overflows.
        int cap_new = std::min(max_new, max_ctx);
        double t0 = now_ms();
        bool ok = encode_prefill(ids, T, img_row, pos3, next_rope, c.layers, cap_new, eos, n_eos, err);
        ok = ok && gemv(embed, t_h + (size_t)(T - 1) * c.D, &lm_norm, d_logits, kEpiLogits, 0) && argmax_commit(1);
        if (!ok) { cudaStreamSynchronize(ctx.stream); if (err.empty()) err = "prefill launch failed: " + ctx.last_error; return -1; }
        if (!read_state(err)) return -1;
        tfcuda::flush_autotune_cache(ctx);
        double t1 = now_ms();
        int steps_left = cap_new - 1;
        const uint64_t gkey = 0x5135000000000000ULL | ((uint64_t)wfmt << 8) | (uint64_t)graph_steps;
        if (use_graph && steps_left > 0 && !h_st->done && !tfcuda::graph_has(ctx, gkey)) {
            tfcuda::GraphCaptureGuard cap(ctx);  // never leaves ctx.stream stuck in capture
            if (cap.begin()) {
                bool cap_ok = true;
                for (int i = 0; i < graph_steps && cap_ok; ++i) cap_ok = decode_step(0);
                if (cap_ok) cap.end(gkey);
            }
            cudaGetLastError();
        }
        while (steps_left > 0 && !h_st->done) {
            if (use_graph && tfcuda::graph_has(ctx, gkey)) {
                ok = tfcuda::graph_launch(ctx, gkey);
                steps_left -= graph_steps;  // steps past done / max_new are no-ops on the GPU
            } else {
                int n = std::min(graph_steps, steps_left);
                for (int i = 0; i < n && ok; ++i) ok = decode_step(0);
                steps_left -= n;
            }
            if (!ok) { cudaStreamSynchronize(ctx.stream); err = "decode launch failed: " + ctx.last_error; return -1; }
            if (!read_state(err)) return -1;
        }
        int n = std::min(h_st->n_gen, cap_new);
        if (n > 0 && (!d2h(out_tokens, d_tokens, (size_t)n * 4) || !sync("token read-back", err))) {
            if (err.empty()) err = "token read-back failed";
            return -1;
        }
        if (ms2) {
            ms2[0] = (float)(t1 - t0);
            ms2[1] = (float)(now_ms() - t1);
        }
        return n;
    }

    int audit(char* out_json, int max_len) {
        std::ostringstream ss;
        ss << "{";
        int max_local = 0;
        bool first = true;
        for (const auto& kv : kernel_list()) {
            tfcuda::KernelResourceInfo info{};
            tfcuda::audit_kernel(kv.second, kv.first, info);
            max_local = std::max(max_local, info.local_bytes);
            if (!first) ss << ",";
            first = false;
            ss << "\"" << kv.first << "\":{\"regs\":" << info.num_regs << ",\"local_bytes\":" << info.local_bytes
               << ",\"shared_bytes\":" << info.shared_bytes << ",\"max_threads\":" << info.max_threads << "}";
        }
        ss << "}";
        std::string s = ss.str();
        if (out_json && max_len > 0) {
            int n = (int)std::min(s.size(), (size_t)max_len - 1);
            std::memcpy(out_json, s.data(), (size_t)n);
            out_json[n] = '\0';
        }
        return max_local;
    }
};

std::string read_source(const char* provided, std::string& err) {
    std::string p = (provided && provided[0]) ? std::string(provided)
                                              : tfcuda::resolve_shader_path("tf_qwen35_vlm_cuda.cuh", "qwen35_vlm");
    std::string s = p.empty() ? std::string() : tfcuda::read_text_file_str(p);
    if (s.empty()) err = "cannot read CUDA kernel source tf_qwen35_vlm_cuda.cuh";
    return s;
}

}  // namespace

// =============================================================================================
// C ABI (same semantics as the Metal tf_q35_* exports)
// =============================================================================================
extern "C" {

const char* tf_q35_last_error() { return g_last_error.c_str(); }

// weight_mode: 0 auto (FP16), 1 FP16, 2 BF12 (rounded), 3 Q8_g32 (needs a q8 pack).
void* tf_q35_create(const char* q35_cuh, const char* tfw_path, int weight_mode, int max_ctx) {
    try {
        g_last_error.clear();
        if (!tfw_path || !tfw_path[0]) { g_last_error = "tfw_path is null"; return nullptr; }
        std::string src = read_source(q35_cuh, g_last_error);
        if (src.empty()) return nullptr;
        auto e = std::make_unique<Engine>();
        if (!e->init(src, tfw_path, weight_mode, max_ctx, g_last_error)) {
            return nullptr;
        }
        if (weight_mode == 3) {
            if (!e->embed.has_q8) { g_last_error = "weight_mode q8 needs a pack made with quant='q8'"; return nullptr; }
            for (const LmLayer& l : e->L) {
                if (!l.proj.has_q8 || !l.out.has_q8 || !l.gate_up.has_q8 || !l.down.has_q8) {
                    g_last_error = "weight_mode q8 needs a pack made with quant='q8'";
                    return nullptr;
                }
            }
        }
        return e.release();
    } catch (const std::exception& ex) {
        g_last_error = std::string("create failed: ") + ex.what();
        return nullptr;
    }
}

void tf_q35_destroy(void* h) { delete static_cast<Engine*>(h); }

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

// layers_per_commit != 0 launches decode steps eagerly (no CUDA Graph); steps_per_commit is the
// number of decode steps per graph / host sync, clamped to [1, 64].
int tf_q35_set_commit(void* h, int layers_per_commit, int steps_per_commit) {
    if (!h) return -1;
    Engine* e = static_cast<Engine*>(h);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    e->use_graph = layers_per_commit == 0;
    e->graph_steps = std::min(std::max(1, steps_per_commit), kMaxGraphSteps);
    return 0;
}

int tf_q35_encode_image(void* h, const float* patches, int n_patches, const int* aux, const int* cu, int n_seg,
                        const int* win_perm, const int* merge_perm, int stop_block, float* out, long long out_cap,
                        float* ms) {
    if (!h) { g_last_error = "null engine"; return -1; }
    Engine* e = static_cast<Engine*>(h);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    try {
        g_last_error.clear();
        return e->encode_image(patches, n_patches, aux, cu, n_seg, win_perm, merge_perm, stop_block, out, out_cap, ms,
                               g_last_error);
    } catch (const std::exception& ex) {
        g_last_error = std::string("encode_image failed: ") + ex.what();
        return -1;
    }
}

int tf_q35_prefill(void* h, const int* ids, int T, const int* img_row, const int* pos3, int next_rope,
                   int stop_layer, int logits_mode, float* out, long long out_cap, float* ms) {
    if (!h) { g_last_error = "null engine"; return -1; }
    Engine* e = static_cast<Engine*>(h);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    try {
        g_last_error.clear();
        return e->prefill(ids, T, img_row, pos3, next_rope, stop_layer, logits_mode, out, out_cap, ms, g_last_error);
    } catch (const std::exception& ex) {
        g_last_error = std::string("prefill failed: ") + ex.what();
        return -1;
    }
}

int tf_q35_decode_logits(void* h, int token, float* out, long long out_cap) {
    if (!h) { g_last_error = "null engine"; return -1; }
    Engine* e = static_cast<Engine*>(h);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    try {
        g_last_error.clear();
        return e->decode_logits(token, out, out_cap, g_last_error);
    } catch (const std::exception& ex) {
        g_last_error = std::string("decode failed: ") + ex.what();
        return -1;
    }
}

int tf_q35_generate(void* h, const int* ids, int T, const int* img_row, const int* pos3, int next_rope,
                    int max_new, const int* eos, int n_eos, int* out_tokens, float* ms2) {
    if (!h) { g_last_error = "null engine"; return -1; }
    Engine* e = static_cast<Engine*>(h);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    try {
        g_last_error.clear();
        return e->generate(ids, T, img_row, pos3, next_rope, max_new, eos, n_eos, out_tokens, ms2, g_last_error);
    } catch (const std::exception& ex) {
        g_last_error = std::string("generate failed: ") + ex.what();
        return -1;
    }
}

// Per-kernel registers / local (stack + spill) / shared bytes as JSON; returns the largest
// local_bytes over all engine kernels (0 = no stack, no spills), -1 on error.
int tf_q35_audit_kernels(void* h, char* out_json, int max_len) {
    if (!h) { g_last_error = "null engine"; return -1; }
    Engine* e = static_cast<Engine*>(h);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    return e->audit(out_json, max_len);
}

}  // extern "C"
