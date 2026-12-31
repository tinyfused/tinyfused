// SPDX-License-Identifier: MIT
// tinyfused bare-CUDA Idefics3 VLM engine (granite-docling-258M class models), C ABI.
// Zero PyTorch / ONNX / cuDNN: CUDA driver + runtime, NVRTC and cuBLASLt only.
//
// Pipeline (same .tfw as the Metal engine):
//   1. Vision tower: tf_vit_cuda.cuh kernels (patch gather, mma.sync FlashAttention-2 Dh=64 with
//      fused QKV bias, fused residual+bias+LayerNorm, GELU-tanh) + autotuned cuBLASLt FP16 GEMMs
//      accumulating into an FP32 residual stream.
//   2. Connector: pixel shuffle + bias-free projection -> FP32 image rows.
//   3. Prefill: image rows injected at <image> tokens, cuBLASLt GEMMs, RoPE + KV-cache write,
//      causal GQA FlashAttention-2 (mma.sync), SwiGLU.
//   4. Decode: steps of fused RMSNorm+GEMV (FP16, zero-I2F Q8_g32, BF12 2-plane + CSR escapes),
//      split-K GQA attention and the on-GPU sampler, captured once per format into a CUDA Graph
//      of kGraphSteps tokens and replayed with one host sync per graph.
//   5. Decode of a batch: every prompt keeps its own length and cache; one step takes a token of
//      each row through the FP16 products of the prefill, so the weights are read once for all rows.

#include "tf_cuda_core.h"
#include "engines/tf_vlm_q4.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kMaxEos = 4;
constexpr int kAttnChunk = 128;
constexpr int kMaxGemvK = 1536;
constexpr int kGraphSteps = 8;
constexpr int kMaxRows = 64;
constexpr int kNoMemory = 1;  // a batch call that fits only with fewer rows
constexpr float kSwigluScale = 0.125f;  // prefill SwiGLU stored x1/8 in FP16 (|x| reaches 2.8e4)

// ---- Param structs (must match tf_idefics3_vlm_cuda.cuh / tf_vit_cuda.cuh)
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
struct ViTAttnParams      { int B, S, H, Dh; float scale; int is_causal; };
struct ResLnParams        { int M, D; float eps; };
struct BiasActParams      { int M, N; };
struct I3ShuffleParams    { int n_tiles, G, s, C; };
struct I3RowsParams       { int T, D, n_img, vocab; };
struct I3NormParams       { int M, D; float eps; };
struct I3RopeParams       { int T, pos0, H, KVH, max_pos, layer_off; };
struct I3CausalParams     { int T, pos0, H, KVH, max_pos; float scale; int head_major_q; };
struct I3ActParams        { int M, F; float out_scale; };
struct I3GemvParams       { int N, K, n_esc, pad; };
struct I3TwoParams        { int N, K; float eps; };
struct I3DecRopeParams    { int H, KVH, max_pos; long long row_kv; };
struct I3DecAttnParams    { int H, KVH, max_pos, max_chunks; float scale; long long row_kv; };
// Weights of one decoder layer, and the rest of what i3_step needs.
struct I3StepLayer {
    const void *qkv, *o, *gu, *down, *in_norm, *post_norm;
    __half *k, *v;
};
struct I3StepParams {
    const void *embed, *norm, *rope;
    float *x, *qkv, *part, *act, *logits;
    int layers, D, H, KVH, ffn, vocab, max_pos, prefetch;
    float scale;
};
constexpr int kStepUnits = 16, kStepMaxK = 1536;  // I3_MAX_UNITS and I3_MAX_K of the kernels
struct I3SampleParams     { int vocab, steps_cap; };
constexpr int kDoneNoToken = 2;  // matches I3_DONE_NO_TOKEN in the sampler

struct I3State {
    int pos, step, max_steps, done, cur_tok, max_pos, n_eos;
    int eos[kMaxEos];
    int do_sample, top_k;
    float temperature, top_p;
    uint32_t seed_lo, seed_hi;
    float rms_eps;
    unsigned arrived;  // blocks of i3_step that reached its latest barrier
};

struct Config {
    int vis_dim = 0, vis_layers = 0, vis_heads = 0, vis_ffn = 0;
    float vis_eps = 1e-6f;
    int image_size = 0, patch = 0, scale = 0;
    int dim = 0, layers = 0, heads = 0, kv_heads = 0, head_dim = 0, ffn = 0, vocab = 0;
    float rms_eps = 1e-5f, rope_theta = 0.0f;
    int max_pos = 0, image_token_id = -1;
    int grid() const { return image_size / patch; }
    int n_patch() const { return grid() * grid(); }
    int img_seq() const { return (grid() / scale) * (grid() / scale); }
    int qkv_rows() const { return (heads + 2 * kv_heads) * head_dim; }
    int kp() const { return 3 * patch * patch; }
};

struct DecMat {
    uint64_t f16 = 0, q8 = 0, s8 = 0;
    int N = 0, K = 0, bf12 = -1;
    uint8_t* d_q4 = nullptr;
    __half* d_s4 = nullptr;
};
struct VisLayer { uint64_t ln1_w, ln1_b, qkv_w, qkv_b, o_w, o_b, ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b; };
struct TextLayer { uint64_t in_norm, post_norm; DecMat qkv, o, gu, down; };

static thread_local std::string g_last_error;

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static bool parse_manifest(const std::string& path, Config& c, std::unordered_map<std::string, uint64_t>& offs,
                           std::string& err) {
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(path, root, err)) return false;
    if (root.get_str("format") != "tfw_idefics3_vlm") { err = "Manifest format is not tfw_idefics3_vlm"; return false; }
    const tfcuda::JsonVal& cf = root.at("config");
    const tfcuda::JsonVal& vc = cf.at("vision");
    const tfcuda::JsonVal& tc = cf.at("text");
    const tfcuda::JsonVal& of = root.at("offsets");
    if (vc.type != tfcuda::JsonVal::J_OBJ || tc.type != tfcuda::JsonVal::J_OBJ || of.type != tfcuda::JsonVal::J_OBJ) {
        err = "Manifest missing config.vision / config.text / offsets";
        return false;
    }
    c.vis_dim = vc.get_int("hidden_size"); c.vis_layers = vc.get_int("num_layers"); c.vis_heads = vc.get_int("num_heads");
    c.vis_ffn = vc.get_int("ffn"); c.vis_eps = vc.get_float("ln_eps", 1e-6f);
    c.image_size = vc.get_int("image_size"); c.patch = vc.get_int("patch_size");
    c.scale = cf.get_int("scale_factor");
    c.dim = tc.get_int("hidden_size"); c.layers = tc.get_int("num_layers"); c.heads = tc.get_int("num_heads");
    c.kv_heads = tc.get_int("num_kv_heads"); c.head_dim = tc.get_int("head_dim"); c.ffn = tc.get_int("ffn");
    c.vocab = tc.get_int("vocab_size"); c.rms_eps = tc.get_float("rms_eps", 1e-5f);
    c.rope_theta = tc.get_float("rope_theta", 0.0f);
    c.max_pos = tc.get_int("max_position_embeddings"); c.image_token_id = cf.get_int("image_token_id", -1);
    bool ok = c.vis_heads > 0 && c.vis_dim == 64 * c.vis_heads && c.vis_layers > 0 && c.vis_ffn % 64 == 0 &&
              c.patch > 0 && c.image_size % c.patch == 0 && c.scale > 0 && c.grid() % c.scale == 0 &&
              c.kp() % 8 == 0 && c.head_dim == 64 && c.heads * 64 == c.dim && c.kv_heads > 0 &&
              c.heads % c.kv_heads == 0 && c.heads / c.kv_heads <= 4 && c.dim % 32 == 0 && c.ffn % 32 == 0 &&
              c.ffn <= kMaxGemvK && c.dim <= kMaxGemvK && c.layers > 0 && c.vocab > 0 && c.max_pos > 0;
    if (!ok) { err = "Unsupported idefics3 geometry in manifest"; return false; }
    for (const auto& kv : of.oval) {
        if (!kv.second || kv.second->type != tfcuda::JsonVal::J_NUM || !kv.second->is_int || kv.second->ival < 0) {
            err = "Non-integer offset in manifest";
            return false;
        }
        offs[kv.first] = kv.second->as_u64();
    }
    return true;
}

struct Engine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights w;
    Config cfg;
    std::unordered_map<std::string, uint64_t> offsets;
    std::string missing;
    uint64_t off(const std::string& k) { return tfcuda::tfw_require(offsets, k, missing); }

    CUmodule mod_vit = nullptr, mod_i3 = nullptr;
    CUfunction fn_patches = nullptr, fn_embed_asm = nullptr, fn_ln_f16 = nullptr, fn_vit_fa = nullptr;
    CUfunction fn_res_ln = nullptr, fn_bias_gelu = nullptr;
    CUfunction fn_shuffle = nullptr, fn_f16_f32 = nullptr, fn_rows = nullptr, fn_rms = nullptr, fn_rope = nullptr;
    CUfunction fn_fused_rms = nullptr, fn_scatter = nullptr;
    CUfunction fn_causal = nullptr, fn_swiglu = nullptr, fn_dec_embed = nullptr, fn_dec_rope = nullptr;
    CUfunction fn_attn_split = nullptr, fn_attn_merge = nullptr, fn_attn_merge_f16 = nullptr, fn_sample = nullptr, fn_step = nullptr, fn_pack = nullptr, fn_pack_q4 = nullptr;
    CUfunction fn_gemv[4][3] = {};
    CUfunction fn_two[4] = {};  // [0 = norm+store, 1 = add, 2 = norm+SwiGLU, 3 = LM head] for a batch of two
    CUfunction fn_gemv4[4][3] = {};  // [fmt: 0=f16,1=q8,2=bf12,3=q4][0 = norm+store, 1 = add, 2 = norm+SwiGLU]

    uint64_t v_patch_w = 0, v_patch_b = 0, v_pos = 0, v_post_w = 0, v_post_b = 0, c_proj = 0, t_norm = 0, t_rope = 0;
    DecMat embed;
    std::vector<VisLayer> vis;
    std::vector<TextLayer> txt;

    tfcuda::Bf12Pool bf12;
    bool bf12_tried = false;
    bool q4_tried = false;

    // Workspaces
    int cap_host_tiles = 0;
    int cap_tiles = 0, cap_T = 0, cap_img_rows = 0, n_img_rows = 0, max_ctx = 0, max_chunks = 0, last_pos = -1;
    float *d_pix = nullptr, *d_pout = nullptr, *d_vres = nullptr, *d_vpost32 = nullptr, *d_img = nullptr;
    float* d_pos = nullptr;  // the position table in the order of the patches, null while patch i takes row i
    __half *d_patches = nullptr, *d_vxn = nullptr, *d_vqkv = nullptr, *d_vattn = nullptr, *d_vmlp = nullptr;
    __half *d_vpost = nullptr, *d_shuf = nullptr;
    int *d_src = nullptr;
    float *d_res = nullptr, *d_delta = nullptr;
    __half *d_xn = nullptr, *d_qkv = nullptr, *d_q = nullptr, *d_attn = nullptr, *d_gu = nullptr, *d_act = nullptr;
    __half *d_kc = nullptr, *d_vc = nullptr;
    I3State *d_state = nullptr, *h_state = nullptr;
    float *d_x = nullptr, *d_dqkv = nullptr, *d_dattn = nullptr, *d_dact = nullptr;
    __half* d_dq = nullptr;
    float *d_logits = nullptr, *d_part = nullptr;
    int *d_tokens = nullptr;
    I3StepLayer* d_step_layers = nullptr;
    int step_blocks = 0;  // blocks of the persistent decode step, 0 when the device cannot hold it

    // Batch: caches [rows][layers][KVH][b_cap][64], and for each row a state, logits and tokens
    int b_rows = 0, b_cap = 0;
    bool b_graph = false;
    __half *d_bk = nullptr, *d_bv = nullptr;
    float *d_bqkv = nullptr, *d_bpart = nullptr, *d_blogits = nullptr;
    int* d_btokens = nullptr;
    I3State *d_bstate = nullptr, *h_bstate = nullptr;
    std::vector<void*> allocs;
    bool card_full = false;  // the last failed allocation asked for more than the card has left

    ~Engine() {
        if (ctx.stream) cudaStreamSynchronize(ctx.stream);
        tfcuda::graph_clear(ctx);
        bf12.destroy();
        for (void* p : allocs) cudaFree(p);
        if (h_state) cudaFreeHost(h_state);
        if (h_bstate) cudaFreeHost(h_bstate);
        tfcuda::free_tfw_raw(w);
        tfcuda::destroy_context(ctx);
    }

    template <class T>
    bool alloc(T*& p, size_t bytes) {
        void* raw = nullptr;
        if (const cudaError_t rc = cudaMalloc(&raw, std::max<size_t>(bytes, 256)); rc != cudaSuccess) {
            card_full = rc == cudaErrorMemoryAllocation;
            ctx.last_error = "cudaMalloc failed (" + std::to_string(bytes) + " bytes)";
            return false;
        }
        if (p) {
            auto slot = std::find(allocs.begin(), allocs.end(), static_cast<void*>(p));
            *slot = raw;
            cudaFree(p);
        } else {
            allocs.push_back(raw);
        }
        p = static_cast<T*>(raw);
        return true;
    }

    template <class T>
    void release(T*& p) {
        if (!p) return;
        allocs.erase(std::find(allocs.begin(), allocs.end(), static_cast<void*>(p)));
        cudaFree(p);
        p = nullptr;
    }

    const void* wp(uint64_t o) const { return w.at(o); }
    bool launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, void** args) {
        return tfcuda::launch_kernel(ctx, f, gx, gy, gz, bx, by, 1, 0, args);
    }
    // C[M, N] = alpha * A[M, K] @ W[N, K]^T + beta * C (FP16 inputs, FP32 accumulate)
    bool gemm(const void* A, int M, int K, uint64_t W, int N, void* C, bool c_f32, float alpha, float beta) {
        return tfcuda::lt_gemm_nt(ctx, M, N, K, CUDA_R_16F, A, CUDA_R_16F, wp(W), c_f32 ? CUDA_R_32F : CUDA_R_16F, C,
                                  alpha, beta);
    }

    bool bind_weights();
    bool bind_kernels();
    bool alloc_static(int max_ctx_req);
    bool ensure_vision(int tiles, int host_tiles);
    bool ensure_text(int T);
    void ensure_bf12();
    void ensure_q4();
    int effective_fmt(const DecMat& m, int quant) const;

    bool encode_images(const float* pix, int n_tiles, float* out_post, float* out_embeds, bool device_pixels = false);
    int tiles_at_once(int n_tiles) const;
    bool set_positions(const int* rows, int n);
    bool encode_tiles(const float* pixels, int n_tiles, int first, float* out_post);
    bool prefill(const int* ids, int T, int stop_layer, float* out_logits, float* out_hidden);
    bool emit_gemv(const DecMat& m, int quant, int variant, const float* x, uint64_t norm_off, float* y, int N);
    bool prepare_step();
    bool all_fp16(int quant) const;
    bool emit_persistent_step();
    bool emit_decode_step(int quant);
    bool emit_sample();
    bool sync(const char* what);
    bool put_state(const I3State& s);
    bool generate(int max_new, int quant, const I3State& init, bool use_graph, int* out, int* n_out);
    bool step_logits(int token, int quant, float* out_logits);

    template <class Attend>
    bool emit_layers(int T, int layers, void* qkv, bool qkv_f32, Attend attend);
    bool emit_rms(int T, uint64_t weight);
    size_t row_kv(int cap) const { return (size_t)cfg.layers * cfg.kv_heads * cap * 64; }
    void drop_batch_graph();
    bool batch_cache(int rows, int cap);
    int batch_begin(int rows, int positions);
    bool batch_row(int row);
    int batch_grow(int cap);
    bool emit_batch_step();
    bool emit_two(const DecMat& m, int variant, const float* x, uint64_t norm_off, float* y, int N);
    bool emit_batch_sample();
    int batch_generate(const int* max_new, const I3State& init, int* out, int stride, int* n_out);
};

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
    int Dv = c.vis_dim;
    v_patch_w = off("v.patch_w"); v_patch_b = off("v.patch_b"); v_pos = off("v.pos");
    vis.resize((size_t)c.vis_layers);
    for (int l = 0; l < c.vis_layers; ++l) {
        std::string p = "v." + std::to_string(l) + ".";
        VisLayer& L = vis[(size_t)l];
        L.ln1_w = off(p + "ln1_w"); L.ln1_b = off(p + "ln1_b"); L.qkv_w = off(p + "qkv_w"); L.qkv_b = off(p + "qkv_b");
        L.o_w = off(p + "o_w"); L.o_b = off(p + "o_b"); L.ln2_w = off(p + "ln2_w"); L.ln2_b = off(p + "ln2_b");
        L.fc1_w = off(p + "fc1_w"); L.fc1_b = off(p + "fc1_b"); L.fc2_w = off(p + "fc2_w"); L.fc2_b = off(p + "fc2_b");
    }
    v_post_w = off("v.post_w"); v_post_b = off("v.post_b");
    c_proj = off("c.proj_w");
    auto dec = [&](const std::string& n, int N, int K) {
        DecMat m; m.f16 = off(n); m.q8 = off(n + ".q8"); m.s8 = off(n + ".s8"); m.N = N; m.K = K; return m;
    };
    embed = dec("t.embed", c.vocab, c.dim);
    txt.resize((size_t)c.layers);
    for (int l = 0; l < c.layers; ++l) {
        std::string p = "t." + std::to_string(l) + ".";
        TextLayer& L = txt[(size_t)l];
        L.in_norm = off(p + "in_norm"); L.post_norm = off(p + "post_norm");
        L.qkv = dec(p + "qkv_w", c.qkv_rows(), c.dim);
        L.o = dec(p + "o_w", c.dim, c.dim);
        L.gu = dec(p + "gu_w", 2 * c.ffn, c.dim);
        L.down = dec(p + "down_w", c.dim, c.ffn);
    }
    t_norm = off("t.norm"); t_rope = off("t.rope");
    if (!missing.empty()) { g_last_error = "Manifest is missing tensor '" + missing + "'"; return false; }
    // Every tensor the kernels index must lie inside the uploaded file (sizes from the geometry).
    struct Need { uint64_t o; uint64_t n; };
    uint64_t D = (uint64_t)c.dim, V = (uint64_t)c.vocab, Fv = (uint64_t)c.vis_ffn, uDv = (uint64_t)Dv;
    std::vector<Need> needs = {
        {v_patch_w, uDv * c.kp() * 2}, {v_patch_b, uDv * 4}, {v_pos, (uint64_t)c.n_patch() * uDv * 4},
        {v_post_w, uDv * 4}, {v_post_b, uDv * 4}, {c_proj, D * uDv * c.scale * c.scale * 2},
        {embed.f16, V * D * 2}, {embed.q8, V * D}, {embed.s8, V * D / 16}, {t_norm, D * 4},
        {t_rope, (uint64_t)c.max_pos * 32 * 8},
    };
    for (const auto& L : vis) {
        for (uint64_t o : {L.ln1_w, L.ln1_b, L.o_b, L.ln2_w, L.ln2_b, L.fc2_b}) needs.push_back({o, uDv * 4});
        needs.push_back({L.qkv_w, 3 * uDv * uDv * 2}); needs.push_back({L.qkv_b, 3 * uDv * 4});
        needs.push_back({L.o_w, uDv * uDv * 2}); needs.push_back({L.fc1_w, Fv * uDv * 2});
        needs.push_back({L.fc1_b, Fv * 4}); needs.push_back({L.fc2_w, uDv * Fv * 2});
    }
    for (const auto& L : txt) {
        needs.push_back({L.in_norm, D * 4}); needs.push_back({L.post_norm, D * 4});
        for (const DecMat* m : {&L.qkv, &L.o, &L.gu, &L.down}) {
            uint64_t nk = (uint64_t)m->N * m->K;
            needs.push_back({m->f16, nk * 2}); needs.push_back({m->q8, nk}); needs.push_back({m->s8, nk / 16});
        }
    }
    for (const auto& n : needs) {
        if (!w.range_ok(n.o, n.n)) { g_last_error = "Tensor range outside the .tfw file"; return false; }
    }
    if (std::isfinite(c.rope_theta) && c.rope_theta > 0) {
        std::vector<float> table((size_t)c.max_pos * c.head_dim);
        if (cudaMemcpy(table.data(), w.at(t_rope), table.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            g_last_error = "Failed to verify the packed RoPE table";
            return false;
        }
        if (!canonical_rope(table.data(), c.max_pos, c.head_dim, c.rope_theta)) cfg.rope_theta = 0;
    }
    return true;
}

bool Engine::bind_kernels() {
    auto gv = [&](const char* n) { return tfcuda::get_kernel(ctx, mod_vit, n); };
    auto gi = [&](const char* n) { return tfcuda::get_kernel(ctx, mod_i3, n); };
    fn_patches = gv("vit_nchw_to_patches_f16");
    fn_embed_asm = gv("vit_embed_assemble_f32");
    fn_ln_f16 = gv("layernorm_f32_to_f16");
    fn_vit_fa = gv("vit_flash_attn2_hd64");
    fn_res_ln = gv("vit_res_bias_ln_nols_doln");
    fn_bias_gelu = gv("vit_bias_act_tanh");
    fn_shuffle = gi("i3_pixel_shuffle_f16");
    fn_f16_f32 = gi("i3_f16_to_f32");
    fn_rows = gi("i3_embed_rows");
    fn_rms = gi("i3_rmsnorm_f16");
    fn_fused_rms = gi("tf_core_fused_residual_rmsnorm_f16");
    fn_scatter = gi("tf_dec_qkv_rope_kv_scatter");
    fn_rope = gi("i3_rope_kv_prefill");
    fn_causal = gi("i3_flash_attn_causal_hd64");
    fn_swiglu = gi("i3_swiglu_f16");
    fn_dec_embed = gi("i3_dec_embed");
    fn_dec_rope = gi("i3_dec_rope_kv");
    fn_attn_split = gi("i3_dec_gqa_split");
    fn_attn_merge = gi("i3_dec_gqa_merge");
    fn_attn_merge_f16 = gi("i3_dec_gqa_merge_f16");
    fn_sample = gi("i3_sample");
    fn_step = gi("i3_step");
    fn_pack = gi("i3_pack_bf12");
    fn_pack_q4 = gi("i3_pack_q8_to_q4_g32");
    const char* names[4][3] = {{"i3_gemv_f16_ns", "i3_gemv_f16_add", "i3_gemv_f16_sw"},
                               {"i3_gemv_q8_ns", "i3_gemv_q8_add", "i3_gemv_q8_sw"},
                               {"i3_gemv_bf12_ns", "i3_gemv_bf12_add", "i3_gemv_bf12_sw"},
                               {"i3_gemv_q4_ns", "i3_gemv_q4_add", "i3_gemv_q4_sw"}};
    const char* names4[4][3] = {{"i3_gemv4_f16_ns", "i3_gemv4_f16_add", "i3_gemv4_f16_sw"},
                                {"i3_gemv4_q8_ns", "i3_gemv4_q8_add", "i3_gemv4_q8_sw"},
                                {"i3_gemv4_bf12_ns", "i3_gemv4_bf12_add", "i3_gemv4_bf12_sw"},
                                {"i3_gemv4_q4_ns", "i3_gemv4_q4_add", "i3_gemv4_q4_sw"}};
    for (int f = 0; f < 4; ++f) for (int v = 0; v < 3; ++v) { fn_gemv[f][v] = gi(names[f][v]); fn_gemv4[f][v] = gi(names4[f][v]); }
    const char* two[4] = {"i3_two_ns", "i3_two_add", "i3_two_sw", "i3_two_head"};
    for (int v = 0; v < 4; ++v) {
        if (!(fn_two[v] = gi(two[v]))) { g_last_error = "Missing CUDA kernel: " + ctx.last_error; return false; }
    }
    CUfunction all[] = {fn_patches, fn_embed_asm, fn_ln_f16, fn_vit_fa, fn_res_ln, fn_bias_gelu, fn_shuffle, fn_f16_f32,
                        fn_rows, fn_rms, fn_fused_rms, fn_scatter, fn_rope, fn_causal, fn_swiglu, fn_dec_embed, fn_dec_rope, fn_attn_split,
                        fn_attn_merge, fn_attn_merge_f16, fn_sample, fn_step, fn_pack, fn_pack_q4};
    for (CUfunction f : all) if (!f) { g_last_error = "Missing CUDA kernel: " + ctx.last_error; return false; }
    for (int f = 0; f < 4; ++f) for (int v = 0; v < 3; ++v) {
        if (!fn_gemv[f][v] || !fn_gemv4[f][v]) { g_last_error = "Missing CUDA GEMV kernel: " + ctx.last_error; return false; }
    }
    return true;
}

bool Engine::alloc_static(int max_ctx_req) {
    const Config& c = cfg;
    int cap = (max_ctx_req > 0) ? std::min(max_ctx_req, c.max_pos) : c.max_pos;
    cap = (cap + kAttnChunk - 1) / kAttnChunk * kAttnChunk;
    max_ctx = std::min(cap, c.max_pos);
    max_chunks = std::max(2, (max_ctx + kAttnChunk - 1) / kAttnChunk);
    size_t kv = (size_t)c.layers * c.kv_heads * max_ctx * 64 * 2;
    bool ok = alloc(d_kc, kv) && alloc(d_vc, kv) && alloc(d_state, sizeof(I3State)) &&
              alloc(d_x, (size_t)c.dim * 4) && alloc(d_dqkv, (size_t)c.qkv_rows() * 4) && alloc(d_dq, (size_t)c.dim * 2) &&
              alloc(d_dattn, (size_t)c.dim * 4) && alloc(d_dact, (size_t)c.ffn * 4) &&
              alloc(d_logits, (size_t)c.vocab * 4) && alloc(d_part, (size_t)c.heads * std::max(max_chunks, kStepUnits) * 66 * 4) &&
              alloc(d_tokens, (size_t)max_ctx * 4);
    if (!ok) { g_last_error = ctx.last_error; return false; }
    if (cudaMallocHost(reinterpret_cast<void**>(&h_state), sizeof(I3State)) != cudaSuccess) {
        h_state = nullptr;
        g_last_error = "cudaMallocHost failed";
        return false;
    }
    std::memset(h_state, 0, sizeof(I3State));
    cudaMemsetAsync(d_state, 0, sizeof(I3State), ctx.stream);
    return prepare_step();
}

// The persistent step needs one block on every SM at once. Where that cannot be had, or the geometry is
// another one, step_blocks stays 0 and the separate kernels decode.
bool Engine::prepare_step() {
    const Config& c = cfg;
    int cooperative = 0, per_sm = 0;
    if (c.heads != 3 * c.kv_heads || c.dim != c.heads * 64 || c.dim > kStepMaxK || c.ffn > kStepMaxK || c.ffn % 8 ||
        ctx.sm_count < c.kv_heads ||
        cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, ctx.device_id) != cudaSuccess || !cooperative ||
        cuOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, fn_step, 128, 0) != CUDA_SUCCESS || per_sm < 1) return true;
    std::vector<I3StepLayer> table;
    const size_t layer_kv = (size_t)c.kv_heads * max_ctx * 64;
    for (size_t l = 0; l < txt.size(); ++l) {
        const TextLayer& L = txt[l];
        table.push_back({wp(L.qkv.f16), wp(L.o.f16), wp(L.gu.f16), wp(L.down.f16), wp(L.in_norm), wp(L.post_norm),
                         d_kc + layer_kv * l, d_vc + layer_kv * l});
    }
    if (!alloc(d_step_layers, table.size() * sizeof(I3StepLayer)) ||
        tfcuda::upload(ctx, d_step_layers, table.data(), table.size() * sizeof(I3StepLayer)) != cudaSuccess) {
        g_last_error = "Failed to prepare the decode step";
        return false;
    }
    // A finished state makes the kernel return at once, so this only asks whether the device takes the grid.
    I3State finished{};
    finished.done = 1;
    if (!put_state(finished)) { g_last_error = "Failed to prepare the decode step"; return false; }
    step_blocks = ctx.sm_count;
    if (!emit_persistent_step() || cudaStreamSynchronize(ctx.stream) != cudaSuccess) step_blocks = 0;
    ctx.last_error.clear();
    return true;
}

// BF12 falls back to FP16 per matrix, and then has to give what FP16 gives.
bool Engine::all_fp16(int quant) const {
    bool all = effective_fmt(embed, quant) == 0;
    for (const TextLayer& L : txt)
        for (const DecMat* m : {&L.qkv, &L.o, &L.gu, &L.down}) all = all && effective_fmt(*m, quant) == 0;
    return all;
}

bool Engine::emit_persistent_step() {
    const Config& c = cfg;
    // Prefetching keeps two layers in L2 at a time. Consumer Ampere has 2 to 6 MB of it, the others far more.
    const size_t layer_bytes = ((size_t)c.qkv_rows() * c.dim + (size_t)c.dim * c.dim + (size_t)3 * c.ffn * c.dim) * 2;
    const bool prefetch = ctx.sm_arch != 86 && layer_bytes <= (size_t)8 << 20;
    I3StepParams p{wp(embed.f16), wp(t_norm), wp(t_rope), d_x, d_dqkv, d_part, d_dact, d_logits,
                   c.layers, c.dim, c.heads, c.kv_heads, c.ffn, c.vocab, max_ctx, prefetch, 0.125f * 1.4426950408889634f};
    void* a[] = {&d_state, &d_step_layers, &p};
    const CUresult status = cuLaunchCooperativeKernel(fn_step, (unsigned)step_blocks, 1, 1, 128, 1, 1, 0, ctx.stream, a);
    if (status == CUDA_SUCCESS) return true;
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    ctx.last_error = std::string("Decode step: ") + (message ? message : "unknown CUDA error");
    return false;
}

bool Engine::ensure_vision(int tiles, int host_tiles) {
    if (host_tiles > cap_host_tiles) {
        size_t bytes = (size_t)host_tiles * 3 * cfg.image_size * cfg.image_size * sizeof(float);
        if (!alloc(d_pix, bytes)) { g_last_error = ctx.last_error; return false; }
        cap_host_tiles = host_tiles;
    }
    if (tiles <= cap_tiles) return true;
    size_t M = (size_t)tiles * cfg.n_patch(), D = cfg.vis_dim, s2 = (size_t)cfg.scale * cfg.scale;
    bool ok = alloc(d_patches, M * cfg.kp() * 2) && alloc(d_pout, M * D * 4) && alloc(d_vres, M * D * 4) &&
              alloc(d_vxn, M * D * 2) && alloc(d_vqkv, M * 3 * D * 2) && alloc(d_vattn, M * D * 2) &&
              alloc(d_vmlp, M * cfg.vis_ffn * 2) && alloc(d_vpost, M * D * 2) && alloc(d_vpost32, M * D * 4) &&
              alloc(d_shuf, (size_t)tiles * cfg.img_seq() * D * s2 * 2);
    if (!ok) { g_last_error = ctx.last_error; return false; }
    cap_tiles = tiles;
    return true;
}

bool Engine::ensure_text(int T) {
    if (T <= cap_T) return true;
    drop_batch_graph();  // it holds the addresses of these buffers
    size_t D = cfg.dim;
    bool ok = alloc(d_src, (size_t)T * 4) && alloc(d_res, (size_t)T * D * 4) &&
              alloc(d_delta, (size_t)T * D * 4) && alloc(d_xn, (size_t)T * D * 2) &&
              alloc(d_qkv, (size_t)T * cfg.qkv_rows() * 2) && alloc(d_q, (size_t)T * D * 2) &&
              alloc(d_attn, (size_t)T * D * 2) && alloc(d_gu, (size_t)T * 2 * cfg.ffn * 2) &&
              alloc(d_act, (size_t)T * cfg.ffn * 2);
    if (!ok) { cap_T = 0; g_last_error = ctx.last_error; return false; }
    cap_T = T;
    return true;
}

// BF12 pool over every decode matrix (+ tied LM head); a matrix that cannot be packed (too many
// escapes, or TF_CUDA_DISABLE_BF12=1) keeps decoding in FP16. Built once, outside any capture.
void Engine::ensure_bf12() {
    if (bf12_tried) return;
    bf12_tried = true;
    std::vector<tfcuda::Bf12Spec> specs;
    std::vector<DecMat*> mats;
    for (auto& L : txt) for (DecMat* m : {&L.qkv, &L.o, &L.gu, &L.down}) mats.push_back(m);
    mats.push_back(&embed);
    for (DecMat* m : mats) specs.push_back(tfcuda::Bf12Spec{m->f16, m->N, m->K});
    if (!bf12.build(ctx, fn_pack, w, specs)) return;
    for (size_t i = 0; i < mats.size(); ++i) {
        mats[i]->bf12 = (i < bf12.mats.size() && bf12.mats[i].valid) ? (int)i : -1;
    }
}

void Engine::ensure_q4() {
    if (q4_tried) return;
    q4_tried = true;
    if (!tf_vlm_q4::enabled()) return;
    std::vector<DecMat*> mats;
    for (auto& L : txt) for (DecMat* m : {&L.qkv, &L.o, &L.gu, &L.down}) mats.push_back(m);
    if (tf_vlm_q4::includes_lm_head()) mats.push_back(&embed);
    std::vector<tf_vlm_q4::Matrix> list;
    for (DecMat* m : mats)
        if (m->q8 && m->s8) list.push_back({wp(m->q8), wp(m->s8), m->N, m->K, &m->d_q4, &m->d_s4});
    tf_vlm_q4::pack(ctx, fn_pack_q4, list, [&](uint8_t*& p, size_t bytes) { return alloc(p, bytes); });
}

int Engine::effective_fmt(const DecMat& m, int quant) const {
    if (quant == 2) return (m.bf12 >= 0) ? 2 : 0;
    if (quant == 1) return (m.d_q4 && m.d_s4) ? 3 : 1;
    return 0;
}

bool Engine::sync(const char* what) {
    cudaError_t ce = cudaStreamSynchronize(ctx.stream);
    if (ce != cudaSuccess) {
        g_last_error = std::string(what) + " failed: " + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool Engine::put_state(const I3State& s) {
    *h_state = s;
    return cudaMemcpyAsync(d_state, h_state, sizeof(I3State), cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess;
}

// ------------------------------------------------------------------------------------------
// Vision tower + connector
// ------------------------------------------------------------------------------------------
// The tiles do not see each other. With a large L2 as many go together as it can hold: what one step writes, the next
// one then reads from there. Without one everything goes through the memory of the card anyway, so all tiles go at once.
int Engine::tiles_at_once(int n_tiles) const {
    // FP16 output of the wide layer and of the narrow one, and the FP32 residual
    const size_t tile = (size_t)cfg.n_patch() * (2 * (size_t)cfg.vis_ffn + 6 * (size_t)cfg.vis_dim);
    const size_t fit = (size_t)ctx.l2_bytes / tile;
    return fit < 2 ? n_tiles : (int)std::min(fit, (size_t)n_tiles);
}

bool Engine::set_positions(const int* rows, int n) {
    if (n != cfg.n_patch()) { g_last_error = "One row of the position table is needed for each patch"; return false; }
    bool in_order = true;
    for (int i = 0; i < n; ++i) {
        if (rows[i] < 0 || rows[i] >= n) { g_last_error = "Row outside the position table"; return false; }
        in_order = in_order && rows[i] == i;
    }
    if (in_order) { release(d_pos); return true; }
    const size_t D = (size_t)cfg.vis_dim;
    if (!alloc(d_pos, (size_t)n * D * sizeof(float))) { g_last_error = ctx.last_error; return false; }
    const float* table = static_cast<const float*>(wp(v_pos));
    bool ok = true;
    for (int i = 0, run = 1; i < n && ok; i += run) {
        for (run = 1; i + run < n && rows[i + run] == rows[i] + run;) ++run;
        ok = cudaMemcpyAsync(d_pos + (size_t)i * D, table + (size_t)rows[i] * D, (size_t)run * D * sizeof(float),
                             cudaMemcpyDeviceToDevice, ctx.stream) == cudaSuccess;
    }
    if (!sync("Position table")) return false;
    if (!ok) g_last_error = "Copy of the position table failed";
    return ok;
}

bool Engine::encode_images(const float* pix, int n_tiles, float* out_post, float* out_embeds, bool device_pixels) {
    const Config& c = cfg;
    if (n_tiles <= 0 || n_tiles > 64) { g_last_error = "n_tiles must be in [1, 64]"; return false; }
    int rows = n_tiles * c.img_seq();
    if (rows > max_ctx) { g_last_error = "Image rows exceed the KV-cache capacity"; return false; }
    const int parts = (n_tiles + tiles_at_once(n_tiles) - 1) / tiles_at_once(n_tiles), most = (n_tiles + parts - 1) / parts;
    if (!ensure_vision(most, device_pixels ? 0 : n_tiles)) return false;
    if (rows > cap_img_rows) {
        if (!alloc(d_img, (size_t)rows * c.dim * 4)) { g_last_error = ctx.last_error; return false; }
        cap_img_rows = rows;
    }
    n_img_rows = 0;
    bool ok = true;
    const float* device_input = pix;
    if (!device_pixels) {
        ok = cudaMemcpyAsync(d_pix, pix, (size_t)n_tiles * 3 * c.image_size * c.image_size * sizeof(float),
                             cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess;
        device_input = d_pix;
    }
    // Parts of nearly the same size, so that at most two shapes are tuned.
    for (int p = 0, first = 0; p < parts && ok; ++p) {
        const int count = n_tiles / parts + (p < n_tiles % parts ? 1 : 0);
        ok = encode_tiles(device_input, count, first, out_post);
        first += count;
    }
    if (out_embeds) {
        ok = ok && cudaMemcpyAsync(out_embeds, d_img, (size_t)rows * c.dim * 4, cudaMemcpyDeviceToHost, ctx.stream) == cudaSuccess;
    }
    if (!sync("Vision") || !ok) {
        if (g_last_error.empty()) g_last_error = "Vision launch failed: " + ctx.last_error;
        return false;
    }
    tfcuda::flush_autotune_cache(ctx);
    n_img_rows = rows;
    return true;
}

// Tiles [first, first + n_tiles) of the pixels to their rows of d_img.
bool Engine::encode_tiles(const float* pixels, int n_tiles, int first, float* out_post) {
    const Config& c = cfg;
    const int rows = n_tiles * c.img_seq();
    int D = c.vis_dim, G = c.grid(), Np = c.n_patch(), M = n_tiles * Np, Kp = c.kp(), Fs = D * c.scale * c.scale;
    const float* device_input = pixels + (size_t)first * 3 * c.image_size * c.image_size;
    float* image_rows = d_img + (size_t)first * c.img_seq() * c.dim;
    bool ok = true;
    {
        PatchExtractParams pp{n_tiles, c.image_size, c.image_size, c.patch, G, G, Kp, Kp, c.image_size, c.image_size,
                              0.f, 0.f, 0.f, 1.f, 1.f, 1.f, 0};  // pixel_values arrive normalized
        void* a[] = {&device_input, &d_patches, &pp};
        ok = ok && launch(fn_patches, (unsigned)(Kp + 31) / 32, (unsigned)(M + 7) / 8, 1, 32, 8, a);
    }
    ok = ok && gemm(d_patches, M, Kp, v_patch_w, D, d_pout, true, 1.0f, 0.0f);
    {
        const void* pb = wp(v_patch_b);
        const void* pos = d_pos ? d_pos : wp(v_pos);
        EmbedAssembleParams ep{n_tiles, Np, Np, D, 0, 1, 0, 1};
        void* a[] = {&d_pout, &pb, &pb, &pb, &pos, &d_vres, &ep};
        ok = ok && launch(fn_embed_asm, (unsigned)(D + 63) / 64, (unsigned)(M + 3) / 4, 1, 64, 4, a);
        const void* lw = wp(vis[0].ln1_w);
        const void* lb = wp(vis[0].ln1_b);
        NormParams np{M, D, c.vis_eps};
        void* b[] = {&d_vres, &lw, &lb, &d_vxn, &np};
        ok = ok && launch(fn_ln_f16, (unsigned)M, 1, 1, D >= 768 ? 256 : 128, 1, b);
    }
    unsigned res_tpg = (D >= 1024) ? 256 : ((D >= 512) ? 128 : 64);
    auto res_ln = [&](uint64_t bias, uint64_t lw_o, uint64_t lb_o, __half* out) {
        const void* b = wp(bias);
        const void* lw = wp(lw_o);
        const void* lb = wp(lb_o);
        ResLnParams rp{M, D, c.vis_eps};
        void* a[] = {&d_vres, &d_vattn, &b, &b, &lw, &lb, &out, &rp};
        return launch(fn_res_ln, (unsigned)M, 1, 1, res_tpg, 1, a);
    };
    for (int l = 0; l < c.vis_layers && ok; ++l) {
        const VisLayer& L = vis[(size_t)l];
        ok = ok && gemm(d_vxn, M, D, L.qkv_w, 3 * D, d_vqkv, false, 1.0f, 0.0f);
        {
            const void* qb = wp(L.qkv_b);
            ViTAttnParams ap{n_tiles, Np, c.vis_heads, 64, 0.125f, 0};
            void* a[] = {&d_vqkv, &qb, &d_vattn, &ap};
            ok = ok && launch(fn_vit_fa, (unsigned)(Np + 63) / 64, (unsigned)c.vis_heads, (unsigned)n_tiles, 128, 1, a);
        }
        ok = ok && gemm(d_vattn, M, D, L.o_w, D, d_vres, true, 1.0f, 1.0f);
        ok = ok && res_ln(L.o_b, L.ln2_w, L.ln2_b, d_vxn);
        ok = ok && gemm(d_vxn, M, D, L.fc1_w, c.vis_ffn, d_vmlp, false, 1.0f, 0.0f);
        {
            const void* fb = wp(L.fc1_b);
            BiasActParams bp{M, c.vis_ffn};
            void* a[] = {&d_vmlp, &fb, &bp};
            ok = ok && launch(fn_bias_gelu, (unsigned)(c.vis_ffn / 4 + 63) / 64, (unsigned)(M + 3) / 4, 1, 64, 4, a);
        }
        ok = ok && gemm(d_vmlp, M, c.vis_ffn, L.fc2_w, D, d_vres, true, 1.0f, 1.0f);
        bool last = (l + 1 == c.vis_layers);
        ok = ok && res_ln(L.fc2_b, last ? v_post_w : vis[(size_t)l + 1].ln1_w, last ? v_post_b : vis[(size_t)l + 1].ln1_b,
                          last ? d_vpost : d_vxn);
    }
    {
        I3ShuffleParams sp{n_tiles, G, c.scale, D};
        void* a[] = {&d_vpost, &d_shuf, &sp};
        ok = ok && launch(fn_shuffle, (unsigned)(Fs / 4 + 63) / 64, (unsigned)(rows + 3) / 4, 1, 64, 4, a);
    }
    ok = ok && gemm(d_shuf, rows, Fs, c_proj, c.dim, image_rows, true, 1.0f, 0.0f);
    if (out_post) {
        int n = M * D;
        void* a[] = {&d_vpost, &d_vpost32, &n};
        ok = ok && launch(fn_f16_f32, (unsigned)(n + 255) / 256, 1, 1, 256, 1, a);
        ok = ok && cudaMemcpyAsync(out_post + (size_t)first * Np * D, d_vpost32, (size_t)n * 4, cudaMemcpyDeviceToHost, ctx.stream) == cudaSuccess;
    }
    return ok;
}

// ------------------------------------------------------------------------------------------
// Prefill: positions [0, T); leaves last-row logits in d_logits and the KV cache filled
// ------------------------------------------------------------------------------------------
bool Engine::emit_rms(int T, uint64_t weight) {
    const void* wv = wp(weight);
    I3NormParams np{T, cfg.dim, cfg.rms_eps};
    void* a[] = {&d_res, &wv, &d_xn, &np};
    return launch(fn_rms, (unsigned)T, 1, 1, 128, 1, a);
}

// The first `layers` decoder layers for T rows of d_res. attend(l) reads qkv and writes d_attn [T, dim].
template <class Attend>
bool Engine::emit_layers(int T, int layers, void* qkv, bool qkv_f32, Attend attend) {
    const Config& c = cfg;
    const int D = c.dim;
    auto residual_rms = [&](uint64_t wo) {
        tfcuda::FusedNormParams params{T, D, c.rms_eps, 0};
        return tfcuda::launch_fused_residual_norm(fn_fused_rms, d_delta, d_res,
            static_cast<const float*>(wp(wo)), nullptr, d_res, d_xn, params, 128, ctx.stream, ctx.last_error);
    };
    bool ok = layers <= 0 || emit_rms(T, txt[0].in_norm);
    for (int l = 0; l < layers && ok; ++l) {
        const TextLayer& L = txt[(size_t)l];
        ok = gemm(d_xn, T, D, L.qkv.f16, c.qkv_rows(), qkv, qkv_f32, 1.0f, 0.0f) && attend(l) &&
             gemm(d_attn, T, D, L.o.f16, D, d_delta, true, 1.0f, 0.0f) && residual_rms(L.post_norm) &&
             gemm(d_xn, T, D, L.gu.f16, 2 * c.ffn, d_gu, false, 1.0f, 0.0f);
        I3ActParams ap{T, c.ffn, kSwigluScale};
        void* a[] = {&d_gu, &d_act, &ap};
        ok = ok && launch(fn_swiglu, (unsigned)(c.ffn / 4 + 63) / 64, (unsigned)(T + 3) / 4, 1, 64, 4, a);
        if (l + 1 == layers) {
            ok = ok && gemm(d_act, T, c.ffn, L.down.f16, D, d_res, true, 1.0f / kSwigluScale, 1.0f);
        } else {
            ok = ok && gemm(d_act, T, c.ffn, L.down.f16, D, d_delta, true, 1.0f / kSwigluScale, 0.0f) &&
                 residual_rms(txt[(size_t)l + 1].in_norm);
        }
    }
    return ok;
}

bool Engine::prefill(const int* ids, int T, int stop_layer, float* out_logits, float* out_hidden) {
    const Config& c = cfg;
    if (T <= 0 || T > max_ctx) { g_last_error = "Prompt length must be in [1, max_ctx]"; return false; }
    std::vector<int> src((size_t)T);
    int img = 0;
    for (int t = 0; t < T; ++t) {
        int id = ids[t];
        if (id < 0 || id >= c.vocab) { g_last_error = "Token id out of range"; return false; }
        if (id == c.image_token_id) {
            if (img >= n_img_rows) { g_last_error = "More <image> tokens than encoded image rows"; return false; }
            src[(size_t)t] = -1 - img++;
        } else {
            src[(size_t)t] = id;
        }
    }
    if (img != n_img_rows) { g_last_error = "Encoded image rows were not all consumed by <image> tokens"; return false; }
    if (!ensure_text(T)) return false;
    last_pos = -1;
    int D = c.dim, H = c.heads, KVH = c.kv_heads;
    int NL = (stop_layer >= 0 && stop_layer < c.layers) ? stop_layer : c.layers;
    size_t layer_kv = (size_t)KVH * max_ctx * 64;
    bool ok = cudaMemcpyAsync(d_src, src.data(), (size_t)T * 4, cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess;
    {
        const void* emb = wp(embed.f16);
        const float* imgp = d_img;
        I3RowsParams rp{T, D, n_img_rows, c.vocab};
        void* a[] = {&d_src, &emb, &imgp, &d_res, &rp};
        ok = ok && launch(fn_rows, (unsigned)(D / 4 + 63) / 64, (unsigned)(T + 3) / 4, 1, 64, 4, a);
    }
    const bool scatter = std::isfinite(c.rope_theta) && c.rope_theta > 0;
    const void* rope = wp(t_rope);
    ok = ok && emit_layers(T, NL, d_qkv, false, [&](int l) {
        __half* kc = d_kc + layer_kv * l;
        __half* vc = d_vc + layer_kv * l;
        bool sent;
        if (scatter) {
            tfcuda::QkvRopeParams params{1, T, H, KVH, 64, 64, max_ctx, 0, 0, std::log2(c.rope_theta)};
            sent = tfcuda::launch_qkv_rope_scatter(fn_scatter, d_qkv, d_q, kc, vc, params, ctx.stream, ctx.last_error);
        } else {
            I3RopeParams rp{T, 0, H, KVH, max_ctx, 0};
            void* a[] = {&d_qkv, &rope, &d_q, &kc, &vc, &rp};
            sent = launch(fn_rope, (unsigned)(H + 2 * KVH), (unsigned)T, 1, 32, 1, a);
        }
        I3CausalParams ap{T, 0, H, KVH, max_ctx, 0.125f, scatter};
        void* b[] = {&d_q, &kc, &vc, &d_attn, &ap};
        return sent && launch(fn_causal, (unsigned)(T + 63) / 64, (unsigned)H, 1, 128, 1, b);
    });
    I3State s{};
    s.rms_eps = c.rms_eps;
    s.max_pos = max_ctx;
    s.pos = T - 1;
    ok = ok && put_state(s);
    if (NL == c.layers) ok = ok && emit_gemv(embed, 0, 0, d_res + (size_t)(T - 1) * D, t_norm, d_logits, c.vocab);
    if (out_logits && NL == c.layers) {
        ok = ok && cudaMemcpyAsync(out_logits, d_logits, (size_t)c.vocab * 4, cudaMemcpyDeviceToHost, ctx.stream) == cudaSuccess;
    }
    if (out_hidden) {
        ok = ok && cudaMemcpyAsync(out_hidden, d_res, (size_t)T * D * 4, cudaMemcpyDeviceToHost, ctx.stream) == cudaSuccess;
    }
    if (!sync("Prefill") || !ok) {
        if (g_last_error.empty()) g_last_error = "Prefill launch failed: " + ctx.last_error;
        return false;
    }
    tfcuda::flush_autotune_cache(ctx);
    last_pos = NL == c.layers ? T - 1 : -1;
    return true;
}

// ------------------------------------------------------------------------------------------
// Decode (every kernel reads pos / token / done from d_state: graph-capturable)
// ------------------------------------------------------------------------------------------
bool Engine::emit_gemv(const DecMat& m, int quant, int variant, const float* x, uint64_t norm_off, float* y, int N) {
    int fmt = effective_fmt(m, quant);
    I3GemvParams gp{N, m.K, 0, 0};
    const void *w0, *w1, *ep, *ec, *ev;
    if (fmt == 2) {
        const tfcuda::Bf12Mat& bm = bf12.mats[(size_t)m.bf12];
        gp.n_esc = bm.n_esc;
        w0 = bf12.d_hi8 + bm.hi8_off; w1 = bf12.d_lo4 + bm.lo4_off;
        ep = bf12.d_esc_ptr + bm.esc_ptr_off; ec = bf12.d_esc_col + bm.esc_col_off; ev = bf12.d_esc_val + bm.esc_val_off;
    } else if (fmt == 3) {
        w0 = m.d_q4;
        w1 = m.d_s4;
        ep = ec = ev = wp(0);
    } else {
        w0 = wp(fmt == 1 ? m.q8 : m.f16);
        w1 = wp(fmt == 1 ? m.s8 : m.f16);
        ep = ec = ev = wp(0);
    }
    const void* nw = wp(norm_off);
    void* a[] = {&d_state, &x, &nw, &w0, &w1, &ep, &ec, &ev, &y, &gp};
    if (N <= 2048) {
        return launch(fn_gemv4[fmt][variant], (unsigned)(N + 3) / 4, 1, 1, 128, 1, a);
    }
    return launch(fn_gemv[fmt][variant], (unsigned)(N + 15) / 16, 1, 1, 128, 1, a);
}

// tf_dec_gqa_decode_impl<64>: one pair of 64-row half tiles plus FP32 Q and scores per group.
static unsigned attention_shared(int group) {
    return 64 * (72 + 64) * sizeof(__half) + group * (64 + 64) * sizeof(float);
}

bool Engine::emit_decode_step(int quant) {
    const Config& c = cfg;
    if (step_blocks && all_fp16(quant)) return emit_persistent_step();
    int D = c.dim, H = c.heads, KVH = c.kv_heads;
    size_t layer_kv = (size_t)KVH * max_ctx * 64;
    const void* emb = wp(embed.f16);
    void* a0[] = {&d_state, &emb, &d_x, &D};
    bool ok = launch(fn_dec_embed, (unsigned)(D + 127) / 128, 1, 1, 128, 1, a0);
    const void* rope = wp(t_rope);
    I3DecRopeParams rp{H, KVH, max_ctx, 0};
    I3DecAttnParams ap{H, KVH, max_ctx, max_chunks, 0.125f, 0};
    const int group = H / KVH;
    const unsigned shared = attention_shared(group);
    for (int l = 0; l < c.layers && ok; ++l) {
        const TextLayer& L = txt[(size_t)l];
        __half* kc = d_kc + layer_kv * l;
        __half* vc = d_vc + layer_kv * l;
        ok = ok && emit_gemv(L.qkv, quant, 0, d_x, L.in_norm, d_dqkv, c.qkv_rows());
        void* a1[] = {&d_state, &d_dqkv, &rope, &d_dq, &kc, &vc, &rp};
        ok = ok && launch(fn_dec_rope, (unsigned)(H + 2 * KVH), 1, 1, 32, 1, a1);
        void* a2[] = {&d_state, &d_dq, &kc, &vc, &d_part, &ap};

        ok = ok && tfcuda::launch_kernel(ctx, fn_attn_split, max_chunks, KVH, 1, 32 * group, 1, 1, shared, a2);
        void* a3[] = {&d_state, &d_part, &d_dattn, &ap};
        ok = ok && launch(fn_attn_merge, (unsigned)H, 1, 1, 64, 1, a3);
        ok = ok && emit_gemv(L.o, quant, 1, d_dattn, 0, d_x, D);
        ok = ok && emit_gemv(L.gu, quant, 2, d_x, L.post_norm, d_dact, c.ffn);
        ok = ok && emit_gemv(L.down, quant, 1, d_dact, 0, d_x, D);
    }
    return ok && emit_gemv(embed, quant, 0, d_x, t_norm, d_logits, c.vocab);
}

bool Engine::emit_sample() {
    I3SampleParams sp{cfg.vocab, max_ctx};
    void* a[] = {&d_state, &d_logits, &d_tokens, &sp};
    return launch(fn_sample, 1, 1, 1, 1024, 1, a);
}

// Continues from the cache (last fed position last_pos; its logits in d_logits): samples, then
// decodes until EOS / max_new / cache end. One host sync per kGraphSteps tokens.
bool Engine::generate(int max_new, int quant, const I3State& init, bool use_graph, int* out, int* n_out) {
    if (last_pos < 0) { g_last_error = "generate() needs a prefill first"; return false; }
    if (max_new <= 0) { *n_out = 0; return true; }
    if (last_pos + max_new > max_ctx) { g_last_error = "Prompt + max_new_tokens exceeds the KV-cache capacity"; return false; }
    if (quant == 2) ensure_bf12();
    if (quant == 1) ensure_q4();
    I3State s = init;
    s.pos = last_pos; s.step = 0; s.max_steps = max_new; s.done = 0; s.max_pos = max_ctx; s.rms_eps = cfg.rms_eps;
    bool ok = put_state(s) && emit_sample();
    const uint64_t gkey = 0x13F3D00000000000ULL | ((uint64_t)quant << 8) | (uint64_t)kGraphSteps;
    if (ok && use_graph && !tfcuda::graph_has(ctx, gkey)) {
        tfcuda::GraphCaptureGuard cap(ctx);  // never leaves ctx.stream stuck in capture
        if (cap.begin()) {
            bool cap_ok = true;
            for (int i = 0; i < kGraphSteps && cap_ok; ++i) cap_ok = emit_decode_step(quant) && emit_sample();
            if (cap_ok) cap.end(gkey);
        }
    }
    int emitted = 1;
    bool done = false;
    while (ok && !done && emitted < max_new) {
        if (use_graph && tfcuda::graph_has(ctx, gkey)) {
            ok = tfcuda::graph_launch(ctx, gkey);
            emitted += kGraphSteps;
        } else {
            int n = std::min(kGraphSteps, max_new - emitted);
            for (int i = 0; i < n && ok; ++i) ok = emit_decode_step(quant) && emit_sample();
            emitted += n;
        }
        ok = ok && cudaMemcpyAsync(h_state, d_state, sizeof(I3State), cudaMemcpyDeviceToHost, ctx.stream) == cudaSuccess;
        ok = ok && sync("Decode");
        done = h_state->done != 0;
    }
    ok = ok && cudaMemcpyAsync(h_state, d_state, sizeof(I3State), cudaMemcpyDeviceToHost, ctx.stream) == cudaSuccess;
    if (!sync("Decode") || !ok) {
        if (g_last_error.empty()) g_last_error = "Decode launch failed: " + ctx.last_error;
        last_pos = -1;
        return false;
    }
    int n = std::min(h_state->step, max_new);
    if (n > 0 && (cudaMemcpy(out, d_tokens, (size_t)n * 4, cudaMemcpyDeviceToHost) != cudaSuccess)) {
        g_last_error = "Token readback failed";
        return false;
    }
    *n_out = n;
    // A regular stop leaves the last sampled token pending. A no-token stop
    // leaves pos on the token that produced the invalid distribution.
    last_pos = h_state->pos - (h_state->done == kDoneNoToken ? 0 : 1);
    return true;
}

// Teacher-forced single step: feeds `token` at last_pos + 1 and returns its logits.
bool Engine::step_logits(int token, int quant, float* out_logits) {
    if (last_pos < 0) { g_last_error = "step() needs a prefill first"; return false; }
    if (token < 0 || token >= cfg.vocab) { g_last_error = "Token id out of range"; return false; }
    if (last_pos + 1 >= max_ctx) { g_last_error = "KV cache is full"; return false; }
    if (quant == 2) ensure_bf12();
    if (quant == 1) ensure_q4();
    I3State s{};
    s.pos = last_pos + 1; s.cur_tok = token; s.max_pos = max_ctx; s.rms_eps = cfg.rms_eps;
    bool ok = put_state(s) && emit_decode_step(quant);
    ok = ok && cudaMemcpyAsync(out_logits, d_logits, (size_t)cfg.vocab * 4, cudaMemcpyDeviceToHost, ctx.stream) == cudaSuccess;
    if (!sync("Decode step") || !ok) {
        if (g_last_error.empty()) g_last_error = "Decode step launch failed: " + ctx.last_error;
        return false;
    }
    last_pos += 1;
    return true;
}

// ------------------------------------------------------------------------------------------
// Greedy decode of a batch. batch_begin(), then prefill() and batch_row() for each prompt, then batch_generate().
// ------------------------------------------------------------------------------------------
void Engine::drop_batch_graph() {
    if (b_graph) tfcuda::graph_clear(ctx);
    b_graph = false;
}

bool Engine::batch_cache(int rows, int cap) {
    const size_t bytes = (size_t)rows * row_kv(cap) * sizeof(__half);
    const int chunks = std::max(2, (cap + kAttnChunk - 1) / kAttnChunk);
    return alloc(d_bk, bytes) && alloc(d_bv, bytes) && alloc(d_bpart, (size_t)rows * cfg.heads * chunks * 66 * 4);
}

// Room for `rows` prompts of up to `positions` tokens each, new ones included. batch_generate() adds more.
int Engine::batch_begin(int rows, int positions) {
    if (rows < 1 || rows > kMaxRows || positions < 1 || positions > max_ctx) {
        g_last_error = "Invalid batch size or length";
        return -1;
    }
    const int cap = std::min(max_ctx, (positions + kAttnChunk - 1) / kAttnChunk * kAttnChunk);
    if (!h_bstate && cudaMallocHost(reinterpret_cast<void**>(&h_bstate), kMaxRows * sizeof(I3State)) != cudaSuccess) {
        h_bstate = nullptr;
        g_last_error = "cudaMallocHost failed";
        return -1;
    }
    if (rows != b_rows || cap != b_cap) {
        drop_batch_graph();
        b_rows = b_cap = 0;
        release(d_bk);
        release(d_bv);
        const bool ok = batch_cache(rows, cap) && alloc(d_bstate, rows * sizeof(I3State)) &&
                        alloc(d_bqkv, (size_t)rows * cfg.qkv_rows() * 4) && alloc(d_blogits, (size_t)rows * cfg.vocab * 4) &&
                        alloc(d_btokens, (size_t)rows * max_ctx * 4);
        if (!ok) {
            release(d_bk);
            release(d_bv);
            g_last_error = ctx.last_error;
            return card_full ? kNoMemory : -1;
        }
        b_rows = rows;
        b_cap = cap;
    }
    for (int r = 0; r < kMaxRows; ++r) h_bstate[r].pos = -1;
    return 0;
}

// Takes over the cache and the scores that prefill() left.
bool Engine::batch_row(int row) {
    if (row < 0 || row >= b_rows || last_pos < 0 || last_pos >= b_cap) {
        g_last_error = "batch_row() needs a prefill that fits into the batch";
        return false;
    }
    const size_t line = 64 * sizeof(__half), lines = (size_t)cfg.layers * cfg.kv_heads;
    const size_t to = (size_t)row * row_kv(b_cap);
    auto copy = [&](__half* dst, const __half* src) {
        return cudaMemcpy2DAsync(dst + to, b_cap * line, src, max_ctx * line, (size_t)(last_pos + 1) * line, lines,
                                 cudaMemcpyDeviceToDevice, ctx.stream) == cudaSuccess;
    };
    const bool ok = copy(d_bk, d_kc) && copy(d_bv, d_vc) &&
                    cudaMemcpyAsync(d_blogits + (size_t)row * cfg.vocab, d_logits, (size_t)cfg.vocab * 4,
                                    cudaMemcpyDeviceToDevice, ctx.stream) == cudaSuccess;
    if (!sync("Batch row") || !ok) {
        if (g_last_error.empty()) g_last_error = "Batch row copy failed";
        return false;
    }
    h_bstate[row].pos = last_pos;
    return true;
}

// Moves the caches into longer ones. The old ones stay until the copy is done. 0, kNoMemory or -1 as batch_generate().
int Engine::batch_grow(int cap) {
    drop_batch_graph();
    __half *k = d_bk, *v = d_bv;
    const int before = b_cap;
    const size_t line = 64 * sizeof(__half), lines = (size_t)b_rows * cfg.layers * cfg.kv_heads;
    d_bk = d_bv = nullptr;
    const bool room = batch_cache(b_rows, cap);
    bool ok = room;
    if (!room) g_last_error = ctx.last_error;
    for (int i = 0; i < 2 && ok; ++i) {
        ok = cudaMemcpy2DAsync(i ? d_bv : d_bk, cap * line, i ? v : k, before * line, before * line, lines,
                               cudaMemcpyDeviceToDevice, ctx.stream) == cudaSuccess;
        if (!ok) g_last_error = "Batch cache copy failed";
    }
    const bool whole = sync("Batch cache");
    ok = whole && ok;
    release(k);
    release(v);
    b_cap = cap;
    if (ok) return 0;
    release(d_bk);
    release(d_bv);
    b_rows = b_cap = 0;
    return !room && whole && card_full ? kNoMemory : -1;
}

bool Engine::emit_two(const DecMat& m, int variant, const float* x, uint64_t norm_off, float* y, int N) {
    const unsigned per_block = variant == 3 ? 16 : 4;
    const void *w = wp(m.f16), *nw = wp(norm_off);
    I3TwoParams p{N, m.K, cfg.rms_eps};
    void* a[] = {&x, &nw, &w, &y, &p};
    return launch(fn_two[variant], ((unsigned)N + per_block - 1) / per_block, 1, 1, 128, 1, a);
}

bool Engine::emit_batch_step() {
    const Config& c = cfg;
    const int D = c.dim, H = c.heads, KVH = c.kv_heads, group = H / KVH;
    const unsigned rows = (unsigned)b_rows;
    const int chunks = std::max(2, (b_cap + kAttnChunk - 1) / kAttnChunk);
    const size_t layer_kv = (size_t)KVH * b_cap * 64;
    const void *emb = wp(embed.f16), *rope = wp(t_rope);
    I3DecRopeParams rp{H, KVH, b_cap, (long long)row_kv(b_cap)};
    I3DecAttnParams ap{H, KVH, b_cap, chunks, 0.125f, (long long)row_kv(b_cap)};
    void* a0[] = {&d_bstate, &emb, &d_res, const_cast<int*>(&D)};
    bool ok = launch(fn_dec_embed, (unsigned)(D + 127) / 128, rows, 1, 128, 1, a0);
    const bool two = b_rows == 2;  // more rows gain nothing over the library
    auto attend = [&](int l) {
        __half* kc = d_bk + layer_kv * l;
        __half* vc = d_bv + layer_kv * l;
        void* a1[] = {&d_bstate, &d_bqkv, &rope, &d_q, &kc, &vc, &rp};
        void* a2[] = {&d_bstate, &d_q, &kc, &vc, &d_bpart, &ap};
        void* a3[] = {&d_bstate, &d_bpart, two ? (void*)&d_delta : (void*)&d_attn, &ap};
        return launch(fn_dec_rope, (unsigned)(H + 2 * KVH), rows, 1, 32, 1, a1) &&
               tfcuda::launch_kernel(ctx, fn_attn_split, chunks, KVH, rows, 32 * group, 1, 1, attention_shared(group), a2) &&
               launch(two ? fn_attn_merge : fn_attn_merge_f16, (unsigned)H, rows, 1, 64, 1, a3);
    };
    if (two) {
        float* act = reinterpret_cast<float*>(d_gu);  // [rows, 2 * ffn] FP16 holds [rows, ffn] FP32
        for (int l = 0; l < c.layers && ok; ++l) {
            const TextLayer& L = txt[(size_t)l];
            ok = emit_two(L.qkv, 0, d_res, L.in_norm, d_bqkv, c.qkv_rows()) && attend(l) &&
                 emit_two(L.o, 1, d_delta, 0, d_res, D) && emit_two(L.gu, 2, d_res, L.post_norm, act, c.ffn) &&
                 emit_two(L.down, 1, act, 0, d_res, D);
        }
        return ok && emit_two(embed, 3, d_res, t_norm, d_blogits, c.vocab);
    }
    ok = ok && emit_layers(b_rows, c.layers, d_bqkv, true, attend);
    return ok && emit_rms(b_rows, t_norm) && gemm(d_xn, b_rows, D, embed.f16, c.vocab, d_blogits, true, 1.0f, 0.0f);
}

bool Engine::emit_batch_sample() {
    I3SampleParams sp{cfg.vocab, max_ctx};
    void* a[] = {&d_bstate, &d_blogits, &d_btokens, &sp};
    return launch(fn_sample, (unsigned)b_rows, 1, 1, 1024, 1, a);
}

// Greedy tokens of every row until its end token, max_new[row] or the end of the context: out[row * stride], n_out[row].
int Engine::batch_generate(const int* max_new, const I3State& init, int* out, int stride, int* n_out) {
    if (b_rows < 1) { g_last_error = "batch_generate() needs a batch"; return -1; }
    for (int r = 0; r < b_rows; ++r) {
        const int pos = h_bstate[r].pos;
        if (pos < 0 || max_new[r] < 1 || max_new[r] > stride || pos + max_new[r] > max_ctx) {
            g_last_error = "A row of the batch has no prefill, or asks for more tokens than the context holds";
            return -1;
        }
        h_bstate[r] = init;
        h_bstate[r].pos = pos;
        h_bstate[r].max_steps = max_new[r];
        h_bstate[r].max_pos = max_ctx;
        h_bstate[r].rms_eps = cfg.rms_eps;
    }
    last_pos = -1;
    const size_t bytes = (size_t)b_rows * sizeof(I3State);
    const uint64_t key = 0x13F3B00000000000ULL | (uint64_t)kGraphSteps;
    bool ok = ensure_text(b_rows) &&
              cudaMemcpyAsync(d_bstate, h_bstate, bytes, cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess &&
              emit_batch_sample();
    // Steps until the last row has all of its tokens, and the places that the next steps fill in the caches.
    // `next` is the place that a row writes in its next step. A row that is done writes no more.
    // `most_places` is what the caches hold when every row has written all of its tokens.
    int left = 0, places = 0, most_places = 0;
    auto count = [&](int next, int more) {
        left = std::max(left, more);
        places = std::max(places, next + std::min(kGraphSteps, more));
    };
    for (int r = 0; r < b_rows; ++r) {
        count(h_bstate[r].pos + 1, max_new[r] - 1);
        most_places = std::max(most_places, h_bstate[r].pos + max_new[r]);
    }
    most_places = (most_places + kAttnChunk - 1) / kAttnChunk * kAttnChunk;
    auto read = [&] {
        ok = ok && cudaMemcpyAsync(h_bstate, d_bstate, bytes, cudaMemcpyDeviceToHost, ctx.stream) == cudaSuccess;
        ok = sync("Batch decode") && ok;
        return ok;
    };
    if (!left) read();
    bool tuned = b_graph;
    while (ok && left) {
        const int steps = std::min(kGraphSteps, left);
        if (places > b_cap && b_cap < max_ctx) {
            if (!sync("Batch decode")) return -1;
            if (const int rc = batch_grow(std::min({max_ctx, 2 * b_cap, most_places}))) return rc;
        }
        // The first steps of a batch size choose the matrix products, which a capture cannot do.
        if (!b_graph && tuned && steps == kGraphSteps) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                bool whole = true;
                for (int i = 0; i < kGraphSteps && whole; ++i) whole = emit_batch_step() && emit_batch_sample();
                if (whole) b_graph = cap.end(key);
            }
        }
        if (b_graph && steps == kGraphSteps) {
            ok = tfcuda::graph_launch(ctx, key);
        } else {
            for (int i = 0; i < steps && ok; ++i) ok = emit_batch_step() && emit_batch_sample();
            tuned = true;
        }
        if (!read()) break;
        left = places = 0;
        for (int r = 0; r < b_rows; ++r) {
            if (!h_bstate[r].done) count(h_bstate[r].pos, max_new[r] - h_bstate[r].step);
        }
    }
    int most = 0;
    for (int r = 0; r < b_rows && ok; ++r) {
        n_out[r] = std::min(h_bstate[r].step, max_new[r]);
        most = std::max(most, n_out[r]);
    }
    if (ok && most) {
        ok = cudaMemcpy2D(out, (size_t)stride * 4, d_btokens, (size_t)max_ctx * 4, (size_t)most * 4, (size_t)b_rows,
                          cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    if (!ok) {
        cudaStreamSynchronize(ctx.stream);  // the states may still be on their way
        if (g_last_error.empty()) g_last_error = "Batch decode failed: " + ctx.last_error;
        return -1;
    }
    tfcuda::flush_autotune_cache(ctx);
    return 0;
}

} // namespace

// ==========================================================================================
// C ABI
// ==========================================================================================
extern "C" {

const char* tf_idefics3_vlm_last_error() { return g_last_error.c_str(); }

void tf_idefics3_vlm_destroy(void* handle) { delete static_cast<Engine*>(handle); }

void* tf_idefics3_vlm_create(const char* vit_cuh, const char* engine_cuh, const char* tfw_path, int max_ctx) {
    g_last_error.clear();
    if (!tfw_path || !tfw_path[0]) { g_last_error = "Invalid .tfw path"; return nullptr; }
    std::string p_vit = (vit_cuh && vit_cuh[0]) ? std::string(vit_cuh) : tfcuda::resolve_shader_path("tf_vit_cuda.cuh", "vit");
    std::string p_i3 = (engine_cuh && engine_cuh[0]) ? std::string(engine_cuh)
                                                      : tfcuda::resolve_shader_path("tf_idefics3_vlm_cuda.cuh", "idefics3_vlm");
    std::string src_vit = p_vit.empty() ? "" : tfcuda::read_text_file_str(p_vit);
    std::string src_i3 = p_i3.empty() ? "" : tfcuda::read_text_file_str(p_i3);
    // Put the shared decoder source into the NVRTC cache key. Its relative include
    // also keeps the core common header in the module cache dependencies.
    const std::string shared_decoder = tfcuda::read_text_file_str(
        tfcuda::resolve_shader_path("tf_transformer_dec_cuda.cuh", "idefics3_vlm"));
    const std::string include = "#include \"tf_transformer_dec_cuda.cuh\"";
    size_t decoder_include = src_i3.find(include);
    if (decoder_include != std::string::npos && !shared_decoder.empty())
        src_i3.replace(decoder_include, include.size(), shared_decoder);
    if (src_vit.empty() || src_i3.empty()) { g_last_error = "Failed to read CUDA kernel sources"; return nullptr; }
    auto* eng = new Engine();
    if (!tfcuda::init_context(eng->ctx, 0, 32)) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }
    if (eng->ctx.sm_arch < 75) {
        g_last_error = "idefics3_vlm needs a GPU of compute capability 7.5 or later for mma.sync FlashAttention";
        delete eng;
        return nullptr;
    }
    std::string tfw(tfw_path), err;
    if (!parse_manifest(tfw + ".json", eng->cfg, eng->offsets, err)) {
        g_last_error = err;
        delete eng;
        return nullptr;
    }
    std::vector<std::string> opts;
    const char* strict = std::getenv("TF_CUDA_STRICT_IEEE");
    if (strict && std::strcmp(strict, "1") == 0) opts.emplace_back("-DTF_CUDA_STRICT_IEEE=1");
    eng->mod_vit = tfcuda::compile_or_load_module(eng->ctx, "tf_vit_cuda", src_vit, opts, false);
    opts.emplace_back("-DTF_CUDA_CORE_FUSED_NORM=1");
    eng->mod_i3 = eng->mod_vit ? tfcuda::compile_or_load_module(eng->ctx, "tf_idefics3_vlm_cuda", src_i3, opts, false) : nullptr;
    if (!eng->mod_i3) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw, eng->w)) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }
    if (!eng->bind_weights() || !eng->bind_kernels() || !eng->alloc_static(max_ctx)) {
        delete eng;
        return nullptr;
    }
    return eng;
}

// info[0..11] = vis_dim, vis_layers, image_size, patch, scale, dim, layers, heads, kv_heads, ffn, vocab, max_ctx
int tf_idefics3_vlm_get_info(void* handle, int* info, int n) {
    if (!handle || !info) return -1;
    const Engine* e = static_cast<Engine*>(handle);
    const Config& c = e->cfg;
    // The last one is the places that the caches of the last batch hold for each row.
    int v[13] = {c.vis_dim, c.vis_layers, c.image_size, c.patch, c.scale, c.dim, c.layers, c.heads, c.kv_heads, c.ffn,
                 c.vocab, e->max_ctx, e->b_cap};
    for (int i = 0; i < n && i < 13; ++i) info[i] = v[i];
    return 0;
}

// BF12 pool status: out[0] = matrices packed, out[1] = matrices total, out[2] = escapes.
int tf_idefics3_vlm_bf12_stats(void* handle, int* out) {
    if (!handle || !out) return -1;
    Engine* e = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    e->ensure_bf12();
    int valid = 0, esc = 0;
    for (const auto& m : e->bf12.mats) { valid += m.valid ? 1 : 0; esc += m.valid ? m.n_esc : 0; }
    out[0] = valid;
    out[1] = (int)e->txt.size() * 4 + 1;
    out[2] = esc;
    return 0;
}

int tf_idefics3_vlm_encode_images(void* handle, const float* pixel_values, int n_tiles, float* out_post,
                                  float* out_embeds, int interactive, double* out_ms) {
    (void)interactive;  // Metal-only command-buffer pacing; CUDA runs the tower in one stream
    if (!handle || !pixel_values) { g_last_error = "Null argument"; return -1; }
    Engine* e = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    g_last_error.clear();
    double t0 = now_ms();
    bool ok = e->encode_images(pixel_values, n_tiles, out_post, out_embeds);
    if (out_ms) *out_ms = now_ms() - t0;
    return ok ? 0 : -1;
}

// Borrow the caller's normalized tiles and execute the tower on that CUDA stream.
// Completion is synchronous so the buffer may be released or the cache reused on return.
int tf_idefics3_vlm_encode_images_device(void* handle, uintptr_t pixels, size_t count, int n_tiles,
                                         uintptr_t stream_handle, double* out_ms) {
    if (!handle) { g_last_error = "Null engine"; return -1; }
    Engine* e = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    g_last_error.clear();
    const int size = e->cfg.image_size;
    if (n_tiles < 1 || n_tiles > 64 || count != (size_t)n_tiles * 3 * size * size) {
        g_last_error = "Invalid CUDA tile shape";
        return -1;
    }
    tfcuda::DeviceSpanT<const float> span;
    if (!tfcuda::make_device_span_t(pixels, count, stream_handle, e->ctx.device_id, span, g_last_error)) return -1;
    struct RestoreStream {
        tfcuda::Context& context;
        cudaStream_t previous;
        ~RestoreStream() { context.stream = previous; }
    } restore{e->ctx, e->ctx.stream};
    e->ctx.stream = span.stream;
    const double t0 = now_ms();
    const bool ok = e->encode_images(span.data, n_tiles, nullptr, nullptr, true);
    if (out_ms) *out_ms = now_ms() - t0;
    return ok ? 0 : -1;
}

// Patch i of a tile adds row rows[i] of the position table. Without this call it adds row i.
int tf_idefics3_vlm_set_positions(void* handle, const int* rows, int n) {
    if (!handle || !rows) { g_last_error = "Null argument"; return -1; }
    Engine* e = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    g_last_error.clear();
    return e->set_positions(rows, n) ? 0 : -1;
}

int tf_idefics3_vlm_clear_images(void* handle) {
    if (!handle) return -1;
    Engine* e = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    e->n_img_rows = 0;
    return 0;
}

int tf_idefics3_vlm_prefill(void* handle, const int* ids, int n_ids, int stop_layer, float* out_logits,
                            float* out_hidden, int interactive, double* out_ms) {
    (void)interactive;
    if (!handle || !ids) { g_last_error = "Null argument"; return -1; }
    Engine* e = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    g_last_error.clear();
    double t0 = now_ms();
    bool ok = e->prefill(ids, n_ids, stop_layer, out_logits, out_hidden);
    if (out_ms) *out_ms = now_ms() - t0;
    return ok ? 0 : -1;
}

int tf_idefics3_vlm_step(void* handle, int token, int quant, float* out_logits) {
    if (!handle || !out_logits || quant < 0 || quant > 2) { g_last_error = "Invalid argument"; return -1; }
    Engine* e = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    g_last_error.clear();
    return e->step_logits(token, quant, out_logits) ? 0 : -1;
}

// Logits of the last decoded position (after generate / step / prefill).
int tf_idefics3_vlm_last_logits(void* handle, float* out_logits) {
    if (!handle || !out_logits) { g_last_error = "Invalid argument"; return -1; }
    Engine* e = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    if (cudaMemcpy(out_logits, e->d_logits, (size_t)e->cfg.vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        g_last_error = "Logits readback failed";
        return -1;
    }
    return 0;
}

// sample_cfg: do_sample, top_k, steps_per_sync (unused: graph length is fixed), use_graph;
// fparams: temperature, top_p; seed (64-bit)
int tf_idefics3_vlm_generate(void* handle, int max_new, int quant, const int* sample_cfg, const float* fparams,
                             unsigned long long seed, const int* eos_ids, int n_eos, int* out_tokens, int* out_n,
                             double* out_ms) {
    if (!handle || !out_tokens || !out_n || !sample_cfg || !fparams || quant < 0 || quant > 2 || n_eos < 0 ||
        n_eos > kMaxEos || (n_eos > 0 && !eos_ids)) {
        g_last_error = "Invalid argument";
        return -1;
    }
    Engine* e = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    g_last_error.clear();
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
    bool ok = e->generate(max_new, quant, init, sample_cfg[3] != 0, out_tokens, out_n);
    if (out_ms) *out_ms = now_ms() - t0;
    return ok ? 0 : -1;
}

// Greedy decode of up to 64 prompts at once: batch_begin(), then encode_images(), prefill() and batch_row() for each
// prompt, then batch_generate(). begin and generate return 1 when the memory does not suffice.
int tf_idefics3_vlm_batch_begin(void* handle, int rows, int positions) {
    if (!handle) { g_last_error = "Null engine"; return -1; }
    Engine* e = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    g_last_error.clear();
    return e->batch_begin(rows, positions);
}

int tf_idefics3_vlm_batch_row(void* handle, int row) {
    if (!handle) { g_last_error = "Null engine"; return -1; }
    Engine* e = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    g_last_error.clear();
    return e->batch_row(row) ? 0 : -1;
}

int tf_idefics3_vlm_batch_generate(void* handle, const int* max_new, const int* eos_ids, int n_eos, int* out_tokens,
                                   int stride, int* out_n, double* out_ms) {
    if (!handle || !max_new || !out_tokens || !out_n || stride < 1 || n_eos < 0 || n_eos > kMaxEos || (n_eos > 0 && !eos_ids)) {
        g_last_error = "Invalid argument";
        return -1;
    }
    Engine* e = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    g_last_error.clear();
    I3State init{};
    init.n_eos = n_eos;
    for (int i = 0; i < n_eos; ++i) init.eos[i] = eos_ids[i];
    const double t0 = now_ms();
    const int rc = e->batch_generate(max_new, init, out_tokens, stride, out_n);
    if (out_ms) *out_ms = now_ms() - t0;
    return rc;
}

} // extern "C"
