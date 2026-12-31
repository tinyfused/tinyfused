// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Chronos-2 Engine (tf_chronos2_engine.cpp)
// Zero PyTorch / ONNX / TensorRT / Chronos dependencies — CUDA + NVRTC + cuBLASLt + CUDA Graphs only.

#include "tf_cuda_core.h"
#include "tf_cuda_lean_gemm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

struct ChronosDynParams {
    int B_actual;
    int L_ctx;
    int L_fut;
    int H;
    int has_fut_cov;
    int _pad[3];
};

struct TFChronos2Config {
    int d_model = 768;
    int d_kv = 64;
    int d_ff = 3072;
    int num_heads = 12;
    int num_layers = 12;
    float ln_eps = 1e-6f;
    float rope_theta = 10000.0f;
    int patch_size = 16;
    int context_length = 8192;
    int max_output_patches = 64;
    int time_encoding_scale = 8192;
    int use_arcsinh = 1;
    int use_reg_token = 1;
    int num_quantiles = 21;
};

struct BlockOffs {
    uint64_t t_ln_w = 0, t_qkv_w = 0, t_o_w = 0;
    uint64_t g_ln_w = 0, g_qkv_w = 0, g_o_w = 0, g_vo_w = 0;
    uint64_t ff_ln_w = 0, ff_wi_w = 0, ff_wo_w = 0;
};

struct GraphKey {
    int B_bucket, N_ctx, N_fut, all_singleton;
    bool operator==(const GraphKey& o) const {
        return B_bucket == o.B_bucket && N_ctx == o.N_ctx &&
               N_fut == o.N_fut && all_singleton == o.all_singleton;
    }
};
struct GraphKeyHash {
    size_t operator()(const GraphKey& k) const {
        return ((size_t)k.B_bucket * 1315423911u) ^ ((size_t)k.N_ctx * 2654435761u) ^
               ((size_t)k.N_fut * 97531u) ^ (size_t)k.all_singleton;
    }
};

static thread_local std::string g_last_error;

// The batch that a call is padded to: every size up to 16, then eight steps in an octave. The rows of the padding cost time in
// every call. A step costs a millisecond or two once, in its first two calls, and the memory of a graph.
static int batch_step(int B) {
    int step = 1;
    while (B > 16 * step) step *= 2;
    return (B + step - 1) / step * step;
}

static int next_pow2_b(int B) {
    int power = 1;
    while (power < B) power *= 2;
    return power;
}

// The series of a group look at each other, so they stay in one pass. If their lengths differ, they lie there in tables one after the
// other, the longest first and each as long as its own series, and nothing is computed for the empty places before the shorter ones.
struct Table {
    int rows, values;                          // its series, and how many numbers of the context each has
    int first = 0, N_ctx = 0;                  // the first of its series, and the patches of one
    size_t value_at = 0, patch_at = 0, at = 0;  // where it begins in the context, among the patches and among the positions
};

constexpr int kMaxTables = 16;

constexpr size_t kMaxGraphs = 128;  // of about 1 MB on the card. One length has 48 steps of the batch, and series come in many lengths.

static bool parse_tfw_json(
    const std::string& json_path,
    TFChronos2Config& cfg,
    std::unordered_map<std::string, uint64_t>& offsets,
    std::string& err_out)
{
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(json_path, root, err_out)) return false;
    if (!root.has("config") || !root.has("tensors")) {
        err_out = "Manifest missing config/tensors: " + json_path;
        return false;
    }
    const auto& c = root.at("config");
    const auto& t = root.at("tensors");

    cfg.d_model             = c.at("d_model").as_int(768);
    cfg.d_kv                = c.at("d_kv").as_int(64);
    cfg.d_ff                = c.at("d_ff").as_int(3072);
    cfg.num_heads           = c.at("num_heads").as_int(12);
    cfg.num_layers          = c.at("num_layers").as_int(12);
    cfg.ln_eps              = c.at("ln_eps").as_float(1e-6f);
    cfg.rope_theta          = c.at("rope_theta").as_float(10000.0f);
    cfg.patch_size          = c.at("patch_size").as_int(16);
    cfg.context_length      = c.at("context_length").as_int(8192);
    cfg.max_output_patches  = c.at("max_output_patches").as_int(64);
    cfg.time_encoding_scale = c.at("time_encoding_scale").as_int(cfg.context_length);
    cfg.use_arcsinh         = c.at("use_arcsinh").as_int(1);
    cfg.use_reg_token       = c.at("use_reg_token").as_int(1);
    cfg.num_quantiles       = c.at("num_quantiles").as_int(21);

    for (const auto& kv : t.oval) {
        offsets[kv.first] = kv.second->as_u64(0);
    }
    return true;
}

struct LtCacheAdapter {
    bool matmul_nt(
        tfcuda::Context& ctx,
        const void* dA, int M, int K, cudaDataType_t dtA,
        const void* dB, int N, cudaDataType_t dtB,
        void* dC, cudaDataType_t dtC,
        float alpha = 1.0f, float beta = 0.0f,
        cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT, const void* half_bias = nullptr)
    {
        return tfcuda::lt_gemm_nt(ctx, M, N, K, dtA, dA, dtB, dB, dtC, dC, alpha, beta, epilogue,
                                  half_bias, CUDA_R_16F);
    }
    void clear() {}
};

struct Chronos2CudaEngine {
    tfcuda::Context ctx;
    CUmodule mod = nullptr;
    tfcuda::DeviceWeights weights;
    LtCacheAdapter lt_cache;
    tfcuda::LeanGemm lean;    // the products of the blocks, see lean_takes()
    TFChronos2Config cfg;
    std::unordered_map<std::string, uint64_t> offsets;

    // Weight offsets
    uint64_t rope_inv_freq = 0, reg_token = 0;
    uint64_t in_hid_w = 0, in_hid_b = 0, in_out_w = 0, in_res_w = 0, in_comb_b = 0;
    uint64_t final_ln_w = 0;
    uint64_t out_hid_w = 0, out_hid_b = 0, out_out_w = 0, out_res_w = 0, out_comb_b = 0;
    std::vector<BlockOffs> blocks;

    // CUDA kernels
    CUfunction fn_prep = nullptr;
    CUfunction fn_relu = nullptr;
    CUfunction fn_seq_asm_rms = nullptr;
    CUfunction fn_res_add_rms = nullptr;
    CUfunction fn_rms = nullptr;
    CUfunction fn_time_attn = nullptr;
    CUfunction fn_group_attn = nullptr;
    CUfunction fn_last_rows_add_rms = nullptr;
    CUfunction fn_unscale = nullptr;

    // Pinned host + device I/O buffers
    ChronosDynParams* h_dyn = nullptr;
    ChronosDynParams* d_dyn = nullptr;
    cudaEvent_t ev_in = nullptr;
    cudaEvent_t ev_out = nullptr;

    size_t cap_ctx_bytes = 0, cap_fut_bytes = 0, cap_out_bytes = 0, cap_grp_bytes = 0;
    float* h_ctx_in = nullptr;
    float* d_ctx_in = nullptr;
    float* h_fut_in = nullptr;
    float* d_fut_in = nullptr;
    int* h_grp_start = nullptr;
    int* h_grp_len = nullptr;
    int* h_grp_members = nullptr;
    int* d_grp_start = nullptr;
    int* d_grp_len = nullptr;
    int* d_grp_members = nullptr;
    float* h_out = nullptr;
    float* d_out = nullptr;

    // Device scratch workspace
    int cap_B = 0, cap_S = 0;
    size_t cap_rows = 0, cap_out_rows = 0;  // most of B * S and of B * N_fut in one call, not the product of the maxima
    size_t workspace_bytes = 0;
    void* d_patches = nullptr;     // fp16 [B*(N_ctx+N_fut), 4*P]
    void* d_patch_emb = nullptr;   // fp32 [B*(N_ctx+N_fut), D]
    void* d_attn_mask = nullptr;   // u8   [B*S]
    void* d_loc_scale = nullptr;   // float2 [B]
    void* d_res = nullptr;         // fp32 [B*S, D]
    void* d_xnorm = nullptr;       // fp16 [B*S, D]
    void* d_qkv = nullptr;         // fp16 [B*S, 3*D]
    void* d_attn = nullptr;        // fp16 [B*S, D]
    void* d_delta = nullptr;       // fp16 [B*S, D]
    void* d_mlp = nullptr;         // fp16 [B*S, d_ff]
    void* d_qraw = nullptr;        // fp32 [B*N_fut, Q*P]
    void *d_in_hid_b = nullptr, *d_out_hid_b = nullptr;  // fp16 [d_ff], for the cuBLASLt epilogue
    void *d_in_hid_w = nullptr, *d_in_res_w = nullptr;   // fp16 [d_ff, 4*P] and [D, 4*P], the weights of the values twice
    void* d_turns = nullptr;       // fp32 [S, 32, 2] cosine and sine of the rotary angles
    std::vector<float> rope_inv;   // the 32 frequencies

    // CUDA Graph bucket cache
    std::unordered_set<GraphKey, GraphKeyHash> warmed_keys;
    std::unordered_map<GraphKey, tfcuda::CachedGraph, GraphKeyHash> graph_cache;
    uint64_t graph_clock = 0;

    // Required tensor: a missing key is recorded and fails create (never silent offset 0).
    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    uint64_t off_opt(const std::string& k) const { return tfcuda::tfw_optional(offsets, k); }

    void* wptr(uint64_t byte_off) const {
        return weights.ptr_at(byte_off);
    }

    void clear_graphs() {
        for (auto& kv : graph_cache) {
            if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
        }
        graph_cache.clear();
        warmed_keys.clear();
    }

    cudaGraphExec_t find_graph(const GraphKey& key) {
        auto it = graph_cache.find(key);
        if (it == graph_cache.end()) return nullptr;
        it->second.used = ++graph_clock;
        return it->second.exec;
    }

    // Keeps a new graph. The one that was not used for the longest time makes room for it, and its shape starts with a plain call again.
    void keep_graph(const GraphKey& key, cudaGraphExec_t exec) {
        if (graph_cache.size() >= kMaxGraphs) {
            auto oldest = std::min_element(graph_cache.begin(), graph_cache.end(),
                [](const auto& a, const auto& b) { return a.second.used < b.second.used; });
            cudaGraphExecDestroy(oldest->second.exec);
            warmed_keys.erase(oldest->first);
            graph_cache.erase(oldest);
        }
        graph_cache[key] = {exec, ++graph_clock};
    }

    void free_io() {
        if (h_dyn) { cudaFreeHost(h_dyn); h_dyn = nullptr; }
        if (d_dyn) { cudaFree(d_dyn); d_dyn = nullptr; }
        if (h_ctx_in) { cudaFreeHost(h_ctx_in); h_ctx_in = nullptr; }
        if (d_ctx_in) { cudaFree(d_ctx_in); d_ctx_in = nullptr; }
        if (h_fut_in) { cudaFreeHost(h_fut_in); h_fut_in = nullptr; }
        if (d_fut_in) { cudaFree(d_fut_in); d_fut_in = nullptr; }
        if (h_grp_start) { cudaFreeHost(h_grp_start); h_grp_start = nullptr; }
        if (h_grp_len) { cudaFreeHost(h_grp_len); h_grp_len = nullptr; }
        if (h_grp_members) { cudaFreeHost(h_grp_members); h_grp_members = nullptr; }
        if (d_grp_start) { cudaFree(d_grp_start); d_grp_start = nullptr; }
        if (d_grp_len) { cudaFree(d_grp_len); d_grp_len = nullptr; }
        if (d_grp_members) { cudaFree(d_grp_members); d_grp_members = nullptr; }
        if (h_out) { cudaFreeHost(h_out); h_out = nullptr; }
        if (d_out) { cudaFree(d_out); d_out = nullptr; }
        cap_ctx_bytes = cap_fut_bytes = cap_out_bytes = cap_grp_bytes = 0;
    }

    void free_workspace() {
        auto cf = [](void*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_patches); cf(d_patch_emb); cf(d_attn_mask); cf(d_loc_scale);
        cf(d_res); cf(d_xnorm); cf(d_qkv); cf(d_attn); cf(d_delta); cf(d_mlp); cf(d_qraw); cf(d_turns);
        cap_B = cap_S = 0;
        cap_rows = cap_out_rows = 0;
        workspace_bytes = 0;
    }

    ~Chronos2CudaEngine() {
        clear_graphs();
        lt_cache.clear();
        free_workspace();
        free_io();
        if (ev_in) { cudaEventDestroy(ev_in); ev_in = nullptr; }
        if (ev_out) { cudaEventDestroy(ev_out); ev_out = nullptr; }
        for (void* p : {d_in_hid_b, d_out_hid_b, d_in_hid_w, d_in_res_w})
            if (p) cudaFree(p);
        lean.release();
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    bool ensure_io_pair(float*& hbuf, float*& dbuf, size_t& cap, size_t need_bytes) {
        size_t need = std::max<size_t>(need_bytes, 4096);
        if (need <= cap) return true;
        // Reallocating device buffers invalidates captured graphs!
        clear_graphs();
        // Release + reset first: on any failure below the pair is (nullptr, nullptr, cap 0),
        // so a later smaller request reallocates instead of using freed/null memory.
        if (hbuf) { cudaFreeHost(hbuf); hbuf = nullptr; }
        if (dbuf) { cudaFree(dbuf); dbuf = nullptr; }
        size_t alloc_sz = std::max(need, cap * 2);
        cap = 0;
        if (cudaMallocHost(&hbuf, alloc_sz) != cudaSuccess) hbuf = nullptr;
        if (hbuf && cudaMalloc(&dbuf, alloc_sz) != cudaSuccess) dbuf = nullptr;
        if (!hbuf || !dbuf) {
            if (hbuf) { cudaFreeHost(hbuf); hbuf = nullptr; }
            cudaGetLastError();
            g_last_error = "Failed to allocate I/O buffer (" + std::to_string(alloc_sz) + "B)";
            return false;
        }
        cap = alloc_sz;
        return true;
    }

    void free_grp_bufs() {
        if (h_grp_start)   { cudaFreeHost(h_grp_start);   h_grp_start = nullptr; }
        if (h_grp_len)     { cudaFreeHost(h_grp_len);     h_grp_len = nullptr; }
        if (h_grp_members) { cudaFreeHost(h_grp_members); h_grp_members = nullptr; }
        if (d_grp_start)   { cudaFree(d_grp_start);       d_grp_start = nullptr; }
        if (d_grp_len)     { cudaFree(d_grp_len);         d_grp_len = nullptr; }
        if (d_grp_members) { cudaFree(d_grp_members);     d_grp_members = nullptr; }
        cap_grp_bytes = 0;
    }

    bool ensure_grp_bufs(int B_bucket) {
        size_t need = std::max<size_t>((size_t)B_bucket * sizeof(int), 4096);
        if (need <= cap_grp_bytes) return true;
        clear_graphs();
        free_grp_bufs();  // pointers nulled + capacity 0 before any allocation attempt
        bool ok = (cudaMallocHost(&h_grp_start, need) == cudaSuccess) &&
                  (cudaMallocHost(&h_grp_len, need) == cudaSuccess) &&
                  (cudaMallocHost(&h_grp_members, need) == cudaSuccess) &&
                  (cudaMalloc(&d_grp_start, need) == cudaSuccess) &&
                  (cudaMalloc(&d_grp_len, need) == cudaSuccess) &&
                  (cudaMalloc(&d_grp_members, need) == cudaSuccess);
        if (!ok) {
            cudaGetLastError();
            free_grp_bufs();  // frees the partial set (unallocated ones are still nullptr)
            g_last_error = "Failed to allocate group CSR buffers";
            return false;
        }
        cap_grp_bytes = need;
        return true;
    }

    // Room for B_bucket series, and for `room` of them when it has to grow: that drops all graphs, so it should not happen at every step.
    bool ensure_workspace(int B_bucket, int room, int S, int N_fut) {
        const auto tiles = [S](int B) { return ((size_t)B * S + 63) / 64 * 64; };  // whole tiles of LeanGemm
        if (B_bucket <= cap_B && S <= cap_S && tiles(B_bucket) <= cap_rows && (size_t)B_bucket * N_fut <= cap_out_rows) return true;
        const size_t rows = tiles(room), out_rows = (size_t)room * N_fut;
        // Before the release, which forgets them. Otherwise two shapes that each need more of one would rebuild every call.
        const int nB = std::max(room, cap_B), nS = std::max(S, cap_S);
        const size_t nM = std::max(rows, cap_rows), nOut = std::max(out_rows, cap_out_rows);
        clear_graphs();
        free_workspace();

        int D = cfg.d_model;
        int P = cfg.patch_size;
        int out_dim = cfg.num_quantiles * P;

        size_t tot = 0;
        auto alloc_zero = [&](void*& ptr, size_t bytes) -> bool {
            size_t b = std::max<size_t>(bytes, 4096);
            if (cudaMalloc(&ptr, b) != cudaSuccess) return false;
            // On the engine's own stream: a fill on the default stream could land after the first kernels.
            if (cudaMemsetAsync(ptr, 0, b, ctx.stream) != cudaSuccess) return false;
            tot += b;
            return true;
        };

        bool ok =
            alloc_zero(d_patches,   nM * (4 * P) * 2) &&
            alloc_zero(d_patch_emb, nM * D * 4) &&
            alloc_zero(d_attn_mask, nM) &&
            alloc_zero(d_loc_scale, (size_t)nB * 8) &&
            alloc_zero(d_res,       nM * D * 4) &&
            alloc_zero(d_xnorm,     nM * D * 2) &&
            alloc_zero(d_qkv,       nM * 3 * D * 2) &&
            alloc_zero(d_attn,      nM * D * 2) &&
            alloc_zero(d_delta,     nM * D * 2) &&
            alloc_zero(d_mlp,       nM * cfg.d_ff * 2) &&
            alloc_zero(d_qraw,      nOut * out_dim * 4) &&
            alloc_zero(d_turns,     (size_t)nS * rope_inv.size() * 8);
        if (ok) {
            std::vector<float> turns;
            for (int s = 0; s < nS; ++s) {
                for (float f : rope_inv) {
                    turns.push_back((float)std::cos(s * (double)f));
                    turns.push_back((float)std::sin(s * (double)f));
                }
            }
            // After the zero fill, which is still queued on this stream. A copy on the default stream could overtake it.
            ok = tfcuda::upload(ctx, d_turns, turns.data(), turns.size() * 4) == cudaSuccess;
        }
        if (!ok) {
            free_workspace();
            // With nothing kept from earlier shapes and nothing to spare, this one may still fit.
            if (nB != B_bucket || nS != S || nM != rows || nOut != out_rows) return ensure_workspace(B_bucket, B_bucket, S, N_fut);
            g_last_error = "cudaMalloc workspace failed";
            return false;
        }
        cap_B = nB; cap_S = nS; cap_rows = nM; cap_out_rows = nOut;
        workspace_bytes = tot;
        return true;
    }

    bool launch_kernel(
        CUfunction fn,
        unsigned gx, unsigned gy, unsigned gz,
        unsigned bx, unsigned by, unsigned bz,
        void** args)
    {
        if (!tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args)) {
            g_last_error = ctx.last_error;
            return false;
        }
        return true;
    }

    // For a kernel that takes four columns in a thread and finds its row through blockDim.
    bool launch_rows(CUfunction fn, int width, int rows, void** args) {
        const tfcuda::BlockShape b = tfcuda::block_for_rows(rows, {64, 4});
        return launch_kernel(fn, ((unsigned)(width + 3) / 4 + b.x - 1) / b.x, ((unsigned)rows + b.y - 1) / b.y, 1, b.x, b.y, 1, args);
    }

    // The weights [N, 3P] of the patches with those of the values once more behind them. FP16 patches alone cause most of the
    // error of a forecast, so what FP16 lacks of the values follows them as P more channels.
    void* with_rest_weights(const void* w, int N) {
        const size_t part = (size_t)cfg.patch_size * 2;
        char* out = nullptr;
        if (cudaMalloc(&out, N * part * 4) != cudaSuccess) return nullptr;
        const char* from = static_cast<const char*>(w);
        if (cudaMemcpy2D(out, part * 4, from, part * 3, part * 3, N, cudaMemcpyDeviceToDevice) != cudaSuccess ||
            cudaMemcpy2D(out + part * 3, part * 4, from + part, part * 3, part, N, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            cudaFree(out);
            return nullptr;
        }
        return out;
    }

    // The products of the blocks that LeanGemm has a packed copy of. It takes them on sm_75, and on later GPUs with a large L2 for each
    // core: its warps keep no tile of the weights, so every tile of rows reads them from L2 again.
    void prepare_lean() {
        const int D = cfg.d_model, F = cfg.d_ff;
        lean.by_cores = true;
        lean.newer_gpus = ctx.sm_count > 0 && ctx.l2_bytes / ctx.sm_count >= 512 << 10;
        for (const BlockOffs& bo : blocks) {
            if (lean.prepare_cut(ctx, wptr(bo.t_qkv_w), 3 * D, D) && lean.prepare_cut(ctx, wptr(bo.t_o_w), D, D) &&
                lean.prepare_cut(ctx, wptr(bo.g_vo_w), D, D) && lean.prepare_cut(ctx, wptr(bo.ff_wi_w), F, D) &&
                lean.prepare_cut(ctx, wptr(bo.ff_wo_w), D, F)) continue;
            lean.release();
            return;
        }
    }

    // Whether A W^T goes to LeanGemm, for M rows of A and N rows of W. From sm_80 on only with two tiles for each core. With fewer,
    // cuBLASLt is as fast or faster.
    bool lean_takes(int M, const void* W, int N) const {
        return lean.holds(W) && (ctx.sm_arch == 75 || (M + 63) / 64 * (N / 64) >= 2 * ctx.sm_count);
    }

    bool product(const void* A, int M, int K, const void* W, int N, void* C, cudaDataType_t dtC = CUDA_R_16F, float beta = 0.0f,
                 cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT, const void* bias = nullptr) {
        if (lt_cache.matmul_nt(ctx, A, M, K, CUDA_R_16F, W, N, CUDA_R_16F, C, dtC, 1.0f, beta, epilogue, bias)) return true;
        g_last_error = ctx.last_error;
        return false;
    }

    bool lean_product(tfcuda::LeanGemm::Out out, tfcuda::LeanGemm::Matrix A, int M, const void* W, tfcuda::LeanGemm::Matrix C) {
        if (lean.run_cut(ctx, out, M, nullptr, A, W, C)) return true;
        g_last_error = "a product of tf_cuda_lean_gemm did not start: " + ctx.last_error;
        return false;
    }

    // d_qkv = A W^T of a block.
    bool project_qkv(int M, const void* W) {
        const int D = cfg.d_model;
        if (lean_takes(M, W, 3 * D)) return lean_product(tfcuda::LeanGemm::TO_F16, {d_xnorm}, M, W, {d_qkv});
        return product(d_xnorm, M, D, W, 3 * D, d_qkv);
    }

    // res += A W^T for M rows, and d_xnorm = the norm of the sum times ln_w. Only LeanGemm reads a blocked A.
    bool add_product_and_norm(tfcuda::LeanGemm::Matrix A, int M, int K, const void* W, void* res, void* ln_w) {
        int D = cfg.d_model;
        float eps = cfg.ln_eps;
        if (A.blocked || lean_takes(M, W, D)) {
            void* args[] = { &res, &ln_w, &d_xnorm, &D, &eps };
            return lean_product(tfcuda::LeanGemm::ADD_F32, A, M, W, {res}) &&
                   launch_kernel(fn_rms, (unsigned)M, 1, 1, (unsigned)D / 4, 1, 1, args);
        }
        if (!product(A.p, M, K, W, D, d_delta)) return false;
        void* args[] = { &res, &d_delta, &ln_w, &d_xnorm, &M, &D, &eps };
        return launch_kernel(fn_res_add_rms, (unsigned)M, 1, 1, D >= 768 ? 128u : 64u, 1, 1, args);
    }

    // d_mlp = max(d_xnorm W^T, 0), blocked for LeanGemm.
    bool project_relu(int M, const void* W) {
        const int D = cfg.d_model;
        int F = cfg.d_ff;
        if (lean_takes(M, W, F)) return lean_product(tfcuda::LeanGemm::TO_F16_RELU, {d_xnorm}, M, W, {d_mlp, true});
        if (tfcuda::lt_gemm_nt_supports_epilogue(ctx, M, F, D, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLASLT_EPILOGUE_RELU))
            return product(d_xnorm, M, D, W, F, d_mlp, CUDA_R_16F, 0.0f, CUBLASLT_EPILOGUE_RELU);
        void* args[] = { &d_mlp, &M, &F };
        return product(d_xnorm, M, D, W, F, d_mlp) && launch_rows(fn_relu, F, M, args);
    }

    bool record_forward_ops(int B_bucket, int N_ctx, int N_fut, bool all_singleton) {
        Table all{B_bucket, 0};
        all.N_ctx = N_ctx;
        return record_tables({all}, N_fut, all_singleton);
    }

    bool record_tables(const std::vector<Table>& tables, int N_fut, bool all_singleton) {
        int P = cfg.patch_size;
        int D = cfg.d_model;
        int Q = cfg.num_quantiles;
        int H_heads = cfg.num_heads;
        const bool several = tables.size() > 1;
        const int beside = cfg.use_reg_token + N_fut;  // positions of a series besides those of its context
        const Table& end = tables.back();
        int B_bucket = end.first + end.rows;
        int M = (int)end.at + end.rows * (end.N_ctx + beside);
        int M_p = (int)end.patch_at + end.rows * (end.N_ctx + N_fut);
        int M_out = B_bucket * N_fut;
        const auto half_at = [](void* p, size_t row, int width) -> void* { return static_cast<uint16_t*>(p) + row * width; };
        const auto float_at = [](void* p, size_t row, int width) -> void* { return static_cast<float*>(p) + row * width; };
        int in_dim = 4 * P;
        int out_dim = Q * P;
        int rms_tpg = (D >= 768) ? 128 : 64;
        float tscale = (float)cfg.time_encoding_scale;
        float norm_eps = 1e-5f;
        float ln_eps = cfg.ln_eps;
        int use_arc = cfg.use_arcsinh;
        int use_reg = cfg.use_reg_token;

        // 1. Fused InstanceNorm + Patchify + Future Covariates + Time Encoding
        for (const Table& t : tables) {
            int rows = t.rows, N_ctx = t.N_ctx, S = N_ctx + beside;
            const float *from = d_ctx_in + t.value_at, *future = several ? d_fut_in + (size_t)t.first * h_dyn->L_fut : d_fut_in;
            const ChronosDynParams* dyn = several ? d_dyn + 1 + (&t - tables.data()) : d_dyn;
            void *to = half_at(d_patches, t.patch_at, in_dim), *mask = static_cast<char*>(d_attn_mask) + t.at;
            void* scales = float_at(d_loc_scale, t.first, 2);
            void* args[] = {
                &from, &future, &to, &mask, &scales, &dyn,
                &rows, &N_ctx, &N_fut, &P, &S, &use_arc, &use_reg, &tscale, &norm_eps
            };
            if (!launch_kernel(fn_prep, (unsigned)rows, 1, 1, 256, 1, 1, args)) return false;
        }

        // 2. Input ResidualBlock
        if (!product(d_patches, M_p, in_dim, d_in_hid_w, cfg.d_ff, d_mlp, CUDA_R_16F, 0.0f, CUBLASLT_EPILOGUE_RELU_BIAS, d_in_hid_b) ||
            !product(d_patches, M_p, in_dim, d_in_res_w, D, d_patch_emb, CUDA_R_32F) ||
            !product(d_mlp, M_p, cfg.d_ff, wptr(in_out_w), D, d_patch_emb, CUDA_R_32F, 1.0f)) return false;

        // 3. Assemble Sequence + Layer 0 RMSNorm
        for (const Table& t : tables) {
            int rows = t.rows, N_ctx = t.N_ctx, S = N_ctx + beside;
            void* p_comb = wptr(in_comb_b);
            void* p_reg = wptr(reg_token);
            void* p_ln0 = wptr(blocks[0].t_ln_w);
            void *from = float_at(d_patch_emb, t.patch_at, D), *sum = float_at(d_res, t.at, D), *norm = half_at(d_xnorm, t.at, D);
            void* args[] = {
                &from, &p_comb, &p_reg, &p_ln0, &sum, &norm,
                &rows, &N_ctx, &N_fut, &S, &D, &use_reg, &ln_eps
            };
            if (!launch_kernel(fn_seq_asm_rms, (unsigned)(rows * S), 1, 1, (unsigned)rms_tpg, 1, 1, args)) return false;
        }

        // 4. L Encoder Blocks
        // Only the last N_fut positions are read at the end. In the last block the others matter as keys
        // and values of the time attention and nowhere else, so everything after that works on N_fut
        // positions per series: S_out positions, M_l rows, with a compact residual stream.
        void* res = d_res;
        for (int l = 0; l < cfg.num_layers; ++l) {
            const BlockOffs& bo = blocks[l];
            const bool last = l + 1 == cfg.num_layers;
            int M_l = last ? M_out : M;

            // 4.1 TimeSelfAttention
            if (!project_qkv(M, wptr(bo.t_qkv_w))) return false;
            for (const Table& t : tables) {
                int S = t.N_ctx + beside, S_out = last ? N_fut : S;
                // A warp takes 16 queries. Two to four warps share a block, whichever leaves the fewest idle.
                int warps = 4, groups = (S_out + 63) / 64;
                for (int w = 3; w >= 2; --w) {
                    const int n = (S_out + 16 * w - 1) / (16 * w);
                    if (w * n < warps * groups) warps = w, groups = n;
                }
                int first = S - S_out;
                void *from = half_at(d_qkv, t.at, 3 * D), *mask = static_cast<char*>(d_attn_mask) + t.at;
                void* to = half_at(d_attn, last ? (size_t)t.first * N_fut : t.at, D);
                void* args[] = { &from, &mask, &d_turns, &to, &S, &H_heads, &first };
                if (!launch_kernel(fn_time_attn, (unsigned)groups, (unsigned)H_heads, (unsigned)t.rows,
                                   (unsigned)(32 * warps), 1, 1, args)) return false;
            }
            void* p_gln = wptr(bo.g_ln_w);
            if (last) {
                if (!product(d_attn, M_l, D, wptr(bo.t_o_w), D, d_delta)) return false;
                for (const Table& t : tables) {
                    const size_t row = (size_t)t.first * N_fut;
                    int S = t.N_ctx + beside;
                    // d_patch_emb is free since the first norm, and at least M_out rows long.
                    void *full = float_at(res, t.at, D), *add = half_at(d_delta, row, D);
                    void *to = float_at(d_patch_emb, row, D), *norm = half_at(d_xnorm, row, D);
                    void* args[] = { &full, &add, &p_gln, &to, &norm, &S, &N_fut, &D, &ln_eps };
                    if (!launch_kernel(fn_last_rows_add_rms, (unsigned)(t.rows * N_fut), 1, 1, (unsigned)rms_tpg, 1, 1, args)) return false;
                }
                res = d_patch_emb;
            } else if (!add_product_and_norm({d_attn}, M_l, D, wptr(bo.t_o_w), res, p_gln)) {
                return false;
            }

            // 4.2 GroupSelfAttention
            if (all_singleton) {
                if (!add_product_and_norm({d_xnorm}, M_l, D, wptr(bo.g_vo_w), res, wptr(bo.ff_ln_w))) return false;
            } else {
                if (!project_qkv(M_l, wptr(bo.g_qkv_w))) return false;
                // In the last block all series have the same positions again, and none of these is empty.
                const bool level = several && last;
                for (const Table& t : level ? std::vector<Table>{{B_bucket, 0}} : tables) {
                    int rows = t.rows, first = t.first, S = t.N_ctx + beside, S_out = last ? N_fut : S;
                    const void* mask = level ? nullptr : d_attn_mask;
                    const int* row_end = several && !level ? d_grp_members + B_bucket : nullptr;
                    void* args[] = {
                        &d_qkv, &mask, &d_grp_start, &d_grp_len, &d_grp_members,
                        &d_attn, &rows, &S_out, &H_heads, &S, &row_end, &first
                    };
                    unsigned gx = (unsigned)((S_out + 3) / 4);
                    if (!launch_kernel(fn_group_attn, gx, (unsigned)H_heads, (unsigned)rows, 128, 1, 1, args)) return false;
                }
                if (!add_product_and_norm({d_attn}, M_l, D, wptr(bo.g_o_w), res, wptr(bo.ff_ln_w))) return false;
            }

            // 4.3 FeedForward
            if (!project_relu(M_l, wptr(bo.ff_wi_w)) ||
                !add_product_and_norm({d_mlp, lean_takes(M_l, wptr(bo.ff_wi_w), cfg.d_ff)}, M_l, cfg.d_ff, wptr(bo.ff_wo_w), res,
                                      wptr(last ? final_ln_w : blocks[l + 1].t_ln_w))) return false;
        }

        // 5. Output ResidualBlock
        if (!product(d_xnorm, M_out, D, wptr(out_hid_w), cfg.d_ff, d_mlp, CUDA_R_16F, 0.0f, CUBLASLT_EPILOGUE_RELU_BIAS, d_out_hid_b) ||
            !product(d_xnorm, M_out, D, wptr(out_res_w), out_dim, d_qraw, CUDA_R_32F) ||
            !product(d_mlp, M_out, cfg.d_ff, wptr(out_out_w), out_dim, d_qraw, CUDA_R_32F, 1.0f)) return false;

        // 6. Output Bias + Rearrange + Inverse InstanceNorm
        {
            void* p_ob = wptr(out_comb_b);
            void* args[] = { &d_qraw, &p_ob, &d_loc_scale, &d_out, &d_dyn, &N_fut, &Q, &P, &use_arc };
            int max_H = N_fut * P;
            unsigned gx = (unsigned)((max_H + 31) / 32);
            unsigned gy = (unsigned)((Q + 7) / 8);
            if (!launch_kernel(fn_unscale, gx, gy, (unsigned)B_bucket, 32, 8, 1, args)) return false;
        }
        return true;
    }

    // A forecast from host memory to host memory in two steps: `start` hands all the work to the card and `finish` waits for
    // the answer. The caller can do something else in between.
    std::chrono::steady_clock::time_point started;
    size_t out_pending = 0;  // bytes that are on their way to h_out

    int start(
        const float* ctx_ptr,
        int B, int L_ctx_raw,
        const int32_t* group_ids,
        const float* fut_cov_ptr,
        int L_fut,
        int H,
        int use_graph_flag)
    {
        started = std::chrono::steady_clock::now();
        if (B <= 0 || L_ctx_raw <= 0 || H <= 0) {
            g_last_error = "Invalid Chronos-2 input dimensions";
            return -1;
        }
        if (out_pending && finish(nullptr, nullptr) != 0) return -2;  // the buffers of a call that nobody finished
        int P = cfg.patch_size;
        int Q = cfg.num_quantiles;
        int L_ctx = std::min(L_ctx_raw, cfg.context_length);
        int ctx_tail_off = L_ctx_raw - L_ctx;
        int N_ctx = (L_ctx + P - 1) / P;
        int N_fut = (H + P - 1) / P;
        int S = N_ctx + cfg.use_reg_token + N_fut;

        bool all_singleton = true;
        if (group_ids != nullptr && B > 1) {
            std::unordered_map<int32_t, int> seen;
            seen.reserve((size_t)B * 2);
            for (int b = 0; b < B; ++b) {
                if (++seen[group_ids[b]] > 1) { all_singleton = false; break; }
            }
        }

        bool use_graph = (use_graph_flag >= 0) && (B <= 256);
        int B_bucket = use_graph ? batch_step(B) : B;

        // Ensure I/O and workspace buffers BEFORE graph lookup/capture
        size_t ctx_bytes = (size_t)B * (size_t)L_ctx * sizeof(float);
        bool has_fut = (fut_cov_ptr != nullptr && L_fut > 0);
        int L_fut_eff = has_fut ? std::min(L_fut, N_fut * P) : 0;
        size_t fut_bytes = has_fut ? (size_t)B * (size_t)L_fut_eff * sizeof(float) : 4096;
        size_t out_bytes = (size_t)B * (size_t)Q * (size_t)H * sizeof(float);

        if (!ensure_io_pair(h_ctx_in, d_ctx_in, cap_ctx_bytes, ctx_bytes)) return -1;
        if (!ensure_io_pair(h_fut_in, d_fut_in, cap_fut_bytes, fut_bytes)) return -1;
        if (!ensure_io_pair(h_out, d_out, cap_out_bytes, out_bytes)) return -1;
        if (!all_singleton && !ensure_grp_bufs(B_bucket)) return -1;
        if (!ensure_workspace(B_bucket, use_graph ? next_pow2_b(B) : B, S, N_fut)) return -1;

        // Stage inputs into pinned memory + async H2D
        if (ctx_tail_off == 0) {
            std::memcpy(h_ctx_in, ctx_ptr, ctx_bytes);
        } else {
            for (int b = 0; b < B; ++b) {
                std::memcpy(h_ctx_in + (size_t)b * L_ctx,
                            ctx_ptr + (size_t)b * L_ctx_raw + ctx_tail_off,
                            (size_t)L_ctx * sizeof(float));
            }
        }
        cudaMemcpyAsync(d_ctx_in, h_ctx_in, ctx_bytes, cudaMemcpyHostToDevice, ctx.stream);

        if (has_fut) {
            if (L_fut_eff == L_fut) {
                std::memcpy(h_fut_in, fut_cov_ptr, fut_bytes);
            } else {
                for (int b = 0; b < B; ++b) {
                    std::memcpy(h_fut_in + (size_t)b * L_fut_eff,
                                fut_cov_ptr + (size_t)b * L_fut,
                                (size_t)L_fut_eff * sizeof(float));
                }
            }
            cudaMemcpyAsync(d_fut_in, h_fut_in, fut_bytes, cudaMemcpyHostToDevice, ctx.stream);
        }

        if (!all_singleton) {
            std::unordered_map<int32_t, std::vector<int>> buckets;
            for (int b = 0; b < B; ++b) {
                int32_t g = group_ids ? group_ids[b] : b;
                buckets[g].push_back(b);
            }
            int cur = 0;
            for (auto& kv : buckets) {
                int start = cur;
                int len = (int)kv.second.size();
                for (int idx : kv.second) {
                    h_grp_members[cur++] = idx;
                    h_grp_start[idx] = start;
                    h_grp_len[idx] = len;
                }
            }
            for (int b = B; b < B_bucket; ++b) {
                h_grp_members[cur] = b;
                h_grp_start[b] = cur;
                h_grp_len[b] = 1;
                cur++;
            }
            size_t gb = (size_t)B_bucket * sizeof(int);
            cudaMemcpyAsync(d_grp_start, h_grp_start, gb, cudaMemcpyHostToDevice, ctx.stream);
            cudaMemcpyAsync(d_grp_len, h_grp_len, gb, cudaMemcpyHostToDevice, ctx.stream);
            cudaMemcpyAsync(d_grp_members, h_grp_members, gb, cudaMemcpyHostToDevice, ctx.stream);
        }

        h_dyn->B_actual = B;
        h_dyn->L_ctx = L_ctx;
        h_dyn->L_fut = L_fut_eff;
        h_dyn->H = H;
        h_dyn->has_fut_cov = has_fut ? 1 : 0;
        cudaMemcpyAsync(d_dyn, h_dyn, sizeof(ChronosDynParams), cudaMemcpyHostToDevice, ctx.stream);

        // Execute via CUDA Graph Bucket Ladder (or eager on 1st call / warmup!)
        GraphKey gkey { B_bucket, N_ctx, N_fut, all_singleton ? 1 : 0 };
        if (use_graph) {
            if (cudaGraphExec_t known = find_graph(gkey)) {
                cudaError_t err = cudaGraphLaunch(known, ctx.stream);
                if (err != cudaSuccess) {
                    g_last_error = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(err);
                    return -2;
                }
            } else if (warmed_keys.count(gkey) > 0) {
                // 2nd call for this bucket: capture CUDA graph & launch!
                tfcuda::CaptureAbortOnExit cap_abort(ctx);  // never leave ctx.stream in capture
                cudaError_t err = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
                if (err != cudaSuccess) {
                    g_last_error = std::string("cudaStreamBeginCapture failed: ") + cudaGetErrorString(err);
                    return -2;
                }
                bool ok = record_forward_ops(B_bucket, N_ctx, N_fut, all_singleton);
                cudaGraph_t graph = nullptr;
                cudaError_t end_err = tfcuda::end_capture(ctx, &graph);
                if (!ok || end_err != cudaSuccess || !graph) {
                    if (graph) cudaGraphDestroy(graph);
                    if (ok) g_last_error = std::string("cudaStreamEndCapture failed: ") + cudaGetErrorString(end_err);
                    return -2;
                }
                cudaGraphExec_t exec = nullptr;
                err = cudaGraphInstantiateWithFlags(&exec, graph, 0);
                cudaGraphDestroy(graph);
                if (err != cudaSuccess || !exec) {
                    g_last_error = std::string("cudaGraphInstantiate failed: ") + cudaGetErrorString(err);
                    return -2;
                }
                keep_graph(gkey, exec);
                err = cudaGraphLaunch(exec, ctx.stream);
                if (err != cudaSuccess) {
                    g_last_error = std::string("cudaGraphLaunch(new) failed: ") + cudaGetErrorString(err);
                    return -2;
                }
            } else {
                // 1st call: run eagerly (warms cuBLASLt internal caches + optimal cold-to-first latency!)
                if (!record_forward_ops(B_bucket, N_ctx, N_fut, all_singleton)) return -2;
                warmed_keys.insert(gkey);
            }
        } else {
            if (!record_forward_ops(B_bucket, N_ctx, N_fut, all_singleton)) return -2;
        }

        cudaMemcpyAsync(h_out, d_out, out_bytes, cudaMemcpyDeviceToHost, ctx.stream);
        out_pending = out_bytes;
        return 0;
    }

    // Without out_quantiles the answer is dropped.
    int finish(float* out_quantiles, double* out_ms_total) {
        const size_t bytes = std::exchange(out_pending, 0);
        if (!bytes) {
            g_last_error = "No Chronos-2 forecast was started";
            return -1;
        }
        cudaError_t serr = cudaStreamSynchronize(ctx.stream);
        if (serr != cudaSuccess) {
            g_last_error = std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(serr);
            return -2;
        }
        if (out_quantiles) std::memcpy(out_quantiles, h_out, bytes);
        if (out_ms_total) {
            *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        }
        return 0;
    }

    int run_forward_device(
        const float* d_ctx_dev,
        int B, int L_ctx_raw,
        const int32_t* group_ids_host,
        const float* d_fut_dev,
        int L_fut,
        int H,
        int use_graph_flag,
        float* d_out_dev,
        cudaStream_t caller_stream,
        double* out_ms_total,
        std::vector<Table> tables = {})  // none: every series is as long as the context
    {
        auto t_outer = std::chrono::steady_clock::now();
        if (B <= 0 || L_ctx_raw <= 0 || H <= 0 || !d_ctx_dev || !d_out_dev) {
            g_last_error = "Invalid Chronos-2 device input dimensions";
            return -1;
        }
        int P = cfg.patch_size;
        int Q = cfg.num_quantiles;
        int L_ctx = tables.empty() ? std::min(L_ctx_raw, cfg.context_length) : tables[0].values;
        int ctx_tail_off = L_ctx_raw - L_ctx;
        int N_ctx = (L_ctx + P - 1) / P;
        int N_fut = (H + P - 1) / P;
        int S = N_ctx + cfg.use_reg_token + N_fut;

        bool all_singleton = true;
        if (group_ids_host != nullptr && B > 1) {
            std::unordered_map<int32_t, int> seen;
            seen.reserve((size_t)B * 2);
            for (int b = 0; b < B; ++b) {
                if (++seen[group_ids_host[b]] > 1) { all_singleton = false; break; }
            }
        }

        for (size_t i = 0; i < tables.size(); ++i) {
            Table& t = tables[i];
            t.N_ctx = (t.values + P - 1) / P;
            if (!i) continue;
            const Table& before = tables[i - 1];
            t.first = before.first + before.rows;
            t.value_at = before.value_at + (size_t)before.rows * before.values;
            t.patch_at = before.patch_at + (size_t)before.rows * (before.N_ctx + N_fut);
            t.at = before.at + (size_t)before.rows * (before.N_ctx + S - N_ctx);
        }

        // The tables of a call hardly ever come back, so a graph of them would not either.
        bool use_graph = (use_graph_flag >= 0) && (B <= 256) && tables.empty();
        int B_bucket = use_graph ? batch_step(B) : B;

        size_t ctx_bytes = (size_t)B * (size_t)L_ctx * sizeof(float);
        bool has_fut = (d_fut_dev != nullptr && L_fut > 0);
        int L_fut_eff = has_fut ? std::min(L_fut, N_fut * P) : 0;
        size_t fut_bytes = has_fut ? (size_t)B * (size_t)L_fut_eff * sizeof(float) : 4096;
        size_t out_bytes = (size_t)B * (size_t)Q * (size_t)H * sizeof(float);

        if (!ensure_io_pair(h_ctx_in, d_ctx_in, cap_ctx_bytes, ctx_bytes)) return -1;
        if (!ensure_io_pair(h_fut_in, d_fut_in, cap_fut_bytes, fut_bytes)) return -1;
        if (!ensure_io_pair(h_out, d_out, cap_out_bytes, out_bytes)) return -1;
        if (!all_singleton && !ensure_grp_bufs(tables.empty() ? B_bucket : 2 * B)) return -1;
        if (!ensure_workspace(B_bucket, use_graph ? next_pow2_b(B) : B, S, N_fut)) return -1;

        GraphKey gkey { B_bucket, N_ctx, N_fut, all_singleton ? 1 : 0 };
        const cudaGraphExec_t known = use_graph ? find_graph(gkey) : nullptr;
        bool direct_replay = caller_stream != nullptr && caller_stream != ctx.stream && known;
        cudaStream_t saved_stream = ctx.stream;
        if (direct_replay) {
            ctx.stream = caller_stream;
        } else if (caller_stream != ctx.stream) {
            if (cudaEventRecord(ev_in, caller_stream) != cudaSuccess ||
                cudaStreamWaitEvent(ctx.stream, ev_in, 0) != cudaSuccess) {
                g_last_error = "Chronos-2 caller stream sync failed";
                return -2;
            }
        }
        auto restore_stream = [&]() { ctx.stream = saved_stream; };

        if (!tables.empty()) {
            for (const Table& t : tables) {
                const size_t width = (size_t)t.values * sizeof(float);
                if (cudaMemcpy2DAsync(d_ctx_in + t.value_at, width, d_ctx_dev + (size_t)(t.first + 1) * L_ctx_raw - t.values,
                                      (size_t)L_ctx_raw * sizeof(float), width, (size_t)t.rows,
                                      cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
                    restore_stream(); g_last_error = "Chronos-2 D2D ctx copy of a table failed"; return -2;
                }
            }
        } else if (ctx_tail_off == 0) {
            if (cudaMemcpyAsync(d_ctx_in, d_ctx_dev, ctx_bytes, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
                restore_stream(); g_last_error = "Chronos-2 D2D ctx copy failed"; return -2;
            }
        } else {
            if (cudaMemcpy2DAsync(d_ctx_in, (size_t)L_ctx * sizeof(float),
                                  d_ctx_dev + ctx_tail_off, (size_t)L_ctx_raw * sizeof(float),
                                  (size_t)L_ctx * sizeof(float), (size_t)B,
                                  cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
                restore_stream(); g_last_error = "Chronos-2 D2D ctx 2D copy failed"; return -2;
            }
        }

        if (has_fut) {
            if (L_fut_eff == L_fut) {
                if (cudaMemcpyAsync(d_fut_in, d_fut_dev, fut_bytes, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
                    restore_stream(); g_last_error = "Chronos-2 D2D fut copy failed"; return -2;
                }
            } else {
                if (cudaMemcpy2DAsync(d_fut_in, (size_t)L_fut_eff * sizeof(float),
                                      d_fut_dev, (size_t)L_fut * sizeof(float),
                                      (size_t)L_fut_eff * sizeof(float), (size_t)B,
                                      cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
                    restore_stream(); g_last_error = "Chronos-2 D2D fut 2D copy failed"; return -2;
                }
            }
        }

        if (!all_singleton) {
            std::unordered_map<int32_t, std::vector<int>> buckets;
            for (int b = 0; b < B; ++b) {
                int32_t g = group_ids_host ? group_ids_host[b] : b;
                buckets[g].push_back(b);
            }
            int cur = 0;
            for (auto& kv : buckets) {
                int start = cur;
                int len = (int)kv.second.size();
                for (int idx : kv.second) {
                    h_grp_members[cur++] = idx;
                    h_grp_start[idx] = start;
                    h_grp_len[idx] = len;
                }
            }
            for (int b = B; b < B_bucket; ++b) {
                h_grp_members[cur] = b;
                h_grp_start[b] = cur;
                h_grp_len[b] = 1;
                cur++;
            }
            int end = 0;  // behind the members: where each series ends among the positions
            for (const Table& t : tables)
                for (int i = 0; i < t.rows; ++i) h_grp_members[cur++] = end += t.N_ctx + S - N_ctx;
            size_t gb = (size_t)B_bucket * sizeof(int);
            cudaMemcpyAsync(d_grp_start, h_grp_start, gb, cudaMemcpyHostToDevice, ctx.stream);
            cudaMemcpyAsync(d_grp_len, h_grp_len, gb, cudaMemcpyHostToDevice, ctx.stream);
            cudaMemcpyAsync(d_grp_members, h_grp_members, (size_t)cur * sizeof(int), cudaMemcpyHostToDevice, ctx.stream);
        }

        h_dyn->B_actual = B;
        h_dyn->L_ctx = L_ctx;
        h_dyn->L_fut = L_fut_eff;
        h_dyn->H = H;
        h_dyn->has_fut_cov = has_fut ? 1 : 0;
        for (size_t i = 0; i < tables.size(); ++i) {
            h_dyn[1 + i] = h_dyn[0];
            h_dyn[1 + i].B_actual = tables[i].rows;
            h_dyn[1 + i].L_ctx = tables[i].values;
        }
        cudaMemcpyAsync(d_dyn, h_dyn, sizeof(ChronosDynParams) * (1 + tables.size()), cudaMemcpyHostToDevice, ctx.stream);

        if (direct_replay) {
            cudaError_t err = cudaGraphLaunch(known, ctx.stream);
            if (err != cudaSuccess) {
                restore_stream();
                g_last_error = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(err);
                return -2;
            }
        } else if (use_graph) {
            if (known) {
                cudaError_t err = cudaGraphLaunch(known, ctx.stream);
                if (err != cudaSuccess) {
                    restore_stream();
                    g_last_error = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(err);
                    return -2;
                }
            } else if (warmed_keys.count(gkey) > 0) {
                tfcuda::CaptureAbortOnExit cap_abort(ctx);
                cudaError_t err = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
                if (err != cudaSuccess) {
                    restore_stream();
                    g_last_error = std::string("cudaStreamBeginCapture failed: ") + cudaGetErrorString(err);
                    return -2;
                }
                bool ok = record_forward_ops(B_bucket, N_ctx, N_fut, all_singleton);
                cudaGraph_t graph = nullptr;
                cudaError_t end_err = tfcuda::end_capture(ctx, &graph);
                if (!ok || end_err != cudaSuccess || !graph) {
                    if (graph) cudaGraphDestroy(graph);
                    restore_stream();
                    if (ok) g_last_error = std::string("cudaStreamEndCapture failed: ") + cudaGetErrorString(end_err);
                    return -2;
                }
                cudaGraphExec_t exec = nullptr;
                err = cudaGraphInstantiateWithFlags(&exec, graph, 0);
                cudaGraphDestroy(graph);
                if (err != cudaSuccess || !exec) {
                    restore_stream();
                    g_last_error = std::string("cudaGraphInstantiate failed: ") + cudaGetErrorString(err);
                    return -2;
                }
                keep_graph(gkey, exec);
                err = cudaGraphLaunch(exec, ctx.stream);
                if (err != cudaSuccess) {
                    restore_stream();
                    g_last_error = std::string("cudaGraphLaunch(new) failed: ") + cudaGetErrorString(err);
                    return -2;
                }
            } else {
                if (!record_forward_ops(B_bucket, N_ctx, N_fut, all_singleton)) {
                    restore_stream();
                    return -2;
                }
                warmed_keys.insert(gkey);
            }
        } else {
            if (!(tables.empty() ? record_forward_ops(B_bucket, N_ctx, N_fut, all_singleton) : record_tables(tables, N_fut, all_singleton))) {
                restore_stream();
                return -2;
            }
        }

        if (cudaMemcpyAsync(d_out_dev, d_out, out_bytes, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
            restore_stream();
            g_last_error = "Chronos-2 D2D out copy failed";
            return -2;
        }
        restore_stream();
        if (!direct_replay && caller_stream != ctx.stream) {
            if (cudaEventRecord(ev_out, ctx.stream) != cudaSuccess ||
                cudaStreamWaitEvent(caller_stream, ev_out, 0) != cudaSuccess) {
                g_last_error = "Chronos-2 caller post-sync failed";
                return -2;
            }
        }
        if (out_ms_total) {
            *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_outer).count();
        }
        return 0;
    }
};

} // namespace

extern "C" {

const char* tf_chronos2_last_error() {
    return g_last_error.c_str();
}

void tf_chronos2_destroy(void* handle);
void* tf_chronos2_create(const char* common_path, const char* kernels_cuh_path, const char* tfw_path) {
    (void)common_path;
    if (!tfw_path || !tfw_path[0]) {
        g_last_error = "Null or empty tfw_path passed to tf_chronos2_create";
        return nullptr;
    }
    std::string resolved_cuh = (kernels_cuh_path && kernels_cuh_path[0])
        ? std::string(kernels_cuh_path)
        : tfcuda::resolve_shader_path("tf_chronos2_cuda.cuh", "chronos2");
    if (resolved_cuh.empty()) {
        g_last_error = "Failed to resolve tf_chronos2_cuda.cuh";
        return nullptr;
    }
    std::string cu_src = tfcuda::read_text_file_str(resolved_cuh);
    if (cu_src.empty()) {
        g_last_error = "Failed to read CUDA kernel file: " + resolved_cuh;
        return nullptr;
    }

    auto* eng = new Chronos2CudaEngine();
    std::string json_path = std::string(tfw_path) + ".json";
    if (!parse_tfw_json(json_path, eng->cfg, eng->offsets, g_last_error)) {
        delete eng;
        return nullptr;
    }
    if (eng->cfg.d_kv != 64) {
        g_last_error = "Chronos-2 engine requires d_kv == 64";
        delete eng;
        return nullptr;
    }
    if (!tfcuda::init_context(eng->ctx, 0, 16)) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }
    // The attention kernel needs ldmatrix, which came with compute capability 7.5:
    // fail closed with a clear error instead of an NVRTC failure on older cards.
    if (eng->ctx.sm_arch < 75) {
        g_last_error = "Chronos-2 CUDA engine requires compute capability >= 7.5 (Turing and later); found sm_" +
                       std::to_string(eng->ctx.sm_arch) + " (" + eng->ctx.device_name + ")";
        tfcuda::destroy_context(eng->ctx);
        delete eng;
        return nullptr;
    }
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "chronos2_v2", cu_src, {}, false);
    if (!eng->mod) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_path, eng->weights)) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }

    // Resolve kernels
    auto gk = [&](const char* name) { return tfcuda::get_kernel(eng->ctx, eng->mod, name); };
    eng->fn_prep            = gk("chronos_instance_norm_patch_f16");
    eng->fn_relu            = gk("chronos_relu_f16");
    eng->fn_seq_asm_rms     = gk("chronos_assemble_seq_rmsnorm_f16");
    eng->fn_res_add_rms     = gk("chronos_res_add_rmsnorm_f16");
    eng->fn_rms             = gk("chronos_rmsnorm_f16");
    eng->fn_time_attn       = gk("chronos_time_flash_attn_hd64");
    eng->fn_group_attn      = gk("chronos_group_attn_hd64");
    eng->fn_last_rows_add_rms = gk("chronos_last_rows_add_rmsnorm_f16");
    eng->fn_unscale         = gk("chronos_unscale_rearrange_f32");

    if (!eng->fn_prep || !eng->fn_relu || !eng->fn_seq_asm_rms ||
        !eng->fn_res_add_rms || !eng->fn_rms || !eng->fn_time_attn || !eng->fn_group_attn ||
        !eng->fn_last_rows_add_rms || !eng->fn_unscale) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }

    if (cudaMallocHost(&eng->h_dyn, sizeof(ChronosDynParams) * (1 + kMaxTables)) != cudaSuccess ||
        cudaMalloc(&eng->d_dyn, sizeof(ChronosDynParams) * (1 + kMaxTables)) != cudaSuccess ||
        cudaEventCreateWithFlags(&eng->ev_in, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&eng->ev_out, cudaEventDisableTiming) != cudaSuccess) {
        g_last_error = "Failed to allocate ChronosDynParams or stream events";
        delete eng;
        return nullptr;
    }

    // Bind offsets
    eng->rope_inv_freq = eng->off("rope_inv_freq");
    eng->reg_token     = eng->off("reg_token");
    eng->in_hid_w      = eng->off("in_hid_w");
    eng->in_hid_b      = eng->off("in_hid_b");
    eng->in_out_w      = eng->off("in_out_w");
    eng->in_res_w      = eng->off("in_res_w");
    eng->in_comb_b     = eng->off("in_comb_b");
    eng->final_ln_w    = eng->off("final_ln_w");
    eng->out_hid_w     = eng->off("out_hid_w");
    eng->out_hid_b     = eng->off("out_hid_b");
    eng->out_out_w     = eng->off("out_out_w");
    eng->out_res_w     = eng->off("out_res_w");
    eng->out_comb_b    = eng->off("out_comb_b");

    eng->blocks.resize(eng->cfg.num_layers);
    for (int i = 0; i < eng->cfg.num_layers; ++i) {
        std::string p = "l" + std::to_string(i) + ".";
        BlockOffs& bo = eng->blocks[i];
        bo.t_ln_w  = eng->off(p + "t_ln_w");
        bo.t_qkv_w = eng->off(p + "t_qkv_w");
        bo.t_o_w   = eng->off(p + "t_o_w");
        bo.g_ln_w  = eng->off(p + "g_ln_w");
        bo.g_qkv_w = eng->off(p + "g_qkv_w");
        bo.g_o_w   = eng->off(p + "g_o_w");
        bo.g_vo_w  = eng->off(p + "g_vo_w");
        bo.ff_ln_w = eng->off(p + "ff_ln_w");
        bo.ff_wi_w = eng->off(p + "ff_wi_w");
        bo.ff_wo_w = eng->off(p + "ff_wo_w");
    }

    if (!eng->missing_key.empty()) {
        g_last_error = "Missing required tensor in .tfw.json: " + eng->missing_key;
        tf_chronos2_destroy(eng);
        return nullptr;
    }
    eng->d_in_hid_b = tfcuda::half_copy(eng->ctx, eng->wptr(eng->in_hid_b), (size_t)eng->cfg.d_ff);
    eng->d_out_hid_b = tfcuda::half_copy(eng->ctx, eng->wptr(eng->out_hid_b), (size_t)eng->cfg.d_ff);
    eng->d_in_hid_w = eng->with_rest_weights(eng->wptr(eng->in_hid_w), eng->cfg.d_ff);
    eng->d_in_res_w = eng->with_rest_weights(eng->wptr(eng->in_res_w), eng->cfg.d_model);
    if (!eng->d_in_hid_b || !eng->d_out_hid_b || !eng->d_in_hid_w || !eng->d_in_res_w) {
        g_last_error = "Failed to convert the weights of the projections";
        tf_chronos2_destroy(eng);
        return nullptr;
    }
    eng->prepare_lean();
    eng->rope_inv.resize((size_t)eng->cfg.d_kv / 2);
    if (cudaMemcpy(eng->rope_inv.data(), eng->wptr(eng->rope_inv_freq), eng->rope_inv.size() * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        g_last_error = "Failed to read the rotary frequencies";
        tf_chronos2_destroy(eng);
        return nullptr;
    }

    return eng;
}

void tf_chronos2_destroy(void* handle) {
    if (!handle) return;
    delete static_cast<Chronos2CudaEngine*>(handle);
}

int tf_chronos2_get_info(
    void* handle,
    int* d_model, int* num_layers, int* num_heads, int* head_dim,
    int* patch_size, int* num_quantiles, int* context_length, int* max_output_patches)
{
    if (!handle) return -1;
    auto* eng = static_cast<Chronos2CudaEngine*>(handle);
    if (d_model)            *d_model            = eng->cfg.d_model;
    if (num_layers)         *num_layers         = eng->cfg.num_layers;
    if (num_heads)          *num_heads          = eng->cfg.num_heads;
    if (head_dim)           *head_dim           = eng->cfg.d_kv;
    if (patch_size)         *patch_size         = eng->cfg.patch_size;
    if (num_quantiles)      *num_quantiles      = eng->cfg.num_quantiles;
    if (context_length)     *context_length     = eng->cfg.context_length;
    if (max_output_patches) *max_output_patches = eng->cfg.max_output_patches;
    return 0;
}

uint64_t tf_chronos2_get_vram_bytes(void* handle) {
    if (!handle) return 0;
    auto* eng = static_cast<Chronos2CudaEngine*>(handle);
    return (uint64_t)(eng->weights.size_bytes + eng->lean.bytes() + eng->workspace_bytes + eng->ctx.lt_workspace_bytes +
                      eng->cap_ctx_bytes + eng->cap_fut_bytes + eng->cap_out_bytes + eng->cap_grp_bytes * 3);
}

int tf_chronos2_forward_f32(
    void* handle,
    const float* context_f32,
    int B, int L_ctx,
    const int32_t* group_ids_i32,
    const float* future_cov_f32,
    int L_fut,
    int H,
    int use_graph_flag,
    float* out_quantiles_f32,
    double* out_ms_total)
{
    if (!handle || !context_f32 || !out_quantiles_f32) {
        g_last_error = "Null pointer passed to tf_chronos2_forward_f32";
        return -1;
    }
    TFCUDA_GUARD_CALL(static_cast<Chronos2CudaEngine*>(handle), g_last_error, -1)
    auto* eng = static_cast<Chronos2CudaEngine*>(handle);
    const int rc = eng->start(context_f32, B, L_ctx, group_ids_i32, future_cov_f32, L_fut, H, use_graph_flag);
    return rc ? rc : eng->finish(out_quantiles_f32, out_ms_total);
}

// tf_chronos2_forward_f32 in two calls. Between them the handle must not be used for anything else.
int tf_chronos2_start_f32(
    void* handle,
    const float* context_f32,
    int B, int L_ctx,
    const int32_t* group_ids_i32,
    const float* future_cov_f32,
    int L_fut,
    int H,
    int use_graph_flag)
{
    if (!handle || !context_f32) {
        g_last_error = "Null pointer passed to tf_chronos2_start_f32";
        return -1;
    }
    TFCUDA_GUARD_CALL(static_cast<Chronos2CudaEngine*>(handle), g_last_error, -1)
    auto* eng = static_cast<Chronos2CudaEngine*>(handle);
    return eng->start(context_f32, B, L_ctx, group_ids_i32, future_cov_f32, L_fut, H, use_graph_flag);
}

int tf_chronos2_finish_f32(void* handle, float* out_quantiles_f32, double* out_ms_total)
{
    if (!handle) {
        g_last_error = "Null pointer passed to tf_chronos2_finish_f32";
        return -1;
    }
    TFCUDA_GUARD_CALL(static_cast<Chronos2CudaEngine*>(handle), g_last_error, -1)
    return static_cast<Chronos2CudaEngine*>(handle)->finish(out_quantiles_f32, out_ms_total);
}

int tf_chronos2_forward_device(
    void* handle,
    const void* context_dev_f32,
    int B, int L_ctx,
    const int32_t* group_ids_host_i32,
    const void* future_cov_dev_f32,
    int L_fut,
    int H,
    int use_graph_flag,
    void* out_quantiles_dev_f32,
    void* caller_stream,
    double* out_ms_total)
{
    if (!handle || !context_dev_f32 || !out_quantiles_dev_f32) {
        g_last_error = "Null pointer passed to tf_chronos2_forward_device";
        return -1;
    }
    TFCUDA_GUARD_CALL(static_cast<Chronos2CudaEngine*>(handle), g_last_error, -1)
    auto* eng = static_cast<Chronos2CudaEngine*>(handle);
    return eng->run_forward_device(
        static_cast<const float*>(context_dev_f32), B, L_ctx, group_ids_host_i32,
        static_cast<const float*>(future_cov_dev_f32), L_fut, H, use_graph_flag,
        static_cast<float*>(out_quantiles_dev_f32), static_cast<cudaStream_t>(caller_stream),
        out_ms_total);
}

// tf_chronos2_forward_device for series of different lengths that look at each other. They come sorted into `count` tables, the
// longest first: rows[i] series each, of which the last lengths[i] values of the context are read.
int tf_chronos2_forward_tables(
    void* handle,
    const void* context_dev_f32,
    int B, int L_ctx,
    const int32_t* group_ids_host_i32,
    const void* future_cov_dev_f32,
    int L_fut,
    int H,
    void* out_quantiles_dev_f32,
    void* caller_stream,
    double* out_ms_total,
    int count,
    const int32_t* rows,
    const int32_t* lengths)
{
    if (!handle || !context_dev_f32 || !out_quantiles_dev_f32 || !rows || !lengths) {
        g_last_error = "Null pointer passed to tf_chronos2_forward_tables";
        return -1;
    }
    TFCUDA_GUARD_CALL(static_cast<Chronos2CudaEngine*>(handle), g_last_error, -1)
    auto* eng = static_cast<Chronos2CudaEngine*>(handle);
    std::vector<Table> tables;
    int left = B, longest = std::min(L_ctx, eng->cfg.context_length);
    for (int i = 0; i < count && count <= kMaxTables && rows[i] > 0 && lengths[i] > 0 && lengths[i] <= longest; ++i) {
        tables.push_back({rows[i], lengths[i]});
        left -= rows[i];
        longest = lengths[i];
    }
    if (count < 1 || (int)tables.size() != count || left != 0) {
        g_last_error = "The tables of a Chronos-2 call do not hold its series, the longest first";
        return -1;
    }
    return eng->run_forward_device(
        static_cast<const float*>(context_dev_f32), B, L_ctx, group_ids_host_i32,
        static_cast<const float*>(future_cov_dev_f32), L_fut, H, -1,
        static_cast<float*>(out_quantiles_dev_f32), static_cast<cudaStream_t>(caller_stream),
        out_ms_total, std::move(tables));
}

} // extern "C"
