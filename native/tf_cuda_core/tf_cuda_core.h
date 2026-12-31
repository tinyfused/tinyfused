// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA Core Runtime Header (C++17)
// Zero PyTorch / ONNX Runtime / TensorRT / nvcc-CLI dependencies!
// Links ONLY against libcuda.so.1, libcudart.so.12, libnvrtc.so.12, libcublasLt.so.12, libdl.
//
// Shared by all 12 Bare-CUDA engines:
//   parakeet, kokoro, cohere2, piper, whisper, moonshine,
//   sam, birefnet, florence2, vit, chronos2, text_enc.
// Features:
//   - Standards-compliant zero-dep JSON parser for .tfw.json manifests
//   - dladdr-based shader resolver (_shaders/ in wheel OR native/ tree in repo checkout)
//   - NVRTC runtime compiler with persistent CUBIN/PTX disk cache (~/.cache/tinyfused/tfw/cuda_cache/)
//   - Auto SM detection (sm_86 Ampere, sm_89 Ada, sm_90 Hopper, sm_61 Pascal, etc.)
//   - Low-RSS double-buffered pinned DMA uploader for 16 KB aligned .tfw weights
//   - Pinned Per-Shape cuBLASLt Autotuner (top-16 heuristics, FP32 split-K guard, warm timing)
//     with persistent disk cache (~/.cache/tinyfused/tfw/cuda_cache/cublaslt_smXX.bin)
//   - CUDA Graph capture / replay cache (< 10 us CPU launch overhead!)
//   - Shared C probe ABI (tf_cuda_core_*) exported by every engine .so
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <map>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace tfcuda {

// Use the same alignment guarantee for every operand and every cached plan.
inline constexpr uint32_t lt_operand_alignment = 16;

inline bool lt_aligned(const void* a, const void* b, const void* c) {
    return ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
             reinterpret_cast<uintptr_t>(c)) & (lt_operand_alignment - 1)) == 0;
}

inline void lt_check(cublasStatus_t status, const char* action) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(action) + ": " + cublasLtGetStatusString(status));
}

struct LtPreference {
    cublasLtMatmulPreference_t handle = nullptr;

    LtPreference() {
        lt_check(cublasLtMatmulPreferenceCreate(&handle), "create cuBLASLt preference");
    }
    ~LtPreference() { cublasLtMatmulPreferenceDestroy(handle); }
    LtPreference(const LtPreference&) = delete;
    LtPreference& operator=(const LtPreference&) = delete;

    void workspace(size_t bytes) const {
        lt_check(cublasLtMatmulPreferenceSetAttribute(
            handle, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes)),
            "set cuBLASLt workspace limit");
    }

    void alignment(uint32_t a, uint32_t b, uint32_t c) const {
        const cublasLtMatmulPreferenceAttributes_t attributes[] = {
            CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
            CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
        };
        const uint32_t bytes[] = {a, b, c, c};
        for (size_t i = 0; i < 4; ++i)
            lt_check(cublasLtMatmulPreferenceSetAttribute(
                handle, attributes[i], &bytes[i], sizeof(bytes[i])), "set cuBLASLt operand alignment");
    }

    void alignment() const {
        alignment(lt_operand_alignment, lt_operand_alignment, lt_operand_alignment);
    }
};

inline bool lt_candidate(const cublasLtMatmulHeuristicResult_t& candidate) {
    if (candidate.state == CUBLAS_STATUS_NOT_SUPPORTED) return false;
    lt_check(candidate.state, "check cuBLASLt heuristic candidate");
    return true;
}

inline void lt_check_workspace(size_t required, const void* workspace, size_t capacity) {
    if (required > capacity || (required != 0 && !workspace))
        throw std::runtime_error("cuBLASLt candidate requires more workspace than available");
}

// =========================================================================
// 1. Minimal Standards-Compliant JSON Value & Parser (for .tfw.json)
// =========================================================================
struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool bval = false;
    double dval = 0.0;
    int64_t ival = 0;
    uint64_t uval = 0;
    bool is_int = false;
    bool is_int_literal = false;
    bool has_i64 = false;
    bool has_u64 = false;
    std::string sval;
    std::vector<JsonVal> aval;
    std::unordered_map<std::string, std::shared_ptr<JsonVal>> oval;

    bool has(const std::string& k) const { return type == J_OBJ && oval.count(k) > 0; }
    const JsonVal* get(const std::string& k) const {
        if (type != J_OBJ) return nullptr;
        auto it = oval.find(k);
        return (it != oval.end()) ? it->second.get() : nullptr;
    }
    const JsonVal& at(const std::string& k) const {
        static const JsonVal kNull{};
        const JsonVal* v = get(k);
        return v ? *v : kNull;
    }
    bool try_int(int& out) const {
        if (type != J_NUM || !has_i64) return false;
        if (ival < (int64_t)INT_MIN || ival > (int64_t)INT_MAX) return false;
        out = (int)ival;
        return true;
    }
    bool get_opt_int(const std::string& k, int def, int& out) const {
        const JsonVal* v = get(k);
        if (!v) {
            out = def;
            return true;
        }
        return v->try_int(out);
    }
    int as_int(int def = 0) const {
        if (type == J_BOOL) return bval ? 1 : 0;
        if (type == J_NUM) {
            if (has_i64) {
                if (ival < (int64_t)INT_MIN || ival > (int64_t)INT_MAX) return def;
                return (int)ival;
            }
            if (is_int_literal) return def;
            if (!std::isfinite(dval) || dval < (double)INT_MIN || dval > (double)INT_MAX) return def;
            return (int)dval;
        }
        return def;
    }
    uint64_t as_u64(uint64_t def = 0) const {
        if (type == J_NUM) {
            if (has_u64) return uval;
            if (is_int_literal) return def;
            if (!std::isfinite(dval) || dval < 0.0 || dval >= 18446744073709551616.0) return def;
            return (uint64_t)dval;
        }
        return def;
    }
    double as_double(double def = 0.0) const {
        if (type == J_NUM) return has_i64 ? (double)ival : dval;
        return def;
    }
    float as_float(float def = 0.0f) const { return (float)as_double((double)def); }
    bool as_bool(bool def = false) const {
        if (type == J_BOOL) return bval;
        if (type == J_NUM) return has_i64 ? (ival != 0) : (dval != 0.0);
        return def;
    }
    std::string as_str(const std::string& def = "") const {
        return (type == J_STR) ? sval : def;
    }
    int get_int(const std::string& k, int def = 0) const {
        const JsonVal* v = get(k);
        return v ? v->as_int(def) : def;
    }
    float get_float(const std::string& k, float def = 0.0f) const {
        const JsonVal* v = get(k);
        return v ? v->as_float(def) : def;
    }
    bool get_bool(const std::string& k, bool def = false) const {
        const JsonVal* v = get(k);
        return v ? v->as_bool(def) : def;
    }
    std::string get_str(const std::string& k, const std::string& def = "") const {
        const JsonVal* v = get(k);
        return v ? v->as_str(def) : def;
    }
};

bool parse_json(const std::string& text, JsonVal& out, std::string& err_out);
bool parse_json_file(const std::string& path, JsonVal& out, std::string& err_out);

// =========================================================================
// 2. Weight Containers (MappedWeights for SAM/BiRefNet + DeviceWeights for others)
// =========================================================================
struct TensorInfo {
    size_t offset = 0;
    size_t nbytes = 0;
    std::vector<int> shape;
    std::string dtype;
};

struct Context;

struct MappedWeights {
    void* host_ptr = nullptr;
    size_t file_size = 0;
    int fd = -1;
    void* d_ptr = nullptr;
    std::string precision;
    std::string enc_quant;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::unordered_map<std::string, int64_t> cfg_int;
    std::unordered_map<std::string, double> cfg_float;
    std::unordered_map<std::string, std::string> cfg_str;
    std::vector<int> sam_global_attn_indexes;
    std::vector<int> durations;
    std::vector<std::string> vocabulary;
    Context* owner = nullptr;  // where the weights are registered

    void* ptr(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end() || !d_ptr) return nullptr;
        return static_cast<uint8_t*>(d_ptr) + it->second.offset;
    }
    const void* host(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end() || !host_ptr) return nullptr;
        return static_cast<const uint8_t*>(host_ptr) + it->second.offset;
    }
    size_t offset(const std::string& name) const {
        auto it = tensors.find(name);
        return (it != tensors.end()) ? it->second.offset : 0;
    }
    bool has(const std::string& name) const {
        return tensors.find(name) != tensors.end();
    }
    int64_t get_int(const std::string& k, int64_t def_v) const {
        auto it = cfg_int.find(k);
        return (it != cfg_int.end()) ? it->second : def_v;
    }
    double get_float(const std::string& k, double def_v) const {
        auto it = cfg_float.find(k);
        return (it != cfg_float.end()) ? it->second : def_v;
    }
};

struct DeviceWeights {
    uint8_t* d_ptr = nullptr;
    size_t size_bytes = 0;
    Context* owner = nullptr;  // where the weights are registered

    // True when [byte_off, byte_off + nbytes) lies inside the uploaded .tfw (overflow-safe).
    bool range_ok(uint64_t byte_off, uint64_t nbytes) const {
        return byte_off <= size_bytes && nbytes <= size_bytes - byte_off;
    }

    const void* at(uint64_t byte_off) const {
        return static_cast<const void*>(d_ptr + byte_off);
    }
    uint8_t* ptr_at(uint64_t byte_off) const {
        return d_ptr + byte_off;
    }
};

// BF12 2-plane (1.5 B/elem) + CSR exact-FP32 escape list (per-row e_base: Parakeet/Cohere2)
struct BF12Matrix {
    int N = 0;
    int K = 0;
    int nnz_esc = 0;
    uint8_t* d_p0 = nullptr;      // [N, K]        : (sign << 7) | mant7
    uint8_t* d_p1 = nullptr;      // [N, K/2]      : 4-bit e_code (0=zero/esc, 1..15=rel exp)
    uint8_t* d_ebase = nullptr;   // [N]           : e_base - 1 per row
    int32_t* d_esc_ptr = nullptr; // [N + 1]       : CSR row ptrs
    int32_t* d_esc_col = nullptr; // [max(1,nnz)]  : CSR column indices
    float*   d_esc_val = nullptr; // [max(1,nnz)]  : CSR exact FP32 values
    size_t   total_bytes = 0;
};

// BF12 GPU-packed 2-plane (W_hi8 + W_lo4) + FP16 CSR escape-list pool (Whisper/Moonshine)
struct Bf12Spec {
    uint64_t src_off;
    int N;
    int K;
};

struct Bf12PackParams {
    int N, K, esc_cap, pad0;
};

struct Bf12RawEsc {
    int32_t row;
    uint16_t col;
    uint16_t val_bits;
};

struct Bf12Mat {
    uint64_t hi8_off = 0;
    uint64_t lo4_off = 0;
    uint64_t esc_ptr_off = 0;
    uint64_t esc_col_off = 0;
    uint64_t esc_val_off = 0;
    int N = 0;
    int K = 0;
    int n_esc = 0;
    bool valid = false;
};

struct Bf12Pool {
    uint8_t* d_hi8 = nullptr;
    uint8_t* d_lo4 = nullptr;
    uint8_t* d_esc_ptr = nullptr;
    uint8_t* d_esc_col = nullptr;
    uint8_t* d_esc_val = nullptr;
    size_t total_hi8 = 0;
    size_t total_lo4 = 0;
    int total_escapes = 0;
    std::vector<Bf12Mat> mats;
    bool ready = false;

    void destroy();
    bool build(Context& ctx, CUfunction fn_pack, const DeviceWeights& w, const std::vector<Bf12Spec>& specs);
};

struct KernelResourceInfo {
    std::string name;
    int num_regs = 0;
    int local_bytes = 0;
    int shared_bytes = 0;
    int max_threads = 0;
};

// =========================================================================
// 3. cuBLASLt Cached Plan + Persistent Per-Shape Disk Autotune Entry
// =========================================================================
struct GemmKey {
    int M, N, K;
    int lda, ldb, ldc;
    int trans_a, trans_b;          // 0 = N, 1 = T (in row-major sense)
    int dtype_a, dtype_b, dtype_c; // cudaDataType_t
    int epilogue;                  // cublasLtEpilogue_t
    int bias_dtype;                // cudaDataType_t (0 if no bias)
    int pedantic_fp32;             // 0 = CUBLAS_COMPUTE_32F, 1 = CUBLAS_COMPUTE_32F_PEDANTIC
    int batch_count;               // 1 for non-batched
    int64_t stride_a, stride_b, stride_c;

    bool operator==(const GemmKey& o) const {
        return M == o.M && N == o.N && K == o.K &&
               lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
               trans_a == o.trans_a && trans_b == o.trans_b &&
               dtype_a == o.dtype_a && dtype_b == o.dtype_b && dtype_c == o.dtype_c &&
               epilogue == o.epilogue && bias_dtype == o.bias_dtype &&
               pedantic_fp32 == o.pedantic_fp32 &&
               batch_count == o.batch_count &&
               stride_a == o.stride_a && stride_b == o.stride_b && stride_c == o.stride_c;
    }
};

struct GemmKeyHash {
    size_t operator()(const GemmKey& k) const;
};

struct CachedGemmPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t layout_b = nullptr; // col-major left (row-major B)
    cublasLtMatrixLayout_t layout_a = nullptr; // col-major right (row-major A)
    cublasLtMatrixLayout_t layout_c = nullptr; // col-major C/D
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
};

struct CachedGraph {
    cudaGraphExec_t exec = nullptr;
    uint64_t used = 0;             // ctx.graph_clock at the last capture or launch
};

struct DiskAlgoKey {
    uint64_t h1 = 0;
    uint64_t h2 = 0;
    bool operator==(const DiskAlgoKey& o) const { return h1 == o.h1 && h2 == o.h2; }
};

struct DiskAlgoKeyHash {
    size_t operator()(const DiskAlgoKey& k) const { return (size_t)(k.h1 ^ (k.h2 * 0x9e3779b97f4a7c15ULL)); }
};

struct DiskAlgoEntry {
    cublasLtMatmulAlgo_t algo{};
    float best_ms = 0.0f;
    float h0_ms = 0.0f;
};

// =========================================================================
// 4. Unified Bare-CUDA Context & Hardware-Physics ArchProfile
// =========================================================================
struct ArchProfile {
    bool has_tf32 = false;          // sm >= 80
    bool has_fp8 = false;           // sm >= 89
    unsigned fp8_absmax_ctas = 58;  // scales with sm_count (not hardcoded L4 58!)
    unsigned fp8_static_ctas = 232; // scales with sm_count * 4
    int fp8_min_m = 192;            // 192 on sm_89, 256 on sm_90+ (avoid quant launch overhead)
    int fp8_min_n = 16;             // 16 on sm_89, 768 on 100+ SM Hopper/Blackwell (protects D=384 models)
};

struct Context {
    int device_id = 0;
    CUdevice cu_dev = 0;
    CUcontext cu_ctx = nullptr;
    int cc_major = 0;
    int cc_minor = 0;
    int sm_arch = 0;
    int sm_count = 0;
    int l2_bytes = 0;
    int max_smem_optin = 0;
    ArchProfile arch{};
    std::string device_name;
    std::string cache_dir;
    std::string last_cubin_path;
    std::vector<std::string> nvrtc_include_dirs;

    cudaStream_t stream = nullptr;
    cudaStream_t tune_stream = nullptr;
    cublasLtHandle_t lt_handle = nullptr;
    void* lt_workspace = nullptr;
    size_t lt_workspace_bytes = 0;
    size_t cublaslt_version = 0;

    std::vector<CUmodule> loaded_modules;
    std::unordered_map<CUmodule, std::vector<CUmodule>> module_parts;  // the other programs of a module that was compiled in parts
    std::unordered_map<GemmKey, CachedGemmPlan, GemmKeyHash> gemm_cache;

    // Universal sm_89+ Auto-FP8 E4M3 engine (opt-in via TF_CUDA_FP8=1, 100% static-weight guarded!)
    // Universal sm_75+ Auto-W8A8 INT8 engine (opt-in via TF_CUDA_INT8=1, per-ch W8 + per-tok A8!)
    // Explicit sm_80+ TF32 opt-in (TF_CUDA_TF32=1; default false = Strict IEEE FP32!)
    struct WeightRange { uintptr_t lo; uintptr_t hi; };
    // A copy of registered weights in another format. The key holds everything the copy depends on: one address is
    // read at several widths and in both orientations.
    struct PackedKey {
        uintptr_t src;
        int N, K;
        bool trans_b;
        bool operator<(const PackedKey& o) const {
            return std::tie(src, N, K, trans_b) < std::tie(o.src, o.N, o.K, o.trans_b);
        }
    };
    struct PackedWeight { void* data = nullptr; float* scale = nullptr; };
    using PackedCache = std::map<PackedKey, PackedWeight>;
    struct Scratch { void* p = nullptr; size_t bytes = 0; };
    bool fp8_auto_enabled = false;
    bool int8_auto_enabled = false;
    bool tf32_optin_enabled = false;
    bool fp8_mod_attempted = false;
    bool i8_mod_attempted = false;
    CUmodule fp8_mod = nullptr;
    CUmodule i8_mod = nullptr;
    CUfunction fn_fp8_absmax = nullptr;
    CUfunction fn_fp8_quant_static = nullptr;
    CUfunction fn_fp8_quant_static_t = nullptr;
    CUfunction fn_fp8_cast_bias_f16 = nullptr;
    CUfunction fn_fp8_add_bias_f32 = nullptr;
    CUfunction fn_fp8_add_bias_f16_to_f32 = nullptr;
    CUfunction fn_i8_quant_w_nt = nullptr;
    CUfunction fn_i8_quant_w_nn = nullptr;
    CUfunction fn_i8_quant_act_row = nullptr;
    CUfunction fn_i8_dequant_f16 = nullptr;
    CUfunction fn_i8_dequant_f32 = nullptr;
    CUfunction fn_i8_mma_gemm_f16 = nullptr;
    CUfunction fn_i8_mma_gemm_f32 = nullptr;
    std::vector<WeightRange> weight_ranges;
    PackedCache fp8_weights, i8_weights, fp8_biases;
    Scratch fp8_act, fp8_c_pad, i8_act, i8_act_scale, i8_c_i32;
    std::vector<void*> retired_scratch;  // outgrown blocks that a captured graph may still use
    float* d_fp8_act_scale = nullptr;
    float* d_fp8_tmp_amax = nullptr;
    uint64_t fp8_gemm_calls = 0;
    uint64_t fp8_gemm_fallbacks = 0;
    uint64_t i8_gemm_calls = 0;
    uint64_t i8_gemm_fallbacks = 0;
    std::unordered_map<DiskAlgoKey, DiskAlgoEntry, DiskAlgoKeyHash> disk_algo_cache;
    std::unordered_map<uint64_t, CachedGraph> graph_cache;
    uint64_t graph_clock = 0;

    bool autotune_default = false; // set before init_context, counts when TF_CUDA_AUTOTUNE is absent
    bool autotune_enabled = false;
    bool disk_algo_dirty = false;
    int autotune_shapes_tuned = 0;
    int autotune_shapes_improved = 0;
    double autotune_h0_total_ms = 0.0;
    double autotune_best_total_ms = 0.0;

    std::string last_error;
    // The first launch, matrix product or graph replay of this call that failed. Without it the stream still
    // synchronizes without an error and the buffers hold what they held before. CallGuard clears it.
    cudaError_t call_error = cudaSuccess;
    // The same for the graph being recorded. end_capture answers for it, and the engine may then repeat the work without a
    // graph.
    cudaError_t capture_error = cudaSuccess;

    // Serializes every exported entry point on one engine handle (recursive: an exported
    // call may invoke another exported call on the same handle).
    std::recursive_mutex call_mu;
};

// Per-call entry guard for exported C ABI functions: locks the handle and binds the calling
// thread to ctx.device_id (cudaSetDevice is per-thread; Python may call from any thread).
// Usage: tfcuda::CallGuard g(eng->ctx); if (!g.ok) { /* ctx.last_error set */ return -1; }
struct CallGuard {
    std::unique_lock<std::recursive_mutex> lock;
    bool ok = false;
    explicit CallGuard(Context& ctx) : lock(ctx.call_mu) {
        cudaError_t ce = cudaSetDevice(ctx.device_id);
        ok = (ce == cudaSuccess);
        ctx.call_error = ctx.capture_error = cudaSuccess;
        if (!ok) ctx.last_error = std::string("cudaSetDevice failed: ") + cudaGetErrorString(ce);
    }
};

// Exported compute entry points: serialize per handle and bind this thread to the handle's device.
#define TFCUDA_GUARD_CALL(ENGINE_PTR, ERR_VAR, ...)                                   \
    tfcuda::CallGuard tf_call_guard_((ENGINE_PTR)->ctx);                               \
    if (!tf_call_guard_.ok) { ERR_VAR = (ENGINE_PTR)->ctx.last_error; return __VA_ARGS__; }

// Lifecycle
bool init_context(Context& ctx, int device_id = 0, size_t lt_workspace_mb = 32);
void destroy_context(Context& ctx);

// Shader resolution via dladdr + env + repo fallback (mirrors tf_metal_core!)
std::string resolve_shader_path(const std::string& filename, const std::string& engine = "");

// NVRTC runtime compilation + persistent disk cache (CUBIN on sm_XX, PTX fallback)
// The compiler works on one thread, for 2 to 20 s in a program with many kernels. With `parts` it gets that many
// programs at a time, each with some of the kernels. Then find_kernel and get_kernel know them all by the module that is
// returned, and cuModuleGetFunction knows only some. Not for a source with variables that the host writes: every
// program has its own.
constexpr int kProgramParts = 8;
CUmodule compile_or_load_module(
    Context& ctx,
    const std::string& cache_tag,
    const std::string& cuda_source,
    const std::vector<std::string>& extra_options = {},
    bool use_fast_math = false,
    std::string* out_cubin_path = nullptr,
    int parts = 1
);

CUfunction find_kernel(const Context& ctx, CUmodule mod, const char* fn_name);  // nullptr if there is none
CUfunction get_kernel(Context& ctx, CUmodule mod, const char* fn_name);         // the same, and leaves an error
bool set_kernel_max_smem(Context& ctx, CUfunction fn, int max_smem_bytes);
bool audit_kernel(CUfunction fn, const char* fn_name, KernelResourceInfo& out);

// The most blocks that CUDA launches along y and along z. Along x it takes 2^31 - 1.
constexpr unsigned kMaxGridYZ = 65535;

struct BlockShape { unsigned x, y; };
// Block for a kernel that finds its column and row through blockDim: 32 columns by 8 rows, or the usual shape of the kernel,
// and fewer columns by more rows once `rows` needs more blocks than y has.
inline BlockShape block_for_rows(int rows, BlockShape b = {32, 8}) {
    while (b.x > 1 && ((unsigned)rows + b.y - 1) / b.y > kMaxGridYZ) b = {b.x / 2, b.y * 2};
    return b;
}

// The most items of a batch for one pass, when a pass takes `limit` of them and `launched(n)` is the size that really runs
// for n items. An engine that rounds a batch up must ask here, because the rounded size can pass a limit that n keeps.
template <class Size>
int largest_part(int limit, Size launched) {
    int n = limit;
    while (n > 1 && launched(n) > limit) --n;
    return n;
}

// Launch helper (CUDA-Graph-capture safe when using ctx.stream!)
bool launch_kernel(
    Context& ctx,
    CUfunction fn,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int shared_mem_bytes,
    void** kernel_params
);

// True when the environment sets `name` to 1 and this GPU has compute capability min_sm (89 = 8.9). A request the
// GPU cannot honour is reported once on stderr and the caller stays at its default precision.
bool precision_opt_in(const Context& ctx, const char* name, int min_sm);

// Registered memory never changes, so the quantized tiers keep packed copies of it, found by address. Release it
// before freeing it: the allocator hands the same address to the next owner. The loaders below do both. An engine that
// keeps CUDA graphs outside ctx must destroy them before it releases weights they read.
void register_weights(Context& ctx, const void* p, size_t bytes);
void release_weights(Context& ctx, const void* p);

// Weight loaders:
//   load_tfw_weights: parses .tfw.json + fast mmap/DMA GPU upload into MappedWeights
//   load_tfw_raw:     low-RSS double-buffered 2x8MB pinned DMA GPU upload into DeviceWeights
bool load_tfw_weights(
    Context& ctx,
    const std::string& tfw_path,
    MappedWeights& out,
    bool keep_host_mmap = false
);
void release_host_mmap(MappedWeights& w);
void free_tfw_weights(MappedWeights& w);

bool load_tfw_raw(Context& ctx, const std::string& tfw_path, DeviceWeights& out);
void free_tfw_raw(DeviceWeights& w);

// BF12 2-plane + CSR exact-FP32 escape list builder from host FP16 matrix [N, K]
bool build_bf12_from_fp16(
    Context& ctx,
    const uint16_t* h_fp16,
    int N, int K,
    BF12Matrix& out
);
void free_bf12_matrix(BF12Matrix& m);

// Unified Row-Major cuBLASLt GEMM with Lever 1 Pinned Per-Shape Autotuner + Disk Cache:
//   C[M, N] = alpha * op(A)[M, K] @ op(B)[K, N] + beta * C[M, N] (+ optional epilogue bias)
//   - Always uses IEEE FP32 accumulation (CUBLAS_COMPUTE_32F or _PEDANTIC) & FP32 split-K reduction!
bool lt_gemm(
    Context& ctx,
    int M, int N, int K,
    bool trans_a, bool trans_b,
    cudaDataType_t dtype_a, const void* A, int lda,
    cudaDataType_t dtype_b, const void* B, int ldb,
    cudaDataType_t dtype_c, void* C, int ldc,
    float alpha = 1.0f, float beta = 0.0f,
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT,
    const void* bias = nullptr,
    cudaDataType_t bias_dtype = CUDA_R_32F,
    int batch_count = 1,
    int64_t stride_a = 0, int64_t stride_b = 0, int64_t stride_c = 0,
    bool pedantic_fp32 = false
);

// Convenience row-major NT wrapper: C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N]
inline bool lt_gemm_nt(
    Context& ctx,
    int M, int N, int K,
    cudaDataType_t dtA, const void* A,
    cudaDataType_t dtB, const void* B,
    cudaDataType_t dtC, void* C,
    float alpha = 1.0f, float beta = 0.0f,
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT,
    const void* bias = nullptr,
    cudaDataType_t bias_dtype = CUDA_R_32F)
{
    return lt_gemm(ctx, M, N, K, false, true, dtA, A, K, dtB, B, K, dtC, C, N,
                   alpha, beta, epilogue, bias, bias_dtype);
}

// Convenience adapter matching the simple row-major FP16 NT GEMM runner pattern
struct LtAdapter {
    Context* ctx = nullptr;
    bool gemm_nt(
        const void* dX, const void* dW, void* dY,
        int M, int N, int K, bool out_f32, float alpha = 1.0f, float beta = 0.0f) const
    {
        return lt_gemm_nt(*ctx, M, N, K,
                          CUDA_R_16F, dX, CUDA_R_16F, dW,
                          out_f32 ? CUDA_R_32F : CUDA_R_16F, dY,
                          alpha, beta);
    }
    void destroy() {}
};

// Check whether cuBLASLt heuristic supports a given epilogue for row-major NT [M, K] @ [N, K]^T -> [M, N]

// C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C with both FP16 operands quantized to FP8, for an engine whose own
// switch asks for it (TF_CUDA_FP8 does the same inside lt_gemm, but only for shapes where it pays off). B must be
// registered weights and the GPU sm_89 or newer. What FP8 cannot take runs in FP16.
bool lt_gemm_nt_fp8(
    Context& ctx,
    int M, int N, int K,
    const void* A, const void* B,
    cudaDataType_t dtype_c, void* C,
    float alpha = 1.0f, float beta = 0.0f);

// Packs B and reserves scratch for a product with exactly M rows, ahead of a graph capture, which can do neither.
// False: FP8 is unavailable.
bool prepare_fp8(Context& ctx, int M, int N, int K, const void* B);

bool can_auto_fp8_gemm(
    const Context& ctx,
    int M, int N, int K,
    bool trans_a, bool trans_b,
    cudaDataType_t dtype_a, cudaDataType_t dtype_b, cudaDataType_t dtype_c,
    const void* B, int lda, int ldb, int ldc,
    float beta, cublasLtEpilogue_t epilogue, int batch_count,
    const void* bias = nullptr, cudaDataType_t bias_dtype = CUDA_R_16F);

bool lt_gemm_nt_supports_epilogue(
    Context& ctx,
    int M, int N, int K,
    cudaDataType_t dtA, cudaDataType_t dtB, cudaDataType_t dtC,
    cublasLtEpilogue_t epilogue);

// Flush newly autotuned cuBLASLt algos to disk cache (~/.cache/tinyfused/tfw/cuda_cache/cublaslt_smXX.bin)
void flush_autotune_cache(Context& ctx);

// Validates <tfw>.json against the byte size of <tfw>: overflow-safe offset + nbytes <=
// file_size for every "offsets"/"tensors" entry, non-negative integers only, total_bytes <=
// file_size. Called by load_tfw_raw / load_tfw_weights before any GPU upload.
bool validate_tfw_manifest(const std::string& json_path, size_t file_size, std::string& err);

// Required manifest lookup: offset for key, or 0 with the first missing key recorded in
// `missing` so create() fails instead of silently reading the start of the weight file.
template <class OffsetMap>
inline uint64_t tfw_require(const OffsetMap& offsets, const std::string& key, std::string& missing) {
    auto it = offsets.find(key);
    if (it != offsets.end()) return (uint64_t)it->second;
    if (missing.empty()) missing = key;
    return 0;
}

// Optional manifest lookup (quantization variants, config-optional tensors): 0 when absent.
template <class OffsetMap>
inline uint64_t tfw_optional(const OffsetMap& offsets, const std::string& key) {
    auto it = offsets.find(key);
    return it != offsets.end() ? (uint64_t)it->second : 0;
}

// CUDA Graph capture / replay helpers
// Copies host memory to the GPU on the engine's stream and waits, so that later kernels on any stream see the data and
// the caller may free it. cudaMemcpy does neither for the engine: it uses the default stream, which a non-blocking
// stream ignores, and may return before the data has landed. Not for use inside a graph capture.
[[nodiscard]] cudaError_t upload(Context& ctx, void* dst, const void* src, size_t bytes);
// FP16 copy of n FP32 values on the GPU, for the fused bias of cuBLASLt. The caller frees it. nullptr when a call
// fails or a value does not fit in FP16.
void* half_copy(Context& ctx, const void* src, size_t n);

// Waits for ctx.stream. Also returns Context::call_error, so an engine may leave single launches unchecked if it reads
// no result before this has returned success.
[[nodiscard]] cudaError_t synchronize(Context& ctx);

// Ends the capture on ctx.stream. A graph that misses a failed launch is destroyed and the error returned: a later call
// would replay it without a sign of the failure. CUDA keeps the error of a lost capture for the calling thread, where the
// next PyTorch operation of the application would raise it. The engine answers without the graph or reports the error
// itself, so it is cleared here.
[[nodiscard]] cudaError_t end_capture(Context& ctx, cudaGraph_t* graph);
cudaError_t launch_graph(Context& ctx, cudaGraphExec_t exec);

bool graph_begin_capture(Context& ctx);
bool graph_end_capture(Context& ctx, uint64_t key);
bool graph_has(const Context& ctx, uint64_t key);
bool graph_launch(Context& ctx, uint64_t key);
// Drops the least recently used graphs beyond max_entries.
void graph_evict_if_over(Context& ctx, size_t max_entries);
void graph_clear(Context& ctx);
// Ends an in-progress capture on ctx.stream (if any) and discards the partial graph, so an
// error mid-capture can never leave the stream stuck in capture mode.
void graph_abort_capture(Context& ctx);

// A device-wide wait anywhere in the process, such as torch.cuda.synchronize(), ends the captures under way. One lost
// capture says nothing about its shape, so an engine captures again until this many have failed.
constexpr int kCaptureTries = 8;

// RAII capture: begin() starts capturing; unless end(key) succeeds, the destructor aborts the
// capture. Every early return / error path between begin and end is therefore safe.
struct GraphCaptureGuard {
    Context& ctx;
    bool active = false;
    explicit GraphCaptureGuard(Context& c) : ctx(c) {}
    bool begin() { active = graph_begin_capture(ctx); return active; }
    bool end(uint64_t key) { active = false; return graph_end_capture(ctx, key); }
    ~GraphCaptureGuard() { if (active) graph_abort_capture(ctx); }
    GraphCaptureGuard(const GraphCaptureGuard&) = delete;
    GraphCaptureGuard& operator=(const GraphCaptureGuard&) = delete;
};

// RAII scope guard that can narrow (never widen) Context::fp8_auto_enabled for a sensitive sub-path
// (e.g., CLAP HTSAT audio) and unconditionally restores the previous state on exit or exception.
struct ScopedFp8Auto {
    Context& ctx;
    bool prev;
    ScopedFp8Auto(Context& c, bool allow) : ctx(c), prev(c.fp8_auto_enabled) {
        ctx.fp8_auto_enabled = prev && allow;
    }
    ~ScopedFp8Auto() { ctx.fp8_auto_enabled = prev; }
    ScopedFp8Auto(const ScopedFp8Auto&) = delete;
    ScopedFp8Auto& operator=(const ScopedFp8Auto&) = delete;
};

// Scope sentinel for hand-rolled Begin/End capture code: when the scope exits, ends and discards
// any capture still active on ctx.stream (exception / early return). No-op after a normal End.
struct CaptureAbortOnExit {
    Context& ctx;
    explicit CaptureAbortOnExit(Context& c) : ctx(c) {}
    ~CaptureAbortOnExit() { graph_abort_capture(ctx); }
    CaptureAbortOnExit(const CaptureAbortOnExit&) = delete;
    CaptureAbortOnExit& operator=(const CaptureAbortOnExit&) = delete;
};

// Queues batches of decoder steps, `most` at the most, until finished(), and waits for them. batch() queues one, and the copy
// of the state that finished() reads. One batch always waits behind the one that runs, so the device does not wait for the host
// and no more than that one is in vain. After an error too nothing is left on the stream: the next request would share its buffers.
template <class Batch, class Finished>
cudaError_t run_batches(Context& ctx, int most, Batch batch, Finished finished) {
    struct Events {
        cudaEvent_t of[2] = {};
        ~Events() { for (cudaEvent_t e : of) if (e) cudaEventDestroy(e); }
    } ends;
    const auto queue = [&]() -> cudaError_t {
        for (cudaEvent_t& e : ends.of) if (cudaError_t err = cudaEventCreateWithFlags(&e, cudaEventDisableTiming)) return err;
        for (int i = 0; i < most; ++i) {
            if (i >= 2) {
                if (cudaError_t err = cudaEventSynchronize(ends.of[i & 1])) return err;
                if (finished()) break;
            }
            if (cudaError_t err = batch()) return err;
            if (cudaError_t err = cudaEventRecord(ends.of[i & 1], ctx.stream)) return err;
        }
        return cudaSuccess;
    };
    const cudaError_t queued = queue(), waited = synchronize(ctx);
    return queued ? queued : waited;
}

// Copies an FP16 matrix [N, K] from rows to the layout of tf_project_tiles, or back. `retile` is the engine's kernel around
// tf_retile, `tail` the buffer for the last N % 16 rows. src and dst must differ.
inline cudaError_t copy_tiles(Context& ctx, CUfunction retile, const void* src, void* dst, void* tail, int N, int K, int to_tiles) {
    void* a[] = { &src, &dst, &tail, &N, &K, &to_tiles };
    const unsigned blocks = (unsigned)(((size_t)N * (K / 2) + 255) / 256);
    return cuLaunchKernel(retile, blocks, 1, 1, 256, 1, 1, 0, (CUstream)ctx.stream, a, nullptr) == CUDA_SUCCESS ? cudaSuccess : cudaErrorLaunchFailure;
}

// The same in place, through a scratch buffer of at least 16 rows.
inline cudaError_t retile_in_place(Context& ctx, CUfunction retile, void* w, void* tail, int N, int K, int to_tiles, void* scratch, size_t scratch_bytes) {
    const size_t row_bytes = (size_t)K * 2;
    const int step = (int)(scratch_bytes / row_bytes) & ~15;
    for (int row = 0; row < N; row += step) {
        const int rows = std::min(step, N - row);
        void* at = (uint8_t*)w + row * row_bytes;
        if (cudaError_t err = cudaMemcpyAsync(scratch, at, rows * row_bytes, cudaMemcpyDeviceToDevice, ctx.stream)) return err;
        if (cudaError_t err = copy_tiles(ctx, retile, scratch, at, tail, rows, K, to_tiles)) return err;
    }
    return cudaSuccess;
}

// The kernels around tf_survey12 (matrix, pairs, top, finer) and tf_pack12 (src, dst, N, K, power, order) of an engine.
struct Pack12 { CUfunction survey, pack; };

inline cudaError_t launch_threads(Context& ctx, CUfunction f, size_t threads, void** args) {
    return cuLaunchKernel(f, (unsigned)((threads + 255) / 256), 1, 1, 256, 1, 1, 0, (CUstream)ctx.stream, args, nullptr) == CUDA_SUCCESS ? cudaSuccess : cudaErrorLaunchFailure;
}

// Sets `scale` to what undoes the power of two that brings an FP16 matrix [N, K] into the 12 bits of tf_pack12, or to 0 if its
// values or its size need more. Waits for the device. scratch: 8 bytes.
inline cudaError_t survey12(Context& ctx, Pack12 fn, const void* w, int N, int K, void* scratch, float& scale) {
    scale = 0.0f;
    if (N % 16 || K % 64) return cudaSuccess;
    unsigned found[2] = {0, 0};
    int pairs = (int)((size_t)N * K / 2);
    void *finer = (uint8_t*)scratch + 4, *a[] = { &w, &pairs, &scratch, &finer };
    if (cudaError_t err = cudaMemsetAsync(scratch, 0, sizeof(found), ctx.stream)) return err;
    if (cudaError_t err = launch_threads(ctx, fn.survey, (size_t)pairs, a)) return err;
    if (cudaError_t err = cudaMemcpyAsync(found, scratch, sizeof(found), cudaMemcpyDeviceToHost, ctx.stream)) return err;
    if (cudaError_t err = cudaStreamSynchronize(ctx.stream)) return err;
    if (!found[1] && found[0] >= 0x400 && found[0] < 0x7c00) scale = std::ldexp(1.0f, (int)(found[0] >> 10) - 15);
    return cudaSuccess;
}

// Stores an FP16 matrix that was BF16 in 12 bits per value. dst must not overlap src. order: for the engine's kernel.
inline cudaError_t pack12(Context& ctx, Pack12 fn, const void* src, void* dst, int N, int K, int order, void* scratch, float& scale) {
    if (cudaError_t err = survey12(ctx, fn, src, N, K, scratch, scale)) return err;
    if (scale == 0.0f) return cudaSuccess;
    float power = 1.0f / scale;
    void* a[] = { &src, &dst, &N, &K, &power, &order };
    return launch_threads(ctx, fn.pack, (size_t)N / 16 * (K / 64) * 32, a);
}

// The same in place, if it can be done. An order other than 0 needs a scratch buffer for the whole matrix, 0 at least 16 rows.
inline cudaError_t pack12_in_place(Context& ctx, Pack12 fn, void* w, int N, int K, int order, void* scratch, size_t scratch_bytes, float& scale) {
    if (cudaError_t err = survey12(ctx, fn, w, N, K, scratch, scale)) return err;
    if (scale == 0.0f) return cudaSuccess;
    float power = 1.0f / scale;
    const size_t row_bytes = (size_t)K * 2;
    const int step = order ? N : (int)(scratch_bytes / row_bytes) & ~15;
    for (int row = 0; row < N; row += step) {
        int rows = std::min(step, N - row);
        void *to = (uint8_t*)w + row * (row_bytes / 4 * 3), *a[] = { &scratch, &to, &rows, &K, &power, &order };
        if (cudaError_t err = cudaMemcpyAsync(scratch, (uint8_t*)w + row * row_bytes, rows * row_bytes, cudaMemcpyDeviceToDevice, ctx.stream)) return err;
        if (cudaError_t err = launch_threads(ctx, fn.pack, (size_t)rows / 16 * (K / 64) * 32, a)) return err;
    }
    return cudaSuccess;
}

// =========================================================================
// Zero-copy device-pointer ABI (PyTorch / CuPy / DLPack tensors in, no PCIe round trip)
// =========================================================================
// An externally owned (borrowed) device buffer plus the stream the caller orders its work on. Typical use from
// Python:
//   eng.run(x.data_ptr(), x.numel() * x.element_size(), torch.cuda.current_stream().cuda_stream)
// -> make_device_span(...) validates it once at the boundary, then kernels read / write the caller's memory
// directly on that stream (no D2H / H2D copies, no extra synchronisation: stream order is the caller's). The caller
// owns the memory and must keep it alive until the work queued on `stream` has completed.
struct DeviceSpan {
    void* ptr = nullptr;
    size_t bytes = 0;
    int device = -1;
    cudaStream_t stream = nullptr;   // nullptr = legacy default stream (handle 0)
    template <class T> T* as() const { return static_cast<T*>(ptr); }
    template <class T> size_t count() const { return bytes / sizeof(T); }
};

// Validates an external device pointer + stream handle and fills `out`. Checks, in order:
//   - align is a power of two; ptr % align == 0; ptr != 0 unless bytes == 0
//   - cudaPointerGetAttributes: device or managed memory (host / unregistered pointers are rejected: they
//     would silently force a PCIe access or fault) owned by `expected_device` (-1: the current device). The
//     runtime error state is cleared after the query, whatever it returned.
//   - cuMemGetAddressRange: [ptr, ptr + bytes) lies inside ONE allocation (overflow-safe)
//   - stream: 0 / cudaStreamLegacy / cudaStreamPerThread, or a stream of the device's current (primary) context
//     (cuStreamGetCtx) -- the context PyTorch uses. Checked for empty spans too (ptr == 0, bytes == 0 describes
//     no memory on `expected_device`, or the current device when -1).
// On success binds the calling thread to the span's device (cudaSetDevice); on failure the previously current
// device is restored. Never copies, never synchronises.
bool make_device_span(uintptr_t ptr, size_t bytes, size_t align, uintptr_t stream_handle, int expected_device,
                      DeviceSpan& out, std::string& err);

// Typed borrowed view: `count` elements of T, aligned to alignof(T) (or a stricter power of two).
template <class T>
struct DeviceSpanT {
    T* data = nullptr;
    size_t count = 0;
    int device = -1;
    cudaStream_t stream = nullptr;
};
template <class T>
bool make_device_span_t(uintptr_t ptr, size_t count, uintptr_t stream_handle, int expected_device,
                        DeviceSpanT<T>& out, std::string& err, size_t align = alignof(T)) {
    out = DeviceSpanT<T>{};
    if (align < alignof(T)) { err = "alignment below the element type's"; return false; }
    if (count > SIZE_MAX / sizeof(T)) { err = "element count overflows the byte size"; return false; }
    DeviceSpan raw;
    if (!make_device_span(ptr, count * sizeof(T), align, stream_handle, expected_device, raw, err)) return false;
    out.data = raw.as<T>();
    out.count = count;
    out.device = raw.device;
    out.stream = raw.stream;
    return true;
}

// =========================================================================
// Checked launchers for the shared fused kernels (tf_cuda_common.cuh / tf_transformer_dec_cuda.cuh)
// =========================================================================
// Byte-for-byte mirrors of the kernel parameter structs. Each launcher validates the whole launch (shape, 64-bit
// extents, grid / block limits, shared memory, scratch, pointer alignment) and returns false with a reason in
// `err`, launching nothing, when anything is off. Kernels are looked up by the caller (cuModuleGetFunction) from
// a module compiled with the matching header (the fused norm needs -DTF_CUDA_CORE_FUSED_NORM=1).
struct FusedNormParams { int32_t M, D; float eps; int32_t has_bias; };
struct QkvRopeParams { int32_t B, S, Hq, Hkv, D, rope_dims, max_seq, pos_offset, interleaved; float log2_theta; };
struct GqaDecodeParams { int32_t B, Hq, Hkv, Skv, max_seq, n_splits, split_len; float scale_log2; };
static_assert(sizeof(FusedNormParams) == 16, "FusedNormParams must match TfFusedNormParams");
static_assert(sizeof(QkvRopeParams) == 40, "QkvRopeParams must match the kernel struct");
static_assert(sizeof(GqaDecodeParams) == 32, "GqaDecodeParams must match the kernel struct");

// tf_core_fused_residual_{layernorm,rmsnorm}_f16: one block of `block` threads (multiple of 32, 32..1024) per row.
// b may be null when has_bias == 0. h may alias x or residual.
bool launch_fused_residual_norm(CUfunction fn, const float* x, const float* residual, const float* w, const float* b,
                                float* h, void* y_half, const FusedNormParams& p, int block, cudaStream_t stream,
                                std::string& err);

// tf_dec_qkv_rope_kv_scatter: any D >= 1, even rope_dims <= D; B * S == 0 launches nothing and succeeds.
bool launch_qkv_rope_scatter(CUfunction fn, const void* qkv, void* q, void* k_cache, void* v_cache,
                             const QkvRopeParams& p, cudaStream_t stream, std::string& err);

// tf_dec_gqa_decode_d{64,128} (+ tf_dec_gqa_combine when p.n_splits > 1). Q [B, Hq, D], K / V [B, Hkv, max_seq, D]
// (16 B aligned), Out [B, Hq, D] half. n_splits > 1 needs scratch of gqa_scratch_bytes(p, D) bytes (8 B aligned).
// p.split_len == 0 picks ceil(Skv / n_splits). Skv == 0 writes zeros.
size_t gqa_scratch_bytes(const GqaDecodeParams& p, int D);
bool launch_gqa_decode(CUfunction decode, CUfunction combine, int D, const void* Q, const void* K, const void* V,
                       void* Out, void* scratch, size_t scratch_bytes, GqaDecodeParams p, cudaStream_t stream,
                       std::string& err);

// Shared Ampere/Turing Tensor Core FlashAttention-2 dispatcher for engines including tf_cnn_core.cuh.
struct CnnFa2 {
    CUfunction hd32 = nullptr, hd48 = nullptr, hd64 = nullptr, hd80 = nullptr;
    CUfunction hd96 = nullptr, hd128 = nullptr, hd160 = nullptr, generic = nullptr;

    void load(CUmodule mod);
    void run(Context& ctx, const void* Q, const void* K, const void* V, void* Out,
             int B, int Sq, int Sk, int H, int Hkv, int Dh, int is_causal, float scale) const;
};

// Utilities
uint64_t fnv1a64(const void* data, size_t len);
uint64_t fnv1a64_str(const std::string& s);
bool read_text_file(const std::string& path, std::string& out);
std::string read_text_file_str(const std::string& path);

} // namespace tfcuda

// =========================================================================
// 5. Shared C Probe ABI (exported by every libtf_<engine>_cuda.so!)
// =========================================================================
extern "C" {
const char* tf_cuda_core_device_name(void);
int         tf_cuda_core_sm_version(void);
int         tf_cuda_core_has_bf16(void);
int         tf_cuda_core_probe_cuda(void);
// The features this build left out on purpose, separated by spaces.
const char* tf_cuda_core_left_out(void);
const char* tf_cuda_core_resolve_shader(const char* filename, const char* engine_or_null);
int         tf_cuda_core_compile_cuh_files(
    const char** paths,
    int count,
    const char** extra_opts,
    int opt_count,
    char* err_buf,
    int err_buf_len);
// Validates <tfw_path>.json against the size of <tfw_path>: 1 = valid, 0 = reason in err_buf.
int         tf_cuda_core_validate_tfw(const char* tfw_path, char* err_buf, int err_buf_len);
void        tf_cuda_core_set_autotune(int enabled);
// Reports only the switch: tf_cuda_core_set_autotune, or else TF_CUDA_AUTOTUNE. 0 does not mean that no engine
// tunes: an engine with tfcuda::Context::autotune_default tunes while neither of the two is set.
int         tf_cuda_core_get_autotune(void);
// tfcuda::make_device_span as a C probe: 1 = the device pointer / stream are usable zero-copy, else 0 with the
// reason in err_buf. ptr and stream are integers so ctypes can pass tensor.data_ptr() / cuda_stream directly.
int         tf_cuda_core_check_device_span(unsigned long long ptr, unsigned long long bytes, unsigned long long align,
                                           unsigned long long stream, int expected_device, char* err_buf, int err_buf_len);
// Official PEP 699 CPython 3.12+ dict/type watcher & fast module-vars/tensor validator (all resolved via dlsym).
int                tf_cuda_core_pywatch_init(void);
unsigned long long tf_cuda_core_pywatch_gen(void);
int                tf_cuda_core_pywatch_dict(void* dict_obj);
int                tf_cuda_core_pywatch_type(void* type_obj);
int                tf_cuda_core_pywatch_check_vars(void* modules_list, void* types_list, void* vars_list);
int                tf_cuda_core_pywatch_check_tensors(
    void* tensors_list, void* types_list, void* fns_list, void* expected_lists);
int                tf_cuda_core_pywatch_calibrate_tensors(
    void* probes_list, unsigned long long ptr0, unsigned long long ptr_f32, int basicsize);
unsigned long long tf_cuda_core_pywatch_make_tensor_watch(void* tensors_list, void* types_list);
int                tf_cuda_core_pywatch_check_tensor_watch(unsigned long long handle);
void               tf_cuda_core_pywatch_free_tensor_watch(unsigned long long handle);
unsigned long long tf_cuda_core_pywatch_make_model_watch(
                       void* layers, void* types, void* attributes, void* lists, void* sets, void* functions, void* codes);
int                tf_cuda_core_pywatch_check_model_watch(
                       unsigned long long handle, unsigned long long tensors, unsigned long long gen);
void               tf_cuda_core_pywatch_free_model_watch(unsigned long long handle);
// Single-launch GPU weight fingerprint for inference-mode tensors (192-bit byte-exact hash on active stream).
unsigned long long tf_cuda_core_fp_create(
    const unsigned long long* ptrs, const unsigned long long* nbytes, int count, unsigned long long stream);
int                tf_cuda_core_fp_check(unsigned long long handle, unsigned long long stream);
// The same in two halves, so that an engine can run behind the hash: start queues it on the stream and returns a
// ticket (0 = failed), finish waits and answers 1 = unchanged, 0 = changed, -1 = failed. A caller must throw its
// result away unless the answer is 1. The weights are read where start stands in the stream. Finish every ticket.
unsigned long long tf_cuda_core_fp_start(unsigned long long handle, unsigned long long stream);
int                tf_cuda_core_fp_finish(unsigned long long handle, unsigned long long ticket);
void               tf_cuda_core_fp_free(unsigned long long handle);
}
