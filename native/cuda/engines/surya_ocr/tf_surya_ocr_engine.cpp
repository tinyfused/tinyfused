// SPDX-License-Identifier: MIT
#include "tf_cuda_core.h"
#include "tf_surya_ocr_ops.h"

#include <cstdlib>
#include <memory>
#include <unordered_map>
#include <vector>

namespace {
thread_local std::string error;
constexpr char kPreamble[] = R"CUDA(
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define SURYA_FN __device__ __forceinline__
#define SURYA_RO const
#define SURYA_RW
#define SURYA_INFINITY __int_as_float(0x7f800000)
)CUDA";
constexpr char kEntry[] = R"CUDA(
extern "C" __global__ void surya_op(float* arena, const float* weights, SuryaOp p) {
    surya_run(arena, weights, p, int(blockIdx.x * blockDim.x + threadIdx.x));
}
extern "C" __global__ void surya_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = __float2half_rn(src[i]);
}
)CUDA";

struct Engine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    CUfunction op = nullptr;
    CUfunction cast_f16 = nullptr;
    float* arena = nullptr;
    size_t capacity = 0;
    void* act_f16 = nullptr;
    size_t act_f16_cap = 0;
    void* w_f16_pool = nullptr;
    size_t w_f16_bytes = 0;
    std::unordered_map<uint64_t, size_t> w_f16_off;
    bool use_fp16_gemm = false;
    bool use_tf32_gemm = false;
    bool graph_ready = false;
    std::vector<SuryaOp> commands;

    ~Engine() {
        if (ctx.cu_ctx) cudaSetDevice(ctx.device_id);
        tfcuda::graph_clear(ctx);
        if (act_f16) cudaFree(act_f16);
        free_fp16_weights();
        if (arena) cudaFree(arena);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    void free_fp16_weights() {
        tfcuda::release_weights(ctx, w_f16_pool);
        cudaFree(w_f16_pool);
        w_f16_pool = nullptr;
        w_f16_bytes = 0;
    }

    bool prepare_fp16_weights(const std::vector<SuryaOp>& plan) {
        if (!use_fp16_gemm) return true;
        w_f16_off.clear();
        size_t max_act = 0, total_w = 0;
        std::vector<std::pair<SuryaOp, size_t>> to_pack;
        for (const SuryaOp& p : plan) {
            if (p.code != SuryaLinear) continue;
            max_act = std::max(max_act, (size_t)p.rows * (size_t)p.inner * 2);
            uint64_t key = ((uint64_t)(uint32_t)p.weight << 32) | (uint64_t)((uint32_t)p.channels * (uint32_t)p.inner);
            if (w_f16_off.find(key) == w_f16_off.end()) {
                size_t bytes = ((size_t)p.channels * (size_t)p.inner * 2 + 255) & ~size_t(255);
                w_f16_off[key] = total_w;
                to_pack.push_back({p, total_w});
                total_w += bytes;
            }
        }
        if (max_act > act_f16_cap) {
            void* fresh = nullptr;
            if (cudaMalloc(&fresh, std::max(max_act, (size_t)256)) != cudaSuccess) {
                error = "Failed to allocate Surya FP16 activation buffer"; return false;
            }
            if (act_f16) cudaFree(act_f16);
            act_f16 = fresh;
            act_f16_cap = std::max(max_act, (size_t)256);
        }
        if (total_w > 0) {
            free_fp16_weights();
            if (cudaMalloc(&w_f16_pool, total_w) != cudaSuccess) {
                error = "Failed to allocate Surya FP16 weight pool"; return false;
            }
            w_f16_bytes = total_w;
            for (const auto& item : to_pack) {
                const SuryaOp& p = item.first;
                const void* src = weights.at((size_t)p.weight * sizeof(float));
                void* dst = static_cast<uint8_t*>(w_f16_pool) + item.second;
                int n = p.channels * p.inner;
                void* a[] = {&src, &dst, &n};
                if (!tfcuda::launch_kernel(ctx, cast_f16, (unsigned)((n + 255) / 256), 1, 1, 256, 1, 1, 0, a)) {
                    error = ctx.last_error; return false;
                }
            }
            cudaStreamSynchronize(ctx.stream);
            tfcuda::register_weights(ctx, w_f16_pool, w_f16_bytes);
        }
        return true;
    }

    bool configure(const SuryaOp* plan, int count, int size) {
        if (!plan || count <= 0 || count > 4096 || size <= 0 || size > (1 << 29)) {
            error = "Invalid Surya execution plan"; return false;
        }
        for (int i = 0; i < count; ++i) {
            if (!surya_valid(plan[i], size, weights.size_bytes / sizeof(float))) {
                error = "Invalid Surya operation " + std::to_string(i); return false;
            }
        }
        std::vector<SuryaOp> ready(plan, plan + count);
        tfcuda::graph_clear(ctx);
        graph_ready = false;
        if ((size_t)size > capacity) {
            float* fresh = nullptr;
            if (cudaMalloc((void**)&fresh, (size_t)size * sizeof(float)) != cudaSuccess) {
                error = "Failed to allocate CUDA scratch"; return false;
            }
            if (arena) cudaFree(arena);
            arena = fresh;
            capacity = size;
        }
        commands.clear();  // the old plan does not match the weights that are packed next
        if (!prepare_fp16_weights(ready)) return false;
        commands = std::move(ready);
        return true;
    }

    bool dispatch_commands() {
        const void* w = weights.at(0);
        for (SuryaOp p : commands) {
            if (p.code == SuryaLinear) {
                if (use_fp16_gemm && w_f16_pool) {
                    const void* src = arena + p.x;
                    int n = p.rows * p.inner;
                    void* ca[] = {&src, &act_f16, &n};
                    if (!tfcuda::launch_kernel(ctx, cast_f16, (unsigned)((n + 255) / 256), 1, 1, 256, 1, 1, 0, ca))
                        return false;
                    uint64_t key = ((uint64_t)(uint32_t)p.weight << 32) | (uint64_t)((uint32_t)p.channels * (uint32_t)p.inner);
                    const void* w16 = static_cast<const uint8_t*>(w_f16_pool) + w_f16_off.at(key);
                    if (!tfcuda::lt_gemm_nt(ctx, p.rows, p.channels, p.inner, CUDA_R_16F, act_f16,
                                            CUDA_R_16F, w16, CUDA_R_32F, arena + p.dst))
                        return false;
                } else {
                    if (!tfcuda::lt_gemm(ctx, p.rows, p.channels, p.inner, false, true,
                                         CUDA_R_32F, arena + p.x, p.inner,
                                         CUDA_R_32F, weights.at((size_t)p.weight * sizeof(float)), p.inner,
                                         CUDA_R_32F, arena + p.dst, p.channels,
                                         1.0f, 0.0f, CUBLASLT_EPILOGUE_DEFAULT, nullptr, CUDA_R_16F,
                                         1, 0, 0, 0, !use_tf32_gemm))
                        return false;
                }
            } else {
                void* args[] = {&arena, &w, &p};
                if (!tfcuda::launch_kernel(ctx, op, (unsigned)(p.count + 255) / 256, 1, 1, 256, 1, 1, 0, args))
                    return false;
            }
        }
        return true;
    }

    bool detect(const float* input, int in_count, int in_offset, float* output, int out_count, int out_offset) {
        if (!input || !output || commands.empty() || !surya_range(in_offset, in_count, capacity) ||
                !surya_range(out_offset, out_count, capacity)) {
            error = "Invalid Surya detection input or output"; return false;
        }
        bool ok = cudaMemcpyAsync(arena + in_offset, input, (size_t)in_count * sizeof(float),
                                  cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess;
        if (ok) {
            if (!tfcuda::graph_has(ctx, 1)) {
                if (!graph_ready) {
                    // Warm up cuBLASLt plans & lazy FP8 weight caches before stream capture
                    ok = dispatch_commands();
                    if (ok && cudaStreamSynchronize(ctx.stream) == cudaSuccess) graph_ready = true;
                } else {
                    tfcuda::GraphCaptureGuard cap(ctx);
                    if (cap.begin() && dispatch_commands() && cap.end(1)) {
                        ok = tfcuda::graph_launch(ctx, 1);
                    } else {
                        ok = dispatch_commands();
                    }
                }
            } else {
                ok = tfcuda::graph_launch(ctx, 1);
            }
        }
        if (ok) ok = cudaMemcpyAsync(output, arena + out_offset, (size_t)out_count * sizeof(float),
                                      cudaMemcpyDeviceToHost, ctx.stream) == cudaSuccess;
        const cudaError_t status = cudaStreamSynchronize(ctx.stream);
        if (status != cudaSuccess) error = cudaGetErrorString(status);
        else if (!ok) error = ctx.last_error.empty() ? "CUDA Surya dispatch or copy failed" : ctx.last_error;
        return ok && status == cudaSuccess;
    }
};
}

extern "C" {
const char* tf_surya_ocr_last_error() { return error.c_str(); }

void* tf_surya_ocr_create(const char* path) {
    try {
        auto e = std::make_unique<Engine>();
        if (!path || !*path) { error = "Missing Surya weight path"; return nullptr; }
        if (!tfcuda::init_context(e->ctx, 0, 32) || !tfcuda::load_tfw_raw(e->ctx, path, e->weights)) {
            error = e->ctx.last_error; return nullptr;
        }
        const char* ef16 = std::getenv("TF_SURYA_FP16");
        e->use_fp16_gemm = (ef16 && ef16[0] == '1') || e->ctx.fp8_auto_enabled;
        e->use_tf32_gemm = tfcuda::precision_opt_in(e->ctx, "TF_SURYA_TF32", 80) && e->ctx.tf32_optin_enabled;
        auto mod = tfcuda::compile_or_load_module(e->ctx, "surya_segformer_v2", std::string(kPreamble) + kSuryaOps + kEntry, {}, false);
        if (mod) {
            e->op = tfcuda::get_kernel(e->ctx, mod, "surya_op");
            e->cast_f16 = tfcuda::get_kernel(e->ctx, mod, "surya_f32_to_f16");
        }
        if (!e->op || !e->cast_f16) { error = e->ctx.last_error; return nullptr; }
        return e.release();
    } catch (const std::exception& e) { error = e.what(); return nullptr; }
}

void tf_surya_ocr_destroy(void* engine) { delete static_cast<Engine*>(engine); }

int tf_surya_ocr_configure(void* engine, const SuryaOp* plan, int count, int capacity) {
    auto* e = static_cast<Engine*>(engine);
    if (!e) { error = "Missing Surya engine"; return -1; }
    TFCUDA_GUARD_CALL(e, error, -1)
    try { return e->configure(plan, count, capacity) ? 0 : -1; }
    catch (const std::exception& ex) { error = ex.what(); return -1; }
}

int tf_surya_ocr_detect(void* engine, const float* x, int n, int src, float* y, int m, int dst) {
    auto* e = static_cast<Engine*>(engine);
    if (!e) { error = "Missing Surya engine"; return -1; }
    TFCUDA_GUARD_CALL(e, error, -1)
    try { return e->detect(x, n, src, y, m, dst) ? 0 : -1; }
    catch (const std::exception& ex) { error = ex.what(); return -1; }
}
}

#include "tf_surya_rec2_cuda.h"
