// SPDX-License-Identifier: Apache-2.0
#include "tf_cuda_core.h"
#include "engines/tf_rf_detr_model.h"
#include "engines/tf_rf_detr_gpu.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>

namespace {
using namespace tfrf;
thread_local std::string last_error;

struct Json {
    const tfcuda::JsonVal* value;
    bool present() const { return value != nullptr; }
    bool object() const { return value && value->type == tfcuda::JsonVal::J_OBJ; }
    bool array() const { return value && value->type == tfcuda::JsonVal::J_ARR; }
    Json get(const std::string& k) const { return {value ? value->get(k) : nullptr}; }
    std::string str() const { return value ? value->as_str() : ""; }
    uint64_t uint() const { return value && value->has_u64 ? value->uval : UINT64_MAX; }
    double number() const { return value ? value->as_double() : 0.0; }
    std::vector<std::string> keys() const {
        std::vector<std::string> out;
        for (const auto& entry : value->oval) out.push_back(entry.first);
        return out;
    }
    std::vector<Json> items() const {
        std::vector<Json> out;
        for (const auto& item : value->aval) out.push_back({&item});
        return out;
    }
};

constexpr const char* prelude = R"CUDA(
#include <cuda_fp16.h>
#ifndef INFINITY
#define INFINITY (__int_as_float(0x7f800000))
#endif
#define RF_FN __device__ __forceinline__
#define RF_IN const
#define RF_OUT
#define RF_LOCAL
#define RF_FUSE_CONV_BIAS 1
#define RF_SUM(x) rf_reduce_sum(x)
#define RF_MAX(x) rf_reduce_max(x)
#define RF_SHUFFLE(x, lane) __shfl_sync(0xffffffffu, x, lane)
#define RF_BARRIER() __syncthreads()

RF_FN float rf_reduce_sum(float v) {
    for (int step = 16; step; step /= 2) v += __shfl_xor_sync(0xffffffffu, v, step);
    return v;
}
RF_FN float rf_reduce_max(float v) {
    for (int step = 16; step; step /= 2) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, step));
    return v;
}

RF_FN float4 rf_make4(float x, float y, float z, float w) { return make_float4(x, y, z, w); }
RF_FN float4 rf_half4(const half* x) {
    float2 lo = __half22float2(__ldg(reinterpret_cast<const half2*>(x)));
    float2 hi = __half22float2(__ldg(reinterpret_cast<const half2*>(x + 2)));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}
RF_FN float4 rf_float4(const float* x) { return __ldg(reinterpret_cast<const float4*>(x)); }
RF_FN void rf_put4(half* x, float4 v) {
    reinterpret_cast<half2*>(x)[0] = __floats2half2_rn(v.x, v.y);
    reinterpret_cast<half2*>(x)[1] = __floats2half2_rn(v.z, v.w);
}
RF_FN void rf_copy4(half* x, const half* y) {
    *reinterpret_cast<uint2*>(x) = __ldg(reinterpret_cast<const uint2*>(y));
}
)CUDA";

void check(cudaError_t status, const char* action) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
}

class CudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    Manifest manifest;
    std::unique_ptr<Schedule> schedule;
    std::array<void*, 4> buffers{};
    std::array<CUfunction, KernelCount> kernels{};
    std::array<CUfunction, 3> flash_mma{};
    std::array<CUfunction, 2> flash_block{};
    std::array<CUfunction, 3> norm_wide{};
    CUfunction exact_flash = nullptr, gelu = nullptr;
    void* accumulator = nullptr;
    // cuBLASLt wants the bias in the type of the output. The weight file holds FP16 only.
    float* wide_bias = nullptr;
    std::map<size_t, size_t> wide_offsets;
    size_t input_capacity = 0;
    bool warmed = false, use_graph = true;
    bool use_mma = false, scalar_flash = false;
    Pacer pacer;

public:
    ~CudaEngine() {
        if (!ctx.stream) return;
        cudaSetDevice(ctx.device_id);
        cudaStreamSynchronize(ctx.stream);
        tfcuda::graph_clear(ctx);
        tfcuda::flush_autotune_cache(ctx);
        for (size_t i = 0; i < buffers.size(); ++i)
            if (i != Weight && buffers[i]) cudaFree(buffers[i]);
        if (accumulator) cudaFree(accumulator);
        if (wide_bias) cudaFree(wide_bias);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        require(path && *path && device >= 0, "RF-DETR CUDA requires a weight path and a valid device");
        tfcuda::JsonVal json;
        std::string error;
        if (!tfcuda::parse_json_file(std::string(path) + ".json", json, error))
            throw std::runtime_error(error);
        const size_t size = std::filesystem::file_size(path);
        manifest = read_manifest(Json{&json}, size, [&](size_t off, size_t bytes) {
            return off <= size && bytes <= size - off;
        });
        schedule = std::make_unique<Schedule>(manifest);
        if (!tfcuda::init_context(ctx, device)) throw std::runtime_error(ctx.last_error);
        if (!tfcuda::load_tfw_raw(ctx, path, weights)) throw std::runtime_error(ctx.last_error);
        for (const auto& [name, span] : manifest.tensors)
            require(weights.range_ok(span.offset, span.bytes), "Invalid RF-DETR tensor: " + name);
        require(weights.size_bytes == size, "RF-DETR weights changed while being loaded");
        buffers[Weight] = weights.d_ptr;
        check(cudaMalloc(&buffers[Scratch], schedule->scratch), "Allocate RF-DETR scratch");
        check(cudaMalloc(&buffers[Output], schedule->output_bytes), "Allocate RF-DETR output");
        size_t max_gemm = 0;
        for (const auto& op : schedule->ops)
            if (op.kernel == Gemm && op.p.v[3] != Float)
                max_gemm = std::max(max_gemm, size_t(op.p.v[0]) * op.p.v[1]);
        check(cudaMalloc(&accumulator, max_gemm * sizeof(float)), "Allocate RF-DETR GEMM accumulator");

        std::string shader_path = shader && *shader ? shader : tfcuda::resolve_shader_path("tf_rf_detr.cu", "rf_detr");
        std::ifstream file(shader_path);
        require(bool(file), "Unable to read tf_rf_detr.cu");
        std::string source((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        CUmodule mod = tfcuda::compile_or_load_module(ctx, "rf_detr", std::string(prelude) +
                                                     tf_rf_detr_gpu_source + source);
        if (!mod) throw std::runtime_error(ctx.last_error);
        for (size_t i = 0; i < kernels.size(); ++i) {
            if (i == Gemm) continue;
            kernels[i] = tfcuda::get_kernel(ctx, mod, kernel_names[i]);
            if (!kernels[i]) throw std::runtime_error(ctx.last_error);
        }
        const char* disable = std::getenv("TF_RF_DETR_CUDA_DISABLE_GRAPHS");
        use_graph = !disable || std::strcmp(disable, "1") != 0;
        const char* mma = std::getenv("TF_RF_DETR_FLASH_MMA");

        const char* scalar = std::getenv("TF_RF_DETR_SCALAR_FLASH");
        scalar_flash = (mma && std::strcmp(mma, "0") == 0) ||
                       (scalar && std::strcmp(scalar, "1") == 0);
        use_mma = !scalar_flash && ctx.cc_major >= 7;
        exact_flash = tfcuda::get_kernel(ctx, mod, "rf_flash_exact");
        if (!exact_flash) throw std::runtime_error(ctx.last_error);
        if (use_mma) {
            for (size_t i = 0; i < flash_mma.size(); ++i) {
                const std::string name = "rf_flash_" + std::to_string(32 << i);
                flash_mma[i] = tfcuda::get_kernel(ctx, mod, name.c_str());
                if (!flash_mma[i]) throw std::runtime_error(ctx.last_error);
            }
        }
        if (use_mma && ctx.sm_arch >= 80) {
            for (size_t i = 0; i < flash_block.size(); ++i) {
                const std::string name = "rf_flash_block_" + std::to_string(32 << i);
                flash_block[i] = tfcuda::get_kernel(ctx, mod, name.c_str());
                if (!flash_block[i]) throw std::runtime_error(ctx.last_error);
            }
        }
        for (size_t i = 0; i < norm_wide.size(); ++i) {
            const std::string name = "rf_norm_wide_" + std::to_string(i + 1);
            norm_wide[i] = tfcuda::get_kernel(ctx, mod, name.c_str());
            if (!norm_wide[i]) throw std::runtime_error(ctx.last_error);
        }
        gelu = tfcuda::get_kernel(ctx, mod, "rf_gelu");
        CUfunction widen = tfcuda::get_kernel(ctx, mod, "rf_widen");
        if (!gelu || !widen) throw std::runtime_error(ctx.last_error);
        size_t count = 0;
        for (const auto& op : schedule->ops)
            if (op.kernel == Gemm && op.p.v[3] == Float && op.p.v[4] != GemmBeforeConvNorm &&
                wide_offsets.try_emplace(op.args[3].offset, count).second)
                count += tfcommon::tfw_align_up(size_t(op.p.v[1]), 64);
        check(cudaMalloc(&wide_bias, count * sizeof(float)), "Allocate RF-DETR FP32 biases");
        for (const auto& op : schedule->ops) {
            if (op.kernel != Gemm || op.p.v[3] != Float || op.p.v[4] == GemmBeforeConvNorm) continue;
            Params p;
            p.work = op.p.v[1];
            launch(widen, p, {wide_bias + wide_offsets.at(op.args[3].offset), pointer(op.args[3])}, 128, 128);
        }
    }

    void run(const void* image, int h, int w, int dtype, int interactive, float* logits, float* boxes) {
        size_t bytes = input_bytes(image, h, w, dtype, logits, boxes, interactive);
        tfcuda::CallGuard guard(ctx);
        if (!guard.ok) throw std::runtime_error(ctx.last_error);
        if (bytes > input_capacity) {
            tfcuda::graph_clear(ctx);
            void* new_input = nullptr;
            check(cudaMalloc(&new_input, bytes), "Allocate RF-DETR input");
            if (buffers[Input]) cudaFree(buffers[Input]);
            buffers[Input] = new_input;
            input_capacity = bytes;
        }
        pacer.frame(interactive != 0);
        const uint64_t key = (uint64_t(h) << 16) | (uint64_t(w) << 1) | uint64_t(dtype);
        try {
            check(cudaMemcpyAsync(buffers[Input], image, bytes, cudaMemcpyHostToDevice, ctx.stream),
                  "Upload RF-DETR image");
            if (interactive || !warmed || !use_graph) {
                execute(h, w, dtype);
            } else {
                if (!tfcuda::graph_has(ctx, key)) {
                    tfcuda::GraphCaptureGuard capture(ctx);
                    if (!capture.begin()) throw std::runtime_error(ctx.last_error);
                    execute(h, w, dtype);
                    if (!capture.end(key)) throw std::runtime_error(ctx.last_error);
                }
                if (!tfcuda::graph_launch(ctx, key)) throw std::runtime_error(ctx.last_error);
            }
            check(cudaMemcpyAsync(logits, buffers[Output], schedule->logits_bytes,
                                  cudaMemcpyDeviceToHost, ctx.stream), "Read RF-DETR class logits");
            check(cudaMemcpyAsync(boxes, pointer({Output, schedule->boxes_offset, 0}),
                                  size_t(manifest.cfg.queries) * 4 * sizeof(float),
                                  cudaMemcpyDeviceToHost, ctx.stream), "Read RF-DETR boxes");
            check(cudaStreamSynchronize(ctx.stream), "Synchronize RF-DETR CUDA stream");
            if (!warmed) tfcuda::flush_autotune_cache(ctx);
            warmed = true;
            tfcuda::graph_evict_if_over(ctx, 8);
        } catch (...) {
            cudaStreamSynchronize(ctx.stream);
            throw;
        }
    }

private:
    void* pointer(Ref ref) const {
        return static_cast<uint8_t*>(buffers[ref.storage]) + ref.offset;
    }

    void execute(int h, int w, int dtype) {
        for (const auto& op : schedule->ops) {
            Params p = op.p;
            if (op.kernel == Gemm) {
                gemm(op, p);
                continue;
            }
            if (op.kernel == Patch) {
                p.v[3] = h;
                p.v[4] = w;
                p.v[5] = dtype;
            }
            std::array<void*, 6> args{};
            for (size_t i = 0; i < args.size(); ++i) args[i] = pointer(op.args[i]);
            dispatch(op.kernel, p, args);
        }
    }

    void dispatch(Kernel kernel, Params p, std::array<void*, 6> args) {
        auto fn = kernels[kernel];
        int per_group = kernel == Norm || kernel == Flash ? 4 : 128;
        int threads = kernel == TopK ? 256 : 128;
        if (kernel == Norm && p.v[0] % 128 == 0 && p.v[0] <= 384) fn = norm_wide[p.v[0] / 128 - 1];
        if (const int depth = kernel == Flash ? p.v[1] / p.v[2] : 0; flash_block[0] && (depth == 32 || depth == 64)) {
            p.v[5] = (p.v[3] + 63) / 64;
            p.work = p.v[0] / p.v[3] * p.v[2] * p.v[5];
            launch(flash_block[depth / 64], p, args, 1, 128);
            return;
        }
        if (kernel == Flash && use_mma && p.v[3] >= 16) {
            const int depth = p.v[1] / p.v[2];
            const int variant = depth == 32 ? 0 : depth == 64 ? 1 : depth == 128 ? 2 : -1;
            if (variant >= 0) {
                fn = flash_mma[variant];
                p.v[5] = (p.v[3] + 15) / 16;
                p.work = p.v[0] / p.v[3] * p.v[2] * p.v[5];
                per_group = depth == 128 ? 2 : 4;
                threads = per_group * 32;
            }
        }
        if (kernel == Flash && fn == kernels[Flash] && p.v[3] >= 32 && (p.v[1] / p.v[2]) % 4 == 0 &&
            !scalar_flash) {
            fn = exact_flash;
            p.v[5] = (p.v[3] + 3) / 4;
            p.work = p.v[0] / p.v[3] * p.v[2] * p.v[5];
            per_group = 1;
        }
        launch(fn, p, args, per_group, threads);
    }

    void launch(CUfunction fn, Params p, std::array<void*, 6> args, int per_group, int threads) {
        void* params[] = {&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &p};
        if (!tfcuda::launch_kernel(ctx, fn, (p.work + per_group - 1) / per_group,
                                   1, 1, threads, 1, 1, 0, params))
            throw std::runtime_error(ctx.last_error);
    }

    void gemm(const Op& op, Params p) {
        const int m = p.v[0], n = p.v[1], k = p.v[2], act = p.v[3];
        void* out = pointer(op.args[0]);
        const void* input = pointer(op.args[1]);
        const void* weight = pointer(op.args[2]);
        const void* bias = pointer(op.args[3]);
        auto product = [&](void* to, cudaDataType_t type, cublasLtEpilogue_t epilogue, const void* b) {
            if (!tfcuda::lt_gemm_nt(ctx, m, n, k, CUDA_R_16F, input, CUDA_R_16F, weight, type, to,
                                    1.0f, 0.0f, epilogue, b, type))
                throw std::runtime_error(ctx.last_error);
        };
        if (p.v[4] == GemmBeforeConvNorm) {
            product(out, CUDA_R_32F, CUBLASLT_EPILOGUE_DEFAULT, nullptr);  // the norm adds the bias
        } else if (act == Float) {
            product(out, CUDA_R_32F, CUBLASLT_EPILOGUE_BIAS, wide_bias + wide_offsets.at(op.args[3].offset));
        } else if (act == Store || act == Relu || (act == Gelu && n % 4 == 0)) {
            product(out, CUDA_R_16F, act == Relu ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_BIAS, bias);
            if (act != Gelu) return;
            p.work = m * n / 4;
            launch(gelu, p, {out}, 128, 128);
        } else {
            product(accumulator, CUDA_R_32F, CUBLASLT_EPILOGUE_DEFAULT, nullptr);
            p.v[5] = 0;
            p.work = m * n;
            dispatch(Epilogue, p, {out, accumulator, const_cast<void*>(bias)});
        }
    }
};
}

extern "C" {

void* tf_rf_detr_create(const char* path, const char* shader, int device) {
    try {
        last_error.clear();
        auto engine = std::make_unique<CudaEngine>();
        engine->init(path, shader, device);
        return engine.release();
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

void tf_rf_detr_destroy(void* engine) { delete static_cast<CudaEngine*>(engine); }

const char* tf_rf_detr_last_error() { return last_error.c_str(); }

int tf_rf_detr_detect(void* handle, const void* input, int height, int width, int dtype, int interactive,
                      float* logits, float* boxes) {
    try {
        last_error.clear();
        require(handle != nullptr, "RF-DETR engine is closed");
        auto* engine = static_cast<CudaEngine*>(handle);
        engine->run(input, height, width, dtype, interactive, logits, boxes);
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}
}
