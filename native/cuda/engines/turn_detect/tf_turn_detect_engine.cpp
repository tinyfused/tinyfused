// SPDX-License-Identifier: MIT
#include "tf_cuda_core.h"
#include "../../../common/tf_plan_kernels.h"
#include "../../../common/tf_plan.h"

// Exported C names carry each library's own prefix (ENGINE_SPECS[...].c_prefix), so the
// turn_detect, vitpose and insightface libraries can share one process without interposing.
// The vitpose and insightface shims define TF_PLAN_PREFIX before including this file.
#ifndef TF_PLAN_PREFIX
#define TF_PLAN_PREFIX tf_td
#define TF_PLAN_TURN_DETECT
#include "tf_turn_cuda.h"
#endif
#define TF_PLAN_PASTE_(prefix, name) prefix##_##name
#define TF_PLAN_PASTE(prefix, name) TF_PLAN_PASTE_(prefix, name)
#define TF_PLAN_API(name) TF_PLAN_PASTE(TF_PLAN_PREFIX, name)

#include <cstring>
#include <memory>
#include <unordered_set>
#ifdef TF_PLAN_INSIGHTFACE
#include "../insightface/tf_arcface_cuda.h"
#endif
#ifdef TF_PLAN_VITPOSE
#include "../vitpose/tf_pose_cuda.h"
#endif

namespace {
thread_local std::string last_error;
constexpr const char* prelude = R"CUDA(
#include "tf_cuda_common.cuh"
#include "tf_transformer_dec_cuda.cuh"
#define tanhf tf_tanhf
__device__ __forceinline__ float v02_warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d);
    return x;
}
#define WARP_SUM(x) v02_warp_sum(x)
#define GPU_FN __device__ __forceinline__
#define IN const
#define OUT
#define AS_FLOAT(x) __int_as_float(x)
#define NAN_VALUE __int_as_float(0x7fc00000)
)CUDA";
constexpr const char* entry = R"CUDA(
extern "C" __global__ void v02_run(const float* x, const float* w, const float* b, const float* z,
                                   float* out, Step step) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < step.count) evaluate(x, w, b, z, out, step, i);
}
extern "C" __global__ void v02_cast(const float* x, __half* out, int n) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(x[i]);
}
extern "C" __global__ void v02_promote(const __half* x, float* out, int n) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(x[i]);
}
extern "C" __global__ void v02_patches(const float* x, float* out, Step step, int offset) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < step.count) out[i] = im2col(x, step, offset + i);
}
extern "C" __global__ void v02_conv_input(const float* x, __half* out, Step step) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < step.count) out[i] = __float2half_rn(im2col(x, step, i));
}
extern "C" __global__ void v02_attention(const float* q, const float* k, const float* v, const float* limit, float* out, Step step) {
    const int row_head = blockIdx.x * 4 + threadIdx.x / 32;
    if (row_head < step.p[0] * step.p[2]) attention_warp<float, false, false>(q, k, v, q, k, limit, out, step, row_head, threadIdx.x % 32);
}
extern "C" __global__ void v02_attention_packed(const float* qkv, const float* factors, float* out, Step step) {
    const int row_head = blockIdx.x * 4 + threadIdx.x / 32;
    if (row_head < step.p[0] * step.p[2])
        attention_warp<float, false, true>(qkv, qkv, qkv, qkv, factors, nullptr, out, step, row_head, threadIdx.x % 32);
}
extern "C" __global__ void v02_attention_head_major(const __half* q, const __half* k, const __half* v,
                                                     float* out, Step step) {
    const int row_head = blockIdx.x * 4 + threadIdx.x / 32;
    if (row_head < step.p[0] * step.p[2])
        attention_warp<__half, true, false>(q, k, v, nullptr, nullptr, nullptr, out, step, row_head, threadIdx.x % 32);
}
extern "C" __global__ void v02_scatter_packed(const float* packed, const float* factors,
                                               __half* q, __half* k, __half* v, Step step) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < step.p[0] * (step.p[2] + 2 * step.p[3]) * step.p[4])
        scatter_packed(packed, factors, q, k, v, step, i);
}
extern "C" __global__ void v02_bias(float* x, const float* b, int n, int cols) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += b[i % cols];
}

)CUDA";

void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

class Engine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    unsigned char* arena = nullptr;
    float *staging = nullptr, *readback = nullptr;
    CUfunction kernel = nullptr, attn = nullptr, cast = nullptr, conv_input = nullptr;
    CUfunction layernorm = nullptr, rmsnorm = nullptr, promote = nullptr, bias = nullptr;
    unsigned char *lhs = nullptr, *rhs = nullptr, *half_weights = nullptr, *norm_out = nullptr;
    float *zero = nullptr, *norm_residual = nullptr;
    CUfunction packed_attn = nullptr, head_major = nullptr, scatter = nullptr;
    unsigned char *query = nullptr, *keys = nullptr, *vals = nullptr;
    std::unique_ptr<v02::MixedScratch> mixed;
    std::unique_ptr<v02::Plan> plan;
#ifdef TF_PLAN_INSIGHTFACE
    std::unique_ptr<tfarc::Kernels> face;
#endif
#ifdef TF_PLAN_TURN_DETECT
    std::unique_ptr<tfturn::Kernels> turn;
#endif
#ifdef TF_PLAN_VITPOSE
    std::unique_ptr<tfpose::Kernels> pose;
#endif

    const float* source(v02::Slice ref) {
        const auto* base = ref.weight ? weights.d_ptr : arena;
        return reinterpret_cast<const float*>(base + ref.offset);
    }

    void launch(CUfunction fn, unsigned n, void** args) {
        if (!tfcuda::launch_kernel(ctx, fn, (n + 127u) / 128u, 1, 1, 128, 1, 1, 0, args))
            throw std::runtime_error(ctx.last_error);
    }

    void convert(const float* src, unsigned char* dst, int n) {
        void* args[] = {&src, &dst, &n};
        launch(cast, n, args);
    }

    void initialize_mixed() {
        mixed = std::make_unique<v02::MixedScratch>(plan->dispatches);
        check(cudaMalloc(&lhs, std::max(mixed->lhs_bytes, 256u)));
        check(cudaMalloc(&rhs, std::max(mixed->rhs_bytes, 256u)));
        check(cudaMalloc(&half_weights, std::max(mixed->weight_bytes, 256u)));
        unsigned norm_size = 256;
        for (const auto& step : plan->dispatches)
            if (step.step.op == 4) norm_size = std::max(norm_size, unsigned(step.step.count) * 4);
        check(cudaMalloc(&zero, norm_size));
        check(cudaMalloc(&norm_residual, norm_size));
        check(cudaMalloc(&norm_out, norm_size / 2));
        const v02::AttentionScratch attention(plan->dispatches);
        if (attention.q_bytes) {
            check(cudaMalloc(&query, attention.q_bytes));
            check(cudaMalloc(&keys, attention.kv_bytes));
            check(cudaMalloc(&vals, attention.kv_bytes));
        }
        check(cudaMemsetAsync(zero, 0, norm_size, ctx.stream));
        std::unordered_set<uint32_t> converted;
        for (size_t i = 0; i < plan->dispatches.size(); ++i) {
            auto g = mixed->gemms[i];
            if (g.cached_weight != UINT32_MAX && converted.insert(g.cached_weight).second)
                convert(source(plan->dispatches[i].sources[1]),
                        half_weights + g.cached_weight, g.cols * g.width);
        }
    }

    void encode_gemm(size_t at, const float* x, const float* w, const float* b, float* y,
                     v02::Step step, v02::Gemm g) {
        const auto count = g.rows * g.width;
        if (step.op == 7) {
            step.count = count;
#ifdef TF_PLAN_INSIGHTFACE
            face->expand(x, face->taken[at], step, 0, 1);
#else
            void* args[] = {&x, &lhs, &step};
            launch(conv_input, count, args);
#endif
        } else {
            convert(x, lhs, count);
        }
        auto* weight = g.cached_weight == UINT32_MAX ? rhs : half_weights + g.cached_weight;
        if (g.cached_weight == UINT32_MAX) convert(w, weight, g.cols * g.width);
        // cuBLASLt adds the bias itself where it can, which saves a pass over the output.
        const bool fuse = ctx.sm_arch >= 80 && g.cols % 8 == 0 && g.width % 8 == 0 &&
                          !((uintptr_t(b) | uintptr_t(y)) & 15);
        if (!tfcuda::lt_gemm_nt(ctx, g.rows, g.cols, g.width, CUDA_R_16F, lhs, CUDA_R_16F, weight, CUDA_R_32F, y, 1, 0,
                                fuse ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT, fuse ? b : nullptr))
            throw std::runtime_error(ctx.last_error);
        if (fuse) return;
        int output = g.rows * g.cols;
        void* args[] = {&y, &b, &output, &g.cols};
        launch(bias, output, args);
    }

    void encode_norm(const float** src, float* dst, const v02::Step& step) {
        float eps;
        std::memcpy(&eps, &step.p[4], sizeof(eps));
        tfcuda::FusedNormParams params{step.p[0], step.p[1], eps, 1};
        if (!tfcuda::launch_fused_residual_norm(step.p[2] ? rmsnorm : layernorm, src[0],
              step.p[3] ? src[3] : zero, src[1], src[2], norm_residual, norm_out, params,
              step.p[1] >= 768 ? 256 : 128, ctx.stream, ctx.last_error)) {
            throw std::runtime_error(ctx.last_error);
        }
        int count = step.count;
        void* args[] = {&norm_out, &dst, &count};
        launch(promote, count, args);
    }

    void encode_packed_attention(const float* src, const float* factors, float* dst, v02::Step step) {
        const auto* dims = step.p;
        const int threads = dims[0] * dims[2] * 32;
        if (!mixed) {
            void* args[] = {&src, &factors, &dst, &step};
            launch(packed_attn, threads, args);
            return;
        }
        void* split[] = {&src, &factors, &query, &keys, &vals, &step};
        launch(scatter, dims[0] * (dims[2] + 2 * dims[3]) * dims[4], split);
        void* args[] = {&query, &keys, &vals, &dst, &step};
        launch(head_major, threads, args);
    }

    void encode(const float* input = nullptr, float* output = nullptr) {
        for (size_t i = 0; i < plan->dispatches.size(); ++i) {
            const auto& dispatch = plan->dispatches[i];
            const float* src[4];
            for (int j = 0; j < 4; ++j) {
                const auto ref = dispatch.sources[j];
                src[j] = input && (plan->external_sources[i] & (1u << j)) ? input + ref.offset / 4 : source(ref);
            }
            auto* dst = output && i + 1 == plan->dispatches.size() ? output
                : reinterpret_cast<float*>(arena + dispatch.output);
            auto params = dispatch.step;
#ifdef TF_PLAN_TURN_DETECT
            if (turn && turn->encode(i, params, src, dst)) continue;
#endif
#ifdef TF_PLAN_VITPOSE
            if (pose->encode(i, params, src, dst)) continue;
#endif
#ifdef TF_PLAN_INSIGHTFACE
            if (face->skipped[i]) continue;
            if (!mixed && face->dense(params)) {
                face->encode_dense(src[0], face->taken[i], src[1], src[2], dst, params);
                continue;
            }
            if (!mixed && face->encode_rows(src, dst, params)) continue;
#endif
            if (mixed && mixed->gemms[i].rows) {
                encode_gemm(i, src[0], src[1], src[2], dst, params, mixed->gemms[i]);
            } else if (mixed && params.op == 4) {
                encode_norm(src, dst, params);
            } else if (params.op == 23) {
                encode_packed_attention(src[0], src[1], dst, params);
            } else if (params.op == 9 && params.p[4] <= 128) {
                void* args[] = {src, src + 1, src + 2, src + 3, &dst, &params};
                launch(attn, params.p[0] * params.p[2] * 32, args);
            } else {
                void* args[] = {src, src + 1, src + 2, src + 3, &dst, &params};
                launch(kernel, params.count, args);
            }
        }
    }

    void record(uint64_t key, bool warm, uint32_t arena_size) {
        if (warm) {
            check(cudaMemsetAsync(arena, 0, arena_size, ctx.stream));
            encode();
            check(cudaStreamSynchronize(ctx.stream));
        }
#ifdef TF_PLAN_TURN_DETECT
        if (turn && key != 1 && !turn->pin_prefix_gemms(int(key)))
            throw std::runtime_error("Unsupported Smart Turn FP32 prefix GEMM");
#endif
        tfcuda::GraphCaptureGuard capture(ctx);
        if (!capture.begin()) throw std::runtime_error(ctx.last_error);
        encode();
        if (!capture.end(key)) throw std::runtime_error(ctx.last_error);
    }

#ifdef TF_PLAN_TURN_DETECT
    void record_prefixes(uint32_t arena_size) {
        for (int width : tfturn::widths) {
            auto steps = plan->dispatches;
            if (!tfturn::make_prefix(steps, width))
                throw std::runtime_error("Invalid Smart Turn prefix");
            auto prefix = std::make_unique<v02::Plan>(steps.data(), steps.size(),
                arena_size, plan->input_bytes, plan->output_bytes, plan->output_offset, weights.size_bytes);
            std::swap(prefix, plan);
            record(width, true, arena_size);
            std::swap(prefix, plan);
        }
    }
#endif

    cudaEvent_t idle = nullptr;

public:
    ~Engine() {
        cudaSetDevice(ctx.device_id);
        if (idle) { cudaEventSynchronize(idle); cudaEventDestroy(idle); }
        tfcuda::graph_clear(ctx);
#ifdef TF_PLAN_VITPOSE
        pose.reset();
#endif
        for (void* p : {static_cast<void*>(lhs), static_cast<void*>(rhs), static_cast<void*>(half_weights),
                       static_cast<void*>(norm_out), static_cast<void*>(zero), static_cast<void*>(norm_residual),
                       static_cast<void*>(query), static_cast<void*>(keys), static_cast<void*>(vals)}) {
            if (p) cudaFree(p);
        }
        if (arena) cudaFree(arena);
        if (staging) cudaFreeHost(staging);
        if (readback) cudaFreeHost(readback);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    void init(const char* path, const v02::Dispatch* steps, size_t count, uint32_t arena_size,
              uint32_t input, uint32_t output, uint32_t offset, int device, bool mixed_precision) {
        if (!tfcuda::init_context(ctx, device)) throw std::runtime_error(ctx.last_error);
        if (path && !tfcuda::load_tfw_raw(ctx, path, weights)) throw std::runtime_error(ctx.last_error);
        plan = std::make_unique<v02::Plan>(steps, count, arena_size, input, output, offset, weights.size_bytes);
        std::string shader = std::string(prelude) + v02_shader + entry;
#ifdef TF_PLAN_TURN_DETECT
        const bool endpoint = !mixed_precision && tfturn::matches(*plan);
        if (endpoint) shader += tfturn::shader;
#endif
#ifdef TF_PLAN_INSIGHTFACE
        shader += face_cuda;
#endif
#ifdef TF_PLAN_VITPOSE
        shader += tfpose::shader;
#endif
        auto mod = tfcuda::compile_or_load_module(ctx, "v02_voice_pose_face", shader, {"-DTF_CUDA_CORE_FUSED_NORM=1"});
        if (!mod) throw std::runtime_error(ctx.last_error);
        auto load = [&](const char* name) {
            auto fn = tfcuda::get_kernel(ctx, mod, name);
            if (!fn) throw std::runtime_error(ctx.last_error);
            return fn;
        };
        kernel = load("v02_run");
        attn = load("v02_attention");
        packed_attn = load("v02_attention_packed");
        check(cudaMalloc(&arena, arena_size));
        check(cudaMallocHost(&staging, input));
        check(cudaMallocHost(&readback, output));
        check(cudaEventCreateWithFlags(&idle, cudaEventDisableTiming));
        if (mixed_precision) {
            cast = load("v02_cast");
            conv_input = load("v02_conv_input");
            bias = load("v02_bias");
            layernorm = load("tf_core_fused_residual_layernorm_f16");
            rmsnorm = load("tf_core_fused_residual_rmsnorm_f16");
            promote = load("v02_promote");
            scatter = load("v02_scatter_packed");
            head_major = load("v02_attention_head_major");
            initialize_mixed();
        }
#ifdef TF_PLAN_TURN_DETECT
        if (endpoint) {
            check(cudaMalloc(&lhs, (1 << 20) * sizeof(float)));
            turn = std::make_unique<tfturn::Kernels>(ctx, lhs, load);
            record(1, true, arena_size);
            record_prefixes(arena_size);
            return;
        }
#endif
#ifdef TF_PLAN_INSIGHTFACE
        if (!mixed) check(cudaMalloc(&lhs, tfarc::Kernels::scratch_bytes));
        face = std::make_unique<tfarc::Kernels>(ctx, lhs, *plan, mixed_precision, load,
                                                [this](v02::Slice ref) { return source(ref); });
        record(1, true, arena_size);
#elif defined(TF_PLAN_VITPOSE)
        pose = std::make_unique<tfpose::Kernels>(ctx, *plan, mixed_precision, load,
                                                 [this](v02::Slice ref) { return source(ref); });
        record(1, true, arena_size);
#else
        record(1, mixed_precision, arena_size);
#endif
    }

#ifdef TF_PLAN_TURN_DETECT
    const tfturn::Kernels* smart_turn() const { return turn.get(); }
#endif

    void run_device(uintptr_t input, uintptr_t output, uintptr_t stream_handle) {
        tfcuda::CallGuard guard(ctx);
        if (!guard.ok) throw std::runtime_error(ctx.last_error);
        tfcuda::DeviceSpan src, dst;
        if (!tfcuda::make_device_span(input, plan->input_bytes, 4, stream_handle, ctx.device_id, src, ctx.last_error) ||
            !tfcuda::make_device_span(output, plan->output_bytes, 4, stream_handle, ctx.device_id, dst, ctx.last_error))
            throw std::runtime_error(ctx.last_error);
        const auto previous = ctx.stream;
        check(cudaStreamWaitEvent(src.stream, idle));
        ctx.stream = src.stream;
        try {
            encode(src.as<float>(), dst.as<float>());
            check(cudaEventRecord(idle, ctx.stream));
        } catch (...) {
            cudaStreamSynchronize(ctx.stream);
            ctx.stream = previous;
            throw;
        }
        ctx.stream = previous;
    }

#ifdef TF_PLAN_INSIGHTFACE
    uint64_t fp32_calls() const { return mixed ? 0 : face->completions.load(); }
#endif

    void run(const float* input, float* output) {
        if (!input || !output) throw std::invalid_argument("Missing inference buffers");
        tfcuda::CallGuard guard(ctx);
        if (!guard.ok) throw std::runtime_error(ctx.last_error);
        check(cudaStreamWaitEvent(ctx.stream, idle));
        std::memcpy(staging, input, plan->input_bytes);
        check(cudaMemcpyAsync(arena, staging, plan->input_bytes, cudaMemcpyHostToDevice, ctx.stream));
        uint64_t graph = 1;
#ifdef TF_PLAN_TURN_DETECT
        if (turn) {
            const float samples = staging[256000];
            const int width = tfturn::width_for(samples);
            if (width && tfturn::silent_after(staging, int(samples))) graph = width;
        }
#endif
        if (!tfcuda::graph_launch(ctx, graph)) throw std::runtime_error(ctx.last_error);
        check(cudaMemcpyAsync(readback, arena + plan->output_offset, plan->output_bytes, cudaMemcpyDeviceToHost, ctx.stream));
        check(cudaStreamSynchronize(ctx.stream));
        std::memcpy(output, readback, plan->output_bytes);
#ifdef TF_PLAN_INSIGHTFACE
        if (!mixed) ++face->completions;
#endif
#ifdef TF_PLAN_TURN_DETECT
        if (turn) {
            turn->last_rows = graph == 1 ? tfturn::full : int(graph);
            ++turn->completions;
        }
#endif
    }
};
}

extern "C" const char* TF_PLAN_API(last_error)() { return last_error.c_str(); }
extern "C" void* TF_PLAN_API(create)(const char* path, const v02::Dispatch* steps, size_t count, uint32_t arena,
                               uint32_t input, uint32_t output, uint32_t offset, int device, int mixed) {
    try {
        auto engine = std::make_unique<Engine>();
        engine->init(path, steps, count, arena, input, output, offset, device, mixed != 0);
        return engine.release();
    } catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}
extern "C" int TF_PLAN_API(run)(void* handle, const float* input, float* output) {
    try {
        if (!handle) throw std::invalid_argument("Closed CUDA engine");
        static_cast<Engine*>(handle)->run(input, output);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
extern "C" int TF_PLAN_API(run_device)(void* handle, uintptr_t input, uintptr_t output, uintptr_t stream) {
    try {
        if (!handle) throw std::invalid_argument("Closed CUDA engine");
        static_cast<Engine*>(handle)->run_device(input, output, stream);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
#ifdef TF_PLAN_INSIGHTFACE
extern "C" uint64_t tf_if_fp32_calls(void* handle) {
    return handle ? static_cast<Engine*>(handle)->fp32_calls() : 0;
}
#endif
extern "C" void TF_PLAN_API(destroy)(void* handle) { delete static_cast<Engine*>(handle); }

#ifdef TF_PLAN_TURN_DETECT
extern "C" int tf_td_smart_turn_active(void* handle) {
    return handle && static_cast<Engine*>(handle)->smart_turn();
}
extern "C" uint64_t tf_td_completed_calls(void* handle) {
    const auto* turn = handle ? static_cast<Engine*>(handle)->smart_turn() : nullptr;
    return turn ? turn->completions.load() : 0;
}
extern "C" int tf_td_last_rows(void* handle) {
    const auto* turn = handle ? static_cast<Engine*>(handle)->smart_turn() : nullptr;
    return turn ? turn->last_rows.load() : 0;
}
#endif
