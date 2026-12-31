// SPDX-License-Identifier: MIT
#include "tf_cuda_core.h"
#include "engines/tf_vggt_forward.h"
#include "engines/tf_vggt_cuda_lt16.h"

#include <cstdlib>

#include <filesystem>
#include <memory>

namespace {

using namespace vggt;
thread_local std::string last_error;

struct Json {
    const tfcuda::JsonVal* value;
    Json at(const std::string& k) const { return {value ? value->get(k) : nullptr}; }
    Json at(int i) const { return {size_t(i) < length() ? &value->aval[i] : nullptr}; }
    uint64_t integer() const { return value && value->has_u64 ? value->uval : UINT64_MAX; }
    std::string string() const { return value ? value->as_str() : std::string(); }
    size_t length() const { return value && value->type == tfcuda::JsonVal::J_ARR ? value->aval.size() : 0; }
    size_t object_size() const { return value && value->type == tfcuda::JsonVal::J_OBJ ? value->oval.size() : 0; }
    bool present() const { return value != nullptr; }
};

class Engine {
public:
    tfcuda::Context ctx;

    ~Engine() {
        if (!ctx.cu_ctx) return;
        cudaSetDevice(ctx.device_id);
        tfcuda::graph_clear(ctx);
        for (auto ptr : buffers) if (ptr) cudaFree(ptr);
        if (accumulators) cudaFree(accumulators);
        if (winograd_weights) cudaFree(winograd_weights);
        if (conv_weights) cudaFree(conv_weights);
        for (auto [off, bias] : half_biases) cudaFree(bias);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        tfcuda::JsonVal manifest;
        std::string error;
        if (!tfcuda::parse_json_file(std::string(path) + ".json", manifest, error))
            throw std::runtime_error(error);
        const auto size = std::filesystem::file_size(path);
        model.bind(Json{&manifest}, size, [size](size_t off, size_t count) {
            return off <= size && count <= size - off;
        });
        if (!tfcuda::init_context(ctx, device)) throw std::runtime_error(ctx.last_error);
        if (ctx.sm_arch < 80) throw std::runtime_error("CUDA VGGT requires compute capability 8.0 or newer");
        std::string source = shader && *shader ? shader : tfcuda::resolve_shader_path("tf_vggt.cu", "vggt");
        std::string code = tfcuda::read_text_file_str(source);
        if (code.empty()) throw std::runtime_error("Unable to read tf_vggt.cu");
        CUmodule module = tfcuda::compile_or_load_module(ctx, "vggt_cuda", code, {}, false);
        if (!module) throw std::runtime_error(ctx.last_error);
        for (size_t i = 0; i < kernels.size(); ++i) {
            if (!kernel_names[i] || i == size_t(Kernel::Gemm)) continue;
            kernels[i] = tfcuda::get_kernel(ctx, module, kernel_names[i]);
            if (!kernels[i]) throw std::runtime_error(ctx.last_error);
        }
        attention_64 = tfcuda::get_kernel(ctx, module, "vggt_attention_64");
        gelu = tfcuda::get_kernel(ctx, module, "vggt_gelu");
        if (!attention_64 || !gelu) throw std::runtime_error(ctx.last_error);
        const auto flash = kernels[size_t(Kernel::Attention)];
        if (cuFuncSetAttribute(flash, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                               attention_shared_bytes(128)) != CUDA_SUCCESS)
            throw std::runtime_error("Unable to configure CUDA VGGT FlashAttention shared memory");
        const char* fp16 = std::getenv("TF_VGGT_CUDA_FP16_ACCUM");
        use_fp16 = ctx.sm_arch == 86 && (!fp16 || std::strcmp(fp16, "0") != 0);
        if (!tfcuda::load_tfw_raw(ctx, path, weights)) throw std::runtime_error(ctx.last_error);
        if (weights.size_bytes != size || !weights.range_ok(0, size))
            throw std::runtime_error("VGGT weight size changed while loading");
        prepare_conv_weights(module);
        prepare_biases();
    }

    void run(const void* input, int views, int height, int width, int dtype, bool interactive,
             const std::array<float*, 5>& outputs) {
        const auto start = std::chrono::steady_clock::now();
        Shape shape(model.cfg, views, height, width, dtype);
        const bool winograd = winograd_weights && !interactive;
        if (!plan || !(plan->shape == shape) || plan->winograd != winograd) {
            auto next = std::make_unique<Plan>(model, shape, query_tile, winograd);
            tfcuda::graph_clear(ctx);
            for (int i = Input; i <= Scratch; ++i) reserve(buffers[i], capacity[i], next->bytes[i]);
            reserve(accumulators, accum_capacity, next->gemm_scratch);
            plan = std::move(next);
        }
        paced = interactive;
        work = 0;
        try {
            check(cudaMemcpyAsync(buffers[Input], input, plan->bytes[Input],
                                  cudaMemcpyHostToDevice, ctx.stream), "upload VGGT RGB views");
            constexpr uint64_t graph_key = 1; // One capture for the current plan and buffer set.
            if (interactive) {
                forward();
            } else {
                if (!tfcuda::graph_has(ctx, graph_key)) {
                    forward();
                    check(cudaStreamSynchronize(ctx.stream), "warm up VGGT graph");
                    tfcuda::flush_autotune_cache(ctx);
                    tfcuda::GraphCaptureGuard capture(ctx);
                    if (!capture.begin()) throw std::runtime_error(ctx.last_error);
                    forward();
                    if (!capture.end(graph_key)) throw std::runtime_error(ctx.last_error);
                }
                if (!tfcuda::graph_launch(ctx, graph_key)) throw std::runtime_error(ctx.last_error);
            }
            for (int i = Pose; i <= PointConfidence; ++i)
                check(cudaMemcpyAsync(outputs[i - Pose], buffers[i], plan->bytes[i],
                                      cudaMemcpyDeviceToHost, ctx.stream), "download VGGT result");
            check(cudaStreamSynchronize(ctx.stream), "synchronize VGGT");
            tfcuda::flush_autotune_cache(ctx);
        } catch (...) {
            cudaStreamSynchronize(ctx.stream);
            tfcuda::graph_clear(ctx);
            throw;
        }
        pace(interactive, start);
    }

private:
    tfcuda::DeviceWeights weights;
    Model model;
    std::unique_ptr<Plan> plan;
    std::array<CUfunction, size_t(Kernel::WinogradOutput) + 1> kernels{};
    CUfunction attention_64 = nullptr, gelu = nullptr;
    std::array<uint8_t*, Scratch + 1> buffers{};
    std::array<size_t, Scratch + 1> capacity{};
    uint8_t* accumulators = nullptr;
    size_t accum_capacity = 0;
    uint8_t* conv_weights = nullptr;
    uint8_t* winograd_weights = nullptr;
    // FP16 copies of the biases, by their offset in the weights. cuBLASLt takes no FP32 bias for an FP16 result.
    std::unordered_map<size_t, void*> half_biases;
    Lt16 lt16;
    bool paced = false, use_fp16 = false;
    int64_t work = 0;
    static constexpr int64_t budget = 120000000;

    static void check(cudaError_t status, const char* action) {
        if (status != cudaSuccess)
            throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
    }

    static void reserve(uint8_t*& buffer, size_t& allocated, size_t size) {
        if (size <= allocated) return;
        uint8_t* fresh = nullptr;
        check(cudaMalloc(&fresh, size), "allocate VGGT CUDA workspace");
        if (buffer) cudaFree(buffer);
        buffer = fresh;
        allocated = size;
    }

    void* buffer(Ref ref) const {
        if (ref.id == ConvWeights) return conv_weights + ref.off;
        if (ref.id == WinogradWeights) return winograd_weights + ref.off;
        if (ref.id == Weights) return weights.ptr_at(ref.off);
        if (ref.id == Absent) return nullptr;
        return buffers[ref.id] + ref.off;
    }

    void prepare_conv_weights(CUmodule module) {
        if (!model.conv_bytes) return;
        auto kernel = tfcuda::get_kernel(ctx, module, "vggt_pack_conv");
        if (!kernel) throw std::runtime_error(ctx.last_error);
        check(cudaMalloc(&conv_weights, model.conv_bytes), "allocate VGGT convolution weights");
        CUfunction transform = nullptr;
        if (model.winograd_bytes) {
            transform = tfcuda::get_kernel(ctx, module, "vggt_pack_winograd");
            if (!transform) throw std::runtime_error(ctx.last_error);
            check(cudaMalloc(&winograd_weights, model.winograd_bytes), "allocate VGGT Winograd weights");
        }
        for (const auto& weight : model.conv_weights) {
            Params p;
            p.d = weight.channels;
            p.work = weight.outputs * 9 * p.d;
            void* src = weights.ptr_at(weight.source);
            void* out = conv_weights + weight.packed;
            void* args[]{&src, &out, &p};
            if (!tfcuda::launch_kernel(ctx, kernel, (p.work + 127) / 128, 1, 1, 128, 1, 1, 0, args))
                throw std::runtime_error(ctx.last_error);
            const auto offset = model.winograd_offsets.find(weight.source);
            if (offset == model.winograd_offsets.end()) continue;
            p.work = weight.outputs * weight.channels;
            out = winograd_weights + offset->second;
            if (!tfcuda::launch_kernel(ctx, transform, (p.work + 127) / 128, 1, 1, 128, 1, 1, 0, args))
                throw std::runtime_error(ctx.last_error);
        }
        check(cudaStreamSynchronize(ctx.stream), "pack VGGT convolution weights");
        tfcuda::register_weights(ctx, conv_weights, model.conv_bytes);
    }

    void prepare_biases() {
        for (auto [off, n] : model.biases) {
            void* half = tfcuda::half_copy(ctx, weights.ptr_at(off), size_t(n));
            if (!half) throw std::runtime_error("cannot convert the VGGT biases to FP16");
            half_biases.emplace(off, half);
        }
    }

    void forward() {
        static constexpr int arg_count[] = {2, 2, 6, 4, 6, 2, 3, 6, 3, 3, 1, 4, 2, 1, 2, 2, 2, 3,
                                            0, 0, 2, 0, 3};
        static_assert(std::size(arg_count) == size_t(Kernel::WinogradOutput) + 1);
        bool winograd_half = false;
        for (auto op : plan->ops) {
            if (op.kernel == Kernel::Gemm) {
                gemm(op);
                continue;
            }
            if (op.kernel == Kernel::WinogradGemm) {
                winograd_half = winograd_gemm(op);
                continue;
            }
            int64_t cost = Plan::threads * Plan::items_per_thread(op.kernel) * 12;
            int groups = Plan::groups(op);
            size_t scratch = 0;
            if (op.kernel == Kernel::Attention) {
                cost = int64_t(op.p.seq) * (op.p.d / op.p.heads) * query_tile * 4;
                scratch = attention_shared_bytes(op.p.d / op.p.heads);
            }
            if (op.kernel == Kernel::Norm || op.kernel == Kernel::ResidualNorm) cost = int64_t(op.p.d) * 10;
            if (op.kernel == Kernel::WinogradInput || op.kernel == Kernel::WinogradOutput) {
                groups = (op.p.work * 4 + Plan::threads - 1) / Plan::threads;
                op.p.grid = winograd_half;
            }
            int slice = paced ? std::min(groups, int(std::max<int64_t>(1, budget / cost))) : groups;
            for (int first = 0; first < groups; first += slice) {
                int count = std::min(slice, groups - first);
                op.p.base = Plan::grouped(op.kernel) ? first : first * Plan::threads * Plan::items_per_thread(op.kernel);
                account(cost * count);
                int n = arg_count[size_t(op.kernel)];
                void* pointers[6] = {};
                void* args[7] = {};
                for (int i = 0; i < n; ++i) {
                    pointers[i] = buffer(op.args[i]);
                    args[i] = &pointers[i];
                }
                args[n] = &op.p;
                if (op.kernel == Kernel::Attention && op.p.d == 64 * op.p.heads) launch(attention_64, count, args);
                else launch(op.kernel, count, args, scratch);
            }
        }
    }

    bool winograd_gemm(const Op& op) {
        const auto& p = op.p;
        const void* a = buffer(op.args[0]);
        const void* b = buffer(op.args[1]);
        void* c = buffer(op.args[2]);
        constexpr int points = 16;
        if (use_fp16 && lt16.run(ctx, p.rows, p.heads, p.d, a, b, c, points)) return true;
        if (!tfcuda::lt_gemm(ctx, p.rows, p.heads, p.d, false, true, CUDA_R_16F, a, p.d,
                            CUDA_R_16F, b, p.d, CUDA_R_32F, c, p.heads, 1.0f, 0.0f,
                            CUBLASLT_EPILOGUE_DEFAULT, nullptr, CUDA_R_32F, points,
                            int64_t(p.rows) * p.d, int64_t(p.heads) * p.d, int64_t(p.rows) * p.heads))
            throw std::runtime_error(ctx.last_error);
        return false;
    }

    void account(int64_t cost) {
        if (!paced) return;
        if (work && work + cost > budget) {
            check(cudaStreamSynchronize(ctx.stream), "pace VGGT CUDA stream");
            work = 0;
        }
        work += cost;
    }

    static constexpr int query_tile = 64;

    static int attention_shared_bytes(int width) {
        int pitch = 16;
        while (pitch < width) pitch *= 2;
        return 4 * (48 * pitch + 3 * 16 * 16) * sizeof(uint16_t);
    }

    void launch(CUfunction kernel, int groups, void** args) {
        if (!tfcuda::launch_kernel(ctx, kernel, groups, 1, 1, Plan::threads, 1, 1, 0, args))
            throw std::runtime_error(ctx.last_error);
    }

    void launch(Kernel kernel, int groups, void** args, size_t scratch = 0) {
        int threads = Plan::grouped(kernel) && kernel != Kernel::Attention ? 32 : Plan::threads;
        if (!tfcuda::launch_kernel(ctx, kernels[size_t(kernel)], groups, 1, 1, threads, 1, 1, scratch, args))
            throw std::runtime_error(ctx.last_error);
    }

    void gemm(const Op& op) {
        const auto& p = op.p;
        int64_t row_cost = 2LL * p.d * p.k;
        int tile = paced ? std::min(p.rows, int(std::max<int64_t>(16, budget / row_cost / 16 * 16))) : p.rows;
        auto a = op.args[0], b = op.args[1], bias = op.args[2], out = op.args[3];
        int item_size = p.mode == Float || p.mode == ResidualFloat ? 4 : 2;
        for (int first = 0; first < p.rows; first += tile) {
            Params slice = p;
            slice.rows = std::min(tile, p.rows - first);
            slice.work = slice.rows * p.d;
            account(row_cost * slice.rows);
            void* dst = buffer(out.plus(size_t(first) * p.d * item_size));
            if (p.first && slice.rows >= 128 && (p.mode == Store || p.mode == Gelu)) {
                // cuBLASLt adds the bias before its only rounding, so no second pass over the output is needed.
                if (!tfcuda::lt_gemm_nt(ctx, slice.rows, p.d, p.k, CUDA_R_16F, buffer(a.plus(size_t(first) * p.k * 2)),
                                        CUDA_R_16F, buffer(b), CUDA_R_16F, dst, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS,
                                        half_biases.at(bias.off), CUDA_R_16F))
                    throw std::runtime_error(ctx.last_error);
                if (p.mode == Gelu) {
                    void* args[]{&dst, &slice};
                    launch(gelu, (slice.work - 1) / (Plan::threads * 8) + 1, args);
                }
                continue;
            }
            bool direct = !p.first && (p.mode == Store || p.mode == Float);
            auto type = direct && p.mode == Store ? CUDA_R_16F : CUDA_R_32F;
            void* result = direct ? dst : accumulators;
            const void* lhs = buffer(a.plus(size_t(first) * p.k * 2));
            const void* rhs = buffer(b);
            if (!tfcuda::lt_gemm_nt(ctx, slice.rows, p.d, p.k, CUDA_R_16F, lhs, CUDA_R_16F, rhs, type, result))
                throw std::runtime_error(ctx.last_error);
            if (!direct) {
                void* bias_ptr = buffer(bias);
                void* args[]{&result, &bias_ptr, &dst, &slice};
                int items = p.mode == ResidualHalf ? 4 : 1;
                launch(Kernel::Epilogue, (slice.work - 1) / (Plan::threads * items) + 1, args);
            }
        }
    }
};

} // namespace

extern "C" {

const char* tf_vggt_last_error() { return last_error.c_str(); }

void* tf_vggt_create(const char* path, const char* shader, int device) {
    try {
        if (!path || !*path) throw std::runtime_error("Missing VGGT weight path");
        auto engine = std::make_unique<Engine>();
        engine->init(path, shader, device);
        last_error.clear();
        return engine.release();
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

void tf_vggt_destroy(void* handle) { delete static_cast<Engine*>(handle); }

// Input dtype 0 is float32 RGB in [0, 1]. Input dtype 1 is uint8 RGB.
int tf_vggt_reconstruct(void* handle, const void* input, int views, int height, int width,
                        int dtype, int interactive, float* camera_pose, float* depth,
                        float* depth_conf, float* world_points, float* world_conf) {
    try {
        validate_call(handle, input, camera_pose, depth, depth_conf, world_points, world_conf);
        auto* engine = static_cast<Engine*>(handle);
        TFCUDA_GUARD_CALL(engine, last_error, -1);
        engine->run(input, views, height, width, dtype, interactive != 0,
                    {camera_pose, depth, depth_conf, world_points, world_conf});
        last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}

} // extern "C"
