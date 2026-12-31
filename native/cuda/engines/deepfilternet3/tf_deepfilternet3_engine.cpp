// SPDX-License-Identifier: MIT OR Apache-2.0
#include "tf_cuda_core.h"
#include "tf_cuda_persistent.h"
#include "engines/tf_deepfilternet3_forward.h"

#include <memory>
#include <mutex>

namespace {

using namespace deepfilternet3;
thread_local std::string last_error;

size_t unsigned_value(const tfcuda::JsonVal& value, const std::string& field) {
    require(value.type == tfcuda::JsonVal::J_NUM && value.is_int_literal && value.has_u64 &&
            value.uval <= std::numeric_limits<size_t>::max(), "Invalid DeepFilterNet3 " + field);
    return size_t(value.uval);
}

void check(cudaError_t status, const char* action) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
}

class CudaEngine {
public:
    ~CudaEngine() {
        if (!ctx.cu_ctx) return;
        cudaSetDevice(ctx.device_id);
        tfcuda::graph_clear(ctx);
        for (auto* ptr : buffers) {
            if (ptr) cudaFree(ptr);
        }
        persistent_gru.release();
        gru_chain.release();
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        tfcuda::JsonVal manifest;
        std::string error;
        if (!tfcuda::parse_json_file(std::string(path) + ".json", manifest, error))
            throw std::runtime_error(error);
        const size_t total = read_manifest(manifest);
        validate_spans(tensors, [total](size_t off, size_t bytes) {
            return off <= total && bytes <= total - off;
        });
        Builder(config, tensors, 1, false).build();

        if (!tfcuda::init_context(ctx, device)) throw std::runtime_error(ctx.last_error);
        if (!tfcuda::load_tfw_raw(ctx, path, weights)) throw std::runtime_error(ctx.last_error);
        require(total == weights.size_bytes, "Invalid DeepFilterNet3 manifest total_bytes");
        validate_spans(tensors, [&](size_t off, size_t bytes) {
            return weights.range_ok(off, bytes);
        });

        const std::string source = shader && *shader ? shader
            : tfcuda::resolve_shader_path("tf_deepfilternet3.cu", "deepfilternet3");
        const std::string cuda = tfcuda::read_text_file_str(source);
        require(!cuda.empty(), "Unable to read tf_deepfilternet3.cu");
        CUmodule mod = tfcuda::compile_or_load_module(ctx, "deepfilternet3", cuda, {}, false);
        if (!mod) throw std::runtime_error(ctx.last_error);
        for (size_t i = 0; i < kernels.size(); ++i) {
            kernels[i] = tfcuda::get_kernel(ctx, mod, kernel_names[i]);
            if (!kernels[i]) throw std::runtime_error(ctx.last_error);
        }
        persistent_gru.load(ctx, mod, "df3_gru_persistent", gru_blocks, gru_threads); // else the sliced schedule
        gru_chain.load(ctx, mod, "df3_gru_chain", chain_units * gru_blocks, gru_threads); // else one layer at a time
        const auto data = make_tables(config);
        const size_t bytes = data.size() * sizeof(float);
        allocate(Tables, bytes);
        check(tfcuda::upload(ctx, buffers[Tables], data.data(), bytes),
              "upload DeepFilterNet3 spectral tables");
    }

    void run(const float* pcm, int count, float* enhanced, bool interactive) {
        std::lock_guard<std::mutex> guard(mutex);
        check(cudaSetDevice(ctx.device_id), "select DeepFilterNet3 CUDA device");
        const uint64_t frames = (int64_t(count) + config.fft) / config.hop;
        // All lengths in this frame bucket have the same analysis and synthesis
        // geometry. Zero-fill the input tail and crop after replay.
        const int extent = interactive ? count : int(std::min<int64_t>(
            (frames + 1) * config.hop - config.fft - 1, std::numeric_limits<int>::max()));
        if (extent != plan_count || interactive != plan_interactive) {
            const auto schedule = gru_chain ? GruSchedule::ChainedDecoders
                : persistent_gru ? GruSchedule::Persistent : GruSchedule::Sliced;
            plan = Builder(config, tensors, extent, interactive, true, false, schedule).build();
            plan_count = extent;
            plan_interactive = interactive;
        }

        const size_t bytes = size_t(count) * sizeof(float);
        const size_t extent_bytes = size_t(extent) * sizeof(float);
        allocate(Input, extent_bytes);
        allocate(Output, extent_bytes);
        allocate(Scratch, plan.scratch);

        try {
            check(cudaMemcpyAsync(buffers[Input], pcm, bytes, cudaMemcpyHostToDevice, ctx.stream),
                  "upload DeepFilterNet3 PCM");
            if (extent_bytes > bytes)
                check(cudaMemsetAsync(buffers[Input] + bytes, 0, extent_bytes - bytes, ctx.stream),
                      "zero DeepFilterNet3 PCM tail");
            if (interactive) {
                Pacer pacer;
                for (size_t i = 0; i < plan.ops.size(); ++i) {
                    launch(plan.ops[i]);
                    if (i + 1 < plan.ops.size() && pacer.full(plan.ops[i].cost)) {
                        check(cudaStreamSynchronize(ctx.stream), "yield DeepFilterNet3 CUDA stream");
                        pacer.yield();
                    }
                }
            } else {
                // Captures again instead of a call without a graph: that one would time the GEMM algorithms and
                // could choose another one, with other rounding.
                for (int left = tfcuda::kCaptureTries - 1; !tfcuda::graph_has(ctx, frames); --left) {
                    tfcuda::GraphCaptureGuard capture(ctx);
                    try {
                        if (!capture.begin()) throw std::runtime_error(ctx.last_error);
                        for (const auto& op : plan.ops) launch(op);
                        if (!capture.end(frames)) throw std::runtime_error(ctx.last_error);
                    } catch (const std::runtime_error&) {
                        if (left == 0) throw;
                    }
                }
                if (!tfcuda::graph_launch(ctx, frames)) throw std::runtime_error(ctx.last_error);
            }
            check(cudaMemcpyAsync(enhanced, buffers[Output], bytes, cudaMemcpyDeviceToHost, ctx.stream),
                  "download DeepFilterNet3 PCM");
            check(cudaStreamSynchronize(ctx.stream), "synchronize DeepFilterNet3 CUDA inference");
            tfcuda::graph_evict_if_over(ctx, 8);
            tfcuda::flush_autotune_cache(ctx);
        } catch (...) {
            cudaStreamSynchronize(ctx.stream);
            throw;
        }
    }

private:
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    std::mutex mutex;
    Config config{};
    Tensors tensors;
    Plan plan;
    int plan_count = 0;
    bool plan_interactive = false;
    std::array<CUfunction, size_t(Kernel::Count)> kernels{};
    static constexpr int gru_blocks = 16, chain_units = 6;
    tfcuda::PersistentKernel persistent_gru, gru_chain;
    std::array<uint8_t*, FirstTensor> buffers{};
    std::array<size_t, FirstTensor> capacities{};

    size_t read_manifest(const tfcuda::JsonVal& json) {
        using Json = tfcuda::JsonVal;
        require(json.get_str("format") == "tfw_deepfilternet3" &&
                unsigned_value(json.at("version"), "manifest version") == 1,
                "Invalid DeepFilterNet3 manifest format or version");
        const auto& cfg = json.at("config");
        const auto& entries = json.at("tensors");
        const auto& bands = json.at("erb_widths");
        require(cfg.type == Json::J_OBJ && entries.type == Json::J_OBJ && bands.type == Json::J_ARR &&
                bands.aval.size() <= max_fft / 2 + 1,
                "Invalid DeepFilterNet3 configuration, tensors or ERB widths");
        const auto* dropout = cfg.get("lsnr_dropout");
        require(!dropout || (dropout->type == Json::J_BOOL && !dropout->bval),
                "Unsupported DeepFilterNet3 LSNR dropout");
        std::vector<int> widths;
        for (const auto& value : bands.aval) {
            const size_t width = unsigned_value(value, "ERB width");
            require(width > 0 && width <= max_fft / 2 + 1, "Invalid DeepFilterNet3 ERB width");
            widths.push_back(int(width));
        }
        config = read_config([&](const char* name, int fallback, int low, int high) {
            const auto* value = cfg.get(name);
            const size_t v = value ? unsigned_value(*value, name) : size_t(fallback);
            require(v >= size_t(low) && v <= size_t(high), std::string("Invalid DeepFilterNet3 ") + name);
            return int(v);
        }, [&](const char* name, float fallback, float low, float high) {
            const auto* value = cfg.get(name);
            require(!value || value->type == Json::J_NUM, std::string("Invalid DeepFilterNet3 ") + name);
            const double v = value ? value->as_double() : fallback;
            require(v >= low && v <= high, std::string("Invalid DeepFilterNet3 ") + name);
            return float(v);
        }, std::move(widths));

        const auto* offsets = json.get("offsets");
        require(!offsets || (offsets->type == Json::J_OBJ && offsets->oval.size() == entries.oval.size()),
                "Invalid DeepFilterNet3 offset table");
        for (const auto& item : entries.oval) {
            const auto& name = item.first;
            const auto& entry = *item.second;
            const auto& shape = entry.at("shape");
            require(shape.type == Json::J_ARR && shape.aval.size() <= 4,
                    "Invalid DeepFilterNet3 descriptor for " + name);
            Tensor t{unsigned_value(entry.at("offset"), name), unsigned_value(entry.at("nbytes"), name),
                     {}, entry.get_str("dtype")};
            for (const auto& dim : shape.aval) {
                const size_t n = unsigned_value(dim, name);
                require(n <= size_t(std::numeric_limits<int>::max()), "Invalid DeepFilterNet3 shape for " + name);
                t.shape.push_back(int(n));
            }
            require(!offsets || unsigned_value(offsets->at(name), name) == t.offset,
                    "Inconsistent DeepFilterNet3 offset for " + name);
            tensors.emplace(name, std::move(t));
        }
        return unsigned_value(json.at("total_bytes"), "total_bytes");
    }

    void allocate(Buffer slot, size_t bytes) {
        if (bytes <= capacities[slot]) return;
        uint8_t* fresh = nullptr;
        check(cudaMalloc(&fresh, bytes), "allocate DeepFilterNet3 CUDA buffer");
        tfcuda::graph_clear(ctx);
        if (buffers[slot]) cudaFree(buffers[slot]);
        buffers[slot] = fresh;
        capacities[slot] = bytes;
    }

    void* buffer(Ref ref) const {
        return ref.slot == Weights ? weights.ptr_at(ref.offset) : buffers[ref.slot] + ref.offset;
    }

    void launch_chain(const Dispatch& op) {
        struct Unit { void *input, *weights, *bias, *output; };
        std::array<Unit, chain_units> units{};
        const int h = op.p.ci;
        for (int i = 0; i < 2; ++i) {
            std::array<void*, 9> at{};
            for (size_t k = 0; k < at.size(); ++k) at[k] = buffer(op.args[9 * i + k]);
            units[3 * i] = {at[0], at[1], at[2], at[3]};
            units[3 * i + 1] = {at[3], at[4], nullptr, at[5]};
            units[3 * i + 2] = {at[5], at[6], at[7], at[8]};
        }
        if (op.p.base == 0) {
            for (int i = 0; i < chain_units; ++i) // a value is ready once it is not all ones
                check(cudaMemsetAsync(units[i].output, 0xff, size_t(op.p.frames) * h * (i % 3 == 1 ? 3 : 1) * sizeof(float),
                                      ctx.stream), "clear DeepFilterNet3 recurrent states");
        }
        Params p = op.p;
        void* args[] = {&units, &p};
        gru_chain.launch(ctx, args);
    }

    void launch(const Dispatch& op) {
        if (op.kernel == Kernel::Gru && op.group_count == chain_units) return launch_chain(op);
        std::array<void*, 6> ptrs{};
        for (size_t i = 0; i < ptrs.size(); ++i) ptrs[i] = buffer(op.args[i]);
        Params p = op.p;
        if (op.kernel == Kernel::Gemm) {
            const bool bias = p.flags & HasBias;
            const auto epilogue = p.act == Relu ? CUBLASLT_EPILOGUE_RELU_BIAS
                : bias ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
            if (tfcuda::lt_gemm_nt(ctx, p.rows, p.n, p.k, CUDA_R_16F, ptrs[0], CUDA_R_16F, ptrs[1],
                                  CUDA_R_32F, ptrs[2], 1, 0, epilogue, bias ? ptrs[3] : nullptr))
                return;
        }
        void* args[] = {&ptrs[0], &ptrs[1], &ptrs[2], &ptrs[3], &ptrs[4], &ptrs[5], &p};
        if (op.kernel == Kernel::Gru && persistent_gru && !plan_interactive && p.ci == 256) {
            ptrs[4] = persistent_gru.arrived;
            persistent_gru.launch(ctx, args);
            return;
        }
        const int lanes = op.kernel == Kernel::Gru ? 4 * gru_threads : op.thread_count;
        if (!tfcuda::launch_kernel(ctx, kernels[size_t(op.kernel)], op.group_count, 1, 1,
                                  lanes, 1, 1, 0, args))
            throw std::runtime_error(ctx.last_error);
    }
};

} // namespace

extern "C" {

const char* tf_deepfilternet3_last_error() { return last_error.c_str(); }

void* tf_deepfilternet3_create(const char* path, const char* shader, int device) {
    try {
        last_error.clear();
        require(path && *path, "Missing DeepFilterNet3 weight path");
        auto engine = std::make_unique<CudaEngine>();
        engine->init(path, shader, device);
        return engine.release();
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

void tf_deepfilternet3_destroy(void* handle) {
    delete static_cast<CudaEngine*>(handle);
}

int tf_deepfilternet3_enhance(void* handle, const float* pcm, int samples, int interactive, float* out) {
    try {
        last_error.clear();
        require(handle && samples >= 0 && (samples == 0 || (pcm && out)),
                "Invalid DeepFilterNet3 PCM arguments");
        if (samples) static_cast<CudaEngine*>(handle)->run(pcm, samples, out, interactive != 0);
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}

} // extern "C"
