// SPDX-License-Identifier: MIT
#include "tf_cuda_core.h"
#include "engines/tf_htdemucs_forward.h"
#include "engines/tf_acestep_cuda_gemm.h"

#include <memory>
#include <mutex>
#include <sys/stat.h>

namespace {

using namespace htdemucs;
thread_local std::string last_error;

uint64_t unsigned_int(const tfcuda::JsonVal& value) {
    if (!value.is_int_literal || !value.has_u64)
        throw std::runtime_error("Expected a nonnegative integer in HTDemucs manifest");
    return value.uval;
}

class CudaEngine {
public:
    Config cfg{};
    bool fp32 = false;
    std::mutex mutex;

    ~CudaEngine() {
        if (!ctx.cu_ctx) return;
        cudaSetDevice(ctx.device_id);
        tfcuda::graph_clear(ctx);
        for (auto* ptr : {input, output, arena, sums}) if (ptr) cudaFree(ptr);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        tfcuda::JsonVal json;
        std::string error;
        if (!tfcuda::parse_json_file(std::string(path) + ".json", json, error))
            throw std::runtime_error(error);
        const auto& config = json.at("config");
        const auto& tensors = json.at("tensors");
        const auto& offsets = json.at("offsets");
        const auto& sources = json.at("source_names");
        using Value = tfcuda::JsonVal;
        if (json.get_str("format") != "tfw_htdemucs" || unsigned_int(json.at("version")) != 1 ||
            config.type != Value::J_OBJ || tensors.type != Value::J_OBJ || offsets.type != Value::J_OBJ ||
            offsets.oval.size() != tensors.oval.size() || sources.type != Value::J_ARR ||
            sources.aval.size() != 4)
            throw std::runtime_error("Invalid HTDemucs manifest");
        for (int i = 0; i < 4; ++i) {
            if (sources.aval[i].as_str() != source_names[i])
                throw std::runtime_error("Invalid HTDemucs source order");
        }
        cfg = Config::read([&](const char* key, int lo, int hi) {
            uint64_t value = unsigned_int(config.at(key));
            if (value < uint64_t(lo) || value > uint64_t(hi))
                throw std::runtime_error(std::string("Invalid HTDemucs ") + key);
            return int(value);
        });
        struct stat st{};
        if (stat(path, &st) || st.st_size <= 0 ||
            unsigned_int(json.at("total_bytes")) != uint64_t(st.st_size))
            throw std::runtime_error("HTDemucs weight file size does not match manifest");

        tfcuda::DeviceWeights span{nullptr, size_t(st.st_size)};
        for (const auto& entry : tensors.oval) {
            const auto& tensor = *entry.second;
            const auto& shape = tensor.at("shape");
            const auto& dtype = tensor.at("dtype");
            if (shape.type != Value::J_ARR || dtype.type != Value::J_STR)
                throw std::runtime_error("Invalid HTDemucs tensor descriptor");
            uint64_t off = unsigned_int(tensor.at("offset"));
            uint64_t bytes = unsigned_int(tensor.at("nbytes"));
            if (!bytes || off % 256 || !span.range_ok(off, bytes) ||
                unsigned_int(offsets.at(entry.first)) != off)
                throw std::runtime_error("Invalid HTDemucs tensor span");
            TensorSpec spec{size_t(off), size_t(bytes), {}, dtype.sval};
            for (const auto& dim : shape.aval) {
                uint64_t size = unsigned_int(dim);
                if (!size || size > INT32_MAX) throw std::runtime_error("Invalid HTDemucs tensor shape");
                spec.shape.push_back(int(size));
            }
            manifest.emplace(entry.first, std::move(spec));
        }
        validate_spans(manifest);
        // The released separator needs float activations. Packed matrix
        // weights remain FP16.
        fp32 = supports_float_decoder(cfg, cfg.segment_samples);
        graph = std::make_unique<Graph>(cfg, 1, manifest, DispatchPath::Portable, precision());

        if (!tfcuda::init_context(ctx, device)) throw std::runtime_error(ctx.last_error);
        if (!tfcuda::load_tfw_raw(ctx, path, weights)) throw std::runtime_error(ctx.last_error);
        if (weights.size_bytes != span.size_bytes)
            throw std::runtime_error("HTDemucs weights changed while being loaded");
        std::string source = shader && *shader ? shader : tfcuda::resolve_shader_path("tf_htdemucs.cu", "htdemucs");
        std::string code = tfcuda::read_text_file_str(source);
        if (code.empty()) throw std::runtime_error("Unable to read tf_htdemucs.cu");
        if (fp32) code.insert(0, "#define HT_FLOAT_ACTIVATIONS 1\n");
        int tile = 16;
        while (tile < cfg.bottom_channels / cfg.t_heads) tile *= 2;
        CUmodule module = tfcuda::compile_or_load_module(
            ctx, "htdemucs_cuda", code, {"-DHT_WMMA_WIDTH=" + std::to_string(tile)}, false);
        if (!module) throw std::runtime_error(ctx.last_error);
        for (size_t i = 0; i < kernel_names.size(); ++i) {
            kernels[i] = tfcuda::get_kernel(ctx, module, kernel_names[i]);
            if (!kernels[i]) throw std::runtime_error(ctx.last_error);
        }
        if (fp32) {
            promote = tfcuda::get_kernel(ctx, module, "ht_promote");
            if (!promote) throw std::runtime_error(ctx.last_error);
            dconv_input[0] = tfcuda::get_kernel(ctx, module, "ht_dconv_float_48");
            dconv_input[1] = tfcuda::get_kernel(ctx, module, "ht_dconv_float_96");
            if (!dconv_input[0] || !dconv_input[1]) throw std::runtime_error(ctx.last_error);
            for (size_t i = 0; i < glu_channels.size(); ++i) {
                const std::string channels = std::to_string(glu_channels[i]);
                glu_statistics[i] = tfcuda::get_kernel(ctx, module, ("ht_glu_statistics_" + channels).c_str());
                glu_residual[i] = tfcuda::get_kernel(ctx, module, ("ht_glu_residual_" + channels).c_str());
                if (!glu_statistics[i] || !glu_residual[i]) throw std::runtime_error(ctx.last_error);
            }
            glu_rewrite = tfcuda::get_kernel(ctx, module, "ht_glu_rewrite_48");
            if (!glu_rewrite) throw std::runtime_error(ctx.last_error);
            if (cfg.bottom_channels / cfg.t_heads == 64) {
                attention64 = tfcuda::get_kernel(ctx, module, "ht_attention_64");
                if (!attention64) throw std::runtime_error(ctx.last_error);
            }
            return;
        }
        dconv_input[0] = tfcuda::get_kernel(ctx, module, "ht_dconv_48");
        dconv_input[1] = tfcuda::get_kernel(ctx, module, "ht_dconv_96");
        dconv_output[0] = tfcuda::get_kernel(ctx, module, "ht_dconv_out_48");
        dconv_output[1] = tfcuda::get_kernel(ctx, module, "ht_dconv_out_96");
        if (!dconv_input[0] || !dconv_input[1] || !dconv_output[0] || !dconv_output[1])
            throw std::runtime_error(ctx.last_error);
    }

    Precision precision() const {
        return fp32 ? Precision::FloatActivations : Precision::Mixed;
    }

    void run(const float* audio, int length, float* stems, bool interactive, bool imitate_cufft_dc) {
        cufft_dc = imitate_cufft_dc;
        check(cudaSetDevice(ctx.device_id), "select HTDemucs CUDA device");
        if (graph->samples != length) {
            auto path = ctx.sm_arch >= 80 ? DispatchPath::Ampere : DispatchPath::Portable;
            graph = std::make_unique<Graph>(cfg, length, manifest, path, precision());
        }
        size_t in_bytes = size_t(length) * 2 * sizeof(float);
        size_t out_bytes = size_t(length) * cfg.sources * 2 * sizeof(float);
        reserve(input, input_cap, in_bytes);
        reserve(output, output_cap, out_bytes);
        reserve(arena, arena_cap, graph->arena_bytes);
        pacer.reset(interactive);
        size_t largest = 0;
        for (const auto& job : graph->operations) {
            if (fp32 && job.kernel == Kernel::Gemm) {
                const size_t count = size_t(job.p.n) * job.p.k;
                if (count > INT32_MAX || job.p.mode == PairedGlu)
                    throw std::runtime_error("Unsupported HTDemucs FP32 GEMM geometry");
                largest = std::max(largest, count * sizeof(float));
            } else if (job.kernel == Kernel::Gemm && job.args[2].location != Ref::Unused &&
                job.p.mode != Residual)
                largest = std::max(largest, size_t(pacer.rows(job)) * job.p.n * (job.p.mode == PairedGlu ? 2 : 1) * sizeof(float));
        }
        reserve(sums, sums_cap, largest);
        try {
            check(cudaMemcpyAsync(input, audio, in_bytes, cudaMemcpyHostToDevice, ctx.stream),
                  "upload HTDemucs input");
            if (interactive) {
                forward();
            } else {
                // Segment frames fit below the bit of the DC rule, which a captured graph keeps.
                const uint64_t key = (uint64_t(length) << 25) | (uint64_t(cufft_dc) << 24) | uint32_t(graph->frames);
                if (!tfcuda::graph_has(ctx, key)) {
                    tfcuda::GraphCaptureGuard capture(ctx);
                    if (!capture.begin()) throw std::runtime_error(ctx.last_error);
                    forward();
                    if (!capture.end(key)) throw std::runtime_error(ctx.last_error);
                }
                if (!tfcuda::graph_launch(ctx, key)) throw std::runtime_error(ctx.last_error);
            }
            check(cudaMemcpyAsync(stems, output, out_bytes, cudaMemcpyDeviceToHost, ctx.stream),
                  "download HTDemucs output");
            finish();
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
    Manifest manifest;
    std::unique_ptr<Graph> graph;
    std::array<CUfunction, size_t(Kernel::Count)> kernels{};
    uint8_t* input = nullptr;
    uint8_t* output = nullptr;
    uint8_t* arena = nullptr;
    uint8_t* sums = nullptr;
    bool cufft_dc = false;
    size_t input_cap = 0, output_cap = 0, arena_cap = 0, sums_cap = 0;
    Pacer pacer;
    std::array<CUfunction, 2> dconv_input{}, dconv_output{};
    std::array<CUfunction, glu_channels.size()> glu_statistics{}, glu_residual{};
    tfaudio::CudaGemm low_precision;
    CUfunction promote = nullptr, attention64 = nullptr, glu_rewrite = nullptr;


    void forward() {
        for (auto op : graph->operations) {
            if (op.kernel == Kernel::Attention && attention64 && !pacer.interactive) {
                op.groups = ceil_div(op.p.m, 64) * op.p.k;
                op.lanes = 128;
            } else if (op.kernel == Kernel::Attention && !fp32 && ctx.sm_arch >= 80) {
                op.groups = ceil_div(op.p.m, 16) * op.p.k;
                op.lanes = 32;
            }
            if (op.kernel == Kernel::Unfold && op.p.mode == DConvProjection)
                op.lanes = fp32 ? 256 : 64;
            if (op.kernel == Kernel::Istft) op.p.mode = cufft_dc;
            if (op.kernel == Kernel::Gemm) {
                gemm(op);
                continue;
            }
            int slice = pacer.groups(op);
            for (int first = 0; first < op.groups; first += slice) {
                int groups = std::min(slice, op.groups - first);
                pacer.queue(Pacer::dispatch_cost(op, groups), [&] { finish(); });
                Params p = op.p;
                p.base = first;
                std::array<void*, 8> args{};
                for (size_t i = 0; i < args.size(); ++i) args[i] = buffer(op.args[i]);
                launch(op.kernel, groups, op.lanes, p, args);
            }
        }
    }

    static void check(cudaError_t status, const char* what) {
        if (status != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }

    void reserve(uint8_t*& ptr, size_t& capacity, size_t bytes) {
        if (capacity >= bytes) return;
        uint8_t* fresh = nullptr;
        check(cudaMalloc(&fresh, bytes), "allocate HTDemucs CUDA scratch");
        tfcuda::graph_clear(ctx);
        if (ptr) cudaFree(ptr);
        ptr = fresh;
        capacity = bytes;
    }

    void* buffer(Ref ref) const {
        switch (ref.location) {
            case Ref::Input: return input;
            case Ref::Output: return output;
            case Ref::Arena: return arena + ref.off;
            case Ref::Weights: return weights.ptr_at(ref.off);
            default: return nullptr;
        }
    }

    void finish() {
        check(cudaStreamSynchronize(ctx.stream), "synchronize HTDemucs inference");
    }

    struct Entry { CUfunction function; int buffers; };

    // The kernel that runs an operation and how many buffers it takes. Interactive runs keep the
    // portable attention, whose slices are shorter.
    Entry entry(Kernel op, const Params& p) const {
        constexpr std::array<int, size_t(Kernel::Count)> argc{1, 3, 2, 2, 3, 2, 7, 3, 3, 2, 3, 4, 5, 3, 2};
        if (op == Kernel::Attention && attention64 && !pacer.interactive) return {attention64, argc[size_t(op)]};
        if (op == Kernel::Unfold) {
            switch (p.mode) {
                case DConvProjection: return {dconv_input[p.c == 48 ? 0 : 1], 4};
                case DConvOutput: return {dconv_output[p.c == 48 ? 0 : 1], 7};
                case GluStatistics: return {glu_statistics.at(glu_index(p.c)), 4};
                case GluResidual: return {glu_residual.at(glu_index(p.c)), 8};
                case GluRewrite: return {glu_rewrite, 4};
                default: break;
            }
        }
        return {kernels[size_t(op)], argc[size_t(op)]};
    }

    void launch(Kernel op, int groups, int lanes, Params p, std::array<void*, 8> args) {
        const auto [function, count] = entry(op, p);
        void* params[9]{};
        for (int i = 0; i < count; ++i) params[i] = &args[i];
        params[count] = &p;
        if (!tfcuda::launch_kernel(ctx, function, groups, 1, 1, lanes, 1, 1, 0, params))
            throw std::runtime_error(ctx.last_error);
    }

    void gemm(const Dispatch& op) {
        if (fp32) {
            void* src = buffer(op.args[1]);
            int count = op.p.n * op.p.k; // checked when reserving sums
            void* params[] = {&src, &sums, &count};
            if (!tfcuda::launch_kernel(ctx, promote, ceil_div(count, 256), 1, 1, 256, 1, 1, 0, params))
                throw std::runtime_error(ctx.last_error);
        }
        int slice = pacer.rows(op);
        for (int first = 0; first < op.p.m; first += slice) {
            Params p = op.p;
            p.m = std::min(slice, op.p.m - first);
            pacer.queue(2LL * p.m * p.n * p.k, [&] { finish(); });
            if (fp32) {
                // In-place bias/activation is safe for these one-output epilogues.
                void* input = buffer(op.args[0].shifted(size_t(first) * p.k * sizeof(float)));
                void* output = buffer(op.args[3].shifted(size_t(first) * p.n * sizeof(float)));
                // Avoid a second read/write of wide projections. Fail on an
                // execution error, and use the explicit kernel when the
                // layout has no supported Lt bias epilogue.
                if (void* bias = buffer(op.args[2]); bias && p.mode == Store &&
                    !pacer.interactive && tfcuda::lt_gemm_nt_supports_epilogue(
                        ctx, p.m, p.n, p.k, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F,
                        CUBLASLT_EPILOGUE_BIAS)) {
                    if (!tfcuda::lt_gemm_nt(ctx, p.m, p.n, p.k, CUDA_R_32F, input,
                                           CUDA_R_32F, sums, CUDA_R_32F, output,
                                           1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, bias))
                        throw std::runtime_error(ctx.last_error);
                    continue;
                }
                if (!tfcuda::lt_gemm_nt(ctx, p.m, p.n, p.k, CUDA_R_32F, input,
                                       CUDA_R_32F, sums, CUDA_R_32F, output,
                                       1.0f, p.mode == Residual ? 1.0f : 0.0f))
                    throw std::runtime_error(ctx.last_error);
                if (void* bias = buffer(op.args[2]))
                    launch(Kernel::Gemm, ceil_div(p.m * p.n, threads), threads, p, {output, bias, output});
                continue;
            }
            Ref x = op.args[0].shifted(size_t(first) * p.k * 2);
            Ref y = op.args[3].shifted(size_t(first) * p.n * (p.mode == Residual ? 4 : 2));
            void* bias = buffer(op.args[2]);
            void* out = buffer(y);
            if (ctx.sm_arch >= 80 && p.c && p.k <= 384 &&
                low_precision.run(ctx, p.m, p.n, p.k, buffer(x), buffer(op.args[1]), out, false))
                continue;
            bool residual = p.mode == Residual;
            if (bias && residual &&
                tfcuda::lt_gemm_nt(ctx, p.m, p.n, p.k, CUDA_R_16F, buffer(x),
                                   CUDA_R_16F, buffer(op.args[1]), CUDA_R_32F,
                                   out, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, bias))
                continue;
            const bool paired = p.mode == PairedGlu;
            void* product = bias && !residual ? sums : out;
            if (!tfcuda::lt_gemm_nt(ctx, p.m, paired ? 2 * p.n : p.n, p.k, CUDA_R_16F, buffer(x),
                                   CUDA_R_16F, buffer(op.args[1]), bias ? CUDA_R_32F : CUDA_R_16F,
                                   product, 1.0f, residual ? 1.0f : 0.0f))
                throw std::runtime_error(ctx.last_error);
            if (bias)
                launch(Kernel::Gemm, ceil_div(p.m * p.n, threads), threads, p, {product, bias, out});
        }
    }
};

} // namespace

extern "C" {

const char* tf_htdemucs_last_error() { return last_error.c_str(); }

int tf_htdemucs_precision_flags(void* handle) {
    auto* engine = static_cast<CudaEngine*>(handle);
    return engine ? int(engine->fp32) : -1;
}

void* tf_htdemucs_create(const char* path, const char* shader, int device) {
    try {
        last_error.clear();
        if (!path || !*path) throw std::runtime_error("Missing HTDemucs weight path");
        auto engine = std::make_unique<CudaEngine>();
        engine->init(path, shader, device);
        return engine.release();
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

void tf_htdemucs_destroy(void* handle) {
    delete static_cast<CudaEngine*>(handle);
}


// cufft_dc says that the inverse FFT of the stock model unpacks an imaginary DC bin where this call would run.
int tf_htdemucs_separate(void* handle, const float* audio, int length, int mode, int cufft_dc, float* stems) {
    try {
        last_error.clear();
        if (!handle || !audio || !stems || length <= 0 ||
            !std::all_of(audio, audio + size_t(2) * length, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("Expected nonempty finite stereo PCM for HTDemucs");
        auto& engine = *static_cast<CudaEngine*>(handle);
        std::lock_guard<std::mutex> guard(engine.mutex);
        separate_track(engine.cfg, audio, length, stems, [&](const float* in, int n, float* out) {
            engine.run(in, n, out, mode != 0, cufft_dc != 0);
        });
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}

} // extern "C"
