// SPDX-License-Identifier: MIT
#include "tf_cuda_core.h"
#include "tf_vieneu_pipeline.h"

#include <limits>
#include <memory>
#include <unordered_map>
#include <unordered_set>

namespace {

static thread_local std::string g_last_error;

struct Cuda {
    using View = uint8_t*;
    tfcuda::Context ctx;
    tfcuda::MappedWeights mapped;
    std::unordered_set<View> allocations;
    std::unordered_map<std::string, size_t> offsets, lengths;
    std::unordered_map<std::string, int> settings;
    std::unordered_map<std::string, CUfunction> kernels;
    CUfunction gemv_kernels[3][2]{};
    bool initialized = false;

    ~Cuda() {
        if (initialized) cudaSetDevice(ctx.device_id);
        abort();
        tfcuda::graph_clear(ctx);
        for (auto v : allocations) cudaFree(v);
        tfcuda::free_tfw_weights(mapped);
        tfcuda::destroy_context(ctx);
    }

    void init(const char* engine, const char* path) {
        const std::string shader = engine && *engine ? engine : tfcuda::resolve_shader_path("tf_vieneu_tts_cuda.cuh", "vieneu_tts");
        const std::string source = tfcuda::read_text_file_str(shader);
        if (source.empty()) throw std::runtime_error("Could not read VieNeu CUDA shader");
        check(tfcuda::init_context(ctx, 0, 32));
        initialized = true;
        if (ctx.sm_arch < 75) throw std::runtime_error("VieNeu requires Turing or newer for MMA attention");
        tfcuda::JsonVal root;
        std::string error;
        if (!tfcuda::parse_json_file(std::string(path) + ".json", root, error))
            throw std::runtime_error(error);
        if (root.get_str("format") != "tfw_vieneu_tts")
            throw std::runtime_error("Invalid VieNeu weight manifest");
        for (const char* name : {"acoustic_layers", "speaker", "codec_channels"}) {
            const auto& value = root.at(name);
            if (value.type != tfcuda::JsonVal::J_NUM || !value.is_int ||
                value.ival < 0 || value.ival > std::numeric_limits<int>::max())
                throw std::runtime_error("Invalid VieNeu manifest setting");
            settings.emplace(name, int(value.ival));
        }
        const auto& tensors = root.at("tensors");
        if (tensors.type != tfcuda::JsonVal::J_OBJ) throw std::runtime_error("Missing tensor spans");
        for (const auto& pair : tensors.oval) {
            const auto& offset = pair.second->at("offset");
            const auto& bytes = pair.second->at("nbytes");
            if (offset.type != tfcuda::JsonVal::J_NUM || !offset.is_int || offset.ival < 0 ||
                bytes.type != tfcuda::JsonVal::J_NUM || !bytes.is_int || bytes.ival <= 0)
                throw std::runtime_error("Malformed tensor span");
            offsets.emplace(pair.first, offset.as_u64());
            lengths.emplace(pair.first, bytes.as_u64());
        }
        CUmodule mod = tfcuda::compile_or_load_module(ctx, "tf_vieneu_tts_cuda", source);
        check(mod != nullptr);
        for (const char* name : {"vt_cast", "vt_embed", "vt_slot", "vt_norm", "vt_qkv", "vt_residual",
                                "vt_act", "vt_dequant", "vt_patch", "vt_mono", "vt_advance", "vt_sample",
                                "vt_attend_decode", "vt_attend_prefill", "vt_bias", "vt_codec_qkv", "vt_codec_gelu", "vt_codec_attend"}) {
            CUfunction fn = tfcuda::get_kernel(ctx, mod, name);
            check(fn != nullptr);
            kernels.emplace(name, fn);
        }
        const char* names[3][2] = {{"vt_gemv_half", "vt_gemv_half_swiglu"},
                                   {"vt_gemv_q8", "vt_gemv_q8_swiglu"},
                                   {"vt_gemv_bf12", "vt_gemv_bf12_swiglu"}};
        for (int format = 0; format < 3; ++format) {
            for (int epi = 0; epi < 2; ++epi) {
                gemv_kernels[format][epi] = tfcuda::get_kernel(ctx, mod, names[format][epi]);
                check(gemv_kernels[format][epi] != nullptr);
            }
        }
        check(tfcuda::load_tfw_weights(ctx, path, mapped, true));
    }

    void check(bool result) {
        if (!result) throw std::runtime_error(ctx.last_error.empty() ? "VieNeu CUDA call failed" : ctx.last_error);
    }
    static void runtime(cudaError_t result) {
        if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
    }

    int setting(const char* name) const { return settings.at(name); }
    View blob() const { return static_cast<View>(mapped.d_ptr); }
    size_t offset(View v) const { return size_t(v - blob()); }
    View sub(View v, size_t start) const { return v + start; }

    View weight(const std::string& name, size_t bytes) const {
        std::string missing;
        size_t start = tfcuda::tfw_require(offsets, name, missing);
        if (!missing.empty() || (start & 255) || lengths.at(name) != bytes ||
            start > mapped.file_size || bytes > mapped.file_size - start)
            throw std::runtime_error("Invalid weight tensor " + name);
        return blob() + start;
    }

    size_t validate_escapes(View ptr, int rows, int cols, const std::string& name) const {
        const auto* host = static_cast<const uint8_t*>(mapped.host_ptr);
        const auto* p = reinterpret_cast<const int*>(host + offset(ptr));
        if (p[0] != 0) throw std::runtime_error("Invalid escape pointer for " + name);
        for (int i = 0; i < rows; ++i)
            if (p[i + 1] < p[i] || p[i + 1] - p[i] > cols)
                throw std::runtime_error("Invalid escape pointer for " + name);
        size_t count = size_t(p[rows]);
        const View col = weight(name + ".ec", 2 * std::max<size_t>(1, count));
        const auto* values = reinterpret_cast<const uint16_t*>(host + offset(col));
        if (std::any_of(values, values + count, [cols](uint16_t c) { return c >= cols; }))
            throw std::runtime_error("Invalid escape column for " + name);
        return std::max<size_t>(1, count);
    }

    View alloc(size_t size) {
        View ptr = nullptr;
        runtime(cudaMalloc(reinterpret_cast<void**>(&ptr), size));
        try {
            allocations.insert(ptr);
        } catch (...) {
            cudaFree(ptr);
            throw;
        }
        return ptr;
    }

    void release(View& view) {
        if (!view) return;
        runtime(cudaFree(view));
        allocations.erase(view);
        view = nullptr;
    }
    void upload(View v, const void* src, size_t n) {
        runtime(cudaMemcpyAsync(v, src, n, cudaMemcpyHostToDevice, ctx.stream));
    }
    void download(View v, void* dst, size_t n) { runtime(cudaMemcpy(dst, v, n, cudaMemcpyDeviceToHost)); }

    void begin(bool) {}
    void slice() {}
    void finish() {
        runtime(cudaStreamSynchronize(ctx.stream));
        tfcuda::flush_autotune_cache(ctx);
    }
    void abort() noexcept {
        if (ctx.stream) cudaStreamSynchronize(ctx.stream);
    }

    template <typename... Args>
    void dispatch(CUfunction fn, int x, int y, int threads, Args... args) {
        void* params[] = {static_cast<void*>(&args)...};
        check(tfcuda::launch_kernel(ctx, fn, x, y, 1, threads, 1, 1, 0, params));
    }

    template <typename... Args>
    void launch(const char* name, int groups, int threads, const Args&... args) {
        dispatch(kernels.at(name), groups, 1, threads, args...);
    }
    void gemm(View x, View weight, View y, int rows, int n, int k, View bias, bool fp32) {
        const auto dtype = fp32 ? CUDA_R_32F : CUDA_R_16F;
        check(tfcuda::lt_gemm(ctx, rows, n, k, false, true, dtype, x, k, dtype, weight, k,
                             CUDA_R_32F, y, n, 1.0f, 0.0f, CUBLASLT_EPILOGUE_DEFAULT,
                             nullptr, CUDA_R_32F, 1, 0, 0, 0, fp32));
        if (bias) launch("vt_bias", (rows * n + 127) / 128, 128, y, bias, vieneu::Rows{rows, n, 0, 0});
    }
    void gemv(View x, const vieneu::Matrix<View>& w, View y, vieneu::Gemv p) {
        const View a = p.format == 0 ? w.f : p.format == 1 ? w.q : w.hi;
        const View b = p.format == 1 ? w.scale : p.format == 2 ? w.lo : w.f;
        dispatch(gemv_kernels[p.format][p.epi], (p.n + 3) / 4, 1, 128, x, a, b, w.ptr, w.col, w.val, y, p);
    }
    void attention(View q, View k, View v, View out, View position, const vieneu::Attend& p, bool fp32) {
        if (fp32) {
            dispatch(kernels.at("vt_codec_attend"), (p.rows + 15) / 16, p.heads, 32, q, k, v, out, p);
        } else if (p.rows == 1) {
            launch("vt_attend_decode", p.heads, 128, q, k, v, out, position, p);
        } else {
            dispatch(kernels.at("vt_attend_prefill"), (p.rows + 63) / 64, p.heads, 128, q, k, v, out, p);
        }
    }

    template <typename F>
    void replay(bool graph, int key, F&& f) {
        if (!graph) { f(); return; }
        if (!tfcuda::graph_has(ctx, key)) {
            tfcuda::GraphCaptureGuard guard(ctx);
            check(guard.begin());
            f();
            check(guard.end(key));
        }
        check(tfcuda::graph_launch(ctx, key));
    }
};

struct Engine : vieneu::Pipeline<Cuda> {
    tfcuda::Context& ctx = gpu.ctx;
};
}  // namespace

extern "C" void* tf_vieneu_tts_create(const char* engine, const char* path) {
    try {
        if (!path) throw std::invalid_argument("Missing weights path");
        auto e = std::make_unique<Engine>();
        e->gpu.init(engine, path);
        e->bind();
        e->gpu.finish();
        tfcuda::release_host_mmap(e->gpu.mapped);
        return e.release();
    } catch (const std::exception& error) {
        g_last_error = error.what();
        return nullptr;
    }
}

extern "C" void tf_vieneu_tts_destroy(void* handle) { delete static_cast<Engine*>(handle); }

#define VT_CALL_GUARD(e) TFCUDA_GUARD_CALL(e, g_last_error, -1)
#include "tf_vieneu_api.h"
