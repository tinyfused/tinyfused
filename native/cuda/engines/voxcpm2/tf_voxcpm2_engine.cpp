// SPDX-License-Identifier: MIT
#include "tf_cuda_core.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <unordered_set>

namespace {

thread_local std::string last_error;

void check(bool good, const std::string& message) {
    if (!good) throw std::runtime_error(message);
}

struct View {
    unsigned char* ptr = nullptr;
    explicit operator bool() const { return ptr != nullptr; }
    View sub(size_t bytes) const { return {ptr + bytes}; }
};

struct Manifest {
    tfcuda::JsonVal root;
    std::unordered_map<std::string, uint64_t> offsets;

    void load(const std::string& path) {
        std::string err;
        if (!tfcuda::parse_json_file(path, root, err)) throw std::runtime_error(err);
        check(root.get_str("format") == "tfw_voxcpm2", "Expected VoxCPM2 weights");
        const auto& table = root.at("offsets");
        check(table.type == tfcuda::JsonVal::J_OBJ, "Missing offsets");
        for (const auto& entry : table.oval) {
            const auto& n = *entry.second;
            check(n.type == tfcuda::JsonVal::J_NUM && n.is_int && n.dval >= 0, "Invalid tensor offset");
            offsets.emplace(entry.first, n.as_u64());
        }
    }

    const tfcuda::JsonVal& field(const char* section, const char* key) const {
        const auto& cfg = root.at("config");
        return (*section ? cfg.at(section) : cfg).at(key);
    }

    static int int_value(const tfcuda::JsonVal& value, int lo, int hi) {
        const double n = value.as_double();
        check(value.type == tfcuda::JsonVal::J_NUM && n >= lo && n <= hi && n == std::floor(n),
              "Invalid integer manifest field");
        return int(n);
    }

    int integer(const char* section, const char* key, int lo, int hi) const {
        return int_value(field(section, key), lo, hi);
    }

    float real(const char* section, const char* key, float lo, float hi) const {
        const auto& value = field(section, key);
        const float n = value.as_float();
        check(value.type == tfcuda::JsonVal::J_NUM && n >= lo && n <= hi, "Invalid float manifest field");
        return n;
    }

    std::vector<int> integers(const char* key, int lo, int hi, size_t max_count) const {
        const auto& values = field("", key);
        check(values.type == tfcuda::JsonVal::J_ARR && values.aval.size() <= max_count,
              "Invalid array manifest field");
        std::vector<int> result;
        for (const auto& value : values.aval) result.push_back(int_value(value, lo, hi));
        return result;
    }

    int precision() const {
        const std::array<std::string, 4> names{"fp16", "bf12", "q8", "q4"};
        auto found = std::find(names.begin(), names.end(), root.get_str("precision"));
        check(found != names.end(), "Unsupported VoxCPM2 precision");
        return int(found - names.begin());
    }

    int escape_count(const std::string& name, size_t count) const {
        return int_value(root.at("escapes").at(name), 0, int(count));
    }
};

class Backend {
    tfcuda::DeviceWeights weights;
    std::vector<void*> allocations;
    std::unordered_map<std::string, CUfunction> kernels;
    std::unordered_set<unsigned> warmed;
    CUmodule module = nullptr;

    static void status(cudaError_t result) {
        if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
    }

    void clear() noexcept {
        if (ctx.stream) {
            cudaSetDevice(ctx.device_id);
            cudaStreamSynchronize(ctx.stream);
            tfcuda::graph_clear(ctx);
        }
        for (void* p : allocations) cudaFree(p);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

public:
    tfcuda::Context ctx;
    Manifest manifest;

    Backend(const char* shader, const char* tfw, bool, int device) {
        check(tfw && *tfw && device >= 0, "Invalid VoxCPM2 CUDA path or device");
        std::string path(tfw);
        manifest.load(path + ".json");
        auto source = shader && *shader ? std::string(shader)
            : tfcuda::resolve_shader_path("tf_voxcpm2_cuda.cuh", "voxcpm2");
        std::string code = tfcuda::read_text_file_str(source);
        check(!code.empty(), "Could not read VoxCPM2 CUDA shader");
        try {
            if (!tfcuda::init_context(ctx, device)) throw std::runtime_error(ctx.last_error);
            check(ctx.sm_arch >= 80, "VoxCPM2 requires an Ampere-or-newer CUDA device");
            module = tfcuda::compile_or_load_module(ctx, "tf_voxcpm2_cuda", code, {}, false);
            if (!module || !tfcuda::load_tfw_raw(ctx, path, weights))
                throw std::runtime_error(ctx.last_error);
        } catch (...) {
            clear();
            throw;
        }
    }

    ~Backend() { clear(); }

    bool disable_bf12() const {
        const char* flag = std::getenv("TF_CUDA_DISABLE_BF12");
        return flag && std::strcmp(flag, "1") == 0;
    }

    View allocate(size_t bytes) {
        void* result = nullptr;
        status(cudaMalloc(&result, bytes));
        try {
            allocations.push_back(result);
        } catch (...) {
            cudaFree(result);
            throw;
        }
        return {static_cast<unsigned char*>(result)};
    }

    View weight(const std::string& name, size_t size) const {
        std::string missing;
        auto off = tfcuda::tfw_require(manifest.offsets, name, missing);
        check(missing.empty(), "Missing tensor " + name);
        check(off % 256 == 0 && weights.range_ok(off, size), "Invalid tensor span " + name);
        return {weights.ptr_at(off)};
    }

    template<class P>
    void gpu(const char* kernel, int threads, std::initializer_list<View> buffers,
             P p, int block = 128) {
        auto& function = kernels[kernel];
        if (!function) function = tfcuda::get_kernel(ctx, module, kernel);
        check(function != nullptr, ctx.last_error);
        std::array<void*, 10> values{}, args{};
        size_t i = 0;
        for (View v : buffers) {
            values[i] = v.ptr;
            args[i] = &values[i];
            ++i;
        }
        args[i] = &p;
        if (!tfcuda::launch_kernel(ctx, function, (threads + block - 1) / block, 1, 1,
                                  block, 1, 1, 0, args.data()))
            throw std::runtime_error(ctx.last_error);
    }

    void gemm(View a, View b, View c, int m, int n, int k) {
        if (!tfcuda::lt_gemm_nt(ctx, m, n, k, CUDA_R_16F, a.ptr, CUDA_R_16F, b.ptr, CUDA_R_32F, c.ptr))
            throw std::runtime_error(ctx.last_error);
    }

    void write(const void* src, View dst, size_t bytes) {
        status(cudaMemcpyAsync(dst.ptr, src, bytes, cudaMemcpyHostToDevice, ctx.stream));
    }

    void read(View src, void* dst, size_t bytes) {
        status(cudaMemcpyAsync(dst, src.ptr, bytes, cudaMemcpyDeviceToHost, ctx.stream));
        finish();
    }

    void pace() {}
    void finish() {
        status(cudaStreamSynchronize(ctx.stream));
        tfcuda::flush_autotune_cache(ctx);
    }
    void discard() noexcept { cudaStreamSynchronize(ctx.stream); }

    template<class F>
    void run_step(bool graph, unsigned steps, F&& f) {
        if (!graph) { f(); return; }
        if (!tfcuda::graph_has(ctx, steps)) {
            if (!warmed.count(steps)) {
                f();
                warmed.insert(steps);
                return;
            }
            if (ctx.graph_cache.size() >= 4) tfcuda::graph_clear(ctx);
            tfcuda::GraphCaptureGuard capture(ctx);
            if (!capture.begin()) throw std::runtime_error(ctx.last_error);
            f();
            if (!capture.end(steps)) throw std::runtime_error(ctx.last_error);
        }
        if (!tfcuda::graph_launch(ctx, steps)) throw std::runtime_error(ctx.last_error);
    }
};

#include "tf_voxcpm2_pipeline.h"
#include "tf_voxcpm2_audio.h"

template<class Handle = Engine, class F>
int invoke(void* h, F&& function) {
    if (!h) { last_error = "Invalid VoxCPM2 handle"; return -1; }
    auto* engine = static_cast<Handle*>(h);
    TFCUDA_GUARD_CALL(engine, last_error, -1);
    try {
        function(*engine);
        return 0;
    } catch (const std::exception& e) {
        engine->discard();
        last_error = e.what();
        return -1;
    }
}

}  // namespace

extern "C" const char* tf_voxcpm2_last_error() { return last_error.c_str(); }

extern "C" void* tf_voxcpm2_create(const char* shader, const char* tfw, int limit, int interactive, int device) {
    try {
        return new Engine(shader, tfw, limit, interactive != 0, device);
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

extern "C" void tf_voxcpm2_destroy(void* h) { delete static_cast<Engine*>(h); }

extern "C" int tf_voxcpm2_prefill(void* h, const int* ids, const float* audio, int n) {
    return invoke(h, [&](Engine& engine) { engine.prefill(ids, audio, n); });
}

extern "C" int tf_voxcpm2_step(void* h, const float* noise, int steps, float cfg, int graph,
                               float* patch, float* stop) {
    return invoke(h, [&](Engine& engine) { engine.step(noise, steps, cfg, graph != 0, patch, stop); });
}

extern "C" int tf_voxcpm2_inspect(void* h, float* enc, float* raw, float* base, float* res, float* stop) {
    return invoke(h, [&](Engine& engine) { engine.inspect(enc, raw, base, res, stop); });
}

extern "C" int tf_voxcpm2_reset_audio(void* h, int rate) {
    return invoke(h, [&](Engine& engine) { engine.reset_audio(rate); });
}

extern "C" int tf_voxcpm2_decode(void* h, const float* input, int rows, float* output) {
    return invoke(h, [&](Engine& engine) { engine.decode(input, rows, output); });
}

extern "C" void* tf_voxcpm2_audio_create(const char* shader, int device) {
    try {
        return new Audio(shader, device);
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

extern "C" void tf_voxcpm2_audio_destroy(void* h) { delete static_cast<Audio*>(h); }

extern "C" int tf_voxcpm2_audio_run(void* h, int op, int channels, int frames, int step, uintptr_t x,
                                    uintptr_t weight, uintptr_t bias, uintptr_t y, uintptr_t stream) {
    return invoke<Audio>(h, [&](Audio& audio) {
        audio.run(op, {channels, frames, step}, x, weight, bias, y, stream);
    });
}
