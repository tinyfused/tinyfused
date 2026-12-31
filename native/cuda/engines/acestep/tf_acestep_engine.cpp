// SPDX-License-Identifier: MIT
#include "tf_cuda_core.h"
#include "engines/tf_acestep_api.h"
#include "engines/tf_acestep_cuda_gemm.h"

#include <chrono>
#include <filesystem>
#include <thread>

namespace {
using namespace acestep;
using Clock = std::chrono::steady_clock;

struct Json {
    const tfcuda::JsonVal& value;
    Json at(const char* key) const { return {value.at(key)}; }
    Json index(size_t i) const { return {value.aval.at(i)}; }
    std::string str() const { return value.as_str(); }
    double number() const {
        if (value.type != tfcuda::JsonVal::J_NUM)
            throw std::runtime_error("Expected a numeric ACE-Step manifest value");
        return value.as_double();
    }
    uint64_t integer() const {
        if (value.type != tfcuda::JsonVal::J_NUM || !value.is_int_literal || !value.has_u64)
            throw std::runtime_error("Expected an unsigned ACE-Step manifest integer");
        return value.uval;
    }
    bool present() const { return value.type != tfcuda::JsonVal::J_NULL; }
    size_t length() const {
        if (value.type != tfcuda::JsonVal::J_ARR)
            throw std::runtime_error("Expected an ACE-Step manifest array");
        return value.aval.size();
    }
    size_t members() const {
        if (value.type != tfcuda::JsonVal::J_OBJ)
            throw std::runtime_error("Expected an ACE-Step manifest object");
        return value.oval.size();
    }
};

class Cuda {
public:
    static constexpr int query_tile = 16;

    ~Cuda() {
        if (!ctx.cu_ctx) return;
        cudaSetDevice(ctx.device_id);
        tfcuda::graph_clear(ctx);
        for (auto* ptr : buffers) if (ptr) cudaFree(ptr);
        for (auto& entry : quant_weights) cudaFree(entry.second);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    void init(Schedule& schedule, const char* path, const char* shader, int device) {
        std::string error;
        tfcuda::JsonVal root;
        if (!tfcuda::parse_json_file(std::string(path) + ".json", root, error))
            throw std::runtime_error(error);
        const auto size = std::filesystem::file_size(path);
        tfcuda::DeviceWeights bounds{nullptr, size};
        schedule.bind(Json{root}, size, [&](uint64_t offset, uint64_t bytes) {
            return bounds.range_ok(offset, bytes);
        });

        if (!tfcuda::init_context(ctx, device)) throw std::runtime_error(ctx.last_error);
        if (ctx.sm_arch < 70) throw std::runtime_error("ACE-Step requires CUDA compute capability 7.0");
        std::string source = shader && *shader ? shader :
            tfcuda::resolve_shader_path("tf_acestep.cu", "acestep");
        std::string code = tfcuda::read_text_file_str(source);
        if (code.empty()) throw std::runtime_error("Unable to read tf_acestep.cu");
        CUmodule mod = tfcuda::compile_or_load_module(ctx, "acestep", code, {}, false);
        if (!mod) throw std::runtime_error(ctx.last_error);
        for (size_t i = 0; i < kernels.size(); ++i) {
            functions[i] = tfcuda::get_kernel(ctx, mod, kernels[i]);
            if (!functions[i]) throw std::runtime_error(ctx.last_error);
        }
        if (!tfcuda::load_tfw_raw(ctx, path, weights)) throw std::runtime_error(ctx.last_error);
        if (weights.size_bytes != size) throw std::runtime_error("ACE-Step weights changed during load");
        if (ctx.sm_arch >= 80 && int8_requested()) {
            quantize = tfcuda::get_kernel(ctx, mod, "ace_quantize_rows");
            int8_epilogue = tfcuda::get_kernel(ctx, mod, "ace_int8_epilogue");
            if (!quantize || !int8_epilogue) throw std::runtime_error(ctx.last_error);
            schedule.pack_int8([&](size_t offset, int rows, int width) {
                size_t bytes = size_t(rows) * width;
                auto& packed = quant_weights[offset];
                check(cudaMalloc(&packed, bytes + size_t(rows) * sizeof(float)),
                      "allocate ACE-Step INT8 weights");
                encode_quantize(weights.ptr_at(offset), packed, packed + bytes, rows, width);
            });
            sync("quantize ACE-Step weights");
        }
    }

    bool int8_enabled() const { return !quant_weights.empty(); }

    void start(const Sizes& size, bool interactive) {
        check(cudaSetDevice(ctx.device_id), "select ACE-Step device");
        paced = interactive;
        deadline = Clock::now();
        work = 0;
        for (int i = X; i < Slots; ++i) {
            if (size[i] <= capacity[i]) continue;
            uint8_t* fresh = nullptr;
            check(cudaMalloc(&fresh, size[i]), "allocate ACE-Step scratch");
            tfcuda::graph_clear(ctx);
            if (buffers[i]) cudaFree(buffers[i]);
            buffers[i] = fresh;
            capacity[i] = size[i];
        }
    }

    void upload(Slot slot, const float* data, size_t bytes) {
        check(cudaMemcpyAsync(buffers[slot], data, bytes, cudaMemcpyHostToDevice, ctx.stream),
              "upload ACE-Step input");
    }

    void control(const std::array<float, 3>& step) { upload(Control, step.data(), sizeof(step)); }

    template<class Encode>
    void step(int frames, int rows, int uncond_rows, bool velocity, Encode encode) {
        if (paced) { encode(!velocity); return; }
        uint64_t key = (uint64_t(frames) << 33) | (uint64_t(rows) << 17) |
                       (uint64_t(uncond_rows) << 1) | unsigned(velocity);
        if (!tfcuda::graph_has(ctx, key)) {
            // Populate cuBLASLt's selection cache without advancing the latent.
            encode(false);
            sync("warm up ACE-Step graph");
            tfcuda::flush_autotune_cache(ctx);
            tfcuda::GraphCaptureGuard capture(ctx);
            if (!capture.begin()) throw std::runtime_error(ctx.last_error);
            encode(!velocity);
            if (!capture.end(key)) throw std::runtime_error(ctx.last_error);
            tfcuda::graph_evict_if_over(ctx, 32);
        }
        if (!tfcuda::graph_launch(ctx, key)) throw std::runtime_error(ctx.last_error);
    }

    void download(float* out, size_t bytes) {
        check(cudaMemcpyAsync(out, buffers[Output], bytes, cudaMemcpyDeviceToHost, ctx.stream),
              "download ACE-Step output");
        sync("complete ACE-Step inference");
        tfcuda::flush_autotune_cache(ctx);
    }

    void abort() {
        if (ctx.stream) cudaStreamSynchronize(ctx.stream);
    }

    void boundary() {
        if (paced && (work >= interactive_work_budget || Clock::now() >= deadline + frame_period)) {
            sync("yield ACE-Step diffusion");
            std::this_thread::yield();
            work = 0;
        }
    }

    void step_end() {
        work = 0;
        if (paced) {
            sync("complete ACE-Step diffusion step");
            deadline += frame_period;
            std::this_thread::sleep_until(deadline);
            deadline = std::max(deadline, Clock::now());
        }
    }

    void items(Kernel op, int work_items, Params p, std::initializer_list<Ref> args) {
        groups(op, (work_items - 1) / (128 * items_per_thread(op, p)) + 1, 128, p, args);
    }

    void groups(Kernel op, int count, int threads, Params p, std::initializer_list<Ref> args) {
        size_t scratch = op == Kernel::Flash ? attention_scratch_size(p.width, query_tile) : 0;
        uint64_t cost = paced ? attention_cost(op, p, query_tile) : 0;
        int slice = cost ? int(std::min<uint64_t>(count, std::max<uint64_t>(1, interactive_work_budget / cost))) : count;
        for (int first = 0; first < count; first += slice) {
            int batch = std::min(slice, count - first);
            if (cost) p.base = first;
            void* pointers[7]{};
            size_t i = 0;
            for (auto ref : args) pointers[i++] = buffer(ref);
            void* params[8];
            int arg_count = op == Kernel::Residual ? 7 : 4;
            for (int j = 0; j < arg_count; ++j) params[j] = &pointers[j];
            params[arg_count] = &p;
            if (!tfcuda::launch_kernel(ctx, functions[size_t(op)], batch, 1, 1, threads, 1, 1, scratch, params))
                throw std::runtime_error(ctx.last_error);
            work += cost * batch;
            if (cost) boundary();
        }
    }

    void gemm(int m, int n, int k, Ref a, Linear b, Ref out, Epi epi = Epi::Store) {
        int cols = epi == Epi::SwiGLU ? 2 * n : n;
        int step = matmul_slice(m, cols, k, paced);
        int out_halves = epi == Epi::Float || epi == Epi::Residual ? 2 : 1;
        for (int first = 0; first < m; first += step) {
            int rows = std::min(step, m - first);
            encode_gemm(rows, n, k, a.half_at(size_t(first) * k), b,
                        out.half_at(size_t(first) * n * out_halves), epi);
            work += uint64_t(rows) * cols * k * 2;
            boundary();
        }
    }

private:
    void encode_quantize(void* source, void* values, void* scale, int rows, int width) {
        Params p{rows, width};
        void* unused = nullptr;
        void* args[] = {&source, &values, &scale, &unused, &p};
        if (!tfcuda::launch_kernel(ctx, quantize, rows, 1, 1, 32, 1, 1, 0, args))
            throw std::runtime_error(ctx.last_error);
    }

    bool encode_int8(int m, int n, int k, Ref a, Linear b, Ref out, Epi epi) {
        if (m < 128 || paced || quant_weights.empty()) return false;
        auto found = quant_weights.find(b.weight.off);
        if (found == quant_weights.end()) return false;
        int cols = epi == Epi::SwiGLU ? 2 * n : n;
        auto* packed = found->second;
        void* row_scale = buffers[Int8Scale];
        void* weight_scale = packed + size_t(cols) * k;
        void* product = buffers[GemmScratch];
        encode_quantize(buffer(a), buffers[Int8Input], row_scale, m, k);
        if (!low_precision.run(ctx, m, cols, k, buffers[Int8Input], packed, product, true))
            return false;
        Params p{m, n, k};
        p.mode = int(epi);
        void* bias = buffer(b.bias);
        void* output = buffer(out);
        void* args[] = {&product, &row_scale, &weight_scale, &bias, &output, &p};
        if (!tfcuda::launch_kernel(ctx, int8_epilogue, (m * n + 127) / 128, 1, 1, 128, 1, 1, 0, args))
            throw std::runtime_error(ctx.last_error);
        return true;
    }

    void encode_gemm(int m, int n, int k, Ref a, Linear b, Ref out, Epi epi) {
        if (encode_int8(m, n, k, a, b, out, epi)) return;
        const int cols = epi == Epi::SwiGLU ? 2 * n : n;
        if (epi == Epi::Float || epi == Epi::Residual) {
            if (tfcuda::lt_gemm_nt(ctx, m, n, k, CUDA_R_16F, buffer(a), CUDA_R_16F,
                                   buffer(b.weight), CUDA_R_32F, buffer(out),
                                   1.0f, epi == Epi::Residual ? 1.0f : 0.0f,
                                   CUBLASLT_EPILOGUE_BIAS, buffer(b.bias)))
                return;
        }
        if (!tfcuda::lt_gemm_nt(ctx, m, cols, k, CUDA_R_16F, buffer(a),
                              CUDA_R_16F, buffer(b.weight), CUDA_R_32F, buffer({GemmScratch})))
            throw std::runtime_error(ctx.last_error);
        items(Kernel::Epilogue, m * n, {m, n, 0, 0, 0, 0, int(epi)},
              {{GemmScratch}, b.bias, out});
    }

    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    std::array<uint8_t*, Slots> buffers{};
    Sizes capacity{};
    std::array<CUfunction, size_t(Kernel::Count)> functions{};
    std::unordered_map<size_t, uint8_t*> quant_weights;
    tfaudio::CudaGemm low_precision;
    CUfunction quantize = nullptr, int8_epilogue = nullptr;
    bool paced = false;
    uint64_t work = 0;
    Clock::time_point deadline;
    static constexpr auto frame_period = std::chrono::nanoseconds(16666667);

    void* buffer(Ref ref) const {
        if (ref.slot == Weights) return weights.ptr_at(ref.off);
        return buffers[ref.slot] ? buffers[ref.slot] + ref.off : nullptr;
    }

    static void check(cudaError_t status, const char* action) {
        if (status != cudaSuccess)
            throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
    }

    void sync(const char* action) { check(cudaStreamSynchronize(ctx.stream), action); }
};
} // namespace

TF_ACESTEP_EXPORTS(Cuda, )
