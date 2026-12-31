// SPDX-License-Identifier: MIT
#include "tf_cuda_core.h"
#include "engines/tf_qwen3_asr_host.h"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <tuple>
#include <unordered_map>

namespace {
using namespace qwen3_asr;

class CudaBackend {
public:
    struct Buffer {
        void* ptr = nullptr;
        size_t bytes = 0;
        ~Buffer() { if (ptr) cudaFree(ptr); }
        Buffer() = default;
        Buffer(const Buffer&) = delete;
        Buffer& operator=(const Buffer&) = delete;
    };
    struct View { void* ptr; };
    struct Planes { int format, escapes; View w0, w1, ep, ec, ev; };
    static constexpr int query_tile = 32;
    static constexpr bool packs_dense = true;

    tfcuda::Context ctx;

    ~CudaBackend() {
        abort();
        tfcuda::graph_clear(ctx);
        bf12.destroy();
        if (seen) cudaFreeHost(seen);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    // The card, the module and its kernels, without weights.
    void start(const char* shader) {
        checked(tfcuda::init_context(ctx, 0, 32));
        require(ctx.sm_arch >= 80, "Qwen3-ASR requires an Ampere-or-newer CUDA GPU");
        std::string shader_path = shader && *shader ? shader
            : tfcuda::resolve_shader_path("tf_qwen3_asr_cuda.cuh", "qwen3_asr");
        const std::string source = tfcuda::read_text_file_str(shader_path);
        require(!source.empty(), "Cannot read Qwen3-ASR CUDA source");
        module = tfcuda::compile_or_load_module(ctx, "tf_qwen3_asr_cuda", source);
        checked(module != nullptr);
        for (size_t i = 0; i < kernels.size(); ++i) kernels[i] = kernel(kernel_names[i]);
        const char* formats[] = {"f16", "q8", "bf12", "q4"};
        const char* epilogues[] = {"ns", "add", "sw"};
        for (int f = 0; f < 4; ++f) {
            for (int e = 0; e < 3; ++e) {
                gemv_kernels[f][e] = kernel("asr_gemv_" + std::string(formats[f]) + "_" + epilogues[e]);
            }
        }
        for (size_t i = 0; i < dense_kernels.size(); ++i) dense_kernels[i] = kernel(std::string("asr_dense_") + dense_names[i]);
    }

    Config open(const char* shader, const char* path) {
        tfcuda::JsonVal root;
        std::string err;
        bool parsed = tfcuda::parse_json_file(std::string(path) + ".json", root, err);
        require(parsed, err);
        require(root.get_str("format") == "tfw_qwen3_asr", "Unexpected Qwen3-ASR manifest format");
        const auto& config = root.at("config");
        const auto& table = root.at("offsets");
        require(config.type == tfcuda::JsonVal::J_OBJ && table.type == tfcuda::JsonVal::J_OBJ,
                "Invalid Qwen3-ASR manifest tables");
        for (const auto& entry : table.oval) {
            const auto& value = *entry.second;
            require(value.type == tfcuda::JsonVal::J_NUM && value.is_int && value.ival >= 0,
                    "Invalid Qwen3-ASR tensor offset");
            offsets.emplace(entry.first, value.uval);
        }
        auto get = [&](const char* name) {
            const auto& value = config.at(name);
            require(value.type == tfcuda::JsonVal::J_NUM && value.is_int &&
                    value.ival >= 0 && value.ival <= 262144, "Invalid Qwen3-ASR manifest integer");
            return int(value.ival);
        };
        Config result = config_from(get, config.get_float("rms_eps"));
        start(shader);
        check_cuda(cudaMallocHost(&seen, sizeof(AsrState)), "CUDA state allocation");
        checked(tfcuda::load_tfw_raw(ctx, path, weights));
        return result;
    }

    size_t offset(const std::string& name, size_t bytes) {
        std::string missing;
        size_t off = tfcuda::tfw_require(offsets, name, missing);
        require(missing.empty(), "Missing tensor " + name);
        require(off % 256 == 0 && weights.range_ok(off, bytes), "Invalid tensor range for " + name);
        return off;
    }
    void reserve(Buffer& b, size_t bytes) {
        if (b.bytes >= bytes) return;
        void* ptr = nullptr;
        check_cuda(cudaMalloc(&ptr, std::max(size_t(256), bytes)), "CUDA workspace allocation");
        if (b.ptr) cudaFree(b.ptr);
        b.ptr = ptr;
        b.bytes = bytes;
    }
    View view(const Buffer& b, size_t off) { return {static_cast<uint8_t*>(b.ptr) + off}; }
    View weight(size_t off) { return {weights.ptr_at(off)}; }

    void begin(bool) {}
    void pace() {}
    void finish() { check_cuda(cudaStreamSynchronize(ctx.stream), "CUDA stream completion"); }
    void abort() noexcept {
        if (ctx.stream) cudaStreamSynchronize(ctx.stream);
    }
    void flush_cache() { tfcuda::flush_autotune_cache(ctx); }

    void upload(View dst, const void* src, size_t bytes) {
        check_cuda(cudaMemcpyAsync(dst.ptr, src, bytes, cudaMemcpyHostToDevice, ctx.stream), "CUDA upload");
    }
    void download(void* dst, View src, size_t bytes) {
        check_cuda(cudaMemcpyAsync(dst, src.ptr, bytes, cudaMemcpyDeviceToHost, ctx.stream), "CUDA readback");
    }

    template <typename... Args>
    void run(Kernel k, DispatchSize groups, DispatchSize block, Args... args) {
        launch(kernels[static_cast<size_t>(k)], groups, block, args...);
    }
    template <typename... Args>
    void run_gemv(int format, int epi, DispatchSize groups, DispatchSize block, Args... args) {
        launch(gemv_kernels[format][epi], groups, block, args...);
    }
    template <typename F>
    void replay(bool graph, int fmt, int count, F&& next) {
        if (!graph) {
            for (int i = 0; i < count; ++i) next();
            return;
        }
        uint64_t key = (uint64_t(fmt) << 32) | uint64_t(count);
        if (!tfcuda::graph_has(ctx, key)) {
            tfcuda::GraphCaptureGuard capture(ctx);
            checked(capture.begin());
            for (int i = 0; i < count; ++i) next();
            checked(capture.end(key));
        }
        checked(tfcuda::graph_launch(ctx, key));
    }

    void gemm(View a, View weight_matrix, View out, int m, int n, int k, bool fp32, bool add, float alpha) {
        checked(tfcuda::lt_gemm_nt(ctx, m, n, k, CUDA_R_16F, a.ptr, CUDA_R_16F, weight_matrix.ptr,
                                 fp32 ? CUDA_R_32F : CUDA_R_16F, out.ptr, alpha, add ? 1.0f : 0.0f));
    }

    void build_bf12(const std::vector<Matrix*>& mats) {
        std::vector<tfcuda::Bf12Spec> specs;
        for (Matrix* m : mats) specs.push_back({m->f16, m->rows, m->cols});
        if (!bf12.build(ctx, kernels[static_cast<size_t>(Kernel::pack_bf12)], weights, specs)) return;
        for (size_t i = 0; i < mats.size(); ++i) {
            if (i < bf12.mats.size() && bf12.mats[i].valid) mats[i]->bf12 = int(i);
        }
    }

    // Packs all matrices, or none if one needs more than 12 bits per weight, has a size the kernels do not take or finds no
    // memory. The rows of the FP16 weights stay for the prompt, so the packed ones are extra memory: only for who asks.
    void build_dense(const std::vector<Matrix*>& plain, const std::vector<Matrix*>& gates) {
        const char* asked = std::getenv("TF_QWEN3_ASR_PACKED");
        if (!asked || std::atoi(asked) == 0) return;
        auto bytes = [](const Matrix& m) { return size_t(m.rows) * m.cols * 2; };
        size_t total = 0, scratch = 0;
        for (auto* set : {&plain, &gates}) {
            for (const Matrix* m : *set) {
                if (m->rows % 16 || m->cols % 256 || (m->cols > 4096 && m->cols % 512) || m->rows > 262144) return;
                total += bytes(*m) / 4 * 3;
                scratch = std::max(scratch, bytes(*m));
            }
        }
        Buffer work;
        void *weights12 = nullptr, *room = nullptr;
        if (cudaMalloc(&weights12, total) != cudaSuccess) return;
        dense_weights.ptr = weights12;
        if (cudaMalloc(&room, scratch) != cudaSuccess) return;
        work.ptr = room;
        const int widest = std::max_element(plain.begin(), plain.end(), [](auto* a, auto* b) { return a->rows < b->rows; })[0]->rows;
        prepare_dense(widest);
        uint8_t* at = static_cast<uint8_t*>(weights12);
        std::vector<float> scales;
        for (auto* set : {&plain, &gates}) {
            for (const Matrix* m : *set) {
                scales.push_back(0);
                check_cuda(tfcuda::pack12(ctx, {dense_kernel(Dense::survey), dense_kernel(Dense::pack)}, weights.ptr_at(m->f16), at,
                                          m->rows, m->cols, set == &gates ? 2 : 0, work.ptr, scales.back()), "Weight packing");
                if (scales.back() == 0) return;
                dense_at[m->f16] = at;
                at += bytes(*m) / 4 * 3;
            }
        }
        finish();
        size_t i = 0;
        for (auto* set : {&plain, &gates}) for (Matrix* m : *set) m->dense = scales[i++];
    }

    void prepare_dense(int widest) {
        reserve(dense_x, 4096 * 4);
        reserve(dense_tops, size_t(widest) / 16 * 8);
        reserve(dense_arrivals, 32 * 4);
        check_cuda(cudaMemsetAsync(dense_arrivals.ptr, 0, 32 * 4, ctx.stream), "CUDA setup");
    }
    struct AsrDense { int N, K, epi; float scale; };
    // Rows in 12 bits per weight, of a caller that keeps them itself.
    struct Packed { View w; int rows, cols; float dense; };
    // Packs a matrix into 3/4 of its size. False if its weights need more bits. scratch: 8 bytes.
    bool pack(const void* src, Packed& m, bool gates, void* scratch) {
        check_cuda(tfcuda::pack12(ctx, {dense_kernel(Dense::survey), dense_kernel(Dense::pack)}, src, m.w.ptr, m.rows, m.cols, gates ? 2 : 0,
                                  scratch, m.dense), "Weight packing");
        return m.dense != 0;
    }
    View dense_view(const Packed& m) const { return m.w; }

    template <typename M>
    void dense_project(View state, View x, const M& m, int epi, View y) {
        const int columns = m.cols > 4096 ? 512 : 256;
        launch(dense_kernel(columns == 512 ? Dense::project32 : Dense::project16), {m.rows / 16}, {m.cols / columns * 32},
               state, x, dense_view(m), y, AsrDense{m.rows, m.cols, epi, m.dense});
    }
    // y = W norm(x), through dense_project
    template <typename M>
    void dense_normed(View state, View x, View norm, const M& m, int epi, View y) {
        launch(dense_kernel(Dense::norm), {1}, {128}, state, x, norm, view(dense_x, 0), int(m.cols));
        dense_project(state, view(dense_x, 0), m, epi, y);
    }
    void dense_head(View state, View x, View norm, const Matrix& m, View logits) {
        launch(dense_kernel(Dense::norm), {1}, {128}, state, x, norm, view(dense_x, 0), int(m.cols));
        launch(dense_kernel(Dense::head), {m.rows / 16}, {m.cols / 8}, state, view(dense_x, 0), dense_view(m), logits, view(dense_tops, 0),
               AsrDense{m.rows, m.cols, 0, m.dense});
    }
    void dense_attention(View state, View q, View k, View v, View partials, View out, const AsrDecAttnParams& p) {
        launch(dense_kernel(Dense::attention), {ceil_div(p.max_pos, 256), p.KVH}, {256},
               state, q, k, v, partials, view(dense_arrivals, 0), out, p);
    }
    void dense_pick(View state, View tokens, const AsrSampleParams& p) {
        launch(dense_kernel(Dense::pick), {1}, {1024}, state, view(dense_tops, 0), tokens, p);
    }
    // Up to `most` steps, until the state says done.
    template <typename F>
    void dense_steps(bool graph, bool greedy, int most, View state, AsrState& last, F&& next) {
        check_cuda(tfcuda::run_batches(ctx, most, [&] {
            replay(graph, greedy ? 4 : 5, 1, next);
            return cudaMemcpyAsync(seen, state.ptr, sizeof(AsrState), cudaMemcpyDeviceToHost, ctx.stream);
        }, [&] { return seen->done != 0; }), "CUDA decode");
        last = *seen;
    }

    Planes planes(const Matrix& m, int format) {
        View empty{nullptr};
        if (format == 2 && m.bf12 >= 0) {
            const auto& b = bf12.mats[m.bf12];
            return {2, b.n_esc, {bf12.d_hi8 + b.hi8_off}, {bf12.d_lo4 + b.lo4_off},
                    {bf12.d_esc_ptr + b.esc_ptr_off}, {bf12.d_esc_col + b.esc_col_off},
                    {bf12.d_esc_val + b.esc_val_off}};
        }
        if (format == 1) return {1, 0, weight(m.q8), weight(m.s8), empty, empty, empty};
        if (format == 3) return {3, 0, weight(m.q4), weight(m.s4), empty, empty, empty};
        return {0, 0, weight(m.f16), empty, empty, empty, empty};
    }

    template <typename... Args>
    void run(CUfunction f, DispatchSize groups, DispatchSize block, Args... args) { launch(f, groups, block, args...); }
    // With `bytes` of shared memory for each block, beside what the kernel declares.
    template <typename... Args>
    void run_shared(CUfunction f, unsigned bytes, DispatchSize groups, DispatchSize block, Args... args) {
        void* params[] = {address(args)...};
        checked(tfcuda::launch_kernel(ctx, f, groups.x, groups.y, groups.z, block.x, block.y, block.z, bytes, params));
    }
    CUfunction kernel(const std::string& name) {
        CUfunction f = tfcuda::get_kernel(ctx, module, name.c_str());
        checked(f != nullptr);
        return f;
    }
    void checked(bool ok) {
        if (!ok) throw std::runtime_error(ctx.last_error.empty() ? "CUDA operation failed" : ctx.last_error);
    }
    static void check_cuda(cudaError_t status, const char* label) {
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string(label) + " failed: " + cudaGetErrorString(status));
        }
    }

private:
    tfcuda::DeviceWeights weights;
    tfcuda::Bf12Pool bf12;
    CUmodule module = nullptr;
    std::array<CUfunction, static_cast<size_t>(Kernel::count)> kernels{};
    CUfunction gemv_kernels[4][3]{};

    // Decoder steps on weights packed in 12 bits
    enum class Dense { survey, pack, norm, project16, project32, head, pick, attention, count };
    static constexpr const char* dense_names[] = {"survey", "pack", "norm", "project16", "project32", "head", "pick", "attention"};
    std::array<CUfunction, static_cast<size_t>(Dense::count)> dense_kernels{};
    Buffer dense_weights, dense_x, dense_tops, dense_arrivals;
    std::unordered_map<size_t, void*> dense_at;  // by offset of the FP16 weights
    AsrState* seen = nullptr;
    CUfunction dense_kernel(Dense k) const { return dense_kernels[static_cast<size_t>(k)]; }
    View dense_view(const Matrix& m) const { return {dense_at.at(m.f16)}; }
    std::unordered_map<std::string, uint64_t> offsets;

    static void* address(View& arg) { return &arg.ptr; }
    template <typename T> static void* address(T& arg) { return &arg; }
    template <typename... Args>
    void launch(CUfunction f, DispatchSize groups, DispatchSize block, Args... args) { run_shared(f, 0, groups, block, args...); }
};

using NativeBackend = CudaBackend;
}  // namespace

#include "engines/tf_qwen3_asr_api.h"
#include "tf_qwen3_tts.h"
#include "tf_qwen3_codec.h"
