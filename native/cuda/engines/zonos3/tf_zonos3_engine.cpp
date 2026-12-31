// SPDX-License-Identifier: MIT
#include "tf_cuda_core.h"
namespace native_core = tfcuda;
#include "tf_zonos3_pipeline.h"
#include "tf_zonos3_api.h"

#include <memory>

namespace {
using namespace zonos3;
static thread_local std::string last_error;

Registry manifest(const std::string& path, size_t size) {
    tfcuda::JsonVal root;
    std::string error;
    if (!tfcuda::parse_json_file(path + ".json", root, error)) throw std::runtime_error(error);
    if (root.get_str("format") != "tfw_zonos3" || root.at("tensors").type != tfcuda::JsonVal::J_OBJ)
        throw std::runtime_error("Invalid ZONOS3 manifest");
    Registry result;
    result.size = size;
    for (const auto& pair : root.at("tensors").oval) {
        const auto& entry = *pair.second;
        if (entry.type != tfcuda::JsonVal::J_OBJ || !entry.has("offset") || !entry.has("nbytes"))
            throw std::runtime_error("Invalid tensor record in ZONOS3 manifest");
        result.add(pair.first, entry.at("offset").as_u64(), entry.at("nbytes").as_u64(), entry.get_str("dtype"));
    }
    return result;
}

// The same fields as in tf_zonos3_cuda.cuh.
struct Draw {
    double temperature, top_p, min_p, penalty;
    int top_k, greedy, window, penalized, first, min_end, total;
    int row, end, used, done;
};

class Engine {
public:
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    uint8_t* lm_buffer = nullptr;
    uint8_t* codec_buffer = nullptr;
    Draw* host_draws = nullptr;
    uint8_t* work = nullptr;
    size_t codec_bytes = 0;
    std::unordered_map<std::string, CUfunction> kernels;
    std::unique_ptr<Backbone> lm;
    std::unique_ptr<Codec> codec;
    static constexpr int absent = -prompt_rows;  // a special row that is not in the prompt
    int cursor = -1;
    bool active = false;

    ~Engine() {
        if (!active) return;
        cudaSetDevice(ctx.device_id);
        cudaStreamSynchronize(ctx.stream);
        tfcuda::flush_autotune_cache(ctx);
        tfcuda::graph_clear(ctx);
        cudaFree(lm_buffer);
        cudaFree(codec_buffer);
        cudaFreeHost(host_draws);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    void initialize(const char* path, const char* shader, int device) {
        if (!path || !*path) throw std::invalid_argument("ZONOS3 weights path is required");
        if (!tfcuda::init_context(ctx, device)) throw std::runtime_error(ctx.last_error);
        active = true;
        std::string source;
        auto file = shader && *shader ? std::string(shader) : tfcuda::resolve_shader_path("tf_zonos3_cuda.cuh", "zonos3");
        if (!tfcuda::read_text_file(file, source)) throw std::runtime_error("Unable to read ZONOS3 CUDA source " + file);
        CUmodule module = tfcuda::compile_or_load_module(ctx, "tf_zonos3_cuda", source);
        if (!module) throw std::runtime_error(ctx.last_error);
        for (const char* name : kernel_names) {
            CUfunction fn = tfcuda::get_kernel(ctx, module, (std::string("zs_") + name).c_str());
            if (!fn) throw std::runtime_error(ctx.last_error);
            kernels.emplace(name, fn);
        }
        if (!tfcuda::load_tfw_raw(ctx, path, weights)) throw std::runtime_error(ctx.last_error);
        const auto registry = manifest(path, weights.size_bytes);
        lm = std::make_unique<Backbone>(registry);
        codec = std::make_unique<Codec>(registry);
        check(cudaMalloc(&lm_buffer, lm->arena.size));
        check(cudaHostAlloc(&host_draws, 4 * sizeof(Draw), cudaHostAllocDefault));
        reset();
    }

    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }

    void run(const char* name, Params params, unsigned x, unsigned y = 1, unsigned threads = 256) {
        void* args[] = {&weights.d_ptr, &work, &params};
        if (!tfcuda::launch_kernel(ctx, kernels.at(name), x, y, 1, threads, 1, 1, 0, args))
            throw std::runtime_error(ctx.last_error);
    }

    void boundary() {}
    void finish() { check(cudaStreamSynchronize(ctx.stream)); }

    void upload(uint32_t offset, const void* src, size_t bytes) {
        check(cudaMemcpyAsync(work + offset, src, bytes, cudaMemcpyHostToDevice, ctx.stream));
    }

    void download(void* dst, uint32_t offset, size_t bytes) {
        check(cudaMemcpyAsync(dst, work + offset, bytes, cudaMemcpyDeviceToHost, ctx.stream));
    }

    void reset() {
        cursor = -1;
        work = lm_buffer;
        check(cudaMemsetAsync(work, 0, lm->arena.size, ctx.stream));
        finish();
        cursor = 0;
    }

    void forward(const int32_t* ids, int count, const float* speaker, int speaker_row, const int32_t* buckets,
                 int condition_row, const float* delta, bool graph, float* logits, int32_t* routes) {
        if (cursor < 0) throw std::runtime_error("Reset the ZONOS3 backbone after a generation or a failed call");
        validate_rows(ids, count, cursor, speaker, speaker_row, buckets, condition_row, delta, logits);
        work = lm_buffer;
        try {
            upload(lm->rows, ids, size_t(count) * (codebooks + 1) * sizeof(int32_t));
            if (speaker_row >= 0) upload(lm->speaker, speaker, 192 * sizeof(float));
            if (delta) upload(lm->deltas, delta, sources * width * sizeof(float));
            int rows = 1;
            if (graph && count == 1 && speaker_row < 0 && condition_row < 0) {
                const uint64_t step = delta ? 2 : 1;
                if (!tfcuda::graph_has(ctx, step)) {
                    tfcuda::GraphCaptureGuard capture(ctx);
                    if (!capture.begin()) throw std::runtime_error(ctx.last_error);
                    backbone_rows(*this, *lm, 0, 1, absent, absent, nullptr, delta != nullptr, true);
                    if (!capture.end(step)) throw std::runtime_error(ctx.last_error);
                }
                if (!tfcuda::graph_launch(ctx, step)) throw std::runtime_error(ctx.last_error);
            } else {
                for (int first = 0; first < count; first += rows) {
                    rows = std::min(prompt_rows, count - first);
                    backbone_rows(*this, *lm, first, rows, speaker_row < 0 ? absent : speaker_row - first,
                                  condition_row < 0 ? absent : condition_row - first, buckets, delta != nullptr, first + rows == count);
                }
            }
            download(logits, lm->logits, codebooks * audio_vocab * sizeof(float));
            std::array<int32_t, 2 * (layers - 1) * prompt_rows> chosen;
            if (routes) download(chosen.data(), lm->routes, 2 * (layers - 1) * rows * sizeof(int32_t));
            finish();
            if (routes)
                for (int l = 0; l + 1 < layers; ++l) std::copy_n(&chosen[2 * ((l + 1) * rows - 1)], 2, routes + 2 * l);
            cursor += count;
        } catch (...) {
            cursor = -1;
            cudaStreamSynchronize(ctx.stream);
            throw;
        }
    }

    void sample() {
        run("sample", {{lm->logits, lm->stream, lm->draw, lm->draws, lm->rows}, {}, {}}, codebooks);
        run("advance", {{0, lm->stream, lm->draw, 0, lm->rows}, {}, {}}, 1, 1, 1);
    }

    // Continues after the logits of the last call and fills the stream from row draw.first on. Returns the first frame
    // past the audio. Afterwards the backbone holds rows that nobody asked for, so it needs a reset.
    int generate(Draw draw, const double* draws, const float* delta, int32_t* stream) {
        if (cursor < 1) throw std::runtime_error("Generation needs a prompt");
        const int rows = draw.total - draw.first;
        if (!draws || !stream || draw.first < 1 || rows < 1 || rows > max_context - cursor || draw.total > max_context ||
            draw.end > draw.total || draw.top_k < 0 || draw.window < 0 || !(draw.temperature > 0.0) || !(draw.top_p > 0.0))
            throw std::invalid_argument("Invalid ZONOS3 generation arguments");
        work = lm_buffer;
        cursor = -1;
        const uint64_t step = delta ? 4 : 3;
        constexpr int ahead = 2;  // rows that are under way while the host looks for the end
        cudaEvent_t events[ahead + 1] = {};
        try {
            for (auto& event : events) check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            upload(lm->draw, &draw, sizeof(draw));
            upload(lm->draws, draws, size_t(rows) * codebooks * sizeof(double));
            upload(lm->stream, stream, size_t(draw.total) * codebooks * sizeof(int32_t));
            if (delta) upload(lm->deltas, delta, sources * width * sizeof(float));
            if (rows > 1 && !tfcuda::graph_has(ctx, step)) {
                tfcuda::GraphCaptureGuard capture(ctx);
                if (!capture.begin()) throw std::runtime_error(ctx.last_error);
                sample();
                backbone_rows(*this, *lm, 0, 1, absent, absent, nullptr, delta != nullptr, true);
                if (!capture.end(step)) throw std::runtime_error(ctx.last_error);
            }
            for (int i = 0; i + 1 < rows; ++i) {
                if (!tfcuda::graph_launch(ctx, step)) throw std::runtime_error(ctx.last_error);
                const int slot = i % (ahead + 1), old = (i + 1) % (ahead + 1);
                check(cudaMemcpyAsync(&host_draws[slot], work + lm->draw, sizeof(Draw), cudaMemcpyDeviceToHost, ctx.stream));
                check(cudaEventRecord(events[slot], ctx.stream));
                if (i < ahead) continue;
                check(cudaEventSynchronize(events[old]));
                if (host_draws[old].done) break;
            }
            sample();  // does nothing after the end
            download(&draw, lm->draw, sizeof(draw));
            download(stream, lm->stream, size_t(draw.total) * codebooks * sizeof(int32_t));
            finish();
        } catch (...) {
            cudaStreamSynchronize(ctx.stream);
            for (auto event : events) if (event) cudaEventDestroy(event);
            throw;
        }
        for (auto event : events) cudaEventDestroy(event);
        return draw.end;
    }

    void gemm(const Matrix& mat, uint32_t input, uint32_t output, int rows) {
        if (!tfcuda::lt_gemm_nt(ctx, rows, mat.out, mat.in, CUDA_R_16F, work + input,
                              CUDA_R_16F, weights.d_ptr + mat.data, CUDA_R_32F, work + output))
            throw std::runtime_error(ctx.last_error);
    }

    void render(const int32_t* codes, int frames, float* audio) {
        validate_codes(codes, frames, audio);
        DecodeWork scratch(frames);
        if (scratch.arena.size > codec_bytes) {
            check(cudaFree(codec_buffer));
            codec_buffer = nullptr;
            codec_bytes = 0;
            check(cudaMalloc(&codec_buffer, scratch.arena.size));
            codec_bytes = scratch.arena.size;
        }
        work = codec_buffer;
        auto a = twiddles(736), b = twiddles(2208);
        try {
            upload(scratch.codes, codes, size_t(frames) * codebooks * sizeof(int32_t));
            upload(scratch.twiddle_short, a.data(), a.size() * sizeof(float));
            upload(scratch.twiddle_long, b.data(), b.size() * sizeof(float));
            decode(*this, *codec, scratch, frames);
            download(audio, scratch.audio, size_t(frames) * samples_per_frame * sizeof(float));
            finish();
            tfcuda::flush_autotune_cache(ctx);
        } catch (...) {
            cudaStreamSynchronize(ctx.stream);
            throw;
        }
    }
};

template <class Call>
int guarded(void* handle, Call call) {
    if (!handle) {
        last_error = "Missing ZONOS3 engine handle";
        return -1;
    }
    auto* engine = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(engine, last_error, -1);
    try {
        call(*engine);
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}
} // namespace

extern "C" void* tf_zonos3_create(const char* weights, const char* shader, int device) {
    try {
        auto engine = std::make_unique<Engine>();
        engine->initialize(weights, shader, device);
        return engine.release();
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    }
}
extern "C" void tf_zonos3_destroy(void* engine) { delete static_cast<Engine*>(engine); }
extern "C" const char* tf_zonos3_last_error() { return last_error.c_str(); }
extern "C" int tf_zonos3_reset(void* handle) { return guarded(handle, [](Engine& e) { e.reset(); }); }
extern "C" int tf_zonos3_forward(void* handle, const int32_t* ids, int rows, const float* speaker,
                                 int speaker_row, const int32_t* buckets, int condition_row,
                                 const float* deltas, int graph, float* logits, int32_t* routes) {
    return guarded(handle, [&](Engine& e) { e.forward(ids, rows, speaker, speaker_row, buckets, condition_row, deltas, graph != 0, logits, routes); });
}
extern "C" int tf_zonos3_decode(void* handle, const int32_t* codes, int frames, float* audio) {
    return guarded(handle, [&](Engine& e) { e.render(codes, frames, audio); });
}
// Only for CUDA. The stream is [total, 10] codes in delayed order: rows before `first` are given, the others get the
// sampled codes. There is one draw in [0, 1) for each code. Needs the logits of a prompt, and a reset afterwards.
extern "C" int tf_zonos3_generate(void* handle, const double* draws, const float* deltas, int first, int min_end, int end,
                                  int total, int greedy, double temperature, int top_k, double top_p, double min_p,
                                  double penalty, int window, int penalized, int32_t* stream, int* frames) {
    return guarded(handle, [&](Engine& e) {
        *frames = e.generate({temperature, top_p, min_p, penalty, top_k, greedy, window, penalized, first, min_end, total,
                              first, end, 0, 0}, draws, deltas, stream);
    });
}
