// SPDX-License-Identifier: MIT
#include "tf_cuda_core.h"

#include "engines/tf_kitten_tts_kernels.h"
#include "engines/tf_kitten_tts_program.h"
#include "tf_kitten_tts_fused.h"

#include <cstring>
#include <utility>

namespace {
using namespace tfkitten;

static thread_local std::string last_error;

void cuda_check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

class Engine {
public:
    tfcuda::Context ctx;

    Engine(const char* path, int device) {
        try {
            initialize(path, device);
        } catch (...) {
            close();
            throw;
        }
    }

    ~Engine() { close(); }

    void synthesize(const int32_t* ids, int tokens, const float* style, float speed, uint32_t seed,
                    bool graph, const float** out, int32_t* size, int32_t* durations) {
        validate_input(geometry_, ids, tokens, style, speed);
        if (!out || !size || !durations) throw std::invalid_argument("Missing KittenTTS output buffer");
        std::memcpy(host_input_.data(), ids, tokens * sizeof(int32_t));
        std::memcpy(host_input_.data() + style_offset, style, 2 * style_width * sizeof(float));
        std::memcpy(host_input_.data() + speed_offset, &speed, sizeof(speed));
        std::memcpy(host_input_.data() + seed_offset, &seed, sizeof(seed));
        if (tokens != tokens_) {
            auto next = encode(weights_, geometry_, tokens);
            tfcuda::graph_clear(ctx);
            reserve(encoder_, next.program.bytes);
            encoding_ = std::move(next);
            tokens_ = tokens;
            frames_ = 0;
            encoder_warm_ = false;
        }
        cuda_check(cudaMemcpyAsync(input_.data, host_input_.data(), alignment_offset, cudaMemcpyHostToDevice, ctx.stream));
        run(encoding_.program, encoder_, 1, graph, encoder_warm_);
        std::array<int32_t, max_tokens> duration;
        cuda_check(cudaMemcpyAsync(duration.data(), encoder_.data + encoding_.duration, tokens * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, ctx.stream));
        cuda_check(cudaStreamSynchronize(ctx.stream));
        std::array<int32_t, max_frames> alignment;
        const int frames = align(duration.data(), tokens, alignment.data());
        cuda_check(cudaMemcpyAsync(input_.data + alignment_offset, alignment.data(), frames * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, ctx.stream));
        render(frames, nullptr, graph, out, size);
        std::memcpy(durations, duration.data(), tokens * sizeof(int32_t));
    }

    void decode_features(const Features& features, int frames, const float* style, bool graph,
                         const float** out, int32_t* size) {
        validate_features(features, frames, style);
        if (!out || !size) throw std::invalid_argument("Missing KittenTTS output buffer");
        upload(input_.data + style_offset, style, style_width);
        render(frames, &features, graph, out, size);
    }

private:
    struct Buffer {
        uint8_t* data = nullptr;
        size_t bytes = 0;
    };

    tfcuda::MappedWeights mapped_;
    Weights weights_;
    Geometry geometry_{};
    std::array<CUfunction, static_cast<size_t>(Op::dot) + 1> functions_{};
    Buffer input_, encoder_, decoder_;
    std::array<uint8_t, alignment_offset> host_input_{};
    std::vector<float> audio_;
    int tokens_ = 0, frames_ = 0;
    bool external_ = false;
    bool encoder_warm_ = false, decoder_warm_ = false;
    Encoding encoding_{};
    Decoding decoding_{};

    // `values` are on the host or on this GPU.
    void upload(uint8_t* to, const float* values, size_t count) {
        cuda_check(cudaMemcpyAsync(to, values, count * sizeof(float), cudaMemcpyDefault, ctx.stream));
    }

    // Decodes `features`, or without them the current encoding.
    void render(int frames, const Features* features, bool graph, const float** out, int32_t* size) {
        if (frames != frames_ || external_ != bool(features)) {
            auto next = decode(weights_, geometry_, tokens_, frames, features ? nullptr : &encoding_, true);
            tfcuda::graph_clear(ctx);
            reserve(decoder_, next.program.bytes);
            decoding_ = std::move(next);
            frames_ = frames;
            external_ = bool(features);
            decoder_warm_ = false;
        }
        const int samples = frames * samples_per_frame;
        audio_.resize(samples);
        if (features) {
            decoding_.place(*features, geometry_, frames, [&](size_t offset, const float* data, size_t count) {
                upload(decoder_.data + offset, data, count);
            });
        }
        run(decoding_.program, decoder_, 2, graph, decoder_warm_);
        cuda_check(cudaMemcpyAsync(audio_.data(), decoder_.data + decoding_.waveform, samples * sizeof(float),
                                   cudaMemcpyDeviceToHost, ctx.stream));
        cuda_check(cudaStreamSynchronize(ctx.stream));
        *out = audio_.data();
        *size = samples;
        tfcuda::flush_autotune_cache(ctx);
    }

    void initialize(const char* path, int device) {
        if (!path || !*path) throw std::invalid_argument("Missing KittenTTS weights path");
        tfcuda::JsonVal manifest;
        std::string error;
        if (!tfcuda::parse_json_file(std::string(path) + ".json", manifest, error) ||
            manifest.get_str("format") != "tfw_kitten_tts")
            throw std::runtime_error(error.empty() ? "Wrong KittenTTS manifest format" : error);
        if (!tfcuda::init_context(ctx, device)) throw std::runtime_error(ctx.last_error);
        if (!tfcuda::load_tfw_weights(ctx, path, mapped_, true)) throw std::runtime_error(ctx.last_error);
        std::unordered_map<std::string, size_t> offsets;
        for (const auto& pair : mapped_.tensors) {
            const auto& t = pair.second;
            if (t.offset % 256 || !t.nbytes || t.offset > mapped_.file_size || t.nbytes > mapped_.file_size - t.offset)
                throw std::runtime_error("Invalid KittenTTS tensor range");
            weights_.emplace(pair.first, Weight{t.offset, t.nbytes});
            offsets.emplace(pair.first, t.offset);
        }
        std::string missing;
        const auto offset = tfcuda::tfw_require(offsets, "geometry", missing);
        require(weights_, "geometry", sizeof(geometry_));
        std::memcpy(&geometry_, static_cast<const uint8_t*>(mapped_.host_ptr) + offset, sizeof(geometry_));
        tfcuda::release_host_mmap(mapped_);
        geometry_.validate();
        const auto initial = encode(weights_, geometry_, 1);
        (void)decode(weights_, geometry_, 1, 1, &initial, true);
        const CUmodule module = tfcuda::compile_or_load_module(ctx, "kitten_tts", std::string(kernels) + fused_kernels);
        if (!module) throw std::runtime_error(ctx.last_error);
        for (size_t i = 1; i < functions_.size(); ++i) {
            functions_[i] = tfcuda::get_kernel(ctx, module, kernel_name(static_cast<Op>(i)));
            if (!functions_[i]) throw std::runtime_error(ctx.last_error);
        }
        reserve(input_, input_bytes);
    }

    void close() {
        if (ctx.stream) {
            (void)cudaSetDevice(ctx.device_id);
            (void)cudaStreamSynchronize(ctx.stream);
            tfcuda::flush_autotune_cache(ctx);
            tfcuda::graph_clear(ctx);
        }
        for (const auto& buffer : {input_, encoder_, decoder_})
            if (buffer.data) (void)cudaFree(buffer.data);
        tfcuda::free_tfw_weights(mapped_);
        tfcuda::destroy_context(ctx);
    }

    static void reserve(Buffer& buffer, size_t bytes) {
        if (buffer.bytes >= bytes) return;
        void* data = nullptr;
        cuda_check(cudaMalloc(&data, bytes));
        if (buffer.data) {
            const auto status = cudaFree(buffer.data);
            if (status != cudaSuccess) {
                (void)cudaFree(data);
                cuda_check(status);
            }
        }
        buffer = {static_cast<uint8_t*>(data), bytes};
    }

    void* pointer(const Program& plan, Index id, const Buffer& scratch) const {
        if (id == none) return input_.data;
        const auto& v = plan.values[id];
        switch (v.space) {
        case Space::weight: return static_cast<uint8_t*>(mapped_.d_ptr) + v.offset;
        case Space::input: return input_.data + v.offset;
        case Space::encoder: return encoder_.data + v.offset;
        case Space::scratch: return scratch.data + v.offset;
        }
        throw std::runtime_error("Invalid KittenTTS buffer space");
    }

    void execute(const Program& plan, const Buffer& scratch) {
        for (const Call& call : plan.calls) {
            if (call.op == Op::gemm) {
                const Value& a = plan.values[call.inputs[0]];
                const Value& out = plan.values[call.output];
                const bool ok = tfcuda::lt_gemm(ctx, out.rows, out.cols, a.cols, false, true,
                    CUDA_R_32F, pointer(plan, call.inputs[0], scratch), a.cols,
                    CUDA_R_32F, pointer(plan, call.inputs[1], scratch), a.cols,
                    CUDA_R_32F, pointer(plan, call.output, scratch), out.cols);
                if (!ok) throw std::runtime_error(ctx.last_error);
            } else {
                std::array<void*, 6> bindings;
                std::array<void*, 7> args;
                for (size_t i = 0; i < call.inputs.size(); ++i) {
                    bindings[i] = pointer(plan, call.inputs[i], scratch);
                    args[i] = &bindings[i];
                }
                bindings.back() = pointer(plan, call.output, scratch);
                args[5] = &bindings.back();
                Params params = call.params;
                args[6] = &params;
                if (!tfcuda::launch_kernel(ctx, functions_[static_cast<size_t>(call.op)],
                                           call.groups, 1, 1, threads, 1, 1, 0, args.data()))
                    throw std::runtime_error(ctx.last_error);
            }
        }
    }

    void run(const Program& plan, const Buffer& scratch, uint64_t key, bool graph, bool& warmed) {
        if (graph && warmed && !tfcuda::graph_has(ctx, key)) {
            tfcuda::GraphCaptureGuard capture(ctx);
            if (capture.begin()) {
                execute(plan, scratch);
                if (!capture.end(key)) throw std::runtime_error(ctx.last_error);
            }
        }
        if (graph && tfcuda::graph_has(ctx, key)) {
            if (!tfcuda::graph_launch(ctx, key)) throw std::runtime_error(ctx.last_error);
        } else {
            execute(plan, scratch);
        }
        warmed = true;
    }
};
} // namespace

extern "C" {

const char* tf_kitten_tts_last_error() { return last_error.c_str(); }

void* tf_kitten_tts_create(const char* path, int32_t device) {
    try {
        last_error.clear();
        return new Engine(path, device);
    } catch (const std::exception& error) {
        last_error = error.what();
        return nullptr;
    }
}

void tf_kitten_tts_destroy(void* engine) { delete static_cast<Engine*>(engine); }

int tf_kitten_tts_synthesize(void* handle, const int32_t* ids, int32_t count, const float* style,
                             float speed, uint32_t seed, int32_t use_graph, const float** out, int32_t* size,
                             int32_t* durations) {
    try {
        last_error.clear();
        if (!handle) throw std::invalid_argument("Missing KittenTTS CUDA handle");
        auto* engine = static_cast<Engine*>(handle);
        TFCUDA_GUARD_CALL(engine, last_error, -1);
        engine->synthesize(ids, count, style, speed, seed, use_graph != 0, out, size, durations);
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return -1;
    }
}

int tf_kitten_tts_decode(void* handle, const float* text, const float* pitch, const float* energy, int32_t frames,
                         const float* style, int32_t use_graph, const float** out, int32_t* size,
                         const float* harmonics) {
    try {
        last_error.clear();
        if (!handle) throw std::invalid_argument("Missing KittenTTS CUDA handle");
        auto* engine = static_cast<Engine*>(handle);
        TFCUDA_GUARD_CALL(engine, last_error, -1);
        engine->decode_features({text, pitch, energy, harmonics}, frames, style, use_graph != 0, out, size);
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return -1;
    }
}

} // extern "C"
