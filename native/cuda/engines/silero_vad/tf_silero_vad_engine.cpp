// SPDX-License-Identifier: MIT
#include "tf_cuda_core.h"
#include "engines/tf_silero_vad_model.h"

#include <cstring>

namespace {

using namespace silero_vad;
thread_local std::string last_error;

struct Json {
    const tfcuda::JsonVal* value;

    bool missing() const { return value == nullptr; }
    bool object() const { return value && value->type == tfcuda::JsonVal::J_OBJ; }
    bool array() const { return value && value->type == tfcuda::JsonVal::J_ARR; }
    size_t size() const { return object() ? value->oval.size() : value->aval.size(); }
    Json field(const std::string& key) const { return {value ? value->get(key) : nullptr}; }
    Json index(size_t i) const { return {&value->aval[i]}; }
    std::string text() const { return value ? value->as_str() : std::string(); }
    uint64_t uint() const {
        return value && value->is_int_literal && value->has_u64 ? value->uval : UINT64_MAX;
    }
};

void check(cudaError_t status, const char* action) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
}

struct Transfer {
    float* host = nullptr;
    float* device = nullptr;
    size_t capacity = 0;

    Transfer() = default;
    Transfer(const Transfer&) = delete;
    Transfer& operator=(const Transfer&) = delete;
    ~Transfer() { release(); }

    void release() {
        if (device) cudaFree(device);
        if (host) cudaFreeHost(host);
        device = nullptr;
        host = nullptr;
        capacity = 0;
    }

    void reserve(size_t bytes) {
        if (bytes <= capacity) return;
        Transfer fresh;
        check(cudaMallocHost(&fresh.host, bytes), "Allocate pinned Silero VAD staging");
        check(cudaMalloc(&fresh.device, bytes), "Allocate Silero VAD device buffer");
        std::swap(host, fresh.host);
        std::swap(device, fresh.device);
        capacity = bytes;
    }
};

class CudaEngine {
public:
    tfcuda::Context ctx;
    int previous_rate = 0;
    std::array<Params, 2> models;

    ~CudaEngine() {
        if (!ctx.cu_ctx) return;
        cudaSetDevice(ctx.device_id);
        tfcuda::graph_clear(ctx);
        step_input.release();
        step_output.release();
        batch_input.release();
        batch_output.release();
        multi_input.release();
        multi_output.release();
        if (multi_states) cudaFree(multi_states);
        if (features) cudaFree(features);
        if (state) cudaFree(state);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        tfcuda::JsonVal manifest;
        std::string error;
        if (!tfcuda::parse_json_file(tfcommon::tfw_sidecar_path(path), manifest, error))
            throw std::runtime_error(error);
        if (!tfcuda::init_context(ctx, device, 0) || !tfcuda::load_tfw_raw(ctx, path, weights))
            throw std::runtime_error(ctx.last_error);
        models = read_models(Json{&manifest}, weights.size_bytes, [&](uint64_t off, uint64_t bytes) {
            return weights.range_ok(off, bytes);
        });

        auto source = shader && *shader ? shader
            : tfcuda::resolve_shader_path("tf_silero_vad.cu", "silero_vad");
        auto cuda = tfcuda::read_text_file_str(source);
        if (cuda.empty()) throw std::runtime_error("Unable to read tf_silero_vad.cu");
        auto module = tfcuda::compile_or_load_module(ctx, "silero_vad", cuda);
        if (!module) throw std::runtime_error(ctx.last_error);
        step_kernel = tfcuda::get_kernel(ctx, module, "silero_vad_step");
        lstm_kernel = tfcuda::get_kernel(ctx, module, "silero_vad_lstm");
        project_kernel = tfcuda::get_kernel(ctx, module, "silero_vad_project");
        head_kernel = tfcuda::get_kernel(ctx, module, "silero_vad_head");
        feature_kernel = tfcuda::get_kernel(ctx, module, "silero_vad_features_projected");
        multi_f32_kernel = tfcuda::get_kernel(ctx, module, "silero_vad_step_multi_f32");
        multi_i16_kernel = tfcuda::get_kernel(ctx, module, "silero_vad_step_multi_i16");
        if (!step_kernel || !feature_kernel || !lstm_kernel || !project_kernel || !head_kernel || !multi_f32_kernel ||
            !multi_i16_kernel)
            throw std::runtime_error(ctx.last_error);

        step_input.reserve(512 * sizeof(float));
        step_output.reserve(sizeof(float));
        check(cudaMalloc(&state, state_floats * sizeof(float)), "Allocate Silero VAD state");
    }

    void copy_recurrent(float* out) const {
        check(cudaMemcpy(out, state + context_floats, recurrent_bytes, cudaMemcpyDeviceToHost),
              "Read Silero VAD recurrent state");
    }

    void run(const float* audio, float* out, Params p, bool step, bool graph) {
        auto& input = step ? step_input : batch_input;
        auto& output = step ? step_output : batch_output;
        const size_t input_bytes = size_t(p.samples) * sizeof(float);
        const size_t output_bytes = size_t(p.chunks) * sizeof(float);
        const size_t feature_bytes = p.chunks > 1 ? output_bytes * 512 : 0; // 128 FP32 gate vectors
        if (input_bytes > input.capacity || output_bytes > output.capacity ||
            feature_bytes > feature_capacity) {
            // Step uses its own stable staging buffers.
            for (auto it = ctx.graph_cache.begin(); it != ctx.graph_cache.end();) {
                if (it->first & batch_key) {
                    cudaGraphExecDestroy(it->second.exec);
                    it = ctx.graph_cache.erase(it);
                } else {
                    ++it;
                }
            }
        }
        input.reserve(input_bytes);
        output.reserve(output_bytes);
        if (feature_bytes > feature_capacity) {
            float* fresh = nullptr;
            check(cudaMalloc(&fresh, feature_bytes), "Allocate Silero VAD features");
            if (features) cudaFree(features);
            features = fresh;
            feature_capacity = feature_bytes;
        }
        std::memcpy(input.host, audio, input_bytes);

        auto enqueue = [&] {
            check(cudaMemcpyAsync(input.device, input.host, input_bytes, cudaMemcpyHostToDevice,
                                  ctx.stream), "Upload Silero VAD audio");
            auto launch = [&](CUfunction kernel, unsigned blocks, unsigned block, void** args) {
                if (!tfcuda::launch_kernel(ctx, kernel, blocks, 1, 1, block, 1, 1, 0, args))
                    throw std::runtime_error(ctx.last_error);
            };
            if (p.chunks == 1) {
                void* args[] = {&weights.d_ptr, &input.device, &state, &output.device, &p};
                launch(step_kernel, 1, threads, args);
            } else {
                void* extract[] = {&weights.d_ptr, &input.device, &state, &features, &p};
                launch(feature_kernel, (p.chunks + together - 1) / together, threads, extract);
                for (unsigned layer = 0; layer < p.layers; ++layer) {
                    void* project[] = {&weights.d_ptr, &features, &p};
                    if (layer) launch(project_kernel, p.chunks, threads, project);
                    void* recur[] = {&weights.d_ptr, &state, &features, &p, &layer};
                    launch(lstm_kernel, 1, 256, recur);
                }
                void* finish[] = {&weights.d_ptr, &input.device, &state, &features, &output.device, &p};
                launch(head_kernel, p.chunks, threads, finish);
            }
            check(cudaMemcpyAsync(output.host, output.device, output_bytes, cudaMemcpyDeviceToHost,
                                  ctx.stream), "Download Silero VAD probabilities");
        };
        try {
            const bool replay = graph && (step || p.chunks <= 256);
            const uint64_t key = (step ? 0 : batch_key) |
                (uint64_t(p.samples) << 2) | (p.chunk == 512 ? 2 : 0) | p.clear_state;
            if (replay && !tfcuda::graph_has(ctx, key)) {
                // Capture has no forward side effects. Stable pinned staging lets
                // the graph own both transfers as well as the fused kernel.
                tfcuda::GraphCaptureGuard capture(ctx);
                if (!capture.begin()) throw std::runtime_error(ctx.last_error);
                enqueue();
                if (!capture.end(key)) throw std::runtime_error(ctx.last_error);
            }
            // The kernels change the state from here on. After an error above, a lost capture for example, the stream
            // goes on from its last good call.
            previous_rate = 0;
            if (!replay) enqueue();
            else if (!tfcuda::graph_launch(ctx, key)) throw std::runtime_error(ctx.last_error);
            check(cudaStreamSynchronize(ctx.stream), "Synchronize Silero VAD output");
            tfcuda::graph_evict_if_over(ctx, 24);
        } catch (...) {
            cudaStreamSynchronize(ctx.stream);
            throw;
        }
        std::memcpy(out, output.host, output_bytes);
    }

private:
    static constexpr uint64_t batch_key = uint64_t(1) << 63;
    static constexpr unsigned together = 4; // TOGETHER in tf_silero_vad.cu
    tfcuda::DeviceWeights weights;
    Transfer step_input, step_output, batch_input, batch_output;
    float* state = nullptr;
    float* features = nullptr;
    size_t feature_capacity = 0;
    CUfunction step_kernel = nullptr;
    CUfunction feature_kernel = nullptr;
    CUfunction lstm_kernel = nullptr;
    CUfunction project_kernel = nullptr;
    CUfunction head_kernel = nullptr;
    CUfunction multi_f32_kernel = nullptr;
    CUfunction multi_i16_kernel = nullptr;
    Transfer multi_input, multi_output;
    float* multi_states = nullptr;
    int multi_streams_cap = 0, multi_rate = 0;

    // The streams that already run keep their states.
    void grow_states(int n_streams) {
        constexpr size_t one = 576u * sizeof(float);
        float* fresh = nullptr;
        check(cudaMalloc(&fresh, n_streams * one), "Allocate multi-stream states");
        // On the engine's own stream: work on the default stream could land after the first kernel.
        cudaError_t status = cudaMemsetAsync(fresh, 0, n_streams * one, ctx.stream);
        if (status == cudaSuccess && multi_states)
            status = cudaMemcpyAsync(fresh, multi_states, multi_streams_cap * one, cudaMemcpyDeviceToDevice, ctx.stream);
        if (status == cudaSuccess) status = cudaStreamSynchronize(ctx.stream);
        if (status != cudaSuccess) {
            cudaFree(fresh);
            check(status, "Move multi-stream states");
        }
        cudaFree(multi_states);
        multi_states = fresh;
        multi_streams_cap = n_streams;
    }

public:
    void run_multi(const void* audio_batch, int n_streams, int rate, float* opt_host_states, float* out_probs, bool is_i16) {
        if (n_streams <= 0) return;
        const size_t bank = rate == 16000 ? 0 : (rate == 8000 ? 1 : 99);
        if (bank > 1 || !models[bank].chunk) throw std::runtime_error("Unsupported Silero sample rate");
        Params p = models[bank];
        p.samples = p.chunk;
        p.chunks = 1;
        p.clear_state = 0;
        const size_t elem_sz = is_i16 ? sizeof(int16_t) : sizeof(float);
        const size_t in_bytes = (size_t)n_streams * p.chunk * elem_sz;
        const size_t out_bytes = (size_t)n_streams * sizeof(float);
        const size_t st_bytes = (size_t)n_streams * 576u * sizeof(float);
        bool reallocated = (in_bytes > multi_input.capacity || out_bytes > multi_output.capacity || n_streams > multi_streams_cap);
        if (reallocated) {
            for (auto it = ctx.graph_cache.begin(); it != ctx.graph_cache.end();) {
                if ((it->first >> 56) == 0xAAULL) {
                    cudaGraphExecDestroy(it->second.exec);
                    it = ctx.graph_cache.erase(it);
                } else ++it;
            }
            multi_input.reserve(in_bytes);
            multi_output.reserve(out_bytes);
            if (n_streams > multi_streams_cap) grow_states(n_streams);
        }
        std::memcpy(multi_input.host, audio_batch, in_bytes);
        if (opt_host_states) {
            check(cudaMemcpyAsync(multi_states, opt_host_states, st_bytes, cudaMemcpyHostToDevice, ctx.stream), "Upload multi states");
        }
        auto enqueue = [&] {
            check(cudaMemcpyAsync(multi_input.device, multi_input.host, in_bytes, cudaMemcpyHostToDevice, ctx.stream), "Upload multi audio");
            void* args[] = {&weights.d_ptr, &multi_input.device, &multi_states, &multi_output.device, &p};
            CUfunction fn = is_i16 ? multi_i16_kernel : multi_f32_kernel;
            if (!tfcuda::launch_kernel(ctx, fn, (unsigned)n_streams, 1, 1, 128, 1, 1, 0, args))
                throw std::runtime_error(ctx.last_error);
            check(cudaMemcpyAsync(multi_output.host, multi_output.device, out_bytes, cudaMemcpyDeviceToHost, ctx.stream), "Download multi probs");
        };
        // With opt_host_states the caller owns the states. Without it they stay on the GPU.
        if (!opt_host_states) {
            uint64_t gkey = (0xAAULL << 56) | ((uint64_t)n_streams << 4) | (p.chunk == 512 ? 2 : 0) | (is_i16 ? 1 : 0);
            if (!tfcuda::graph_has(ctx, gkey)) {
                tfcuda::GraphCaptureGuard cap(ctx);
                if (!cap.begin()) throw std::runtime_error(ctx.last_error);
                enqueue();
                if (!cap.end(gkey)) throw std::runtime_error(ctx.last_error);
            }
            // A new sample rate starts every stream afresh, but only once nothing can stop the call before its kernel.
            if (multi_rate && multi_rate != rate) reset_multi(multi_streams_cap);
            multi_rate = rate;
            if (!tfcuda::graph_launch(ctx, gkey)) throw std::runtime_error(ctx.last_error);
        } else {
            enqueue();
            check(cudaMemcpyAsync(opt_host_states, multi_states, st_bytes, cudaMemcpyDeviceToHost, ctx.stream), "Download multi states");
        }
        check(cudaStreamSynchronize(ctx.stream), "Sync multi Silero");
        tfcuda::graph_evict_if_over(ctx, 24);
        std::memcpy(out_probs, multi_output.host, out_bytes);
    }
    void reset_multi(int n_streams) {
        if (multi_states && n_streams > 0) {
            int n = std::min(n_streams, multi_streams_cap);
            check(cudaMemsetAsync(multi_states, 0, (size_t)n * 576u * sizeof(float), ctx.stream), "Reset multi states");
            check(cudaStreamSynchronize(ctx.stream), "Sync reset multi");
        }
    }
};

int process(void* handle, const float* audio, size_t samples, int rate, bool graph,
            float* out, bool step, float* recurrent = nullptr) {
    try {
        if (!handle) throw std::runtime_error("Missing Silero VAD handle");
        auto* engine = static_cast<CudaEngine*>(handle);
        TFCUDA_GUARD_CALL(engine, last_error, -1);
        auto params = call_params(engine->models, rate, samples, audio, out, step,
                                  engine->previous_rate);
        if (recurrent) start_clip(params);
        if (!params.chunks) return 0;
        engine->run(audio, out, params, step, graph);
        if (recurrent) engine->copy_recurrent(recurrent);
        engine->previous_rate = rate;
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}

} // namespace

extern "C" {

const char* tf_silero_vad_last_error() { return last_error.c_str(); }

void* tf_silero_vad_create(const char* path, const char* shader, int device) {
    try {
        if (!path || !*path) throw std::runtime_error("Missing Silero VAD weight path");
        auto engine = std::make_unique<CudaEngine>();
        engine->init(path, shader, device);
        return engine.release();
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

void tf_silero_vad_destroy(void* handle) {
    delete static_cast<CudaEngine*>(handle);
}

int tf_silero_vad_reset(void* handle) {
    try {
        if (!handle) throw std::runtime_error("Missing Silero VAD handle");
        auto* engine = static_cast<CudaEngine*>(handle);
        TFCUDA_GUARD_CALL(engine, last_error, -1);
        engine->previous_rate = 0;
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}

int tf_silero_vad_step(void* handle, const float* audio, size_t samples,
                       int rate, int mode, float* out) {
    return process(handle, audio, samples, rate, mode != 0, out, true);
}

int tf_silero_vad_predict_clip(void* handle, const float* audio, size_t samples,
                               int rate, int mode, float* out, float* recurrent) {
    if (!recurrent) {
        last_error = "Missing Silero VAD recurrent output";
        return -1;
    }
    return process(handle, audio, samples, rate, mode != 0, out, false, recurrent);
}

int tf_silero_vad_process_batch(void* handle, const float* audio, size_t samples,
                                int rate, int mode, float* out) {
    return process(handle, audio, samples, rate, mode != 0, out, false);
}

int tf_silero_vad_step_multi_f32(void* handle, const float* audio_batch, int n_streams, int rate, float* opt_host_states, float* out_probs) {
    try {
        auto* engine = static_cast<CudaEngine*>(handle);
        TFCUDA_GUARD_CALL(engine, last_error, -1);
        engine->run_multi(audio_batch, n_streams, rate, opt_host_states, out_probs, false);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
int tf_silero_vad_step_multi_i16(void* handle, const int16_t* audio_batch, int n_streams, int rate, float* opt_host_states, float* out_probs) {
    try {
        auto* engine = static_cast<CudaEngine*>(handle);
        TFCUDA_GUARD_CALL(engine, last_error, -1);
        engine->run_multi(audio_batch, n_streams, rate, opt_host_states, out_probs, true);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
int tf_silero_vad_reset_multi(void* handle, int n_streams) {
    try {
        auto* engine = static_cast<CudaEngine*>(handle);
        TFCUDA_GUARD_CALL(engine, last_error, -1);
        engine->reset_multi(n_streams);
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

int tf_silero_vad_graph_count(void* handle) {
    return handle ? (int)static_cast<CudaEngine*>(handle)->ctx.graph_cache.size() : -1;
}

} // extern "C"
