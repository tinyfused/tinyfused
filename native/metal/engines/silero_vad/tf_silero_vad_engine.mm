// SPDX-License-Identifier: MIT
#import "tf_metal_core.h"
#include "engines/tf_silero_vad_model.h"

#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>

namespace {

using namespace silero_vad;
thread_local std::string last_error;

struct Json {
    id value;

    bool missing() const { return value == nil; }
    bool object() const { return [value isKindOfClass:NSDictionary.class]; }
    bool array() const { return [value isKindOfClass:NSArray.class]; }
    size_t size() const { return [value count]; }
    Json field(const std::string& key) const {
        return {object() ? ((NSDictionary*)value)[@(key.c_str())] : nil};
    }
    Json index(size_t i) const { return {((NSArray*)value)[i]}; }
    std::string text() const {
        if (![value isKindOfClass:NSString.class]) return {};
        const char* utf8 = [value UTF8String];
        return utf8 ? std::string(utf8, [value lengthOfBytesUsingEncoding:NSUTF8StringEncoding])
                    : std::string();
    }
    uint64_t uint() const {
        if (![value isKindOfClass:NSNumber.class]) return UINT64_MAX;
        auto number = (__bridge CFNumberRef)value;
        if (CFGetTypeID(number) == CFBooleanGetTypeID() || CFNumberIsFloatType(number) ||
            [value compare:@0] == NSOrderedAscending)
            return UINT64_MAX;
        return [value unsignedLongLongValue];
    }
};

class MetalEngine {
public:
    std::mutex mutex;
    int previous_rate = 0;
    std::array<Params, 2> models;

    ~MetalEngine() {
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        if (device != 0) throw std::runtime_error("Silero VAD uses the default Metal GPU");

        std::string msl, err;
        auto source = tfmetal::resolve_shader_path(shader, "tf_silero_vad.metal", "silero_vad");
        if (!tfmetal::read_text_file(source, msl, err)) throw std::runtime_error(err);
        auto cache = tfmetal::archive_cache_path(
            "silero_vad_" + std::to_string(tfcommon::tfw_fnv1a64(msl)) + ".metallib");
        if (!tfmetal::init_context(ctx, msl, cache) || !tfmetal::mmap_weights(ctx, path, weights))
            throw std::runtime_error(ctx.last_error);

        auto manifest_path = tfcommon::tfw_sidecar_path(path);
        NSData* data = [NSData dataWithContentsOfFile:@(manifest_path.c_str())];
        if (!data) throw std::runtime_error("Unable to read Silero VAD manifest");
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        models = read_models(Json{root}, weights.raw_size, [&](uint64_t off, uint64_t bytes) {
            return tfmetal::tfw_range_ok(weights, off, bytes);
        });

        pipeline = tfmetal::make_pipeline(ctx, @"silero_vad");
        feature_pipeline = tfmetal::make_pipeline(ctx, @"silero_vad_features");
        lstm_pipeline = tfmetal::make_pipeline(ctx, @"silero_vad_lstm");
        project_pipeline = tfmetal::make_pipeline(ctx, @"silero_vad_project");
        head_pipeline = tfmetal::make_pipeline(ctx, @"silero_vad_head");
        for (auto pipe : {pipeline, feature_pipeline, lstm_pipeline, project_pipeline, head_pipeline}) {
            if (!pipe) throw std::runtime_error(ctx.last_error);
            if (pipe.threadExecutionWidth != 32 ||
                pipe.maxTotalThreadsPerThreadgroup < (pipe == lstm_pipeline ? lstm_threads : threads))
                throw std::runtime_error("Unsupported Metal execution width for Silero VAD");
        }
        state = buffer(state_floats * sizeof(float), MTLResourceStorageModeShared);
        tfmetal::save_archive(ctx);
    }

    void copy_recurrent(float* out) const {
        std::memcpy(out, static_cast<const float*>(state.contents) + context_floats, recurrent_bytes);
    }

    void run(const float* audio, float* out, Params p, bool interactive) {
        const size_t input_bytes = size_t(p.samples) * sizeof(float);
        const size_t output_bytes = size_t(p.chunks) * sizeof(float);
        if (input.length < input_bytes) input = buffer(input_bytes, MTLResourceStorageModeShared);
        if (output.length < output_bytes) output = buffer(output_bytes, MTLResourceStorageModeShared);
        std::memcpy(input.contents, audio, input_bytes);
        if (interactive && p.chunks > 1) {
            using Clock = std::chrono::steady_clock;
            constexpr auto frame = std::chrono::nanoseconds(1000000000 / 60);
            for (uint32_t i = 0; i < p.chunks; ++i) {
                @autoreleasepool {
                    auto start = Clock::now();
                    Params slice = p;
                    slice.samples = std::min(p.chunk, p.samples - i * p.chunk);
                    slice.chunks = 1;
                    slice.clear_state = i == 0 && p.clear_state;
                    submit(slice, size_t(i) * p.chunk * sizeof(float), size_t(i) * sizeof(float));
                    if (i + 1 < p.chunks) std::this_thread::sleep_until(start + frame);
                }
            }
        } else {
            const size_t feature_bytes = output_bytes * 512; // 128 FP32 gate vectors
            if (p.chunks > 1 && features.length < feature_bytes)
                features = buffer(feature_bytes, MTLResourceStorageModePrivate);
            submit(p, 0, 0);
        }
        std::memcpy(out, output.contents, output_bytes);
    }

private:
    static constexpr NSUInteger lstm_threads = 512; // one per gate and unit
    tfmetal::Context ctx;
    tfmetal::MappedWeights weights;
    id<MTLComputePipelineState> pipeline = nil;
    id<MTLComputePipelineState> feature_pipeline = nil;
    id<MTLComputePipelineState> lstm_pipeline = nil;
    id<MTLComputePipelineState> project_pipeline = nil;
    id<MTLComputePipelineState> head_pipeline = nil;
    id<MTLBuffer> state = nil;
    id<MTLBuffer> input = nil;
    id<MTLBuffer> output = nil;
    id<MTLBuffer> features = nil;

    id<MTLBuffer> buffer(size_t bytes, MTLResourceOptions mode) {
        if (bytes > ctx.device.maxBufferLength)
            throw std::runtime_error("No memory for a Silero VAD buffer above the limit of the device");
        id<MTLBuffer> result = [ctx.device newBufferWithLength:bytes options:mode];
        if (!result) throw std::runtime_error("Could not allocate a Silero VAD Metal buffer");
        return result;
    }

    void submit(Params p, size_t input_offset, size_t output_offset) {
        id<MTLCommandBuffer> command = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) throw std::runtime_error("Could not create the Silero VAD Metal encoder");
        [encoder setBuffer:weights.buf offset:0 atIndex:0];
        [encoder setBuffer:input offset:input_offset atIndex:1];
        [encoder setBuffer:state offset:0 atIndex:2];
        [encoder setBytes:&p length:sizeof(p) atIndex:4];
        auto dispatch = [&](id<MTLComputePipelineState> pipe, NSUInteger groups, NSUInteger group) {
            [encoder setComputePipelineState:pipe];
            [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
        };
        if (p.chunks > 1) {
            [encoder setBuffer:features offset:0 atIndex:3];
            dispatch(feature_pipeline, p.chunks, threads);
            for (uint32_t layer = 0; layer < p.layers; ++layer) {
                if (layer) dispatch(project_pipeline, p.chunks, threads);
                [encoder setBytes:&layer length:sizeof(layer) atIndex:5];
                dispatch(lstm_pipeline, 1, lstm_threads);
            }
            [encoder setBuffer:output offset:output_offset atIndex:5];
            dispatch(head_pipeline, p.chunks, threads);
        } else {
            [encoder setBuffer:output offset:output_offset atIndex:3];
            dispatch(pipeline, 1, threads);
        }
        [encoder endEncoding];
        [command commit];
        tfmetal::wait_until_done(command);
        std::string error;
        if (tfmetal::cb_failed(command, error)) throw std::runtime_error(error);
    }
};

int process(void* handle, const float* audio, size_t samples, int rate, bool interactive,
            float* out, bool step, float* recurrent = nullptr) {
    @autoreleasepool {
        try {
            if (!handle) throw std::runtime_error("Missing Silero VAD handle");
            auto& engine = *static_cast<MetalEngine*>(handle);
            std::lock_guard<std::mutex> guard(engine.mutex);
            auto params = call_params(engine.models, rate, samples, audio, out, step,
                                      engine.previous_rate);
            if (recurrent) start_clip(params);
            if (!params.chunks) return 0;
            engine.previous_rate = 0;
            engine.run(audio, out, params, interactive);
            if (recurrent) engine.copy_recurrent(recurrent);
            engine.previous_rate = rate;
            return 0;
        } catch (const std::exception& e) {
            last_error = e.what();
            return -1;
        }
    }
}

} // namespace

extern "C" {

const char* tf_silero_vad_last_error() { return last_error.c_str(); }

void* tf_silero_vad_create(const char* path, const char* shader, int device) {
    @autoreleasepool {
        try {
            if (!path || !*path) throw std::runtime_error("Missing Silero VAD weight path");
            auto engine = std::make_unique<MetalEngine>();
            engine->init(path, shader, device);
            return engine.release();
        } catch (const std::exception& e) {
            last_error = e.what();
            return nullptr;
        }
    }
}

void tf_silero_vad_destroy(void* handle) {
    @autoreleasepool {
        delete static_cast<MetalEngine*>(handle);
    }
}

int tf_silero_vad_reset(void* handle) {
    try {
        if (!handle) throw std::runtime_error("Missing Silero VAD handle");
        auto& engine = *static_cast<MetalEngine*>(handle);
        std::lock_guard<std::mutex> guard(engine.mutex);
        engine.previous_rate = 0;
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}

int tf_silero_vad_step(void* handle, const float* audio, size_t samples,
                       int rate, int, float* out) {
    return process(handle, audio, samples, rate, false, out, true);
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

} // extern "C"
