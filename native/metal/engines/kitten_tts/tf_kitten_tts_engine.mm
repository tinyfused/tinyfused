// SPDX-License-Identifier: MIT
#import "tf_metal_core.h"
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include "engines/tf_kitten_tts_kernels.h"
#include "engines/tf_kitten_tts_program.h"
#include "tf_kitten_tts_fused.h"

#include <cstring>
#include <memory>
#include <mutex>

namespace {
using namespace tfkitten;

static thread_local std::string last_error;

struct Slice {
    id<MTLBuffer> buffer;
    size_t offset;
};

// One operation of the system on the rows of an FP32 matrix. PyTorch runs its cumulative sum and its Fourier transform
// on MPS with the same operations. Their order of additions is not documented and depends on the length, so a kernel of
// ours would round differently.
class SystemStep {
public:
    using Build = MPSGraphTensor* (*)(MPSGraph*, MPSGraphTensor*);

    SystemStep(int inputs, int outputs, Build build) : inputs_(inputs), outputs_(outputs), build_(build) {}

    // Replaces the packed rows at `values`, `inputs` values each, by `outputs` values each.
    // Returns the command buffer to continue with.
    id<MTLCommandBuffer> encode(id<MTLCommandBuffer> command, Slice values, int rows) {
        const size_t given = size_t(rows) * inputs_ * sizeof(float), made = size_t(rows) * outputs_ * sizeof(float);
        id<MTLDevice> device = command.device;
        if (input_.length < given) {
            id<MTLBuffer> input = [device newBufferWithLength:given options:MTLResourceStorageModePrivate];
            id<MTLBuffer> output = [device newBufferWithLength:made options:MTLResourceStorageModePrivate];
            if (!input || !output) throw std::runtime_error("No memory for a KittenTTS system operation");
            input_ = input;
            output_ = output;
        }
        if (!graph_) {
            graph_ = [MPSGraph new];
            source_ = [graph_ placeholderWithShape:@[@-1, @(inputs_)] dataType:MPSDataTypeFloat32 name:nil];
            result_ = build_(graph_, source_);
        }
        if (!result_) throw std::runtime_error("Cannot prepare a KittenTTS system operation");
        copy(command, values, {input_, 0}, given);
        auto* from = [[MPSGraphTensorData alloc] initWithMTLBuffer:input_ shape:@[@(rows), @(inputs_)]
                                                          dataType:MPSDataTypeFloat32];
        auto* to = [[MPSGraphTensorData alloc] initWithMTLBuffer:output_ shape:@[@(rows), @(outputs_)]
                                                        dataType:MPSDataTypeFloat32];
        auto* wrapped = [MPSCommandBuffer commandBufferWithCommandBuffer:command];
        [graph_ encodeToCommandBuffer:wrapped feeds:@{source_: from} targetOperations:nil
                    resultsDictionary:@{result_: to} executionDescriptor:nil];
        command = wrapped.commandBuffer;  // the graph may have committed the first one
        copy(command, {output_, 0}, values, made);
        return command;
    }

private:
    int inputs_, outputs_;
    Build build_;
    id<MTLBuffer> input_ = nil, output_ = nil;
    MPSGraph* graph_ = nil;
    MPSGraphTensor *source_ = nil, *result_ = nil;

    static void copy(id<MTLCommandBuffer> command, Slice from, Slice to, size_t bytes) {
        id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
        if (!blit) throw std::runtime_error("Cannot allocate KittenTTS copy encoder");
        [blit copyFromBuffer:from.buffer sourceOffset:from.offset toBuffer:to.buffer destinationOffset:to.offset size:bytes];
        [blit endEncoding];
    }
};

// Sums the phases of nine harmonics over the rows.
MPSGraphTensor* running_sum(MPSGraph* graph, MPSGraphTensor* turns) {
    return [graph cumulativeSumWithTensor:turns axis:0 name:nil];
}

// Magnitudes and angles of the 11 frequencies of windowed frames of 20 samples.
MPSGraphTensor* transform(MPSGraph* graph, MPSGraphTensor* frames) {
    if (@available(macOS 14.0, *)) {
        MPSGraphFFTDescriptor* options = [MPSGraphFFTDescriptor descriptor];
        MPSGraphTensor* spectrum = [graph realToHermiteanFFTWithTensor:frames axes:@[@1] descriptor:options name:nil];
        MPSGraphTensor* re = [graph realPartOfTensor:spectrum name:nil];
        MPSGraphTensor* im = [graph imaginaryPartOfTensor:spectrum name:nil];
        MPSGraphTensor* power = [graph additionWithPrimaryTensor:[graph squareWithTensor:re name:nil]
                                                 secondaryTensor:[graph squareWithTensor:im name:nil] name:nil];
        return [graph concatTensor:[graph squareRootWithTensor:power name:nil]
                        withTensor:[graph atan2WithPrimaryTensor:im secondaryTensor:re name:nil] dimension:1 name:nil];
    }
    return nil;
}

class Engine {
public:
    std::mutex mutex;
    double max_command_ms = 0;

    explicit Engine(const char* path) {
        try {
            initialize(path);
        } catch (...) {
            close();
            throw;
        }
    }

    ~Engine() { close(); }

    void synthesize(const int32_t* ids, int tokens, const float* style, float speed, uint32_t seed,
                    const float** out, int32_t* size, int32_t* durations) {
        validate_input(geometry_, ids, tokens, style, speed);
        if (!out || !size || !durations) throw std::invalid_argument("Missing KittenTTS output buffer");
        max_command_ms = 0;
        auto* host_input = static_cast<uint8_t*>(input_.contents);
        std::memcpy(host_input, ids, tokens * sizeof(int32_t));
        std::memcpy(host_input + style_offset, style, 2 * style_width * sizeof(float));
        std::memcpy(host_input + speed_offset, &speed, sizeof(speed));
        std::memcpy(host_input + seed_offset, &seed, sizeof(seed));
        if (tokens != tokens_) {
            auto next = encode(weights_, geometry_, tokens, true);
            reserve(encoder_, next.program.bytes + slack);
            encoding_ = std::move(next);
            tokens_ = tokens;
            frames_ = 0;
        }
        run(encoding_.program, encoder_);
        const auto* duration = reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(encoder_.contents) + encoding_.duration);
        const int frames = align(duration, tokens, reinterpret_cast<int32_t*>(host_input + alignment_offset));
        render(frames, nullptr, out, size);
        std::memcpy(durations, duration, tokens * sizeof(int32_t));
    }

    void decode_features(const Features& features, int frames, const float* style, const float** out, int32_t* size) {
        validate_features(features, frames, style);
        if (!out || !size) throw std::invalid_argument("Missing KittenTTS output buffer");
        max_command_ms = 0;
        std::memcpy(static_cast<uint8_t*>(input_.contents) + style_offset, style, style_width * sizeof(float));
        render(frames, &features, out, size);
    }

private:
    // Decodes `features`, or without them the current encoding.
    void render(int frames, const Features* features, const float** out, int32_t* size) {
        if (frames != frames_ || external_ != bool(features)) {
            auto next = decode(weights_, geometry_, tokens_, frames, features ? nullptr : &encoding_, true);
            reserve(decoder_, next.program.bytes + slack);
            decoding_ = std::move(next);
            frames_ = frames;
            external_ = bool(features);
        }
        auto* scratch = static_cast<uint8_t*>(decoder_.contents);
        if (features) {
            decoding_.place(*features, geometry_, frames, [&](size_t offset, const float* data, size_t count) {
                std::memcpy(scratch + offset, data, count * sizeof(float));
            });
        }
        run(decoding_.program, decoder_);
        *out = reinterpret_cast<const float*>(scratch + decoding_.waveform);
        *size = frames * samples_per_frame;
    }

    tfmetal::Context context_;
    tfmetal::MappedWeights mapped_;
    Weights weights_;
    Geometry geometry_{};
    std::array<id<MTLComputePipelineState>, static_cast<size_t>(Op::heads) + 1> pipelines_{};
    id<MTLComputePipelineState> recurrence_ = nil;
    SystemStep running_sum_{9, 9, running_sum}, transform_{20, 22, transform};
    id<MTLBuffer> input_ = nil, encoder_ = nil, decoder_ = nil, lstm_state_ = nil;
    // kitten_conv may read a tile of its widest input past the last row: 5 taps of 512 channels in Mini.
    static constexpr size_t slack = size_t(tile_rows) * 5 * 512 * sizeof(float);
    int tokens_ = 0, frames_ = 0;
    bool external_ = false;
    Encoding encoding_{};
    Decoding decoding_{};

    void initialize(const char* path) {
        // The system's Fourier transform; torch.stft on MPS has the same limit.
        if (@available(macOS 14.0, *)) {} else throw std::runtime_error("KittenTTS on Metal needs macOS 14");
        if (!path || !*path) throw std::invalid_argument("Missing KittenTTS weights path");
        if (!tfmetal::init_context(context_, (std::string(kernels) + fused_kernels).c_str(), tfmetal::archive_cache_path("kitten_tts.metallibarchive")))
            throw std::runtime_error(context_.last_error);
        if (!tfmetal::mmap_weights(context_, path, mapped_)) throw std::runtime_error(context_.last_error);
        const std::string manifest = std::string(path) + ".json";
        NSString* manifest_path = [NSString stringWithUTF8String:manifest.c_str()];
        NSData* data = [NSData dataWithContentsOfFile:manifest_path];
        if (!data) throw std::runtime_error("Cannot read KittenTTS manifest");
        id document = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![document isKindOfClass:[NSDictionary class]] || ![document[@"format"] isEqual:@"tfw_kitten_tts"])
            throw std::runtime_error("Wrong KittenTTS manifest format");
        NSDictionary* tensors = document[@"tensors"];
        if (![tensors isKindOfClass:[NSDictionary class]]) throw std::runtime_error("Missing KittenTTS tensor table");
        std::unordered_map<std::string, size_t> offsets;
        for (NSString* key in tensors) {
            NSDictionary* entry = tensors[key];
            if (![entry isKindOfClass:[NSDictionary class]]) throw std::runtime_error("Invalid KittenTTS tensor entry");
            const size_t offset = [entry[@"offset"] unsignedLongLongValue];
            const size_t bytes = [entry[@"nbytes"] unsignedLongLongValue];
            if (offset % 256 || !bytes || !tfmetal::tfw_range_ok(mapped_, offset, bytes))
                throw std::runtime_error("Invalid KittenTTS tensor range");
            weights_.emplace(key.UTF8String, Weight{offset, bytes});
            offsets.emplace(key.UTF8String, offset);
        }
        std::string missing;
        const auto offset = tfmetal::tfw_require(offsets, "geometry", missing);
        require(weights_, "geometry", sizeof(geometry_));
        std::memcpy(&geometry_, static_cast<const uint8_t*>(mapped_.ptr) + offset, sizeof(geometry_));
        geometry_.validate();
        const auto initial = encode(weights_, geometry_, 1, true);
        (void)decode(weights_, geometry_, 1, 1, &initial, true);
        for (size_t i = 1; i < pipelines_.size(); ++i) {
            NSString* name = [NSString stringWithUTF8String:kernel_name(static_cast<Op>(i))];
            pipelines_[i] = tfmetal::make_pipeline(context_, name);
            if (!pipelines_[i]) throw std::runtime_error(context_.last_error);
        }
        // Keep as many recurrent weights in registers as this GPU has room for.
        const int units = geometry_.hidden / 2;
        for (int kept : {units / 4, units / 8, 4}) {
            NSString* name = [NSString stringWithFormat:@"kitten_lstm_%d_%d", units, kept];
            id<MTLComputePipelineState> pipeline = tfmetal::make_pipeline(context_, name);
            if (pipeline.maxTotalThreadsPerThreadgroup < size_t(4 * units) || pipeline.threadExecutionWidth != 32) continue;
            recurrence_ = pipeline;
            break;
        }
        context_.last_error.clear();
        tfmetal::save_archive(context_);
        reserve(input_, input_bytes);
        reserve(lstm_state_, 4 * (geometry_.hidden / 2) * sizeof(float));
    }

    void close() {
        tfmetal::unmap_weights(mapped_);
        tfmetal::destroy_context(context_);
    }

    void reserve(id<MTLBuffer> __strong& buffer, size_t bytes) {
        if (buffer.length >= bytes) return;
        id<MTLBuffer> replacement = [context_.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!replacement) throw std::runtime_error("Cannot allocate KittenTTS Metal workspace");
        buffer = replacement;
    }

    Slice slice(const Program& plan, Index index, id<MTLBuffer> scratch) const {
        if (index == none) return {input_, 0};
        const auto& v = plan.values[index];
        switch (v.space) {
        case Space::weight: return {mapped_.buf, v.offset};
        case Space::input: return {input_, v.offset};
        case Space::encoder: return {encoder_, v.offset};
        case Space::scratch: return {scratch, v.offset};
        }
        throw std::runtime_error("Invalid KittenTTS buffer space");
    }

    void encode_kernel(id<MTLComputeCommandEncoder> encoder, const Program& plan, const Call& call,
                       const Params& params, id<MTLBuffer> scratch) {
        const bool lstm = call.op == Op::lstm;
        [encoder setComputePipelineState:lstm && recurrence_ ? recurrence_ : pipelines_[static_cast<size_t>(call.op)]];
        for (size_t i = 0; i < call.inputs.size(); ++i) {
            const Slice input = lstm && i == 2 ? Slice{lstm_state_, 0} : slice(plan, call.inputs[i], scratch);
            [encoder setBuffer:input.buffer offset:input.offset atIndex:i];
        }
        const Slice output = slice(plan, call.output, scratch);
        [encoder setBuffer:output.buffer offset:output.offset atIndex:call.inputs.size()];
        [encoder setBytes:&params length:sizeof(params) atIndex:call.inputs.size() + 1];
        const int width = lstm && recurrence_ ? 4 * params.cols
                          : call.op == Op::stats || call.op == Op::conv ? 32
                          : call.op == Op::heads ? 256 : threads;
        [encoder dispatchThreadgroups:MTLSizeMake(call.groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    }

    void run(const Program& plan, id<MTLBuffer> scratch) {
        // Bound the work in each submission so that other clients of the GPU get their turn.
        // Submitting early also lets the GPU start before the program is fully encoded.
        constexpr size_t budget = 4000000000;
        std::vector<id<MTLCommandBuffer>> earlier;
        id<MTLCommandBuffer> command = nil;
        id<MTLComputeCommandEncoder> encoder = nil;
        size_t pending = 0;
        auto close_encoder = [&] {
            [encoder endEncoding];
            encoder = nil;
        };
        auto prepare = [&](size_t work) {
            if (command && pending + work > budget) {
                close_encoder();
                [command commit];
                earlier.push_back(command);
                command = nil;
            }
            if (!command) {
                command = [context_.queue commandBuffer];
                if (!command) throw std::runtime_error("Cannot allocate KittenTTS command buffer");
                pending = 0;
            }
            pending += work;
        };
        auto kernel = [&](const Call& call, const Params& params, size_t work) {
            prepare(work);
            if (!encoder) encoder = [command computeCommandEncoder];
            if (!encoder) throw std::runtime_error("Cannot allocate KittenTTS compute encoder");
            encode_kernel(encoder, plan, call, params, scratch);
        };
        try {
            for (const Call& call : plan.calls) {
                if (call.op == Op::lstm) {
                    Params params = call.params;
                    // A serial step takes as long as this much parallel work.
                    const size_t step = size_t(recurrence_ ? 320 : 1600) * params.cols * params.cols;
                    const int steps_per_dispatch = std::max(1, int(budget / step));
                    for (int start = 0; start < params.rows; start += steps_per_dispatch) {
                        params.a = start;
                        params.b = std::min(steps_per_dispatch, params.rows - start);
                        kernel(call, params, step * params.b);
                    }
                } else if (call.op == Op::conv) {
                    Call slice = call;
                    const int across = (call.params.a + tile_cols - 1) / tile_cols, down = call.groups / across;
                    const size_t work = size_t(2) * tile_rows * call.params.cols * call.params.a * call.params.b;
                    const int most = std::max(1, int(budget / work));
                    for (int start = 0; start < down; start += most) {
                        slice.params.op = start; // the first row of tiles
                        slice.groups = std::min(most, down - start) * across;
                        kernel(slice, slice.params, work * (slice.groups / across));
                    }
                } else {
                    const auto& p = call.params;
                    kernel(call, p, size_t(call.groups) * threads * (call.op == Op::dot ? 2 * p.cols : 8));
                }
                SystemStep* step = call.op == Op::phase ? &running_sum_ : call.op == Op::stft ? &transform_ : nullptr;
                if (step) {
                    close_encoder();
                    id<MTLCommandBuffer> next =
                        step->encode(command, slice(plan, call.output, scratch), plan.values[call.output].rows);
                    if (next != command) earlier.push_back(command);
                    command = next;
                }
            }
        } catch (...) {
            close_encoder();
            if (!earlier.empty()) tfmetal::wait_until_done(earlier.back());
            throw;
        }
        close_encoder();
        [command commit];
        tfmetal::wait_until_done(command);
        auto track = [&](id<MTLCommandBuffer> completed) {
            max_command_ms = std::max(max_command_ms, (completed.GPUEndTime - completed.GPUStartTime) * 1000.0);
        };
        for (const auto& completed : earlier) track(completed);
        track(command);
        std::string error;
        const bool failed = earlier.empty() ? tfmetal::cb_failed(command, error) : tfmetal::cb_chain_failed(command, earlier, error);
        if (failed) throw std::runtime_error(error);
    }
};
} // namespace

extern "C" {

const char* tf_kitten_tts_last_error() { return last_error.c_str(); }

void* tf_kitten_tts_create(const char* path, int32_t device) {
    @autoreleasepool {
        try {
            last_error.clear();
            if (device != 0) throw std::invalid_argument("KittenTTS Metal uses the system default device");
            return new Engine(path);
        } catch (const std::exception& error) {
            last_error = error.what();
            return nullptr;
        }
    }
}

void tf_kitten_tts_destroy(void* engine) {
    @autoreleasepool { delete static_cast<Engine*>(engine); }
}

int tf_kitten_tts_synthesize(void* handle, const int32_t* ids, int32_t count, const float* style,
                             float speed, uint32_t seed, int32_t, const float** out, int32_t* size,
                             int32_t* durations) {
    @autoreleasepool {
        try {
            last_error.clear();
            if (!handle) throw std::invalid_argument("Missing KittenTTS Metal handle");
            auto& engine = *static_cast<Engine*>(handle);
            std::lock_guard<std::mutex> guard(engine.mutex);
            engine.synthesize(ids, count, style, speed, seed, out, size, durations);
            return 0;
        } catch (const std::exception& error) {
            last_error = error.what();
            return -1;
        }
    }
}

int tf_kitten_tts_decode(void* handle, const float* text, const float* pitch, const float* energy, int32_t frames,
                         const float* style, int32_t, const float** out, int32_t* size, const float* harmonics) {
    @autoreleasepool {
        try {
            last_error.clear();
            if (!handle) throw std::invalid_argument("Missing KittenTTS Metal handle");
            auto& engine = *static_cast<Engine*>(handle);
            std::lock_guard<std::mutex> guard(engine.mutex);
            engine.decode_features({text, pitch, energy, harmonics}, frames, style, out, size);
            return 0;
        } catch (const std::exception& error) {
            last_error = error.what();
            return -1;
        }
    }
}

double tf_kitten_tts_max_command_ms(void* handle) {
    if (!handle) return 0.0;
    auto& engine = *static_cast<Engine*>(handle);
    std::lock_guard<std::mutex> guard(engine.mutex);
    return engine.max_command_ms;
}

} // extern "C"
