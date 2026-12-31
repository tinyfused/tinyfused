// SPDX-License-Identifier: MIT
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "tf_metal_core.h"
namespace native_core = tfmetal;
#include "tf_zonos3_pipeline.h"
#include "tf_zonos3_api.h"

#include <cstring>
#include <memory>
#include <mutex>

namespace {
using namespace zonos3;
static thread_local std::string last_error;

Registry manifest(const std::string& path, size_t size) {
    NSData* blob = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(path + ".json").c_str()]];
    if (!blob) throw std::runtime_error("Unable to read the ZONOS3 manifest");
    id json = [NSJSONSerialization JSONObjectWithData:blob options:0 error:nil];
    if (![json isKindOfClass:[NSDictionary class]] || ![json[@"format"] isEqual:@"tfw_zonos3"] ||
        ![json[@"tensors"] isKindOfClass:[NSDictionary class]])
        throw std::runtime_error("Invalid ZONOS3 manifest");
    NSDictionary* entries = json[@"tensors"];
    Registry result;
    result.size = size;
    for (NSString* key in entries) {
        id entry = entries[key];
        if (![entry isKindOfClass:[NSDictionary class]] || ![entry[@"offset"] isKindOfClass:[NSNumber class]] ||
            ![entry[@"nbytes"] isKindOfClass:[NSNumber class]] || ![entry[@"dtype"] isKindOfClass:[NSString class]])
            throw std::runtime_error("Invalid tensor record in ZONOS3 manifest");
        result.add(key.UTF8String, [entry[@"offset"] unsignedLongLongValue], [entry[@"nbytes"] unsignedLongLongValue],
                   [entry[@"dtype"] UTF8String]);
    }
    return result;
}

class Engine {
public:
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    tfmetal::MappedWeights weights;
    id<MTLBuffer> lm_buffer = nil, codec_buffer = nil, work = nil;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> encoder = nil;
    std::vector<id<MTLCommandBuffer>> submitted;
    NSMutableDictionary<NSString*, id<MTLComputePipelineState>>* kernels = nil;
    std::unordered_map<uint64_t, MPSMatrixMultiplication*> gemms;
    std::unique_ptr<Backbone> lm;
    std::unique_ptr<Codec> codec;
    std::mutex mutex;
    int cursor = -1;
    int encoded = 0, decode_kernels = -1;

    ~Engine() {
        drain();
        m4.destroy();
        lm_buffer = codec_buffer = work = nil;
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    void initialize(const char* path, const char* shader, bool decoder_only) {
        if (!path || !*path) throw std::invalid_argument("ZONOS3 weights path is required");
        std::string source, error;
        auto file = tfmetal::resolve_shader_path(shader, "tf_zonos3.metal", "zonos3");
        if (!tfmetal::read_text_file(file, source, error)) throw std::runtime_error(error);
        if (!tfmetal::init_context(ctx, source, tfmetal::archive_cache_path("zonos3.metallib")) ||
            !tfmetal::mmap_weights(ctx, path, weights)) throw std::runtime_error(ctx.last_error);
        const auto registry = manifest(path, weights.raw_size);
        if (!decoder_only) {
            m4.init(ctx);
            lm = std::make_unique<Backbone>(registry);
        }
        codec = std::make_unique<Codec>(registry);
        kernels = [NSMutableDictionary dictionary];
        for (const auto* name : kernel_names) {
            NSString* label = [NSString stringWithFormat:@"zs_%s", name];
            id<MTLComputePipelineState> kernel = tfmetal::make_pipeline(ctx, label);
            if (!kernel) throw std::runtime_error(ctx.last_error);
            kernels[label] = kernel;
        }
        tfmetal::save_archive(ctx);
        if (lm) reset();
    }

    id<MTLBuffer> allocate(size_t size) {
        id<MTLBuffer> allocation = [ctx.device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!allocation) throw std::runtime_error("Unable to allocate ZONOS3 Metal workspace");
        return allocation;
    }

    void run(const char* name, const Params& params, unsigned x, unsigned y = 1, unsigned threads = 256) {
        command();
        ++encoded;
        if (!encoder) {
            encoder = [cb computeCommandEncoder];
            if (!encoder) throw std::runtime_error("Unable to create ZONOS3 compute encoder");
            [encoder setBuffer:weights.buf offset:0 atIndex:0];
            [encoder setBuffer:work offset:0 atIndex:1];
        }
        NSString* key = [NSString stringWithFormat:@"zs_%s", name];
        [encoder setComputePipelineState:kernels[key]];
        [encoder setBytes:&params length:sizeof(params) atIndex:2];
        [encoder dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }

    void command() {
        if (cb) return;
        cb = [ctx.queue commandBuffer];
        if (!cb) throw std::runtime_error("Unable to create ZONOS3 command buffer");
    }

    void end_encoding() {
        if (encoder) [encoder endEncoding];
        encoder = nil;
    }

    void boundary() {
        if (!cb) return;
        end_encoding();
        [cb commit];
        submitted.push_back(cb);
        cb = nil;
    }

    void finish() {
        end_encoding();
        if (cb) {
            id<MTLCommandBuffer> last = cb;
            cb = nil;
            [last commit];
            tfmetal::wait_until_done(last);
            if (tfmetal::cb_chain_failed(last, submitted, last_error)) throw std::runtime_error(last_error);
        } else if (!submitted.empty()) {
            id<MTLCommandBuffer> last = submitted.back();
            submitted.pop_back();
            tfmetal::wait_until_done(last);
            if (tfmetal::cb_chain_failed(last, submitted, last_error)) throw std::runtime_error(last_error);
        }
    }

    void drain() {
        end_encoding();
        cb = nil;
        if (!submitted.empty()) tfmetal::wait_until_done(submitted.back());
        submitted.clear();
    }

    void* at(uint32_t offset) { return static_cast<uint8_t*>([work contents]) + offset; }

    void require_lm() const {
        if (!lm) throw std::runtime_error("This ZONOS3 engine holds only the codec decoder");
    }

    void reset() {
        require_lm();
        drain();
        if (!lm_buffer) lm_buffer = allocate(lm->arena.size);
        work = lm_buffer;
        std::memset(at(0), 0, lm->arena.size);
        cursor = 0;
    }

    void forward(const int32_t* ids, int count, const float* speaker, int speaker_row, const int32_t* buckets,
                 int condition_row, const float* delta, float* logits, int32_t* routes) {
        require_lm();
        if (cursor < 0) throw std::runtime_error("Reset the ZONOS3 backbone after the failed call");
        validate_rows(ids, count, cursor, speaker, speaker_row, buckets, condition_row, delta, logits);
        work = lm_buffer;
        std::memcpy(at(lm->rows), ids, size_t(count) * (codebooks + 1) * sizeof(int32_t));
        if (speaker_row >= 0) std::memcpy(at(lm->speaker), speaker, 192 * sizeof(float));
        if (delta) std::memcpy(at(lm->deltas), delta, sources * width * sizeof(float));
        else std::memset(at(lm->deltas), 0, sources * width * sizeof(float));
        try {
            for (int i = 0; i < count; ++i) {
                int cond = condition_row >= 0 && i >= condition_row && i < condition_row + 3 ? i - condition_row : -1;
                backbone_row(*this, *lm, i, i == speaker_row ? -2 : cond, cond < 0 ? 0 : buckets[cond], i + 1 == count);
                if (i + 1 < count) boundary();
                // Bound the command buffers awaiting completion on very long prompts.
                if (submitted.size() >= 16) finish();
            }
            finish();
            cursor += count;
            std::memcpy(logits, at(lm->logits), codebooks * audio_vocab * sizeof(float));
            if (routes) std::memcpy(routes, at(lm->routes), 2 * (layers - 1) * sizeof(int32_t));
        } catch (...) {
            drain();
            cursor = -1;
            throw;
        }
    }

    void gemm(const Matrix& mat, uint32_t input, uint32_t output, int rows) {
        if (m4.ready && rows >= 4) {
            command();
            if (!encoder) encoder = [cb computeCommandEncoder];
            if (m4.encode(encoder, work, input, weights.buf, mat.data, nil, 0, false,
                          work, output, rows, mat.out, mat.in, tfmetal::M4_EPI_FLOAT)) {
                ++encoded;
                // Restore the codec bindings for the next dispatch in this encoder.
                [encoder setBuffer:weights.buf offset:0 atIndex:0];
                [encoder setBuffer:work offset:0 atIndex:1];
                return;
            }
        }
        multiply(mat, input, output, rows, MPSDataTypeFloat16);
    }

    void multiply(const Matrix& mat, uint32_t input, uint32_t output, int rows, MPSDataType activation) {
        end_encoding();
        command();
        ++encoded;
        uint64_t key = (uint64_t(rows) << 32) | (uint64_t(mat.in) << 16) | uint64_t(mat.out);
        auto found = gemms.find(key);
        if (found == gemms.end()) {
            if (gemms.size() >= 256) gemms.clear();
            MPSMatrixMultiplication* product = [[MPSMatrixMultiplication alloc]
                initWithDevice:ctx.device transposeLeft:NO transposeRight:YES resultRows:rows
                resultColumns:mat.out interiorColumns:mat.in alpha:1.0 beta:0.0];
            found = gemms.emplace(key, product).first;
        }
        auto matrix = [](id<MTLBuffer> buf, uint32_t offset, int m, int n, MPSDataType type, uint32_t size) {
            MPSMatrixDescriptor* descriptor = [MPSMatrixDescriptor matrixDescriptorWithRows:m columns:n
                rowBytes:uint32_t(n) * size dataType:type];
            return [[MPSMatrix alloc] initWithBuffer:buf offset:offset descriptor:descriptor];
        };
        MPSMatrix* a = matrix(work, input, rows, mat.in, activation, activation == MPSDataTypeFloat32 ? 4 : 2);
        MPSMatrix* b = matrix(weights.buf, mat.data, mat.out, mat.in, MPSDataTypeFloat16, 2);
        MPSMatrix* c = matrix(work, output, rows, mat.out, MPSDataTypeFloat32, 4);
        [found->second encodeToCommandBuffer:cb leftMatrix:a rightMatrix:b resultMatrix:c];
    }

    void render(const int32_t* codes, int frames, float* audio) {
        validate_codes(codes, frames, audio);
        DecodeWork scratch(frames);
        if (scratch.arena.size > [codec_buffer length]) codec_buffer = allocate(scratch.arena.size);
        work = codec_buffer;
        auto a = twiddles(736), b = twiddles(2208);
        std::memcpy(at(scratch.codes), codes, size_t(frames) * codebooks * sizeof(int32_t));
        std::memcpy(at(scratch.twiddle_short), a.data(), a.size() * sizeof(float));
        std::memcpy(at(scratch.twiddle_long), b.data(), b.size() * sizeof(float));
        encoded = 0;
        decode_kernels = -1;
        try {
            if (lm) decode(*this, *codec, scratch, frames);
            else decode(*this, *codec, scratch, frames, [&](const Matrix& weight, uint32_t in, uint32_t out, int rows) {
                multiply(weight, in, out, rows, MPSDataTypeFloat32);
            });
            finish();
            decode_kernels = encoded;
            std::memcpy(audio, at(scratch.audio), size_t(frames) * samples_per_frame * sizeof(float));
        } catch (...) {
            drain();
            throw;
        }
    }
};

template <class Call>
int guarded(void* handle, Call call) {
    @autoreleasepool {
        if (!handle) {
            last_error = "Missing ZONOS3 engine handle";
            return -1;
        }
        try {
            auto& engine = *static_cast<Engine*>(handle);
            std::lock_guard<std::mutex> lock(engine.mutex);
            call(engine);
            return 0;
        } catch (const std::exception& e) {
            last_error = e.what();
            return -1;
        }
    }
}
} // namespace

static void* create(const char* weights, const char* shader, bool decoder_only) {
    @autoreleasepool {
        try {
            auto engine = std::make_unique<Engine>();
            engine->initialize(weights, shader, decoder_only);
            return engine.release();
        } catch (const std::exception& e) {
            last_error = e.what();
            return nullptr;
        }
    }
}

extern "C" void* tf_zonos3_create(const char* weights, const char* shader, int) { return create(weights, shader, false); }
extern "C" void* tf_zonos3_decoder_create(const char* weights, const char* shader) { return create(weights, shader, true); }
extern "C" void tf_zonos3_destroy(void* engine) { @autoreleasepool { delete static_cast<Engine*>(engine); } }
extern "C" const char* tf_zonos3_last_error() { return last_error.c_str(); }
extern "C" int tf_zonos3_reset(void* handle) { return guarded(handle, [](Engine& e) { e.reset(); }); }
extern "C" int tf_zonos3_forward(void* handle, const int32_t* ids, int rows, const float* speaker,
                                 int speaker_row, const int32_t* buckets, int condition_row,
                                 const float* deltas, int, float* logits, int32_t* routes) {
    return guarded(handle, [&](Engine& e) { e.forward(ids, rows, speaker, speaker_row, buckets, condition_row, deltas, logits, routes); });
}
extern "C" int tf_zonos3_decode(void* handle, const int32_t* codes, int frames, float* audio) {
    return guarded(handle, [&](Engine& e) { e.render(codes, frames, audio); });
}
extern "C" int tf_zonos3_decode_kernels(void* handle) {
    int count = -1;
    guarded(handle, [&](Engine& e) { count = e.decode_kernels; });
    return count;
}
