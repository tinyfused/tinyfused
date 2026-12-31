// SPDX-License-Identifier: MIT
#import "tf_metal_core.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

thread_local std::string last_error;

void check(bool good, const std::string& message) {
    if (!good) throw std::runtime_error(message);
}

struct View {
    id<MTLBuffer> buffer = nil;
    size_t offset = 0;
    explicit operator bool() const { return buffer != nil; }
    View sub(size_t bytes) const { return {buffer, offset + bytes}; }
};

struct Manifest {
    NSDictionary* root = nil;
    std::unordered_map<std::string, size_t> offsets;

    void load(const std::string& path) {
        NSData* data = [NSData dataWithContentsOfFile:@(path.c_str())];
        check(data != nil, "Could not read TFW sidecar");
        id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        check([parsed isKindOfClass:[NSDictionary class]], "Invalid TFW sidecar");
        root = parsed;
        check([root[@"format"] isEqual:@"tfw_voxcpm2"], "Expected VoxCPM2 weights");
        NSDictionary* table = root[@"offsets"];
        check([table isKindOfClass:[NSDictionary class]], "Missing offsets");
        for (NSString* key in table) {
            NSNumber* n = table[key];
            double d = number(n);
            check(d >= 0 && d < double(UINT64_MAX) && std::floor(d) == d, "Invalid tensor offset");
            offsets.emplace(key.UTF8String, n.unsignedLongLongValue);
        }
    }

    static double number(id value) {
        check([value isKindOfClass:[NSNumber class]] &&
                  CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID(),
              "Expected numeric VoxCPM2 manifest field");
        return [value doubleValue];
    }

    id field(const char* section, const char* key) const {
        NSDictionary* cfg = root[@"config"];
        if (*section && [cfg isKindOfClass:[NSDictionary class]]) cfg = cfg[@(section)];
        check([cfg isKindOfClass:[NSDictionary class]], "Missing VoxCPM2 config section");
        return cfg[@(key)];
    }

    static int int_value(id value, int lo, int hi) {
        double n = number(value);
        check(n >= lo && n <= hi && n == std::floor(n), "Invalid integer manifest field");
        return int(n);
    }

    int integer(const char* section, const char* key, int lo, int hi) const {
        return int_value(field(section, key), lo, hi);
    }

    float real(const char* section, const char* key, float lo, float hi) const {
        double n = number(field(section, key));
        check(float(n) >= lo && float(n) <= hi, "Invalid float manifest field");
        return float(n);
    }

    std::vector<int> integers(const char* key, int lo, int hi, size_t max_count) const {
        NSArray* values = field("", key);
        check([values isKindOfClass:[NSArray class]] && values.count <= max_count,
              "Invalid array manifest field");
        std::vector<int> result;
        for (id value in values) result.push_back(int_value(value, lo, hi));
        return result;
    }

    int precision() const {
        NSArray* accepted = @[@"fp16", @"bf12", @"q8", @"q4"];
        NSUInteger index = [accepted indexOfObject:root[@"precision"] ?: [NSNull null]];
        check(index != NSNotFound, "Unsupported VoxCPM2 precision");
        return int(index);
    }

    int escape_count(const std::string& name, size_t count) const {
        NSDictionary* table = root[@"escapes"];
        check([table isKindOfClass:[NSDictionary class]], "Missing BF12 escape counts");
        return int_value(table[@(name.c_str())], 0, int(count));
    }
};

struct GemmKey {
    int m, n, k;
    bool operator==(const GemmKey& other) const { return m == other.m && n == other.n && k == other.k; }
};
struct GemmHash {
    size_t operator()(const GemmKey& key) const {
        return size_t(key.m) * 1315423911u ^ size_t(key.n) * 2654435761u ^ size_t(key.k);
    }
};

class Backend {
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    tfmetal::MappedWeights weights;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
    std::unordered_map<GemmKey, MPSMatrixMultiplication*, GemmHash> gemms;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> encoder = nil;
    std::vector<id<MTLCommandBuffer>> submitted;
    bool interactive = false;

    void end_encoder() {
        if (encoder) [encoder endEncoding];
        encoder = nil;
    }

    id<MTLCommandBuffer> command() {
        if (!cb) cb = [ctx.queue commandBuffer];
        check(cb != nil, "Failed to make Metal command buffer");
        return cb;
    }

    void submit() {
        end_encoder();
        if (!cb) return;
        if (interactive && !submitted.empty()) {
            id<MTLCommandBuffer> previous = submitted.back();
            tfmetal::wait_until_done(previous);
            submitted.pop_back();
            if (tfmetal::cb_failed(previous, ctx.last_error)) {
                throw std::runtime_error(ctx.last_error);
            }
        }
        [cb commit];
        submitted.push_back(cb);
        cb = nil;
    }

    static MPSMatrix* bind(View v, int rows, int columns, bool half) {
        MPSMatrixDescriptor* descriptor = [MPSMatrixDescriptor
            matrixDescriptorWithRows:static_cast<NSUInteger>(rows)
            columns:static_cast<NSUInteger>(columns) rowBytes:size_t(columns) * (half ? 2 : 4)
            dataType:half ? MPSDataTypeFloat16 : MPSDataTypeFloat32];
        return [[MPSMatrix alloc] initWithBuffer:v.buffer offset:v.offset descriptor:descriptor];
    }

public:
    Manifest manifest;
    std::mutex call_mutex;

    Backend(const char* shader, const char* tfw, bool paced, int device) : interactive(paced) {
        check(tfw && *tfw && device == 0, "Invalid VoxCPM2 Metal path or device");
        std::string path(tfw), src, err;
        manifest.load(path + ".json");
        auto msl = tfmetal::resolve_shader_path(shader, "tf_voxcpm2.metal", "voxcpm2");
        if (!tfmetal::read_text_file(msl, src, err)) throw std::runtime_error(err);
        try {
            if (!tfmetal::init_context(ctx, src, tfmetal::archive_cache_path("voxcpm2.metallib")))
                throw std::runtime_error(ctx.last_error);
            if (!tfmetal::mmap_weights(ctx, path, weights)) throw std::runtime_error(ctx.last_error);
            m4.init(ctx);
        } catch (...) {
            tfmetal::unmap_weights(weights);
            tfmetal::destroy_context(ctx);
            throw;
        }
    }

    ~Backend() {
        discard();
        m4.destroy();
        tfmetal::save_archive(ctx);
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    bool disable_bf12() const {
        const char* flag = std::getenv("TF_METAL_DISABLE_BF12");
        return flag && std::strcmp(flag, "1") == 0;
    }

    View allocate(size_t bytes) {
        id<MTLBuffer> result = [ctx.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        check(result != nil, "Could not allocate VoxCPM2 Metal buffer");
        return {result, 0};
    }

    View weight(const std::string& name, size_t size) const {
        std::string missing;
        auto off = tfmetal::tfw_require(manifest.offsets, name, missing);
        check(missing.empty(), "Missing tensor " + name);
        check(off % 256 == 0 && tfmetal::tfw_range_ok(weights, off, size), "Invalid tensor span " + name);
        return {weights.buf, off};
    }

    template<class P>
    void gpu(const char* kernel, int threads, std::initializer_list<View> buffers,
             const P& p, int block = 128) {
        auto& pipeline = pipelines[kernel];
        if (!pipeline) pipeline = tfmetal::make_pipeline(ctx, @(kernel));
        check(pipeline != nil, ctx.last_error);
        if (!encoder) encoder = [command() computeCommandEncoder];
        check(encoder != nil, "Failed to make Metal compute encoder");
        [encoder setComputePipelineState:pipeline];
        NSUInteger i = 0;
        for (View v : buffers) {
            [encoder setBuffer:v ? v.buffer : weights.buf offset:v.offset atIndex:i++];
        }
        [encoder setBytes:&p length:sizeof(P) atIndex:i];
        [encoder dispatchThreadgroups:MTLSizeMake((threads + block - 1) / block, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(block, 1, 1)];
    }

    void gemm(View a, View b, View c, int m, int n, int k) {
        if (m4.ready && m >= 4) {
            if (!encoder) encoder = [command() computeCommandEncoder];
            if (m4.encode(encoder, a.buffer, a.offset, b.buffer, b.offset, nil, 0, false,
                          c.buffer, c.offset, m, n, k, tfmetal::M4_EPI_FLOAT)) return;
        }
        end_encoder();
        auto& mm = gemms[{m, n, k}];
        if (!mm) {
            mm = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
                 transposeLeft:NO transposeRight:YES resultRows:m resultColumns:n interiorColumns:k
                 alpha:1.0 beta:0.0];
        }
        check(mm != nil, "Failed to make Metal matrix multiplication");
        [mm encodeToCommandBuffer:command() leftMatrix:bind(a, m, k, true)
            rightMatrix:bind(b, n, k, true) resultMatrix:bind(c, m, n, false)];
    }

    void write(const void* src, View dst, size_t bytes) {
        end_encoder();
        id<MTLBuffer> staging = [ctx.device newBufferWithBytes:src length:bytes options:MTLResourceStorageModeShared];
        check(staging != nil, "Could not allocate Metal staging buffer");
        id<MTLBlitCommandEncoder> blit = [command() blitCommandEncoder];
        check(blit != nil, "Failed to make Metal blit encoder");
        [blit copyFromBuffer:staging sourceOffset:0 toBuffer:dst.buffer destinationOffset:dst.offset size:bytes];
        [blit endEncoding];
    }

    void read(View src, void* dst, size_t bytes) {
        std::memcpy(dst, static_cast<const char*>(src.buffer.contents) + src.offset, bytes);
    }

    void pace() { if (interactive) submit(); }

    void finish() {
        submit();
        if (submitted.empty()) return;
        id<MTLCommandBuffer> last = submitted.back();
        submitted.pop_back();
        tfmetal::wait_until_done(last);
        if (submitted.empty()) {
            if (tfmetal::cb_failed(last, ctx.last_error)) throw std::runtime_error(ctx.last_error);
        } else if (tfmetal::cb_chain_failed(last, submitted, ctx.last_error)) {
            throw std::runtime_error(ctx.last_error);
        }
    }

    void discard() noexcept {
        end_encoder();
        cb = nil;
        if (!submitted.empty()) tfmetal::wait_until_done(submitted.back());
        submitted.clear();
    }

    template<class F>
    void run_step(bool, unsigned, F&& f) { f(); }
};

#include "tf_voxcpm2_pipeline.h"

template<class F>
int invoke(void* h, F&& function) {
    if (!h) { last_error = "Invalid VoxCPM2 handle"; return -1; }
    @autoreleasepool {
        auto& engine = *static_cast<Engine*>(h);
        std::lock_guard<std::mutex> lock(engine.call_mutex);
        try {
            function(engine);
            return 0;
        } catch (const std::exception& e) {
            engine.discard();
            last_error = e.what();
            return -1;
        }
    }
}

}  // namespace

extern "C" const char* tf_voxcpm2_last_error() { return last_error.c_str(); }

extern "C" void* tf_voxcpm2_create(const char* shader, const char* tfw, int limit, int interactive, int device) {
    @autoreleasepool {
        try {
            return new Engine(shader, tfw, limit, interactive != 0, device);
        } catch (const std::exception& e) {
            last_error = e.what();
            return nullptr;
        }
    }
}

extern "C" void tf_voxcpm2_destroy(void* h) {
    @autoreleasepool { delete static_cast<Engine*>(h); }
}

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
