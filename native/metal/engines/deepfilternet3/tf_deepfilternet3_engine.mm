// SPDX-License-Identifier: MIT OR Apache-2.0
#import "tf_metal_core.h"
#include "engines/tf_deepfilternet3_forward.h"

#include <cstring>
#include <memory>
#include <mutex>

namespace {

using namespace deepfilternet3;
thread_local std::string last_error;

bool number(id value) {
    return [value isKindOfClass:NSNumber.class] &&
           CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID();
}

size_t unsigned_value(id value, const std::string& field) {
    require(number(value) && !CFNumberIsFloatType((__bridge CFNumberRef)value) &&
            [value compare:@0] != NSOrderedAscending, "Invalid DeepFilterNet3 " + field);
    return [value unsignedLongLongValue];
}

class MetalEngine {
public:
    ~MetalEngine() {
        m4.destroy();
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        require(device == 0, "Metal DeepFilterNet3 uses the system default GPU");
        const auto source = tfmetal::resolve_shader_path(shader, "tf_deepfilternet3.metal", "deepfilternet3");
        require(!source.empty(), "Unable to resolve tf_deepfilternet3.metal");
        std::string msl, error;
        if (!tfmetal::read_text_file(source, msl, error)) throw std::runtime_error(error);
        if (!tfmetal::init_context(ctx, msl, tfmetal::archive_cache_path("deepfilternet3.metallib")))
            throw std::runtime_error(ctx.last_error);
        if (!tfmetal::mmap_weights(ctx, path, weights)) throw std::runtime_error(ctx.last_error);
        read_manifest(path);
        Builder(config, tensors, 1, false).build();

        for (size_t i = 0; i < pipes.size(); ++i) {
            pipes[i] = tfmetal::make_pipeline(ctx, [NSString stringWithUTF8String:kernel_names[i]]);
            if (!pipes[i]) throw std::runtime_error(ctx.last_error);
        }
        parallel_gru = tfmetal::make_pipeline(ctx, @"df3_gru_parallel");
        pack_gru = tfmetal::make_pipeline(ctx, @"df3_pack_recurrence");
        persistent_gru = tfmetal::make_pipeline(ctx, @"df3_gru_256");
        if (persistent_gru.maxTotalThreadsPerThreadgroup < 512 || persistent_gru.threadExecutionWidth != 32)
            persistent_gru = nil;
        group_gemm = tfmetal::make_pipeline(ctx, @"df3_group_gemm");
        group_conv = tfmetal::make_pipeline(ctx, @"df3_group_conv");
        if (!group_gemm || !group_conv) throw std::runtime_error(ctx.last_error);
        const auto data = make_tables(config);
        tables = [ctx.device newBufferWithBytes:data.data() length:data.size() * sizeof(float)
                                       options:MTLResourceStorageModeShared];
        require(tables != nil, "Could not allocate DeepFilterNet3 spectral tables");
        m4.init(ctx);
        tfmetal::save_archive(ctx);
    }

    void run(const float* pcm, int count, float* enhanced, bool interactive) {
        std::lock_guard<std::mutex> guard(mutex);
        if (count != plan_count || interactive != plan_interactive) {
            const auto schedule = persistent_gru && pack_gru ? GruSchedule::ParallelDecoders : GruSchedule::Sliced;
            plan = Builder(config, tensors, count, interactive, false, true, schedule).build();
            plan_count = count;
            plan_interactive = interactive;
        }

        const size_t bytes = size_t(count) * sizeof(float);
        allocate(input, bytes, MTLResourceStorageModeShared);
        allocate(output, bytes, MTLResourceStorageModeShared);
        allocate(scratch, plan.scratch, MTLResourceStorageModePrivate);
        std::memcpy([input contents], pcm, bytes);

        Pacer pacer;
        id<MTLCommandBuffer> command = nil;
        id<MTLComputeCommandEncoder> encoder = nil;
        auto finish = [&] {
            [encoder endEncoding];
            [command commit];
            tfmetal::wait_until_done(command);
            std::string error;
            const bool failed = tfmetal::cb_failed(command, error);
            command = nil;
            encoder = nil;
            if (failed) throw std::runtime_error(error);
        };
        try {
            for (size_t i = 0; i < plan.ops.size(); ++i) {
                if (!encoder) {
                    command = [ctx.queue commandBuffer];
                    encoder = [command computeCommandEncoder];
                    require(encoder != nil, "Could not create DeepFilterNet3 Metal encoder");
                }
                encode(encoder, plan.ops[i]);
                if (interactive && i + 1 < plan.ops.size() && pacer.full(plan.ops[i].cost)) {
                    finish();
                    pacer.yield();
                }
            }
        } catch (...) {
            if (encoder) [encoder endEncoding];
            throw;
        }
        finish();
        m4.save_archive();
        std::memcpy(enhanced, [output contents], bytes);
    }

private:
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    tfmetal::MappedWeights weights;
    std::mutex mutex;
    Config config{};
    Tensors tensors;
    Plan plan;
    int plan_count = 0;
    bool plan_interactive = false;
    std::array<id<MTLComputePipelineState>, size_t(Kernel::Count)> pipes{};
    id<MTLComputePipelineState> parallel_gru = nil;
    id<MTLComputePipelineState> pack_gru = nil, persistent_gru = nil;
    id<MTLComputePipelineState> group_gemm = nil, group_conv = nil;
    id<MTLBuffer> recurrence = nil;
    id<MTLBuffer> tables = nil, input = nil, output = nil, scratch = nil;

    void read_manifest(const char* path) {
        const std::string sidecar = std::string(path) + ".json";
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:sidecar.c_str()]];
        require(data != nil, "Unable to read DeepFilterNet3 manifest");
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        require([root isKindOfClass:NSDictionary.class], "Invalid DeepFilterNet3 manifest");
        NSDictionary* json = root;
        require([json[@"format"] isEqual:@"tfw_deepfilternet3"] &&
                unsigned_value(json[@"version"], "manifest version") == 1 &&
                unsigned_value(json[@"total_bytes"], "total_bytes") == weights.raw_size,
                "Invalid DeepFilterNet3 manifest format, version or total_bytes");
        NSDictionary* cfg = json[@"config"];
        NSDictionary* entries = json[@"tensors"];
        NSArray* bands = json[@"erb_widths"];
        require([cfg isKindOfClass:NSDictionary.class] && [entries isKindOfClass:NSDictionary.class] &&
                [bands isKindOfClass:NSArray.class] && [bands count] <= max_fft / 2 + 1,
                "Invalid DeepFilterNet3 configuration, tensors or ERB widths");
        require(cfg[@"lsnr_dropout"] == nil || [cfg[@"lsnr_dropout"] isEqual:@NO],
                "Unsupported DeepFilterNet3 LSNR dropout");
        std::vector<int> widths;
        for (id value in bands) {
            size_t width = unsigned_value(value, "ERB width");
            require(width > 0 && width <= max_fft / 2 + 1, "Invalid DeepFilterNet3 ERB width");
            widths.push_back(int(width));
        }
        config = read_config([&](const char* name, int fallback, int low, int high) {
            id value = cfg[[NSString stringWithUTF8String:name]];
            size_t v = value ? unsigned_value(value, name) : size_t(fallback);
            require(v >= size_t(low) && v <= size_t(high), std::string("Invalid DeepFilterNet3 ") + name);
            return int(v);
        }, [&](const char* name, float fallback, float low, float high) {
            id value = cfg[[NSString stringWithUTF8String:name]];
            require(!value || number(value), std::string("Invalid DeepFilterNet3 ") + name);
            const double v = value ? [value doubleValue] : fallback;
            require(v >= low && v <= high, std::string("Invalid DeepFilterNet3 ") + name);
            return float(v);
        }, std::move(widths));

        NSDictionary* offsets = json[@"offsets"];
        require(!offsets || ([offsets isKindOfClass:NSDictionary.class] && [offsets count] == [entries count]),
                "Invalid DeepFilterNet3 offset table");
        for (NSString* key in entries) {
            const std::string name([key UTF8String]);
            NSDictionary* entry = entries[key];
            require([entry isKindOfClass:NSDictionary.class], "Invalid DeepFilterNet3 tensor " + name);
            NSString* dtype = entry[@"dtype"];
            NSArray* shape = entry[@"shape"];
            require([dtype isKindOfClass:NSString.class] && [shape isKindOfClass:NSArray.class] &&
                    [shape count] <= 4, "Invalid DeepFilterNet3 descriptor for " + name);
            Tensor t{unsigned_value(entry[@"offset"], name), unsigned_value(entry[@"nbytes"], name),
                     {}, [dtype UTF8String]};
            for (id dim in shape) {
                size_t n = unsigned_value(dim, name);
                require(n <= size_t(std::numeric_limits<int>::max()), "Invalid DeepFilterNet3 shape for " + name);
                t.shape.push_back(int(n));
            }
            require(!offsets || unsigned_value(offsets[key], name) == t.offset,
                    "Inconsistent DeepFilterNet3 offset for " + name);
            require(tensors.emplace(name, std::move(t)).second, "Duplicate DeepFilterNet3 tensor " + name);
        }
        validate_spans(tensors, [&](size_t offset, size_t bytes) {
            return tfmetal::tfw_range_ok(weights, offset, bytes);
        });
    }

    void allocate(id<MTLBuffer> __strong& target, size_t bytes, MTLResourceOptions options) {
        if (bytes <= [target length]) return;
        id<MTLBuffer> fresh = [ctx.device newBufferWithLength:bytes options:options];
        require(fresh != nil, "Could not allocate DeepFilterNet3 Metal scratch space");
        target = fresh;
    }

    id<MTLBuffer> buffer(Ref ref) const {
        switch (ref.slot) {
            case Weights: return weights.buf;
            case Tables: return tables;
            case Input: return input;
            case Output: return output;
            default: return scratch;
        }
    }

    // Packs the recurrent weights before the first slice, then runs one or two GRU units.
    void encode_persistent_gru(id<MTLComputeCommandEncoder> encoder, const Dispatch& op) {
        constexpr int rows = 256 * 256 * 3 / 4, bytes = rows * 4 * sizeof(uint16_t);
        allocate(recurrence, op.group_count * bytes, MTLResourceStorageModePrivate);
        if (op.p.base == 0) {
            for (int i = 0; i < op.group_count; ++i) {
                const Ref wh = op.args[4 * i + 1];
                [encoder setComputePipelineState:pack_gru];
                [encoder setBuffer:buffer(wh) offset:wh.offset atIndex:0];
                [encoder setBuffer:recurrence offset:i * bytes atIndex:1];
                [encoder dispatchThreadgroups:MTLSizeMake(rows / 256, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        [encoder setComputePipelineState:persistent_gru];
        [encoder setBuffer:recurrence offset:0 atIndex:1];
        constexpr size_t slots[2][3]{{0, 2, 3}, {4, 5, 7}};
        constexpr size_t refs[3]{0, 2, 3};
        for (size_t branch = 0; branch < 2; ++branch) {
            const size_t base = branch < size_t(op.group_count) ? 4 * branch : 0;
            for (size_t i = 0; i < 3; ++i) {
                const Ref ref = op.args[base + refs[i]];
                [encoder setBuffer:buffer(ref) offset:ref.offset atIndex:slots[branch][i]];
            }
        }
        [encoder setBytes:&op.p length:sizeof(op.p) atIndex:6];
        [encoder dispatchThreadgroups:MTLSizeMake(op.group_count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    }

    // Computes a grouped linear layer with matrix products, 8 frames at a time. The last
    // frames that do not fill a block, or a layer of another shape, stay in q.
    void encode_group_blocks(id<MTLComputeCommandEncoder> encoder, Params& q) const {
        const int blocks = q.count / q.co / 8, done = blocks * 8 * q.co;
        if (!blocks || group_gemm.threadExecutionWidth != 32 || q.k % 8 || q.n % 8 || q.base % q.co) return;
        [encoder setComputePipelineState:group_gemm];
        [encoder setBytes:&q length:sizeof(q) atIndex:6];
        [encoder dispatchThreadgroups:MTLSizeMake((q.n + 15) / 16, q.groups, blocks)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        q.base += done;
        q.count -= done;
    }

    void encode(id<MTLComputeCommandEncoder> encoder, const Dispatch& op) {
        const Ref x = op.args[0], w = op.args[1], out = op.args[2];
        if (op.kernel == Kernel::Gemm && m4.ready) {
            const Ref bias = op.args[3];
            const bool has_bias = op.p.flags & HasBias;
            const int epi = !(op.p.flags & HalfOutput) ? tfmetal::M4_EPI_FLOAT
                : op.p.act == Relu ? tfmetal::M4_EPI_RELU : tfmetal::M4_EPI_STORE;
            if (m4.encode(encoder, buffer(x), x.offset, buffer(w), w.offset,
                          has_bias ? buffer(bias) : nil, bias.offset, has_bias,
                          buffer(out), out.offset, op.p.rows, op.p.n, op.p.k, epi,
                          1.0f, false, false)) return;
        }
        auto pipeline = pipes[size_t(op.kernel)];
        if (op.kernel == Kernel::Gru && persistent_gru && pack_gru && op.p.ci == 256 && !plan_interactive) {
            encode_persistent_gru(encoder, op);
            return;
        }
        int lanes = op.thread_count;
        if (op.kernel == Kernel::Gru && parallel_gru.maxTotalThreadsPerThreadgroup >= 512) {
            pipeline = parallel_gru;
            lanes = parallel_gru.maxTotalThreadsPerThreadgroup >= 1024 ? 1024 : 512;
        }
        for (size_t i = 0; i < 6; ++i) {
            const Ref ref = op.args[i];
            [encoder setBuffer:buffer(ref) offset:ref.offset atIndex:i];
        }
        Params q = op.p;
        int groups = op.group_count;
        if (op.kernel == Kernel::GroupLinear) {
            encode_group_blocks(encoder, q);
            if (!q.count) return;
            groups = (q.count + lanes - 1) / lanes;
        }
        const int width = q.flags & Intermediate ? q.k : q.co;
        if (op.kernel == Kernel::SpatialConv && !(q.flags & VectorConv) && q.co / q.groups >= 4 && width % 4 == 0) {
            pipeline = group_conv;
            q.count /= 4;
            groups = (q.count + lanes - 1) / lanes;
        }
        [encoder setComputePipelineState:pipeline];
        [encoder setBytes:&q length:sizeof(q) atIndex:6];
        [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(lanes, 1, 1)];
    }
};

} // namespace

extern "C" {

const char* tf_deepfilternet3_last_error() { return last_error.c_str(); }

void* tf_deepfilternet3_create(const char* path, const char* shader, int device) {
    @autoreleasepool {
        try {
            last_error.clear();
            require(path && *path, "Missing DeepFilterNet3 weight path");
            auto engine = std::make_unique<MetalEngine>();
            engine->init(path, shader, device);
            return engine.release();
        } catch (const std::exception& e) {
            last_error = e.what();
            return nullptr;
        }
    }
}

void tf_deepfilternet3_destroy(void* handle) {
    @autoreleasepool {
        delete static_cast<MetalEngine*>(handle);
    }
}

int tf_deepfilternet3_enhance(void* handle, const float* pcm, int samples, int interactive, float* out) {
    @autoreleasepool {
        try {
            last_error.clear();
            require(handle && samples >= 0 && (samples == 0 || (pcm && out)),
                    "Invalid DeepFilterNet3 PCM arguments");
            if (samples) static_cast<MetalEngine*>(handle)->run(pcm, samples, out, interactive != 0);
            return 0;
        } catch (const std::exception& e) {
            last_error = e.what();
            return -1;
        }
    }
}

} // extern "C"
