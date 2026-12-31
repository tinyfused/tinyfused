// SPDX-License-Identifier: Apache-2.0
#include "tf_metal_core.h"
#include "engines/tf_rf_detr_model.h"
#include "engines/tf_rf_detr_gpu.h"
#include "engines/tf_vggt_flash_m4.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

namespace {
using namespace tfrf;
thread_local std::string last_error;
static_assert(int(Store) == int(tfmetal::M4_EPI_STORE) &&
              int(Silu) == int(tfmetal::M4_EPI_SILU) &&
              int(Float) == int(tfmetal::M4_EPI_FLOAT) &&
              int(Relu) == int(tfmetal::M4_EPI_RELU) &&
              int(Gelu) == int(tfmetal::M4_EPI_GELU_EXACT));

struct Json {
    id value;
    bool present() const { return value != nil; }
    bool object() const { return [value isKindOfClass:NSDictionary.class]; }
    bool array() const { return [value isKindOfClass:NSArray.class]; }
    bool numeric() const {
        return [value isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID();
    }
    Json get(const std::string& k) const {
        return {object() ? ((NSDictionary*)value)[[NSString stringWithUTF8String:k.c_str()]] : nil};
    }
    std::string str() const { return [value isKindOfClass:NSString.class] ? [value UTF8String] : ""; }
    uint64_t uint() const {
        return numeric() && !CFNumberIsFloatType((__bridge CFNumberRef)value) &&
                       [value compare:@0] != NSOrderedAscending ? [value unsignedLongLongValue] : UINT64_MAX;
    }
    double number() const { return numeric() ? [value doubleValue] : 0.0; }
    std::vector<std::string> keys() const {
        std::vector<std::string> out;
        for (NSString* key in (NSDictionary*)value) out.emplace_back(key.UTF8String);
        return out;
    }
    std::vector<Json> items() const {
        std::vector<Json> out;
        for (id item in (NSArray*)value) out.push_back({item});
        return out;
    }
};

constexpr const char* prelude = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#define RF_FN inline
#define RF_IN device const
#define RF_OUT device
#define RF_LOCAL threadgroup
#define RF_SUM(x) simd_sum(x)
#define RF_MAX(x) simd_max(x)
#define RF_SHUFFLE(x, lane) simd_shuffle(x, ushort(lane))
#define RF_BARRIER() threadgroup_barrier(mem_flags::mem_threadgroup)

RF_FN float4 rf_make4(float x, float y, float z, float w) { return float4(x, y, z, w); }
RF_FN float4 rf_half4(device const half* x) {
    return float4(*reinterpret_cast<device const half4*>(x));
}
RF_FN float4 rf_float4(device const float* x) { return *reinterpret_cast<device const float4*>(x); }
RF_FN void rf_put4(device half* x, float4 v) {
    *reinterpret_cast<device half4*>(x) = half4(v);
}
RF_FN void rf_copy4(device half* x, device const half* y) {
    *reinterpret_cast<device half4*>(x) = *reinterpret_cast<device const half4*>(y);
}
)MSL";

class MetalEngine {
    tfmetal::Context ctx;
    tfmetal::MappedWeights weights;
    tfmetal::M4Gemm m4;
    Manifest manifest;
    std::unique_ptr<Schedule> schedule;
    std::array<id<MTLBuffer>, 4> buffers{};
    std::array<id<MTLComputePipelineState>, KernelCount> pipes{};
    std::array<id<MTLComputePipelineState>, 3> flash_mma{}, flash_m4{};
    id<MTLCommandBuffer> command = nil;
    id<MTLComputeCommandEncoder> encoder = nil;
    bool paced = false, use_mma = false;
    int64_t pending_work = 0;
    Pacer pacer;

public:
    std::mutex mutex;

    ~MetalEngine() {
        m4.destroy();
        buffers[Weight] = nil;
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        require(path && *path && device == 0, "RF-DETR Metal requires a weight path and the default GPU");
        std::string source, err;
        std::string shader_path = tfmetal::resolve_shader_path(shader, "tf_rf_detr.metal", "rf_detr");
        require(!shader_path.empty(), "Unable to resolve tf_rf_detr.metal");
        if (!tfmetal::read_text_file(shader_path, source, err)) throw std::runtime_error(err);
        const char* disable = std::getenv("TF_METAL_DISABLE_M4");
        const bool disabled = disable && std::strcmp(disable, "1") == 0;
        const char* mma = std::getenv("TF_RF_DETR_FLASH_MMA");
        use_mma = !mma || std::strcmp(mma, "0") != 0;
        source = (disabled || !use_mma ? std::string("#define TF_DISABLE_VISION_M4 1\n") : std::string())
            + tf_vision_flash_m4_source + prelude + tf_rf_detr_gpu_source + source;
        uint64_t hash = 14695981039346656037ull;
        for (unsigned char c : source) hash = (hash ^ c) * 1099511628211ull;
        const auto archive = tfmetal::archive_cache_path("rf_detr_" + std::to_string(hash) + ".metallib");
        if (!tfmetal::init_context(ctx, source, archive))
            throw std::runtime_error(ctx.last_error);
        if (!tfmetal::mmap_weights(ctx, path, weights)) throw std::runtime_error(ctx.last_error);
        NSString* sidecar = [NSString stringWithUTF8String:(std::string(path) + ".json").c_str()];
        NSData* data = [NSData dataWithContentsOfFile:sidecar];
        require(data != nil, "Unable to read the RF-DETR manifest");
        id json = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        manifest = read_manifest(Json{json}, weights.raw_size, [&](size_t off, size_t bytes) {
            return tfmetal::tfw_range_ok(weights, off, bytes);
        });
        schedule = std::make_unique<Schedule>(manifest);
        buffers[Weight] = weights.buf;
        buffers[Scratch] = allocate(schedule->scratch, MTLResourceStorageModePrivate);
        buffers[Output] = allocate(schedule->output_bytes, MTLResourceStorageModeShared);
        for (size_t i = 0; i < pipes.size(); ++i) {
            if (i == Epilogue) continue;
            pipes[i] = tfmetal::make_pipeline(ctx, [NSString stringWithUTF8String:kernel_names[i]]);
            if (!pipes[i]) throw std::runtime_error(ctx.last_error);
        }
        if (use_mma) {
            for (size_t i = 0; i < flash_mma.size(); ++i) {
                flash_mma[i] = tfmetal::make_pipeline(ctx, [NSString stringWithFormat:@"rf_flash_%d", 32 << i]);
                if (!flash_mma[i]) throw std::runtime_error(ctx.last_error);
                if (ctx.has_metal4 && !disabled) {
                    flash_m4[i] = tfmetal::make_pipeline(ctx, [NSString stringWithFormat:@"rf_flash_m4_%d", 32 << i]);
                    if (!flash_m4[i]) throw std::runtime_error(ctx.last_error);
                }
            }
        }
        m4.init(ctx);
        tfmetal::save_archive(ctx);
    }

    void run(const void* image, int h, int w, int dtype, int interactive, float* logits, float* boxes) {
        size_t bytes = input_bytes(image, h, w, dtype, logits, boxes, interactive);
        if (bytes > [buffers[Input] length]) buffers[Input] = allocate(bytes, MTLResourceStorageModeShared);
        std::memcpy([buffers[Input] contents], image, bytes);
        paced = interactive != 0;
        pacer.frame(paced);
        try {
            for (const auto& operation : schedule->ops) {
                if (operation.kernel == Gemm) {
                    gemm(operation);
                    continue;
                }
                Params p = operation.p;
                if (operation.kernel == Patch) {
                    p.v[3] = h;
                    p.v[4] = w;
                    p.v[5] = dtype;
                }
                dispatch(operation, p);
            }
            finish();
        } catch (...) {
            if (encoder) [encoder endEncoding];
            encoder = nil;
            command = nil;
            pending_work = 0;
            throw;
        }
        m4.save_archive();
        const auto* out = static_cast<const uint8_t*>([buffers[Output] contents]);
        std::memcpy(logits, out, schedule->logits_bytes);
        std::memcpy(boxes, out + schedule->boxes_offset, size_t(manifest.cfg.queries) * 4 * sizeof(float));
    }

private:
    id<MTLBuffer> allocate(size_t size, MTLResourceOptions mode) {
        id<MTLBuffer> buffer = [ctx.device newBufferWithLength:size options:mode];
        require(buffer != nil, "Unable to allocate RF-DETR Metal buffer");
        return buffer;
    }

    void finish() {
        if (!encoder) return;
        [encoder endEncoding];
        [command commit];
        tfmetal::wait_until_done(command);
        auto done = command;
        encoder = nil;
        command = nil;
        pending_work = 0;
        std::string err;
        if (tfmetal::cb_failed(done, err)) throw std::runtime_error(err);
    }

    void begin(int64_t work) {
        constexpr int64_t submission_budget = 120000000;
        if (paced && pending_work && pending_work + work > submission_budget) finish();
        if (!encoder) {
            command = [ctx.queue commandBuffer];
            encoder = [command computeCommandEncoder];
            require(encoder != nil, "Unable to create RF-DETR Metal compute encoder");
        }
        pending_work += work;
    }

    void bind(const Op& op, const Params& p, id<MTLComputePipelineState> pipe) {
        [encoder setComputePipelineState:pipe];
        for (size_t i = 0; i < op.args.size(); ++i) {
            auto ref = op.args[i];
            [encoder setBuffer:buffers[ref.storage] offset:ref.offset atIndex:i];
        }
        [encoder setBytes:&p length:sizeof(p) atIndex:6];
    }

    void dispatch(const Op& op, Params p) {
        int per_group = (op.kernel == Norm || op.kernel == Flash) ? 4 : 128;
        int threads = op.kernel == TopK ? 256 : 128;
        int64_t unit = op.kernel == Flash ? 4LL * p.v[3] * (p.v[1] / p.v[2]) : 32;
        auto pipe = pipes[op.kernel];
        if (op.kernel == Flash && use_mma && p.v[3] >= 16) {
            const int depth = p.v[1] / p.v[2];
            const int variant = depth == 32 ? 0 : depth == 64 ? 1 : depth == 128 ? 2 : -1;
            if (variant >= 0 && !paced && flash_m4[variant] && (depth >= 64 || p.v[3] >= 64)) {
                begin(p.work * unit);
                bind(op, p, flash_m4[variant]);
                [encoder dispatchThreadgroups:MTLSizeMake((p.v[3] + 31) / 32, p.v[2], p.v[0] / p.v[3])
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (variant >= 0) {
                pipe = flash_mma[variant];
                per_group = 1;
                threads = 32;
                p.v[5] = (p.v[3] + 7) / 8;
                p.work = p.v[0] / p.v[3] * p.v[2] * p.v[5];
                unit *= 8;
            }
        }
        const int work = p.work;
        int slice = paced ? std::max(per_group, int(80000000 / unit / per_group) * per_group) : work;
        for (int first = 0; first < work; first += slice) {
            int count = std::min(slice, work - first);
            p.base = first;
            p.work = first + count;
            begin(count * unit);
            bind(op, p, pipe);
            [encoder dispatchThreadgroups:MTLSizeMake((count + per_group - 1) / per_group, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        }
    }

    void gemm(const Op& op) {
        const auto [out, x, w, bias, unused1, unused2] = op.args;
        int m = op.p.v[0], n = op.p.v[1], k = op.p.v[2], epi = op.p.v[3];
        int slice = paced ? std::max(16, 80000000 / (2 * n * k) / 16 * 16) : m;
        size_t output_item = epi == Float ? 4 : 2;
        for (int first = 0; first < m; first += slice) {
            int rows = std::min(slice, m - first);
            begin(2LL * rows * n * k);
            if (m4.encode(encoder, buffers[x.storage], x.offset + size_t(first) * k * 2,
                          buffers[w.storage], w.offset, buffers[bias.storage], bias.offset, true,
                          buffers[out.storage], out.offset + size_t(first) * n * output_item,
                          rows, n, k, epi, 1.0f, true, false)) continue;
            Params p = op.p;
            p.base = first;
            p.work = first + rows;
            bind(op, p, pipes[Gemm]);
            [encoder dispatchThreadgroups:MTLSizeMake((n + 31) / 32, (rows + 15) / 16, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
};
}

extern "C" {

void* tf_rf_detr_create(const char* path, const char* shader, int device) {
    @autoreleasepool {
        try {
            last_error.clear();
            auto engine = std::make_unique<MetalEngine>();
            engine->init(path, shader, device);
            return engine.release();
        } catch (const std::exception& e) {
            last_error = e.what();
            return nullptr;
        }
    }
}

void tf_rf_detr_destroy(void* engine) {
    @autoreleasepool { delete static_cast<MetalEngine*>(engine); }
}

const char* tf_rf_detr_last_error() { return last_error.c_str(); }

int tf_rf_detr_detect(void* handle, const void* input, int height, int width, int dtype, int interactive,
                      float* logits, float* boxes) {
    @autoreleasepool {
        try {
            last_error.clear();
            require(handle != nullptr, "RF-DETR engine is closed");
            auto* engine = static_cast<MetalEngine*>(handle);
            std::lock_guard<std::mutex> guard(engine->mutex);
            engine->run(input, height, width, dtype, interactive, logits, boxes);
            return 0;
        } catch (const std::exception& e) {
            last_error = e.what();
            return -1;
        }
    }
}
}
