// SPDX-License-Identifier: MIT
#import "tf_metal_core.h"
#include "engines/tf_vggt_flash_m4.h"
#include "engines/tf_vggt_forward.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

namespace {

using namespace vggt;
thread_local std::string last_error;

struct Json {
    id value;
    Json at(const std::string& k) const {
        return {[value isKindOfClass:NSDictionary.class] ? value[@(k.c_str())] : nil};
    }
    Json at(int i) const {
        return {size_t(i) < length() ? value[NSUInteger(i)] : nil};
    }
    uint64_t integer() const {
        if (![value isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)value) ==
            CFBooleanGetTypeID() || CFNumberIsFloatType((__bridge CFNumberRef)value) ||
            [value compare:@0] == NSOrderedAscending)
            return UINT64_MAX;
        return [value unsignedLongLongValue];
    }
    std::string string() const {
        return [value isKindOfClass:NSString.class] ? std::string([value UTF8String], [value lengthOfBytesUsingEncoding:NSUTF8StringEncoding])
                                                    : std::string();
    }
    size_t length() const { return [value isKindOfClass:NSArray.class] ? [value count] : 0; }
    size_t object_size() const { return [value isKindOfClass:NSDictionary.class] ? [value count] : 0; }
    bool present() const { return value != nil; }
};

class Engine {
public:
    std::mutex mutex;

    ~Engine() {
        m4.destroy();
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        if (device != 0) throw std::runtime_error("Metal VGGT uses the system default GPU");
        const auto sidecar = std::string(path) + ".json";
        NSData* data = [NSData dataWithContentsOfFile:@(sidecar.c_str())];
        if (!data) throw std::runtime_error("Unable to read VGGT manifest");
        Json manifest{[NSJSONSerialization JSONObjectWithData:data options:0 error:nil]};
        std::string source = tfmetal::resolve_shader_path(shader, "tf_vggt.metal", "vggt");
        std::string msl, error;
        if (source.empty()) throw std::runtime_error("Unable to resolve tf_vggt.metal");
        if (!tfmetal::read_text_file(source, msl, error)) throw std::runtime_error(error);
        const char* disable = std::getenv("TF_METAL_DISABLE_M4");
        const bool disabled = disable && std::strcmp(disable, "1") == 0;
        msl = (disabled ? std::string("#define TF_DISABLE_VISION_M4 1\n") : std::string())
            + tf_vision_flash_m4_source + msl;
        if (!tfmetal::init_context(ctx, msl, tfmetal::archive_cache_path("vggt.metallib")) ||
            !tfmetal::mmap_weights(ctx, path, weights))
            throw std::runtime_error(ctx.last_error);
        model.bind(manifest, weights.raw_size, [&](size_t off, size_t count) {
            return tfmetal::tfw_range_ok(weights, off, count);
        });
        m4.init(ctx);
        for (size_t i = 0; i < pipes.size(); ++i) {
            if (!kernel_names[i] || i == size_t(Kernel::Epilogue)) continue;
            pipes[i] = tfmetal::make_pipeline(ctx, @(kernel_names[i]));
            if (!pipes[i]) throw std::runtime_error(ctx.last_error);
        }
        const bool tensor_ops = ctx.has_metal4 && !disabled;
        winograd_tile = tensor_ops ? 64 : 16;
        winograd_threads = tensor_ops ? 256 : 128;
        winograd_pipe = tfmetal::make_pipeline(ctx, tensor_ops ? @"vggt_winograd_gemm_m4"
                                                              : @"vggt_winograd_gemm");
        if (!winograd_pipe) throw std::runtime_error(ctx.last_error);
        if (tensor_ops) {
            // This kernel returns wrong values for heads of 48, 80 and 112. They keep the other one.
            for (int depth : {16, 32, 64, 96, 128}) {
                auto& pipe = flash_m4[depth / 16 - 1];
                pipe = tfmetal::make_pipeline(ctx, [NSString stringWithFormat:@"vggt_flash_m4_%d", depth]);
                if (!pipe) throw std::runtime_error(ctx.last_error);
            }
        }
        prepare_conv_weights();
        tfmetal::save_archive(ctx);
    }

    void run(const void* input, int views, int height, int width, int dtype, bool interactive,
             const std::array<float*, 5>& outputs) {
        const auto start = std::chrono::steady_clock::now();
        const Shape s(model.cfg, views, height, width, dtype);
        const bool winograd = winograd_weights && !interactive;
        if (!plan || !(plan->shape == s) || plan->winograd != winograd)
            plan = std::make_unique<Plan>(model, s, query_tile, winograd);
        for (int i = Input; i <= Scratch; ++i) {
            if ([buffers[i] length] >= plan->bytes[i]) continue;
            const auto mode = i == Scratch ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared;
            auto next = [ctx.device newBufferWithLength:plan->bytes[i] options:mode];
            if (!next) throw std::runtime_error("Could not allocate VGGT Metal workspace");
            buffers[i] = next;
        }
        std::memcpy([buffers[Input] contents], input, plan->bytes[Input]);
        paced = interactive;
        work = 0;
        try {
            for (const auto& op : plan->ops) {
                if (op.kernel == Kernel::Gemm) gemm(op);
                else if (op.kernel == Kernel::WinogradGemm) winograd_gemm(op);
                else if (op.kernel != Kernel::Attention || !flash_attention(op)) dispatch(op);
            }
            finish();
        } catch (...) {
            if (encoder) [encoder endEncoding];
            encoder = nil;
            command = nil;
            throw;
        }
        m4.save_archive();
        for (int i = Pose; i <= PointConfidence; ++i)
            std::memcpy(outputs[i - Pose], [buffers[i] contents], plan->bytes[i]);
        pace(interactive, start);
    }

private:
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    tfmetal::MappedWeights weights;
    Model model;
    std::unique_ptr<Plan> plan;
    std::array<id<MTLBuffer>, Scratch + 1> buffers{};
    std::array<id<MTLComputePipelineState>, size_t(Kernel::WinogradOutput) + 1> pipes{};
    id<MTLCommandBuffer> command = nil;
    id<MTLComputeCommandEncoder> encoder = nil;
    std::array<id<MTLComputePipelineState>, 8> flash_m4{};
    id<MTLComputePipelineState> winograd_pipe = nil;
    int winograd_tile = 0, winograd_threads = 0;
    id<MTLBuffer> conv_weights = nil, winograd_weights = nil;
    bool paced = false;
    int64_t work = 0;
    static constexpr int64_t budget = 120000000;

    id<MTLBuffer> buffer(Ref ref) const {
        if (ref.id == ConvWeights) return conv_weights;
        if (ref.id == WinogradWeights) return winograd_weights;
        return ref.id <= Absent ? weights.buf : buffers[ref.id];
    }

    void prepare_conv_weights() {
        if (!model.conv_bytes) return;
        conv_weights = [ctx.device newBufferWithLength:model.conv_bytes options:MTLResourceStorageModePrivate];
        auto pack = tfmetal::make_pipeline(ctx, @"vggt_pack_conv");
        if (!conv_weights) throw std::runtime_error("No memory for the VGGT convolution weights");
        if (!pack) throw std::runtime_error("Unable to prepare VGGT convolution weights");
        begin();
        [encoder setComputePipelineState:pack];
        for (const auto& weight : model.conv_weights) {
            Params p;
            p.d = weight.channels;
            p.work = weight.outputs * 9 * p.d;
            [encoder setBuffer:weights.buf offset:weight.source atIndex:0];
            [encoder setBuffer:conv_weights offset:weight.packed atIndex:1];
            [encoder setBytes:&p length:sizeof(p) atIndex:7];
            [encoder dispatchThreadgroups:MTLSizeMake((p.work + 127) / 128, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        if (model.winograd_bytes) {
            winograd_weights = [ctx.device newBufferWithLength:model.winograd_bytes
                                                       options:MTLResourceStorageModePrivate];
            auto transform = tfmetal::make_pipeline(ctx, @"vggt_pack_winograd");
            if (winograd_weights && transform) {
                [encoder setComputePipelineState:transform];
                for (const auto& weight : model.conv_weights) {
                    auto offset = model.winograd_offsets.find(weight.source);
                    if (offset == model.winograd_offsets.end()) continue;
                    Params p;
                    p.work = weight.outputs * weight.channels;
                    [encoder setBuffer:weights.buf offset:weight.source atIndex:0];
                    [encoder setBuffer:winograd_weights offset:offset->second atIndex:1];
                    [encoder setBytes:&p length:sizeof(p) atIndex:7];
                    [encoder dispatchThreadgroups:MTLSizeMake((p.work + 127) / 128, 1, 1)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else {
                winograd_weights = nil;
            }
        }
        finish();
    }

    void begin() {
        if (encoder) return;
        if (!command) command = [ctx.queue commandBuffer];
        encoder = [command computeCommandEncoder];
        if (!encoder) throw std::runtime_error("Unable to create VGGT compute encoder");
    }

    void finish() {
        if (!command) return;
        [encoder endEncoding];
        [command commit];
        tfmetal::wait_until_done(command);
        std::string error;
        bool failed = tfmetal::cb_failed(command, error);
        encoder = nil;
        command = nil;
        work = 0;
        if (failed) throw std::runtime_error(error);
    }

    void account(int64_t cost) {
        if (!paced) return;
        if (work && work + cost > budget) finish();
        work += cost;
    }

    static constexpr int query_tile = 8;

    void bind(const Op& op, id<MTLComputePipelineState> pipeline) {
        begin();
        [encoder setComputePipelineState:pipeline];
        for (size_t i = 0; i < op.args.size(); ++i) {
            auto ref = op.args[i];
            [encoder setBuffer:buffer(ref) offset:ref.off atIndex:i];
        }
        [encoder setBytes:&op.p length:sizeof(op.p) atIndex:7];
    }

    void winograd_gemm(const Op& op) {
        const auto& p = op.p;
        const int tile = winograd_tile;
        bind(op, winograd_pipe);
        [encoder dispatchThreadgroups:MTLSizeMake((p.heads + tile - 1) / tile,
                                                  (p.rows + tile - 1) / tile, 16)
                  threadsPerThreadgroup:MTLSizeMake(winograd_threads, 1, 1)];
    }

    bool flash_attention(const Op& op) {
        const auto& p = op.p;
        const int depth = p.d / p.heads;
        if (paced || p.seq < 16 || depth % 16 || depth > 128) return false;
        auto pipe = flash_m4[depth / 16 - 1];
        if (!pipe) return false;
        bind(op, pipe);
        [encoder dispatchThreadgroups:MTLSizeMake((p.seq + 31) / 32, p.heads, p.rows / p.seq)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }

    void launch(const Op& op, int groups) {
        bind(op, pipes[size_t(op.kernel)]);
        int threads = Plan::grouped(op.kernel) ? 32 : Plan::threads;
        if (op.kernel == Kernel::Attention) {
            [encoder setThreadgroupMemoryLength:attention_scratch_size(op.p.d / op.p.heads, query_tile) atIndex:0];
        }
        [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }

    void dispatch(Op op) {
        int groups = Plan::groups(op);
        int64_t cost = Plan::threads * Plan::items_per_thread(op.kernel) * 12;
        if (op.kernel == Kernel::Attention)
            cost = int64_t(op.p.seq) * (op.p.d / op.p.heads) * query_tile * 4;
        if (op.kernel == Kernel::Norm || op.kernel == Kernel::ResidualNorm) cost = int64_t(op.p.d) * 10;
        int slice = paced ? std::min(groups, int(std::max<int64_t>(1, budget / cost))) : groups;
        for (int first = 0; first < groups; first += slice) {
            int count = std::min(slice, groups - first);
            op.p.base = Plan::grouped(op.kernel) ? first : first * Plan::threads * Plan::items_per_thread(op.kernel);
            account(cost * count);
            launch(op, count);
        }
    }

    void gemm(Op op) {
        static constexpr int epilogues[] = {
            tfmetal::M4_EPI_STORE, tfmetal::M4_EPI_GELU_EXACT, tfmetal::M4_EPI_RELU,
            tfmetal::M4_EPI_FLOAT, tfmetal::M4_EPI_RESIDUAL_F16, tfmetal::M4_EPI_RESIDUAL
        };
        auto& p = op.p;
        int m = p.rows, n = p.d, k = p.k;
        int64_t row_cost = 2LL * n * k;
        int slice = paced ? std::min(m, int(std::max<int64_t>(16, budget / row_cost / 16 * 16))) : m;
        auto a = op.args[0], b = op.args[1], bias = op.args[2], out = op.args[3];
        int item_size = p.mode == Float || p.mode == ResidualFloat ? 4 : 2;
        for (int first = 0; first < m; first += slice) {
            p.rows = std::min(slice, m - first);
            op.args[0] = a.plus(size_t(first) * k * 2);
            op.args[3] = out.plus(size_t(first) * n * item_size);
            account(row_cost * p.rows);
            begin();
            // The shared Metal 4 epilogue adds the raw skip, which other engines rely on.
            // DPT needs a rectified skip, so vggt_gemm serves this mode on every system.
            if (p.mode != ResidualHalf &&
                m4.encode(encoder, buffer(a), op.args[0].off, buffer(b), b.off,
                          buffer(bias), bias.off, bool(p.first), buffer(out), op.args[3].off,
                          p.rows, n, k, epilogues[p.mode]))
                continue;
            launch(op, ((p.rows + 15) / 16) * ((n + 31) / 32));
        }
    }
};

} // namespace

extern "C" {

const char* tf_vggt_last_error() { return last_error.c_str(); }

void* tf_vggt_create(const char* path, const char* shader, int device) {
    @autoreleasepool {
        try {
            if (!path || !*path) throw std::runtime_error("Missing VGGT weight path");
            auto engine = std::make_unique<Engine>();
            engine->init(path, shader, device);
            last_error.clear();
            return engine.release();
        } catch (const std::exception& e) {
            last_error = e.what();
            return nullptr;
        }
    }
}

void tf_vggt_destroy(void* handle) {
    @autoreleasepool {
        delete static_cast<Engine*>(handle);
    }
}

// Input dtype 0 is float32 RGB in [0, 1]. Input dtype 1 is uint8 RGB.
int tf_vggt_reconstruct(void* handle, const void* input, int views, int height, int width,
                        int dtype, int interactive, float* camera_pose, float* depth,
                        float* depth_conf, float* world_points, float* world_conf) {
    @autoreleasepool {
        try {
            validate_call(handle, input, camera_pose, depth, depth_conf, world_points, world_conf);
            auto* engine = static_cast<Engine*>(handle);
            std::lock_guard<std::mutex> guard(engine->mutex);
            engine->run(input, views, height, width, dtype, interactive != 0,
                        {camera_pose, depth, depth_conf, world_points, world_conf});
            last_error.clear();
            return 0;
        } catch (const std::exception& e) {
            last_error = e.what();
            return -1;
        }
    }
}

} // extern "C"
