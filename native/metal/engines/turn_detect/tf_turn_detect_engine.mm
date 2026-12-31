// SPDX-License-Identifier: MIT
#include "tf_metal_core.h"
#include "../../../common/tf_plan_kernels.h"
#include "../../../common/tf_plan.h"

// Exported C names carry each library's own prefix (ENGINE_SPECS[...].c_prefix), so the
// turn_detect, vitpose and insightface libraries can share one process without interposing.
// The vitpose and insightface shims define TF_PLAN_PREFIX before including this file.
#ifndef TF_PLAN_PREFIX
#include "tf_turn_fp32.h"
#define TF_PLAN_PREFIX tf_td
#define TF_PLAN_FP32 smart_turn::Kernels
#define TF_SMART_TURN
#endif
#define TF_PLAN_PASTE_(prefix, name) prefix##_##name
#define TF_PLAN_PASTE(prefix, name) TF_PLAN_PASTE_(prefix, name)
#define TF_PLAN_API(name) TF_PLAN_PASTE(TF_PLAN_PREFIX, name)

#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_set>

namespace {
thread_local std::string last_error;
constexpr const char* prelude = R"MSL(
#include <metal_stdlib>
using namespace metal;
#define GPU_FN inline
#define IN device const
#define OUT device
#define logf log
#define fmaxf fmax
#define fminf fmin
#define fmaf fma
#define expf exp
#define sqrtf sqrt
#define fabsf fabs
#define floorf floor
#define tanhf tanh
#define WARP_SUM(x) simd_sum(x)
#define AS_FLOAT(x) as_type<float>(x)
#define NAN_VALUE NAN
// Metal has no precise erf overload. Maximum absolute error is 1.5e-7.
inline float erff(float x) {
    float a = abs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float r = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t -
                 0.284496736f) * t + 0.254829592f) * t;
    return copysign(1.0f - r * exp(-a * a), x);
}
)MSL";
constexpr const char* entry = R"MSL(
kernel void v02_run(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                    device const float* b [[buffer(2)]], device const float* z [[buffer(3)]],
                    device float* out [[buffer(4)]], constant Step& step [[buffer(5)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < uint(step.count)) evaluate(x, w, b, z, out, step, int(i));
}
kernel void v02_conv_input(device const float* x [[buffer(0)]], device half* out [[buffer(1)]],
                           constant Step& step [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = half(im2col(x, step, int(i)));
}
kernel void v02_attention(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                           device const float* v [[buffer(2)]], device const float* limit [[buffer(3)]],
                           device float* out [[buffer(4)]], constant Step& step [[buffer(5)]], uint wid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const int row_head = int(wid * 4 + tid / 32);
    if (row_head < step.p[0] * step.p[2]) attention_warp<float, false, false>(q, k, v, q, k, limit, out, step, row_head, int(tid % 32));
}
kernel void v02_attention_packed(device const float* qkv [[buffer(0)]], device const float* factors [[buffer(1)]],
                                  device float* out [[buffer(2)]], constant Step& step [[buffer(3)]],
                                  uint wid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int row_head = int(wid * 4 + tid / 32);
    if (row_head < step.p[0] * step.p[2])
        attention_warp<float, false, true>(qkv, qkv, qkv, qkv, factors, nullptr, out, step, row_head, int(tid % 32));
}
kernel void v02_scatter_packed(device const float* packed [[buffer(0)]], device const float* factors [[buffer(1)]],
                               device half* q [[buffer(2)]], device half* k [[buffer(3)]], device half* v [[buffer(4)]],
                               constant Step& step [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    scatter_packed(packed, factors, q, k, v, step, int(i));
}
kernel void v02_attention_head_major(device const half* q [[buffer(0)]], device const half* k [[buffer(1)]],
                                     device const half* v [[buffer(2)]], device float* out [[buffer(3)]],
                                     constant Step& step [[buffer(4)]],
                                     uint wid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int row_head = int(wid * 4 + tid / 32);
    if (row_head < step.p[0] * step.p[2])
        attention_warp<half, true, false>(q, k, v, nullptr, nullptr, nullptr, out, step, row_head, int(tid % 32));
}
kernel void v02_promote(device const half* x [[buffer(0)]], device float* out [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) { out[i] = float(x[i]); }

)MSL";

// Each library selects its FP32 implementation once, at compile time.
// Unmatched dispatches continue through the shared plan interpreter.
#ifdef TF_PLAN_FP32
using PlanKernels = TF_PLAN_FP32;
#else
struct PlanKernels {
    static constexpr const char* source = "";
    void initialize(tfmetal::Context&, const v02::Plan&) {}
    bool encode(id<MTLComputeCommandEncoder>, size_t, const v02::Dispatch&,
                id<MTLBuffer>, id<MTLBuffer>) const { return false; }
    void record(uint64_t) {}
};
#endif

class Engine {
    tfmetal::Context ctx;
    tfmetal::MappedWeights weights;
    id<MTLBuffer> staging = nil, arena = nil, readback = nil;
    id<MTLComputePipelineState> pipeline = nil, fast_attn = nil, gemm = nil, cast = nil;
    id<MTLComputePipelineState> conv_input = nil, layernorm = nil, rmsnorm = nil, promote = nil;
    id<MTLBuffer> lhs = nil, rhs = nil, half_weights = nil, zero = nil, norm_residual = nil, norm_out = nil;
    id<MTLComputePipelineState> packed_attn = nil, head_major = nil, scatter = nil;
    id<MTLBuffer> query = nil, keys = nil, vals = nil;
    std::unique_ptr<v02::MixedScratch> mixed;
    PlanKernels specialized;

    id<MTLBuffer> buffer(uint32_t size) {
        id<MTLBuffer> out = [ctx.device newBufferWithLength:std::max(size, 256u)
                                                    options:MTLResourceStorageModePrivate];
        if (!out) throw std::runtime_error("Metal model scratch allocation failed");
        return out;
    }

    id<MTLBuffer> source(v02::Slice ref) { return ref.weight ? weights.buf : arena; }

    void convert(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, uint32_t so,
                 id<MTLBuffer> dst, uint32_t to, int n) {
        [enc setComputePipelineState:cast];
        [enc setBuffer:src offset:so atIndex:0];
        [enc setBuffer:dst offset:to atIndex:1];
        [enc setBytes:&n length:sizeof(n) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((n + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void initialize_mixed() {
        mixed = std::make_unique<v02::MixedScratch>(plan->dispatches);
        lhs = buffer(mixed->lhs_bytes);
        rhs = buffer(mixed->rhs_bytes);
        half_weights = buffer(mixed->weight_bytes);
        uint32_t norm_bytes = 0;
        for (const auto& item : plan->dispatches) {
            if (item.step.op == 4) norm_bytes = std::max(norm_bytes, uint32_t(item.step.count) * 4);
        }
        zero = [ctx.device newBufferWithLength:std::max(norm_bytes, 256u) options:MTLResourceStorageModeShared];
        if (!zero) throw std::runtime_error("Metal normalization scratch allocation failed");
        std::memset(zero.contents, 0, zero.length);
        norm_residual = buffer(norm_bytes);
        norm_out = buffer(norm_bytes / 2);
        const v02::AttentionScratch attention(plan->dispatches);
        if (attention.q_bytes) {
            query = buffer(attention.q_bytes);
            keys = buffer(attention.kv_bytes);
            vals = buffer(attention.kv_bytes);
        }
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        std::unordered_set<uint32_t> converted;
        for (size_t i = 0; i < plan->dispatches.size(); ++i) {
            auto g = mixed->gemms[i];
            if (g.cached_weight != UINT32_MAX && converted.insert(g.cached_weight).second) {
                convert(enc, weights.buf, plan->dispatches[i].sources[1].offset,
                        half_weights, g.cached_weight, g.cols * g.width);
            }
        }
        [enc endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        if (tfmetal::cb_failed(cb, ctx.last_error)) throw std::runtime_error(ctx.last_error);
    }

    void encode_gemm(id<MTLComputeCommandEncoder> enc, const v02::Dispatch& op, v02::Gemm g) {
        const auto x = op.sources[0];
        if (op.step.op == 7) {
            [enc setComputePipelineState:conv_input];
            [enc setBuffer:source(x) offset:x.offset atIndex:0];
            [enc setBuffer:lhs offset:0 atIndex:1];
            [enc setBytes:&op.step length:sizeof(op.step) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(g.rows * g.width, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            convert(enc, source(x), x.offset, lhs, 0, g.rows * g.width);
        }
        const bool dynamic = g.cached_weight == UINT32_MAX;
        auto w = op.sources[1], b = op.sources[2];
        if (dynamic) convert(enc, source(w), w.offset, rhs, 0, g.cols * g.width);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:gemm];
        [enc setBuffer:lhs offset:0 atIndex:0];
        [enc setBuffer:(dynamic ? rhs : half_weights) offset:(dynamic ? 0 : g.cached_weight) atIndex:1];
        [enc setBuffer:source(b) offset:b.offset atIndex:2];
        [enc setBuffer:arena offset:op.output atIndex:3];
        [enc setBytes:&g length:16 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((g.cols + 31) / 32, (g.rows + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_norm(id<MTLComputeCommandEncoder> enc, const v02::Dispatch& op) {
        const auto& s = op.step;
        float eps;
        std::memcpy(&eps, &s.p[4], sizeof(eps));
        const tfmetal::FusedNormParams params{s.p[0], s.p[1], eps, 1};
        [enc setComputePipelineState:(s.p[2] ? rmsnorm : layernorm)];
        for (unsigned j = 0; j < 3; ++j) {
            const auto arg = op.sources[j];
            const unsigned binding = j ? j + 1 : 0;
            [enc setBuffer:source(arg) offset:arg.offset atIndex:binding];
        }
        const auto residual = op.sources[3];
        [enc setBuffer:(s.p[3] ? source(residual) : zero) offset:(s.p[3] ? residual.offset : 0) atIndex:1];
        [enc setBuffer:norm_residual offset:0 atIndex:4];
        [enc setBuffer:norm_out offset:0 atIndex:5];
        [enc setBytes:&params length:sizeof(params) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(s.p[0], 1, 1)
            threadsPerThreadgroup:MTLSizeMake(s.p[1] >= 768 ? 256 : 128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:promote];
        [enc setBuffer:norm_out offset:0 atIndex:0];
        [enc setBuffer:arena offset:op.output atIndex:1];
        [enc dispatchThreads:MTLSizeMake(s.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_attention(id<MTLComputeCommandEncoder> enc, const v02::Dispatch& op) {
        [enc setComputePipelineState:fast_attn];
        for (unsigned j = 0; j < 4; ++j) {
            auto ref = op.sources[j];
            [enc setBuffer:source(ref) offset:ref.offset atIndex:j];
        }
        [enc setBuffer:arena offset:op.output atIndex:4];
        [enc setBytes:&op.step length:sizeof(op.step) atIndex:5];
        const int heads = op.step.p[0] * op.step.p[2];
        [enc dispatchThreadgroups:MTLSizeMake((heads + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    std::unique_ptr<v02::Plan> plan;
    std::mutex mutex;

    void encode_packed_attention(id<MTLComputeCommandEncoder> enc, const v02::Dispatch& op) {
        const auto src = op.sources[0];
        const auto factors = op.sources[1];
        const auto& s = op.step;
        [enc setComputePipelineState:(mixed ? scatter : packed_attn)];
        [enc setBuffer:source(src) offset:src.offset atIndex:0];
        [enc setBuffer:source(factors) offset:factors.offset atIndex:1];
        if (mixed) {
            [enc setBuffer:query offset:0 atIndex:2];
            [enc setBuffer:keys offset:0 atIndex:3];
            [enc setBuffer:vals offset:0 atIndex:4];
            [enc setBytes:&s length:sizeof(s) atIndex:5];
            const int n = s.p[0] * (s.p[2] + 2 * s.p[3]) * s.p[4];
            [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:head_major];
            [enc setBuffer:query offset:0 atIndex:0];
            [enc setBuffer:keys offset:0 atIndex:1];
            [enc setBuffer:vals offset:0 atIndex:2];
            [enc setBuffer:arena offset:op.output atIndex:3];
            [enc setBytes:&s length:sizeof(s) atIndex:4];
        } else {
            [enc setBuffer:arena offset:op.output atIndex:2];
            [enc setBytes:&s length:sizeof(s) atIndex:3];
        }
        [enc dispatchThreadgroups:MTLSizeMake((s.p[0] * s.p[2] + 3) / 4, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

public:
    const PlanKernels& kernels() const { return specialized; }
    ~Engine() {
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    void init(const char* path, const v02::Dispatch* steps, size_t count, uint32_t arena_size,
              uint32_t input, uint32_t output, uint32_t offset, bool mixed_precision) {
        std::string common;
        if (mixed_precision && !tfmetal::read_text_file(
                tfmetal::resolve_shader_path(nullptr, "tf_metal_common.metal"), common, ctx.last_error)) {
            throw std::runtime_error(ctx.last_error);
        }
        std::string shader = common + "\n" + prelude + v02_shader + entry;
        if (!mixed_precision) shader += PlanKernels::source;
        if (!tfmetal::init_context(ctx, shader)) {
            throw std::runtime_error(ctx.last_error);
        }
        if (path && !tfmetal::mmap_weights(ctx, path, weights)) throw std::runtime_error(ctx.last_error);
        plan = std::make_unique<v02::Plan>(steps, count, arena_size, input, output, offset, weights.raw_size);
        if (!mixed_precision) specialized.initialize(ctx, *plan);
        pipeline = tfmetal::make_pipeline(ctx, @"v02_run");
        arena = [ctx.device newBufferWithLength:arena_size options:MTLResourceStorageModePrivate];
        staging = [ctx.device newBufferWithLength:input options:MTLResourceStorageModeShared];
        readback = [ctx.device newBufferWithLength:output options:MTLResourceStorageModeShared];
        fast_attn = tfmetal::make_pipeline(ctx, @"v02_attention");
        packed_attn = tfmetal::make_pipeline(ctx, @"v02_attention_packed");
        if (!pipeline || !fast_attn || !packed_attn || !arena || !staging || !readback) throw std::runtime_error("Metal model allocation failed");
        if (mixed_precision) {
            const int epilogue = 5;
            const bool bias = true;
            gemm = tfmetal::make_pipeline(ctx, @"gemm_sg_f16_32x32", &epilogue, 1, &bias, 1, 1);
            cast = tfmetal::make_pipeline(ctx, @"cast_f32_to_f16_v4");
            conv_input = tfmetal::make_pipeline(ctx, @"v02_conv_input");
            layernorm = tfmetal::make_pipeline(ctx, @"fused_residual_layernorm_f32_to_f16");
            rmsnorm = tfmetal::make_pipeline(ctx, @"fused_residual_rmsnorm_f32_to_f16");
            promote = tfmetal::make_pipeline(ctx, @"v02_promote");
            scatter = tfmetal::make_pipeline(ctx, @"v02_scatter_packed");
            head_major = tfmetal::make_pipeline(ctx, @"v02_attention_head_major");
            if (!gemm || !cast || !conv_input || !layernorm || !rmsnorm || !promote || !scatter || !head_major)
                throw std::runtime_error(ctx.last_error);
            initialize_mixed();
        }
    }

    void run(const float* input, float* output) {
        if (!input || !output) throw std::invalid_argument("Missing inference buffers");
        std::lock_guard lock(mutex);
#ifdef TF_SMART_TURN
        const auto& schedule = specialized.schedule(*plan, input);
#else
        const auto& schedule = plan->dispatches;
#endif
        std::memcpy(staging.contents, input, plan->input_bytes);
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) throw std::runtime_error("Missing Metal plan blit encoder");
        [blit copyFromBuffer:staging sourceOffset:0 toBuffer:arena destinationOffset:0 size:plan->input_bytes];
        [blit endEncoding];
        id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoder];
        if (!encoder) throw std::runtime_error("Missing Metal plan compute encoder");
        uint64_t encoded = 0;
        for (size_t i = 0; i < schedule.size(); ++i) {
            const auto& dispatch = schedule[i];
            if (specialized.encode(encoder, i, dispatch, arena, weights.buf)) {
                ++encoded;
            } else if (mixed && mixed->gemms[i].rows) {
                encode_gemm(encoder, dispatch, mixed->gemms[i]);
            } else if (mixed && dispatch.step.op == 4) {
                encode_norm(encoder, dispatch);
            } else if (dispatch.step.op == 23) {
                encode_packed_attention(encoder, dispatch);
            } else if (dispatch.step.op == 9 && dispatch.step.p[4] <= 128) {
                encode_attention(encoder, dispatch);
            } else {
            [encoder setComputePipelineState:pipeline];
            for (unsigned j = 0; j < 4; ++j) {
                auto src = dispatch.sources[j];
                [encoder setBuffer:(src.weight ? weights.buf : arena) offset:src.offset atIndex:j];
            }
            [encoder setBuffer:arena offset:dispatch.output atIndex:4];
            [encoder setBytes:&dispatch.step length:sizeof(dispatch.step) atIndex:5];
            const unsigned threads = std::min(pipeline.maxTotalThreadsPerThreadgroup, NSUInteger(128));
            [encoder dispatchThreads:MTLSizeMake(dispatch.step.count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            }
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [encoder endEncoding];
        blit = [cb blitCommandEncoder];
        if (!blit) throw std::runtime_error("Missing Metal plan blit encoder");
        [blit copyFromBuffer:arena sourceOffset:plan->output_offset toBuffer:readback
          destinationOffset:0 size:plan->output_bytes];
        [blit endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        if (tfmetal::cb_failed(cb, ctx.last_error)) throw std::runtime_error(ctx.last_error);
        std::memcpy(output, readback.contents, plan->output_bytes);
        specialized.record(encoded);
    }
};
}

extern "C" const char* TF_PLAN_API(last_error)() { return last_error.c_str(); }
extern "C" void* TF_PLAN_API(create)(const char* path, const v02::Dispatch* steps, size_t count, uint32_t arena,
                               uint32_t input, uint32_t output, uint32_t offset, int, int mixed) {
    @autoreleasepool {
        try {
            auto engine = std::make_unique<Engine>();
            engine->init(path, steps, count, arena, input, output, offset, mixed != 0);
            return engine.release();
        } catch (const std::exception& e) { last_error = e.what(); return nullptr; }
    }
}
extern "C" int TF_PLAN_API(run)(void* handle, const float* input, float* output) {
    @autoreleasepool {
        try {
            if (!handle) throw std::invalid_argument("Closed Metal engine");
            static_cast<Engine*>(handle)->run(input, output);
            return 0;
        } catch (const std::exception& e) { last_error = e.what(); return -1; }
    }
}
extern "C" void TF_PLAN_API(destroy)(void* handle) { @autoreleasepool { delete static_cast<Engine*>(handle); } }

#ifdef TF_SMART_TURN
extern "C" int tf_td_smart_turn_active(void* handle) {
    return handle && static_cast<Engine*>(handle)->kernels().active();
}
extern "C" uint64_t tf_td_completed_steps(void* handle) {
    return handle ? static_cast<Engine*>(handle)->kernels().completed_steps() : 0;
}
#endif
