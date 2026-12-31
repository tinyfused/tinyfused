// SPDX-License-Identifier: MIT
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "tf_metal_core.h"
#include "tf_surya_ocr_ops.h"

#include <cstring>
#include <memory>
#include <vector>

namespace {
thread_local std::string error;
constexpr char kPreamble[] = R"METAL(
#include <metal_stdlib>
using namespace metal;
#define SURYA_FN inline
#define SURYA_RO device const
#define SURYA_RW device
#define SURYA_INFINITY INFINITY
)METAL";
constexpr char kEntry[] = R"METAL(
kernel void surya_op(device float* arena [[buffer(0)]],
    device const float* weights [[buffer(1)]], constant SuryaOp& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    surya_run(arena, weights, p, int(i));
}
)METAL";

MPSMatrix* matrix(id<MTLBuffer> data, int offset, int rows, int columns) {
    auto* desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:columns
        rowBytes:(size_t)columns * sizeof(float) dataType:MPSDataTypeFloat32];
    return [[MPSMatrix alloc] initWithBuffer:data offset:(size_t)offset * sizeof(float) descriptor:desc];
}

struct Command {
    SuryaOp p;
    MPSMatrixMultiplication* multiply = nil;
    MPSMatrix *x = nil, *w = nil, *y = nil;
};

struct Engine {
    tfmetal::Context ctx;
    tfmetal::MappedWeights weights;
    id<MTLComputePipelineState> pipeline = nil;
    id<MTLBuffer> arena = nil;
    std::vector<Command> commands;

    ~Engine() {
        commands.clear();
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    bool configure(const SuryaOp* plan, int count, int size) {
        if (!plan || count <= 0 || count > 4096 || size <= 0 || size > (1 << 29)) {
            error = "Invalid Surya execution plan"; return false;
        }
        for (int i = 0; i < count; ++i) {
            if (!surya_valid(plan[i], size, weights.raw_size / sizeof(float))) {
                error = "Invalid Surya operation " + std::to_string(i); return false;
            }
        }
        id<MTLBuffer> workspace = arena;
        if (workspace.length < (size_t)size * sizeof(float)) {
            workspace = [ctx.device newBufferWithLength:(size_t)size * sizeof(float) options:MTLResourceStorageModeShared];
        }
        if (!workspace) { error = "Failed to allocate Metal scratch"; return false; }
        std::vector<Command> ready;
        ready.reserve(count);
        for (int i = 0; i < count; ++i) {
            const SuryaOp& p = plan[i];
            Command c{p};
            if (p.code == SuryaLinear) {
                c.multiply = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
                    transposeLeft:NO transposeRight:YES resultRows:p.rows resultColumns:p.channels
                    interiorColumns:p.inner alpha:1.0 beta:0.0];
                c.x = matrix(workspace, p.x, p.rows, p.inner);
                c.w = matrix(weights.buf, p.weight, p.channels, p.inner);
                c.y = matrix(workspace, p.dst, p.rows, p.channels);
                if (!c.multiply || !c.x || !c.w || !c.y) {
                    error = "Failed to prepare Metal Surya projection"; return false;
                }
            }
            ready.push_back(c);
        }
        arena = workspace;
        commands = std::move(ready);
        return true;
    }

    bool detect(const float* input, int in_count, int in_offset, float* output, int out_count, int out_offset) {
        const size_t capacity = arena.length / sizeof(float);
        if (!input || !output || commands.empty() || !surya_range(in_offset, in_count, capacity) ||
            !surya_range(out_offset, out_count, capacity)) {
            error = "Invalid Surya detection input or output"; return false;
        }
        auto* scratch = static_cast<float*>(arena.contents);
        std::memcpy(scratch + in_offset, input, (size_t)in_count * sizeof(float));
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        if (!cb) { error = "Failed to open Metal command buffer"; return false; }
        id<MTLComputeCommandEncoder> enc = nil;
        for (const Command& cmd : commands) {
            if (cmd.multiply) {
                if (enc) { [enc endEncoding]; enc = nil; }
                [cmd.multiply encodeToCommandBuffer:cb leftMatrix:cmd.x rightMatrix:cmd.w resultMatrix:cmd.y];
                continue;
            }
            if (!enc) {
                enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pipeline];
                [enc setBuffer:arena offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:0 atIndex:1];
            }
            [enc setBytes:&cmd.p length:sizeof(cmd.p) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(cmd.p.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        if (enc) [enc endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        if (tfmetal::cb_failed(cb, error)) return false;
        std::memcpy(output, scratch + out_offset, (size_t)out_count * sizeof(float));
        return true;
    }
};
}

extern "C" {
const char* tf_surya_ocr_last_error() { return error.c_str(); }

void* tf_surya_ocr_create(const char* path) {
    @autoreleasepool {
        try {
            auto e = std::make_unique<Engine>();
            if (!path || !*path) { error = "Missing Surya weight path"; return nullptr; }
            if (!tfmetal::init_context(e->ctx, std::string(kPreamble) + kSuryaOps + kEntry) ||
                    !tfmetal::mmap_weights(e->ctx, path, e->weights)) {
                error = e->ctx.last_error; return nullptr;
            }
            e->pipeline = tfmetal::make_pipeline(e->ctx, @"surya_op");
            if (!e->pipeline) { error = e->ctx.last_error; return nullptr; }
            return e.release();
        } catch (const std::exception& e) { error = e.what(); return nullptr; }
    }
}

void tf_surya_ocr_destroy(void* engine) { @autoreleasepool { delete static_cast<Engine*>(engine); } }

int tf_surya_ocr_configure(void* engine, const SuryaOp* plan, int count, int capacity) {
    @autoreleasepool {
        auto* e = static_cast<Engine*>(engine);
        if (!e) { error = "Missing Surya engine"; return -1; }
        try { return e->configure(plan, count, capacity) ? 0 : -1; }
        catch (const std::exception& ex) { error = ex.what(); return -1; }
    }
}

int tf_surya_ocr_detect(void* engine, const float* x, int n, int src, float* y, int m, int dst) {
    @autoreleasepool {
        auto* e = static_cast<Engine*>(engine);
        if (!e) { error = "Missing Surya engine"; return -1; }
        try { return e->detect(x, n, src, y, m, dst) ? 0 : -1; }
        catch (const std::exception& ex) { error = ex.what(); return -1; }
    }
}
}

#include "tf_surya_rec2_metal.h"
