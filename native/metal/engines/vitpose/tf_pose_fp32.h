// SPDX-License-Identifier: MIT
#pragma once
#include "tf_metal_core.h"
#include "../../../common/tf_plan.h"
#include "tf_pose_shaders.h"
#include <atomic>

namespace pose {

enum class Kernel { Generic, Linear, Patch, Attention, FirstDecoder, SecondDecoder };

inline Kernel select(const v02::Dispatch& op) {
    const auto& s = op.step;
    const auto* p = s.p;
    const auto* inputs = op.sources;
    if ((inputs[0].offset | inputs[1].offset | inputs[2].offset | op.output) & 15)
        return Kernel::Generic;
    if (s.op == 9) {
        constexpr int attention[] = {192, 192, 12, 12, 32, 0, 0};
        return std::equal(attention, attention + 7, p) ? Kernel::Attention : Kernel::Generic;
    }
    if (inputs[0].weight || !inputs[1].weight || !inputs[2].weight)
        return Kernel::Generic;
    if (s.op == 3 && p[0] == 192 &&
        ((p[1] == 384 && (p[2] == 384 || p[2] == 1536)) || (p[1] == 1536 && p[2] == 384)))
        return Kernel::Linear;
    if (s.op != 7) return Kernel::Generic;
    // H, W, output H/W, input/output channels, filter, stride, padding, groups, transpose.
    constexpr int patch[]  = {256,192,16,12,  3,384,16,16,16,16,2,2,1,0};
    constexpr int first[]  = { 16, 12,32,24,384,256, 4, 4, 2, 2,1,1,1,1};
    constexpr int second[] = { 32, 24,64,48,256,256, 4, 4, 2, 2,1,1,1,1};
    if (std::equal(patch, patch + 14, p)) return Kernel::Patch;
    if (std::equal(first, first + 14, p)) return Kernel::FirstDecoder;
    if (std::equal(second, second + 14, p)) return Kernel::SecondDecoder;
    return Kernel::Generic;
}

using Encoder = id<MTLComputeCommandEncoder>;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;

class Projections {
    std::atomic<uint64_t> completed{0};
    std::vector<Kernel> schedule;
    Pipeline linear = nil, attention = nil, patch = nil;
    Pipeline pad = nil, first = nil, second = nil;
    Buffer scratch = nil;

    static Pipeline compile(tfmetal::Context& ctx, NSString* name, unsigned threads = 128) {
        auto state = tfmetal::make_pipeline(ctx, name);
        if (!state || state.threadExecutionWidth != 32 || state.maxTotalThreadsPerThreadgroup < threads)
            throw std::runtime_error("ViTPose FP32 pipeline unavailable: " + std::string(name.UTF8String) + " " + ctx.last_error);
        return state;
    }

    void stage(Encoder enc, const v02::Dispatch& op, Buffer arena, bool patches) {
        [enc setComputePipelineState:(patches ? patch : pad)];
        [enc setBuffer:arena offset:op.sources[0].offset atIndex:0];
        [enc setBuffer:scratch offset:0 atIndex:1];
        const auto* p = op.step.p;
        if (!patches) [enc setBytes:&op.step length:sizeof(op.step) atIndex:2];
        // One packed RGB triplet per patch pixel or a float4 per padded position.
        const int threads = patches ? 192 * 256 : (p[0] + 2) * (p[1] + 2) * (p[4] / 4);
        [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

public:
    static constexpr const char* source = shaders;

    void record(uint64_t count) { completed.fetch_add(count, std::memory_order_relaxed); }
    uint64_t completed_steps() const { return completed.load(std::memory_order_relaxed); }

    void initialize(tfmetal::Context& ctx, const v02::Plan& plan) {
        for (const auto& op : plan.dispatches) schedule.push_back(select(op));
        auto uses = [&](Kernel k) { return std::find(schedule.begin(), schedule.end(), k) != schedule.end(); };
        if (uses(Kernel::Linear) || uses(Kernel::Patch)) linear = compile(ctx, @"vp_tiled_32x64");
        if (uses(Kernel::Attention)) attention = compile(ctx, @"vp_attention_192x32", 32);
        if (uses(Kernel::Patch)) patch = compile(ctx, @"vp_patch_f32");
        if (uses(Kernel::FirstDecoder)) first = compile(ctx, @"vp_deconv_f32");
        if (uses(Kernel::SecondDecoder)) second = compile(ctx, @"vp_dc2_f32");
        if (first || second) pad = compile(ctx, @"vp_pad_f32");
        if (patch || pad) {
            // The second padded decoder input is larger than both other layouts.
            constexpr size_t bytes = 34 * 26 * 256 * sizeof(float);
            scratch = [ctx.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
            if (!scratch) throw std::runtime_error("ViTPose scratch allocation failed");
        }
    }

    bool encode(Encoder enc, size_t index, const v02::Dispatch& op, Buffer arena, Buffer weights) {
        if (schedule.empty() || schedule[index] == Kernel::Generic) return false;
        const auto kind = schedule[index];
        const bool decoder = kind == Kernel::FirstDecoder || kind == Kernel::SecondDecoder;
        const bool staged = decoder || kind == Kernel::Patch;
        if (staged) stage(enc, op, arena, !decoder);
        const auto state = kind == Kernel::Attention ? attention :
                           kind == Kernel::FirstDecoder ? first :
                           kind == Kernel::SecondDecoder ? second : linear;
        [enc setComputePipelineState:state];
        for (unsigned j = 0; j < 3; ++j) {
            const auto ref = op.sources[j];
            const bool temp = staged && j == 0;
            [enc setBuffer:(temp ? scratch : (ref.weight ? weights : arena)) offset:(temp ? 0 : ref.offset) atIndex:j];
        }
        [enc setBuffer:arena offset:op.output atIndex:3];
        if (kind == Kernel::Attention) {
            [enc dispatchThreadgroups:MTLSizeMake(192 / 8 * 12, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            auto step = op.step;
            if (kind == Kernel::Patch) step = {3, step.count, {192, 768, 384}};
            if (kind != Kernel::SecondDecoder) [enc setBytes:&step length:sizeof(step) atIndex:4];
            const auto grid = decoder ? MTLSizeMake(4, step.p[3], 2) : MTLSizeMake(step.p[2] / 64, 6, 1);
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return true;
    }
};
} // namespace pose
