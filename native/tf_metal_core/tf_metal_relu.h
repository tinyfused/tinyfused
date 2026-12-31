// SPDX-License-Identifier: MIT
#pragma once
#import "tf_metal_pick.h"

namespace tfmetal {

// Must match tf_metal_relu.metal, which needs tf_metal_blocks.metal and tf_metal_step.metal before it.
struct ReluParams { int M, F, D; };

// The feed-forward layers y = max(0, x W1^T), out = y W2^T of a model without the work that the zeros of y make needless, see
// tf_metal_relu.metal. They keep W2 turned and, for layers that see a few rows at a time, a copy of W1 with 8 bits a weight.
// Without the memory for them init says no and the engine goes on with the full products.
struct ReluLayers {
    struct Layer { NSUInteger w1, w2; bool few; }; // W1[F, D] and W2[D, F] in the weights, both FP16. w1 only for encode
    static constexpr int kFew = 4;
    Context* ctx = nullptr;
    int F = 0, D = 0;
    std::vector<Layer> layers;
    id<MTLBuffer> W = nil, turned = nil, Q = nil, unit = nil, live = nil;
    id<MTLComputePipelineState> p_in[kFew] = {nil}, p_live = nil, p_out[2][4] = {};

    // Runs a pass on the queue of the context and waits for it.
    bool init(Context& context, id<MTLBuffer> weights, const std::vector<Layer>& all, int values, int channels) {
        if (all.empty() || values % 256 != 0 || values > 65536 || channels % 64 != 0) return false;
        ctx = &context; W = weights; F = values; D = channels; layers = all;
        const NSUInteger n = all.size(), one = (NSUInteger)F * D;
        bool few = false;
        for (Layer& l : layers) few |= l.few &= D % 128 == 0 && D <= 768; // more channels do not fit in the registers
        auto alloc = [&](NSUInteger bytes) { return [context.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate]; };
        id<MTLBuffer> rows = alloc(n * one * 2);
        if (few) { Q = alloc(n * one); unit = alloc(n * F * 8); }
        id<MTLComputePipelineState> turn = make_pipeline(context, @"relu_turn_f16"), pack = make_pipeline(context, @"pick_pack_f16"), error = make_pipeline(context, @"pick_error_f16");
        p_live = make_pipeline(context, @"relu_live_f16");
        if (!rows || (few && (!Q || !unit)) || !turn || !pack || !error || !p_live) return false;
        id<MTLCommandBuffer> cb = [context.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        const ReluParams p { 0, F, D };
        const PickParams shape { F, D, 0, F / 32, 0, 0, 1.0f };
        for (NSUInteger i = 0; i < n; ++i) {
            [e setComputePipelineState:turn];
            [e setBuffer:W offset:layers[i].w2 atIndex:0];
            [e setBuffer:rows offset:i * one * 2 atIndex:1];
            [e setBytes:&p length:sizeof(p) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)D, (NSUInteger)F, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            if (!layers[i].few) continue;
            for (id<MTLComputePipelineState> step : {pack, error}) {
                [e setComputePipelineState:step];
                [e setBuffer:W offset:layers[i].w1 atIndex:0];
                [e setBuffer:Q offset:i * one atIndex:1];
                [e setBuffer:unit offset:i * F * 8 atIndex:2];
                [e setBytes:&shape length:sizeof(shape) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)shape.blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        }
        [e endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
        turned = rows;
        return true;
    }

    id<MTLComputePipelineState> first(int M) {
        id<MTLComputePipelineState> __strong& p = p_in[M - 1];
        const int consts[] = { M, D / 128 };
        if (!p) p = make_pipeline(*ctx, @"relu_in_f16", consts, 2, nullptr, 0, 0, 43);
        return p;
    }
    // Few rows need several SIMD groups for each tile to have enough loads on their way, many rows have enough tiles.
    static int tile(int M) { return M <= 8 ? 0 : M <= 132 ? 1 : M <= 264 ? 2 : 3; }
    id<MTLComputePipelineState> second(int M, bool add) {
        static NSString* const names[] = { @"relu_out_4x8", @"relu_out_8x4", @"relu_out_8x2", @"relu_out_8x1" };
        id<MTLComputePipelineState> __strong& p = p_out[add][tile(M)];
        if (!p) p = make_pipeline(*ctx, names[tile(M)], nullptr, 0, &add, 1, 45);
        return p;
    }

    // Whether everything for M rows is there. Asked before the first dispatch, so that a no leaves no trace in the pass.
    bool ready(int M, bool add) {
        const NSUInteger bits = (NSUInteger)(M + 7) / 8 * (NSUInteger)(F / 32) * 4;
        if (!turned || M < 1) return false;
        if (live.length < bits) live = [ctx->device newBufferWithLength:bits options:MTLResourceStorageModePrivate];
        const id<MTLComputePipelineState> sum = second(M, add);
        return live && sum && sum.staticThreadgroupMemoryLength + list_bytes() <= ctx->device.maxThreadgroupMemoryLength;
    }

    // out += (FP32) or out = (FP16) max(0, X W1^T) W2^T for the M rows of X in FP16. y is room for M * F values in FP16.
    // False: the full products must run.
    bool encode(id<MTLComputeCommandEncoder> e, M4Gemm& m4, int layer, id<MTLBuffer> X, int M, id<MTLBuffer> y, id<MTLBuffer> out, bool add) {
        if (!ready(M, add)) return false;
        const Layer& own = layers[(size_t)layer];
        if (M > kFew || !own.few)
            return m4.encode(e, X, 0, W, own.w1, nil, 0, false, y, 0, M, F, D, M4_EPI_RELU) && encode_second(e, layer, y, M, out, add);
        if (!first(M)) return false;
        const ReluParams p { M, F, D };
        const NSUInteger blocks = (NSUInteger)F / 32;
        [e setComputePipelineState:first(M)];
        [e setBuffer:X offset:0 atIndex:0];
        [e setBuffer:Q offset:(NSUInteger)layer * F * D atIndex:1];
        [e setBuffer:unit offset:(NSUInteger)layer * F * 8 atIndex:2];
        [e setBuffer:W offset:own.w1 atIndex:3];
        [e setBuffer:y offset:0 atIndex:4];
        [e setBuffer:live offset:0 atIndex:5];
        [e setBytes:&p length:sizeof(p) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        encode_sum(e, layer, y, p, out, add);
        return true;
    }

    // Only the second product, for any y[M, F] in FP16 that is mostly zeros.
    bool encode_second(id<MTLComputeCommandEncoder> e, int layer, id<MTLBuffer> y, int M, id<MTLBuffer> out, bool add) {
        if (!ready(M, add)) return false;
        const ReluParams p { M, F, D };
        [e setComputePipelineState:p_live];
        [e setBuffer:y offset:0 atIndex:0];
        [e setBuffer:live offset:0 atIndex:1];
        [e setBytes:&p length:sizeof(p) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(F / 32), (NSUInteger)(M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        encode_sum(e, layer, y, p, out, add);
        return true;
    }

private:
    NSUInteger list_bytes() const { return (NSUInteger)F * 2; } // of threadgroup memory for the numbers of the live values

    void encode_sum(id<MTLComputeCommandEncoder> e, int layer, id<MTLBuffer> y, const ReluParams& p, id<MTLBuffer> out, bool add) {
        static constexpr int outputs[] = { 32, 64, 64, 64 }, groups[] = { 8, 4, 2, 1 };
        const int t = tile(p.M);
        [e setComputePipelineState:second(p.M, add)];
        [e setBuffer:y offset:0 atIndex:0];
        [e setBuffer:live offset:0 atIndex:1];
        [e setBuffer:turned offset:(NSUInteger)layer * F * D * 2 atIndex:2];
        [e setBuffer:out offset:0 atIndex:3];
        [e setBytes:&p length:sizeof(p) atIndex:4];
        [e setThreadgroupMemoryLength:list_bytes() atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(D / outputs[t]), (NSUInteger)(p.M + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)(32 * groups[t]), 1, 1)];
    }
};

} // namespace tfmetal
