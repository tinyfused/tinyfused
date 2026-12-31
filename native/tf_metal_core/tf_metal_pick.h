// SPDX-License-Identifier: MIT
#pragma once
#import "tf_metal_core.h"

namespace tfmetal {

// Must match tf_metal_step.metal, which needs tf_metal_blocks.metal before it.
struct PickParams { int N, K, M, blocks, has_bias, skips; float scale; };

// The next token of a greedy search without the logits of all tokens, see pick_scan_f16 in tf_metal_step.metal. It keeps a copy
// of the output layer with 8 bits a weight. Without the memory for it, or where the layer is so small that it does not pay,
// init says no and the engine goes on with the full product.
struct TokenPicker {
    static constexpr int kTexts = 16; // The full product is as fast for more of them.
    Context* ctx = nullptr;
    id<MTLBuffer> W = nil, Q = nil, unit = nil, upper = nil, block_upper = nil, lower = nil;
    NSUInteger w_off = 0;
    id<MTLComputePipelineState> p_exact = nil, p_scan[4] = {nil};
    PickParams shape {};

    // W[N, K] in FP16. Runs a pass on the queue of the context and waits for it.
    bool init(Context& context, id<MTLBuffer> weights, NSUInteger offset, int N, int K) {
        if (K % 32 != 0 || (size_t)N * K < ((size_t)1 << 21) || offset % 8 != 0) return false;
        ctx = &context; W = weights; w_off = offset;
        shape = { N, K, 0, (N + 31) / 32, 0, 0, 1.0f };
        const size_t blocks = (size_t)shape.blocks;
        auto alloc = [&](size_t bytes) { return [context.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate]; };
        id<MTLBuffer> copy = alloc(blocks * 32 * K);
        unit = alloc(blocks * 32 * 8);
        upper = alloc(kTexts * blocks * 32 * 4);
        block_upper = alloc(kTexts * blocks * 4);
        lower = alloc(kTexts * blocks * 4);
        id<MTLComputePipelineState> pack = make_pipeline(context, @"pick_pack_f16"), error = make_pipeline(context, @"pick_error_f16");
        p_exact = make_pipeline(context, @"pick_exact_f16");
        if (!copy || !unit || !upper || !block_upper || !lower || !pack || !error || !p_exact) return false;
        id<MTLCommandBuffer> cb = [context.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        for (id<MTLComputePipelineState> p : {pack, error}) {
            [e setComputePipelineState:p];
            [e setBuffer:W offset:w_off atIndex:0];
            [e setBuffer:copy offset:0 atIndex:1];
            [e setBuffer:unit offset:0 atIndex:2];
            [e setBytes:&shape length:sizeof(shape) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        [e endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
        Q = copy;
        return true;
    }

    // The scan for M texts: one or two with their own loads, up to 8 or 16 in matrices.
    id<MTLComputePipelineState> scan(int M) {
        id<MTLComputePipelineState> __strong& p = p_scan[M <= 2 ? M - 1 : M <= 8 ? 2 : 3];
        if (!p) p = M <= 2 ? make_pipeline(*ctx, @"pick_scan_f16", &M, 1, nullptr, 0, 0, 40) : make_pipeline(*ctx, M <= 8 ? @"pick_scan_texts_1" : @"pick_scan_texts_2");
        return p;
    }
    // Makes the pipeline, so that encode cannot fail half way.
    bool ready(int M, float scale) { return Q && M >= 1 && M <= kTexts && scale > 0.0f && scan(M); }

    // ids[m] = argmax over n of scale * (X[m] . W[n]) + bias[n] for m < M, X in FP16. Tokens with skip_a[n] or skip_b[n] (one
    // byte each) cannot win. bias and the skips may be nil. False without a trace in the pass: the full product must run.
    bool encode(id<MTLComputeCommandEncoder> e, int M, id<MTLBuffer> X, float scale, id<MTLBuffer> bias, NSUInteger b_off,
                id<MTLBuffer> skip_a, id<MTLBuffer> skip_b, id<MTLBuffer> ids) {
        if (!ready(M, scale)) return false;
        PickParams p = shape;
        p.has_bias = bias ? 1 : 0;
        p.skips = (skip_a ? 1 : 0) | (skip_b ? 2 : 0);
        p.scale = scale;
        p.M = M;
        [e setComputePipelineState:scan(M)];
        [e setBuffer:X offset:0 atIndex:0];
        [e setBuffer:Q offset:0 atIndex:1];
        [e setBuffer:unit offset:0 atIndex:2];
        [e setBuffer:(bias ? bias : unit) offset:(bias ? b_off : 0) atIndex:3];
        [e setBuffer:(skip_a ? skip_a : unit) offset:0 atIndex:4];
        [e setBuffer:(skip_b ? skip_b : unit) offset:0 atIndex:5];
        [e setBuffer:upper offset:0 atIndex:6];
        [e setBuffer:block_upper offset:0 atIndex:7];
        [e setBuffer:lower offset:0 atIndex:8];
        [e setBytes:&p length:sizeof(p) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)p.blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e setComputePipelineState:p_exact];
        [e setBuffer:W offset:w_off atIndex:1];
        [e setBuffer:(bias ? bias : unit) offset:(bias ? b_off : 0) atIndex:2];
        [e setBuffer:upper offset:0 atIndex:3];
        [e setBuffer:block_upper offset:0 atIndex:4];
        [e setBuffer:lower offset:0 atIndex:5];
        [e setBuffer:ids offset:0 atIndex:6];
        [e setBytes:&p length:sizeof(p) atIndex:7];
        const NSUInteger threads = std::min<NSUInteger>(512, p_exact.maxTotalThreadsPerThreadgroup / 32 * 32);
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return true;
    }
};

} // namespace tfmetal
