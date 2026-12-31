// SPDX-License-Identifier: MIT
#pragma once
#import "tf_metal_attn.h"

namespace tfmetal {

// to[r] = from[rows[r]] for `count` rows of `bytes` bytes, a multiple of 16. Rows of `to` must not lie in `from`.
inline void take_rows(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> query_rows, Bound from, Bound rows, int count, int bytes, Bound to) {
    const int width = bytes / 16;
    [e setComputePipelineState:query_rows];
    [e setBuffer:from.buf offset:from.off atIndex:0];
    [e setBuffer:rows.buf offset:rows.off atIndex:1];
    [e setBuffer:to.buf offset:to.off atIndex:2];
    [e setBytes:&width length:sizeof(width) atIndex:3];
    [e dispatchThreads:MTLSizeMake((NSUInteger)width, (NSUInteger)count, 1) threadsPerThreadgroup:MTLSizeMake((NSUInteger)std::min(width, 64), 1, 1)];
}

// Must match tf_metal_query.metal.
struct QueryParams { int R, H, Dh, D; float scale; };

// Attention of a few queries to rows whose keys and values nobody else needs, see tf_metal_query.metal, which must be part of the
// library of the context behind tf_metal_blocks.metal.
struct FewQueries {
    static constexpr int kMostKeys = 1000; // of a query: their scores stand in 32 KB of threadgroup memory
    Context* ctx = nullptr;
    id<MTLComputePipelineState> p_turn = nil, p_mix[2] = {nil, nil}, p_values[2] = {nil, nil};
    id<MTLBuffer> U = nil, X = nil;

    // Pipelines for H heads of Dh channels and rows of D channels, for keys that a mask can hide or not. False where this GPU or the
    // shape has none.
    bool init(Context& context, int Dh, int D, bool hides, bool bias) {
        if (Dh % 32 != 0 || D % 32 != 0 || ![context.device supportsFamily:MTLGPUFamilyApple7]) return false;
        ctx = &context;
        p_turn = make_pipeline(context, @"query_turn");
        p_mix[hides] = make_pipeline(context, @"query_mix", nullptr, 0, &hides, 1, 46);
        p_values[bias] = make_pipeline(context, @"query_values", nullptr, 0, &bias, 1, 47);
        return p_turn && p_mix[hides] && p_values[bias];
    }

    // Room for R queries of H heads over rows of D channels. An engine without another way asks for it before its pass begins.
    bool reserve(int R, int H, int D) {
        const NSUInteger bytes = (NSUInteger)R * H * D * 4;
        if (U.length < bytes) {
            U = [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
            X = [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        }
        if (!U || !X) U = X = nil;
        return U != nil;
    }

    // Q[R, H * Dh] in FP16, its keys Wk e and values Wv e + bias of the rows e of E[.., D] in FP16, out[R, H * Dh] in FP16. `keys`
    // has two ints for each query, its first row of E and how many there are, at most `most` for any of them. False without a trace
    // in the pass.
    bool encode(id<MTLComputeCommandEncoder> e, const QueryParams& p, Bound Q, Bound Wk, Bound Wv, Bound bias, Bound E, Bound keys, int most,
                Bound mask, Bound out) {
        const NSUInteger blocks = (NSUInteger)(p.R + 7) / 8, padded = (NSUInteger)(most + 7) / 8 * 8;
        id<MTLComputePipelineState> mix = p_mix[mask.buf != nil], values = p_values[bias.buf != nil];
        if (!p_turn || !mix || !values || p.R < 1 || most < 1 || most > kMostKeys || !reserve(p.R, p.H, p.D)) return false;
        auto run = [&](id<MTLComputePipelineState> pso, std::initializer_list<Bound> bound, MTLSize grid, NSUInteger threads) {
            [e setComputePipelineState:pso];
            NSUInteger i = 0;
            for (const Bound& b : bound) [e setBuffer:(b.buf ? b.buf : U) offset:b.off atIndex:i++];
            [e setBytes:&p length:sizeof(p) atIndex:i];
            [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        };
        run(p_turn, {Q, Wk, {U}}, MTLSizeMake((NSUInteger)p.D / 32, (NSUInteger)p.H, blocks), 32);
        [e setThreadgroupMemoryLength:padded * 32 atIndex:0];
        run(mix, {{U}, E, keys, mask, {X}}, MTLSizeMake((NSUInteger)(p.H + 7) / 8, (NSUInteger)p.R, 1), 256);
        run(values, {{X}, Wv, bias, out}, MTLSizeMake((NSUInteger)p.Dh / 32, (NSUInteger)p.H, blocks), 128);
        return true;
    }
};

} // namespace tfmetal
