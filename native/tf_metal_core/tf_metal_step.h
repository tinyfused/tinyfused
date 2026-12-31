// SPDX-License-Identifier: MIT
#pragma once
#include "tf_metal_attn.h"
#ifdef __OBJC__

namespace tfmetal {

// Must match tf_metal_step.metal, which explains the fields.
struct StepAttnParams {
    int B, S_q, S_k, H, kv_share, kv_max, q_row, parts, q_pos, is_causal, rel_row, rel_zero, mask_row, has_done;
    float scale;
    int head = 64, kv_row = 64;
};

// The attention of a decoder step (tf_metal_step.metal, which must be part of the library that the two pipelines come from).
struct StepAttention {
    static constexpr int kMaxKeys = 32 * 128;
    id<MTLComputePipelineState> attn = nil, merge = nil;
    id<MTLBuffer> room = nil; // what the parts leave for the merge

    bool takes(int keys) const { return attn && merge && attn.threadExecutionWidth == 32 && keys >= 1 && keys <= kMaxKeys; }

    // Room for the parts of up to `keys` keys. encode() asks for it too, but an engine without a kernel of its own has to ask before its
    // pass begins.
    bool reserve(id<MTLDevice> device, int B, int S_q, int H, int keys) {
        const size_t parts = (size_t)(keys + 127) / 128, bytes = (size_t)B * S_q * H * parts * 264;
        if (parts > 1 && room.length < bytes) room = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        return parts < 2 || room;
    }

    // sp.parts and has_done are set here, and sp.mask_row to S_k where a mask came without it. Buffers that the call leaves out are
    // replaced by `none`, any buffer of 4 bytes or more. false: no such kernel here, and the engine's own must run.
    bool encode(id<MTLComputeCommandEncoder> e, StepAttnParams sp, id<MTLBuffer> none, Bound q, Bound k, Bound v, Bound out,
                Bound rel = {}, Bound mask = {}, Bound done = {}) {
        if (!takes(sp.S_k) || !reserve(e.device, sp.B, sp.S_q, sp.H, sp.S_k)) return false;
        const int nsg = std::min(4, (sp.S_k + 31) / 32);
        sp.parts = (sp.S_k + 127) / 128;
        sp.mask_row = !mask.buf ? 0 : sp.mask_row > 0 ? sp.mask_row : sp.S_k;
        sp.has_done = done.buf ? 1 : 0;
        const size_t sums = (size_t)sp.B * sp.S_q * sp.H * sp.parts * 256;
        id<MTLBuffer> parts = sp.parts > 1 ? room : none;
        const Bound bound[] = {q, k, v, out, {}, rel, mask, done, {parts, 0}, {parts, sp.parts > 1 ? sums : 0}};
        for (NSUInteger i = 0; i < 10; ++i)
            if (i != 4) [e setBuffer:(bound[i].buf ? bound[i].buf : none) offset:bound[i].off atIndex:i];
        [e setBytes:&sp length:sizeof(sp) atIndex:4];
        [e setComputePipelineState:attn];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)sp.parts, (NSUInteger)(sp.S_q * sp.H), (NSUInteger)sp.B)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)(32 * nsg), 1, 1)];
        if (sp.parts > 1) {
            [e setComputePipelineState:merge];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(sp.S_q * sp.H), (NSUInteger)sp.B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        return true;
    }
};

} // namespace tfmetal
#endif
