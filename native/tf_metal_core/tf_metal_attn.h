// SPDX-License-Identifier: MIT
#pragma once
#include "tf_metal_core.h"
#ifdef __OBJC__
#include <unordered_map>

namespace tfmetal {

// Must match tf_metal_attn.metal, which explains the fields.
struct TiledAttnParams {
    int B, S_q, S_k, H, kv_share, q_row, q_head, q_batch, kv_row, kv_head, kv_batch, q_pos, is_causal, rel_row, rel_zero, has_gate, has_bias, has_table, masks, hide_row;
    float scale;

    // Q, K and V laid out as [b][position][head].
    static TiledAttnParams rows(int B, int S_q, int S_k, int H, int Dh, float scale) {
        const int D = H * Dh;
        return { B, S_q, S_k, H, 1, D, Dh, S_q * D, D, Dh, S_k * D, 0, 0, 0, 0, 0, 0, 0, 0, 0, scale };
    }
    // Q, K and V side by side in rows of 3 * H * Dh, with `bias` for each of the 3 * H * Dh columns or without.
    static TiledAttnParams packed(int B, int S, int H, int Dh, float scale, bool bias) {
        TiledAttnParams p = rows(B, S, S, H, Dh, scale);
        p.q_row = p.kv_row = 3 * H * Dh;
        p.q_batch = p.kv_batch = S * p.kv_row;
        p.has_bias = bias;
        return p;
    }
    // Q in packed QKV rows, K and V in caches of max_steps positions laid out as [b][head][position].
    static TiledAttnParams cached(int B, int S_q, int S_k, int H, int H_kv, int Dh, int max_steps, int q_pos, int is_causal, float scale) {
        const int row = (H + 2 * H_kv) * Dh;
        return { B, S_q, S_k, H, H / H_kv, row, Dh, S_q * row, Dh, max_steps * Dh, H_kv * max_steps * Dh, q_pos, is_causal, 0, 0, 0, 0, 0, 0, 0, scale };
    }
};

struct Bound { id<MTLBuffer> buf = nil; NSUInteger off = 0; };

// Attention of many queries at once (tf_metal_attn.metal, which must be part of the library of ctx).
struct TiledAttention {
    std::unordered_map<int, id<MTLComputePipelineState>> made;

    // Whether there is a kernel for heads of Dh channels in FP16 (or FP32: wide) on this GPU. One query alone is a job for a
    // decoder step.
    static bool takes(const Context& ctx, int Dh, int S_q, bool wide = false) {
        const bool size = wide ? Dh == 64 : Dh == 24 || Dh == 32 || Dh == 40 || Dh == 64 || Dh == 80 || Dh == 128 || Dh == 160;
        return size && S_q > 1 && [ctx.device supportsFamily:MTLGPUFamilyApple7];
    }
    // The pipeline for the options of p, nil (with the reason in ctx) where it cannot be built.
    id<MTLComputePipelineState> pipeline(Context& ctx, int Dh, const TiledAttnParams& p, bool wide = false) {
        const bool on[] = {p.is_causal != 0, p.rel_row > 0, p.has_gate != 0, p.has_bias != 0, p.has_table != 0, p.masks > 0, p.hide_row > 0};
        int key = 2 * Dh + wide;
        for (bool x : on) key = 2 * key + x;
        auto it = made.find(key);
        if (it != made.end()) return it->second;
        id<MTLComputePipelineState> pso = make_pipeline(ctx, [NSString stringWithFormat:@"tiled_attn_hd%d_f%d", Dh, wide ? 32 : 16], nullptr, 0, on, 7, 60);
        if (pso) made[key] = pso;
        return pso;
    }
    // Buffers that the options leave out may be `none`, any buffer of 4 bytes or more.
    static void encode(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> pso, int Dh, const TiledAttnParams& p, Bound q, Bound k, Bound v, Bound out,
                       id<MTLBuffer> none, Bound rel = {}, Bound gate = {}, Bound bias = {}, Bound mask = {}) {
        const Bound bound[] = {q, k, v, out, {}, rel, gate, bias, mask};
        [e setComputePipelineState:pso];
        for (NSUInteger i = 0; i < 9; ++i)
            if (i != 4) [e setBuffer:(bound[i].buf ? bound[i].buf : none) offset:bound[i].off atIndex:i];
        [e setBytes:&p length:sizeof(p) atIndex:4];
        const int queries = Dh > 64 ? 8 : 16;
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((p.S_q + queries - 1) / queries), (NSUInteger)p.H, (NSUInteger)p.B)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
};

} // namespace tfmetal
#endif
