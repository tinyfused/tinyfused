// SPDX-License-Identifier: MIT
#pragma once

#include "tf_surya_rec2.h"

namespace {
constexpr char kRecMetalPreamble[] = R"MSL(
#define SR_FN inline
#define SR_RW device
#define SR_RO device const
#define SR_INF INFINITY
#define SR_BITS(v) as_type<uint>(v)
#define SR_MAX max
#define SR_EXP precise::exp
#define SR_SUM simd_sum
#define SR_ERF tfc_erf
#define SR_GELU_TANH tfc_gelu_tanh
)MSL";

constexpr char kRecMetalEntry[] = R"MSL(
kernel void surya_rec_rows(device char* arena [[buffer(0)]], device const char* weights [[buffer(1)]],
    constant RecOp& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    sr_rows(arena, weights, p, int(i));
}
kernel void surya_rec_attention(device char* arena [[buffer(0)]], device const char* weights [[buffer(1)]],
    constant RecOp& p [[buffer(2)]], constant int& pos [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    sr_attention(arena, weights, p, int(group), int(lane), pos, -1, 0);
}
kernel void surya_rec_split(device char* arena [[buffer(0)]], device const char* weights [[buffer(1)]],
    constant RecOp& p [[buffer(2)]], constant int& pos [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const int keys = (p.flags & 1) ? pos + 1 : p.keys;
    sr_attention(arena, weights, p, int(group.x), int(lane), pos, int(group.y), (keys + 127) / 128);
}
kernel void surya_rec_merge(device char* arena [[buffer(0)]], constant RecOp& p [[buffer(2)]],
    constant int& pos [[buffer(3)]], uint head [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]) {
    const int keys = (p.flags & 1) ? pos + 1 : p.keys, chunks = (keys + 127) / 128;
    const device float* part = (const device float*)(arena + p.workspace) + head * chunks * 66;
    float peak = -INFINITY, den = 0.0f, num = 0.0f;
    for (int i = 0; i < chunks; ++i) peak = max(peak, part[i * 66 + 64]);
    for (int i = 0; i < chunks; ++i) {
        const device float* s = part + i * 66;
        const uint mass_bits = as_type<uint>(s[65]);
        if (sr_nan_bits(mass_bits)) { den = s[65]; num = s[65]; break; }
        if (s[65] > 0.0f) {
            const float m = precise::exp(s[64] - peak);
            den = fma(s[65], m, den);
            num = fma(s[d], m, num);
        }
    }
    ((device half*)(arena + p.dst))[head * 64 + d] = half(den == 0 ? 0.0f : num / den);
}
)MSL";

struct Recognition {
    tfmetal::Context ctx;
    tfmetal::MappedWeights weights;
    id<MTLBuffer> arena = nil, zero = nil;
    id<MTLComputePipelineState> rows = nil, attention = nil, split = nil, merge = nil;
    id<MTLComputePipelineState> layer_norm = nil, rms_norm = nil, scatter = nil, cast = nil;
    id<MTLComputePipelineState> gemm[2][2] = {};
    int capacity = 0, vocab = 0, position = 0, batch = 0;

    ~Recognition() {
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    bool init(const char* path, const char* shader, size_t bytes, size_t zero_bytes) {
        std::string source;
        if (!tfmetal::read_text_file(shader, source, error) ||
            !tfmetal::init_context(ctx, source + "\n" + kRecMetalPreamble + kSuryaRecTypes + kSuryaRecShaders + kRecMetalEntry) ||
            !tfmetal::mmap_weights(ctx, path, weights)) {
            if (!ctx.last_error.empty()) error = ctx.last_error;
            return false;
        }
        if (!reserve(bytes, zero_bytes)) return false;
        auto pipe = [&](NSString* name) { return tfmetal::make_pipeline(ctx, name); };
        rows = pipe(@"surya_rec_rows"); attention = pipe(@"surya_rec_attention");
        split = pipe(@"surya_rec_split"); merge = pipe(@"surya_rec_merge");
        layer_norm = pipe(@"fused_residual_layernorm_f32_to_f16");
        rms_norm = pipe(@"fused_residual_rmsnorm_f32_to_f16");
        scatter = pipe(@"fused_qkv_rope_kv_scatter_f16");
        cast = pipe(@"cast_f32_to_f16_v4");
        for (int tile = 0; tile < 2; ++tile) for (int fp32 = 0; fp32 < 2; ++fp32) {
            const int epilogue = fp32 ? 5 : 0;
            const bool has_bias = false;
            gemm[tile][fp32] = tfmetal::make_pipeline(ctx, tile ? @"gemm_sg_f16_32x64" : @"gemm_sg_f16_16x32",
                                                      &epilogue, 1, &has_bias, 1, 1, 0);
            if (!gemm[tile][fp32]) { error = ctx.last_error; return false; }
        }
        if (!rows || !attention || !split || !merge || !layer_norm || !rms_norm || !scatter || !cast) {
            error = ctx.last_error;
            return false;
        }
        return true;
    }

    // Leaves the engine as it was when there is no room. No command buffer is in flight between calls.
    bool reserve(size_t bytes, size_t zeros) {
        id<MTLBuffer> scratch = [ctx.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> residual = [ctx.device newBufferWithLength:zeros options:MTLResourceStorageModeShared];
        if (!scratch || !residual) { error = "Metal Surya recognition scratch allocation failed"; return false; }
        std::memset(residual.contents, 0, residual.length);
        arena = scratch;
        zero = residual;
        position = 0;
        return true;
    }

    void encode(id<MTLComputeCommandEncoder> e, const RecOp& p, int pos) {
        const auto grid = [](NSUInteger x, NSUInteger y = 1, NSUInteger z = 1) { return MTLSizeMake(x, y, z); };
        switch (p.code) {
            case RecGemm: {
                const int rows = rec_rows(p);
                const bool tile = rows >= 24 && p.cols >= 48;
                const int m = tile ? 32 : 16, n = tile ? 64 : 32;
                const struct { int rows, cols, inner; float scale; } params{rows, p.cols, p.inner, 1};
                [e setComputePipelineState:gemm[tile][p.flags]];
                [e setBuffer:arena offset:p.x atIndex:0];
                [e setBuffer:weights.buf offset:p.w atIndex:1];
                [e setBuffer:zero offset:0 atIndex:2];
                [e setBuffer:arena offset:p.dst atIndex:3];
                [e setBytes:&params length:sizeof(params) atIndex:4];
                [e dispatchThreadgroups:grid((p.cols + n - 1) / n, (rows + m - 1) / m)
                     threadsPerThreadgroup:grid(tile ? 128 : 64)];
                return;
            }
            case RecLayerNorm:
            case RecRmsNorm: {
                const bool bias = p.code == RecLayerNorm;
                const tfmetal::FusedNormParams params{rec_rows(p), p.cols, p.alpha, bias};
                [e setComputePipelineState:bias ? layer_norm : rms_norm];
                [e setBuffer:arena offset:p.x atIndex:0];
                [e setBuffer:zero offset:0 atIndex:1];
                [e setBuffer:weights.buf offset:p.w atIndex:2];
                [e setBuffer:weights.buf offset:(bias ? p.b : p.w) atIndex:3];
                [e setBuffer:arena offset:p.x atIndex:4];
                [e setBuffer:arena offset:p.dst atIndex:5];
                [e setBytes:&params length:sizeof(params) atIndex:6];
                [e dispatchThreadgroups:grid(rec_rows(p)) threadsPerThreadgroup:grid(p.cols >= 768 ? 256 : 128)];
                return;
            }
            case RecScatter: {
                const tfmetal::QkvRopeParams params{p.batch, p.rows, p.hq, p.hkv, p.dim, p.dim, p.cap, pos, 0, p.alpha};
                const unsigned units = p.dim % 4 == 0 ? p.dim / 4 : p.dim / 2;
                [e setComputePipelineState:scatter];
                [e setBuffer:arena offset:p.x atIndex:0];
                [e setBuffer:arena offset:p.dst atIndex:1];
                [e setBuffer:arena offset:p.r atIndex:2];
                [e setBuffer:arena offset:p.b atIndex:3];
                [e setBytes:&params length:sizeof(params) atIndex:4];
                [e dispatchThreads:grid(units, p.hq + 2 * p.hkv, rec_rows(p))
                     threadsPerThreadgroup:grid(units, 4)];
                return;
            }
            case RecCast:
                [e setComputePipelineState:cast];
                [e setBuffer:arena offset:p.x atIndex:0];
                [e setBuffer:arena offset:p.dst atIndex:1];
                [e setBytes:&p.count length:sizeof(p.count) atIndex:2];
                [e dispatchThreads:grid((p.count + 3) / 4) threadsPerThreadgroup:grid(128)];
                return;
            default:
                break;
        }
        const bool attn = p.code == RecAttention || p.code == RecSwinAttn;
        const bool split_decode = p.code == RecAttention && rec_split_attention(p);
        [e setComputePipelineState:split_decode ? split : attn ? attention : rows];
        [e setBuffer:arena offset:0 atIndex:0];
        [e setBuffer:weights.buf offset:0 atIndex:1];
        [e setBytes:&p length:sizeof(p) atIndex:2];
        if (attn) [e setBytes:&pos length:sizeof(pos) atIndex:3];
        if (split_decode) {
            const int keys = p.flags & 1 ? pos + 1 : p.keys;
            [e dispatchThreadgroups:grid(p.batch * p.hq, (keys + 127) / 128) threadsPerThreadgroup:grid(32)];
            [e setComputePipelineState:merge];
            [e dispatchThreadgroups:grid(p.batch * p.hq) threadsPerThreadgroup:grid(64)];
        } else if (attn) {
            [e dispatchThreadgroups:grid(p.count) threadsPerThreadgroup:grid(32)];
        } else {
            [e dispatchThreads:grid(p.count) threadsPerThreadgroup:grid(128)];
        }
    }

    bool run(int mode, const RecOp* plan, int count, const RecIo& io, const void* input,
             const float* context, float* output) {
        int pos = 0;
        if (!rec_check_forward(mode, plan, count, io, input, context, output, capacity, vocab, position, batch,
                               arena.length, weights.raw_size, zero.length, pos, error)) return false;
        if (mode != RecLine) position = 0;
        auto* scratch = static_cast<char*>(arena.contents);
        std::memcpy(scratch + io.input, input, size_t(io.input_count) * 4);
        if (io.context_count) std::memcpy(scratch + io.context, context, size_t(io.context_count) * 4);
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) { error = "Unable to begin Surya recognition command buffer"; return false; }
        for (int i = 0; i < count; ++i) encode(enc, plan[i], pos);
        [enc endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        if (tfmetal::cb_failed(cb, error)) return false;
        std::memcpy(output, scratch + io.output, size_t(io.output_count) * 4);
        if (mode != RecLine) { position = pos + io.input_count / io.batch; batch = io.batch; }
        return true;
    }
};
}

extern "C" {
void* tf_surya_rec_create(const char* path, const char* shader, size_t bytes, size_t zero_bytes,
                          int capacity, int vocab, int use_graph) {
    @autoreleasepool {
        try {
            if (!rec_check_create(path, shader, bytes, zero_bytes, capacity, vocab, error)) return nullptr;
            auto e = std::make_unique<Recognition>();
            e->capacity = capacity; e->vocab = vocab;
            return e->init(path, shader, bytes, zero_bytes) ? e.release() : nullptr;
        } catch (const std::exception& e) { error = e.what(); return nullptr; }
    }
}

int tf_surya_rec_forward(void* engine, int mode, const RecOp* plan, int count, const RecIo* io,
                         const void* input, const float* context, float* output) {
    @autoreleasepool {
        auto* e = static_cast<Recognition*>(engine);
        if (!e || !io) { error = "Missing Surya recognition engine or I/O"; return -1; }
        try { return e->run(mode, plan, count, *io, input, context, output) ? 0 : -1; }
        catch (const std::exception& ex) { if (mode != RecLine) e->position = 0; error = ex.what(); return -1; }
    }
}

int tf_surya_rec_reserve(void* engine, size_t bytes, size_t zero_bytes) {
    @autoreleasepool {
        auto* e = static_cast<Recognition*>(engine);
        if (!e || !rec_check_scratch(bytes, zero_bytes)) { error = "Invalid Surya recognition workspace"; return -1; }
        return e->reserve(bytes, zero_bytes) ? 0 : -1;
    }
}

int tf_surya_rec_graph_active(void*) { return 0; }
void tf_surya_rec_destroy(void* engine) { @autoreleasepool { delete static_cast<Recognition*>(engine); } }
}
