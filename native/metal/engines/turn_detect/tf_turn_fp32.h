// SPDX-License-Identifier: MIT
#pragma once
#include "tf_metal_core.h"
#include "../../../common/tf_plan.h"
#include "tf_turn_shaders.h"
#include <CommonCrypto/CommonDigest.h>
#include <atomic>
#include <cstring>

namespace smart_turn {
using Schedule = std::vector<v02::Dispatch>;
using Encoder = id<MTLComputeCommandEncoder>;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;

// The prefix proof depends on the entire dataflow, including mask sources,
// arena reuse and the order of the two pooling operations. A different
// layout stays on the validated generic interpreter.
inline bool matches(const v02::Plan& plan) {
    static_assert(sizeof(v02::Dispatch) == 108);
    if (plan.dispatches.size() != 184 || plan.input_bytes != 256001 * sizeof(float) ||
        plan.output_bytes != sizeof(float) || plan.output_offset != 2048256)
        return false;
    constexpr unsigned char expected[] = {
        0x62,0xab,0x00,0xed,0x28,0x90,0x9a,0xfb,0x3a,0xb3,0x5b,0x78,0x5d,0x6d,0x80,0x59,
        0x28,0x3b,0xa9,0x7a,0x44,0x37,0x5b,0xc1,0xc4,0x4a,0x1b,0x4f,0x07,0x62,0x0e,0xcc
    };
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(plan.dispatches.data(), 184 * sizeof(v02::Dispatch), digest);
    return std::equal(std::begin(expected), std::end(expected), digest);
}

struct Prefix {
    static constexpr int length = 256000, frames = 51199;
    int samples, pooled, rows;
    // Rows needed from the first normalization and from each later convolution.
    std::array<int,7> stem;
    int computed;

    static int pooling_length(int valid) {
        // Match Pipecat's (arange(799) * ratio).long() in FP32. Integer
        // ceil(valid * 799 / 256000) includes one extra frame at nine lengths.
        static const auto starts = [] {
            std::array<int,799> offsets{};
            constexpr float ratio = 256000.0f / 799.0f;
            for (int i = 0; i < 799; ++i) offsets[i] = int(float(i) * ratio);
            return offsets;
        }();
        return int(std::lower_bound(starts.begin(), starts.end(), valid) - starts.begin());
    }

    // Samples from `signal` onwards must be zero.
    explicit Prefix(float valid, int signal = length) {
        if (!(valid >= 400 && valid <= length) || valid != float(int(valid)))
            throw std::invalid_argument("Invalid Smart Turn v2 input length");
        samples = int(valid);
        // Seven unpadded convolutions, receptive field 400 and stride 320.
        const int keys = (samples - 400) / 320 + 1;
        pooled = pooling_length(samples);
        rows = std::max(keys, pooled);
        stem[6] = rows;
        for (int i = 5; i >= 0; --i) stem[i] = 2 * stem[i+1] + (i < 4);
        // Frames that see only zeros are equal. Compute one of them.
        computed = std::min(frames, std::max(stem[0], (signal + 4) / 5 + 1));
    }

    static int signal_length(const float* input, int valid) {
        uint32_t bits = 0;
        for (int i = valid; i < length; ++i) {
            uint32_t sample;
            std::memcpy(&sample, input + i, sizeof(sample));
            bits |= sample << 1;
        }
        return bits ? length : valid;
    }

    void apply(const Schedule& original, Schedule& window) const {
        // The time normalization covers all frames, so it receives the number
        // of computed frames and of frames to write.
        window[3].step.count = computed * 512;
        window[4].step.p[2] = computed;
        window[4].step.p[3] = stem[0];
        window[5].step.count = stem[0] * 512;
        for (int i = 1; i < 7; ++i) {
            window[4 + 2*i].step.p[3] = stem[i];
            window[4 + 2*i].step.count = window[5 + 2*i].step.count = stem[i] * 512;
        }
        // Masked features are zero, so the positional convolution can end early.
        window[21].step.p[1] = rows;
        window[21].step.count = (rows + 1) * 768;
        // Attention retains its key stride and reads the original feature
        // mask on the GPU.
        for (size_t i = 18; i <= 172; ++i) {
            if (i == 21) continue;
            auto& step = window[i].step;
            step.count = original[i].step.count / 799 * rows;
            if (step.op == 3 || step.op == 4 || step.op == 9) step.p[0] = rows;
        }
        // The audio_length operation computes ceil(valid * frames / length).
        // Use this clip's exact count for the score mask and the final pool.
        window[173].step.p[1] = samples;
        window[173].step.p[2] = pooled;
        // Do not fetch unwritten hidden states after the full masked softmax.
        window[176].step.p[0] = pooled;
    }
};

// The step before a GELU applies it while the values are in registers. It then
// writes to the GELU's buffer. matches() pins the plan, where that buffer never
// overlaps the input of a matrix product. The time normalization works in place.
constexpr int activated = 15;

inline bool fused(const Schedule& window, size_t i) {
    return window[i].step.op == 6 && window[i-1].step.p[activated];
}

inline void fuse_activations(Schedule& window) {
    for (size_t i = 0; i <= 170; ++i) {
        const auto& next = window[i+1];
        const int op = window[i].step.op;
        if (next.step.op != 6 || next.step.p[0] != 1 || (op != 3 && op != 7 && op != 18)) continue;
        window[i].step.p[activated] = 1;
        window[i].output = next.output;
    }
}

inline Pipeline compile(tfmetal::Context& ctx, NSString* name, unsigned threads) {
    auto state = tfmetal::make_pipeline(ctx, name);
    if (!state || state.threadExecutionWidth != 32 || state.maxTotalThreadsPerThreadgroup < threads)
        throw std::runtime_error("Smart Turn Metal kernel unavailable: " + std::string(name.UTF8String) + " " + ctx.last_error);
    return state;
}

class Kernels {
    Schedule window;
    Pipeline stem = nil, position = nil, projection = nil, attention = nil, time_norm = nil, rows = nil;
    std::atomic<uint64_t> completed{0};

    void reduce(Encoder enc, const v02::Step& step) const {
        const int blocks = step.op == 18 ? 64 : step.op == 4 ? step.p[0] : 1;
        [enc setComputePipelineState:(step.op == 18 ? time_norm : rows)];
        [enc setBytes:&step length:sizeof(step) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(blocks,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    }

    void project(Encoder enc, const v02::Step& step) const {
        const auto* p = step.p;
        // The six strided stem convolutions read overlapping NHWC windows.
        const bool conv = step.op == 7;
        const int m = conv ? p[3] : p[0], n = conv ? p[5] : p[2];
        const int k = conv ? p[7] * p[4] : p[1];
        const int dims[] = {m, n, k, conv ? p[9] * p[4] : k};
        [enc setComputePipelineState:projection];
        [enc setBytes:dims length:sizeof(dims) atIndex:4];
        [enc setBytes:&p[activated] length:sizeof(int) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n/64, (m+31)/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }

public:
    static constexpr const char* source = shaders;
    bool active() const { return !window.empty(); }
    uint64_t completed_steps() const { return completed.load(std::memory_order_relaxed); }
    void record(uint64_t count) { completed.fetch_add(count, std::memory_order_relaxed); }

    void initialize(tfmetal::Context& ctx, const v02::Plan& plan) {
        if (!matches(plan)) return;
        window = plan.dispatches;
        fuse_activations(window);
        stem = compile(ctx, @"td_stem10", 128);
        position = compile(ctx, @"td_position", 64);
        attention = compile(ctx, @"td_attention32", 128);
        projection = compile(ctx, @"td_mma", 128);
        time_norm = compile(ctx, @"v02_time_norm", 256);
        rows = compile(ctx, @"v02_rows", 256);
    }

    const Schedule& schedule(const v02::Plan& plan, const float* input) {
        if (window.empty()) return plan.dispatches;
        const float valid = input[Prefix::length];
        // Prefix rejects an invalid length. Do not index the input with it.
        const bool known = valid >= 0 && valid <= Prefix::length;
        Prefix(valid, known ? Prefix::signal_length(input, int(valid)) : Prefix::length)
            .apply(plan.dispatches, window);
        return window;
    }

    bool encode(Encoder enc, size_t i, const v02::Dispatch& op, Buffer arena, Buffer weights) const {
        if (window.empty()) return false;
        const int code = op.step.op;
        if (code == 6) return fused(window, i);
        const bool reduction = code == 4 || code == 13 || code == 18;
        const bool four = reduction || code == 9;
        if (!four && code != 7 && !(code == 3 && i <= 170)) return false;
        for (unsigned j = 0; j < (four ? 4u : 3u); ++j) {
            const auto ref = op.sources[j];
            [enc setBuffer:(ref.weight ? weights : arena) offset:ref.offset atIndex:j];
        }
        [enc setBuffer:arena offset:op.output atIndex:(four ? 4 : 3)];
        if (reduction) {
            reduce(enc, op.step);
        } else if (i == 3) {
            [enc setComputePipelineState:stem];
            const int windows = (op.step.count / 512 + 3) / 4;
            [enc dispatchThreads:MTLSizeMake(windows*512,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        } else if (i == 21) {
            [enc setComputePipelineState:position];
            const int rows = op.step.p[1];
            [enc setBytes:&rows length:sizeof(rows) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((rows+15)/16,16,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        } else if (code == 9) {
            [enc setComputePipelineState:attention];
            [enc setBytes:&op.step length:sizeof(op.step) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((op.step.p[0]+31)/32,12,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        } else {
            project(enc, op.step);
        }
        return true;
    }
};
} // namespace smart_turn
