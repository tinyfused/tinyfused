// SPDX-License-Identifier: MIT
// Fixed Buffalo L schedule. The older tf_if_* plan still serves normalized embeddings and SCRFD.
#pragma once
#include "tf_arcface_shaders.h"
#include <map>
#include <vector>

namespace arcface {
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
struct Step {
    Pipeline pipeline;
    std::vector<Buffer> args;
    MTLSize grid;
    unsigned threads;
};

struct Weights {
    const unsigned char* data;
    size_t left;

    Buffer take(id<MTLDevice> device, size_t count) {
        size_t bytes = count * sizeof(float);
        if (!data || bytes > left)
            throw std::invalid_argument("Truncated ArcFace weights");
        Buffer b = [device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
        if (!b)
            throw std::bad_alloc();
        data += bytes;
        left -= bytes;
        return b;
    }
};

inline MTLSize grid(NSUInteger x, NSUInteger y = 1, NSUInteger z = 1) { return MTLSizeMake(x, y, z); }

class Plan {
    tfmetal::Context ctx;
    std::vector<Step> steps;
    std::map<std::pair<std::string, std::vector<int>>, Pipeline> pipelines;
    Buffer input, output, features, branch, next, tiles, products;

    Buffer allocate(size_t size, MTLResourceOptions mode = MTLResourceStorageModePrivate) {
        Buffer b = [ctx.device newBufferWithLength:size * sizeof(float) options:mode];
        if (!b)
            throw std::bad_alloc();
        return b;
    }

    void pass(NSString* name, std::vector<int> constants, std::vector<Buffer> args, MTLSize size,
              unsigned threads = 128) {
        auto& pipeline = pipelines[{std::string(name.UTF8String), constants}];
        if (!pipeline) {
            pipeline = tfmetal::make_pipeline(ctx, name, constants.data(), int(constants.size()));
            if (!pipeline)
                throw std::runtime_error(ctx.last_error);
            if (pipeline.threadExecutionWidth != 32 || pipeline.maxTotalThreadsPerThreadgroup < threads)
                throw std::runtime_error("Unsupported ArcFace SIMD width");
        }
        steps.push_back({pipeline, std::move(args), size, threads});
    }

    void convolution(Weights& w, int h, int k, int n, bool first) {
        const bool early = k <= 128;
        const int edge = early ? 4 : 2;
        const int planes = early ? 36 : 16;
        const int side = (h + edge - 1) / edge;
        const int rows = (h >= 56 || k == 512) ? 16 : 8;
        const int m = (side * side + rows - 1) / rows * rows;
        const int lanes = early ? 1 : 4;
        const bool panel = k == 256;
        auto src = first ? features : branch;
        // The second input transform is identity before Winograd.
        auto scale = first ? w.take(ctx.device, k) : src;
        auto shift = first ? w.take(ctx.device, k) : src;
        pass(early ? @"enter4" : @"enter2", {h, k / lanes, m, first}, {src, scale, shift, tiles},
             grid(m * k / lanes));
        NSString* kernel = panel ? @"panel" : rows == 16 ? @"wide" : @"small";
        pass(kernel, {0, 0, 0, 0, m, n, k}, {tiles, w.take(ctx.device, planes * k * n), products},
             grid(panel ? n / 2 : n, m / rows, planes), 32);
        auto other = first ? w.take(ctx.device, n) : features;
        pass(early ? @"leave4" : @"leave2", {h, n / lanes, m, first},
             {products, other, w.take(ctx.device, n), first ? branch : next},
             grid(side * side * n / lanes));
    }

    void reduce(Weights& w, int h, int previous, int n) {
        const int k = 9 * n + previous;
        const std::vector<int> dims = {h, 0, 0, 0, h * h, n, k};
        pass(@"gather", dims, {branch, features, tiles}, grid(h * h * k / 4));
        pass(@"down", dims, {tiles, w.take(ctx.device, k * n), w.take(ctx.device, n), next},
             grid(n, (h * h + 15) / 16), 32);
    }

    void stage(Weights& w, int h, int previous, int n, int blocks) {
        convolution(w, 2 * h, previous, n, true);
        reduce(w, h, previous, n);
        std::swap(features, next);
        for (int i = 1; i < blocks; i++) {
            convolution(w, h, n, n, true);
            convolution(w, h, n, n, false);
            std::swap(features, next);
        }
    }

  public:
    ~Plan() { tfmetal::destroy_context(ctx); }

    void build(Weights w) {
        if (!tfmetal::init_context(ctx, shaders))
            throw std::runtime_error(ctx.last_error);
        input = allocate(112 * 112 * 3, MTLResourceStorageModeShared);
        output = allocate(512, MTLResourceStorageModeShared);
        features = allocate(112 * 112 * 64);
        branch = allocate(112 * 112 * 64);
        next = allocate(56 * 56 * 64);
        tiles = allocate(56 * 56 * 640); // Largest gather exceeds the stem transform.
        products = allocate(36 * 784 * 64);
        pass(@"rgb", {},
             {input, w.take(ctx.device, 27 * 64), w.take(ctx.device, 64), w.take(ctx.device, 64),
              features},
             grid(112 * 112 * 16));
        stage(w, 56, 64, 64, 3);
        stage(w, 28, 64, 128, 4);
        stage(w, 14, 128, 256, 14);
        stage(w, 7, 256, 512, 3);
        pass(@"affine", {}, {features, w.take(ctx.device, 512), w.take(ctx.device, 512), branch},
             grid(25088));
        pass(@"projection", {}, {branch, w.take(ctx.device, 512 * 25088), tiles}, grid(512 * 128));
        pass(@"finish", {},
             {tiles, w.take(ctx.device, 512), w.take(ctx.device, 512), w.take(ctx.device, 512), output},
             grid(512));
        if (w.left)
            throw std::invalid_argument("Unexpected ArcFace weight layout");
    }

    void run(const float* x, float* y) {
        std::memcpy(input.contents, x, input.length);
        auto cb = [ctx.queue commandBuffer];
        auto encoder = [cb computeCommandEncoder];
        if (!encoder)
            throw std::runtime_error("Could not encode ArcFace plan");
        for (const auto& step : steps) {
            [encoder setComputePipelineState:step.pipeline];
            for (unsigned i = 0; i < step.args.size(); ++i)
                [encoder setBuffer:step.args[i] offset:0 atIndex:i];
            [encoder dispatchThreads:step.grid threadsPerThreadgroup:grid(step.threads)];
        }
        [encoder endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        if (tfmetal::cb_failed(cb, ctx.last_error))
            throw std::runtime_error(ctx.last_error);
        std::memcpy(y, output.contents, output.length);
    }
};
} // namespace arcface

extern "C" void* tf_if_arc_create(const unsigned char* weights, size_t bytes) {
    @autoreleasepool {
        try {
            auto plan = std::make_unique<arcface::Plan>();
            plan->build({weights, bytes});
            return plan.release();
        } catch (const std::exception& e) {
            last_error = e.what();
            return nullptr;
        }
    }
}
extern "C" int tf_if_arc_run(void* plan, const float* x, float* y) {
    @autoreleasepool {
        try {
            if (!plan || !x || !y)
                throw std::invalid_argument("Invalid ArcFace input");
            static_cast<arcface::Plan*>(plan)->run(x, y);
            return 0;
        } catch (const std::exception& e) {
            last_error = e.what();
            return -1;
        }
    }
}
extern "C" void tf_if_arc_destroy(void* plan) {
    @autoreleasepool {
        delete static_cast<arcface::Plan*>(plan);
    }
}
