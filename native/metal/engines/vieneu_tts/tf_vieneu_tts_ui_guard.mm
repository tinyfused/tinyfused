// SPDX-License-Identifier: MIT
// Run with the dylib, shared shader, engine shader, and packed weights as arguments.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <dlfcn.h>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Create = void* (*)(const char*, const char*, const char*);
using Destroy = void (*)(void*);
using Error = const char* (*)();
using Prefill = int (*)(void*, const int*, int, const float*, int, int, float*, float*);
using Depth = int (*)(void*, const float*, int, const int*, const float*, int, int, float, float,
                      int, int, int, int, int*, float*, float*);
using Decode = int (*)(void*, const int*, int, int, int, float*);

template <typename T>
T load(void* library, const char* name) {
    auto entry = reinterpret_cast<T>(dlsym(library, name));
    if (!entry) throw std::runtime_error(name);
    return entry;
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Native {
    void* library = nullptr;
    void* engine = nullptr;
    Destroy destroy = nullptr;

    ~Native() {
        if (engine) destroy(engine);
        if (library) dlclose(library);
    }
};
}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            if (argc != 5) throw std::invalid_argument("Expected dylib, common shader, engine shader and weights");
            Native native;
            native.library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
            if (!native.library) throw std::runtime_error(dlerror());
            const auto create = load<Create>(native.library, "tf_vieneu_tts_create");
            native.destroy = load<Destroy>(native.library, "tf_vieneu_tts_destroy");
            const auto last_error = load<Error>(native.library, "tf_vieneu_tts_last_error");
            const auto prefill = load<Prefill>(native.library, "tf_vieneu_tts_prefill");
            const auto depth = load<Depth>(native.library, "tf_vieneu_tts_depth");
            const auto decode = load<Decode>(native.library, "tf_vieneu_tts_decode");
            native.engine = create(argv[2], argv[3], argv[4]);
            if (!native.engine) throw std::runtime_error(last_error());

            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            NSError* error = nil;
            id<MTLLibrary> library = [device newLibraryWithSource:
                @"#include <metal_stdlib>\nusing namespace metal;\n"
                @"kernel void probe(device float* out, uint i [[thread_position_in_grid]]) {\n"
                @"  out[i] = fma(out[i], 0.25f, float(i));\n}\n"
                options:nil error:&error];
            if (!library) throw std::runtime_error(error.localizedDescription.UTF8String);
            id<MTLComputePipelineState> probe = [device newComputePipelineStateWithFunction:
                [library newFunctionWithName:@"probe"] error:&error];
            if (!probe) throw std::runtime_error(error.localizedDescription.UTF8String);
            id<MTLCommandQueue> queue = [device newCommandQueue];
            id<MTLBuffer> data = [device newBufferWithLength:4096 * sizeof(float) options:MTLResourceStorageModeShared];
            if (!queue || !data) throw std::runtime_error("Could not allocate UI probe");
            std::fill_n(static_cast<float*>(data.contents), 4096, 0.0f);

            constexpr int n_prompt = 13, n_audio = 6, samples = 240;
            std::array<int, n_prompt * 17> prompt;
            prompt.fill(1024);
            const int text[n_prompt] = {16, 3, 242, 62, 151, 108, 193, 90, 137, 123, 128, 100, 4};
            for (int i = 0; i < n_prompt; ++i) prompt[i * 17] = text[i];

            const auto run = [&] {
                std::array<float, 768> hidden;
                std::array<float, 419> logits;
                std::array<float, 16> draws{};
                std::array<int, n_audio * 16> codes;
                std::vector<float> pcm(n_audio * 7680);
                if (prefill(native.engine, prompt.data(), n_prompt, nullptr, 2, 1, hidden.data(), logits.data()))
                    return false;
                for (int i = 0; i < n_audio; ++i)
                    if (depth(native.engine, nullptr, 5, nullptr, draws.data(), 1, 25, 0.8f, 0.95f,
                              2, 0, 1, int(i + 1 < n_audio), codes.data() + i * 16, nullptr, logits.data()))
                        return false;
                return !decode(native.engine, codes.data(), n_audio, 0, 1, pcm.data());
            };
            if (!run()) throw std::runtime_error(last_error());

            std::atomic<bool> stop{false};
            std::atomic<int> runs{0}, failures{0};
            std::thread worker([&] {
                while (!stop.load()) {
                    if (run()) ++runs;
                    else { ++failures; break; }
                }
            });
            std::vector<double> times;
            times.reserve(samples);
            int drops = 0, errors = 0;
            const auto start = Clock::now();
            const auto frame = std::chrono::duration<double>(1.0 / 60.0);
            for (int i = 0; i < samples; ++i) {
                std::this_thread::sleep_until(start + i * frame);
                @autoreleasepool {
                    const auto sent = Clock::now();
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoder];
                    [encoder setComputePipelineState:probe];
                    [encoder setBuffer:data offset:0 atIndex:0];
                    [encoder dispatchThreadgroups:MTLSizeMake(32, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [encoder endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    times.push_back(elapsed(sent));
                    drops += Clock::now() > start + (i + 1) * frame;
                    errors += cb.status != MTLCommandBufferStatusCompleted;
                }
            }
            stop = true;
            worker.join();
            std::sort(times.begin(), times.end());
            std::printf("%s frames=%d syntheses=%d errors=%d drops=%d p50_ms=%.3f p95_ms=%.3f "
                        "p99_ms=%.3f max_ms=%.3f\n", device.name.UTF8String, samples, runs.load(),
                        errors + failures.load(), drops, times[samples / 2], times[samples * 95 / 100],
                        times[samples * 99 / 100], times.back());
            return drops || errors || failures || times.back() >= 4.0;
        } catch (const std::exception& error) {
            std::fprintf(stderr, "%s\n", error.what());
            return 1;
        }
    }
}
