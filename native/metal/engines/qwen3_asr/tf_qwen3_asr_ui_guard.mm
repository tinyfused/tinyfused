// SPDX-License-Identifier: MIT
// A 60 Hz compute probe on a separate command queue during interactive ASR.
#import "tf_metal_core.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <thread>
#include <vector>

extern "C" {
void* tf_qwen3_asr_create(const char*, const char*, int);
void tf_qwen3_asr_destroy(void*);
const char* tf_qwen3_asr_last_error();
int tf_qwen3_asr_encode(void*, const float*, int, float*, int);
int tf_qwen3_asr_prefill(void*, const int*, int, float*, int);
int tf_qwen3_asr_generate(void*, int, int, const int*, int, int, int, float, float, uint64_t, int, int, int*);
}

namespace {
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

constexpr char source[] = R"(
#include <metal_stdlib>
using namespace metal;
kernel void ui_frame(device float* pixels [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    float x = float(gid) * 0.001f;
    for (int i = 0; i < 4; ++i) x = sin(x) + 0.5f;
    pixels[gid] = x;
}
)";

struct Request {
    std::vector<float> pcm;
    std::vector<int> prompt;

    bool read(const char* path) {
        // Little-endian int32 sample and token counts, followed by float32 PCM and int32 ids.
        int32_t count[2]{};
        std::ifstream file(path, std::ios::binary);
        if (!file.read(reinterpret_cast<char*>(count), sizeof(count)) ||
            count[0] < 160 || count[0] > 16000 * 30 || count[1] < 1 || count[1] > 4096) return false;
        pcm.resize(count[0]);
        prompt.resize(count[1]);
        return bool(file.read(reinterpret_cast<char*>(pcm.data()), pcm.size() * sizeof(float)) &&
                    file.read(reinterpret_cast<char*>(prompt.data()), prompt.size() * sizeof(int)));
    }
};

int run(const char* shader, const char* weights, const char* path, int frames, int format) {
    Request request;
    if (!request.read(path) || frames < 1 || frames > 36000 || format < 0 || format > 3) return 2;
    std::unique_ptr<void, decltype(&tf_qwen3_asr_destroy)> engine(
        tf_qwen3_asr_create(shader, weights, int(request.prompt.size()) + 96), &tf_qwen3_asr_destroy);
    if (!engine) {
        std::fprintf(stderr, "%s\n", tf_qwen3_asr_last_error());
        return 1;
    }

    auto transcribe = [&] {
        int eos[] = {151643, 151645}, out[96];
        return tf_qwen3_asr_encode(engine.get(), request.pcm.data(), int(request.pcm.size()), nullptr, 1) == 0 &&
               tf_qwen3_asr_prefill(engine.get(), request.prompt.data(), int(request.prompt.size()), nullptr, 1) == 0 &&
               tf_qwen3_asr_generate(engine.get(), 96, format, eos, 2, 0, 0, 1, 1, 0, 1, 0, out) >= 0;
    };
    if (!transcribe()) {
        std::fprintf(stderr, "%s\n", tf_qwen3_asr_last_error());
        return 1;
    }

    tfmetal::Context ui;
    if (!tfmetal::init_context(ui, source)) {
        std::fprintf(stderr, "%s\n", ui.last_error.c_str());
        return 1;
    }
    auto pipeline = tfmetal::make_pipeline(ui, @"ui_frame");
    id<MTLBuffer> pixels = [ui.device newBufferWithLength:4096 * sizeof(float)
                                                 options:MTLResourceStorageModePrivate];
    if (!pipeline || !pixels) {
        std::fprintf(stderr, "Cannot allocate UI probe\n");
        tfmetal::destroy_context(ui);
        return 1;
    }

    std::atomic<bool> stop{false};
    int requests = 0, errors = 0;
    std::thread background([&] {
        while (!stop.load(std::memory_order_relaxed)) {
            if (!transcribe()) {
                std::fprintf(stderr, "%s\n", tf_qwen3_asr_last_error());
                ++errors;
                break;
            }
            ++requests;
        }
    });
    std::vector<double> latency;
    latency.reserve(frames);
    int drops = 0, ui_errors = 0;
    const auto period = std::chrono::nanoseconds(16666667);
    auto deadline = Clock::now();
    for (int i = 0; i < frames; ++i) {
        @autoreleasepool {
            deadline += period;
            auto begin = Clock::now();
            id<MTLCommandBuffer> cb = [ui.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:pixels offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto end = Clock::now();
            latency.push_back(Milliseconds(end - begin).count());
            if (end > deadline) ++drops;
            std::string err;
            if (tfmetal::cb_failed(cb, err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                ++ui_errors;
            }
            std::this_thread::sleep_until(deadline);
        }
    }
    stop.store(true, std::memory_order_relaxed);
    background.join();
    tfmetal::destroy_context(ui);
    std::sort(latency.begin(), latency.end());
    double peak = latency.back(), p99 = latency[size_t(std::floor(0.99 * (latency.size() - 1)))];
    std::printf("frames=%d requests=%d p99_ms=%.4f max_ms=%.4f drops=%d errors=%d\n",
                frames, requests, p99, peak, drops, errors + ui_errors);
    return peak < 4 && drops == 0 && errors == 0 && ui_errors == 0 && requests > 0 ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 4 || argc > 6) {
            std::fprintf(stderr, "usage: %s SHADER WEIGHTS REQUEST [FRAMES=600] [FORMAT=3]\n", argv[0]);
            return 2;
        }
        return run(argv[1], argv[2], argv[3], argc > 4 ? std::atoi(argv[4]) : 600,
                   argc > 5 ? std::atoi(argv[5]) : 3);
    }
}
