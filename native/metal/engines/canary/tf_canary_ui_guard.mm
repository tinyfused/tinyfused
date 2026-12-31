// SPDX-License-Identifier: MIT
// 60 Hz UI guard for the bare-Metal Canary engine.
//
// Runs a light compute "UI frame" every 16.667 ms on its own MTLCommandQueue while a
// background thread transcribes audio with libtf_canary_metal.dylib in a loop, and reports
// the UI frames' submit-to-complete latency. A UI frame can only start once the GPU is
// free of the engine's in-flight command buffer, so the latency bounds how long any engine
// command buffer holds the GPU. Pass: max latency < --budget-ms and zero dropped frames.
//
// Build:
//   xcrun --sdk macosx clang++ -O3 -std=c++17 -fobjc-arc -I native/tf_metal_core \
//     native/tf_metal_core/tf_metal_core.mm native/metal/engines/canary/tf_canary_ui_guard.mm \
//     -framework Metal -framework Foundation -framework MetalPerformanceShaders -o tf_canary_ui_guard
// Run:
//   tf_canary_ui_guard --dylib libtf_canary_metal.dylib --tfw canary.tfw --audio clip.f32 \
//     --shader-dir native --prompt 7,4,16,64,64,5,9,11,13 [--frames 600] [--lpc 1] [--spb 2]
#import "tf_metal_core.h"

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using CreateFn = void* (*)(const char*, const char*, const char*, const char*);
using DestroyFn = void (*)(void*);
using ErrFn = const char* (*)();
using TranscribeFn = int (*)(void*, const float*, int, const int*, int, int, float, int, int, int,
                             int, int, int, int, int, int*, int, float*, double*, double*);

struct Args {
    std::string dylib, tfw, audio, shader_dir, prompt = "7,4,16,64,64,5,9,11,13";
    int frames = 600, lpc = 1, spb = 2, dec_qmode = 2;
    double budget_ms = 4.0;
};

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)std::floor(p * (double)(v.size() - 1)))];
}

bool parse_args(int argc, char** argv, Args& a) {
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--dylib") a.dylib = v;
        else if (k == "--tfw") a.tfw = v;
        else if (k == "--audio") a.audio = v;
        else if (k == "--shader-dir") a.shader_dir = v;
        else if (k == "--prompt") a.prompt = v;
        else if (k == "--frames") a.frames = std::max(60, atoi(v.c_str()));
        else if (k == "--lpc") a.lpc = atoi(v.c_str());
        else if (k == "--spb") a.spb = atoi(v.c_str());
        else if (k == "--dec-qmode") a.dec_qmode = atoi(v.c_str());
        else if (k == "--budget-ms") a.budget_ms = atof(v.c_str());
        else return false;
    }
    return !a.dylib.empty() && !a.tfw.empty() && !a.audio.empty() && !a.shader_dir.empty();
}

std::vector<float> read_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    std::vector<float> out;
    if (!f) return out;
    std::streamsize n = f.tellg();
    f.seekg(0);
    out.resize((size_t)n / sizeof(float));
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(out.size() * sizeof(float)));
    return out;
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> ids;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) ids.push_back(atoi(tok.c_str()));
    return ids;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        Args a;
        if (!parse_args(argc, argv, a)) {
            fprintf(stderr, "usage: %s --dylib P --tfw P --audio clip.f32 --shader-dir NATIVE_DIR "
                            "[--prompt ids] [--frames N] [--lpc N] [--spb N] [--dec-qmode 0|1|2] [--budget-ms X]\n",
                    argv[0]);
            return 2;
        }
        void* lib = dlopen(a.dylib.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!lib) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
        auto create = (CreateFn)dlsym(lib, "tf_cn_create");
        auto destroy = (DestroyFn)dlsym(lib, "tf_cn_destroy");
        auto last_error = (ErrFn)dlsym(lib, "tf_cn_last_error");
        auto transcribe = (TranscribeFn)dlsym(lib, "tf_cn_transcribe");
        if (!create || !destroy || !last_error || !transcribe) { fprintf(stderr, "missing tf_cn_* symbols\n"); return 1; }

        std::vector<float> audio = read_f32(a.audio);
        std::vector<int> prompt = parse_ids(a.prompt);
        if (audio.empty() || prompt.empty()) { fprintf(stderr, "empty audio or prompt\n"); return 1; }
        std::string common = a.shader_dir + "/tf_metal_core/tf_metal_common.metal";
        std::string canary = a.shader_dir + "/metal/engines/canary/tf_canary.metal";
        std::string dec = a.shader_dir + "/tf_metal_core/tf_transformer_dec.metal";
        void* eng = create(common.c_str(), canary.c_str(), dec.c_str(), a.tfw.c_str());
        if (!eng) { fprintf(stderr, "tf_cn_create failed: %s\n", last_error()); return 1; }

        std::vector<int> out_tok(2048);
        auto run_once = [&](double* enc_ms, double* dec_ms) {
            float score = 0.0f;
            return transcribe(eng, audio.data(), (int)audio.size(), prompt.data(), (int)prompt.size(),
                              1, 1.0f, 256, -1, 0, a.lpc, a.dec_qmode, a.dec_qmode, 0, a.spb,
                              out_tok.data(), (int)out_tok.size(), &score, enc_ms, dec_ms);
        };
        double e_ms = 0.0, d_ms = 0.0;
        if (run_once(&e_ms, &d_ms) < 0) { fprintf(stderr, "warmup failed: %s\n", last_error()); destroy(eng); return 1; }

        const std::string msl =
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void ui_probe(device float* dst [[buffer(0)]], uint gid [[thread_position_in_grid]]) {\n"
            "    float v = float(gid) * 0.001f;\n"
            "    for (int i = 0; i < 4; ++i) { v = sin(v) + 0.5f; }\n"
            "    dst[gid] = v;\n}\n";
        tfmetal::Context ui;
        if (!tfmetal::init_context(ui, msl)) { fprintf(stderr, "UI context: %s\n", ui.last_error.c_str()); return 1; }
        id<MTLComputePipelineState> pso = tfmetal::make_pipeline(ui, @"ui_probe");
        id<MTLBuffer> buf = [ui.device newBufferWithLength:4096 * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLCommandQueue> q = [ui.device newCommandQueue];

        std::atomic<bool> stop{false};
        std::atomic<int> runs{0}, failures{0};
        std::vector<double> enc_times, dec_times;
        std::thread bg([&]() {
            @autoreleasepool {
                while (!stop.load(std::memory_order_relaxed)) {
                    double em = 0.0, dm = 0.0;
                    if (run_once(&em, &dm) < 0) { failures.fetch_add(1); break; }
                    enc_times.push_back(em);
                    dec_times.push_back(dm);
                    runs.fetch_add(1);
                }
            }
        });

        std::vector<double> lat;
        lat.reserve((size_t)a.frames);
        int dropped = 0;
        using clock = std::chrono::steady_clock;
        auto next = clock::now();
        for (int f = 0; f < a.frames; ++f) {
            next += std::chrono::microseconds(16667);
            auto t0 = clock::now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf offset:0 atIndex:0];
            [enc dispatchThreads:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
            lat.push_back(ms);
            if (clock::now() > next) ++dropped;
            std::this_thread::sleep_until(next);
        }
        stop.store(true);
        bg.join();
        destroy(eng);

        double mx = percentile(lat, 1.0);
        printf("device=\"%s\" frames=%d lpc=%d spb=%d dec_qmode=%d engine_runs=%d engine_failures=%d "
               "enc_ms_med=%.2f dec_ms_med=%.2f ui_p50=%.3fms ui_p95=%.3fms ui_p99=%.3fms ui_max=%.3fms dropped=%d\n",
               ui.device_name.c_str(), a.frames, a.lpc, a.spb, a.dec_qmode, runs.load(), failures.load(),
               percentile(enc_times, 0.5), percentile(dec_times, 0.5), percentile(lat, 0.5), percentile(lat, 0.95),
               percentile(lat, 0.99), mx, dropped);
        tfmetal::destroy_context(ui);
        bool ok = failures.load() == 0 && runs.load() > 0 && dropped == 0 && mx < a.budget_ms;
        printf("%s\n", ok ? "UI_GUARD_PASS" : "UI_GUARD_FAIL");
        return ok ? 0 : 1;
    }
}
