// SPDX-License-Identifier: MIT
// 60 Hz UI guard for the bare-Metal qwen35_vlm engine (OvisOCR3 / surya-ocr-2.5 / MiniCPM-OCR-1.0).
//
// Runs a light compute "UI frame" every 16.667 ms on its own MTLCommandQueue while a background
// thread runs full OCR requests (vision encode + prefill + greedy decode) with
// libtf_qwen35_vlm_metal.dylib in a loop, and reports the UI frames' submit-to-complete latency.
// A UI frame can only finish once the GPU gives it time next to the engine's in-flight command
// buffer, so the latency bounds how long engine work holds the GPU.
// Pass: max latency < --budget-ms, zero dropped frames, zero engine failures.
//
// Build:
//   xcrun --sdk macosx clang++ -O3 -std=c++17 -fobjc-arc -I native/tf_metal_core \
//     native/tf_metal_core/tf_metal_core.mm native/metal/engines/qwen35_vlm/tf_qwen35_vlm_ui_guard.mm \
//     -framework Metal -framework Foundation -framework MetalPerformanceShaders -o tf_qwen35_vlm_ui_guard
// Run:
//   tf_qwen35_vlm_ui_guard --dylib libtf_qwen35_vlm_metal.dylib --tfw ovis_q8.tfw --shader-dir native \
//     --bundle request.bin [--frames 600] [--lpc -2] [--spb 1] [--mode 2] [--max-new 96]
//
// request.bin (little-endian): int32 header[8] = {0x35335451, N, K, n_cu, T, next_rope, out_dim, has_perm}
// then f32 patches[N*K], i32 aux[N*4], i32 cu[n_cu], i32 ids[T], i32 img_row[T], i32 pos3[3*T],
// and when has_perm: i32 win_perm[N], i32 merge_perm[N]. Written from a VisionBatch + prompt with
// numpy, e.g. np.array([...], "<i4").tofile(f); batch.patches.astype("<f4").tofile(f); ...
#import "tf_metal_core.h"

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using CreateFn = void* (*)(const char*, const char*, const char*, const char*, int, int);
using DestroyFn = void (*)(void*);
using ErrFn = const char* (*)();
using CommitFn = int (*)(void*, int, int);
using EncodeFn = int (*)(void*, const float*, int, const int*, const int*, int, const int*, const int*, int, float*,
                         long long, float*);
using GenerateFn = int (*)(void*, const int*, int, const int*, const int*, int, int, const int*, int, int*, float*);

constexpr int32_t kMagic = 0x35335451;

struct Args {
    std::string dylib, tfw, shader_dir, bundle;
    int frames = 600, lpc = -2, spb = 1, mode = 2, max_new = 96;
    double budget_ms = 4.0;
};

struct Request {
    int N = 0, K = 0, T = 0, next_rope = 0, out_dim = 0;
    std::vector<float> patches;
    std::vector<int> aux, cu, ids, img_row, pos3, win_perm, merge_perm;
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
        else if (k == "--shader-dir") a.shader_dir = v;
        else if (k == "--bundle") a.bundle = v;
        else if (k == "--frames") a.frames = std::max(60, atoi(v.c_str()));
        else if (k == "--lpc") a.lpc = atoi(v.c_str());
        else if (k == "--spb") a.spb = atoi(v.c_str());
        else if (k == "--mode") a.mode = atoi(v.c_str());
        else if (k == "--max-new") a.max_new = std::max(1, atoi(v.c_str()));
        else if (k == "--budget-ms") a.budget_ms = atof(v.c_str());
        else return false;
    }
    return !a.dylib.empty() && !a.tfw.empty() && !a.shader_dir.empty() && !a.bundle.empty();
}

template <typename T>
bool read_vec(std::ifstream& f, std::vector<T>& out, int64_t n) {
    if (n < 0 || n > (int64_t)1 << 28) return false;
    out.resize((size_t)n);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(out.size() * sizeof(T)));
    return (bool)f;
}

bool read_request(const std::string& path, Request& r, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    int32_t h[8] = {};
    if (!f || !f.read(reinterpret_cast<char*>(h), sizeof(h))) { err = "cannot read bundle header"; return false; }
    if (h[0] != kMagic) { err = "bad bundle magic"; return false; }
    r.N = h[1]; r.K = h[2]; r.T = h[4]; r.next_rope = h[5]; r.out_dim = h[6];
    const int n_cu = h[3];
    if (r.N <= 0 || r.K <= 0 || n_cu < 2 || r.T <= 0 || r.out_dim <= 0) { err = "bad bundle sizes"; return false; }
    bool ok = read_vec(f, r.patches, (int64_t)r.N * r.K) && read_vec(f, r.aux, (int64_t)r.N * 4) &&
              read_vec(f, r.cu, n_cu) && read_vec(f, r.ids, r.T) && read_vec(f, r.img_row, r.T) &&
              read_vec(f, r.pos3, (int64_t)3 * r.T);
    if (ok && h[7]) ok = read_vec(f, r.win_perm, r.N) && read_vec(f, r.merge_perm, r.N);
    if (!ok) err = "truncated bundle";
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        Args a;
        if (!parse_args(argc, argv, a)) {
            fprintf(stderr, "usage: %s --dylib P --tfw P --shader-dir NATIVE_DIR --bundle request.bin "
                            "[--frames N] [--lpc N] [--spb N] [--mode 0..3] [--max-new N] [--budget-ms X]\n",
                    argv[0]);
            return 2;
        }
        Request req;
        std::string err;
        if (!read_request(a.bundle, req, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
        void* lib = dlopen(a.dylib.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!lib) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
        auto create = (CreateFn)dlsym(lib, "tf_q35_create");
        auto destroy = (DestroyFn)dlsym(lib, "tf_q35_destroy");
        auto last_error = (ErrFn)dlsym(lib, "tf_q35_last_error");
        auto set_commit = (CommitFn)dlsym(lib, "tf_q35_set_commit");
        auto encode = (EncodeFn)dlsym(lib, "tf_q35_encode_image");
        auto generate = (GenerateFn)dlsym(lib, "tf_q35_generate");
        if (!create || !destroy || !last_error || !set_commit || !encode || !generate) {
            fprintf(stderr, "missing tf_q35_* symbols\n");
            return 1;
        }
        std::string common = a.shader_dir + "/tf_metal_core/tf_metal_common.metal";
        std::string q35 = a.shader_dir + "/metal/engines/qwen35_vlm/tf_qwen35_vlm.metal";
        std::string dec = a.shader_dir + "/tf_metal_core/tf_transformer_dec.metal";
        void* eng = create(common.c_str(), q35.c_str(), dec.c_str(), a.tfw.c_str(), a.mode, req.T + a.max_new + 8);
        if (!eng) { fprintf(stderr, "tf_q35_create failed: %s\n", last_error()); return 1; }
        set_commit(eng, a.lpc, a.spb);

        std::vector<float> feats((size_t)req.N * req.out_dim);
        std::vector<int> out_tok((size_t)a.max_new);
        const int* wp = req.win_perm.empty() ? nullptr : req.win_perm.data();
        const int* mp = req.merge_perm.empty() ? nullptr : req.merge_perm.data();
        auto run_once = [&](float* vis_ms, float* ms2) {
            int nf = encode(eng, req.patches.data(), req.N, req.aux.data(), req.cu.data(), (int)req.cu.size() - 1, wp,
                            mp, -1, feats.data(), (long long)feats.size(), vis_ms);
            if (nf < 0) return -1;
            return generate(eng, req.ids.data(), req.T, req.img_row.data(), req.pos3.data(), req.next_rope,
                            a.max_new, nullptr, 0, out_tok.data(), ms2);
        };
        float v_ms = 0.0f, g_ms[2] = {0.0f, 0.0f};
        if (run_once(&v_ms, g_ms) < 0) { fprintf(stderr, "warmup failed: %s\n", last_error()); destroy(eng); return 1; }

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
        std::vector<double> vis_times, pre_times, dec_times;
        std::thread bg([&]() {
            @autoreleasepool {
                while (!stop.load(std::memory_order_relaxed)) {
                    float vm = 0.0f, gm[2] = {0.0f, 0.0f};
                    int n = run_once(&vm, gm);
                    if (n < 0) { failures.fetch_add(1); break; }
                    vis_times.push_back(vm);
                    pre_times.push_back(gm[0]);
                    dec_times.push_back(n > 1 ? gm[1] / (double)(n - 1) : 0.0);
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
        printf("device=\"%s\" frames=%d lpc=%d spb=%d mode=%d engine_runs=%d engine_failures=%d vis_ms_med=%.2f "
               "prefill_ms_med=%.2f decode_ms_tok_med=%.3f ui_p50=%.3fms ui_p95=%.3fms ui_p99=%.3fms ui_max=%.3fms "
               "dropped=%d\n",
               ui.device_name.c_str(), a.frames, a.lpc, a.spb, a.mode, runs.load(), failures.load(),
               percentile(vis_times, 0.5), percentile(pre_times, 0.5), percentile(dec_times, 0.5),
               percentile(lat, 0.5), percentile(lat, 0.95), percentile(lat, 0.99), mx, dropped);
        tfmetal::destroy_context(ui);
        bool ok = failures.load() == 0 && runs.load() > 0 && dropped == 0 && mx < a.budget_ms;
        printf("%s\n", ok ? "UI_GUARD_PASS" : "UI_GUARD_FAIL");
        return ok ? 0 : 1;
    }
}
