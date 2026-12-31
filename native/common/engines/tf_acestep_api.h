// SPDX-License-Identifier: MIT
#pragma once

#include "tf_acestep_schedule.h"

#include <memory>
#include <mutex>

namespace acestep {

template<class Backend>
class Engine {
    Backend gpu;
    Schedule schedule;
    std::mutex mutex;

public:
    Engine(const char* path, const char* shader, int device) {
        if (!path || !*path) throw std::runtime_error("Missing ACE-Step weight path");
        gpu.init(schedule, path, shader, device);
    }

    void denoise(const float* x, int frames, const float* cond, int rows, float t,
                 float* out, size_t count) {
        if (!(t >= 0 && t <= 1)) throw std::runtime_error("Invalid ACE-Step timestep");
        run(x, frames, cond, rows, nullptr, 0, {{t, 0, 1}}, false, false, true, out, count);
    }

    void generate(const float* x, int frames, const float* cond, int rows,
                  const float* uncond, int uncond_rows, const float* times, int time_count,
                  int steps, float cfg, int decode, int interactive, float* out, size_t count) {
        if ((!times && time_count) ||
            (times && (steps < 1 || steps > max_steps || time_count != steps + 1)) ||
            ((uncond == nullptr) != (uncond_rows == 0)) ||
            (uncond_rows == 0 && cfg != 1.0f) ||
            (decode != 0 && decode != 1) || (interactive != 0 && interactive != 1))
            throw std::runtime_error("Invalid ACE-Step generation arguments");
        run(x, frames, cond, rows, uncond, uncond_rows, controls(times, steps, cfg),
            decode, interactive, false, out, count);
    }

private:
    void run(const float* x, int frames, const float* cond, int rows, const float* uncond,
             int uncond_rows, const std::vector<std::array<float, 3>>& times, bool decode,
             bool interactive, bool velocity, float* out, size_t count) {
        const bool paired = uncond_rows && !interactive && !schedule.c.linear && !schedule.c.patch_mid;
        const bool shared_cache = paired && rows == uncond_rows;
        Sizes size = schedule.scratch(frames, rows, uncond_rows, decode, paired);
        if (gpu.int8_enabled()) schedule.size_int8(size, frames, rows, uncond_rows, paired);
        if (!out || count != size[Output] / sizeof(float))
            throw std::runtime_error("Invalid ACE-Step output size");
        validate_input(x, cond, uncond, size);
        std::lock_guard<std::mutex> lock(mutex);
        try {
            gpu.start(size, interactive);
            gpu.upload(X, x, size[X]);
            gpu.upload(Condition, cond, size[Condition]);
            schedule.prepare_rope(gpu, frames, std::max(rows, uncond_rows));
            schedule.prepare(gpu, false, rows, shared_cache);
            if (uncond_rows) {
                gpu.upload(Uncondition, uncond, size[Uncondition]);
                schedule.prepare(gpu, true, uncond_rows, shared_cache);
            }
            for (const auto& step : times) {
                gpu.control(step);
                gpu.step(frames, rows, uncond_rows, velocity, [&](bool advance) {
                    schedule.prepare_time(gpu);
                    if (uncond_rows && !paired) schedule.forward(gpu, frames, uncond_rows, true);
                    schedule.forward(gpu, frames, rows, false, paired ? uncond_rows : 0);
                    if (advance) {
                        const int channels = schedule.c.channels;
                        Params euler{frames, channels, 0, 0, 0, 0, int(uncond_rows != 0)};
                        euler.batches = paired ? 2 : 1;
                        gpu.items(Kernel::Euler, frames * channels, euler,
                                  {{X}, {CondVelocity}, {UncondVelocity}, {Control}});
                    }
                });
                if (!velocity) gpu.step_end();
            }
            schedule.finish(gpu, frames, decode, velocity);
            gpu.download(out, size[Output]);
        } catch (...) {
            gpu.abort();
            throw;
        }
    }
};

} // namespace acestep

// Instantiate the identical ABI for each backend. Inputs and outputs are host FP32.
// The shape is [frames, latent_channels] or, when decoding, [2, audio_frames].
#define TF_ACESTEP_EXPORTS(Backend, pool)                                                       \
namespace {                                                                                    \
using AceEngine = acestep::Engine<Backend>;                                                      \
thread_local std::string ace_error;                                                             \
}                                                                                              \
extern "C" const char* tf_acestep_last_error() { return ace_error.c_str(); }                     \
extern "C" void* tf_acestep_create(const char* path, const char* shader, int device) {           \
    pool {                                                                                     \
        try { return new AceEngine(path, shader, device); }                                     \
        catch (const std::exception& e) { ace_error = e.what(); return nullptr; }                \
    }                                                                                          \
}                                                                                              \
extern "C" void tf_acestep_destroy(void* engine) {                                               \
    pool { delete static_cast<AceEngine*>(engine); }                                            \
}                                                                                              \
extern "C" int tf_acestep_denoise_step(void* engine, const float* x, int frames,                  \
                                       const float* cond, int rows, float time,                 \
                                       float* out, size_t count) {                              \
    pool {                                                                                     \
        try {                                                                                  \
            if (!engine) throw std::runtime_error("Invalid ACE-Step handle");                   \
            static_cast<AceEngine*>(engine)->denoise(x, frames, cond, rows, time, out, count);    \
            return 0;                                                                          \
        } catch (const std::exception& e) { ace_error = e.what(); return -1; }                   \
    }                                                                                          \
}                                                                                              \
extern "C" int tf_acestep_generate(void* engine, const float* x, int frames,                     \
                                   const float* cond, int rows, const float* uncond,            \
                                   int uncond_rows, const float* times, int time_count,         \
                                   int steps, float cfg, int decode_audio, int interactive,     \
                                   float* out, size_t count) {                                  \
    pool {                                                                                     \
        try {                                                                                  \
            if (!engine) throw std::runtime_error("Invalid ACE-Step handle");                   \
            static_cast<AceEngine*>(engine)->generate(x, frames, cond, rows, uncond, uncond_rows,\
                times, time_count, steps, cfg, decode_audio, interactive, out, count);           \
            return 0;                                                                          \
        } catch (const std::exception& e) { ace_error = e.what(); return -1; }                   \
    }                                                                                          \
}
