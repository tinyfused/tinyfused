// SPDX-License-Identifier: MIT
// Both backend libraries expose this C ABI.
#pragma once

#include <memory>

namespace {
using namespace qwen3_asr;

struct AsrHandle {
    NativeBackend gpu;
    std::unique_ptr<Engine<NativeBackend>> engine;
};

static thread_local std::string last_error;

template <class F>
int invoke(void* ptr, F&& fn) {
#if defined(__OBJC__)
    @autoreleasepool {
#endif
        last_error.clear();
        if (!ptr) { last_error = "Invalid Qwen3-ASR handle"; return -1; }
        auto* h = static_cast<AsrHandle*>(ptr);
#if !defined(__OBJC__)
        TFCUDA_GUARD_CALL((&h->gpu), last_error, -1);
#endif
        try {
            return fn(*h->engine);
        } catch (const std::exception& e) {
            h->gpu.abort();
            last_error = e.what();
            return -1;
        }
#if defined(__OBJC__)
    }
#endif
}
}  // namespace

extern "C" {

const char* tf_qwen3_asr_last_error() { return last_error.c_str(); }

void* tf_qwen3_asr_create(const char* shader, const char* path, int max_ctx) {
#if defined(__OBJC__)
    @autoreleasepool {
#endif
        last_error.clear();
        try {
            require(path && *path, "Missing Qwen3-ASR weight path");
            auto h = std::make_unique<AsrHandle>();
            const Config cfg = h->gpu.open(shader, path);
            h->engine = std::make_unique<Engine<NativeBackend>>(h->gpu, cfg, max_ctx);
            return h.release();
        } catch (const std::exception& e) {
            last_error = e.what();
            return nullptr;
        }
#if defined(__OBJC__)
    }
#endif
}

void tf_qwen3_asr_destroy(void* ptr) {
#if defined(__OBJC__)
    @autoreleasepool {
#endif
        delete static_cast<AsrHandle*>(ptr);
#if defined(__OBJC__)
    }
#endif
}

int tf_qwen3_asr_features(void* h, const float* pcm, int samples, int pad, float* out, int interactive) {
    return invoke(h, [&](auto& e) { e.features(pcm, samples, pad, out, interactive); return 0; });
}

int tf_qwen3_asr_encode(void* h, const float* pcm, int samples, float* out, int interactive) {
    return invoke(h, [&](auto& e) { e.encode(pcm, samples, out, interactive); return 0; });
}

int tf_qwen3_asr_encode_features(void* h, const float* mel, int frames, float* out, int interactive) {
    return invoke(h, [&](auto& e) { e.encode_features(mel, frames, out, interactive); return 0; });
}

int tf_qwen3_asr_clear_audio(void* h) {
    return invoke(h, [&](auto& e) { e.clear_audio(); return 0; });
}

int tf_qwen3_asr_prefill(void* h, const int* ids, int count, float* logits, int interactive) {
    return invoke(h, [&](auto& e) { e.prefill(ids, count, logits, interactive); return 0; });
}

int tf_qwen3_asr_step(void* h, int token, int format, float* logits) {
    return invoke(h, [&](auto& e) { e.step(token, format, logits); return 0; });
}

int tf_qwen3_asr_last_logits(void* h, float* out) {
    return invoke(h, [&](auto& e) { e.last_logits(out); return 0; });
}

int tf_qwen3_asr_bf12_stats(void* h, int* out) {
    return invoke(h, [&](auto& e) { e.bf12_stats(out); return 0; });
}

int tf_qwen3_asr_generate(void* h, int steps, int format, const int* eos, int n_eos,
                         int sampling, int top_k, float top_p, float temperature, uint64_t seed,
                         int interactive, int graph, int* out) {
    return invoke(h, [&](auto& e) {
        require(n_eos >= 0 && n_eos <= 4 && (n_eos == 0 || eos), "Invalid EOS array");
        AsrState init{};
        init.max_steps = steps;
        init.n_eos = n_eos;
        if (n_eos) std::copy_n(eos, n_eos, init.eos);
        init.do_sample = sampling;
        init.top_k = top_k;
        init.top_p = top_p;
        init.temperature = temperature;
        init.seed_lo = uint32_t(seed);
        init.seed_hi = uint32_t(seed >> 32);
        return e.generate(format, init, interactive, graph, out);
    });
}

}  // extern "C"
