// SPDX-License-Identifier: MIT
#pragma once

// Included after the backend defines Engine, g_last_error and VT_CALL_GUARD.
#ifdef __OBJC__
#define VT_CALL_SCOPE @autoreleasepool
#else
#define VT_CALL_SCOPE
#endif
extern "C" {

const char* tf_vieneu_tts_last_error() { return g_last_error.c_str(); }

int tf_vieneu_tts_get_info(void* handle, int* info) {
    if (!handle || !info) return -1;
    auto* e = static_cast<Engine*>(handle);
    info[0] = e->acoustic_layers;
    info[1] = int(e->speaker);
    info[2] = e->channels;
    return 0;
}

int tf_vieneu_tts_prefill(void* handle, const int* ids, int n, const float* speaker,
                         int format, int interactive, float* hidden, float* logits) {
    VT_CALL_SCOPE {
        if (!handle) return -1;
        auto* e = static_cast<Engine*>(handle);
        VT_CALL_GUARD(e);
        try {
            vieneu::check_tokens(ids, n);
            if (!hidden || !logits || format < 0 || format > 2 || (speaker && !e->speaker))
                throw std::invalid_argument("Invalid prefill arguments");
            if (speaker && std::any_of(speaker, speaker + 192, [](float x) { return !std::isfinite(x); }))
                throw std::invalid_argument("Speaker embedding must be finite");
            e->prefill(ids, n, speaker, format, interactive != 0, hidden, logits);
            return 0;
        } catch (const std::exception& ex) {
            g_last_error = ex.what();
            e->gpu.abort();
            e->position = 0;
            return -1;
        }
    }
}

int tf_vieneu_tts_depth(void* handle, const float* hidden, int text_id, const int* teacher,
                       const float* draws, int greedy, int top_k, float temperature, float top_p,
                       int format, int graph, int interactive, int advance, int* codes,
                       float* logits, float* eos) {
    VT_CALL_SCOPE {
        if (!handle) return -1;
        auto* e = static_cast<Engine*>(handle);
        VT_CALL_GUARD(e);
        try {
            if (!draws || !codes || !eos || (!hidden && !e->position) || (advance && hidden) ||
                text_id < -1 || text_id >= vieneu::vocab || format < 0 || format > 2 ||
                top_k < 0 || top_k > vieneu::codes || !std::isfinite(temperature) ||
                temperature <= 0.0f || !(top_p > 0.0f && top_p <= 1.0f))
                throw std::invalid_argument("Invalid depth arguments");
            if (std::any_of(draws, draws + vieneu::books, [](float x) { return !(x >= 0.0f && x < 1.0f); }))
                throw std::invalid_argument("Sampling draws must lie in [0, 1)");
            if (hidden && std::any_of(hidden, hidden + vieneu::width, [](float x) { return !std::isfinite(x); }))
                throw std::invalid_argument("Semantic hidden state must be finite");
            if (teacher) vieneu::check_codes(teacher, vieneu::books);
            const vieneu::Sample options{0, greedy, top_k, teacher != nullptr, temperature, top_p};
            e->infer_depth(hidden, text_id, teacher, draws, options, format, graph != 0,
                           interactive != 0, advance != 0, codes, logits, eos);
            return 0;
        } catch (const std::exception& ex) {
            g_last_error = ex.what();
            e->gpu.abort();
            e->position = 0;
            return -1;
        }
    }
}

int tf_vieneu_tts_decode(void* handle, const int* ids, int n, int interleaved,
                        int interactive, float* out) {
    VT_CALL_SCOPE {
        if (!handle) return -1;
        auto* e = static_cast<Engine*>(handle);
        VT_CALL_GUARD(e);
        try {
            if (n < 1 || n > vieneu::codec_max_frames || !out)
                throw std::invalid_argument("Invalid codec frame count or output");
            vieneu::check_codes(ids, size_t(n) * vieneu::books);
            e->decode(ids, n, interleaved != 0, interactive != 0, out);
            return 0;
        } catch (const std::exception& ex) {
            g_last_error = ex.what();
            e->gpu.abort();
            return -1;
        }
    }
}

}  // extern "C"

#undef VT_CALL_SCOPE
