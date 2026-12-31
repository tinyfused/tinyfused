// SPDX-License-Identifier: MIT
#pragma once

#include "tf_tfw_format.h"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

// The sample rate selects a weight bank. Successful calls advance that stream.
// Changing rates or calling reset starts from zero context and recurrent state.
// process_batch emits ceil(samples / chunk) probabilities and pads the last chunk
// on the GPU. Batch mode enables pacing on Metal or graph replay on CUDA.
extern "C" {
void* tf_silero_vad_create(const char* path, const char* shader, int device);
void tf_silero_vad_destroy(void* handle);
const char* tf_silero_vad_last_error();
int tf_silero_vad_reset(void* handle);
int tf_silero_vad_step(void* handle, const float* audio, size_t samples,
                       int rate, int mode, float* out);
// Independent v5 clip, one LSTM layer. Write ceil(samples / chunk) scores
// and 256 contiguous floats (hidden then cell), without interleaving calls.
int tf_silero_vad_predict_clip(void* handle, const float* audio, size_t samples,
                               int rate, int mode, float* out, float* recurrent);
int tf_silero_vad_process_batch(void* handle, const float* audio, size_t samples,
                                int rate, int mode, float* out);
}

namespace silero_vad {

constexpr std::array<int, 2> rates{16000, 8000};
constexpr uint32_t threads = 128;
constexpr uint32_t context_floats = 64;
constexpr size_t recurrent_bytes = 2 * 128 * sizeof(float);
constexpr uint32_t state_floats = 64 + 2 * 2 * 128;

// Mirrored in both kernels. Offsets are measured in floats from the .tfw base.
struct Params {
    uint32_t offsets[15]{};
    uint32_t chunk = 0;
    uint32_t layers = 0;
    uint32_t samples = 0;
    uint32_t chunks = 0;
    uint32_t clear_state = 0;
};
static_assert(sizeof(Params) == 80);

inline uint32_t chunk_count(size_t samples, uint32_t chunk) {
    return uint32_t(samples / chunk + (samples % chunk != 0));
}

inline Params call_params(const std::array<Params, 2>& models, int rate, size_t samples,
                          const float* audio, float* out, bool step, int previous_rate) {
    auto it = std::find(rates.begin(), rates.end(), rate);
    if (it == rates.end() || !models[it - rates.begin()].chunk)
        throw std::runtime_error("Silero VAD weights do not support this sample rate");
    Params p = models[it - rates.begin()];
    if (step && samples != p.chunk)
        throw std::runtime_error("Silero VAD step requires exactly one chunk");
    if (samples > std::numeric_limits<uint32_t>::max() || (samples && (!audio || !out)))
        throw std::runtime_error("Invalid Silero VAD audio or output");
    p.samples = uint32_t(samples);
    p.chunks = chunk_count(samples, p.chunk);
    p.clear_state = previous_rate != rate;
    return p;
}

inline void start_clip(Params& p) {
    if (!p.chunks || p.layers != 1)
        throw std::runtime_error("Expected a nonempty single-layer Silero clip");
    p.clear_state = 1;
}

// Json adapts the core JSON readers. Require the exact FP32 layout consumed by
// the shaders, including non-overlapping spans in the raw, page-padded file.
template<class Json, class Range>
std::array<Params, 2> read_models(Json root, size_t file_size, Range range_ok) {
    const auto models = root.field("models");
    const auto tensors = root.field("tensors");
    const auto offsets = root.field("offsets");
    if (root.field("format").text() != "tfw_silero_vad" || root.field("version").uint() != 1 ||
        root.field("total_bytes").uint() != file_size || !file_size ||
        file_size % tfcommon::kTfwPageAlign || !models.object() || !tensors.object() ||
        (!offsets.missing() && !offsets.object()))
        throw std::runtime_error("Invalid Silero VAD manifest");

    std::array<Params, 2> result{};
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    size_t model_count = 0;
    for (size_t i = 0; i < rates.size(); ++i) {
        const auto key = std::to_string(rates[i]);
        const auto model = models.field(key);
        if (model.missing()) continue;
        ++model_count;
        const auto layers = model.field("lstm_layers").uint();
        if (!model.object() || (layers != 1 && layers != 2))
            throw std::runtime_error("Invalid Silero VAD LSTM layer count for " + key);
        auto& p = result[i];
        p.chunk = uint32_t(rates[i] * 32 / 1000);
        p.layers = uint32_t(layers);
        const uint32_t fft = p.chunk / 2;
        const uint32_t bins = fft / 2 + 1;
        auto bind = [&](int slot, const std::string& suffix, std::initializer_list<uint32_t> shape) {
            const auto name = key + "." + suffix;
            const auto tensor = tensors.field(name);
            const auto dims = tensor.field("shape");
            const auto off = tensor.field("offset").uint();
            uint64_t bytes = sizeof(float);
            bool valid_shape = dims.array() && dims.size() == shape.size();
            size_t axis = 0;
            for (auto dim : shape) {
                valid_shape = valid_shape && dims.index(axis++).uint() == dim;
                bytes *= dim;
            }
            if (!valid_shape || tensor.field("dtype").text() != "<f4" ||
                tensor.field("nbytes").uint() != bytes || off % tfcommon::kTfwTensorAlign ||
                !range_ok(off, bytes) || (off + bytes) / sizeof(float) > UINT32_MAX ||
                (!offsets.missing() && offsets.field(name).uint() != off))
                throw std::runtime_error("Invalid Silero VAD tensor descriptor for " + name);
            spans.emplace_back(off, off + bytes);
            p.offsets[slot] = uint32_t(off / sizeof(float));
        };
        bind(0, "stft", {fft, 2, bins});
        const uint32_t channels[] = {bins, 128, 64, 64, 128};
        for (int layer = 0; layer < 4; ++layer) {
            const auto name = "conv." + std::to_string(layer);
            bind(1 + 2 * layer, name + ".weight", {3, channels[layer], channels[layer + 1]});
            bind(2 + 2 * layer, name + ".bias", {channels[layer + 1]});
        }
        for (uint32_t layer = 0; layer < p.layers; ++layer) {
            const auto name = "lstm." + std::to_string(layer);
            bind(9 + 2 * layer, name + ".weight", {256, 4, 128});
            bind(10 + 2 * layer, name + ".bias", {4, 128});
        }
        bind(13, "head.weight", {128});
        bind(14, "head.bias", {1});
    }
    if (!model_count || model_count != models.size() || spans.size() != tensors.size() ||
        (!offsets.missing() && offsets.size() != spans.size()))
        throw std::runtime_error("Unexpected Silero VAD manifest entries");
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1].second)
            throw std::runtime_error("Overlapping Silero VAD tensor spans");
    }
    return result;
}

} // namespace silero_vad
