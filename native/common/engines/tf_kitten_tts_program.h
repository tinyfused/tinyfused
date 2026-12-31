// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tfkitten {

constexpr int max_tokens = 512;
constexpr int max_frames = 4096;
constexpr int style_width = 128;
constexpr int samples_per_frame = 600;
constexpr int harmonic_width = 22; // sizes and angles of 11 frequencies
constexpr int harmonic_rows(int frames) { return frames * samples_per_frame / 5 + 1; }
constexpr int threads = 128;
constexpr size_t style_offset = 2048;
constexpr size_t speed_offset = 3072;
constexpr size_t seed_offset = 3328;
constexpr size_t alignment_offset = 3584;
constexpr size_t input_bytes = alignment_offset + max_frames * sizeof(int32_t);
constexpr int stats_rows = 512; // rows reduced by one SIMD group
constexpr int tile_rows = 32, tile_cols = 16; // outputs of one SIMD group in kitten_conv
constexpr float residual_divisor = 1.4142135623730951f;

struct Geometry {
    int hidden, layers, bert, intermediate, decoder, vocoder, vocab, positions, mini;

    void validate() const {
        const bool full = mini == 1 && hidden == 512 && layers == 3 && bert == 768 &&
                          intermediate == 2048 && decoder == 1024 && vocoder == 512;
        const bool nano = mini == 0 && hidden == 256 && layers == 3 && bert == 768 &&
                          intermediate == 2048 && decoder == 192 && vocoder == 192;
        const bool pico = mini == 0 && hidden == 192 && layers == 2 && bert == 384 &&
                          intermediate == 1024 && decoder == 128 && vocoder == 128;
        if (!(full || nano || pico) || vocab != 178 || positions != max_tokens)
            throw std::runtime_error("Unsupported KittenTTS geometry");
    }
};
static_assert(sizeof(Geometry) == 9 * sizeof(int32_t));

struct Weight {
    size_t offset, bytes;
};
using Weights = std::unordered_map<std::string, Weight>;

inline const Weight& require(const Weights& weights, const std::string& name, size_t bytes) {
    const auto it = weights.find(name);
    if (it == weights.end()) throw std::runtime_error("Missing KittenTTS tensor " + name);
    if (it->second.bytes != bytes) throw std::runtime_error("Wrong size for KittenTTS tensor " + name);
    return it->second;
}

enum class Space { weight, input, encoder, scratch };
struct Value {
    Space space;
    int rows, cols;
    size_t offset;
    int count() const { return rows * cols; }
};

using Index = int;
constexpr Index none = -1;

enum class Op { gemm, point, layer, instance, attention, lstm, phase, excitation, stft, spectrum, inverse, audio,
                // Fused layers. The kernels differ for each backend, and only Metal has the last one.
                stats, style, activate, conv, dot, heads };

enum class Point { embedding, bias, leaky, sum, concat, im2col, col2im, pool, nearest, align, duration, reflection };

inline const char* kernel_name(Op op) {
    constexpr std::array names = {"", "kitten_point", "kitten_layer", "kitten_instance", "kitten_attention",
                                  "kitten_lstm", "kitten_phase", "kitten_excitation", "kitten_stft",
                                  "kitten_spectrum", "kitten_inverse", "kitten_audio",
                                  "kitten_stats", "kitten_style", "kitten_activate", "kitten_conv", "kitten_dot", "kitten_heads"};
    return names.at(static_cast<size_t>(op));
}

// Decoder inputs computed outside the engine, one row per frame of `text`, two of `pitch` and `energy`, and
// harmonic_rows of `harmonics`. The network reads the angles of the harmonics, which jump by a full turn where a value
// crosses the negative real axis. So they come from the original with the PyTorch in use, not from kernels that round
// like one of its versions.
struct Features {
    const float *text, *pitch, *energy, *harmonics;
};

inline void validate_input(const Geometry& g, const int32_t* ids, int tokens, const float* style, float speed) {
    if (!ids || !style || tokens < 1 || tokens > max_tokens || !std::isfinite(speed) || speed <= 0.f)
        throw std::invalid_argument("Invalid KittenTTS token count, style or speed");
    for (int i = 0; i < tokens; ++i)
        if (ids[i] < 0 || ids[i] >= g.vocab) throw std::invalid_argument("KittenTTS token is out of range");
    for (int i = 0; i < 2 * style_width; ++i)
        if (!std::isfinite(style[i])) throw std::invalid_argument("KittenTTS style must be finite");
}

inline void validate_features(const Features& x, int frames, const float* style) {
    if (!x.text || !x.pitch || !x.energy || !x.harmonics || !style || frames < 1 || frames > max_frames)
        throw std::invalid_argument("Invalid KittenTTS features, style or frame count");
}

inline int align(const int32_t* durations, int tokens, int32_t* alignment) {
    int frames = 0;
    for (int i = 0; i < tokens; ++i) {
        const int length = durations[i];
        if (length < 1 || length > max_frames - frames)
            throw std::runtime_error("KittenTTS duration exceeds the frame limit");
        std::fill_n(alignment + frames, length, i);
        frames += length;
    }
    return frames;
}

struct Params {
    int op = 0, rows = 0, cols = 0, a = 0, b = 0, c = 0, d = 0, e = 0;
    float scale = 0, extra = 0;
};

struct Call {
    Op op;
    std::array<Index, 5> inputs;
    Index output;
    Params params;
    int groups;
};

struct Program {
    std::vector<Value> values;
    std::vector<Call> calls;
    size_t bytes = 0;

    void layout(std::initializer_list<Index> outputs) {
        std::vector<int> uses(values.size(), 0);
        for (Index id : outputs) ++uses[id];
        for (const Call& call : calls)
            for (Index id : call.inputs)
                if (id != none) ++uses[id];
        struct Block { size_t bytes, offset; };
        std::vector<Block> free;
        auto aligned = [](const Value& v) { return (v.count() * sizeof(float) + 255) & ~size_t(255); };
        for (const Call& call : calls) {
            Value& out = values[call.output];
            const size_t need = aligned(out);
            auto best = free.end();
            for (auto block = free.begin(); block != free.end(); ++block)
                if (block->bytes >= need && (best == free.end() || best->bytes > block->bytes)) best = block;
            if (best == free.end()) {
                out.offset = bytes;
                bytes += need;
            } else {
                out.offset = best->offset;
                best->offset += need;
                best->bytes -= need;
                if (!best->bytes) free.erase(best);
            }
            for (Index id : call.inputs) {
                if (id == none || --uses[id] != 0 || values[id].space != Space::scratch) continue;
                const Value& value = values[id];
                free.push_back({aligned(value), value.offset});
            }
        }
    }
};

class Builder {
public:
    Program program;
    explicit Builder(const Weights& weights, bool fused = false) : weights_(weights), fused_(fused) {}

    const Value& value(Index id) const { return program.values[id]; }

    Index data(Space space, int rows, int cols, size_t offset) {
        const Index id = static_cast<Index>(program.values.size());
        program.values.push_back({space, rows, cols, offset});
        return id;
    }

    Index weight(const std::string& name, int rows, int cols) {
        const auto& tensor = require(weights_, name, size_t(rows) * cols * sizeof(float));
        return data(Space::weight, rows, cols, tensor.offset);
    }

    Index emit(Op op, int rows, int cols, std::initializer_list<Index> inputs, Params p = {}, int groups = 0) {
        const Index out = data(Space::scratch, rows, cols, 0);
        Call call{op, {none, none, none, none, none}, out, p, groups ? groups : (rows * cols + threads - 1) / threads};
        std::copy(inputs.begin(), inputs.end(), call.inputs.begin());
        program.calls.push_back(call);
        return out;
    }

    Index point(Point op, int rows, int cols, std::initializer_list<Index> inputs, Params p = {}) {
        p.op = int(op);
        p.rows = rows;
        p.cols = cols;
        return emit(Op::point, rows, cols, inputs, p);
    }

    Index embed(Index tokens, Index table, Index position = none) {
        Params p;
        p.a = position != none;
        return point(Point::embedding, value(tokens).rows, value(table).cols, {tokens, table, position}, p);
    }

    Index matrix(Index input, Index w) {
        return emit(Op::gemm, value(input).rows, value(w).rows, {input, w});
    }

    // x * w + bias, with an optional GELU.
    Index product(Index x, Index w, Index offset = none, bool gelu = false) {
        if (!fused_) {
            const auto y = matrix(x, w);
            return offset == none ? y : bias(y, offset, gelu);
        }
        Params p;
        p.rows = value(x).rows;
        p.cols = value(x).cols;
        p.a = value(w).rows;
        p.b = 1;
        p.e = (offset != none ? 1 : 0) | (gelu ? 2 : 0);
        p.scale = 1.f;
        const bool tiled = p.a % 8 == 0 || p.a >= tile_cols;
        return emit(tiled ? Op::conv : Op::dot, p.rows, p.a, {x, w, offset}, p, tiled ? tiles(p.rows, p.a) : 0);
    }

    static int tiles(int rows, int cols) {
        return ((rows + tile_rows - 1) / tile_rows) * ((cols + tile_cols - 1) / tile_cols);
    }

    Index bias(Index x, Index bias, bool gelu = false) {
        Params p;
        p.a = gelu;
        return point(Point::bias, value(x).rows, value(x).cols, {x, bias}, p);
    }

    Index linear(Index x, const std::string& prefix, int cols, bool gelu = false) {
        const auto w = weight(prefix + ".weight", cols, value(x).cols);
        return product(x, w, weight(prefix + ".bias", 1, cols), gelu);
    }

    Index layer(Index x, Index gamma, Index beta, Index residual = none, float eps = 1e-5f, float slope = 1.f) {
        Params p;
        p.rows = value(x).rows;
        p.cols = value(x).cols;
        p.a = residual != none;
        p.scale = eps;
        p.extra = slope;
        return emit(Op::layer, p.rows, p.cols, {x, gamma, beta, residual}, p, p.rows);
    }

    Index layer(Index x, const std::string& prefix, Index residual = none, float eps = 1e-5f) {
        const int c = value(x).cols;
        return layer(x, weight(prefix + ".weight", 1, c), weight(prefix + ".bias", 1, c), residual, eps);
    }

    Index adaptive_layer(Index x, Index style, const std::string& prefix) {
        const int cols = value(x).cols;
        const auto affine = linear(style, prefix, 2 * cols);
        Params p;
        p.rows = value(x).rows;
        p.cols = cols;
        p.a = 2;
        p.scale = 1e-5f;
        p.extra = 1.f;
        return emit(Op::layer, p.rows, p.cols, {x, affine}, p, p.rows);
    }

    Index instance(Index x, Index style, const std::string& prefix, const std::string& snake = {}) {
        const int rows = value(x).rows, cols = value(x).cols;
        const auto affine = linear(style, prefix + ".fc", 2 * cols);
        Params p;
        p.rows = rows;
        p.cols = cols;
        p.a = !snake.empty();
        const auto alpha = p.a ? weight(snake, 1, cols) : none;
        p.b = weights_.count(prefix + ".norm.weight") != 0;
        const auto norm_gain = p.b ? weight(prefix + ".norm.weight", 1, cols) : none;
        const auto norm_bias = p.b ? weight(prefix + ".norm.bias", 1, cols) : none;
        return emit(Op::instance, rows, cols, {x, affine, alpha, norm_gain, norm_bias}, p, cols);
    }

    Index leaky(Index x, float slope) {
        Params p;
        p.scale = slope;
        return point(Point::leaky, value(x).rows, value(x).cols, {x}, p);
    }

    Index sum(Index x, Index y, float scale = 1.f) {
        Params p;
        p.scale = scale;
        return point(Point::sum, value(x).rows, value(x).cols, {x, y}, p);
    }

    Index concat(Index x, Index y, Index z = none, Index w = none) {
        Params p;
        p.a = value(x).cols;
        p.b = value(y).cols;
        p.c = z == none ? 0 : value(z).cols;
        p.d = value(y).rows == 1;
        return point(Point::concat, value(x).rows, p.a + p.b + p.c + (w == none ? 0 : value(w).cols), {x, y, z, w}, p);
    }

    Index conv(Index x, const std::string& prefix, int out, int kernel, int padding, int stride = 1, int dilation = 1, bool has_bias = true) {
        const int rows = value(x).rows, cols = value(x).cols;
        const int out_rows = (rows + 2 * padding - 1 - dilation * (kernel - 1)) / stride + 1;
        Params p;
        p.a = rows;
        p.b = cols;
        p.c = stride;
        p.d = padding;
        p.e = dilation;
        const auto window = (kernel == 1 && stride == 1) ? x : point(Point::im2col, out_rows, kernel * cols, {x}, p);
        const auto w = weight(prefix + ".weight", out, kernel * cols);
        return product(window, w, has_bias ? weight(prefix + ".bias", 1, out) : none);
    }

    bool can_fuse(int in, int out) const {
        return fused_ && in % 8 == 0 && out % 8 == 0;
    }

    // Instance normalization, activation and a same-length convolution, then
    // (result + residual) / divisor.
    Index fused_conv(Index x, Index style, const std::string& norm, const std::string& snake,
                     const std::string& prefix, int out, int kernel, int dilation,
                     Index residual = none, float divisor = 1.f) {
        const int rows = value(x).rows, cols = value(x).cols, padding = dilation * (kernel - 1) / 2;
        Params p;
        p.rows = rows;
        p.cols = cols;
        p.a = !snake.empty();
        const int blocks = (rows + stats_rows - 1) / stats_rows;
        const auto stats = emit(Op::stats, blocks, 2 * cols, {x}, p, blocks * cols / 4);
        const auto coefs = emit(Op::style, cols, 4,
                                {stats, style, weight(norm + ".fc.weight", 2 * cols, style_width),
                                 weight(norm + ".fc.bias", 1, 2 * cols)},
                                p, (cols + threads - 1) / threads);
        p.b = padding;
        p.c = weights_.count(norm + ".norm.weight") != 0;
        const auto alpha = p.a ? weight(snake, 1, cols) : none;
        const auto norm_gain = p.c ? weight(norm + ".norm.weight", 1, cols) : none;
        const auto norm_bias = p.c ? weight(norm + ".norm.bias", 1, cols) : none;
        // The last tile of the convolution may read past the padding.
        const int padded = rows + 2 * padding + tile_rows - 1;
        const auto active = emit(Op::activate, padded, cols, {x, coefs, alpha, norm_gain, norm_bias}, p,
                                 (padded * (cols / 4) + threads - 1) / threads);
        p.a = out;
        p.b = kernel;
        p.c = dilation;
        p.d = residual != none;
        p.e = 1;
        p.scale = divisor;
        return emit(Op::conv, rows, out,
                    {active, weight(prefix + ".weight", out, kernel * cols), weight(prefix + ".bias", 1, out), residual},
                    p, tiles(rows, out));
    }

    Index transpose(Index x, const std::string& prefix, int out, int stride) {
        const int rows = value(x).rows;
        const auto w = weight(prefix + ".weight", 2 * stride * out, value(x).cols);
        const auto products = product(x, w);
        Params p;
        p.a = stride;
        p.b = rows;
        return point(Point::col2im, rows * stride, out, {products, weight(prefix + ".bias", 1, out)}, p);
    }

    Index res_block(Index x, Index style, const std::string& prefix, int out, bool up = false) {
        const int in = value(x).cols;
        auto shortcut = [&] {
            const auto skip = up ? point(Point::nearest, 2 * value(x).rows, in, {x}) : x;
            return in == out ? skip : conv(skip, prefix + ".conv1x1", out, 1, 0, 1, 1, false);
        };
        Index main;
        if (!up && can_fuse(in, out)) {
            main = fused_conv(x, style, prefix + ".norm1", {}, prefix + ".conv1", out, 3, 1);
        } else {
            main = instance(x, style, prefix + ".norm1");
            if (up) {
                main = point(Point::pool, 2 * value(x).rows, in,
                             {main, weight(prefix + ".pool.weight", in, 3), weight(prefix + ".pool.bias", 1, in)});
            }
            main = conv(main, prefix + ".conv1", out, 3, 1);
        }
        if (can_fuse(out, out))
            return fused_conv(main, style, prefix + ".norm2", {}, prefix + ".conv2", out, 3, 1,
                              shortcut(), residual_divisor);
        main = instance(main, style, prefix + ".norm2");
        main = conv(main, prefix + ".conv2", out, 3, 1);
        const auto skip = shortcut();
        Params p;
        p.a = 1;
        p.scale = residual_divisor;
        return point(Point::sum, value(main).rows, out, {main, skip}, p);
    }

    Index snake_block(Index x, Index style, const std::string& prefix, int kernel) {
        const int cols = value(x).cols;
        for (int i = 0; i < 3; ++i) {
            const std::string layer = std::to_string(i);
            const int dilation = 1 + 2 * i;
            const std::string adain1 = prefix + ".adain1." + layer, alpha1 = prefix + ".alpha1." + layer;
            const std::string adain2 = prefix + ".adain2." + layer, alpha2 = prefix + ".alpha2." + layer;
            if (can_fuse(cols, cols)) {
                const auto main = fused_conv(x, style, adain1, alpha1, prefix + ".convs1." + layer, cols, kernel, dilation);
                x = fused_conv(main, style, adain2, alpha2, prefix + ".convs2." + layer, cols, kernel, 1, x);
                continue;
            }
            auto main = instance(x, style, adain1, alpha1);
            main = conv(main, prefix + ".convs1." + layer, cols, kernel, dilation * (kernel - 1) / 2, 1, dilation);
            main = instance(main, style, adain2, alpha2);
            main = conv(main, prefix + ".convs2." + layer, cols, kernel, (kernel - 1) / 2);
            x = sum(x, main);
        }
        return x;
    }

    Index lstm(Index x, const std::string& prefix, int hidden) {
        const int rows = value(x).rows;
        const auto w = weight(prefix + ".lstm.input", 8 * hidden, value(x).cols);
        const auto gates = product(x, w, weight(prefix + ".lstm.bias", 1, 8 * hidden));
        const auto recurrent = weight(prefix + ".lstm.recurrent", 2 * hidden, 4 * hidden);
        Params p;
        p.rows = rows;
        p.cols = hidden;
        return emit(Op::lstm, rows, 2 * hidden, {gates, recurrent}, p, 2);
    }

private:
    const Weights& weights_;
    bool fused_;
};

struct Encoding {
    Program program;
    size_t duration, text, prosody;
};

inline Encoding encode(const Weights& weights, const Geometry& g, int tokens, bool fused = false) {
    Builder b(weights, fused);
    const auto ids = b.data(Space::input, tokens, 1, 0);
    const auto style = b.data(Space::input, 1, style_width, style_offset + style_width * sizeof(float));
    const auto speed = b.data(Space::input, 1, 1, speed_offset);
    const std::string emb = "bert.embeddings.";
    const auto words = b.weight(emb + "word_embeddings.weight", g.vocab, 128);
    const auto pos = b.weight(emb + "position_embeddings.weight", g.positions, 128);
    auto bert = b.layer(b.embed(ids, words, pos), emb + "LayerNorm", none, 1e-12f);
    bert = b.linear(bert, "bert.encoder.embedding_hidden_mapping_in", g.bert);
    const std::string layer = "bert.encoder.albert_layer_groups.0.albert_layers.0.";
    Params attention;
    attention.rows = tokens;
    attention.cols = g.bert;
    const int heads = g.bert / 64;
    for (int i = 0; i < 12; ++i) {
        auto qkv = b.linear(bert, "bert.qkv", 3 * g.bert);
        auto attended = b.emit(fused ? Op::heads : Op::attention, tokens, g.bert, {qkv}, attention,
                               (fused ? (tokens + 7) / 8 : tokens) * heads);
        auto output = b.linear(attended, layer + "attention.dense", g.bert);
        bert = b.layer(output, layer + "attention.LayerNorm", bert, 1e-12f);
        auto inner = b.linear(bert, layer + "ffn", g.intermediate, true);
        output = b.linear(inner, layer + "ffn_output", g.bert);
        bert = b.layer(output, layer + "full_layer_layer_norm", bert, 1e-12f);
    }
    auto prosody = b.concat(b.linear(bert, "bert_encoder", g.hidden), style);
    const std::string duration = "predictor.text_encoder.lstms.";
    for (int i = 0; i < g.layers; ++i) {
        prosody = b.lstm(prosody, duration + std::to_string(2 * i), g.hidden / 2);
        prosody = b.adaptive_layer(prosody, style, duration + std::to_string(2 * i + 1) + ".fc");
        prosody = b.concat(prosody, style);
    }
    const auto duration_hidden = b.lstm(prosody, "predictor.lstm", g.hidden / 2);
    const auto logits = b.linear(duration_hidden, "predictor.duration_proj.linear_layer", 50);
    const auto durations = b.point(Point::duration, tokens, 1, {logits, speed});
    auto text = b.embed(ids, b.weight("text_encoder.embedding.weight", g.vocab, g.hidden));
    for (int i = 0; i < g.layers; ++i) {
        const std::string prefix = "text_encoder.cnn." + std::to_string(i);
        text = b.conv(text, prefix + ".0", g.hidden, 5, 2);
        text = b.layer(text, b.weight(prefix + ".1.gamma", 1, g.hidden),
                       b.weight(prefix + ".1.beta", 1, g.hidden), none, 1e-5f, 0.2f);
    }
    text = b.lstm(text, "text_encoder.lstm", g.hidden / 2);
    b.program.layout({durations, text, prosody});
    const size_t d = b.value(durations).offset, t = b.value(text).offset, p = b.value(prosody).offset;
    return {std::move(b.program), d, t, p};
}

struct Decoding {
    Program program;
    size_t waveform;
    std::array<size_t, 4> features;  // where the program expects text, pitch, energy and harmonics

    // Hands every row of `x` with its place in the scratch buffer to copy(offset, data, count).
    template <class Copy> void place(const Features& x, const Geometry& g, int frames, Copy copy) const {
        copy(features[0], x.text, size_t(frames) * g.hidden);
        copy(features[1], x.pitch, size_t(2) * frames);
        copy(features[2], x.energy, size_t(2) * frames);
        copy(features[3], x.harmonics, size_t(harmonic_rows(frames)) * harmonic_width);
    }
};

struct Prediction {
    Index text, pitch, energy;
};

// Sizes and angles of the excitation, with noise from the seed.
inline Index excite(Builder& b, Index pitch, int frames) {
    const int audio = frames * samples_per_frame;
    const std::string source = "decoder.generator.m_source.l_linear.";
    Params phase;
    phase.rows = 2 * frames;
    const auto phase_values = b.emit(Op::phase, phase.rows, 9, {pitch}, phase, 1);
    Params excitation;
    excitation.rows = audio;
    excitation.a = phase.rows;
    const auto wave = b.emit(Op::excitation, audio, 1,
                             {pitch, phase_values, b.weight(source + "weight", 1, 9), b.weight(source + "bias", 1, 1),
                              b.data(Space::input, 1, 1, seed_offset)}, excitation);
    Params stft;
    stft.rows = harmonic_rows(frames);
    stft.a = audio;
    return b.emit(Op::stft, stft.rows, harmonic_width, {wave}, stft);
}

inline Prediction predict(Builder& b, const Geometry& g, int tokens, int frames, const Encoding& encoded) {
    const auto style = b.data(Space::input, 1, style_width, style_offset + style_width * sizeof(float));
    const auto alignment = b.data(Space::input, frames, 1, alignment_offset);
    const auto text = b.data(Space::encoder, tokens, g.hidden, encoded.text);
    const auto prosody = b.data(Space::encoder, tokens, g.hidden + style_width, encoded.prosody);
    const auto asr = b.point(Point::align, frames, g.hidden, {text, alignment});
    const auto pred = b.point(Point::align, frames, g.hidden + style_width, {prosody, alignment});
    const auto shared = b.lstm(pred, "predictor.shared", g.hidden / 2);
    auto head = [&](const std::string& name) {
        auto x = b.res_block(shared, style, "predictor." + name + ".0", g.hidden);
        x = b.res_block(x, style, "predictor." + name + ".1", g.hidden / 2, true);
        x = b.res_block(x, style, "predictor." + name + ".2", g.hidden / 2);
        return b.linear(x, "predictor." + name + "_proj", 1);
    };
    const auto pitch = head("F0");
    return {asr, pitch, head("N")};
}

// Expands the encoder output to frames and predicts pitch, energy and harmonics. Without `encoded` the caller writes
// all four into the scratch buffer.
inline Decoding decode(const Weights& weights, const Geometry& g, int tokens, int frames, const Encoding* encoded,
                       bool fused = false) {
    Builder b(weights, fused);
    const auto style = b.data(Space::input, 1, style_width, style_offset);
    const int audio = frames * samples_per_frame;
    // Host-provided values stay live in the scratch buffer until their last call.
    // The usual scratch allocator can reuse these bytes afterwards.
    auto host = [&](int rows, int cols) {
        const auto id = b.data(Space::scratch, rows, cols, b.program.bytes);
        b.program.bytes += (b.value(id).count() * sizeof(float) + 255) & ~size_t(255);
        return id;
    };
    const auto [asr, pitch, noise] = encoded ? predict(b, g, tokens, frames, *encoded)
                                             : Prediction{host(frames, g.hidden), host(2 * frames, 1), host(2 * frames, 1)};
    const int bins = harmonic_rows(frames);
    const auto given = encoded ? none : host(bins, harmonic_width);
    const std::array<size_t, 4> features = {b.value(asr).offset, b.value(pitch).offset, b.value(noise).offset,
                                            encoded ? 0 : b.value(given).offset};
    const auto pitch_down = b.conv(pitch, "decoder.F0_conv", 1, 3, 1, 2);
    const auto noise_down = b.conv(noise, "decoder.N_conv", 1, 3, 1, 2);
    const auto asr_res = b.linear(asr, "decoder.asr_res.0", 64);
    auto x = b.res_block(b.concat(asr, pitch_down, noise_down), style, "decoder.encode", g.decoder);
    for (int i = 0; i < 4; ++i) {
        const bool last = i == 3;
        x = b.res_block(b.concat(x, asr_res, pitch_down, noise_down), style,
                        "decoder.decode." + std::to_string(i), last ? g.vocoder : g.decoder, last);
    }

    const std::string gen = "decoder.generator.";
    const auto harmonics = encoded ? excite(b, pitch, frames) : given;
    const int blocks = g.mini ? 3 : 2;
    for (int stage = 0; stage < 2; ++stage) {
        const bool last = stage == 1;
        const std::string suffix = std::to_string(stage);
        const int channels = g.vocoder >> (stage + 1);
        auto harmonic = b.conv(harmonics, gen + "noise_convs." + suffix,
                               channels, last ? 1 : 12, last ? 0 : 3, last ? 1 : 6);
        harmonic = b.snake_block(harmonic, style, gen + "noise_res." + suffix, last ? 11 : 7);
        x = b.transpose(b.leaky(x, 0.1f), gen + "ups." + suffix, channels, last ? 6 : 10);
        if (last) x = b.point(Point::reflection, b.value(x).rows + 1, channels, {x});
        x = b.sum(x, harmonic);
        const auto base = x;
        for (int i = 0; i < blocks; ++i) {
            const int kernel = g.mini ? 3 + 4 * i : 3;
            const auto part = b.snake_block(base, style, gen + "resblocks." + std::to_string(stage * blocks + i), kernel);
            x = i == 0 ? part : b.sum(x, part, i == blocks - 1 ? 1.f / blocks : 1.f);
        }
    }
    const auto post = b.conv(b.leaky(x, 0.01f), gen + "conv_post", 22, 7, 3);
    Params spec;
    spec.rows = bins;
    spec.a = g.mini;
    auto spectrum = b.emit(Op::spectrum, bins, 22, {post}, spec, (11 * bins + threads - 1) / threads);
    auto time = b.emit(Op::inverse, bins, 20, {spectrum}, spec);
    Params overlap;
    overlap.rows = audio;
    overlap.a = bins;
    auto waveform = b.emit(Op::audio, audio, 1, {time}, overlap);
    b.program.layout({waveform});
    const size_t offset = b.value(waveform).offset;
    return {std::move(b.program), offset, features};
}

} // namespace tfkitten
