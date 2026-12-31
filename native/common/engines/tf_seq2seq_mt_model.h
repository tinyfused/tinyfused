// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#include "tf_beam_search.h"

namespace tfmt {

enum Epi { Store, Silu, Gelu, Relu, Residual };
enum Quant { Fp16, Q8, Q4, Bf12 };
enum Op { Embed, Norm, EncoderAttention, SaveCross, SaveSelf, DecoderAttention,
          Gemv, Head, Select, Advance, GemmFallback, ApplyEpi, EncoderFlash,
          BeamEmbed, BeamSaveSelf, BeamAttention, BeamScores, BeamSelect, OpCount };
constexpr const char* kernel_names[] = {
    "mt_embed", "mt_norm", "mt_encoder_attention", "mt_save_cross", "mt_save_self",
    "mt_decoder_attention", "mt_gemv", "mt_head", "mt_select", "mt_advance",
    "mt_gemm_fallback", "mt_apply_epi", "mt_encoder_flash",
    "mt_beam_embed", "mt_beam_save_self", "mt_beam_attention", "mt_beam_scores", "mt_beam_select",
};

// Layouts shared by the host and both GPU modules.
struct Params {
    int rows = 0, d = 0, n = 0, k = 0, heads = 0, capacity = 0;
    int mode = 0, epi = 0, quant = 0, pad = 0, base = 0, parts = 0, escapes = 0;
    float scale = 1, eps = 1e-5f;
    int step = 0, layer = 0, keep = 0; // beam decoding: position, decoder layer, candidates per row
};
struct State {
    int step, count, done, source_len, prefix_len, limit, forced_bos, capture;
};
struct SourceToken { int id, pos; };
// One beam row: its sentence's tokens in BeamSource and cross cache in BeamCross (in halves).
struct BeamRow { int source_off, source_len, cross_off, unused; };
struct Candidate { float value; int token; };
constexpr int head_rows = 8; // Minimum vocabulary rows per argmax workgroup.
constexpr int steps_per_batch = 8;
constexpr int attention_keys = 64;   // keys of one head that one CUDA block of decoder attention scans
constexpr int max_beams = 8;          // keep() = 2 * beams candidates per row, at most 16
constexpr int max_beam_rows = 128;    // batch * beams decoded together
constexpr int beam_chunk = 4096;      // vocabulary entries per scoring workgroup
constexpr int beam_part_stride = 2 + 2 * 2 * max_beams; // peak, sum, then (value, token) pairs

enum Slot { Weight, Source, Tokens, Control, X, Normalized, Qkv, Attended, Ffn, Projection,
            SelfCache, CrossCache, Candidates, Logits, AttentionParts,
            BeamTokens, BeamTable, BeamRows, BeamSource, BeamCross, BeamSelf, BeamLogits, BeamParts,
            BeamOut, SlotCount,
            BfHi, BfLo, BfRows, BfCols, BfValues };
struct Ref { Slot slot = Weight; size_t off = 0; };
struct Tensor { size_t off = 0; };
inline Ref w(Tensor t) { return {Weight, t.off}; }
struct Linear {
    Tensor weight, bias, packed, scale;
    Ref hi, lo, row_ptr, cols, values;
    bool bf12 = false, escapes = false;
};
struct NormWeights { Tensor weight, bias; };
struct Layer {
    Linear qkv, out, fc1, fc2, query, cross_kv, cross_out;
    NormWeights self_norm, cross_norm, ffn_norm;
};
struct Model {
    bool pre = false;
    Quant quant = Fp16;
    Epi activation = Store;
    int d = 0, vocab = 0, enc_heads = 0, dec_heads = 0, enc_ff = 0, dec_ff = 0;
    int max_pos = 0, pad = 0, start = 0, eos = 0, suppress = -1;
    float scale = 1, eps = 1e-5f;
    Tensor source_embed, target_embed, positions;
    Linear head;
    NormWeights enc_norm, dec_norm;
    std::vector<Layer> enc, dec;

    template<class Pack>
    void pack_decoder(Pack pack) {
        pack(head, vocab, d);
        for (auto& layer : dec) {
            pack(layer.qkv, 3 * d, d);
            pack(layer.out, d, d);
            pack(layer.fc1, dec_ff, d);
            pack(layer.fc2, d, dec_ff);
            pack(layer.query, d, d);
            pack(layer.cross_out, d, d);
        }
    }
};

// BF12 stores the low four exponent bits and the upper seven mantissa bits.
// The signed zero encoding marks an escape so lookup preserves the original
// FP16 value in its original accumulation lane.
inline bool bf12_escape(uint16_t bits) {
    return (bits & 0x4007u) != 0 || bits == 0x8000u;
}

inline size_t bf12_escape_limit(int rows, int width) {
    const size_t savings = size_t(rows) * width / 2;
    const size_t overhead = (size_t(rows) + 1) * sizeof(int32_t);
    return savings > overhead ? std::min<size_t>(4096, (savings - overhead) / 4) : 0;
}

// Reader methods expose only typed manifest fields. The geometry is checked before any dispatch.
template<class Reader, class Range>
Model read_model(const Reader& json, size_t file_size, Range range_ok) {
    auto arch = json.string("arch");
    if (json.string("format") != "tfw_seq2seq_mt" || json.integer("version") != 1 ||
        (arch != "marian" && arch != "nllb") || json.integer("total_bytes") != file_size)
        throw std::runtime_error("Invalid seq2seq_mt format, version, architecture or file size");
    Model m;
    m.pre = arch == "nllb";
    auto quant = json.string("decoder_quant");
    if (quant == "q8") m.quant = Q8;
    else if (quant == "q4") m.quant = Q4;
    else if (quant == "bf12") m.quant = Bf12;
    else if (quant != "fp16") throw std::runtime_error("Invalid decoder_quant");
    const bool packed = m.quant == Q8 || m.quant == Q4;
    auto bounded = [&](const char* key, int lo, int hi) {
        auto value = json.integer(key);
        if (value > uint64_t(hi) || value < uint64_t(lo))
            throw std::runtime_error(std::string("Invalid ") + key);
        return int(value);
    };
    m.d = bounded("d_model", 8, 4096);
    m.vocab = bounded("vocab_size", 2, 1048576);
    m.enc_heads = bounded("enc_heads", 1, m.d);
    m.dec_heads = bounded("dec_heads", 1, m.d);
    m.enc_ff = bounded("enc_ffn_dim", 8, 16384);
    m.dec_ff = bounded("dec_ffn_dim", 8, 16384);
    m.max_pos = bounded("max_positions", 2, 4096);
    m.pad = bounded("pad_token_id", 0, m.vocab - 1);
    m.start = bounded("decoder_start_token_id", 0, m.vocab - 1);
    m.eos = bounded("eos_token_id", 0, m.vocab - 1);
    m.suppress = bounded("suppress_token_id_plus_one", 0, m.vocab) - 1;
    m.enc.resize(bounded("enc_layers", 1, 64));
    m.dec.resize(bounded("dec_layers", 1, 64));
    if (m.d % 8 || m.enc_ff % 8 || m.dec_ff % 8 || m.d % m.enc_heads ||
        m.d % m.dec_heads || m.d / m.enc_heads > 256 || m.d / m.dec_heads > 256 ||
        (m.pre && m.pad != 1) || m.suppress == m.eos)
        throw std::runtime_error("Invalid attention, feed-forward or token geometry");
    m.scale = json.boolean("scale_embedding") ? std::sqrt(float(m.d)) : 1.0f;
    m.eps = json.number("layer_norm_eps");
    if (!std::isfinite(m.eps) || m.eps <= 0 || m.eps > 0.1f)
        throw std::runtime_error("Invalid layer_norm_eps");
    auto activation = json.string("activation");
    if (m.pre && activation == "relu") m.activation = Relu;
    else if (!m.pre && activation == "silu") m.activation = Silu;
    else if (!m.pre && activation == "gelu") m.activation = Gelu;
    else throw std::runtime_error("Invalid activation for seq2seq_mt architecture");

    std::vector<std::pair<size_t, size_t>> spans;
    auto require = [&](const std::string& name, size_t bytes) -> Tensor {
        auto span = json.span(name);
        if (span.first % 256 || span.second != bytes || !range_ok(span.first, bytes))
            throw std::runtime_error("Invalid tensor span for " + name);
        spans.emplace_back(span.first, span.first + bytes);
        return {span.first};
    };
    auto norm = [&](const std::string& name) -> NormWeights {
        return {require(name + ".weight", m.d * 4), require(name + ".bias", m.d * 4)};
    };
    auto linear = [&](const std::string& name, int n, int k, bool quantized, bool keep_fp16 = true) {
        Linear l;
        const size_t elements = size_t(n) * k;
        if (keep_fp16) l.weight = require(name + ".weight", elements * 2);
        l.bias = require(name + ".bias", size_t(n) * 4);
        if (quantized) {
            const bool q4 = m.quant == Q4;
            l.packed = require(name + (q4 ? ".q4" : ".q8"), q4 ? elements / 2 : elements);
            l.scale = require(name + ".scale", size_t(n) * (q4 ? (k + 31) / 32 : 1) * 4);
        }
        return l;
    };

    const size_t embed_bytes = size_t(m.vocab) * m.d * 2;
    m.source_embed = require("shared.weight", embed_bytes);
    m.target_embed = json.boolean("shared_embeddings")
        ? m.source_embed : require("target.weight", embed_bytes);
    m.positions = require("positions", size_t(m.max_pos + (m.pre ? 2 : 0)) * m.d * 4);
    bool tied = json.boolean("tied_head");
    m.head = linear("head", m.vocab, m.d, packed, !tied && !packed);
    if (tied) m.head.weight = m.target_embed;
    for (bool decoder : {false, true}) {
        auto& layers = decoder ? m.dec : m.enc;
        int ff = decoder ? m.dec_ff : m.enc_ff;
        bool compressed = decoder && packed;
        for (size_t i = 0; i < layers.size(); ++i) {
            const std::string prefix = std::string(decoder ? "dec." : "enc.") + std::to_string(i);
            auto& l = layers[i];
            l.qkv = linear(prefix + ".qkv", 3 * m.d, m.d, compressed, !compressed);
            l.out = linear(prefix + ".out", m.d, m.d, compressed, !compressed);
            l.fc1 = linear(prefix + ".fc1", ff, m.d, compressed, !compressed);
            l.fc2 = linear(prefix + ".fc2", m.d, ff, compressed, !compressed);
            l.self_norm = norm(prefix + ".self_norm");
            l.ffn_norm = norm(prefix + ".ffn_norm");
            if (decoder) {
                l.query = linear(prefix + ".query", m.d, m.d, compressed, !compressed);
                l.cross_kv = linear(prefix + ".cross_kv", 2 * m.d, m.d, false);
                l.cross_out = linear(prefix + ".cross_out", m.d, m.d, compressed, !compressed);
                l.cross_norm = norm(prefix + ".cross_norm");
            }
        }
        if (m.pre) (decoder ? m.dec_norm : m.enc_norm) = norm(decoder ? "dec.norm" : "enc.norm");
    }
    if (spans.size() != json.tensor_count()) throw std::runtime_error("Unexpected seq2seq_mt tensor");
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i)
        if (spans[i - 1].second > spans[i].first) throw std::runtime_error("Overlapping tensor spans");
    return m;
}

struct Request {
    const int* source;
    int source_len, bos;
    const int* prefix;
    int prefix_len, limit;
    bool interactive;
    int* output;
    int output_cap;
    double* stats; // encode ms, decode ms, longest GPU submission ms, accelerated GEMMs, graphs
    float* logits;
    size_t logits_cap;
};

inline State validate_request(const Model& m, const Request& r) {
    int prefix = r.prefix_len ? r.prefix_len : 1;
    if (!r.source || r.source_len < 1 || r.source_len > m.max_pos ||
        r.prefix_len < 0 || (r.prefix_len && !r.prefix) ||
        prefix > m.max_pos || r.limit < 1 || r.limit > m.max_pos - prefix + 1 ||
        !r.output || r.output_cap < r.limit || r.bos < -1 || r.bos >= m.vocab ||
        (r.bos >= 0 && prefix > 1) ||
        (r.logits && r.logits_cap < size_t(r.limit) * m.vocab))
        throw std::runtime_error("Invalid seq2seq_mt source, prefix, generation limit or output capacity");
    auto valid = [&](int id) { return id >= 0 && id < m.vocab; };
    if (!std::all_of(r.source, r.source + r.source_len, valid) ||
        (r.prefix_len && !std::all_of(r.prefix, r.prefix + r.prefix_len, valid)))
        throw std::runtime_error("Token ID outside seq2seq_mt vocabulary");
    if (std::all_of(r.source, r.source + r.source_len, [&](int id) { return id == m.pad; }))
        throw std::runtime_error("Source must have a non-padding token");
    return {0, 0, 0, r.source_len, prefix, r.limit, r.bos, int(r.logits != nullptr)};
}

inline std::vector<SourceToken> source_tokens(const Model& m, const Request& r) {
    std::vector<SourceToken> result;
    result.reserve(r.source_len);
    int position = m.pad;
    for (int i = 0; i < r.source_len; ++i) {
        int id = r.source[i];
        int pos = m.pre ? (id == m.pad ? m.pad : ++position) : i;
        result.push_back({id, pos});
    }
    return result;
}

// Values per lane of the CUDA decoder attention: a head of up to 256 values over 32 lanes.
inline int attention_columns(const Model& m) {
    int columns = 1;
    while (columns * 32 < m.d / m.dec_heads) columns *= 2;
    return columns;
}

inline std::array<size_t, SlotCount> buffer_sizes(const Model& m, State s) {
    size_t rows = s.source_len, d = m.d, length = s.prefix_len + s.limit;
    std::array<size_t, SlotCount> size{};
    size[Source] = rows * sizeof(SourceToken);
    size[Tokens] = length * sizeof(int);
    size[Control] = sizeof(State);
    size[X] = size[Normalized] = size[Attended] = rows * d * 2;
    size[Qkv] = rows * 3 * d * 2;
    size[Ffn] = std::max(rows * m.enc_ff, size_t(m.dec_ff)) * 2;
    size[Projection] = std::max<size_t>(3 * d, m.enc_ff) * rows * 4;
    size[SelfCache] = 2 * d * (length - 1) * m.dec.size() * 2;
    size[CrossCache] = 2 * d * rows * m.dec.size() * 2;
    size[Candidates] = ((size_t(m.vocab) + head_rows - 1) / head_rows) * 8;
    size[Logits] = s.capture ? size_t(s.limit) * m.vocab * 4 : 4;
    const size_t parts = (std::max(rows, length) + attention_keys - 1) / attention_keys;
    size[AttentionParts] = m.dec_heads * parts * (32 * attention_columns(m) + 32) * sizeof(float);
    return size;
}

// Encoder rows, the one-row greedy decoder (state on the GPU, GEMV), or the
// batched beam decoder (every row of every beam in one GEMM per projection).
enum Pass { Encoder, Greedy, Beam };

template<class Backend>
class Forward {
    Backend& gpu;
    const Model& m;
    State state;
    Ref cross;
    int beam_rows = 0;
    Params params(int rows) const {
        Params p;
        p.rows = rows;
        p.d = m.d;
        p.pad = m.pad;
        p.eps = m.eps;
        return p;
    }
    int rows(Pass pass) const {
        return pass == Encoder ? state.source_len : pass == Greedy ? 1 : beam_rows;
    }
    void embed(bool decoder) {
        auto p = params(decoder ? 1 : state.source_len);
        p.mode = decoder ? (m.pre ? 2 : 1) : 0;
        p.scale = m.scale;
        gpu.launch(Embed, (p.rows * m.d + 127) / 128, 128, p,
                   {w(decoder ? m.target_embed : m.source_embed), w(m.positions),
                    {Source}, {Tokens}, {Control}, {X}});
    }
    void norm(NormWeights l, Ref input, Ref output, Pass pass) {
        auto p = params(rows(pass));
        p.mode = pass == Greedy;
        gpu.launch(Norm, p.rows, 128, p, {input, w(l.weight), w(l.bias), output, {Control}});
    }
    void project(const Linear& l, Ref input, Ref output, int n, int k, Epi epi, Pass pass) {
        auto p = params(rows(pass));
        p.n = n;
        p.k = k;
        p.epi = epi;
        if (pass != Greedy) {
            gpu.gemm(l, input, output, p);
            return;
        }
        matvec(l, input, output, p, false);
    }
    Ref input(NormWeights n, Pass pass) {
        if (!m.pre) return {X};
        norm(n, {X}, {Normalized}, pass);
        return {Normalized};
    }
    void post(NormWeights n, Pass pass) {
        if (!m.pre) norm(n, {X}, {X}, pass);
    }
    void ffn(const Layer& layer, Pass pass) {
        int ff = pass == Encoder ? m.enc_ff : m.dec_ff;
        project(layer.fc1, input(layer.ffn_norm, pass), {Ffn}, ff, m.d, m.activation, pass);
        project(layer.fc2, {Ffn}, {X}, m.d, ff, Residual, pass);
        post(layer.ffn_norm, pass);
    }

public:
    // `cross` is where encode() stores the decoder's cross-attention keys and values.
    Forward(Backend& backend, const Model& model, State s, Ref cross_cache = {CrossCache, 0})
        : gpu(backend), m(model), state(s), cross(cross_cache) {}

    void encode() {
        embed(false);
        auto p = params(state.source_len);
        p.heads = m.enc_heads;
        p.scale = 1.0f / std::sqrt(float(m.d / m.enc_heads));
        for (const auto& layer : m.enc) {
            project(layer.qkv, input(layer.self_norm, Encoder), {Qkv}, 3 * m.d, m.d, Store, Encoder);
            gpu.encoder_attention(p);
            project(layer.out, {Attended}, {X}, m.d, m.d, Residual, Encoder);
            post(layer.self_norm, Encoder);
            ffn(layer, Encoder);
        }
        if (m.pre) norm(m.enc_norm, {X}, {X}, Encoder);
        p.heads = m.dec_heads;
        for (size_t i = 0; i < m.dec.size(); ++i) {
            project(m.dec[i].cross_kv, {X}, {Qkv}, 2 * m.d, m.d, Store, Encoder);
            gpu.launch(SaveCross, (p.rows * m.d + 127) / 128, 128, p,
                       {{Qkv}, cross_cache(i)});
        }
    }

    void step(bool prefill = false) {
        embed(true);
        auto p = params(1);
        p.heads = m.dec_heads;
        p.scale = 1.0f / std::sqrt(float(m.d / p.heads));
        for (size_t i = 0; i < m.dec.size(); ++i) {
            const auto& layer = m.dec[i];
            p.capacity = state.prefix_len + state.limit - 1;
            p.mode = 0;
            Ref self{SelfCache, i * p.capacity * 2 * m.d * 2};
            project(layer.qkv, input(layer.self_norm, Greedy), {Qkv}, 3 * m.d, m.d, Store, Greedy);
            gpu.launch(SaveSelf, (m.d + 127) / 128, 128, p, {{Qkv}, self, {Control}});
            gpu.decode_attention(p, self);
            project(layer.out, {Attended}, {X}, m.d, m.d, Residual, Greedy);
            post(layer.self_norm, Greedy);
            p.capacity = state.source_len;
            p.mode = 1;
            project(layer.query, input(layer.cross_norm, Greedy), {Qkv}, m.d, m.d, Store, Greedy);
            gpu.decode_attention(p, cross_cache(i));
            project(layer.cross_out, {Attended}, {X}, m.d, m.d, Residual, Greedy);
            post(layer.cross_norm, Greedy);
            ffn(layer, Greedy);
        }
        if (prefill) {
            gpu.launch(Advance, 1, 1, p, {{Control}});
            return;
        }
        if (m.pre) norm(m.dec_norm, {X}, {X}, Greedy);
        p.n = m.vocab;
        p.k = m.d;
        p.pad = m.suppress;
        p.rows = m.quant == Bf12 || m.quant == Q4 ? 2 * head_rows : head_rows;
        p.parts = (m.vocab + p.rows - 1) / p.rows;
        matvec(m.head, {X}, {Candidates}, p, true);
        p.mode = m.eos;
        gpu.launch(Select, 1, 128, p, {{Candidates}, {Control}, {Tokens}});
    }

    // One decoder position for `count` rows. Row r feeds BeamTokens[r] at position
    // `position` and reads its earlier keys from the cache slots in BeamTable row r.
    // BeamOut receives each row's top `keep` processed log-probabilities.
    void beam_step(int count, int position, int capacity, int keep, int suppress, bool renormalize) {
        beam_rows = count;
        auto p = params(count);
        p.step = position;
        p.capacity = capacity;
        p.mode = m.pre ? 2 : 1;
        p.scale = m.scale;
        gpu.launch(BeamEmbed, (count * m.d + 127) / 128, 128, p,
                   {w(m.target_embed), w(m.positions), {BeamTokens}, {X}});
        p.heads = m.dec_heads;
        p.scale = 1.0f / std::sqrt(float(m.d / p.heads));
        for (size_t i = 0; i < m.dec.size(); ++i) {
            const auto& layer = m.dec[i];
            const Ref self{BeamSelf, i * size_t(count) * capacity * 2 * m.d * 2};
            p.layer = int(i);
            project(layer.qkv, input(layer.self_norm, Beam), {Qkv}, 3 * m.d, m.d, Store, Beam);
            gpu.launch(BeamSaveSelf, (count * m.d + 127) / 128, 128, p, {{Qkv}, self});
            p.mode = 0;
            gpu.launch(BeamAttention, count * p.heads, 128, p,
                       {{Qkv}, self, {BeamTable}, {BeamRows}, {BeamSource}, {Attended}});
            project(layer.out, {Attended}, {X}, m.d, m.d, Residual, Beam);
            post(layer.self_norm, Beam);
            project(layer.query, input(layer.cross_norm, Beam), {Qkv}, m.d, m.d, Store, Beam);
            p.mode = 1;
            gpu.launch(BeamAttention, count * p.heads, 128, p,
                       {{Qkv}, {BeamCross}, {BeamTable}, {BeamRows}, {BeamSource}, {Attended}});
            project(layer.cross_out, {Attended}, {X}, m.d, m.d, Residual, Beam);
            post(layer.cross_norm, Beam);
            ffn(layer, Beam);
        }
        if (m.pre) norm(m.dec_norm, {X}, {X}, Beam);
        p.n = m.vocab;
        p.k = m.d;
        // FP32 logits: the backend reports whether its GEMM already added the bias.
        p.epi = gpu.logits(m.head, {X}, {BeamLogits}, p) ? 0 : 1;
        p.pad = suppress;
        p.mode = renormalize;
        p.keep = keep;
        p.parts = (m.vocab + beam_chunk - 1) / beam_chunk;
        gpu.launch(BeamScores, count * p.parts, 256, p, {{BeamLogits}, w(m.head.bias), {BeamParts}});
        gpu.launch(BeamSelect, count, 256, p, {{BeamParts}, {BeamOut}});
    }

private:
    void matvec(const Linear& l, Ref input, Ref output, Params p, bool head) {
        p.quant = m.quant == Bf12 && !l.bf12 ? Fp16 : m.quant;
        p.escapes = l.escapes;
        const auto weights = l.bf12 ? l.hi : w(p.quant == Fp16 ? l.weight : l.packed);
        const auto scale = l.bf12 ? l.lo : w(l.scale);
        gpu.launch(head ? Head : Gemv, head ? p.parts : (p.n + 3) / 4, 128, p,
                   {input, weights, scale, w(l.bias), {Control}, output, {Logits},
                    l.row_ptr, l.cols, l.values});
    }

    Ref cross_cache(size_t layer) const {
        return {cross.slot, cross.off + layer * state.source_len * 2 * m.d * 2};
    }
};

using Clock = std::chrono::steady_clock;
inline double ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// A right-padded batch decoded with beam search: sentence b holds lengths[b]
// tokens of `sources`, concatenated. Output row b (output_cap entries) receives
// the best hypothesis without the start token, EOS included when reached.
struct BeamRequest {
    const int* sources;
    const int* lengths;
    int batch, beams, limit;
    double length_penalty;
    int early, forced_eos, renormalize, suppress;
    int* output;
    int output_cap;
    int* output_lens;
    float* scores;
};

struct BeamPlan {
    int rows = 0, keep = 0, capacity = 0, longest = 0;
    size_t tokens = 0, cross_halves = 0;
    std::vector<size_t> offsets, cross;
};

inline BeamPlan plan_beams(const Model& m, const BeamRequest& r) {
    if (r.beams < 1 || r.beams > max_beams)
        throw std::runtime_error("num_beams must be between 1 and 8 for native beam search");
    if (r.batch < 1 || size_t(r.batch) * r.beams > size_t(max_beam_rows))
        throw std::runtime_error("Beam search batch * num_beams must be between 1 and 128");
    if (m.quant != Fp16 && m.quant != Bf12)
        throw std::runtime_error("Beam search needs fp16 or bf12 decoder weights");
    if (r.limit < 1 || r.limit > m.max_pos)
        throw std::runtime_error("Invalid beam search token limit");
    if (!r.sources || !r.lengths || !r.output || !r.output_lens || r.output_cap < r.limit)
        throw std::runtime_error("Invalid beam search sources or output capacity");
    if (r.suppress < -1 || r.suppress >= m.vocab || r.suppress == m.eos)
        throw std::runtime_error("Invalid suppressed token for beam search");
    if (r.early < 0 || r.early > 2 || !std::isfinite(r.length_penalty))
        throw std::runtime_error("Invalid beam search early_stopping or length_penalty");
    BeamPlan plan;
    plan.rows = r.batch * r.beams;
    plan.keep = 2 * r.beams;
    plan.capacity = r.limit;
    if (m.vocab - (r.suppress >= 0) < plan.keep)
        throw std::runtime_error("Vocabulary smaller than the beam search candidates");
    auto valid = [&](int id) { return id >= 0 && id < m.vocab; };
    for (int b = 0; b < r.batch; ++b) {
        const int n = r.lengths[b];
        if (n < 1 || n > m.max_pos) throw std::runtime_error("Invalid beam search source length");
        const int* row = r.sources + plan.tokens;
        if (!std::all_of(row, row + n, valid))
            throw std::runtime_error("Token ID outside seq2seq_mt vocabulary");
        if (std::all_of(row, row + n, [&](int id) { return id == m.pad; }))
            throw std::runtime_error("Source must have a non-padding token");
        plan.offsets.push_back(plan.tokens);
        plan.cross.push_back(plan.cross_halves);
        plan.tokens += n;
        plan.cross_halves += size_t(n) * 2 * m.d * m.dec.size();
        plan.longest = std::max(plan.longest, n);
    }
    return plan;
}

inline std::array<size_t, SlotCount> beam_buffer_sizes(const Model& m, const BeamPlan& b) {
    State encoder{};
    encoder.source_len = b.longest;
    encoder.prefix_len = 1;
    encoder.limit = 1;
    auto size = buffer_sizes(m, encoder);
    const size_t rows = b.rows, d = m.d, capacity = b.capacity;
    auto grow = [&](Slot slot, size_t bytes) { size[slot] = std::max(size[slot], bytes); };
    grow(X, rows * d * 2);
    grow(Normalized, rows * d * 2);
    grow(Attended, rows * d * 2);
    grow(Qkv, rows * 3 * d * 2);
    grow(Ffn, rows * m.dec_ff * 2);
    grow(Projection, rows * std::max<size_t>(3 * d, m.dec_ff) * 4);
    const size_t parts = (size_t(m.vocab) + beam_chunk - 1) / beam_chunk;
    size[BeamTokens] = rows * sizeof(int);
    size[BeamTable] = rows * capacity * sizeof(int);
    size[BeamRows] = rows * sizeof(BeamRow);
    size[BeamSource] = b.tokens * sizeof(SourceToken);
    size[BeamCross] = b.cross_halves * 2;
    size[BeamSelf] = m.dec.size() * rows * capacity * 2 * d * 2;
    size[BeamLogits] = rows * m.vocab * sizeof(float);
    size[BeamParts] = rows * parts * beam_part_stride * sizeof(float);
    size[BeamOut] = rows * b.keep * sizeof(Candidate);
    return size;
}

// Encode each sentence, then decode every row of every beam together. The GPU
// returns each row's top candidates; the shared host controller picks the beams.
// Row r keeps a table of the cache slot holding each earlier position, so a
// beam that continues another row's hypothesis reads that row's keys in place.
// Backend: ensure(sizes), write(slot, data, bytes), read(slot, data, bytes), finish().
// Returns the number of decoder steps; encode and decode wall times go to `times`.
template<class Backend>
int translate_beams(Backend& gpu, const Model& m, const BeamRequest& r, double times[2]) {
    const BeamPlan plan = plan_beams(m, r);
    gpu.ensure(beam_buffer_sizes(m, plan));
    const int rows = plan.rows, keep = plan.keep, capacity = plan.capacity;
    std::vector<SourceToken> tokens;
    std::vector<BeamRow> table_rows(rows);
    const auto start = Clock::now();
    for (int b = 0; b < r.batch; ++b) {
        Request one{};
        one.source = r.sources + plan.offsets[b];
        one.source_len = r.lengths[b];
        const auto sentence = source_tokens(m, one);
        for (int i = 0; i < r.beams; ++i)
            table_rows[b * r.beams + i] = {int(tokens.size()), one.source_len, int(plan.cross[b]), 0};
        tokens.insert(tokens.end(), sentence.begin(), sentence.end());
        gpu.write(Source, sentence.data(), sentence.size() * sizeof(SourceToken));
        State s{};
        s.source_len = one.source_len;
        s.prefix_len = 1;
        s.limit = 1;
        Forward<Backend>(gpu, m, s, {BeamCross, plan.cross[b] * 2}).encode();
        gpu.finish();
    }
    gpu.write(BeamSource, tokens.data(), tokens.size() * sizeof(SourceToken));
    gpu.write(BeamRows, table_rows.data(), table_rows.size() * sizeof(BeamRow));
    const auto encoded = Clock::now();

    tfbeam::Config config;
    config.batch = r.batch;
    config.beams = r.beams;
    config.eos = m.eos;
    config.prompt_len = 1;
    config.max_length = 1 + r.limit;
    config.length_penalty = r.length_penalty;
    config.early = tfbeam::EarlyStop(r.early);
    config.forced_eos = r.forced_eos != 0;
    tfbeam::Search search(config);
    std::vector<int> next_tokens(rows, m.start), slots(size_t(rows) * capacity), moved(slots.size());
    for (int row = 0; row < rows; ++row) slots[size_t(row) * capacity] = row;
    std::vector<Candidate> candidates(size_t(rows) * keep);
    std::vector<float> scores(candidates.size());
    std::vector<int> ids(candidates.size());
    State decoder_state{};
    decoder_state.source_len = plan.longest;
    Forward<Backend> decoder(gpu, m, decoder_state);
    int steps = 0;
    for (int position = 0;; ++position) {
        gpu.write(BeamTokens, next_tokens.data(), next_tokens.size() * sizeof(int));
        gpu.write(BeamTable, slots.data(), slots.size() * sizeof(int));
        decoder.beam_step(rows, position, capacity, keep, r.suppress, r.renormalize != 0);
        gpu.finish();
        gpu.read(BeamOut, candidates.data(), candidates.size() * sizeof(Candidate));
        ++steps;
        for (size_t i = 0; i < candidates.size(); ++i) {
            scores[i] = candidates[i].value;
            ids[i] = candidates[i].token;
        }
        if (!search.step(scores.data(), ids.data())) break;
        const auto& parents = search.parents();
        next_tokens = search.tokens();
        for (int row = 0; row < rows; ++row) {
            std::copy_n(slots.begin() + size_t(parents[row]) * capacity, position + 1,
                        moved.begin() + size_t(row) * capacity);
            moved[size_t(row) * capacity + position + 1] = row;
        }
        slots.swap(moved);
    }
    const auto decoded = Clock::now();
    for (int b = 0; b < r.batch; ++b) {
        const auto best = search.best(b);
        std::copy(best.begin(), best.end(), r.output + size_t(b) * r.output_cap);
        r.output_lens[b] = int(best.size());
        if (r.scores) r.scores[b] = search.best_score(b);
    }
    times[0] = ms(start, encoded);
    times[1] = ms(encoded, decoded);
    return steps;
}

} // namespace tfmt

// Both libraries expose the same ABI. A null shader selects the backend's
// standard lookup. Return values are a generated-token count or -1 on failure.
// Optional stats hold five doubles, in the order documented by Request.
// Optional logits hold one raw FP32 vocabulary row per returned token.
extern "C" {
void* tf_seq2seq_mt_create(const char* weights, const char* shader);
void tf_seq2seq_mt_destroy(void* engine);
const char* tf_seq2seq_mt_last_error();
int tf_seq2seq_mt_bf12_matrix_count(void* engine);
int tf_seq2seq_mt_translate(
    void* engine, const int* source, int source_len, int forced_bos,
    const int* decoder_prefix, int prefix_len, int max_new_tokens, int interactive,
    int* output, int output_cap, double* stats, float* logits, size_t logits_cap);
// Beam search over a batch, as Transformers' beam search with one EOS token and
// one returned sequence. sources holds the batch's unpadded sentences back to
// back (source_lens[b] tokens each). early_stopping: 0 False, 1 True, 2 "never".
// suppressed_token is -1 or a token given -inf before scoring (bad_words_ids).
// output holds batch rows of output_cap tokens; output_lens and the optional
// scores (length-normalised) receive each row's best hypothesis. Optional stats
// hold six doubles: the five of translate, then the decoder steps.
// Returns 0, or -1 on failure.
int tf_seq2seq_mt_translate_beams(
    void* engine, const int* sources, const int* source_lens, int batch, int num_beams,
    int max_new_tokens, double length_penalty, int early_stopping, int forced_eos,
    int renormalize, int suppressed_token, int* output, int output_cap, int* output_lens,
    float* scores, double* stats);
// The largest num_beams and batch * num_beams translate_beams accepts.
int tf_seq2seq_mt_max_beams();
int tf_seq2seq_mt_max_beam_rows();
}
