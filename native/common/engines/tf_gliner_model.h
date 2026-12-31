// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tf_tfw_format.h"

namespace gliner {

constexpr int max_seq = 2048;
constexpr int max_batch = 64;
constexpr int max_classes = 2048;
constexpr int threads = 128;

struct Tensor {
    size_t off, bytes;
    std::string dtype;
    std::vector<int> shape;
};
using Tensors = std::unordered_map<std::string, Tensor>;

enum Slot {
    Absent, Weights, Tokens, LabelTokens, WordIndex, LabelIndex, Output,
    State, Qkv, Attended, Residual, Feed, Projected,
    Word, Prompt, Gates, Recurrent, LstmState, Start, End, SpanLeft, SpanRight, Mlp, Span, Label,
    SpanWeights, QuantWeights, QuantInput, QuantScale, RawGemm, AlignedInput, RelativeQkv, Slots
};
struct Ref {
    Slot slot = Absent;
    size_t off = 0;
    Ref offset(size_t bytes) const { return {slot, off + bytes}; }
};

struct Linear { Ref w, b; };
struct Norm { Ref w, b; };
struct MlpWeights { Linear in, out; int width; };

enum class Kernel {
    Embed, Norm, Widen, Attention, Gather, Mean, Lstm, SpanSum, Mask, Epilogue, Flash,
    Quantize, Dequantize, Count
};
inline constexpr std::array<const char*, size_t(Kernel::Count)> kernel_names{
    "gliner_embed", "gliner_norm", "gliner_widen", "gliner_attention", "gliner_gather",
    "gliner_mean", "gliner_lstm", "gliner_span_sum", "gliner_mask", "gliner_epilogue",
    "gliner_flash", "gliner_quantize", "gliner_dequantize"
};

// Epilogue values match the shared Metal 4 dispatcher.
enum Epi { Store = 0, ResidualAdd = 4, Float = 5, Relu = 6, Gelu = 7, GeluTanh = 8 };

struct Params {
    int rows = 0, d = 0, seq = 0, heads = 0, span = 0, buckets = 0, max_pos = 0;
    int words = 0, classes = 0, width = 0, mode = 0, base = 0;
    float eps = 0;
};
static_assert(sizeof(Params) == 52);

struct Encoder {
    int vocab, d, heads, feed, layers, positions, types;
    int rel_span, buckets, rel_max, gelu_tanh;
    float eps;
    Ref embed, pos, type, relative;
    Norm embed_norm, rel_norm;
    Linear project;
    struct Layer {
        Linear qkv, out, up, down;
        Norm attn_norm, ff_norm;
    };
    std::vector<Layer> blocks;
    bool cached_relative = false;

    size_t relative_stride() const {
        // Match attention's [2 * rel_span, 3 * d] FP32 row layout. Align
        // every layer for cuBLASLt even with an odd number of channels.
        const size_t bytes = size_t(2 * rel_span) * 3 * d * sizeof(float);
        return (bytes + 15) & ~size_t(15);
    }

    template<class Integer, class Number>
    void configure(Integer integer, Number number, const std::string& p) {
        auto dim = [&](const char* key, int lo, int hi) {
            int value = integer(p + key);
            if (value < lo || value > hi)
                throw std::runtime_error("Invalid GLiNER encoder dimension: " + p + key);
            return value;
        };
        vocab = dim("vocab", 1, 2000000);
        d = dim("hidden", 1, 2048);
        heads = dim("heads", 1, d);
        feed = dim("feed", 1, 16384);
        layers = dim("layers", 1, 64);
        positions = dim("positions", 0, 8192);
        types = dim("types", 0, 256);
        rel_span = dim("rel_span", 0, max_seq);
        buckets = dim("buckets", 0, rel_span);
        rel_max = dim("rel_max", 0, 65536);
        gelu_tanh = dim("gelu_tanh", 0, 1);
        eps = number(p + "eps");
        if (d % heads || (positions == 0 && rel_span == 0) ||
            !std::isfinite(eps) || eps <= 0 ||
            (rel_span == 0 && rel_max != 0) ||
            (rel_span > 0 && (rel_max < 2 || rel_span != (buckets ? buckets : rel_max))) ||
            (buckets && (buckets < 4 || buckets % 2 || rel_max <= buckets / 2 + 1)))
            throw std::runtime_error("Invalid GLiNER encoder configuration: " + p);
    }

    template<class Bind>
    void bind(Bind tensor, const std::string& p, int output) {
        auto norm = [&](const std::string& name) {
            return Norm{tensor(p + name + ".w", "f32", {d}), tensor(p + name + ".b", "f32", {d})};
        };
        auto linear = [&](const std::string& name, int n, int k) {
            return Linear{tensor(p + name + ".w", "f16", {n, k}), tensor(p + name + ".b", "f32", {n})};
        };
        embed = tensor(p + "embed", "f16", {vocab, d});
        if (positions) pos = tensor(p + "pos", "f16", {positions, d});
        if (types) type = tensor(p + "type", "f16", {types, d});
        embed_norm = norm("embed_norm");
        if (rel_span) {
            relative = tensor(p + "relative", "f16", {2 * rel_span, d});
            rel_norm = norm("rel_norm");
        }
        for (int i = 0; i < layers; ++i) {
            std::string l = "layer." + std::to_string(i) + ".";
            blocks.push_back({linear(l + "qkv", 3 * d, d), linear(l + "out", d, d),
                              linear(l + "up", feed, d), linear(l + "down", d, feed),
                              norm(l + "attn_norm"), norm(l + "ff_norm")});
        }
        if (d != output) project = linear("project", output, d);
    }

    template<class Gpu>
    Ref encode(Gpu& gpu, Ref tokens, int batch, int seq, int output, size_t scalar_bytes) const {
        Params p;
        p.rows = batch * seq;
        p.d = d;
        p.seq = seq;
        p.heads = heads;
        p.span = rel_span;
        p.buckets = buckets;
        p.max_pos = rel_max;
        p.eps = eps;
        // Uncached encoders append the position rows after all token rows.
        const int extra = cached_relative ? 0 : 2 * rel_span;
        Ref rel_qkv = cached_relative ? Ref{RelativeQkv} : Ref{Qkv, size_t(p.rows) * 3 * d * scalar_bytes};
        if (extra) {
            Ref rel_state{State, size_t(p.rows) * d * scalar_bytes};
            Params r = p;
            r.rows = 2 * rel_span;
            gpu.items(Kernel::Widen, r.rows * d, r, {relative, {Residual}});
            gpu.group(Kernel::Norm, r.rows, r, {{Residual}, rel_norm.w, rel_norm.b, rel_state, tokens});
        }
        p.mode = (positions ? 1 : 0) | (types ? 2 : 0) | (rel_span ? 4 : 0) | 8;
        gpu.items(Kernel::Embed, p.rows * d, p, {tokens, embed, pos, type, {Residual}});
        gpu.group(Kernel::Norm, p.rows, p, {{Residual}, embed_norm.w, embed_norm.b, {State}, tokens});
        Params norm = p;
        norm.mode = 8;
        for (const Layer& block : blocks) {
            gpu.gemm(p.rows + extra, 3 * d, d, {State}, block.qkv.w, block.qkv.b, {Qkv}, Store);
            gpu.attention(p, rel_span ? rel_qkv : Ref{}, tokens);
            if (cached_relative) rel_qkv.off += relative_stride();
            gpu.residual_norm(d, {Attended}, block.out, block.attn_norm, norm, tokens);
            gpu.gemm(p.rows, feed, d, {State}, block.up.w, block.up.b, {Feed}, gelu_tanh ? GeluTanh : Gelu);
            gpu.residual_norm(feed, {Feed}, block.down, block.ff_norm, norm, tokens);
        }
        if (d == output) return {State};
        gpu.gemm(p.rows, output, d, {State}, project.w, project.b, {Projected}, Store);
        return {Projected};
    }
};

struct Input {
    // Each token is four int32 values: token ID, position ID, key mask, type ID.
    // In bi-encoder mode labels points to [classes, label_seq, 4], shared by the batch.
    // In uni-encoder mode labels points to [batch, classes] token indices.
    const int* tokens;
    const int* word_indices;
    const int* labels;
    int batch, seq, words, classes, label_seq;
};

struct QuantWeight { size_t data, scale; };

struct QuantWeightsLayout {
    std::unordered_map<size_t, QuantWeight> offsets;
    size_t bytes = 0;

    template<class Quantize>
    void build(const Encoder& enc, Quantize quantize) {
        auto add = [&](Linear linear, int n, int k) {
            if (n % 16 || k % 16) return;
            const size_t data = bytes;
            const size_t scale = data + size_t(n) * k;
            bytes = scale + size_t(n) * sizeof(float);
            offsets.emplace(linear.w.off, QuantWeight{data, scale});
            quantize(linear.w, n, k, data, scale);
        };
        for (const auto& layer : enc.blocks) {
            add(layer.qkv, 3 * enc.d, enc.d);
            add(layer.out, enc.d, enc.d);
            add(layer.up, enc.feed, enc.d);
            add(layer.down, enc.d, enc.feed);
        }
    }

    void scratch(std::array<size_t, Slots>& sizes) const {
        if (offsets.empty()) return;
        sizes[QuantInput] = std::max({sizes[State], sizes[Feed], sizes[Attended]}) / 2;
        // Every supported input has at least 16 columns.
        sizes[QuantScale] = sizes[QuantInput] * sizeof(float) / 16;
    }
};

struct Model {
    Encoder text{}, label{};
    size_t scalar_bytes = 2;  // FP32 packs opt in at bind time.
    bool relative_cache_disabled = false;
    bool bi = false;
    int rnn = 0;
    int hidden = 0, width = 0;
    Linear lstm_in;
    Ref lstm_rec;
    MlpWeights start{}, end{}, span{}, prompt{};

    template<class Integer, class Number, class Range>
    void bind(Integer integer, Number number, const std::string& format, size_t total,
              size_t file_size, const Tensors& tensors, Range range, bool full_precision = false) {
        scalar_bytes = full_precision ? 4 : 2;
        if (format != "tfw_gliner" || integer("version") != 1 || total != file_size ||
            total == 0 || total % tfcommon::kTfwPageAlign)
            throw std::runtime_error("Invalid GLiNER weight manifest");
        auto dim = [&](const char* key, int lo, int hi) {
            int value = integer(key);
            if (value < lo || value > hi) throw std::runtime_error(std::string("Invalid GLiNER field: ") + key);
            return value;
        };
        hidden = dim("hidden", 1, 2048);
        width = dim("max_width", 1, 64);
        bi = dim("bi_encoder", 0, 1);
        rnn = dim("rnn", 0, 2);
        if (rnn && (hidden % 2 || hidden > 1024)) throw std::runtime_error("Invalid GLiNER LSTM width");
        text.configure(integer, number, "text.");
        if (bi) label.configure(integer, number, "label.");
        std::vector<std::pair<size_t, size_t>> spans;
        auto tensor = [&](const std::string& key, const char* dtype, std::initializer_list<int> dims) -> Ref {
            auto it = tensors.find(key);
            if (it == tensors.end()) throw std::runtime_error("Missing GLiNER tensor: " + key);
            const auto& t = it->second;
            if (full_precision) dtype = "f32";
            size_t bytes = std::string(dtype) == "f16" ? 2 : 4;
            for (int dim : dims) bytes *= size_t(dim);
            if (t.dtype != dtype || t.shape != std::vector<int>(dims) || t.bytes != bytes ||
                t.off % tfcommon::kTfwTensorAlign || !range(t.off, bytes))
                throw std::runtime_error("Invalid GLiNER tensor: " + key);
            spans.emplace_back(t.off, t.off + bytes);
            return {Weights, t.off};
        };
        text.bind(tensor, "text.", hidden);
        if (bi) label.bind(tensor, "label.", hidden);
        auto linear = [&](const std::string& name, int n, int k) {
            return Linear{tensor(name + ".w", "f16", {n, k}), tensor(name + ".b", "f32", {n})};
        };
        auto mlp = [&](const std::string& name, int k) {
            int w = dim((name + ".width").c_str(), 1, 16384);
            return MlpWeights{linear(name + ".in", w, k), linear(name + ".out", hidden, w), w};
        };
        if (rnn) {
            lstm_in = linear("lstm.in", 4 * hidden, hidden);
            lstm_rec = tensor("lstm.rec", "f16", {hidden / 2, 4 * hidden});
        }
        start = mlp("start", hidden);
        end = mlp("end", hidden);
        span = mlp("span", 2 * hidden);
        prompt = mlp("prompt", hidden);
        if (spans.size() != tensors.size()) throw std::runtime_error("Unexpected GLiNER tensor");
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i)
            if (spans[i].first < spans[i - 1].second) throw std::runtime_error("Overlapping GLiNER tensors");
    }

    void validate(const Input& x) const {
        if (!x.tokens || !x.word_indices || !x.labels || x.batch < 1 || x.batch > max_batch ||
            x.seq < 1 || x.seq > max_seq || x.words < 1 || x.words > x.seq ||
            x.classes < 1 || x.classes > max_classes ||
            (bi ? (x.label_seq < 1 || x.label_seq > max_seq) : x.label_seq != 0 || x.classes > x.seq) ||
            int64_t(x.batch) * x.words * width * x.classes > (1 << 26) ||
            int64_t(x.batch) * x.words * width * hidden > (1 << 26) ||
            int64_t(x.words) * width * span.width > (1 << 26) ||
            int64_t(x.batch) * x.words * std::max(start.width, end.width) > (1 << 26) ||
            int64_t(x.classes) * prompt.width > (1 << 26))
            throw std::runtime_error("Invalid GLiNER input dimensions");
        auto tokens_ok = [](const int* tokens, int rows, int seq, const Encoder& e) {
            for (int r = 0; r < rows; ++r) {
                bool visible = false;
                for (int s = 0; s < seq; ++s) {
                    const int* t = tokens + (r * seq + s) * 4;
                    if (t[0] < 0 || t[0] >= e.vocab || t[1] < 0 || t[1] >= std::max(e.positions, max_seq * int(!e.positions)) ||
                        (t[2] != 0 && t[2] != 1) || t[3] < 0 || t[3] >= std::max(e.types, 1))
                        throw std::runtime_error("Invalid GLiNER packed token");
                    visible |= t[2] != 0;
                }
                if (!visible) throw std::runtime_error("Empty GLiNER attention mask");
            }
        };
        auto encoder_size = [&](int batch, int seq, const Encoder& e) {
            if (int64_t(batch) * seq * std::max({3 * e.d, e.feed, hidden}) > (1 << 26))
                throw std::runtime_error("GLiNER encoder input is too large");
        };
        encoder_size(x.batch, x.seq, text);
        if (bi) encoder_size(x.classes, x.label_seq, label);
        tokens_ok(x.tokens, x.batch, x.seq, text);
        if (bi) tokens_ok(x.labels, x.classes, x.label_seq, label);
        for (int b = 0; b < x.batch; ++b) {
            auto check_indices = [&](const int* values, int n, bool ordered) {
                int prev = -1;
                for (int i = 0; i < n; ++i) {
                    int idx = values[i];
                    if (idx < -1 || idx >= x.seq ||
                        (idx >= 0 && (!x.tokens[(b * x.seq + idx) * 4 + 2] ||
                                      (ordered && (idx <= prev || (i && values[i - 1] < 0))))))
                        throw std::runtime_error("Invalid GLiNER token index");
                    prev = idx;
                }
            };
            check_indices(x.word_indices + b * x.words, x.words, true);
            if (!bi) check_indices(x.labels + b * x.classes, x.classes, false);
        }
    }

    size_t relative_cache_bytes() const {
        if (scalar_bytes != sizeof(float) || bi || !text.rel_span || relative_cache_disabled) return 0;
        const size_t bytes = text.relative_stride() * text.blocks.size();
        // Keep oversized custom checkpoints on the original path.
        return bytes <= (64u << 20) ? bytes : 0;
    }

    // FP32 encoders can prepare these once. The normalized position
    // embeddings, QKV weights and biases are immutable for this engine.
    template<class Gpu>
    void prepare_relative_cache(Gpu& gpu) {
        if (text.cached_relative || !relative_cache_bytes()) return;
        Params r;
        r.rows = 2 * text.rel_span;
        r.d = text.d;
        r.eps = text.eps;
        gpu.items(Kernel::Widen, r.rows * r.d, r, {text.relative, {Residual}});
        gpu.group(Kernel::Norm, r.rows, r, {{Residual}, text.rel_norm.w, text.rel_norm.b, {State}, {}});
        Ref dst{RelativeQkv};
        for (const auto& layer : text.blocks) {
            gpu.gemm(r.rows, 3 * r.d, r.d, {State}, layer.qkv.w, layer.qkv.b, dst, Store);
            dst.off += text.relative_stride();
        }
        gpu.finish_relative_cache();
        text.cached_relative = true;
    }

    std::array<size_t, Slots> scratch(const Input& x) const {
        std::array<size_t, Slots> s{};
        s[RelativeQkv] = relative_cache_bytes();
        auto encoder = [&](const Encoder& e, size_t rows) {
            auto set = [&](Slot slot, size_t size) { s[slot] = std::max(s[slot], size); };
            size_t d = e.d, rel = 2 * e.rel_span;
            // The one-time projection reuses State and RawGemm before token
            // encoding. Its output goes straight to the per-layer cache.
            const size_t work = s[RelativeQkv] ? std::max(rows, rel) : rows + rel;
            const size_t projected = s[RelativeQkv] ? rows : rows + rel;
            set(State, work * d * scalar_bytes);
            set(Qkv, projected * 3 * d * scalar_bytes);
            set(Attended, rows * d * scalar_bytes);
            set(Residual, std::max(rows, rel) * d * 4);
            set(Feed, rows * e.feed * scalar_bytes);
            set(Projected, rows * hidden * scalar_bytes);
            set(RawGemm, std::max({work * 3 * d, rows * e.feed, rows * size_t(hidden)}) * 4);
        };
        const size_t words = size_t(x.batch) * x.words, spans = size_t(x.words) * width, labels = x.classes;
        s[Tokens] = size_t(x.batch) * x.seq * 16;
        s[WordIndex] = words * 4;
        s[Output] = x.batch * spans * labels * 4;
        encoder(text, size_t(x.batch) * x.seq);
        if (bi) {
            s[LabelTokens] = labels * x.label_seq * 16;
            encoder(label, labels * x.label_seq);
        } else {
            s[LabelIndex] = x.batch * labels * 4;
        }
        s[Word] = words * hidden * scalar_bytes;
        s[Prompt] = (bi ? 1 : x.batch) * labels * hidden * scalar_bytes;
        s[Gates] = rnn ? words * 4 * hidden * 4 : 0;
        s[Recurrent] = rnn ? s[Word] : 0;
        s[LstmState] = rnn ? size_t(x.batch) * 3 * hidden * 4 : 0; // two hidden states and the cells
        s[Start] = s[End] = s[Word];
        s[SpanLeft] = s[SpanRight] = words * span.width * 4;
        s[Mlp] = std::max({words * start.width, words * end.width, spans * span.width, labels * prompt.width}) * scalar_bytes;
        s[Span] = spans * hidden * scalar_bytes;
        s[Label] = labels * hidden * scalar_bytes;
        const size_t widest = std::max({s[Mlp], s[Start], s[Span], s[Label]});
        s[RawGemm] = std::max({s[RawGemm], widest * (4 / scalar_bytes), s[Gates], s[SpanLeft]});
        if (x.batch > 1 && (spans * labels) % 4)
            s[RawGemm] = std::max(s[RawGemm], spans * labels * 4);
        if (!bi && x.batch > 1 && (labels * hidden) % 8)
            s[AlignedInput] = labels * hidden * scalar_bytes;
        return s;
    }

    // CUDA may run out of memory allocating the optional cache, or later
    // when an input grows. Retry once with the complete uncached layout.
    template<class Gpu>
    std::array<size_t, Slots> allocate_scratch(Gpu& gpu, const Input& x) {
        auto sizes = scratch(x);
        if (gpu.reserve_scratch(sizes)) return sizes;
        if (sizes[RelativeQkv]) {
            relative_cache_disabled = true;
            text.cached_relative = false;
            sizes = scratch(x);
            gpu.release_relative_cache(sizes);
            if (gpu.reserve_scratch(sizes)) return sizes;
        }
        throw std::runtime_error("allocate GLiNER scratch: out of memory");
    }

    template<class Gpu>
    void forward(Gpu& gpu, const Input& x, bool paced) const {
        auto mlp = [&](int rows, int in, const MlpWeights& weights, Ref src, Ref dst, int epi = Store) {
            gpu.gemm(rows, weights.width, in, src, weights.in.w, weights.in.b, {Mlp}, Relu);
            gpu.gemm(rows, hidden, weights.width, {Mlp}, weights.out.w, weights.out.b, dst, epi);
        };
        Params p;
        p.d = hidden;
        p.seq = x.seq;
        p.rows = x.batch * x.words;
        p.words = x.words;
        p.width = width;
        p.classes = x.classes;
        Ref encoded = text.encode(gpu, {Tokens}, x.batch, x.seq, hidden, scalar_bytes);
        gpu.items(Kernel::Gather, p.rows * hidden, p, {encoded, {WordIndex}, {Word}});
        if (bi) {
            Ref labels = label.encode(gpu, {LabelTokens}, x.classes, x.label_seq, hidden, scalar_bytes);
            Params mean = p;
            mean.seq = x.label_seq;
            gpu.items(Kernel::Mean, x.classes * hidden, mean, {labels, {LabelTokens}, {Prompt}});
        } else {
            Params gather = p;
            gather.rows = x.batch * x.classes;
            gather.words = x.classes;
            gpu.items(Kernel::Gather, gather.rows * hidden, gather, {encoded, {LabelIndex}, {Prompt}});
        }
        Ref words{Word};
        if (rnn) {
            gpu.gemm(p.rows, 4 * hidden, hidden, words, lstm_in.w, lstm_in.b, {Gates}, Float);
            Params recurrent = p;
            recurrent.mode = rnn == 1;
            // Bound the recurrent loop as well as dispatch size in interactive mode.
            const int steps = paced ? std::max(4, std::min(32, 2000000 / (hidden * hidden))) : x.words;
            for (int first = 0; first < x.words; first += steps) {
                recurrent.seq = first;
                recurrent.span = std::min(first + steps, x.words);
                gpu.group(Kernel::Lstm, 2 * x.batch, recurrent,
                          {{Gates}, lstm_rec, words, {WordIndex}, {Recurrent}, {LstmState}});
            }
            words = {Recurrent};
        }
        mlp(p.rows, hidden, start, words, {Start}, Relu);
        mlp(p.rows, hidden, end, words, {End}, Relu);
        // The first span projection is linear in each endpoint. Project each
        // word once, then add the two projected vectors for each candidate.
        gpu.gemm(p.rows, span.width, hidden, {Start}, {SpanWeights}, {}, {SpanLeft}, Float);
        gpu.gemm(p.rows, span.width, hidden, {End}, {SpanWeights, size_t(span.width) * hidden * scalar_bytes},
                 {}, {SpanRight}, Float);
        if (bi) mlp(x.classes, hidden, prompt, {Prompt}, {Label});
        const int candidates = x.words * width;
        p.rows = candidates;
        p.mode = bi;
        for (int b = 0; b < x.batch; ++b) {
            const size_t word_offset = size_t(b) * x.words * span.width * 4;
            Ref word_idx{WordIndex, size_t(b) * x.words * 4};
            Ref label_idx{bi ? WordIndex : LabelIndex, bi ? 0 : size_t(b) * x.classes * 4};
            Params combine = p;
            combine.d = span.width;
            gpu.items(Kernel::SpanSum, candidates * span.width, combine,
                      {{SpanLeft, word_offset}, {SpanRight, word_offset}, span.in.b, {Mlp}});
            gpu.gemm(candidates, hidden, span.width, {Mlp}, span.out.w, span.out.b, {Span}, Store);
            if (!bi) mlp(x.classes, hidden, prompt, {Prompt, size_t(b) * x.classes * hidden * scalar_bytes}, {Label});
            Ref out{Output, size_t(b) * candidates * x.classes * 4};
            gpu.gemm(candidates, x.classes, hidden, {Span}, {Label}, {}, out, Float);
            gpu.items(Kernel::Mask, candidates * x.classes, p, {word_idx, label_idx, out});
        }
    }
};

} // namespace gliner
