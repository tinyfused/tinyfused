// SPDX-License-Identifier: MIT
#pragma once

#include "tf_tfw_format.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tabicl {

struct Config {
    int embed_dim = 128, col_num_blocks = 3, col_nhead = 4, col_num_inds = 128;
    int row_num_blocks = 3, row_nhead = 8, row_num_cls = 4;
    int icl_num_blocks = 12, icl_nhead = 4, icl_dim = 512, max_classes = 10;
    int ff_factor = 2, normalize_input = 1;
    float row_rope_base = 100000.f;

    template<class Integer, class Number>
    void read(Integer integer, Number number) {
        embed_dim = integer("embed_dim", embed_dim);
        col_num_blocks = integer("col_num_blocks", col_num_blocks);
        col_nhead = integer("col_nhead", col_nhead);
        col_num_inds = integer("col_num_inds", col_num_inds);
        row_num_blocks = integer("row_num_blocks", row_num_blocks);
        row_nhead = integer("row_nhead", row_nhead);
        row_num_cls = integer("row_num_cls", row_num_cls);
        icl_num_blocks = integer("icl_num_blocks", icl_num_blocks);
        icl_nhead = integer("icl_nhead", icl_nhead);
        max_classes = integer("max_classes", max_classes);
        ff_factor = integer("ff_factor", ff_factor);
        normalize_input = integer("normalize_input", normalize_input);
        row_rope_base = number("row_rope_base", row_rope_base);
        if (!bounded(embed_dim, 1024) || !bounded(row_num_cls, 32) ||
            !bounded(col_num_blocks, 64) || !bounded(row_num_blocks, 64) ||
            !bounded(icl_num_blocks, 64) || !bounded(col_num_inds, 4096) ||
            !bounded(max_classes, 1024) || !bounded(ff_factor, 8) ||
            (normalize_input != 0 && normalize_input != 1) ||
            !std::isfinite(row_rope_base) || row_rope_base < 1.f)
            throw std::runtime_error("Invalid TabICL configuration");
        icl_dim = integer("icl_dim", embed_dim * row_num_cls);
        if (icl_dim != embed_dim * row_num_cls || icl_dim > 4096 ||
            !head_width(embed_dim, col_nhead) || !head_width(embed_dim, row_nhead) ||
            (embed_dim / row_nhead) % 2 || !head_width(icl_dim, icl_nhead))
            throw std::runtime_error("Invalid TabICL attention dimensions");
    }

    static bool bounded(int n, int limit) { return n > 0 && n <= limit; }
    static bool head_width(int width, int heads) {
        return heads > 0 && width % heads == 0 && width / heads <= 256;
    }
};

enum Slot {
    Weights, Input, Labels, Output, Scalar, Column, Induced, Row, Icl, Angles,
    NormQ, NormK, Query, KeyValue, Attention, Hidden, Scale, Bias, AttnProjection, GemmTemp, Slots
};
struct Ref {
    Slot slot;
    size_t off = 0;
    Ref bytes(size_t delta) const { return {slot, off + delta}; }
};

enum class Kernel { Normalize, Repeat, Norm, Angles, Flash, Assemble, Gather, Epi, ResidualNorm, Count };
inline constexpr std::array<const char*, size_t(Kernel::Count)> kernel_names{
    "tabicl_normalize", "tabicl_repeat", "tabicl_norm", "tabicl_angles",
    "tabicl_flash", "tabicl_assemble", "tabicl_gather", "tabicl_epi", "tabicl_residual_norm",
};
enum class Epi : int { Store, Gelu, Residual, Float };

struct Params {
    int rows = 0, d = 0, k = 0, seq = 0, keys = 0, heads = 0;
    int q_stride = 0, kv_stride = 0, base = 0, mode = 0;
    int cols = 0, train = 0, cls = 0, normalize = 0;
    float rope_base = 0;
};

class Pacer {
public:
    bool enabled = false;

    void start(bool interactive) {
        enabled = interactive;
        work = 0;
        if (enabled) next_frame();
    }

    int slice(int count, int64_t unit, int alignment = 1) const {
        if (!enabled || count <= alignment) return count;
        return int(std::min<int64_t>(count, std::max<int64_t>(alignment, budget/unit/alignment*alignment)));
    }

    template<class Flush>
    void queue(int64_t cost, Flush flush) {
        if (!enabled) return;
        if (work && work + cost > budget) {
            flush();
            next_frame();
            work = 0;
        }
        work += cost;
    }

private:
    using Clock = std::chrono::steady_clock;
    static constexpr int64_t budget = 240'000'000;
    Clock::time_point next{};
    int64_t work = 0;

    void next_frame() {
        std::this_thread::sleep_until(next);
        next = Clock::now() + std::chrono::nanoseconds(16'666'667);
    }
};

inline bool elementwise(Kernel op) {
    return op == Kernel::Repeat || op == Kernel::Angles || op == Kernel::Epi;
}

inline int64_t group_cost(Kernel op, int threads, Params p) {
    if (op == Kernel::Flash) return 4LL * p.rows * p.keys * (p.d/p.heads);
    if (op == Kernel::Normalize) return 8LL * p.rows;
    return std::max<int64_t>(1024, int64_t(threads) * p.d);
}

struct InputShape {
    int train, test, cols;
    int rows() const { return train + test; }
};

// What reserving the workspace of one table came to.
enum class Reserve : int { Ready, TooLarge, NoMemory };

struct SizeError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline size_t elements(int64_t rows, int64_t width) {
    constexpr int64_t limit = std::numeric_limits<int>::max() / 4;
    if (rows <= 0 || width <= 0 || rows > limit / width)
        throw SizeError("TabICL table or workspace exceeds the supported size");
    return size_t(rows * width);
}

inline InputShape validate_input(const float* x, const void* y, int train, int test,
                                 int cols, int dtype, int interactive, float* out, int classes) {
    if (!x || !y || !out || train <= 0 || test <= 0 || cols <= 0 ||
        train > std::numeric_limits<int>::max() - test || (dtype != 0 && dtype != 1) ||
        (interactive != 0 && interactive != 1))
        throw std::runtime_error("Invalid TabICL prediction arguments");
    const auto count = elements(int64_t(train) + test, cols);
    if (!std::all_of(x, x + count, [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("TabICL input must be finite");
    for (int i = 0; i < train; ++i) {
        double label = dtype ? double(static_cast<const float*>(y)[i])
                             : double(static_cast<const int32_t*>(y)[i]);
        if (!(label >= 0 && label < classes) || label != std::trunc(label))
            throw std::runtime_error("TabICL labels must be integer class IDs in [0, max_classes)");
    }
    return {train, test, cols};
}

struct Tensor {
    size_t offset, bytes;
    std::vector<int> shape;
    std::string dtype;
};

class TensorTable {
public:
    TensorTable(std::unordered_map<std::string, Tensor> in, size_t raw_size)
        : tensors(std::move(in)) {
        std::vector<std::pair<size_t, size_t>> spans;
        for (const auto& entry : tensors) {
            const auto& t = entry.second;
            if (t.offset % tfcommon::kTfwTensorAlign || !t.bytes ||
                t.offset >= raw_size || t.bytes > raw_size - t.offset)
                throw std::runtime_error("Invalid TabICL tensor span for " + entry.first);
            spans.emplace_back(t.offset, t.offset + t.bytes);
        }
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i)
            if (spans[i].first < spans[i-1].second)
                throw std::runtime_error("Overlapping TabICL tensors");
    }

    Ref take(const std::string& name, std::initializer_list<int> dims, bool half) {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing TabICL tensor " + name);
        const auto& t = it->second;
        size_t bytes = half ? 2 : 4;
        for (int d : dims) bytes *= size_t(d);
        if (t.bytes != bytes || t.dtype != (half ? "float16" : "float32") ||
            !std::equal(t.shape.begin(), t.shape.end(), dims.begin(), dims.end()))
            throw std::runtime_error("Invalid TabICL tensor descriptor for " + name);
        const auto off = t.offset;
        tensors.erase(it);
        return {Weights, off};
    }

    void finish() const {
        if (!tensors.empty()) throw std::runtime_error("Unexpected TabICL tensor " + tensors.begin()->first);
    }

private:
    std::unordered_map<std::string, Tensor> tensors;
};

struct Linear {
    Ref weight, bias;
    Linear slice(int first, int width, size_t bytes) const {
        return {weight.bytes(size_t(first) * width * bytes), bias.bytes(size_t(first) * 4)};
    }
};
struct Norm { Ref weight, bias; };
struct Block {
    Linear qkv, out, up, down;
    Norm attn_norm, ff_norm;
};
struct Isab { Ref points; Block to_inducing, to_rows; };

class Schedule {
public:
    Config cfg;
    bool fp32 = false;
    size_t projection_bytes() const { return fp32 ? sizeof(float) : sizeof(uint16_t); }
    Linear input{}, scale{}, bias{}, decode_up{}, decode_down{};
    Norm scale_norm{}, bias_norm{}, cls_norm{}, final_norm{};
    Ref cls{}, label_weight{}, label_bias{};
    std::vector<Isab> col_blocks;
    std::vector<Block> row_blocks, icl_blocks;

    void bind(TensorTable& table) {
        auto linear = [&](const std::string& name, int out, int in) -> Linear {
            return {table.take(name + ".weight", {out, in}, !fp32),
                    table.take(name + ".bias", {out}, false)};
        };
        auto norm = [&](const std::string& name, int d) -> Norm {
            return {table.take(name + ".weight", {d}, false),
                    table.take(name + ".bias", {d}, false)};
        };
        auto block = [&](const std::string& name, int d) -> Block {
            const int ff = d * cfg.ff_factor;
            return {{table.take(name + ".attn.in_proj_weight", {3*d, d}, !fp32),
                     table.take(name + ".attn.in_proj_bias", {3*d}, false)},
                    linear(name + ".attn.out_proj", d, d),
                    linear(name + ".linear1", ff, d), linear(name + ".linear2", d, ff),
                    norm(name + ".norm1", d), norm(name + ".norm2", d)};
        };
        const int d = cfg.embed_dim, icl = cfg.icl_dim;
        input = linear("col_embedder.in_linear", d, 1);
        scale = linear("col_embedder.out_w", d, d);
        bias = linear("col_embedder.out_b", d, d);
        scale_norm = norm("col_embedder.ln_w", d);
        bias_norm = norm("col_embedder.ln_b", d);
        for (int i = 0; i < cfg.col_num_blocks; ++i) {
            const auto name = "col_embedder.tf_col.blocks." + std::to_string(i);
            col_blocks.push_back({table.take(name + ".ind_vectors", {cfg.col_num_inds, d}, false),
                                  block(name + ".multihead_attn1", d),
                                  block(name + ".multihead_attn2", d)});
        }
        cls = table.take("row_interactor.cls_tokens", {cfg.row_num_cls, d}, false);
        cls_norm = norm("row_interactor.out_ln", d);
        for (int i = 0; i < cfg.row_num_blocks; ++i)
            row_blocks.push_back(block("row_interactor.tf_row.blocks." + std::to_string(i), d));
        label_weight = table.take("icl_predictor.y_encoder.weight", {icl, cfg.max_classes}, false);
        label_bias = table.take("icl_predictor.y_encoder.bias", {icl}, false);
        final_norm = norm("icl_predictor.ln", icl);
        decode_up = linear("icl_predictor.decoder.0", 2*icl, icl);
        decode_down = linear("icl_predictor.decoder.2", cfg.max_classes, 2*icl);
        for (int i = 0; i < cfg.icl_num_blocks; ++i)
            icl_blocks.push_back(block("icl_predictor.tf_icl.blocks." + std::to_string(i), icl));
        table.finish();
    }

    std::array<size_t, Slots> scratch(InputShape s) const {
        const int64_t n = s.rows(), f = s.cols, d = cfg.embed_dim, c = cfg.row_num_cls;
        const int64_t i = cfg.col_num_inds, icl = cfg.icl_dim, ff = cfg.ff_factor;
        const auto col = elements(n*f, d), ind = elements(i*f, d);
        const auto row = elements(n*(f+c), d), data = elements(n, icl);
        const auto train = elements(s.train, icl), test = elements(s.test, cfg.max_classes);
        const auto base = std::max({col, ind, row, data});
        const auto kv = std::max({elements(3*n*(f+c), d), elements(2*i*f, d),
                                  elements(2*s.train*f, d), 2*train});
        const auto hidden = std::max(elements(base, ff), elements(2*s.test, icl));
        const auto temp = std::max({kv, hidden, test});
        const auto bytes = projection_bytes();
        return {0, 4*elements(n, f), 4*size_t(s.train), 4*test,
                bytes*elements(n, f), 4*col, 4*ind, 4*row, 4*data,
                4*elements(f+c, d/cfg.row_nhead), bytes*base, bytes*base,
                bytes*base, bytes*kv, bytes*base, bytes*hidden, 4*col, 4*col, 4*base, 4*temp};
    }

    // Memory that growing the workspace needs. Each new buffer replaces a smaller one after it exists.
    static size_t growth(const std::array<size_t, Slots>& sizes, const std::array<size_t, Slots>& held) {
        size_t extra = 0, peak = 0;
        for (int j = Input; j < Slots; ++j) {
            if (sizes[j] <= held[j]) continue;
            peak = std::max(peak, extra + sizes[j]);
            extra += sizes[j] - held[j];
        }
        return peak;
    }

    template<bool CompactRows = false, class GPU>
    void forward(GPU& gpu, InputShape s, int label_dtype) const {
        const int n = s.rows(), f = s.cols, d = cfg.embed_dim, c = cfg.row_num_cls;
        const int i = cfg.col_num_inds, icl = cfg.icl_dim;
        Params p;
        p.rows = n;
        p.cols = f;
        p.train = s.train;
        p.normalize = cfg.normalize_input;
        gpu.group(Kernel::Normalize, f, 32, p, {{Input}, {Scalar}});
        gpu.gemm(n*f, d, 1, {Scalar}, input, {Column}, Epi::Float);
        for (const Isab& block : col_blocks) {
            p = {};
            p.rows = i*f*d;
            p.d = i*d;
            gpu.items(Kernel::Repeat, p.rows, p, {block.points, {Induced}});
            transformer(gpu, block.to_inducing, {Induced}, {Column}, f, i, s.train, n,
                        d, cfg.col_nhead, false);
            transformer(gpu, block.to_rows, {Column}, {Induced}, f, n, i, i,
                        d, cfg.col_nhead, false);
        }

        p = {};
        p.d = d;
        p.seq = n;
        p.keys = n;
        p.mode = 1;
        gpu.group(Kernel::Norm, n*f, 32, p, {{Column}, scale_norm.weight, scale_norm.bias, {NormQ}});
        gpu.gemm(n*f, d, d, {NormQ}, scale, {Scale}, Epi::Float);
        gpu.gemm(n*f, d, d, {NormQ}, bias, {Bias}, Epi::Float);
        p = {};
        p.rows = n;
        p.cols = f;
        p.cls = c;
        p.d = d;
        gpu.group(Kernel::Assemble, n*(f+c), 32, p,
                  {{Scale}, {Bias}, {Scalar}, cls, scale_norm.weight, scale_norm.bias,
                   bias_norm.weight, bias_norm.bias, {Row}});
        p.d = d/cfg.row_nhead;
        p.rows = (f+c)*p.d/2;
        p.rope_base = cfg.row_rope_base;
        gpu.items(Kernel::Angles, p.rows, p, {{Angles}});
        for (const Block& block : row_blocks)
            transformer<CompactRows>(gpu, block, {Row}, {Row}, n, f+c, f+c, f+c,
                                     d, cfg.row_nhead, true);

        p = {};
        p.d = d;
        p.cls = c;
        p.seq = CompactRows ? c : f+c;
        p.train = s.train;
        p.cols = cfg.max_classes;
        p.mode = label_dtype;
        gpu.group(Kernel::Gather, n*c, 32, p,
                  {{CompactRows ? Query : Row}, cls_norm.weight, cls_norm.bias, {Labels}, label_weight, label_bias, {Icl}});
        // The last block needs all training keys and values, but the
        // decoder only consumes queries from the test suffix.
        for (const Block& block : icl_blocks) {
            const bool suffix = fp32 && &block == &icl_blocks.back();
            const Ref query{Icl, suffix ? size_t(s.train)*icl*sizeof(float) : 0};
            transformer(gpu, block, query, {Icl}, 1, suffix ? s.test : n, s.train, n,
                        icl, cfg.icl_nhead, false);
        }

        normalize(gpu, {Icl, size_t(s.train)*icl*4}, final_norm, {NormQ}, s.test, s.test, s.test, icl);
        gpu.gemm(s.test, 2*icl, icl, {NormQ}, decode_up, {Hidden}, Epi::Gelu);
        gpu.gemm(s.test, cfg.max_classes, 2*icl, {Hidden}, decode_down, {Output}, Epi::Float);
    }

private:
    template<class GPU>
    static void normalize(GPU& gpu, Ref src, Norm norm, Ref dst, int rows, int seq, int keys, int d) {
        Params p;
        p.d = d;
        p.seq = seq;
        p.keys = keys;
        gpu.group(Kernel::Norm, rows, 32, p, {src, norm.weight, norm.bias, dst});
    }

    template<bool CompactRows = false, class GPU>
    void transformer(GPU& gpu, const Block& b, Ref x, Ref context, int batches, int queries,
                     int keys, int stride, int d, int heads, bool rope) const {
        int q_rows = batches*queries;
        const int kv_rows = batches*keys;
        normalize(gpu, x, b.attn_norm, {NormQ}, q_rows, queries, queries, d);
        Ref q{Query}, kv{KeyValue};
        if (rope) {
            gpu.gemm(q_rows, 3*d, d, {NormQ}, b.qkv, kv, Epi::Store);
            q = kv;
            kv = kv.bytes(projection_bytes()*d);
        } else {
            const bool shared = x.slot == context.slot && x.off == context.off && batches == 1;
            if (!shared) normalize(gpu, context, b.attn_norm, {NormK}, kv_rows, stride, keys, d);
            gpu.gemm(q_rows, d, d, {NormQ}, b.qkv, q, Epi::Store);
            // The ICL training rows are the prefix of NormQ. Only they supply K/V.
            gpu.gemm(kv_rows, 2*d, d, {shared ? NormQ : NormK}, b.qkv.slice(d, d, projection_bytes()), kv, Epi::Store);
        }
        Params p;
        p.d = d;
        p.seq = queries;
        p.keys = keys;
        p.heads = heads;
        p.mode = rope;
        p.q_stride = (rope ? 3 : 1)*d;
        p.kv_stride = (rope ? 3 : 2)*d;
        gpu.attention(batches, p, {q, kv, {Angles}, {Attention}});
        if constexpr (CompactRows) {
            if (&b == &row_blocks.back()) {
                gpu.compact(batches, queries, d, cfg.row_num_cls);
                q_rows = batches * cfg.row_num_cls;
                x = Ref{Query};
                gpu.attention_output(q_rows, d, b.out, b.ff_norm, x, {KeyValue});
            } else {
                gpu.attention_output(q_rows, d, b.out, b.ff_norm, x);
            }
        } else {
            gpu.attention_output(q_rows, d, b.out, b.ff_norm, x);
        }
        const int ff = d*cfg.ff_factor;
        gpu.gemm(q_rows, ff, d, {NormQ}, b.up, {Hidden}, Epi::Gelu);
        gpu.gemm(q_rows, d, ff, {Hidden}, b.down, x, Epi::Residual);
    }
};

} // namespace tabicl

extern "C" {

void* tf_tabicl_create(const char* path, const char* shader, int device);
void tf_tabicl_destroy(void* engine);
const char* tf_tabicl_last_error();

// Allocates what a table of this shape needs, before anything is computed. Returns 0 if it is
// ready, 1 if the table exceeds the supported size, 2 if memory is short, or -1 for an error.
// After 1 and 2 the engine holds no workspace, so another implementation can use that memory.
int tf_tabicl_reserve(void* engine, int train, int test, int features, int interactive);

// X is row-major with train+test rows. Labels use dtype 0 for int32 or
// dtype 1 for float32 integer class IDs. The caller allocates test*max_classes
// float32 logits. Returns 0 on success or -1 with a thread-local error.
int tf_tabicl_predict(void* engine, const float* x, const void* y, int train, int test,
                      int features, int dtype, int interactive, float* out);

}
