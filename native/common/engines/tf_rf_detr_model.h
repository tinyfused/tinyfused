// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tf_tfw_format.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <thread>
#include <vector>

namespace tfrf {

inline void require(bool valid, const std::string& message) {
    if (!valid) throw std::runtime_error(message);
}

struct Tensor {
    size_t offset, bytes;
    std::vector<int> shape;
};

struct Config {
    int height, width, patch, pos_h, pos_w, windows, registers;
    int hidden, backbone_layers, heads, vit_ffn, output_norm;
    int dim, layers, queries, classes, self_heads, cross_heads, points, decoder_ffn;
    int blocks, channels, bn_folded, shortcut, decoder_gelu, reparam, lite, learned_queries;
    int projector_relu;
    float vit_eps, projector_eps, decoder_eps;
    std::vector<int> window_layers, features, pyramid;
};

struct Manifest {
    Config cfg{};
    std::map<std::string, Tensor> tensors;
};

template <class Json, class Range>
Manifest read_manifest(const Json& json, size_t size, Range range_ok) {
    require(json.object() && json.get("format").str() == "tfw_rf_detr" &&
            json.get("version").uint() == 1 && json.get("license").str() == "apache-2.0",
            "Invalid RF-DETR manifest format, version or license");
    const auto variant = json.get("variant").str();
    require(variant == "nano" || variant == "small" || variant == "medium" ||
            variant == "base" || variant == "large", "Unsupported RF-DETR variant");
    require(size && size % tfcommon::kTfwPageAlign == 0 &&
            json.get("total_bytes").uint() == size, "Invalid RF-DETR file size");

    Manifest result;
    Config& c = result.cfg;
    const auto cfg = json.get("config");
    auto integer = [](const auto& value, int lo, int hi, const std::string& name) {
        const auto n = value.uint();
        require(n <= unsigned(hi) && n >= unsigned(lo), "Invalid RF-DETR " + name);
        return int(n);
    };
    auto field = [&](const char* name, int lo, int hi) {
        return integer(cfg.get(name), lo, hi, name);
    };
    auto list = [&](const char* name, int lo, int hi, bool empty_ok = false) {
        const auto array = cfg.get(name);
        require(array.array(), "Invalid RF-DETR " + std::string(name));
        const auto items = array.items();
        require((empty_ok || !items.empty()) && items.size() <= size_t(hi - lo + 1),
                "Invalid RF-DETR " + std::string(name));
        std::vector<int> v;
        for (const auto& item : items) v.push_back(integer(item, lo, hi, name));
        require(std::is_sorted(v.begin(), v.end()) && std::adjacent_find(v.begin(), v.end()) == v.end(),
                "Expected sorted and unique RF-DETR " + std::string(name));
        return v;
    };
    auto epsilon = [&](const char* name) {
        double value = cfg.get(name).number();
        require(value >= 1e-8 && value <= 0.01, "Invalid RF-DETR " + std::string(name));
        return float(value);
    };
    c.height = field("image_height", 4, 1024);
    c.width = field("image_width", 4, 1024);
    c.patch = field("patch_size", 2, 32);
    c.pos_h = field("position_height", 1, 128);
    c.pos_w = field("position_width", 1, 128);
    c.windows = field("num_windows", 1, 8);
    c.registers = field("num_register_tokens", 0, 16);
    c.hidden = field("hidden_size", 4, 1024);
    c.backbone_layers = field("num_backbone_layers", 1, 32);
    c.heads = field("num_heads", 1, 32);
    c.vit_ffn = field("backbone_ffn_dim", 4, 4096);
    c.output_norm = field("backbone_output_norm", 0, 1);
    c.dim = field("d_model", 4, 512);
    c.layers = cfg.get("num_decoder_layers").present() ? field("num_decoder_layers", 1, 12) : 3;
    c.queries = field("num_queries", 1, 1024);
    c.classes = field("num_classes", 1, 2048);
    c.self_heads = field("decoder_self_heads", 1, 32);
    c.cross_heads = field("decoder_cross_heads", 1, 32);
    c.points = field("decoder_points", 1, 16);
    c.decoder_ffn = field("decoder_ffn_dim", 4, 4096);
    c.blocks = field("projector_blocks", 0, 8);
    c.channels = field("projector_hidden", 1, 512);
    c.bn_folded = field("projector_bn_folded", 0, 1);
    c.shortcut = field("projector_shortcut", 0, 1);
    c.projector_relu = field("projector_relu", 0, 1);
    c.decoder_gelu = field("decoder_gelu", 0, 1);
    c.reparam = field("bbox_reparam", 0, 1);
    c.lite = field("lite_refpoint_refine", 0, 1);
    c.learned_queries = field("learned_queries", 0, 1);
    c.vit_eps = epsilon("backbone_norm_eps");
    c.projector_eps = epsilon("projector_norm_eps");
    c.decoder_eps = epsilon("decoder_norm_eps");
    c.window_layers = list("window_block_indexes", 0, c.backbone_layers - 1, true);
    c.features = list("out_feature_indexes", 0, c.backbone_layers);
    c.pyramid = list("projector_levels", 3, 5);
    require(c.height % (c.patch * c.windows) == 0 && c.width % (c.patch * c.windows) == 0 &&
            c.height / c.patch <= 64 && c.width / c.patch <= 64 &&
            c.hidden % 4 == 0 && c.hidden % c.heads == 0 && c.hidden / c.heads <= 128 &&
            c.dim % 4 == 0 && c.dim % c.self_heads == 0 && c.dim / c.self_heads <= 128 &&
            c.dim % c.cross_heads == 0, "Inconsistent RF-DETR dimensions");

    auto tensors = json.get("tensors");
    require(tensors.object(), "Invalid RF-DETR tensors");
    std::vector<std::pair<size_t, size_t>> spans;
    for (const auto& key : tensors.keys()) {
        auto entry = tensors.get(key);
        const uint64_t off = entry.get("offset").uint();
        const uint64_t bytes = entry.get("nbytes").uint();
        auto shape = entry.get("shape");
        require(entry.object() && shape.array() && entry.get("dtype").str() == "f16" &&
                off % tfcommon::kTfwTensorAlign == 0 && off < size &&
                bytes && bytes <= size && range_ok(size_t(off), size_t(bytes)),
                "Invalid RF-DETR tensor span: " + key);
        Tensor t{size_t(off), size_t(bytes), {}};
        size_t elements = 1;
        for (const auto& axis : shape.items()) {
            int n = integer(axis, 1, INT_MAX, key);
            require(elements <= bytes / 2 / size_t(n), "Invalid RF-DETR tensor shape: " + key);
            elements *= size_t(n);
            t.shape.push_back(n);
        }
        require(!t.shape.empty() && t.shape.size() <= 2 && elements * 2 == bytes,
                "Invalid RF-DETR tensor shape: " + key);
        spans.emplace_back(t.offset, t.offset + t.bytes);
        result.tensors.emplace(key, std::move(t));
    }
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i)
        require(spans[i - 1].second <= spans[i].first, "Overlapping RF-DETR tensors");
    return result;
}

enum Kernel {
    Patch, Tokens, Extract, Copy, Im2Col, Upscale, Add, Norm, Flash, Scores, TopK,
    Gather, Proposal, Refine, Sine, Deform, Gemm, Epilogue, KernelCount
};
inline constexpr std::array<const char*, KernelCount> kernel_names{
    "rf_patch", "rf_tokens", "rf_extract", "rf_copy", "rf_im2col", "rf_upscale",
    "rf_add", "rf_norm", "rf_flash", "rf_scores", "rf_topk", "rf_gather",
    "rf_proposal", "rf_refine", "rf_sine", "rf_deform", "rf_gemm", "rf_epilogue"
};

// Epilogue ids coincide with the corresponding shared Metal GEMM epilogues.
enum Epi { Store = 0, Silu = 1, Float = 5, Relu = 6, Gelu = 7 };
enum GemmPath { StandardGemm, GemmBeforeConvNorm };
enum Storage { Scratch, Weight, Input, Output };
struct Ref {
    Storage storage = Scratch;
    size_t offset = 0;
    int id = 0;
};
struct Params {
    int work = 0, base = 0;
    int v[16]{};
    float epsilon = 0;
};
struct Op {
    Kernel kernel;
    Params p;
    std::array<Ref, 6> args{};
};

struct Level {
    int h, w, offset;
};

class Schedule {
    const Config& c;
    std::map<std::string, Tensor> unbound;
    std::vector<size_t> sizes{0};
    std::vector<Level> levels;

public:
    std::vector<Op> ops;
    size_t scratch = 0, logits_bytes = 0, boxes_offset = 0, output_bytes = 0;

    explicit Schedule(const Manifest& manifest) : c(manifest.cfg), unbound(manifest.tensors) {
        build();
        require(unbound.empty(), "Unexpected RF-DETR tensor: " +
                (unbound.empty() ? std::string() : unbound.begin()->first));
        allocate();
    }

private:
    Ref temp(int rows, int cols, int bytes = 2) {
        require(rows > 0 && cols > 0 && size_t(rows) * cols <= size_t(INT_MAX) / bytes,
                "RF-DETR scratch tensor exceeds supported size");
        sizes.push_back(size_t(rows) * cols * bytes);
        return {Scratch, 0, int(sizes.size() - 1)};
    }

    Ref weight(const std::string& name, std::initializer_list<int> shape, bool retain = false) {
        auto it = unbound.find(name);
        require(it != unbound.end() && it->second.shape == std::vector<int>(shape),
                "Missing or incorrectly shaped RF-DETR tensor: " + name);
        auto offset = it->second.offset;
        if (!retain) unbound.erase(it);
        return {Weight, offset, 0};
    }

    void add(Kernel kernel, int work, std::initializer_list<int> v,
             std::initializer_list<Ref> args, float epsilon = 0) {
        Op op{kernel, {work, 0, {}, epsilon}, {}};
        std::copy(v.begin(), v.end(), op.p.v);
        std::copy(args.begin(), args.end(), op.args.begin());
        int* shape = op.p.v;
        if ((kernel == Copy && (shape[0] | shape[1] | shape[2] | shape[3] | shape[4]) % 4 == 0) ||
            (kernel == Im2Col && shape[2] % 4 == 0) ||
            (kernel == Deform && (shape[0] / shape[1]) % 4 == 0)) {
            shape[15] = 1;
            op.p.work /= 4;
        }
        ops.push_back(op);
    }

    Ref linear(const std::string& name, Ref x, int m, int n, int k, Epi epi = Store,
               Ref out = {}, bool retain = false) {
        if (!out.id && out.storage != Output) out = temp(m, n, epi == Float ? 4 : 2);
        add(Gemm, m, {m, n, k, epi}, {out, x, weight(name + ".w", {n, k}, retain),
                                          weight(name + ".b", {n}, retain)});
        return out;
    }

    Ref norm(const std::string& name, Ref x, int rows, int cols, float epsilon,
             bool retain = false, int act = Store, bool input_float = false,
             Ref residual = {}, Ref saved = {}, bool round_input = false) {
        auto out = temp(rows, cols);
        const bool has_residual = residual.id || residual.storage == Weight;
        add(Norm, rows, {cols, act, input_float, has_residual, saved.id != 0, round_input},
            {out, x, weight(name + ".w", {cols}, retain), weight(name + ".b", {cols}, retain),
             residual, saved}, epsilon);
        return out;
    }

    Ref mlp(const std::string& name, Ref x, int m, int k, int n, int depth, bool logits,
            bool retain = false) {
        for (int i = 0; i < depth; ++i) {
            bool last = i == depth - 1;
            x = linear(name + "." + std::to_string(i), x, m, last ? n : c.dim, k,
                       last ? (logits ? Float : Store) : Relu, {}, retain);
            k = c.dim;
        }
        return x;
    }

    Ref join(const std::vector<std::pair<Ref, int>>& parts, int rows) {
        if (parts.size() == 1) return parts.front().first;
        int cols = 0;
        for (auto part : parts) cols += part.second;
        auto out = temp(rows, cols);
        int start = 0;
        for (auto [ref, width] : parts) {
            add(Copy, rows * width, {width, width, cols, 0, start, 0}, {out, ref});
            start += width;
        }
        return out;
    }

    Ref sum(Ref x, Ref y, int work, Ref dst) {
        add(Add, work, {}, {dst, x, y});
        return dst;
    }

    Ref attention(Ref q, Ref k, Ref v, int rows, int cols, int heads, int sequence, int stride) {
        auto out = temp(rows, cols);
        add(Flash, rows * heads, {rows, cols, heads, sequence, stride}, {out, q, k, v});
        return out;
    }

    std::vector<Ref> backbone(int h, int w) {
        const int d = c.hidden, p = c.patch, special = 1 + c.registers;
        const int window_h = h / c.windows, window_w = w / c.windows;
        const int seq = window_h * window_w + special;
        const int rows = seq * c.windows * c.windows;
        auto patches = temp(h * w, p * p * 3);
        add(Patch, h * w * p * p, {h, w, p}, {patches, {Input, 0, 0}});
        auto embed = linear("patch", patches, h * w, d, p * p * 3);
        auto x = temp(rows, d);
        auto cls = weight("cls", {d});
        auto pos = weight("position", {1 + c.pos_h * c.pos_w, d});
        auto reg = c.registers ? weight("registers", {c.registers, d}) : cls;
        add(Tokens, rows * d, {h, w, d, window_h, window_w, seq, special, c.pos_h, c.pos_w},
            {x, embed, cls, pos, reg});
        std::vector<Ref> features;
        Ref pending, base;
        for (int i = 0; i <= c.backbone_layers; ++i) {
            const bool extract = std::binary_search(c.features.begin(), c.features.end(), i);
            auto prefix = "vit." + std::to_string(i);
            Ref nx;
            if (pending.id) {
                if (i < c.backbone_layers) {
                    x = temp(rows, d);
                    nx = norm(prefix + ".norm1", pending, rows, d, c.vit_eps, false, Store, true,
                              base, x, true);
                } else if (extract) {
                    x = temp(rows, d);
                    add(Add, rows * d, {1}, {x, pending, base});
                }
            } else if (i < c.backbone_layers) {
                nx = norm(prefix + ".norm1", x, rows, d, c.vit_eps);
            }
            if (extract) {
                auto pixels = temp(h * w, d);
                add(Extract, h * w * d, {w, d, window_h, window_w, seq, special}, {pixels, x});
                if (c.output_norm)
                    pixels = norm("backbone.norm", pixels, h * w, d, c.vit_eps, i != c.features.back());
                features.push_back(pixels);
            }
            if (i == c.backbone_layers) break;
            auto qkv = linear(prefix + ".qkv", nx, rows, 3 * d, d);
            Ref k = qkv, v = qkv;
            k.offset += size_t(d) * 2;
            v.offset += size_t(d) * 4;
            int attention_seq = std::binary_search(c.window_layers.begin(), c.window_layers.end(), i) ? seq : rows;
            auto attn = attention(qkv, k, v, rows, d, c.heads, attention_seq, 3 * d);
            auto projected = linear(prefix + ".out", attn, rows, d, d, Float);
            auto previous = temp(rows, d);
            nx = norm(prefix + ".norm2", projected, rows, d, c.vit_eps, false, Store, true, x, previous);
            auto ff = linear(prefix + ".fc1", nx, rows, c.vit_ffn, d, Gelu);
            pending = linear(prefix + ".fc2", ff, rows, d, c.vit_ffn, Float);
            base = previous;
        }
        return features;
    }

    Ref conv(const std::string& name, Ref x, int h, int w, int in, int out, int kernel,
             int stride, Epi act) {
        int oh = (h + stride - 1) / stride, ow = (w + stride - 1) / stride;
        int cols = in * kernel * kernel;
        if (kernel != 1) {
            auto cols_buf = temp(oh * ow, cols);
            add(Im2Col, oh * ow * cols, {h, w, in, ow, kernel, stride}, {cols_buf, x});
            x = cols_buf;
        }
        x = linear(name, x, oh * ow, out, cols, c.bn_folded ? act : Float);
        if (!c.bn_folded) {
            const auto bias = ops.back().args[3];
            ops.back().p.v[4] = GemmBeforeConvNorm;
            x = norm(name + ".norm", x, oh * ow, out, c.projector_eps, false, act, true);
            ops.back().p.v[6] = 1;
            ops.back().args[4] = bias;
        }
        return x;
    }

    Ref projector(const std::vector<Ref>& features, int h, int w, int& rows) {
        std::vector<Ref> maps;
        for (const int level : c.pyramid) {
            const std::string name = "proj." + std::to_string(level);
            int oh = h, ow = w, channels = c.hidden;
            if (level == 3) { oh *= 2; ow *= 2; channels /= 2; }
            if (level == 5) { oh = (oh + 1) / 2; ow = (ow + 1) / 2; }
            std::vector<std::pair<Ref, int>> pieces;
            for (size_t j = 0; j < features.size(); ++j) {
                Ref x = features[j];
                std::string layer = name + ".sample." + std::to_string(j);
                if (level == 3) {
                    x = linear(layer, x, h * w, channels * 4, c.hidden);
                    auto up = temp(oh * ow, channels);
                    add(Upscale, oh * ow * channels, {ow, channels, w}, {up, x});
                    x = up;
                }
                if (level == 5) x = conv(layer, x, h, w, channels, channels, 3, 2, Relu);
                pieces.push_back({x, channels});
            }
            const int n = oh * ow, ch = c.channels;
            auto x = conv(name + ".cv1", join(pieces, n), oh, ow, int(features.size()) * channels,
                          2 * ch, 1, 1, c.projector_relu ? Relu : Silu);
            auto b = temp(n, ch);
            add(Copy, n * ch, {ch, 2 * ch, ch, ch, 0, 0}, {b, x});
            pieces = {{x, 2 * ch}};
            for (int block = 0; block < c.blocks; ++block) {
                auto path = name + ".b." + std::to_string(block);
                Epi act = c.projector_relu ? Relu : Silu;
                auto y = conv(path + ".cv1", b, oh, ow, ch, ch, 3, 1, act);
                y = conv(path + ".cv2", y, oh, ow, ch, ch, 3, 1, act);
                b = c.shortcut ? sum(b, y, n * ch, temp(n, ch)) : y;
                pieces.push_back({b, ch});
            }
            x = conv(name + ".cv2", join(pieces, n), oh, ow, (2 + c.blocks) * ch,
                     c.dim, 1, 1, c.projector_relu ? Relu : Silu);
            maps.push_back(norm(name + ".norm", x, n, c.dim, c.projector_eps));
            levels.push_back({oh, ow, rows});
            rows += n;
        }
        auto memory = maps.size() == 1 ? maps.front() : temp(rows, c.dim);
        for (size_t i = 0; maps.size() > 1 && i < maps.size(); ++i) {
            auto dst = memory;
            dst.offset += size_t(levels[i].offset) * c.dim * 2;
            add(Copy, levels[i].h * levels[i].w * c.dim,
                {c.dim, c.dim, c.dim, 0, 0, 0}, {dst, maps[i]});
        }
        return memory;
    }

    void metadata(int (&v)[16], int first) {
        v[first] = int(levels.size());
        for (size_t i = 0; i < levels.size(); ++i) {
            v[first + 1 + 3 * i] = levels[i].h;
            v[first + 2 + 3 * i] = levels[i].w;
            v[first + 3 + 3 * i] = levels[i].offset;
        }
    }

    Ref refine(Ref reference, Ref delta, bool half_delta = false, Ref output = {}) {
        if (output.storage != Output) output = temp(c.queries, 4, 4);
        add(Refine, c.queries * 4, {c.reparam, half_delta}, {output, reference, delta});
        return output;
    }

    void build() {
        int rows = 0;
        auto memory = projector(backbone(c.height / c.patch, c.width / c.patch),
                                c.height / c.patch, c.width / c.patch, rows);
        const int d = c.dim, n = c.queries;
        auto valid_axis = [](int length) {
            int edge = int(0.01 * length + 0.5);
            return length - 2 * edge;
        };
        int valid = 0;
        for (auto level : levels) valid += valid_axis(level.h) * valid_axis(level.w);
        require(n <= valid, "RF-DETR queries exceed the number of valid encoder proposals");
        auto enc = linear("enc.output", memory, rows, d, d, Float);
        enc = norm("enc.norm", enc, rows, d, c.decoder_eps, false, Store, true);
        auto scores = linear("enc.class", enc, rows, c.classes, d, Float);
        auto ranking = temp(rows, 1, 4);
        add(Scores, rows, {c.classes, rows}, {ranking, scores});
        metadata(ops.back().p.v, 2);
        auto indices = temp(n, 1, 4);
        add(TopK, 1, {rows, n}, {indices, ranking});
        auto selected = temp(n, d);
        add(Gather, n * d, {d}, {selected, enc, indices});
        auto prior = temp(n, 4, 4);
        add(Proposal, n * 4, {}, {prior, indices});
        metadata(ops.back().p.v, 0);
        auto boxes = refine(prior, mlp("enc.box", selected, n, d, 4, 3, true));
        Ref query = selected;
        if (c.learned_queries) {
            boxes = refine(boxes, weight("refpoint", {n, 4}), true);
            query = weight("query", {n, d});
        }
        Ref query_pos;
        for (int i = 0; i < c.layers; ++i) {
            std::string name = "dec." + std::to_string(i);
            if (!i || !c.lite) {
                auto sine = temp(n, 2 * d);
                add(Sine, n * 2 * d, {d}, {sine, boxes});
                query_pos = mlp("dec.position", sine, n, 2 * d, d, 2, false,
                                !c.lite && i != c.layers - 1);
            }
            auto query_with_pos = sum(query, query_pos, n * d, temp(n, d));
            auto qk = linear(name + ".qk", query_with_pos, n, 2 * d, d);
            // Q and K include the box position, while V uses the unmodified query.
            auto values = linear(name + ".v", query, n, d, d);
            auto qkv = join({{qk, 2 * d}, {values, d}}, n);
            auto k = qkv;
            k.offset += size_t(d) * 2;
            auto v = qkv;
            v.offset += size_t(d) * 4;
            auto out = attention(qkv, k, v, n, d, c.self_heads, n, 3 * d);
            out = linear(name + ".self", out, n, d, d, Float);
            query = norm(name + ".norm1", out, n, d, c.decoder_eps, false, Store, true, query);
            auto cross = sum(query, query_pos, n * d, temp(n, d));
            values = linear(name + ".value", memory, rows, d, d);
            int samples = c.cross_heads * c.points * int(levels.size());
            auto offsets = linear(name + ".offset", cross, n, samples * 2, d, Float);
            auto weights = linear(name + ".attention", cross, n, samples, d, Float);
            out = temp(n, d);
            add(Deform, n * d, {d, c.cross_heads, c.points}, {out, values, boxes, offsets, weights});
            metadata(ops.back().p.v, 3);
            out = linear(name + ".cross", out, n, d, d, Float);
            query = norm(name + ".norm2", out, n, d, c.decoder_eps, false, Store, true, query);
            out = linear(name + ".fc1", query, n, c.decoder_ffn, d, c.decoder_gelu ? Gelu : Relu);
            out = linear(name + ".fc2", out, n, d, c.decoder_ffn, Float);
            query = norm(name + ".norm3", out, n, d, c.decoder_eps, false, Store, true, query);
            if (!c.lite && i + 1 < c.layers)
                boxes = refine(boxes, mlp("head.box", query, n, d, 4, 3, true, true));
        }
        query = norm("dec.norm", query, n, d, c.decoder_eps);
        logits_bytes = size_t(n) * c.classes * 4;
        boxes_offset = tfcommon::tfw_align_up(logits_bytes, 256);
        output_bytes = boxes_offset + size_t(n) * 4 * 4;
        linear("head.class", query, n, c.classes, d, Float, {Output, 0, 0});
        refine(boxes, mlp("head.box", query, n, d, 4, 3, true), false, {Output, boxes_offset, 0});
    }

    void allocate() {
        std::vector<size_t> last(sizes.size()), addresses(sizes.size(), SIZE_MAX);
        std::vector<std::vector<int>> release(ops.size());
        for (size_t i = 0; i < ops.size(); ++i)
            for (auto ref : ops[i].args)
                if (ref.id) last[ref.id] = i;
        for (size_t id = 1; id < sizes.size(); ++id) release[last[id]].push_back(int(id));

        std::map<size_t, size_t> free;
        for (size_t i = 0; i < ops.size(); ++i) {
            for (auto& ref : ops[i].args) {
                if (!ref.id) continue;
                auto& address = addresses[ref.id];
                if (address == SIZE_MAX) {
                    size_t size = tfcommon::tfw_align_up(sizes[ref.id], 256);
                    auto candidate = std::find_if(free.begin(), free.end(),
                                                  [&](auto span) { return span.second >= size; });
                    if (candidate == free.end()) {
                        address = scratch;
                        scratch += size;
                    } else {
                        address = candidate->first;
                        size_t left = candidate->second - size;
                        free.erase(candidate);
                        if (left) free.emplace(address + size, left);
                    }
                }
                ref.offset += address;
            }
            for (int id : release[i]) {
                size_t start = addresses[id], size = tfcommon::tfw_align_up(sizes[id], 256);
                auto next = free.lower_bound(start);
                if (next != free.end() && start + size == next->first) {
                    size += next->second;
                    next = free.erase(next);
                }
                if (next != free.begin()) {
                    auto prev = std::prev(next);
                    if (prev->first + prev->second == start) {
                        start = prev->first;
                        size += prev->second;
                        free.erase(prev);
                    }
                }
                free.emplace(start, size);
            }
        }
        require(scratch <= size_t(1024) * 1024 * 1024, "RF-DETR scratch exceeds 1 GiB");
    }
};

inline size_t input_bytes(const void* image, int h, int w, int dtype, const float* logits,
                          const float* boxes, int interactive) {
    require(image && logits && boxes && h > 0 && h <= 8192 && w > 0 && w <= 8192 &&
            (dtype == 0 || dtype == 1) && (interactive == 0 || interactive == 1),
            "Expected RGB uint8 or float32 image and valid output buffers");
    return size_t(h) * w * 3 * (dtype == 0 ? 1 : 4);
}

struct Pacer {
    using Clock = std::chrono::steady_clock;
    Clock::time_point next{};
    void frame(bool interactive) {
        if (!interactive) return;
        std::this_thread::sleep_until(next);
        next = Clock::now() + std::chrono::microseconds(16667);
    }
};
}

extern "C" {

void* tf_rf_detr_create(const char* path, const char* shader, int device);
void tf_rf_detr_destroy(void* engine);
const char* tf_rf_detr_last_error();

// dtype 0 is packed uint8 RGB. dtype 1 is packed float32 RGB in [0, 1].
// The caller provides num_queries * num_classes floats for logits and
// num_queries * 4 floats for cxcywh boxes in image-relative coordinates.
// Returns 0 on success and -1 on failure. Errors are local to the calling thread.
int tf_rf_detr_detect(void* engine, const void* input, int height, int width, int dtype,
                      int interactive, float* logits, float* boxes);

}
