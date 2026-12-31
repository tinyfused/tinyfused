// SPDX-License-Identifier: MIT
#pragma once

#include "tf_vggt_model.h"

#include <chrono>
#include <iterator>
#include <map>
#include <thread>

namespace vggt {

// Storage for Q, K, V, probabilities, logits and the FP32 P*V tile.
inline size_t attention_scratch_size(int width, int queries) {
    size_t pitch = 16;
    while (pitch < size_t(width)) pitch *= 2;
    constexpr int keys = 16;
    return (queries + 2 * keys) * pitch * sizeof(uint16_t)
         + queries * keys * (sizeof(uint16_t) + sizeof(float))
         + queries * pitch * sizeof(float);
}

enum Buffer { Absent, Input, Pose, Depth, DepthConfidence, Points, PointConfidence, Scratch };
constexpr int Weights = -1;
constexpr int ConvWeights = -2;
constexpr int WinogradWeights = -3;

struct Ref {
    int id = Absent;
    size_t off = 0;
    Ref plus(size_t bytes) const { return {id, off + bytes}; }
};

enum class Kernel {
    Im2Col, ResizePosition, Tokens, Norm, Qkv, Attention, LayerScale, ResidualNorm, Concat,
    PoseInput, Silu, Modulate, PoseOutput, Position, Shuffle, Add, Resize, DenseOutput,
    Gemm, Epilogue, WinogradInput, WinogradGemm, WinogradOutput
};
inline constexpr const char* kernel_names[] = {
    "vggt_im2col", "vggt_resize_position", "vggt_tokens", "vggt_norm", "vggt_qkv",
    "vggt_attention", "vggt_layer_scale", "vggt_residual_norm", "vggt_concat", "vggt_pose_input", "vggt_silu",
    "vggt_modulate", "vggt_pose_output", "vggt_position", "vggt_shuffle", "vggt_add",
    "vggt_resize", "vggt_dense_output", "vggt_gemm", "vggt_epilogue",
    "vggt_winograd_input", nullptr, "vggt_winograd_output"
};

enum Epilogue { Store, Gelu, Relu, Float, ResidualHalf, ResidualFloat };
struct Params {
    int work = 0, base = 0, rows = 0, d = 0, k = 0, h = 0, w = 0;
    int oh = 0, ow = 0, stride = 0, pad = 0, seq = 0, heads = 0;
    int special = 0, grid = 0, mode = 0, first = 0;
    float eps = 0;
};
static_assert(sizeof(Params) == 72);

struct Op {
    Kernel kernel;
    Params p;
    std::array<Ref, 6> args{};
};

struct Plan {
    Shape shape;
    std::array<size_t, Scratch + 1> bytes{};
    std::vector<Op> ops;
    size_t gemm_scratch = 0;

    static constexpr int threads = 128;
    int queries;
    bool winograd;
    static bool grouped(Kernel k) {
        return k == Kernel::Norm || k == Kernel::ResidualNorm || k == Kernel::Attention;
    }
    static int items_per_thread(Kernel k) {
        switch (k) {
        case Kernel::Im2Col: case Kernel::Resize: case Kernel::Modulate:
        case Kernel::LayerScale: case Kernel::Add: case Kernel::Silu:
            return 4;
        default: return 1;
        }
    }
    static int groups(const Op& op) {
        return grouped(op.kernel) ? op.p.work : (op.p.work - 1) / (threads * items_per_thread(op.kernel)) + 1;
    }

    Plan(const Model& model, Shape s, int query_tile, bool winograd = false)
        : shape(s), queries(query_tile), winograd(winograd) {
        bytes[Input] = size_t(s.pixels) * 3 * (s.dtype == 0 ? 4 : 1);
        bytes[Pose] = size_t(s.views) * 9 * 4;
        bytes[Depth] = bytes[DepthConfidence] = bytes[PointConfidence] = size_t(s.pixels) * 4;
        bytes[Points] = size_t(s.pixels) * 3 * 4;
        Builder builder{*this, model, {}};
        builder.forward();
        builder.place();
    }

private:
    struct Allocation {
        size_t bytes, off = 0;
        int first = INT_MAX, last = -1;
    };

    struct Builder {
        Plan& plan;
        const Model& model;
        std::vector<Allocation> allocations;

        Ref weight(const std::string& name) const { return {Weights, model.offsets.at(name)}; }
        Ref alloc(size_t items, int item_size = 2) {
            allocations.push_back({tfcommon::tfw_align_up(items * item_size, 256)});
            return {Scratch + int(allocations.size()), 0};
        }
        void emit(Kernel k, int count, Params p, std::initializer_list<Ref> args) {
            p.work = count;
            Op op{k, p};
            std::copy(args.begin(), args.end(), op.args.begin());
            int index = int(plan.ops.size());
            for (auto ref : op.args) {
                if (ref.id <= Scratch) continue;
                auto& a = allocations[ref.id - Scratch - 1];
                a.first = std::min(a.first, index);
                a.last = index;
            }
            plan.ops.push_back(op);
        }

        // Reuse storage as soon as the last dispatch using a range has completed.
        void place() {
            std::vector<std::vector<int>> releases(plan.ops.size());
            std::map<size_t, size_t> free;
            size_t end = 0;
            auto release = [&](size_t off, size_t size) {
                auto next = free.lower_bound(off);
                if (next != free.begin()) {
                    auto prev = std::prev(next);
                    if (prev->first + prev->second == off) {
                        off = prev->first;
                        size += prev->second;
                        free.erase(prev);
                    }
                }
                if (next != free.end() && off + size == next->first) {
                    size += next->second;
                    free.erase(next);
                }
                if (off + size == end) end = off;
                else free.emplace(off, size);
            };
            for (int i = 0; i < int(plan.ops.size()); ++i) {
                for (auto& ref : plan.ops[i].args) {
                    if (ref.id <= Scratch) continue;
                    int id = ref.id - Scratch - 1;
                    auto& a = allocations[id];
                    if (a.first == i) {
                        auto best = free.end();
                        for (auto it = free.begin(); it != free.end(); ++it)
                            if (it->second >= a.bytes && (best == free.end() || it->second < best->second))
                                best = it;
                        if (best == free.end()) {
                            a.off = end;
                            end += a.bytes;
                            plan.bytes[Scratch] = std::max(plan.bytes[Scratch], end);
                        } else {
                            a.off = best->first;
                            size_t remaining = best->second - a.bytes;
                            free.erase(best);
                            if (remaining) free.emplace(a.off + a.bytes, remaining);
                        }
                        releases[a.last].push_back(id);
                        a.first = -1;
                    }
                    ref = {Scratch, ref.off + a.off};
                }
                for (int id : releases[i]) release(allocations[id].off, allocations[id].bytes);
            }
        }

        Ref gemm(Ref x, const std::string& key, int m, int n, int k, Epilogue epi = Store,
                 Ref out = {}, bool bias = true) {
            if (!out.id) out = alloc(size_t(m) * n, epi == Float ? 4 : 2);
            // Bound fallback FP32 workspace and keep GPU submissions sliceable.
            auto w = weight(key + ".weight");
            auto packed = model.conv_offsets.find(w.off);
            if (packed != model.conv_offsets.end()) w = {ConvWeights, packed->second};
            const int tile = w.id == ConvWeights ? 4096 : 2048;
            for (int first = 0; first < m; first += tile) {
                Params p;
                p.rows = std::min(tile, m - first);
                p.d = n;
                p.k = k;
                p.mode = epi;
                p.first = bias;
                size_t size = epi == Float || epi == ResidualFloat ? 4 : 2;
                emit(Kernel::Gemm, p.rows * n, p,
                     {x.plus(size_t(first) * k * 2), w,
                      bias ? weight(key + ".bias") : Ref{}, out.plus(size_t(first) * n * size)});
                plan.gemm_scratch = std::max(plan.gemm_scratch, size_t(p.rows) * n * 4);
            }
            return out;
        }

        Ref norm(Ref x, int m, int d, float eps, const std::string& key = {}) {
            Ref out = alloc(size_t(m) * d);
            Params p;
            p.rows = m;
            p.d = d;
            p.eps = eps;
            p.mode = !key.empty();
            emit(Kernel::Norm, m, p, {x, key.empty() ? Ref{} : weight(key + ".weight"),
                                     key.empty() ? Ref{} : weight(key + ".bias"), out});
            return out;
        }

        Ref residual_norm(Ref x, Ref delta, int m, int d, float eps,
                          Ref gamma, const std::string& key) {
            Ref out = alloc(size_t(m) * d);
            Params p;
            p.d = d;
            p.eps = eps;
            p.mode = 1;
            emit(Kernel::ResidualNorm, m, p,
                 {x, delta, gamma, weight(key + ".weight"), weight(key + ".bias"), out});
            return out;
        }

        Ref transformer(Ref x, int m, int d, int seq, int heads, bool rope, float eps,
                        const std::string& key, Ref prepared = {},
                        const std::string& next_norm = {}, float next_eps = 0.0f) {
            const auto attn = key + ".attn";
            Ref y = prepared.id ? prepared : norm(x, m, d, eps, key + ".norm1");
            Ref qkv = gemm(y, attn + ".qkv", m, 3 * d, d);
            Params p;
            p.rows = m;
            p.d = d;
            p.seq = seq;
            p.heads = heads;
            p.special = 1 + model.cfg.registers;
            p.grid = plan.shape.gw;
            p.first = plan.shape.tokens;
            p.mode = rope;
            p.eps = eps;
            // Blocks with rotary attention normalize and rotate while packing Q/K/V.
            Ref input = qkv;
            if (rope) {
                input = alloc(size_t(m) * 3 * d);
                emit(Kernel::Qkv, m * 3 * heads * 32, p,
                     {qkv, weight(attn + ".q_norm.weight"), weight(attn + ".q_norm.bias"),
                      weight(attn + ".k_norm.weight"), weight(attn + ".k_norm.bias"), input});
            }
            Ref a = alloc(size_t(m) * d);
            emit(Kernel::Attention, (m / seq) * heads * ((seq + plan.queries - 1) / plan.queries), p,
                 {input, a});
            Ref projection = gemm(a, attn + ".proj", m, d, d);
            y = residual_norm(x, projection, m, d, eps, weight(key + ".ls1.gamma"), key + ".norm2");
            Ref hidden = gemm(y, key + ".mlp.fc1", m, 4 * d, d, Gelu);
            Ref delta = gemm(hidden, key + ".mlp.fc2", m, d, 4 * d);
            Ref gamma = weight(key + ".ls2.gamma");
            if (!next_norm.empty()) return residual_norm(x, delta, m, d, next_eps, gamma, next_norm);
            emit(Kernel::LayerScale, m * d, p, {delta, gamma, x});
            return {};
        }

        Ref tokens(Ref patches, bool aggregator) {
            const auto& c = model.cfg;
            const auto& s = plan.shape;
            const std::string key = "aggregator.patch_embed";
            Ref pos;
            if (!aggregator) {
                pos = weight(key + ".pos_embed").plus(size_t(c.dim) * 4);
                if (s.gh != c.backbone_grid || s.gw != c.backbone_grid) {
                    Ref row = alloc(size_t(c.backbone_grid) * s.gw * c.dim, 4);
                    Ref resized = alloc(size_t(s.patches) * c.dim, 4);
                    Params p;
                    p.d = c.dim;
                    p.h = p.oh = c.backbone_grid;
                    p.w = c.backbone_grid;
                    p.ow = s.gw;
                    emit(Kernel::ResizePosition, p.oh * p.ow * p.d, p, {pos, row});
                    p.w = p.ow;
                    p.oh = s.gh;
                    p.mode = 1;
                    emit(Kernel::ResizePosition, s.patches * c.dim, p, {row, resized});
                    pos = resized;
                }
            }
            Ref out = alloc(size_t(s.views) * s.tokens * c.dim);
            Params p;
            p.d = c.dim;
            p.seq = s.tokens;
            p.special = 1 + c.registers;
            p.mode = aggregator;
            emit(Kernel::Tokens, s.views * s.tokens * c.dim, p,
                 {patches, aggregator ? weight("aggregator.camera_token") : weight(key + ".cls_token"),
                  c.registers ? weight(aggregator ? "aggregator.register_token" : key + ".register_tokens") : Ref{},
                  aggregator ? Ref{} : weight(key + ".pos_embed"), pos, out});
            return out;
        }

        Ref concat(Ref frame, Ref global, int mode) {
            const auto& c = model.cfg;
            const auto& s = plan.shape;
            // Copy frame tokens before the global block, or gather paired patch/camera tokens.
            int rows = s.views * (mode == 2 ? 1 : mode == 1 ? s.patches : s.tokens);
            int width = mode ? 2 * c.dim : c.dim;
            Ref out = alloc(size_t(rows) * width);
            Params p;
            p.d = c.dim;
            p.seq = s.tokens;
            p.special = 1 + c.registers;
            p.mode = mode;
            emit(Kernel::Concat, rows * width, p, {frame, global, out});
            return out;
        }

        void camera(Ref cameras) {
            const auto& c = model.cfg;
            int m = plan.shape.views, d = 2 * c.dim;
            const std::string key = "camera_head";
            Ref base = norm(cameras, m, d, 1e-5f, key + ".token_norm");
            Ref pose = alloc(size_t(m) * 9, 4);
            Params p;
            p.d = d;
            Ref normalized = norm(base, m, d, 1e-6f);
            for (int i = 0; i < c.camera_iterations; ++i) {
                Ref input = alloc(size_t(m) * 9);
                p.mode = i != 0;
                emit(Kernel::PoseInput, m * 9, p,
                     {weight(key + ".empty_pose_tokens"), pose, input});
                Ref embed = gemm(input, key + ".embed_pose", m, d, 9);
                emit(Kernel::Silu, m * d, p, {embed});
                Ref modulation = gemm(embed, key + ".poseLN_modulation.1", m, 3 * d, d);
                Ref update = alloc(size_t(m) * d);
                emit(Kernel::Modulate, m * d, p, {base, normalized, modulation, update});
                Ref y;
                for (int j = 0; j < c.camera_depth; ++j) {
                    const auto next = j + 1 == c.camera_depth ? key + ".trunk_norm"
                                                               : layer(key + ".trunk", j + 1) + ".norm1";
                    y = transformer(update, m, d, m, c.camera_heads, false, 1e-5f,
                                    layer(key + ".trunk", j), y, next, 1e-5f);
                }
                Ref hidden = gemm(y, key + ".pose_branch.fc1", m, d / 2, d, Gelu);
                gemm(hidden, key + ".pose_branch.fc2", m, 9, d / 2, i ? ResidualFloat : Float, pose);
            }
            emit(Kernel::PoseOutput, m * 9, p, {pose, {Pose, 0}});
        }

        struct Map {
            Ref data;
            int h, w, d, batch;
            int rows() const { return batch * h * w; }
        };

        Map winograd_conv(Map x, Ref weight, Ref bias, int n, bool relu_input,
                          Epilogue epi, Ref result) {
            if (!result.id) result = alloc(size_t(x.rows()) * n);
            const int tile_width = (x.w + 1) / 2, tile_height = (x.h + 1) / 2;
            const int total = x.batch * tile_width * tile_height, tile = std::min(total, 1024);
            Ref input = alloc(size_t(16) * tile * x.d);
            Ref acc = alloc(size_t(16) * tile * n, 4);
            Params p;
            p.h = x.h;
            p.w = x.w;
            p.ow = tile_width;
            p.d = x.d;
            p.heads = n;
            p.mode = relu_input;
            for (int first = 0; first < total; first += tile) {
                p.first = first;
                p.rows = std::min(tile, total - first);
                emit(Kernel::WinogradInput, p.rows * x.d / 4, p, {x.data, input});
                emit(Kernel::WinogradGemm, p.rows * n, p, {input, weight, acc});
                Params z = p;
                z.mode = epi;
                z.special = bias.id != Absent;
                emit(Kernel::WinogradOutput, p.rows * n / 4, z, {acc, bias, result});
            }
            return {result, x.h, x.w, n, x.batch};
        }

        Map conv(Map x, const std::string& key, int n, int kernel, int stride = 1,
                 bool bias = true, bool relu_input = false, Epilogue epi = Store, Ref result = {}) {
            if (kernel == 1)
                return {gemm(x.data, key, x.rows(), n, x.d, epi, result, bias), x.h, x.w, n, x.batch};
            if (plan.winograd && stride == 1 && x.h * x.w >= 256) {
                auto transformed = model.winograd_offsets.find(weight(key + ".weight").off);
                if (transformed != model.winograd_offsets.end())
                    return winograd_conv(x, {WinogradWeights, transformed->second},
                                         bias ? weight(key + ".bias") : Ref{}, n, relu_input, epi, result);
            }
            const int h = (x.h - 1) / stride + 1, w = (x.w - 1) / stride + 1;
            const int k = kernel * kernel * x.d;
            const int tile = std::min(4096, std::max(32, 2621440 / k));
            const int rows = x.batch * h * w;
            if (!result.id) result = alloc(size_t(rows) * n);
            Ref columns = alloc(size_t(std::min(rows, tile)) * k);
            for (int first = 0; first < rows; first += tile) {
                Params p;
                p.first = first;
                p.rows = std::min(tile, rows - first);
                p.d = x.d;
                p.k = kernel;
                p.h = x.h;
                p.w = x.w;
                p.oh = h;
                p.ow = w;
                p.stride = stride;
                p.pad = kernel / 2;
                p.mode = relu_input ? 3 : 2;
                emit(Kernel::Im2Col, p.rows * k, p, {x.data, columns});
                gemm(columns, key, p.rows, n, k, epi, result.plus(size_t(first) * n * 2), bias);
            }
            return {result, h, w, n, x.batch};
        }

        void position(Map x) {
            Params p;
            p.h = x.h;
            p.w = x.w;
            p.d = x.d;
            p.eps = float(plan.shape.width) / float(plan.shape.height);
            emit(Kernel::Position, x.rows() * x.d, p, {x.data});
        }

        Map resize(Map x, int h, int w) {
            Ref out = alloc(size_t(x.batch) * h * w * x.d);
            Params p;
            p.h = x.h;
            p.w = x.w;
            p.oh = h;
            p.ow = w;
            p.d = x.d;
            emit(Kernel::Resize, x.batch * h * w * x.d, p, {x.data, out});
            return {out, h, w, x.d, x.batch};
        }

        void rcu(Map x, const std::string& key) {
            auto mid = conv(x, key + ".conv1", x.d, 3, 1, true, true);
            conv(mid, key + ".conv2", x.d, 3, 1, true, true, ResidualHalf, x.data);
        }

        void dense(const std::array<Ref, 4>& taps, int view, int batch, bool points) {
            const auto& c = model.cfg;
            const auto& s = plan.shape;
            const std::string key = points ? "point_head" : "depth_head";
            const std::string scratch = key + ".scratch";
            std::array<Map, 4> skip{};
            for (int i = 0; i < 4; ++i) {
                int n = c.channels[i];
                Ref tap = taps[i].plus(size_t(view) * s.patches * 2 * c.dim * 2);
                Ref y = norm(tap, batch * s.patches, 2 * c.dim, 1e-5f, key + ".norm");
                Map x = conv({y, s.gh, s.gw, 2 * c.dim, batch}, layer(key + ".projects", i), n, 1);
                position(x);
                const auto resizer = layer(key + ".resize_layers", i);
                if (i < 2) {
                    const int scale = 4 >> i;
                    Ref tiles = gemm(x.data, resizer, x.rows(), n * scale * scale, n);
                    Map up{alloc(size_t(x.rows()) * n * scale * scale), s.gh * scale, s.gw * scale, n, batch};
                    Params p;
                    p.d = n;
                    p.w = up.w;
                    p.ow = s.gw;
                    p.stride = scale;
                    emit(Kernel::Shuffle, up.rows() * n, p, {tiles, up.data});
                    x = up;
                }
                if (i == 3) x = conv(x, resizer, n, 3, 2);
                skip[i] = conv(x, scratch + ".layer" + std::to_string(i + 1) + "_rn",
                               c.features, 3, 1, false);
            }
            Map x = skip[3];
            for (int i = 3; i >= 0; --i) {
                auto ref = scratch + ".refinenet" + std::to_string(i + 1);
                if (i < 3) {
                    rcu(skip[i], ref + ".resConfUnit1");
                    emit(Kernel::Add, x.rows() * x.d, {}, {skip[i].data, x.data});
                }
                rcu(x, ref + ".resConfUnit2");
                x = i ? resize(x, skip[i - 1].h, skip[i - 1].w) : resize(x, x.h * 2, x.w * 2);
                x = conv(x, ref + ".out_conv", c.features, 1);
            }
            x = conv(x, scratch + ".output_conv1", c.features / 2, 3);
            x = resize(x, s.height, s.width);
            position(x);
            x = conv(x, scratch + ".output_conv2.0", c.output_features, 3, 1, true, false, Relu);
            int n = points ? 4 : 2;
            x = conv(x, scratch + ".output_conv2.2", n, 1, 1, true, false, Float);
            Params p;
            p.d = n;
            size_t offset = size_t(view) * s.height * s.width * 4;
            emit(Kernel::DenseOutput, x.rows(), p,
                 {x.data, {points ? Points : Depth, offset * (n - 1)},
                  {points ? PointConfidence : DepthConfidence, offset}});
        }

        void forward() {
            const auto& c = model.cfg;
            const auto& s = plan.shape;
            int m = s.views * s.tokens;
            const int patch_channels = c.patch * c.patch * 3;
            Ref patches = alloc(size_t(s.views) * s.patches * c.dim);
            const int tile = std::min(2048, std::max(32, 2621440 / patch_channels));
            Ref columns = alloc(size_t(std::min(tile, s.views * s.patches)) * patch_channels);
            const std::string backbone = "aggregator.patch_embed";
            for (int first = 0; first < s.views * s.patches; first += tile) {
                Params p;
                p.first = first;
                p.rows = std::min(tile, s.views * s.patches - first);
                p.d = 3;
                p.k = p.stride = c.patch;
                p.h = s.height;
                p.w = s.width;
                p.oh = s.gh;
                p.ow = s.gw;
                p.mode = s.dtype;
                emit(Kernel::Im2Col, p.rows * patch_channels, p, {{Input, 0}, columns});
                gemm(columns, backbone + ".patch_embed.proj", p.rows, c.dim, patch_channels, Store,
                     patches.plus(size_t(first) * c.dim * 2));
            }
            Ref x = tokens(patches, false);
            Ref prepared;
            for (int i = 0; i < c.backbone_depth; ++i) {
                const auto next = i + 1 == c.backbone_depth ? backbone + ".norm"
                                                            : layer(backbone + ".blocks", i + 1) + ".norm1";
                prepared = transformer(x, m, c.dim, s.tokens, c.heads, false, 1e-6f,
                                       layer(backbone + ".blocks", i), prepared, next, 1e-6f);
            }
            x = tokens(prepared, true);
            prepared = {};
            std::array<Ref, 4> taps;
            int next = 0;
            for (int i = 0; i < c.depth; ++i) {
                const auto global = layer("aggregator.global_blocks", i);
                prepared = transformer(x, m, c.dim, s.tokens, c.heads, true, 1e-5f,
                                       layer("aggregator.frame_blocks", i), prepared, global + ".norm1", 1e-5f);
                bool tap = next < 4 && i == c.taps[next];
                bool last = i == c.depth - 1;
                Ref frame;
                if (tap || last) frame = concat(x, {}, 0);
                const auto next_norm = last ? std::string{} : layer("aggregator.frame_blocks", i + 1) + ".norm1";
                prepared = transformer(x, m, c.dim, m, c.heads, true, 1e-5f, global, prepared, next_norm, 1e-5f);
                if (tap) taps[next++] = concat(frame, x, 1);
                if (last) camera(concat(frame, x, 2));
            }
            // Batch small DPT maps while bounding the growth of the decoder workspace.
            const int64_t channels = std::max({c.features, c.output_features, c.channels[0], c.channels[1]});
            const int64_t map_items = std::max(int64_t(s.patches) * 64, int64_t(s.height) * s.width) * channels;
            const int batch_size = int(std::clamp(int64_t(4 * 1024 * 1024) / map_items, int64_t(1), int64_t(4)));
            for (int view = 0; view < s.views; view += batch_size) {
                const int batch = std::min(batch_size, s.views - view);
                dense(taps, view, batch, false);
                dense(taps, view, batch, true);
            }
        }
    };
};

inline void validate_call(void* handle, const void* input, float* pose, float* depth,
                          float* depth_conf, float* points, float* point_conf) {
    if (!handle || !input || !pose || !depth || !depth_conf || !points || !point_conf)
        throw std::runtime_error("Missing VGGT input or output buffer");
}

inline void pace(bool interactive, std::chrono::steady_clock::time_point start) {
    if (interactive) std::this_thread::sleep_until(start + std::chrono::microseconds(16667));
}

} // namespace vggt
