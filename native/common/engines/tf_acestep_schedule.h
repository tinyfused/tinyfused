// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "tf_tfw_format.h"

namespace acestep {

constexpr int max_tokens = 32768;
constexpr int max_steps = 4096;
constexpr int warp = 32;

// Storage for Q, K, V, probabilities, logits and the FP32 P*V tile.
inline size_t attention_scratch_size(int width, int queries) {
    size_t pitch = 16;
    while (pitch < size_t(width)) pitch *= 2;
    constexpr int keys = 16;
    return (queries + 2 * keys) * pitch * sizeof(uint16_t)
         + queries * keys * (sizeof(uint16_t) + sizeof(float))
         + queries * pitch * sizeof(float);
}

enum Slot {
    Weights, X, Condition, Uncondition, Control, Encoded, KVC, KVU, Hidden,
    Norm, Projected, QKV, Query, Attended, LinearStats, Expanded, Gated,
    TimeInput, TimeHidden, TimeEmbed, TimeMod, CondVelocity, UncondVelocity,
    DecodeA, DecodeB, Output, GemmScratch, DcaeA, DcaeB, DcaeFeature,
    DcaeProjection, DcaeCols, DcaeHalf, DcaeQKV, DcaeFiltered, DcaeSpatial, DcaeGate,
    DcaeAttend, DcaeStats, Rope, Int8Input, Int8Scale, Slots
};
enum class Kernel {
    Convert, Time, Epilogue, GroupNorm, Ada, Residual, QK, Flash,
    LinearStats, LinearApply, Filter, Euler, Export, Decode, DcaeGather, DcaeShortcut,
    DcaeNorm, DcaeDepth, DcaePoint, DcaeGate, DcaeOutput, Rope, CopyHidden, Count
};
inline constexpr std::array<const char*, size_t(Kernel::Count)> kernels = {
    "ace_convert", "ace_time", "ace_epilogue", "ace_group_norm", "ace_ada",
    "ace_residual", "ace_qk", "ace_flash", "ace_linear_stats", "ace_linear_apply",
    "ace_filter", "ace_euler", "ace_export", "ace_decode", "ace_dcae_gather",
    "ace_dcae_shortcut", "ace_dcae_norm", "ace_dcae_depth", "ace_dcae_point",
    "ace_dcae_gate", "ace_dcae_output", "ace_rope", "ace_copy_hidden"
};

// Layout shared by the GPU entry points.
struct Params {
    int rows = 0, width = 0, inner = 0, heads = 0;
    int stride = 0, other = 0, mode = 0, base = 0;
    float eps = 0, theta = 0, scale = 0;
    int batches = 1;
};
static_assert(sizeof(Params) == 48);

struct Ref {
    Slot slot = Weights;
    size_t off = 0;
    Ref half_at(size_t index) const { return {slot, off + index * 2}; }
};
enum class Epi { Store, SiLU, SwiGLU, Residual, Float };

struct Config {
    int channels, patch, dim, heads, ffn, layers, cond, time;
    int patch_mid, patch_groups, cond_project, linear, qk_norm, cross_rope, rope_layout;
    int ffn_mode, ffn_kernel;
    float eps, theta, time_scale;
    int head() const { return dim / heads; }
    int patch_width() const { return channels * patch; }
};

constexpr uint64_t interactive_work_budget = 1000000000;
inline int matmul_slice(int rows, int cols, int inner, bool interactive) {
    if (!interactive) return rows;
    auto budget_rows = interactive_work_budget / (2 * uint64_t(cols) * inner);
    return std::min(rows, int(std::max<uint64_t>(16, budget_rows / 16 * 16)));
}

inline int items_per_thread(Kernel op, Params p) {
    switch (op) {
    case Kernel::Epilogue: return p.mode == int(Epi::SwiGLU) ? 4 : 1;
    case Kernel::Filter: case Kernel::Euler: case Kernel::DcaeGather:
    case Kernel::DcaeDepth: case Kernel::DcaeGate:
        return 4;
    default: return 1;
    }
}

inline uint64_t attention_cost(Kernel op, Params p, int query_tile) {
    switch (op) {
    case Kernel::Flash: return uint64_t(p.other) * p.width * 4 * query_tile;
    case Kernel::LinearStats: return uint64_t(p.rows) * 128 * 2;
    case Kernel::LinearApply: return uint64_t(p.inner) * 128 * 4;
    default: return 0;
    }
}

inline int checked_int(int64_t value) {
    if (value < 1 || value > std::numeric_limits<int>::max())
        throw std::runtime_error("ACE-Step tensor exceeds the supported index range");
    return int(value);
}

struct Linear { Ref weight, bias; };
inline bool int8_requested() {
    const char* quant = std::getenv("TF_ACESTEP_QUANT");
    return quant && std::string_view(quant) == "int8";
}

inline bool int8_matrix(int n, int k) {
    return n >= 128 && k >= 128 && n % 32 == 0 && k % 32 == 0;
}

struct Block {
    Linear qkv, self_out, q, kv, cross_out, up, down;
    Ref modulation, qk_norm, cross_norm, depth, depth_bias;
};
struct Stage {
    int in, out, kernel, stride;
    bool silu;
    Ref weight, bias;
};
using Sizes = std::array<size_t, Slots>;

#include "tf_acestep_dcae.h"

struct Schedule {
    Config c{};
    Linear patch, patch_out, cond, time_in, time_out, time_mod, final_out;
    Ref patch_scale, patch_bias, final_mod;
    std::vector<Block> blocks;
    std::vector<Stage> decoder;
    MusicDcae dcae;

    template<class Pack>
    void pack_int8(Pack pack) const {
        auto weight = [&](Linear linear, int n, int k) {
            if (int8_matrix(n, k)) pack(linear.weight.off, n, k);
        };
        for (const auto& block : blocks) {
            weight(block.qkv, 3 * c.dim, c.dim);
            weight(block.self_out, c.dim, c.dim);
            weight(block.q, c.dim, c.dim);
            weight(block.kv, 2 * c.dim, c.dim);
            weight(block.cross_out, c.dim, c.dim);
            weight(block.up, 2 * c.ffn, c.dim);
            weight(block.down, c.dim, c.ffn);
        }
    }

    void size_int8(Sizes& size, int frames, int rows, int uncond_rows, bool paired) const {
        const int tokens = std::max({frames / c.patch * (paired ? 2 : 1), rows, uncond_rows});
        size[Int8Input] = size_t(tokens) * std::max(c.dim, c.ffn);
        size[Int8Scale] = size_t(tokens) * sizeof(float);
    }

    // Backend adapters supply typed JSON access and the native .tfw bounds check.
    template<class Json, class Range>
    void bind(const Json& root, size_t total_bytes, Range in_bounds) {
        if (root.at("format").str() != "tfw_acestep" || root.at("license").str() != "MIT" ||
            root.at("version").integer() != 1 || root.at("total_bytes").integer() != total_bytes ||
            total_bytes % tfcommon::kTfwPageAlign)
            throw std::runtime_error("Invalid ACE-Step format, license, version, or file size");
        const auto source = root.at("source_license").str();
        if (source != "MIT" && source != "Apache-2.0")
            throw std::runtime_error("Unsupported ACE-Step source license");

        auto config = root.at("config");
        auto integer = [](const auto& obj, const char* key, int lo, int hi) {
            uint64_t value = obj.at(key).integer();
            if (value < uint64_t(lo) || value > uint64_t(hi))
                throw std::runtime_error(std::string("Invalid ACE-Step dimension: ") + key);
            return int(value);
        };
        auto real = [&](const char* key, double lo, double hi) {
            double value = config.at(key).number();
            if (!(value >= lo && value <= hi))
                throw std::runtime_error(std::string("Invalid ACE-Step parameter: ") + key);
            return float(value);
        };
        auto dim = [&](const char* key, int lo, int hi) { return integer(config, key, lo, hi); };
        c = {
            dim("latent_channels", 1, 1024), dim("patch_size", 1, 64),
            dim("hidden_size", 2, 8192), dim("num_heads", 1, 128),
            dim("ffn_dim", 1, 16384), dim("num_layers", 1, 96),
            dim("cond_dim", 1, 8192), dim("time_dim", 2, 1024),
            dim("patch_hidden", 0, 8192), dim("patch_groups", 0, 1024),
            dim("cond_project", 0, 1), dim("linear_attention", 0, 1),
            dim("qk_norm", 0, 1), dim("cross_rope", 0, 1), dim("rope_layout", 0, 1),
            dim("ffn_mode", 0, 1), dim("ffn_kernel", 1, 31),
            real("norm_eps", 1e-8, 1e-2), real("rope_theta", 2, 1e9),
            real("time_scale", 1, 100000)
        };
        if (c.dim % c.heads || c.head() % 2 || c.head() > 256 || c.time % 2 ||
            (!c.cond_project && c.cond != c.dim) || c.ffn_kernel % 2 == 0 ||
            (c.patch_mid ? (!c.patch_groups || c.patch_mid % c.patch_groups) : c.patch_groups))
            throw std::runtime_error("Inconsistent ACE-Step configuration");

        auto tensors = root.at("tensors");
        auto offsets = root.at("offsets");
        std::vector<std::pair<size_t, size_t>> spans;
        auto get = [&](const std::string& name, std::initializer_list<int> shape, bool half) {
            auto tensor = tensors.at(name.c_str());
            auto dims = tensor.at("shape");
            uint64_t count = 1;
            size_t i = 0;
            if (dims.length() != shape.size())
                throw std::runtime_error("Invalid ACE-Step shape for " + name);
            for (int d : shape) {
                if (dims.index(i++).integer() != uint64_t(d))
                    throw std::runtime_error("Invalid ACE-Step shape for " + name);
                count *= d;
            }
            uint64_t bytes = count * (half ? 2 : 4);
            uint64_t offset = tensor.at("offset").integer();
            if (tensor.at("dtype").str() != (half ? "float16" : "float32") ||
                tensor.at("nbytes").integer() != bytes || offsets.at(name.c_str()).integer() != offset ||
                offset % tfcommon::kTfwTensorAlign || !in_bounds(offset, bytes))
                throw std::runtime_error("Invalid ACE-Step tensor span for " + name);
            spans.emplace_back(size_t(offset), size_t(offset + bytes));
            return Ref{Weights, size_t(offset)};
        };
        auto linear = [&](const std::string& name, int n, int k) {
            return Linear{get(name + ".w", {n, k}, true), get(name + ".b", {n}, false)};
        };
        const int d = c.dim, f = c.ffn, p = c.patch_width();
        patch = linear("patch", c.patch_mid ? c.patch_mid : d, p);
        if (c.patch_mid) {
            patch_scale = get("patch_norm.w", {c.patch_mid}, false);
            patch_bias = get("patch_norm.b", {c.patch_mid}, false);
            patch_out = linear("patch_out", d, c.patch_mid);
        }
        if (c.cond_project) cond = linear("cond", d, c.cond);
        time_in = linear("time_in", d, c.time);
        time_out = linear("time_out", d, d);
        time_mod = linear("time_mod", 6 * d, d);
        final_mod = get("final_mod", {2, d}, false);
        final_out = linear("final_out", p, d);
        blocks.resize(c.layers);
        for (int i = 0; i < c.layers; ++i) {
            auto& b = blocks[i];
            const std::string prefix = "blocks." + std::to_string(i) + ".";
            b.qkv = linear(prefix + "qkv", 3 * d, d);
            b.self_out = linear(prefix + "self_out", d, d);
            b.q = linear(prefix + "q", d, d);
            b.kv = linear(prefix + "kv", 2 * d, d);
            b.cross_out = linear(prefix + "cross_out", d, d);
            b.up = linear(prefix + "up", 2 * f, d);
            b.down = linear(prefix + "down", d, f);
            b.modulation = get(prefix + "mod", {6, d}, false);
            if (c.qk_norm) {
                b.qk_norm = get(prefix + "qk_norm", {2, c.head()}, false);
                b.cross_norm = get(prefix + "cross_norm", {2, c.head()}, false);
            }
            const int depth_channels = c.ffn_mode ? 2 * f : f;
            b.depth = get(prefix + "depth.w", {depth_channels, c.ffn_kernel}, true);
            b.depth_bias = get(prefix + "depth.b", {depth_channels}, false);
        }
        auto stages = config.at("decoder");
        if (stages.length() > 12)
            throw std::runtime_error("Too many ACE-Step decoder stages");
        int in = c.channels, factor = 1;
        for (size_t i = 0; i < stages.length(); ++i) {
            auto stage = stages.index(i);
            int out = integer(stage, "channels", 1, 2048);
            int kernel = integer(stage, "kernel", 1, 64);
            int stride = integer(stage, "stride", 1, 32);
            bool silu = integer(stage, "silu", 0, 1);
            if (kernel < stride || (kernel - stride) % 2 || factor > 65536 / stride)
                throw std::runtime_error("Invalid ACE-Step decoder geometry");
            factor *= stride;
            std::string name = "decoder." + std::to_string(i);
            decoder.push_back({in, out, kernel, stride, silu,
                               get(name + ".w", {out, in, kernel}, true),
                               get(name + ".b", {out}, false)});
            in = out;
        }
        auto dcae_meta = config.at("music_dcae");
        if (dcae_meta.present()) {
            if (!decoder.empty()) throw std::runtime_error("Multiple ACE-Step decoder heads");
            dcae.bind(dcae_meta, c.channels, integer, get);
        }
        if ((!decoder.empty() && in != 2) || tensors.members() != spans.size() ||
            offsets.members() != spans.size())
            throw std::runtime_error("Invalid ACE-Step decoder channels or tensor table");
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i)
            if (spans[i].first < spans[i - 1].second)
                throw std::runtime_error("Overlapping ACE-Step weight tensors");
    }

    int audio_frames(int frames) const {
        if (dcae) return dcae.output_frames(frames);
        if (decoder.empty()) throw std::runtime_error("ACE-Step weights have no audio decoder");
        for (const auto& stage : decoder) frames = checked_int(int64_t(frames) * stage.stride);
        return frames;
    }

    Sizes scratch(int frames, int sc, int su, bool decode, bool paired = false) const {
        if (frames < 1 || frames % c.patch || frames / c.patch > max_tokens ||
            sc < 1 || sc > max_tokens || su < 0 || su > max_tokens)
            throw std::runtime_error("Invalid ACE-Step input shape or patch alignment");
        Sizes size{};
        int l = frames / c.patch * (paired ? 2 : 1), s = std::max(sc, su), d = c.dim, p = c.patch_width();
        auto half = [](int64_t rows, int width) { return size_t(checked_int(rows * width)) * 2; };
        auto floats = [&](int64_t rows, int width) { return half(rows, width) * 2; };
        size[X] = floats(frames, c.channels);
        size[Condition] = floats(sc, c.cond);
        if (su) size[Uncondition] = floats(su, c.cond);
        size[Control] = 3 * sizeof(float);
        size[Encoded] = half(s, std::max(c.cond, d));
        const bool shared_cache = paired && sc == su;
        size[KVC] = half(sc, 2 * d) * c.layers * (shared_cache ? 2 : 1);
        if (su && !shared_cache) size[KVU] = half(su, 2 * d) * c.layers;
        size[Hidden] = floats(l, d);
        size[Norm] = half(l, std::max({d, p, c.patch_mid}));
        size[Projected] = std::max(floats(l, std::max(d, c.patch_mid)), half(s, d));
        size[QKV] = half(l, 3 * d);
        size[Query] = half(l, d);
        size[Attended] = half(l, d);
        if (c.linear) size[LinearStats] = floats(d, c.head() + 1);
        size[Expanded] = half(l, 2 * c.ffn);
        size[Gated] = half(l, c.ffn);
        size[TimeInput] = half(1, std::max(c.time, d));
        size[TimeHidden] = half(1, d);
        size[TimeEmbed] = half(1, d);
        size[TimeMod] = half(1, 6 * d);
        size[Rope] = floats(std::max(frames / c.patch, s), c.head());
        size[CondVelocity] = floats(l, p);
        if (su && !paired) size[UncondVelocity] = size[CondVelocity];
        size[Output] = size[X];
        size[GemmScratch] = std::max({
            floats(l, std::max({3 * d, 2 * c.ffn, p, c.patch_mid})),
            floats(s, 2 * d), floats(1, 6 * d)
        });
        if (decode && dcae) {
            dcae.scratch(size, frames);
        } else if (decode) {
            size[Output] = floats(audio_frames(frames), 2);
            for (size_t i = 0; i < decoder.size(); ++i) {
                frames *= decoder[i].stride;
                if (i + 1 != decoder.size()) {
                    auto& bytes = size[i % 2 ? DecodeB : DecodeA];
                    bytes = std::max(bytes, floats(frames, decoder[i].out));
                }
            }
        }
        return size;
    }

    template<class Gpu>
    void prepare_rope(Gpu& g, int frames, int rows) const {
        rows = std::max(rows, frames / c.patch);
        Params p{rows, c.head()};
        p.theta = c.theta;
        g.items(Kernel::Rope, rows * (c.head() / 2), p, {{Rope}});
    }

    template<class Gpu>
    void prepare(Gpu& g, bool unconditional, int rows, bool shared_cache) const {
        const int d = c.dim;
        Slot input = unconditional ? Uncondition : Condition;
        Slot cache = unconditional && !shared_cache ? KVU : KVC;
        g.items(Kernel::Convert, rows * c.cond, {rows, c.cond}, {{input}, {Encoded}});
        Ref encoded{Encoded};
        if (c.cond_project) {
            g.gemm(rows, d, c.cond, encoded, cond, {Projected});
            encoded = {Projected};
        }
        for (size_t i = 0; i < blocks.size(); ++i) {
            size_t matrix = shared_cache ? 2 * i + size_t(unconditional) : i;
            Ref kv = Ref{cache}.half_at(matrix * rows * 2 * d);
            g.gemm(rows, 2 * d, d, encoded, blocks[i].kv, kv);
            qk(g, rows, 2 * d, 0, 1, blocks[i].cross_norm, kv, c.cross_rope);
            g.boundary();
        }
    }

    template<class Gpu>
    void prepare_time(Gpu& g) const {
        const int d = c.dim;
        Params time{1, c.time};
        time.scale = c.time_scale;
        g.items(Kernel::Time, c.time, time, {{Control}, {TimeInput}});
        g.gemm(1, d, c.time, {TimeInput}, time_in, {TimeHidden}, Epi::SiLU);
        g.gemm(1, d, d, {TimeHidden}, time_out, {TimeEmbed});
        // Preserve the unactivated embedding for final AdaLN.
        g.items(Kernel::Epilogue, d, {1, d, 0, 0, 0, 0, 5}, {{TimeEmbed}, {TimeHidden}});
        g.gemm(1, 6 * d, d, {TimeHidden}, time_mod, {TimeMod});
    }

    template<class Gpu>
    void forward(Gpu& g, int frames, int cond_rows, bool unconditional, int other_rows = 0) const {
        const int l = frames / c.patch, d = c.dim, f = c.ffn, p = c.patch_width();
        const int batches = other_rows ? 2 : 1, m = l * batches;
        const bool shared_cache = other_rows == cond_rows;
        Slot cache = unconditional ? KVU : KVC;
        Slot velocity = unconditional ? UncondVelocity : CondVelocity;
        g.items(Kernel::Convert, l * p, {l, p}, {{X}, {Norm}});
        if (c.patch_mid) {
            g.gemm(l, c.patch_mid, p, {Norm}, patch, {Projected}, Epi::Float);
            Params gn{l, c.patch_mid, c.patch_groups};
            gn.eps = c.eps;
            g.groups(Kernel::GroupNorm, c.patch_groups, 128, gn,
                     {{Projected}, patch_scale, patch_bias, {Norm}});
            g.gemm(l, d, c.patch_mid, {Norm}, patch_out, {Hidden}, Epi::Float);
        } else {
            g.gemm(l, d, p, {Norm}, patch, {Hidden}, Epi::Float);
        }

        ada(g, l, 0, blocks.front().modulation, {TimeMod});
        for (size_t i = 0; i < blocks.size(); ++i) {
            const auto& b = blocks[i];
            // Both branches share the patch embedding and the first self-attention.
            const bool shared = batches == 2 && i == 0;
            const int self_rows = shared ? l : m, self_batches = shared ? 1 : batches;
            g.gemm(self_rows, 3 * d, d, {Norm}, b.qkv, {QKV});
            const Params self_qk = qk_params(l, 3 * d, 0, 0, true, c.linear, true, self_batches);
            if (c.linear) {
                g.groups(Kernel::QK, l * c.heads, 2 * warp, self_qk, {{QKV}, b.qk_norm, {Rope}});
                Params att{l, d, c.head(), c.heads, 3 * d};
                att.eps = 1e-15f;
                g.items(Kernel::LinearStats, d * (c.head() + 1), att, {{QKV}, {LinearStats}});
                g.items(Kernel::LinearApply, l * d, att, {{QKV}, {LinearStats}, {Attended}});
            } else {
                g.groups(Kernel::QK, l * c.heads * self_batches, 2 * warp, self_qk, {{QKV}, b.qk_norm, {Rope}});
                flash(g, l, l, 3 * d, 3 * d, d, {QKV}, Ref{QKV}.half_at(d), {Attended}, self_batches);
            }
            g.gemm(self_rows, d, d, {Attended}, b.self_out, {Projected}, Epi::Float);
            residual(g, l, self_batches, 2, b.modulation, {}, {}, 2);
            g.gemm(self_rows, d, d, {Norm}, b.q, {Query});
            qk(g, l, d, 0, 0, b.cross_norm, {Query}, c.cross_rope, false, false, self_batches);
            if (shared_cache) {
                Ref kv = Ref{KVC}.half_at(i * size_t(cond_rows) * 4 * d);
                // A negative query stride broadcasts the first block's shared queries.
                flash(g, l, cond_rows, shared ? -d : d, 2 * d, d, {Query}, kv, {Attended}, batches);
            } else {
                for (int batch = 0; batch < batches; ++batch) {
                    const int keys = batch ? other_rows : cond_rows;
                    const size_t offset = size_t(batch) * l * d;
                    Ref query = Ref{Query}.half_at(shared ? 0 : offset);
                    Ref kv = Ref{batch ? KVU : cache}.half_at(i * size_t(keys) * 2 * d);
                    flash(g, l, keys, d, 2 * d, d, query, kv, Ref{Attended}.half_at(offset));
                }
            }
            if (shared) g.items(Kernel::CopyHidden, l * d, {l, d}, {{Hidden}});
            g.gemm(m, d, d, {Attended}, b.cross_out, {Hidden}, Epi::Residual);

            ada(g, l, 3, b.modulation, {TimeMod}, batches);
            Params filter{l, f, c.ffn_kernel, 0, 0, 0, c.ffn_mode};
            filter.batches = batches;
            Ref feed{Expanded}, result{Gated};
            if (c.ffn_mode) {
                g.gemm(m, 2 * f, d, {Norm}, b.up, feed, Epi::SiLU);
            } else {
                // Use the paired matmul epilogue where available.
                g.gemm(m, f, d, {Norm}, b.up, feed, Epi::SwiGLU);
            }
            g.items(Kernel::Filter, m * f, filter, {feed, b.depth, b.depth_bias, result});
            g.gemm(m, d, f, result, b.down, {Projected}, Epi::Float);
            bool final = i + 1 == blocks.size();
            residual(g, l, batches, 5, b.modulation, final ? final_mod : blocks[i + 1].modulation,
                     {final ? TimeEmbed : TimeMod}, int(final));
            g.boundary();
        }

        g.gemm(m, p, d, {Norm}, final_out, {velocity}, Epi::Float);
    }

    template<class Gpu>
    void finish(Gpu& g, int frames, bool decode, bool velocity) const {
        if (!decode) {
            int work = frames * c.channels;
            g.items(Kernel::Export, work, {frames, c.channels, 0, 0, 0, 0, int(velocity)},
                    {{X}, {CondVelocity}, {Output}});
            return;
        }
        if (dcae) {
            dcae.decode(g, frames);
            return;
        }
        Ref source{X};
        for (size_t i = 0; i < decoder.size(); ++i) {
            const auto& stage = decoder[i];
            int out_frames = frames * stage.stride;
            bool last = i + 1 == decoder.size();
            Ref dest{last ? Output : (i % 2 ? DecodeB : DecodeA)};
            Params p{out_frames, stage.out, stage.in, stage.kernel,
                     stage.stride, frames, int(stage.silu) | (last ? 2 : 0)};
            g.items(Kernel::Decode, out_frames * stage.out, p, {source, stage.weight, stage.bias, dest});
            source = dest;
            frames = out_frames;
            g.boundary();
        }
    }

private:
    template<class Gpu>
    void ada(Gpu& g, int rows, int part, Ref table, Ref time, int batches = 1) const {
        Params p{rows, c.dim, part};
        p.eps = c.eps;
        p.batches = batches;
        g.groups(Kernel::Ada, rows * batches, warp, p, {{Hidden}, table, time, {Norm}});
    }

    template<class Gpu>
    void residual(Gpu& g, int rows, int batches, int part, Ref table, Ref next_table, Ref next_time, int mode) const {
        Params p{rows, c.dim, part, 0, 0, 0, mode};
        p.eps = c.eps;
        p.batches = batches;
        g.groups(Kernel::Residual, rows * batches, warp, p,
                 {{Hidden}, {Projected}, table, {TimeMod}, {Norm}, next_table, next_time});
    }

    Params qk_params(int rows, int stride, int offset, int norm_index,
                     bool rope, bool relu, bool paired, int batches) const {
        Params p{rows, c.head(), offset, c.heads, stride, norm_index,
                 c.qk_norm | (rope ? 2 : 0) | (relu ? 4 : 0) | (c.rope_layout ? 8 : 0) | (paired ? 16 : 0)};
        p.eps = c.eps;
        p.batches = batches;
        return p;
    }

    template<class Gpu>
    void qk(Gpu& g, int rows, int stride, int offset, int norm_index, Ref norm, Ref data,
            bool rope, bool relu = false, bool paired = false, int batches = 1) const {
        if (!rope && !c.qk_norm && !relu) return;
        Params p = qk_params(rows, stride, offset, norm_index, rope, relu, paired, batches);
        g.groups(Kernel::QK, rows * c.heads * batches, paired ? 2 * warp : warp, p, {data, norm, {Rope}});
    }

    template<class Gpu>
    void flash(Gpu& g, int rows, int keys, int q_stride, int kv_stride, int v_off,
               Ref q, Ref kv, Ref out, int batches = 1) const {
        Params p{rows, c.head(), v_off, c.heads, q_stride, keys, kv_stride};
        p.scale = 1.0f / std::sqrt(float(c.head()));
        p.batches = batches;
        g.groups(Kernel::Flash, ((rows + Gpu::query_tile - 1) / Gpu::query_tile) * c.heads * batches,
                 warp, p, {q, kv, out});
    }
};

inline std::vector<std::array<float, 3>> controls(const float* times, int steps, float cfg) {
    if (steps < 1 || steps > max_steps || !std::isfinite(cfg))
        throw std::runtime_error("Invalid ACE-Step diffusion steps or guidance");
    std::vector<std::array<float, 3>> result;
    result.reserve(steps);
    for (int i = 0; i < steps; ++i) {
        float a = times ? times[i] : float(steps - i) / steps;
        float b = times ? times[i + 1] : float(steps - i - 1) / steps;
        if (!(a <= 1 && a > b && b >= 0))
            throw std::runtime_error("ACE-Step time schedule must strictly decrease within [0, 1]");
        result.push_back({a, a - b, cfg});
    }
    return result;
}

inline void validate_input(const float* x, const float* cond, const float* uncond, const Sizes& size) {
    auto finite = [](const float* data, size_t bytes) {
        if (!bytes) return;
        if (!data || !std::all_of(data, data + bytes / sizeof(float),
                                  [](float v) { return std::isfinite(v) && std::abs(v) <= 65504; }))
            throw std::runtime_error("ACE-Step input must contain finite FP16-range values");
    };
    finite(x, size[X]);
    finite(cond, size[Condition]);
    finite(uncond, size[Uncondition]);
}

} // namespace acestep
