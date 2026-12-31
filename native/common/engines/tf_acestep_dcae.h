// SPDX-License-Identifier: MIT
#pragma once

// Included by the schedule after the common kernel and buffer declarations.
struct MusicDcae {
    struct Affine { Ref weight, bias; };
    struct Scale { int kernel; Ref depth, point; };
    struct Block {
        Linear first, second, qkv, attention;
        Affine norm, attention_norm;
        Linear depth;
        std::vector<Scale> scales;
    };
    struct Level {
        int channels, heads;
        Linear up;
        std::vector<Block> blocks;
    };
    int height = 0, channels = 0, head = 0;
    float inverse_scale = 1, shift = 0, mel_scale = 1, mel_bias = 0;
    Linear input, output;
    Affine output_norm;
    std::vector<Level> levels;

    explicit operator bool() const { return height != 0; }
    int factor() const { return 1 << (levels.size() - 1); }
    int output_frames(int frames) const {
        return checked_int(int64_t(frames) * height * factor() * factor());
    }

    template<class Json, class Integer, class Get>
    void bind(const Json& meta, int flat_channels, Integer integer, Get get) {
        height = integer(meta, "latent_height", 1, 128);
        channels = integer(meta, "latent_channels", 1, 128);
        head = integer(meta, "head_dim", 1, 128);
        auto real = [&](const char* key, double lo, double hi) {
            double value = meta.at(key).number();
            if (!(value >= lo && value <= hi))
                throw std::runtime_error(std::string("Invalid MusicDCAE parameter: ") + key);
            return float(value);
        };
        inverse_scale = real("inverse_scale", 0.001, 1000);
        shift = real("shift", -1000, 1000);
        mel_scale = real("mel_scale", 0.001, 1000);
        mel_bias = real("mel_bias", -1000, 1000);
        auto stages = meta.at("levels");
        size_t count = stages.length();
        if (count < 1 || count > 5 || channels * height != flat_channels)
            throw std::runtime_error("Invalid MusicDCAE latent shape or level count");

        auto linear = [&](const std::string& name, int n, int k) {
            return Linear{get(name + ".w", {n, k}, true), get(name + ".b", {n}, false)};
        };
        auto norm = [&](const std::string& name, int n) {
            return Affine{get(name + ".w", {n}, false), get(name + ".b", {n}, false)};
        };
        int previous = 0;
        for (size_t i = 0; i < count; ++i) {
            auto stage = stages.index(i);
            int d = integer(stage, "channels", 1, 2048);
            int n = integer(stage, "blocks", 1, 16);
            bool efficient = integer(stage, "efficient", 0, 1);
            auto scales = stage.at("scales");
            if ((efficient && d % head) || scales.length() > 3 ||
                (!efficient && scales.length()) || (!i && d % channels) ||
                (i && (4 * d) % previous))
                throw std::runtime_error("Invalid MusicDCAE level configuration");
            Level level{d, efficient ? d / head : 0, {}, {}};
            std::string p = "music.levels." + std::to_string(i) + ".";
            if (!i) input = linear("music.in", d, 9 * channels);
            else level.up = linear(p + "up", d, 9 * previous);
            for (int j = 0; j < n; ++j) {
                std::string b = p + std::to_string(j) + ".";
                Block block{};
                block.norm = norm(b + "norm", d);
                if (efficient) {
                    block.qkv = linear(b + "qkv", 3 * d, d);
                    block.attention = linear(b + "attn", d, d * int(1 + scales.length()));
                    block.attention_norm = norm(b + "attn_norm", d);
                    block.first = linear(b + "first", 8 * d, d);
                    block.second = linear(b + "second", d, 4 * d);
                    block.depth = linear(b + "depth", 8 * d, 9);
                    for (size_t s = 0; s < scales.length(); ++s) {
                        auto k = scales.index(s).integer();
                        if (k < 1 || k > 15 || k % 2 == 0)
                            throw std::runtime_error("Invalid MusicDCAE spatial attention kernel");
                        std::string tag = b + "scales." + std::to_string(s);
                        block.scales.push_back({int(k), get(tag + ".depth", {3 * d, int(k * k)}, true),
                                                       get(tag + ".point", {3 * d, head}, true)});
                    }
                } else {
                    block.first = linear(b + "first", d, 9 * d);
                    block.second = linear(b + "second", d, 9 * d);
                }
                level.blocks.push_back(std::move(block));
            }
            levels.push_back(std::move(level));
            previous = d;
        }
        output_norm = norm("music.out_norm", previous);
        output = linear("music.out", 2, 9 * previous);
    }

    void scratch(Sizes& size, int frames) const {
        auto reserve = [&](Slot slot, int64_t rows, int cols, int bytes = 2) {
            auto n = size_t(checked_int(rows * cols)) * bytes;
            size[slot] = std::max(size[slot], n);
        };
        size[Output] = size_t(checked_int(int64_t(output_frames(frames)) * 2)) * sizeof(float);
        int64_t pixels = int64_t(height) * frames;
        int previous = channels;
        for (size_t i = 0; i < levels.size(); ++i) {
            const auto& level = levels[i];
            const int d = level.channels;
            if (i) pixels *= 4;
            int chunk = int(std::min<int64_t>(pixels, conv_chunk));
            reserve(DcaeA, pixels, d, 4);
            reserve(DcaeB, pixels, d, 4);
            reserve(DcaeFeature, pixels, d, 4);
            reserve(DcaeProjection, pixels, std::max(d, 2), 4);
            reserve(DcaeCols, chunk, 9 * std::max(previous, d));
            reserve(GemmScratch, chunk, d, 4);
            if (level.heads) {
                reserve(DcaeHalf, pixels, d);
                reserve(DcaeQKV, pixels, 3 * d, 4);
                reserve(DcaeFiltered, pixels, 8 * d, 4);
                reserve(DcaeSpatial, pixels, 8 * d, 4);
                reserve(DcaeGate, pixels, 4 * d);
                reserve(DcaeAttend, pixels, d * int(1 + level.blocks[0].scales.size()));
                reserve(DcaeStats, d, head + 1, 4);
                reserve(GemmScratch, pixels, 8 * d, 4);
            }
            previous = d;
        }
    }

    template<class Gpu>
    void decode(Gpu& g, int frames) const {
        int h = height, t = frames, prev = channels;
        Slot hidden = DcaeA, up = DcaeB;
        conv(g, h, t, prev, levels.front().channels, {X}, input, {hidden}, 2);
        shortcut(g, h, t, prev, levels.front().channels, {X}, {hidden}, false);
        for (size_t i = 0; i < levels.size(); ++i) {
            const auto& level = levels[i];
            int d = level.channels;
            if (i) {
                h *= 2;
                t *= 2;
                conv(g, h, t, prev, d, {hidden}, level.up, {up}, 1);
                shortcut(g, h, t, prev, d, {hidden}, {up}, true);
                std::swap(hidden, up);
            }
            for (const auto& b : level.blocks) {
                if (level.heads) {
                    efficient(g, h, t, d, level.heads, b, {hidden});
                } else {
                    conv(g, h, t, d, d, {hidden}, b.first, {DcaeFeature});
                    conv(g, h, t, d, d, {DcaeFeature}, b.second, {DcaeProjection}, 3);
                    norm(g, h * t, d, b.norm, {DcaeProjection}, {hidden}, 1);
                }
                g.boundary();
            }
            prev = d;
        }
        norm(g, h * t, prev, output_norm, {hidden}, {DcaeFeature}, 2);
        conv(g, h, t, prev, 2, {DcaeFeature}, output, {DcaeProjection});
        Params p{h * t, 2, h, t};
        p.scale = mel_scale;
        p.theta = mel_bias;
        g.items(Kernel::DcaeOutput, h * t * 2, p, {{DcaeProjection}, {Output}});
    }

private:
    static constexpr int conv_chunk = 2048;

    template<class Gpu>
    void conv(Gpu& g, int h, int t, int in, int out, Ref x, Linear weight,
              Ref dest, int mode = 0) const {
        int total = h * t;
        for (int row = 0; row < total; row += conv_chunk) {
            int rows = std::min(conv_chunk, total - row);
            Params p{rows, in, h, t, 0, 0, mode, row};
            p.scale = inverse_scale;
            p.theta = shift;
            g.items(Kernel::DcaeGather, rows * 9 * in, p, {x, {DcaeCols}});
            g.gemm(rows, out, 9 * in, {DcaeCols}, weight,
                   dest.half_at(size_t(row) * out * 2), Epi::Float);
            g.boundary();
        }
    }

    template<class Gpu>
    void shortcut(Gpu& g, int h, int t, int in, int out, Ref x, Ref dst, bool up) const {
        Params p{h * t, out, in, h, t, 0, int(up)};
        p.scale = inverse_scale;
        p.theta = shift;
        g.items(Kernel::DcaeShortcut, h * t * out, p, {x, dst});
    }

    template<class Gpu>
    void norm(Gpu& g, int rows, int width, Affine w, Ref x, Ref dst, int mode) const {
        Params p{rows, width, 0, 0, 0, 0, mode};
        p.eps = 1e-5f;
        g.groups(Kernel::DcaeNorm, rows, warp, p, {x, w.weight, w.bias, dst});
    }

    template<class Gpu>
    void attend(Gpu& g, int rows, int d, int heads, int width, int part, Ref input_qkv) const {
        Params p{rows, d, head, heads, 3 * d, width, 1};
        p.eps = 1e-15f;
        g.items(Kernel::LinearStats, d * (head + 1), p, {input_qkv, {DcaeStats}});
        g.items(Kernel::LinearApply, rows * d, p,
                {input_qkv, {DcaeStats}, Ref{DcaeAttend}.half_at(part * d)});
    }

    template<class Gpu>
    void efficient(Gpu& g, int h, int t, int d, int heads, const Block& b, Ref hidden) const {
        int rows = h * t, attended = d * int(1 + b.scales.size());
        g.items(Kernel::Convert, rows * d, {rows, d}, {hidden, {DcaeHalf}});
        g.gemm(rows, 3 * d, d, {DcaeHalf}, b.qkv, {DcaeQKV}, Epi::Float);
        attend(g, rows, d, heads, attended, 0, {DcaeQKV});
        for (size_t i = 0; i < b.scales.size(); ++i) {
            const auto& scale = b.scales[i];
            g.items(Kernel::DcaeDepth, rows * 3 * d, {rows, 3 * d, h, t, scale.kernel, 0, 2},
                    {{DcaeQKV}, scale.depth, {}, {DcaeSpatial}});
            g.items(Kernel::DcaePoint, rows * 3 * d, {rows, 3 * d, head},
                    {{DcaeSpatial}, scale.point, {DcaeFiltered}});
            attend(g, rows, d, heads, attended, int(i + 1), {DcaeFiltered});
        }
        g.gemm(rows, d, attended, {DcaeAttend}, b.attention, {DcaeProjection}, Epi::Float);
        norm(g, rows, d, b.attention_norm, {DcaeProjection}, hidden, 1);

        g.items(Kernel::Convert, rows * d, {rows, d}, {hidden, {DcaeHalf}});
        g.gemm(rows, 8 * d, d, {DcaeHalf}, b.first, {DcaeSpatial}, Epi::SiLU);
        g.items(Kernel::DcaeDepth, rows * 8 * d, {rows, 8 * d, h, t, 3, 0, 1},
                {{DcaeSpatial}, b.depth.weight, b.depth.bias, {DcaeFiltered}});
        g.items(Kernel::DcaeGate, rows * 4 * d, {rows, 4 * d}, {{DcaeFiltered}, {DcaeGate}});
        g.gemm(rows, d, 4 * d, {DcaeGate}, b.second, {DcaeProjection}, Epi::Float);
        norm(g, rows, d, b.norm, {DcaeProjection}, hidden, 1);
    }
};
