// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace super_res {

inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
inline int pad8(int n) { return (n + 7) & ~7; }

struct Conv {
    int in, out, kernel;
    size_t weight, bias;
    std::array<size_t, 2> winograd_weight{SIZE_MAX, SIZE_MAX};
    std::array<size_t, 2> winograd_quant_weight{SIZE_MAX, SIZE_MAX};
    std::array<size_t, 2> winograd_quant_scale{SIZE_MAX, SIZE_MAX};
    int k() const { return pad8(in * kernel * kernel); }
    int n() const { return pad8(out); }
};

struct Config {
    bool span, upstream;
    int scale, channels, blocks, growth, unshuffle;
    float input_range;
    std::array<float, 3> mean;
};

inline void validate_config(const Config& c) {
    require(c.scale == 2 || c.scale == 4, "super_res scale must be 2 or 4");
    require(c.channels >= 1 && c.channels <= 128, "Invalid super_res channels");
    require(c.blocks >= (c.span ? 2 : 1) && c.blocks <= 32, "Invalid super_res block count");
    require(c.span ? c.growth == 0 : (c.growth >= 1 && c.growth <= 64),
            "Invalid super_res growth channels");
    require(c.unshuffle == 1 || (!c.span && c.scale == 2 && c.unshuffle == 2),
            "Invalid super_res pixel-unshuffle");
    require(c.span || !c.upstream, "Invalid super_res SPAN layout");
    require(c.input_range > 0 && c.input_range <= 255, "Invalid super_res input range");
    for (float v : c.mean) require(v >= 0 && v <= 1, "Invalid super_res RGB mean");
    if (!c.span) {
        require(c.input_range == 1 && c.mean == std::array<float, 3>{},
                "RRDBNet requires unit-range RGB input");
    }
}

struct ConvParams {
    int iw, ih, ic, is, oc, os, oo, ker, up, start, rows, k, n, act;
};
struct PointParams {
    int rows, channels, stride, mode, offset, a_stride, b_stride;
};
struct ImageParams {
    int iw, ih, tx, ty, tw, th, cx, cy, cw, ch, ow, net, unshuffle, scale, is_float;
    float factor, mean_r, mean_g, mean_b;
};

inline bool same_region(const ImageParams& a, const ImageParams& b) {
    return a.tx == b.tx && a.ty == b.ty && a.tw == b.tw && a.th == b.th;
}

enum class Slot {
    Input, Early, State0, State1, FirstBlock, Block, First, Second, State2,
    Mixed, Head, Columns, Accum, Quantized, QuantScale, Image, Result, Count
};
enum Point { Copy, Residual = 2, Skip, Concat };
enum Activation { Store, Silu, Leaky, Spab, RdbResidual };
constexpr int gemm_rows = 8192;
constexpr size_t slot(Slot s) { return static_cast<size_t>(s); }

template<class Backend>
void span_projection(Backend& gpu, const Conv& layer, ConvParams p, Slot a, Slot b, Slot c, Slot d) {
    if (gpu.project_span(layer, p, a, b, c, d)) return;
    gpu.point({p.iw * p.ih, layer.out, layer.n(), Concat, p.is, layer.n(), layer.n()},
              a, b, c, d, Slot::Mixed);
    gpu.conv(layer, Slot::Mixed, Slot::Head, p, Slot::Count);
}

struct Plan {
    Config cfg;
    std::vector<Conv> layers;

    template<class Bind>
    explicit Plan(Config config, Bind bind) : cfg(config) {
        validate_config(cfg);
        const int c = cfg.channels;
        const int g = cfg.growth;
        auto add = [&](const std::string& name, int in, int out, int kernel = 3) {
            Conv layer{in, out, kernel, 0, 0};
            layer.weight = bind(name + ".weight", layer.n(), layer.k());
            layer.bias = bind(name + ".bias", layer.n(), 0);
            layers.push_back(layer);
        };
        if (cfg.span) {
            add("conv_1", 3, c);
            for (int i = 1; i <= cfg.blocks; ++i) {
                std::string prefix = "block_" + std::to_string(i);
                for (int j = 1; j <= 3; ++j)
                    add(prefix + ".c" + std::to_string(j) + "_r", c, c);
            }
            add("conv_cat", 4 * c, c, 1);
            add("conv_2", c, c);
            add("upsampler", c, 3 * cfg.scale * cfg.scale);
        } else {
            add("conv_first", 3 * cfg.unshuffle * cfg.unshuffle, c);
            for (int i = 0; i < cfg.blocks; ++i) {
                for (int j = 1; j <= 3; ++j) {
                    std::string prefix = "body." + std::to_string(i) + ".rdb" + std::to_string(j);
                    for (int k = 0; k < 5; ++k)
                        add(prefix + ".conv" + std::to_string(k + 1), c + k * g, k == 4 ? c : g);
                }
            }
            add("conv_body", c, c);
            add("conv_up1", c, c);
            if (cfg.scale * cfg.unshuffle == 4) add("conv_up2", c, c);
            add("conv_hr", c, c);
            add("conv_last", c, 3);
        }
    }

    template<class Backend>
    void forward(Backend& gpu, int w, int h) const {
        const int c = cfg.channels;
        const int stride = pad8(c);
        const int dense_stride = pad8(c + 4 * cfg.growth);
        const int rows = w * h;
        auto conv = [&](size_t i, Slot input, Slot output, int act = Store, int up = 1,
                        int in_stride = 0, int out_stride = 0, int offset = 0, Slot skip = Slot::Count) {
            const auto& layer = layers[i];
            gpu.conv(layer, input, output, ConvParams{
                w, h, layer.in, in_stride ? in_stride : pad8(layer.in),
                layer.out, out_stride ? out_stride : layer.n(), offset, layer.kernel, up,
                0, 0, layer.k(), layer.n(), act
            }, skip);
        };
        auto point = [&](int mode, Slot a, Slot b, Slot out, int a_stride, int b_stride,
                         int out_stride) {
            gpu.point({rows, c, stride, mode, out_stride, a_stride, b_stride},
                      a, b, b, b, out);
        };

        conv(0, Slot::Input, Slot::Early, Store, 1, 0, cfg.span ? stride : dense_stride);
        Slot state = Slot::Early;
        Slot next = Slot::State0;
        size_t layer = 1;
        if (cfg.span) {
            Slot penultimate = state;
            for (int i = 0; i < cfg.blocks; ++i) {
                conv(layer++, state, Slot::First, Silu);
                conv(layer++, Slot::First, Slot::Second, Silu);
                conv(layer++, Slot::Second, next, Spab, 1, 0, 0, 0, state);
                if (cfg.upstream && i == 0)
                    point(Copy, next, next, Slot::FirstBlock, stride, stride, stride);
                penultimate = state;
                state = next;
                // The requested head consumes the final input as well as the final output.
                next = next == Slot::State0 ? Slot::State1 : Slot::State0;
            }
            const size_t cat = layer++;
            const size_t tail = layer++;
            const Slot second = cfg.upstream ? Slot::Block : penultimate;
            const Slot third = cfg.upstream ? Slot::FirstBlock : state;
            const Slot fourth = cfg.upstream ? Slot::First : Slot::Second;
            if (cfg.upstream) conv(tail, state, Slot::Block);
            const auto& projection = layers[cat];
            span_projection(gpu, projection,
                            {w, h, projection.in, pad8(projection.in), c, stride, 0,
                             1, 1, 0, 0, projection.k(), projection.n(), Store},
                            Slot::Early, second, third, fourth);
            if (!cfg.upstream) conv(tail, Slot::Head, Slot::Block);
            conv(layer, cfg.upstream ? Slot::Head : Slot::Block, Slot::Mixed);
            return;
        }

        // Keep the base features in the same strided rows that receive each
        // dense append. Two spare states let the outer residual retain its base.
        for (int i = 0; i < cfg.blocks; ++i) {
            const Slot block = state;
            Slot first = block == Slot::State0 ? Slot::State2 : Slot::State0;
            Slot second = block == Slot::State1 ? Slot::State2 : Slot::State1;
            for (int j = 0; j < 3; ++j) {
                for (int k = 0; k < 4; ++k)
                    conv(layer++, state, state, Leaky, 1, dense_stride,
                         dense_stride, c + k * cfg.growth);
                next = j % 2 ? second : first;
                conv(layer++, state, next, RdbResidual, 1, dense_stride, dense_stride, 0, state);
                state = next;
            }
            point(Residual, state, block, state, dense_stride, dense_stride, dense_stride);
        }
        conv(layer++, state, Slot::Head, Store, 1, dense_stride);
        point(Skip, Slot::Head, Slot::Early, Slot::Head, stride, dense_stride, stride);
        conv(layer++, Slot::Head, Slot::State0, Leaky, 2);
        w *= 2;
        h *= 2;
        state = Slot::State0;
        if (cfg.scale * cfg.unshuffle == 4) {
            conv(layer++, state, Slot::State1, Leaky, 2);
            w *= 2;
            h *= 2;
            state = Slot::State1;
        }
        conv(layer++, state, Slot::Head, Leaky);
        conv(layer, Slot::Head, Slot::Mixed);
    }
};

struct Scratch {
    std::array<size_t, slot(Slot::Count)> bytes{};
    void reserve(Slot target, size_t count) {
        bytes[slot(target)] = std::max(bytes[slot(target)], count);
    }
    void conv(const Conv&, Slot, Slot target, ConvParams p, Slot) {
        const size_t rows = size_t(p.iw) * p.ih * p.up * p.up;
        require(rows <= size_t(std::numeric_limits<int>::max()) / std::max(p.os, p.n),
                "super_res tile is too large");
        reserve(target, rows * p.os * 2);
        reserve(Slot::Columns, std::min(rows, size_t(gemm_rows)) * p.k * 2);
        reserve(Slot::Accum, std::min(rows, size_t(gemm_rows)) * p.n * 4);
    }
    void point(PointParams p, Slot, Slot, Slot, Slot, Slot target) {
        reserve(target, size_t(p.rows) * p.offset * 2);
    }
    bool project_span(const Conv&, ConvParams, Slot, Slot, Slot, Slot) const { return false; }
};

inline void validate_image(const void* input, int h, int w, int dtype, const void* out,
                           int scale) {
    require(input && out && (dtype >= 0 && dtype <= 2) && h > 0 && w > 0,
            "Expected nonempty uint8 or float32 RGB buffers");
    const int limit = std::numeric_limits<int>::max() / scale;
    require(w <= limit && h <= limit &&
            uint64_t(w) * h * scale * scale * 3 <= std::numeric_limits<int>::max(),
            "super_res image is too large");
    if (dtype != 0) {
        require(reinterpret_cast<uintptr_t>(input) % alignof(float) == 0 &&
                reinterpret_cast<uintptr_t>(out) % alignof(float) == 0,
                "Float32 RGB buffers must be aligned");
    }
}

template<class Run>
void for_tiles(const Config& c, int w, int h, int dtype, bool interactive, Run run, int rrdb_core = 128) {
    int u = c.unshuffle;
    const int bw = (w + u - 1) / u;
    const int bh = (h + u - 1) / u;
    const int radius = c.span ? 3 * c.blocks + 3 : 15 * c.blocks + 5;
    const int core = interactive ? 48 : (c.span ? 256 : rrdb_core);
    const int sx = !interactive && bw <= core + radius ? bw : core;
    const int sy = !interactive && bh <= core + radius ? bh : core;
    const int net = c.scale * u;
    for (int y = 0; y < bh; y += sy) {
        for (int x = 0; x < bw; x += sx) {
            const int tx = std::max(0, x - radius);
            const int ty = std::max(0, y - radius);
            const int endx = std::min(x + sx, bw);
            const int endy = std::min(y + sy, bh);
            const int tw = std::min(endx + radius, bw) - tx;
            const int th = std::min(endy + radius, bh) - ty;
            const int cw = std::min(endx * net, w * c.scale) - x * net;
            const int ch = std::min(endy * net, h * c.scale) - y * net;
            const auto start = std::chrono::steady_clock::now();
            run(ImageParams{w, h, tx, ty, tw, th, x * net, y * net, cw, ch, w * c.scale,
                            net, u, c.scale, dtype, c.input_range, c.mean[0], c.mean[1], c.mean[2]});
            // Start at most one tile per display interval, without delaying the final tile.
            if (interactive && (endx < bw || endy < bh))
                std::this_thread::sleep_until(start + std::chrono::nanoseconds(16666667));
        }
    }
}

} // namespace super_res
