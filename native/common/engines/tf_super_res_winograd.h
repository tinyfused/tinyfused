// SPDX-License-Identifier: MIT
#pragma once

#include "tf_super_res_model.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace super_res {

constexpr int winograd_tile_batch = 16384;
constexpr int winograd_points(int tile) { return (tile + 2) * (tile + 2); }

inline bool winograd_f4_enabled(bool tuned_default) {
    const char* mode = std::getenv("TF_SUPER_RES_WINOGRAD");
    if (mode && std::strcmp(mode, "2") == 0) return false;
    if (mode && std::strcmp(mode, "4") == 0) return true;
    return tuned_default;
}

inline bool winograd_int8_enabled() {
    const char* mode = std::getenv("TF_SUPER_RES_QUANT");
    return mode && std::strcmp(mode, "int8") == 0;
}

struct WinogradParams {
    ConvParams conv;
    int start, rows, stride, first, tile;
};

inline int winograd_tiles(const ConvParams& p, int tile) {
    return ((p.iw * p.up + tile - 1) / tile) * ((p.ih * p.up + tile - 1) / tile);
}

inline bool use_winograd(const ConvParams& p) {
    return p.ker == 3 && p.ic % 8 == 0 && p.n >= 16 && winograd_tiles(p, 2) >= 128;
}

inline int winograd_tile_size(const ConvParams& p, bool f4) {
    return f4 && std::min(p.iw, p.ih) * p.up >= 64 && p.ic >= 32 &&
           (p.oc | p.oo | p.os) % 4 == 0 ? 4 : 2;
}

inline bool cache_winograd(const ConvParams& p, int tile) {
    return p.up == 1 && (p.oo > 0 || p.act == RdbResidual) &&
           p.oo % 8 == 0 && p.oc % 8 == 0 && winograd_tiles(p, tile) <= winograd_tile_batch;
}

inline bool quantize_winograd(const Config& cfg, const ConvParams& p) {
    // On RRDBNet, quantizing the first growth convolution in each dense
    // block keeps the residual chain and upsampling convolutions in FP16.
    const bool layer = cfg.span || (p.oo > 0 && p.ic == cfg.channels);
    return layer && std::min(p.iw, p.ih) * p.up >= 64 && p.ic % 16 == 0 &&
           p.n % 16 == 0 && (p.oc | p.oo | p.os) % 2 == 0;
}

struct WinogradScratch : Scratch {
    explicit WinogradScratch(const Config& config) : cfg(config) {}

    const Config& cfg;
    bool enabled = true;
    bool fused_f2 = false;
    bool f4 = false;
    bool int8 = false;

    void conv(const Conv& layer, Slot input, Slot output, ConvParams p, Slot skip) {
        Scratch::conv(layer, input, output, p, skip);
        if (!enabled || !use_winograd(p)) return;
        const int tile = winograd_tile_size(p, f4);
        const size_t points = winograd_points(tile) * pad8(std::min(winograd_tiles(p, tile), winograd_tile_batch));
        reserve(Slot::Columns, points * (cache_winograd(p, tile) ? p.is : p.ic) * 2);
        const bool quantized = int8 && quantize_winograd(cfg, p);
        if (quantized) {
            reserve(Slot::Quantized, points * p.ic);
            reserve(Slot::QuantScale, points * sizeof(float));
        }
        if (tile == 4 || !fused_f2) reserve(Slot::Accum, points * p.n * 4);
    }
};

// Each dense append keeps the existing channels in the transform workspace.
// The next convolution adds only the channels written by the previous one.
struct WinogradCache {
    Slot input = Slot::Count;
    int channels = 0;
    int tile = 0;

    void clear() { input = Slot::Count; }

    template<class Encode>
    void encode(ConvParams p, Slot src, int size, Encode&& encode_batch) {
        const int tiles = winograd_tiles(p, size);
        const bool cache = cache_winograd(p, size);
        const int first = cache && input == src && tile == size ? channels : 0;
        const int stride = cache ? p.is : p.ic;
        for (int start = 0; start < tiles; start += winograd_tile_batch)
            encode_batch(WinogradParams{p, start, pad8(std::min(tiles - start, winograd_tile_batch)),
                                        stride, first, size});
        input = cache && p.oo > 0 ? src : Slot::Count;
        channels = p.ic;
        tile = size;
    }
};

// The packed spatial kernel is [output, y, x, input]. Build
// [transform y, transform x, output, input] with FP64 intermediates.
template<class Half, class Store>
void transform_winograd_weights(const Conv& layer, const Half* source, int tile, Store store) {
    constexpr double g2[4][3] = {
        {1, 0, 0}, {0.5, 0.5, 0.5}, {0.5, -0.5, 0.5}, {0, 0, 1}
    };
    constexpr double g4[6][3] = {
        {0.25, 0, 0}, {-1.0/6, -1.0/6, -1.0/6}, {-1.0/6, 1.0/6, -1.0/6},
        {1.0/24, 1.0/12, 1.0/6}, {1.0/24, -1.0/12, 1.0/6}, {0, 0, 1}
    };
    // The shaders use the reciprocal factors in B^T. Their product in the
    // channel contraction cancels, leaving the original A^T coefficients.
    constexpr double inverse_scale[6] = {4, 4, 4, 2, 2, 4};
    const int extent = tile + 2;
    double g[6][3];
    for (int i = 0; i < extent; ++i)
        for (int j = 0; j < 3; ++j)
            g[i][j] = tile == 4 ? g4[i][j] * inverse_scale[i] : g2[i][j];
    std::vector<double> values(size_t(winograd_points(tile)) * layer.n() * layer.in);
    for (int out = 0; out < layer.n(); ++out) {
        for (int in = 0; in < layer.in; ++in) {
            double left[6][3]{};
            for (int y = 0; y < extent; ++y)
                for (int x = 0; x < 3; ++x)
                    for (int k = 0; k < 3; ++k)
                        left[y][x] += g[y][k] * float(source[out * layer.k() + (k * 3 + x) * layer.in + in]);
            for (int y = 0; y < extent; ++y)
                for (int x = 0; x < extent; ++x) {
                    double value = 0;
                    for (int k = 0; k < 3; ++k) value += left[y][k] * g[x][k];
                    values[((extent * y + x) * layer.n() + out) * layer.in + in] = value;
                }
        }
    }
    store(values);
}

template<class Half>
void store_winograd_weights(const Conv& layer, const Half* source, int tile, uint8_t* target,
                            uint8_t* quantized = nullptr, uint8_t* scales = nullptr) {
    transform_winograd_weights(layer, source, tile, [&](const std::vector<double>& values) {
        for (size_t i = 0; i < values.size(); ++i) {
            const auto value = Half(float(values[i]));
            std::memcpy(target + i * sizeof(Half), &value, sizeof(value));
        }
        if (!quantized) return;
        for (size_t row = 0; row < values.size() / layer.in; ++row) {
            const size_t start = row * layer.in;
            double max_abs = 0;
            for (int i = 0; i < layer.in; ++i) max_abs = std::max(max_abs, std::abs(values[start + i]));
            const double scale = max_abs > 0 ? max_abs / 127 : 1;
            const float scale32 = float(scale);
            std::memcpy(scales + row * sizeof(float), &scale32, sizeof(scale32));
            for (int i = 0; i < layer.in; ++i)
                quantized[start + i] = uint8_t(int8_t(std::clamp(std::round(values[start + i] / scale), -127.0, 127.0)));
        }
    });
}

inline size_t layout_winograd_weights(Plan& plan, bool f4, bool int8) {
    size_t bytes = 0;
    for (auto& layer : plan.layers) {
        if (layer.kernel != 3 || layer.in % 8 || layer.n() < 16) continue;
        for (int tile = 2; tile <= (f4 ? 4 : 2); tile += 2) {
            layer.winograd_weight[tile == 4] = bytes;
            const size_t rows = size_t(winograd_points(tile)) * layer.n();
            bytes += rows * layer.in * 2;
            const bool quant_layer = plan.cfg.span || (layer.in == plan.cfg.channels && layer.out == plan.cfg.growth);
            if (int8 && quant_layer && layer.in % 16 == 0 && layer.n() % 16 == 0) {
                layer.winograd_quant_weight[tile == 4] = bytes;
                bytes += rows * layer.in;
                layer.winograd_quant_scale[tile == 4] = bytes;
                bytes += rows * sizeof(float);
            }
        }
    }
    return bytes;
}

} // namespace super_res
