// SPDX-License-Identifier: MIT
// Block schedule of the cache-blocked RRDBNet.
#pragma once

#include "engines/tf_super_res_winograd.h"

namespace super_res {

// These match the parameter structs in tf_super_res.cu.
struct RrdbBlock {
    int w, h;
    int tx, ty, iw, ih;
    int left, top, right, bottom;
    int plane, rows, tiles;
    int offset;

    int inner() const { return iw * ih; }
    int all() const { return (iw + left + right) * (ih + top + bottom); }
};

struct FirstParams { int w, h, inputs, stride, k; };
struct WeightParams { int n, inputs, k, tile; };

struct TailConv {
    int w, h, up;
    int x, y, tw;
    int start, tiles, rows;
    int sx, sy, sw;
    int dx, dy, dw;
};

struct TailRgb {
    int w, h;
    int x, y, rw, rh;
    int sx, sy, sw;
    int ox, oy;
    int cx, cy, cw, ch;
    int ow, k, dtype;
};

// Pixels [x0, x1) x [y0, y1) of one feature image.
struct Region {
    int x0, y0, x1, y1;

    int width() const { return x1 - x0; }
    int height() const { return y1 - y0; }
    int area() const { return width() * height(); }

    // Add the border that a 3x3 convolution reads, in whole 2x2 tiles.
    Region grow(int border, int w, int h) const {
        auto low = [&](int v) { return std::max(0, (v - border) & ~1); };
        auto high = [&](int v, int limit) { return std::min(limit, (v + border + 1) & ~1); };
        return {low(x0), low(y0), high(x1, w), high(y1, h)};
    }
    Region half() const { return {x0 / 2, y0 / 2, (x1 + 1) / 2, (y1 + 1) / 2}; }
};

// With 32x32 tiles, the transformed features (30 MB), products and growth
// channels of a dense block stay within the 48 MB L2 of AD104.
constexpr int rrdb_block_tiles = 32;
constexpr int rrdb_tail_pixels = 64;
constexpr int rrdb_tail_tiles = 4096;

// Products round their rows up to this step, so new image sizes mostly reuse
// known cuBLASLt plans. The extra rows are computed and ignored.
constexpr int rrdb_row_step = 128;
inline int rrdb_rows(int tiles) { return (tiles + rrdb_row_step - 1) / rrdb_row_step * rrdb_row_step; }

// Memory per source pixel that grows with the image: four residual states.
constexpr size_t rrdb_state_bytes = 64 * 2 * 2;

struct RrdbSchedule {
    int w, h;
    int all = 0, inner = 0;       // rows of the products with and without the border
    std::vector<RrdbBlock> body;
    std::vector<Region> tail;     // image pixels

    static int parts(int size, int limit) { return (size + limit - 1) / limit; }

    // The tail only covers the part of the image that the result needs.
    RrdbSchedule(int w, int h, Region crop) : w(w), h(h) {
        const int tw = (w + 3) / 4, th = (h + 3) / 4;
        const int nx = parts(tw, rrdb_block_tiles), ny = parts(th, rrdb_block_tiles);
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const int x0 = tw * i / nx, x1 = tw * (i + 1) / nx, y0 = th * j / ny, y1 = th * (j + 1) / ny;
                RrdbBlock b{w, h, x0, y0, x1 - x0, y1 - y0, i > 0, j > 0, i + 1 < nx, j + 1 < ny, 0, 0, 0, 0};
                all = std::max(all, rrdb_rows(b.all()));
                inner = std::max(inner, rrdb_rows(b.inner()));
                body.push_back(b);
            }
        for (auto& b : body) b.plane = all;
        const int cw = crop.width(), ch = crop.height();
        const int mx = parts(cw, rrdb_tail_pixels), my = parts(ch, rrdb_tail_pixels);
        for (int j = 0; j < my; ++j)
            for (int i = 0; i < mx; ++i)
                tail.push_back({crop.x0 + cw * i / mx, crop.y0 + ch * j / my,
                                crop.x0 + cw * (i + 1) / mx, crop.y0 + ch * (j + 1) / my});
    }
};

// Feature images of the tail for one part of the source image. Level 0 is the
// source, every upsampling doubles the size.
struct TailRegions {
    std::vector<Region> up;  // output of each upsampling convolution
    Region hr, rgb;

    TailRegions(const Region& part, int w, int h, int levels) {
        const int scale = 1 << levels;
        rgb = {part.x0 * scale, part.y0 * scale, part.x1 * scale, part.y1 * scale};
        hr = rgb.grow(1, w * scale, h * scale);
        up.resize(levels);
        up.back() = hr.grow(1, w * scale, h * scale);
        // A later pass repeats each pixel of the one before it 2x2.
        for (int i = levels - 1; i > 0; --i)
            up[i - 1] = up[i].grow(1, w << (i + 1), h << (i + 1)).half().grow(0, w << i, h << i);
    }
};

struct RrdbScratch {
    size_t state, growth, features, products, up[2], hr;

    RrdbScratch(const RrdbSchedule& s, int levels) : up{}, hr(0) {
        state = size_t(s.w) * s.h * rrdb_state_bytes;
        growth = 0;
        for (const auto& b : s.body) growth = std::max(growth, size_t(b.all()) * 16 * 128 * 2);
        features = std::max(size_t(36) * s.all * 192, size_t(16) * rrdb_tail_tiles * 64) * 2;
        products = std::max({size_t(36) * s.all * 32, size_t(36) * s.inner * 64,
                             size_t(16) * rrdb_tail_tiles * 64}) * 4;
        for (const auto& part : s.tail) {
            const TailRegions r(part, s.w, s.h, levels);
            for (int i = 0; i < levels; ++i) up[i] = std::max(up[i], size_t(r.up[i].area()) * 64 * 2);
            hr = std::max(hr, size_t(r.hr.area()) * 64 * 2);
        }
    }
};

} // namespace super_res
