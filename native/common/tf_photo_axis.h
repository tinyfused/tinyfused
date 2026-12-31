// SPDX-License-Identifier: MIT
// The integers with which Pillow and the CPU path of PyTorch resize 8-bit images.
//
// Both round the filter weights to `bits` fraction bits. Each pass sums products, adds a half, shifts and clips to a byte.
// Pillow always takes 22 bits, PyTorch as many as keep the largest weight in 16 bits. The weights themselves come from the
// same few FP64 operations in both. The pass along the rows comes first, but newer versions of Pillow turn that round for
// images that lose much more height than width (`turned`).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace tfphoto {

struct Call {
    uint64_t pixels, table, out, stream;  // host bytes, host float[3][256], the pixels [3][out_h][out_w], and on a card the stream of the caller
    int64_t stride;                       // bytes from one row to the next
    int32_t width, height, pixel_bytes, new_w, new_h, left, top, out_w, out_h, filter, bits, turned;
    int32_t out_f16;                      // 0: FP32, 1: FP16, 2: FP32 with the numbers that FP16 has (only on the host)
};
enum { BILINEAR = 2, BICUBIC = 3 };  // the numbers Pillow has for them

struct Axis {  // for the outputs that the crop keeps
    std::vector<int> first, count, taps;
    int width = 1, bits = 0;
    bool sure = true;  // no weight lies so close to a rounding border that another compiler could round it the other way
};

inline double weight(int filter, double x) {
    x = std::fabs(x);
    if (filter == BILINEAR) return x < 1.0 ? 1.0 - x : 0.0;
    constexpr double a = -0.5;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

// `bits` 0 asks for the rule of PyTorch.
inline Axis make_axis(int in, int out, int from, int keep, int filter, int bits) {
    Axis a;
    const bool torch_rule = bits == 0;
    if (in == out) {  // both libraries leave the pass out
        a.bits = 1;
        for (int i = 0; i < keep; ++i) { a.first.push_back(from + i); a.count.push_back(1); a.taps.push_back(2); }
        return a;
    }
    const double scale = (double)in / out, wide = std::max(scale, 1.0), support = (filter == BICUBIC ? 2.0 : 1.0) * wide, inv = 1.0 / wide;
    a.width = (int)std::ceil(support) * 2 + 1;
    std::vector<double> w((size_t)out * a.width, 0.0);
    std::vector<int> first(out), count(out);
    double largest = 0.0;
    for (int i = 0; i < out; ++i) {
        const double center = (i + 0.5) * scale;
        const int lo = std::max((int)(center - support + 0.5), 0), hi = std::min((int)(center + support + 0.5), in);
        double* row = &w[(size_t)i * a.width];
        double total = 0.0;
        for (int k = 0; k < hi - lo; ++k) total += row[k] = weight(filter, (k + lo - center + 0.5) * inv);
        for (int k = 0; k < hi - lo; ++k) {
            if (total != 0.0) row[k] /= total;
            largest = std::max(largest, row[k]);
        }
        first[i] = lo;
        count[i] = hi - lo;
    }
    // PyTorch picks code for the processor at run time, and outside of plain x86-64, for which Pillow is built, compilers fuse
    // multiplications with additions. That moves a weight by less than 1e-8 of the last of 22 bits.
#if defined(__x86_64__) || defined(_M_X64)
    const double border = torch_rule ? 1e-7 : 0.0;
#else
    const double border = 1e-7;
#endif
    if (torch_rule) {
        for (bits = 0; bits < 22; ++bits) {
            const double next = 0.5 + largest * (1 << (bits + 1));
            if (std::fabs(next - 32768.0) < border) a.sure = false;
            if ((int)next >= 32768) break;
        }
    }
    a.bits = bits;
    a.taps.resize((size_t)keep * a.width);
    for (int i = 0; i < keep; ++i) {
        a.first.push_back(first[from + i]);
        a.count.push_back(count[from + i]);
        for (int k = 0; k < a.width; ++k) {
            const double v = w[(size_t)(from + i) * a.width + k] * (1 << bits), up = 0.5 + std::fabs(v), rest = up - std::floor(up);
            if (std::min(rest, 1.0 - rest) < border) a.sure = false;
            a.taps[(size_t)i * a.width + k] = v < 0 ? (int)(-0.5 + v) : (int)(0.5 + v);
        }
    }
    return a;
}

}  // namespace tfphoto
