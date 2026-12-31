// SPDX-License-Identifier: MIT
// The class of every pixel of a photo from the scores of a segmentation network, and a mask for each class that occurs.
//
// The scores are a small FP16 map [classes][h][w]. Transformers enlarges it to the size of the photo with bilinear weights, on the
// host with PyTorch, and takes the first of the largest scores of each pixel. The classes here are the same for every pixel, because
// weights, sums and roundings are those of PyTorch. It is fast because nearly all classes are out before anything is enlarged: a
// value between four places lies between the smallest and the largest of the four scores, so no class can win there whose largest
// score is below the smallest one of another class. In most places one class is left.
#pragma once
#include <arm_neon.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace tfseg {

struct Photo {
    const __fp16* scores;            // [classes][h][w]
    int64_t classes, h, w, out_h, out_w;
    uint8_t *seen, *map;             // written: [256], 1 for each class that occurs, and [out_h][out_w]
};

// Where the pixels of the enlarged map lie: between at[i] and the place after it, with the weights of PyTorch, which are FP16 too.
struct Axis {
    std::vector<int> at, from;       // from[k] ... from[k + 1] - 1 are the pixels that lie behind place k
    std::vector<float> first, second;
    Axis(int64_t in, int64_t out) : at(out), from(in + 1), first(out), second(out) {
        const float scale = (float)in / (float)out;
        for (int64_t i = 0; i < out; ++i) {
            const float x = std::max(((float)i + 0.5f) * scale - 0.5f, 0.0f);
            at[i] = (int)std::min<int64_t>((int64_t)std::floor(x), in - 1);
            second[i] = (float)(__fp16)std::min(x - (float)at[i], 1.0f);
            first[i] = (float)(__fp16)(1.0f - second[i]);
        }
        for (int64_t k = 0, i = 0; k <= in; ++k) {
            while (i < out && at[i] < k) ++i;
            from[k] = (int)i;
        }
    }
};

// One row of places: the classes that can win behind each of them.
struct Row {
    std::vector<__fp16> high, low, top, floor, limit;
    std::vector<uint8_t> list, only; // list[x][...], and for each pixel the first class of its list
    std::vector<int> count;
    std::vector<float> four;         // the four scores of each class of one place
    explicit Row(const Photo& p)
        : high(p.w + 9), low(p.w + 9), top(p.classes * (p.w + 8)), floor(p.w + 8), limit(p.w + 8), list(p.w * p.classes), only(p.out_w),
          count(p.w), four(p.classes * 4) {}

    // slack: more than all roundings can add.
    void find(const Photo& p, int64_t y, float slack) {
        const int64_t w = p.w, area = p.h * w, stride = w + 8;
        std::fill(count.begin(), count.end(), 0);
        std::fill(floor.begin(), floor.end(), (__fp16)-INFINITY);
        const int64_t below = y + 1 < p.h ? w : 0;
        for (int64_t c = 0; c < p.classes; ++c) {
            const __fp16 *a = p.scores + c * area + y * w, *b = a + below;
            int64_t x = 0;
            for (; x + 8 <= w; x += 8) {
                const float16x8_t u = vld1q_f16(a + x), v = vld1q_f16(b + x);
                vst1q_f16(&high[x], vmaxq_f16(u, v));
                vst1q_f16(&low[x], vminq_f16(u, v));
            }
            for (; x < w; ++x) {
                high[x] = std::max(a[x], b[x]);
                low[x] = std::min(a[x], b[x]);
            }
            for (int64_t k = w; k < w + 9; ++k) {
                high[k] = high[w - 1];
                low[k] = low[w - 1];
            }
            __fp16* t = &top[c * stride];
            for (x = 0; x < w; x += 8) {
                vst1q_f16(t + x, vmaxq_f16(vld1q_f16(&high[x]), vld1q_f16(&high[x + 1])));
                vst1q_f16(&floor[x], vmaxq_f16(vld1q_f16(&floor[x]), vminq_f16(vld1q_f16(&low[x]), vld1q_f16(&low[x + 1]))));
            }
        }
        for (int64_t x = 0; x < w; ++x) limit[x] = (__fp16)((float)floor[x] - std::fabs((float)floor[x]) * 0x1p-7f - slack);
        for (int64_t c = 0; c < p.classes; ++c) {
            const __fp16* t = &top[c * stride];
            for (int64_t x = 0; x < w; x += 8) {
                const uint16x8_t in = vcgeq_f16(vld1q_f16(t + x), vld1q_f16(&limit[x]));
                if (!vmaxvq_u16(in)) continue;
                uint16_t hit[8];
                vst1q_u16(hit, in);
                for (int64_t k = 0; k < 8 && x + k < w; ++k)
                    if (hit[k]) list[(x + k) * p.classes + count[x + k]++] = (uint8_t)c;
            }
        }
    }
};

inline float32x4_t as_half(float32x4_t x) { return vcvt_f32_f16(vcvt_f16_f32(x)); }

// The pixels behind place (y, x), rows Y0 ... Y1 - 1. In each the first of the largest scores wins.
inline void decide(const Photo& p, const Axis& ax, const Axis& ay, int64_t y, int64_t x, Row& row, int64_t Y0, int64_t Y1, uint8_t* seen) {
    const int n = row.count[x], X0 = ax.from[x], X1 = ax.from[x + 1];
    const uint8_t* list = &row.list[x * p.classes];
    const int64_t right = x + 1 < p.w ? 1 : 0, below = y + 1 < p.h ? p.w : 0;
    for (int k = 0; k < n; ++k) {
        const __fp16* s = p.scores + (list[k] * p.h + y) * p.w + x;
        float* f = &row.four[k * 4];
        f[0] = s[0]; f[1] = s[right]; f[2] = s[below]; f[3] = s[below + right];
    }
    for (int64_t Y = Y0; Y < Y1; ++Y) {
        const float32x4_t v0 = vdupq_n_f32(ay.first[Y]), v1 = vdupq_n_f32(ay.second[Y]);
        for (int X = X0; X < X1; X += 4) {
            const int left = std::min(4, X1 - X);
            float a[4] = {0, 0, 0, 0}, b[4] = {0, 0, 0, 0};
            std::copy_n(&ax.first[X], left, a);
            std::copy_n(&ax.second[X], left, b);
            const float32x4_t h0 = vld1q_f32(a), h1 = vld1q_f32(b);
            float32x4_t best = vdupq_n_f32(0.0f);
            uint32x4_t kind = vdupq_n_u32(0);
            for (int k = 0; k < n; ++k) {
                const float* f = &row.four[k * 4];
                const float32x4_t up = vfmaq_f32(vmulq_f32(vdupq_n_f32(f[0]), h0), vdupq_n_f32(f[1]), h1);
                const float32x4_t down = vfmaq_f32(vmulq_f32(vdupq_n_f32(f[2]), h0), vdupq_n_f32(f[3]), h1);
                const float32x4_t v = as_half(vfmaq_f32(vmulq_f32(down, v1), up, v0));  // PyTorch rounds in this order
                const uint32x4_t take = k ? vcgtq_f32(v, best) : vdupq_n_u32(~0u);
                best = vbslq_f32(take, v, best);
                kind = vbslq_u32(take, vdupq_n_u32(list[k]), kind);
            }
            uint32_t won[4];
            vst1q_u32(won, kind);
            uint8_t* to = p.map + Y * p.out_w + X;
            for (int i = 0; i < left; ++i) {
                to[i] = (uint8_t)won[i];
                seen[won[i]] = 1;
            }
        }
    }
}

// Rows y0 ... y1 - 1 of places.
inline void strip(const Photo& p, const Axis& ax, const Axis& ay, float slack, int64_t y0, int64_t y1, uint8_t* seen) {
    Row row(p);
    for (int64_t y = y0; y < y1; ++y) {
        const int64_t Y0 = ay.from[y], Y1 = ay.from[y + 1];
        if (Y0 == Y1) continue;
        row.find(p, y, slack);
        for (int64_t x = 0; x < p.w; ++x) {
            const int X0 = ax.from[x], X1 = ax.from[x + 1];
            if (X0 == X1) continue;
            const uint8_t c = row.list[x * p.classes];
            std::memset(&row.only[X0], c, X1 - X0);
            if (row.count[x] == 1) seen[c] = 1;
        }
        for (int64_t Y = Y0; Y < Y1; ++Y) std::memcpy(p.map + Y * p.out_w, row.only.data(), p.out_w);
        for (int64_t x = 0; x < p.w; ++x)
            if (row.count[x] > 1 && ax.from[x] < ax.from[x + 1]) decide(p, ax, ay, y, x, row, Y0, Y1, seen);
    }
}

// The largest magnitude of n scores, -1 where one of them is no finite number.
inline float largest(const __fp16* x, int64_t n) {
    float16x8_t top = vdupq_n_f16(0.0f);
    uint16x8_t whole = vdupq_n_u16(0xffff);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float16x8_t v = vabsq_f16(vld1q_f16(x + i));
        whole = vandq_u16(whole, vcleq_f16(v, vdupq_n_f16(65504.0f)));
        top = vmaxq_f16(top, v);
    }
    float most = vmaxvq_f16(top);
    bool finite = vminvq_u16(whole) != 0;
    for (; i < n; ++i) {
        const float v = std::fabs((float)x[i]);
        finite = finite && v <= 65504.0f;
        most = std::max(most, v);
    }
    return finite ? most : -1.0f;
}

constexpr int64_t kRows = 16;  // of places in a strip, which is the work of one thread

// false: not a job for these kernels, nothing is written then.
inline bool classes(const Photo& photo) {
    const Photo* p = &photo;
    const int64_t least = std::min({p->classes, p->h, p->w, p->out_h, p->out_w}), most = std::max({p->h, p->w, p->out_h, p->out_w});
    if (least < 1 || p->classes > 256 || most > (1 << 14)) return false;
    const float top = largest(p->scores, p->classes * p->h * p->w), slack = top * 0x1p-16f + 0x1p-14f;
    if (top < 0) return false;
    const Axis x(p->w, p->out_w), y(p->h, p->out_h);
    const Axis *ax = &x, *ay = &y;
    const int64_t strips = (p->h + kRows - 1) / kRows;
    std::vector<uint8_t> seen(strips * 256);
    uint8_t* marks = seen.data();
    dispatch_apply(strips, DISPATCH_APPLY_AUTO, ^(size_t i) {
        strip(*p, *ax, *ay, slack, i * kRows, std::min<int64_t>((i + 1) * kRows, p->h), marks + i * 256);
    });
    std::memset(p->seen, 0, 256);
    for (size_t i = 0; i < seen.size(); ++i) p->seen[i % 256] |= seen[i];
    return true;
}

// masks: [count][area], 255 where the map has the class labels[k] and 0 elsewhere.
inline void masks(const uint8_t* map, const uint8_t* labels, uint8_t* masks, int64_t area, int64_t count) {
    dispatch_apply(count, DISPATCH_APPLY_AUTO, ^(size_t k) {
        uint8_t* to = masks + k * area;
        int64_t at = 0;
        for (; at + 16 <= area; at += 16) vst1q_u8(to + at, vceqq_u8(vld1q_u8(map + at), vdupq_n_u8(labels[k])));
        for (; at < area; ++at) to[at] = map[at] == labels[k] ? 255 : 0;
    });
}

}  // namespace tfseg
