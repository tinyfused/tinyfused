// SPDX-License-Identifier: MIT
// 8-bit RGB photos to normalized pixels on the threads of the host, with the bits of Pillow and PyTorch (see tf_photo_axis.h).
//
// The two passes go over whole rows. A pixel of the photo is four bytes, so one vector holds four of them, and the pass along the
// rows takes four taps at a time. The normalized values come from a table with one entry for every byte.
#pragma once
#include <arm_neon.h>
#include <dispatch/dispatch.h>

#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>

#include "../common/tf_photo_axis.h"

namespace tfphoto {

struct Sum {  // of 16 bytes times weights
    int32x4_t a, b, c, d;
    explicit Sum(int half) : a(vdupq_n_s32(half)), b(a), c(a), d(a) {}
    void add(uint8x16_t v, int32_t w) {
        const uint16x8_t lo = vmovl_u8(vget_low_u8(v)), hi = vmovl_high_u8(v);
        a = vmlaq_n_s32(a, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo))), w);
        b = vmlaq_n_s32(b, vreinterpretq_s32_u32(vmovl_high_u16(lo)), w);
        c = vmlaq_n_s32(c, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi))), w);
        d = vmlaq_n_s32(d, vreinterpretq_s32_u32(vmovl_high_u16(hi)), w);
    }
    uint8x16_t bytes(int32x4_t down) const {
        const uint16x8_t lo = vcombine_u16(vqmovun_s32(vshlq_s32(a, down)), vqmovun_s32(vshlq_s32(b, down)));
        const uint16x8_t hi = vcombine_u16(vqmovun_s32(vshlq_s32(c, down)), vqmovun_s32(vshlq_s32(d, down)));
        return vcombine_u8(vqmovn_u16(lo), vqmovn_u16(hi));
    }
};

// Pixels first ... first + n - 1 of a row as four bytes each.
inline const uint8_t* four_bytes(const uint8_t* row, int pixel_bytes, int first, int n, uint8_t* room) {
    if (pixel_bytes == 4) return row + 4 * (size_t)first;
    const uint8_t* s = row + 3 * (size_t)first;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const uint8x16x3_t v = vld3q_u8(s + 3 * i);
        vst4q_u8(room + 4 * i, (uint8x16x4_t{{v.val[0], v.val[1], v.val[2], vdupq_n_u8(0)}}));
    }
    for (; i < n; ++i) {
        std::memcpy(room + 4 * i, s + 3 * i, 3);
        room[4 * i + 3] = 0;
    }
    return room;
}

// A row of four-byte pixels, of which `from` is the first one here, to one of another width.
inline void across(uint8_t* out, const uint8_t* row, int from, const Axis& x, int n) {
    const int32x4_t down = vdupq_n_s32(-x.bits), half = vdupq_n_s32(1 << (x.bits - 1));
    for (int i = 0; i < n; ++i) {
        const int* w = &x.taps[(size_t)i * x.width];
        const uint8_t* s = row + 4 * (size_t)(x.first[i] - from);
        const int count = x.count[i];
        int32x4_t sum = half;
        int k = 0;
        for (; k + 4 <= count; k += 4) {
            const uint8x16_t v = vld1q_u8(s + 4 * k);
            const uint16x8_t lo = vmovl_u8(vget_low_u8(v)), hi = vmovl_high_u8(v);
            const int32x4_t t = vld1q_s32(w + k);
            sum = vmlaq_laneq_s32(sum, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo))), t, 0);
            sum = vmlaq_laneq_s32(sum, vreinterpretq_s32_u32(vmovl_high_u16(lo)), t, 1);
            sum = vmlaq_laneq_s32(sum, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi))), t, 2);
            sum = vmlaq_laneq_s32(sum, vreinterpretq_s32_u32(vmovl_high_u16(hi)), t, 3);
        }
        for (; k < count; ++k) {
            uint32_t four;
            std::memcpy(&four, s + 4 * k, 4);
            const uint8x8_t v = vreinterpret_u8_u32(vdup_n_u32(four));
            sum = vmlaq_n_s32(sum, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(v)))), w[k]);
        }
        const uint16x4_t wide = vqmovun_s32(vshlq_s32(sum, down));
        vst1_lane_u32(reinterpret_cast<uint32_t*>(out + 4 * (size_t)i), vreinterpret_u32_u8(vqmovn_u16(vcombine_u16(wide, wide))), 0);
    }
}

// One row out of several, `step` bytes apart.
inline void along(uint8_t* out, const uint8_t* rows, size_t step, const int* w, int count, int bits, int bytes) {
    const int32x4_t down = vdupq_n_s32(-bits);
    const int half = 1 << (bits - 1);
    int i = 0;
    for (; i + 16 <= bytes; i += 16) {
        Sum sum(half);
        for (int k = 0; k < count; ++k) sum.add(vld1q_u8(rows + k * step + i), w[k]);
        vst1q_u8(out + i, sum.bytes(down));
    }
    for (; i < bytes; ++i) {
        int sum = half;
        for (int k = 0; k < count; ++k) sum += w[k] * rows[k * step + i];
        out[i] = (uint8_t)std::clamp(sum >> bits, 0, 255);
    }
}

template <class T> inline void paint(T* out, size_t area, const uint8_t* row, int n, const T* table) {
    T *r = out, *g = out + area, *b = out + 2 * area;
    for (int i = 0; i < n; ++i, row += 4) {
        r[i] = table[row[0]];
        g[i] = table[256 + row[1]];
        b[i] = table[512 + row[2]];
    }
}

class HostPhotos {
    struct Job {
        const Call* call;
        std::shared_ptr<const Axis> x, y;
        int x0 = 0, y0 = 0, cols = 0, rows = 0;  // the part of the photo that is read
        std::unique_ptr<uint8_t[]> mid;          // what the first pass writes: rows of `mid_w` four-byte pixels
        int mid_w = 0, mid_h = 0;
        __fp16 half[768];                        // the table in FP16
        float wide[768];                         // and in FP32
    };
    static constexpr int ROWS = 32;    // the work of a thread

    std::mutex lock_;
    std::map<std::tuple<int, int, int, int, int, int>, std::shared_ptr<const Axis>> axes_;

    std::shared_ptr<const Axis> axis(int in, int out, int from, int keep, int filter, int bits) {
        const auto key = std::make_tuple(in, out, from, keep, filter, bits);
        std::lock_guard<std::mutex> guard(lock_);
        const auto at = axes_.find(key);
        if (at != axes_.end()) return at->second;
        if (axes_.size() >= 256) axes_.clear();
        return axes_.emplace(key, std::make_shared<const Axis>(make_axis(in, out, from, keep, filter, bits))).first->second;
    }

    // What run() returns, and no work yet.
    int plan(const Call& c, Job& j, std::string& err) {
        if (!c.pixels || !c.table || !c.out || (c.pixel_bytes != 3 && c.pixel_bytes != 4) || (c.filter != BILINEAR && c.filter != BICUBIC) || (c.bits != 0 && c.bits != 22) ||
            std::min({c.width, c.height, c.new_w, c.new_h, c.out_w, c.out_h}) <= 0 || std::max({c.width, c.height, c.new_w, c.new_h}) > (1 << 16) ||
            c.left < 0 || c.top < 0 || c.left + c.out_w > c.new_w || c.top + c.out_h > c.new_h || c.stride < (int64_t)c.width * c.pixel_bytes || c.out_f16 < 0 || c.out_f16 > 2) {
            err = "invalid photo";
            return -1;
        }
        j.call = &c;
        j.x = axis(c.width, c.new_w, c.left, c.out_w, c.filter, c.bits);
        j.y = axis(c.height, c.new_h, c.top, c.out_h, c.filter, c.bits);
        if (!j.x->sure || !j.y->sure) return 1;
        const auto range = [](const Axis& a, int& from, int& size) {
            int lo = a.first[0], hi = 0;
            for (size_t i = 0; i < a.first.size(); ++i) { lo = std::min(lo, a.first[i]); hi = std::max(hi, a.first[i] + a.count[i]); }
            from = lo;
            size = hi - lo;
        };
        range(*j.x, j.x0, j.cols);
        range(*j.y, j.y0, j.rows);
        j.mid_w = c.turned ? j.cols : c.out_w;
        j.mid_h = c.turned ? c.out_h : j.rows;
        const float* table = reinterpret_cast<const float*>(c.table);
        for (int i = 0; i < 768; ++i) {
            j.half[i] = (__fp16)table[i];
            j.wide[i] = c.out_f16 ? (float)j.half[i] : table[i];
        }
        return 0;
    }

    static void first(const Job& j, int from, int to) {
        const Call& c = *j.call;
        const uint8_t* photo = reinterpret_cast<const uint8_t*>(c.pixels);
        const size_t wide = (size_t)j.mid_w * 4;
        if (!c.turned) {
            std::unique_ptr<uint8_t[]> room(c.pixel_bytes == 4 ? nullptr : new uint8_t[(size_t)j.cols * 4]);
            for (int r = from; r < to; ++r)
                across(j.mid.get() + r * wide, four_bytes(photo + (size_t)(j.y0 + r) * c.stride, c.pixel_bytes, j.x0, j.cols, room.get()), j.x0, *j.x, c.out_w);
            return;
        }
        const Axis& y = *j.y;
        const size_t bytes = (size_t)j.cols * c.pixel_bytes;
        std::unique_ptr<uint8_t[]> room(c.pixel_bytes == 4 ? nullptr : new uint8_t[bytes]);
        for (int r = from; r < to; ++r) {
            uint8_t* to_row = j.mid.get() + r * wide;
            along(c.pixel_bytes == 4 ? to_row : room.get(), photo + (size_t)y.first[r] * c.stride + (size_t)j.x0 * c.pixel_bytes, c.stride, &y.taps[(size_t)r * y.width],
                  y.count[r], y.bits, (int)bytes);
            if (c.pixel_bytes == 3) four_bytes(room.get(), 3, 0, j.cols, to_row);
        }
    }

    static void second(const Job& j, int from, int to) {
        const Call& c = *j.call;
        const size_t wide = (size_t)j.mid_w * 4, area = (size_t)c.out_w * c.out_h;
        std::unique_ptr<uint8_t[]> room(new uint8_t[(size_t)c.out_w * 4]);
        const Axis &x = *j.x, &y = *j.y;
        for (int r = from; r < to; ++r) {
            if (c.turned) across(room.get(), j.mid.get() + r * wide, j.x0, x, c.out_w);
            else along(room.get(), j.mid.get() + (size_t)(y.first[r] - j.y0) * wide, wide, &y.taps[(size_t)r * y.width], y.count[r], y.bits, c.out_w * 4);
            const size_t at = (size_t)r * c.out_w;
            if (c.out_f16 == 1) paint(reinterpret_cast<__fp16*>(c.out) + at, area, room.get(), c.out_w, j.half);
            else paint(reinterpret_cast<float*>(c.out) + at, area, room.get(), c.out_w, j.wide);
        }
    }

    static void each(int rows, void (^work)(int, int)) {
        const int parts = (rows + ROWS - 1) / ROWS;
        if (parts < 2) { work(0, rows); return; }
        dispatch_apply(parts, DISPATCH_APPLY_AUTO, ^(size_t i) { work((int)i * ROWS, std::min(rows, ((int)i + 1) * ROWS)); });
    }

    static void one(Job& job) {
        Job* const j = &job;
        j->mid.reset(new uint8_t[(size_t)j->mid_w * j->mid_h * 4]);
        each(j->mid_h, ^(int from, int to) { first(*j, from, to); });
        each(j->call->out_h, ^(int from, int to) { second(*j, from, to); });
        j->mid.reset();
    }

public:
    // 0: written. 1: nothing was written, since a weight is not certain. -1: an error.
    int run(const Call* calls, int n, std::string& err) {
        if (n < 1) return 0;
        std::unique_ptr<Job[]> made(new Job[n]);
        Job* const jobs = made.get();
        for (int i = 0; i < n; ++i) {
            const int state = plan(calls[i], jobs[i], err);
            if (state) return state;
        }
        if (n == 1) one(jobs[0]);
        else dispatch_apply(n, DISPATCH_APPLY_AUTO, ^(size_t i) { one(jobs[i]); }); // which spreads its rows, for the threads without a photo
        return 0;
    }
};

}  // namespace tfphoto
