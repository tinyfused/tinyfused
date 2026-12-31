// SPDX-License-Identifier: MIT
// 8-bit RGB photos from host memory to normalized pixels on the card, with the bits of the host libraries.
//
// Pillow and the CPU path of PyTorch resize bytes with integers: the filter weights are rounded to `bits` fraction bits,
// each pass sums products, adds a half, shifts and clips to a byte. Pillow always takes 22 bits, PyTorch as many as keep the
// largest weight in 16 bits. The weights themselves come from the same few FP64 operations in both. The pass along the rows comes
// first, but newer versions of Pillow turn that round for images that lose much more height than width (`turned`).
//
// All photos of a call go together. A few threads bring their bytes into pinned memory, and the bus takes what is ready while they
// write the next piece. Two launches resize all of them.
#pragma once
#include "tf_crew.h"
#include "tf_cuda_core.h"
#include "tf_photo_axis.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>
#if defined(__x86_64__) && defined(__GNUC__)
#include <tmmintrin.h>
#elif defined(__x86_64__)
#include <emmintrin.h>
#endif

namespace tfphoto {

struct Scores {  // [classes, h, w] on the card, and what tells the class of every pixel
    uint64_t scores, turned, out, stream;  // turned: room for `wide` * h * w scores; out: 256 bytes that mark the classes found, then out_h * out_w classes
    int32_t classes, wide, h, w, out_h, out_w, f16, zero;
};
struct People {  // the people of one photo, each warped to out_h x out_w as SciPy does it: [people, 3, out_h, out_w] on the card
    uint64_t pixels, table, boxes, out, stream;  // boxes: host double[people][4], row = y * [0] + [1] and column = x * [2] + [3] in the photo
    int64_t stride;
    int32_t width, height, pixel_bytes, people, out_w, out_h, out_f16, zero;
};
struct Peaks {  // the largest value of every heatmap, and the blurred values around it that the key points are made of
    uint64_t maps, weights, out, stream;  // FP32 [count, h, w] on the card, host double[radius + 1] from the middle on, Peak[count] on the card
    int32_t count, h, w, radius;
};
struct Peak {  // must match tf_vit_photo_cuda.cuh and _pose.py
    float best;
    int32_t at;
    float around[7];  // at the peak and at +1, +row, +row + 1, -row - 1, -1, -row in the padded maps
    int32_t nan;      // the map holds something that is not a number
};
constexpr int PEAK_RADIUS = 16;
struct Masks {  // host memory: a mask of 0 and 255 for each label, one after the other
    uint64_t pixels, labels, out;  // uint8[size], uint8[count], uint8[count][size]
    int64_t size, count;
};
// RGBX to RGB. A quarter less to send over the bus. `past`: the bytes go past the caches, which are too small for all of them
// anyway. Then the memory is not read before it is written.
inline void pack_plain(uint8_t* d, const uint8_t* s, int n) {
    for (int i = 0; i < n; ++i, d += 3, s += 4) { d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; }
}
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("ssse3"))) inline void pack_ssse3(uint8_t* d, const uint8_t* s, int n, bool past) {
    const __m128i order = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    if (past) {
        for (; n > 0 && ((uintptr_t)d & 15); --n, d += 3, s += 4) pack_plain(d, s, 1);
        for (; n >= 16; n -= 16, d += 48, s += 64) {
            __m128i v[4];
            for (int k = 0; k < 4; ++k) v[k] = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)s + k), order);
            _mm_stream_si128((__m128i*)d, _mm_or_si128(v[0], _mm_slli_si128(v[1], 12)));
            _mm_stream_si128((__m128i*)d + 1, _mm_or_si128(_mm_srli_si128(v[1], 4), _mm_slli_si128(v[2], 8)));
            _mm_stream_si128((__m128i*)d + 2, _mm_or_si128(_mm_srli_si128(v[2], 8), _mm_slli_si128(v[3], 4)));
        }
    }
    for (; n >= 6; n -= 4, d += 12, s += 16)  // writes 16 bytes, of which the next step overwrites 4
        _mm_storeu_si128((__m128i*)d, _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)s), order));
    pack_plain(d, s, n);
}
inline void pack(uint8_t* d, const uint8_t* s, int n, bool past) {
    static const bool fast = __builtin_cpu_supports("ssse3");
    fast ? pack_ssse3(d, s, n, past) : pack_plain(d, s, n);
}
#else
inline void pack(uint8_t* d, const uint8_t* s, int n, bool) { pack_plain(d, s, n); }
#endif
inline void settle() {  // what went past the caches is in memory before anybody hears of it
#if defined(__x86_64__)
    _mm_sfence();
#endif
}

// Must match tf_vit_photo_cuda.cuh byte for byte
struct KernelAxis { const int *first, *count, *taps; int width, bits; };
struct Item {  // one photo. The first pass writes mid_h rows of mid_w pixels, the second out_h rows of out_w
    const uint8_t* src; uint8_t* mid; void* out; const float* table;
    KernelAxis a, b;
    int stride, mid_w, mid_h, out_w, out_h, turned, block_a, block_b;  // the number of its first block in each pass
};
struct ItemsParams { const Item* items; int count, f16; };
struct ScoresParams { const void* scores; void* turned; uint8_t *out, *seen; int classes, wide, h, w, out_h, out_w; };
struct PeopleParams {
    const uint8_t* src; const int* row_at; const double* boxes; void* out;
    int stride, first_row, first_col, w, h, people, out_w, out_h, f16, pad;
    float table[3][256];
};
struct PeaksParams { const float* maps; Peak* out; int count, h, w, radius; double weights[PEAK_RADIUS + 1]; };

// A place in the photo as SciPy computes it. The product is rounded before the sum, also where a processor could fuse them.
inline double place(double step, double shift, int i) {
    const volatile double product = (double)i * step;
    return shift + product;
}

class Photos {
    struct Slot { uint8_t *host = nullptr, *card = nullptr; size_t cap = 0; cudaEvent_t done = nullptr; bool busy = false; };
    static constexpr int SLOTS = 4;
    static constexpr size_t PIECE = 256 << 10;  // the card receives a piece while the host writes the next ones
    static constexpr size_t GROUP = 16u << 20;  // photos that share a slot, if they are not larger by themselves
    static constexpr size_t LARGEST = 256u << 20;
    static constexpr int THREADS = 3;  // together with the caller they write more than the bus takes
    static constexpr size_t WORTH = 512 << 10;  // waking a thread takes as long as copying some hundred kilobytes
    static constexpr size_t PAST = 4u << 20;  // from here on the bytes go past the caches

    struct Photo {  // what a call needs, before it has a place
        const Call* call;
        std::shared_ptr<const Axis> x, y;
        int x0, y0, cols, rows, mid_w, mid_h;
        size_t head, body, mid;
        void* out;
        int step() const { return std::max(1, (int)(PIECE / ((size_t)cols * 3))); }  // rows in a piece
    };
    struct Piece {
        const uint8_t* from;
        uint8_t* to;
        int64_t stride;
        int rows, cols, pixel_bytes;
        bool past;
        std::atomic<bool> done{false};
    };
    struct Part { const Masks* of; int64_t from, size; bool past; std::atomic<bool> done{false}; };
    Crew crew_;
    std::vector<Photo> photos_;
    std::unique_ptr<Piece[]> pieces_;
    int room_ = 0;  // for pieces
    cudaStream_t up_ = nullptr;
    cudaEvent_t arrived_ = nullptr;
    Slot slots_[SLOTS];
    int next_ = 0;
    CUfunction first_ = nullptr, second_ = nullptr, turn_[2] = {}, pick_[2] = {}, people_ = nullptr, peaks_ = nullptr;
    std::map<std::tuple<int, int, int, int, int, int>, std::shared_ptr<const Axis>> axes_;

    std::shared_ptr<const Axis> axis(int in, int out, int from, int keep, int filter, int bits) {
        const auto key = std::make_tuple(in, out, from, keep, filter, bits);
        auto at = axes_.find(key);
        if (at != axes_.end()) return at->second;
        if (axes_.size() >= 256) axes_.clear();
        return axes_.emplace(key, std::make_shared<const Axis>(make_axis(in, out, from, keep, filter, bits))).first->second;
    }

    static void release(Slot& s) {
        if (s.busy) cudaEventSynchronize(s.done);
        if (s.host) cudaFreeHost(s.host);
        if (s.card) cudaFree(s.card);
        s.host = s.card = nullptr;
        s.cap = 0;
        s.busy = false;
    }

    bool load(tfcuda::Context& ctx, std::string& err) {
        if (first_) return true;
        const std::string path = tfcuda::resolve_shader_path("tf_vit_photo_cuda.cuh", "vit"), src = path.empty() ? "" : tfcuda::read_text_file_str(path);
        CUmodule mod = src.empty() ? nullptr : tfcuda::compile_or_load_module(ctx, "tf_vit_photo_cuda", src, {}, false);
        if (!mod) { err = src.empty() ? "tf_vit_photo_cuda.cuh is missing" : ctx.last_error; return false; }
        const auto kernel = [&](const char* name) { return tfcuda::get_kernel(ctx, mod, name); };
        second_ = kernel("photo_second");
        turn_[0] = kernel("scores_turn_f32"); turn_[1] = kernel("scores_turn_f16");
        pick_[0] = kernel("scores_pick_f32"); pick_[1] = kernel("scores_pick_f16");
        people_ = kernel("photo_people"); peaks_ = kernel("pose_peaks");
        CUfunction first = kernel("photo_first");
        if (!first || !second_ || !turn_[0] || !turn_[1] || !pick_[0] || !pick_[1] || !people_ || !peaks_) { err = ctx.last_error; return false; }
        first_ = first;
        return true;
    }

    static void write(void* arg, int item) {
        Piece& p = static_cast<Piece*>(arg)[item];
        const uint8_t* from = p.from;
        uint8_t* to = p.to;
        for (int r = 0; r < p.rows; ++r, from += p.stride, to += (size_t)p.cols * 3) {
            if (p.pixel_bytes == 3) memcpy(to, from, (size_t)p.cols * 3);
            else pack(to, from, p.cols, p.past);
        }
        if (p.past) settle();
        p.done.store(true, std::memory_order_release);
    }

    static void mark(void* arg, int item) {
        Part& p = static_cast<Part*>(arg)[item];
        const uint8_t* pixels = reinterpret_cast<const uint8_t*>(p.of->pixels) + p.from;
        for (int64_t k = 0; k < p.of->count; ++k) {
            const uint8_t label = reinterpret_cast<const uint8_t*>(p.of->labels)[k];
            uint8_t* to = reinterpret_cast<uint8_t*>(p.of->out) + k * p.of->size + p.from;
            int64_t i = 0;
#if defined(__x86_64__)
            const __m128i same = _mm_set1_epi8((char)label);
            if (p.past) {
                for (; i < p.size && ((uintptr_t)(to + i) & 15); ++i) to[i] = pixels[i] == label ? 255 : 0;
                for (; i + 16 <= p.size; i += 16)
                    _mm_stream_si128((__m128i*)(to + i), _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i*)(pixels + i)), same));
            }
            for (; i + 16 <= p.size; i += 16)
                _mm_storeu_si128((__m128i*)(to + i), _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i*)(pixels + i)), same));
#endif
            for (; i < p.size; ++i) to[i] = pixels[i] == label ? 255 : 0;
        }
        if (p.past) settle();
        p.done.store(true, std::memory_order_release);
    }

    // Wait until no work of the card reads this slot, and give it room for `bytes` on both sides.
    bool ready(Slot& s, size_t bytes, std::string& err) {
        if (!s.done && cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming) != cudaSuccess) { err = "cudaEventCreate failed"; return false; }
        if (s.busy && cudaEventSynchronize(s.done) != cudaSuccess) { err = "waiting for a photo failed"; return false; }
        s.busy = false;
        if (s.cap >= bytes) return true;
        release(s);
        const size_t cap = (bytes + (bytes >> 2) + 0xffff) & ~(size_t)0xffff;
        void *h = nullptr, *c = nullptr;
        if (cudaHostAlloc(&h, cap, cudaHostAllocDefault) != cudaSuccess || cudaMalloc(&c, cap) != cudaSuccess) {
            if (h) cudaFreeHost(h);
            cudaGetLastError();  // or the next call of the program finds this error and takes it for its own
            err = "no memory for a photo";
            return false;
        }
        s.host = (uint8_t*)h; s.card = (uint8_t*)c; s.cap = cap;
        return true;
    }

    // The next slot, ready.
    Slot* take(size_t bytes, std::string& err) {
        Slot& s = slots_[next_];
        next_ = (next_ + 1) % SLOTS;
        return ready(s, bytes, err) ? &s : nullptr;
    }

    static size_t even(size_t bytes) { return (bytes + 255) & ~(size_t)255; }

    // What run() returns, and no work yet.
    int plan(tfcuda::Context& ctx, const Call& c, Photo& p, std::string& err) {
        if (!c.pixels || !c.table || (c.pixel_bytes != 3 && c.pixel_bytes != 4) || (c.filter != BILINEAR && c.filter != BICUBIC) || (c.bits != 0 && c.bits != 22) ||
            std::min({c.width, c.height, c.new_w, c.new_h, c.out_w, c.out_h}) <= 0 || std::max({c.width, c.height, c.new_w, c.new_h}) > (1 << 16) ||
            c.left < 0 || c.top < 0 || c.left + c.out_w > c.new_w || c.top + c.out_h > c.new_h || c.stride < (int64_t)c.width * c.pixel_bytes) {
            err = "invalid photo";
            return -1;
        }
        tfcuda::DeviceSpan span;
        const size_t width = c.out_f16 ? 2 : 4;
        if (!tfcuda::make_device_span(c.out, (size_t)3 * c.out_w * c.out_h * width, width, c.stream, ctx.device_id, span, err)) return -1;
        p.call = &c;
        p.out = span.ptr;
        p.x = axis(c.width, c.new_w, c.left, c.out_w, c.filter, c.bits);
        p.y = axis(c.height, c.new_h, c.top, c.out_h, c.filter, c.bits);
        if (!p.x->sure || !p.y->sure) return 1;
        const auto range = [](const Axis& a, int& lo, int& hi) {
            lo = a.first[0]; hi = 0;
            for (size_t i = 0; i < a.first.size(); ++i) { lo = std::min(lo, a.first[i]); hi = std::max(hi, a.first[i] + a.count[i]); }
        };
        int x1, y1;
        range(*p.x, p.x0, x1);
        range(*p.y, p.y0, y1);
        p.cols = x1 - p.x0;
        p.rows = y1 - p.y0;
        p.mid_w = c.turned ? p.cols : c.out_w;
        p.mid_h = c.turned ? c.out_h : p.rows;
        p.head = even(sizeof(Item) + sizeof(float[3][256]) + (p.x->taps.size() + p.y->taps.size() + 2 * (p.x->first.size() + p.y->first.size())) * sizeof(int));
        p.body = even((size_t)p.rows * p.cols * 3);
        p.mid = even((size_t)p.mid_w * p.mid_h * 4);
        return p.head + p.body + p.mid > LARGEST ? 1 : 0;
    }

    // Everything for the photos of one slot. `apart`: the bytes take a stream of their own, so that they pass the kernels of other photos.
    bool group(Photo* photos, int n, bool apart, std::string& err) {
        size_t head = 0, body = 0, mid = 0;
        int pieces = 0;
        for (int i = 0; i < n; ++i) {
            Photo& p = photos[i];
            head += p.head; body += p.body; mid += p.mid;
            pieces += (p.rows + p.step() - 1) / p.step();
        }
        Slot* s = take(head + body + mid, err);
        if (!s) return false;
        if (pieces > room_) { pieces_.reset(new Piece[(size_t)pieces * 2]); room_ = pieces * 2; }
        const cudaStream_t stream = reinterpret_cast<cudaStream_t>(photos[0].call->stream);
        if (apart && !up_ && (cudaStreamCreateWithFlags(&up_, cudaStreamNonBlocking) != cudaSuccess ||
                              cudaEventCreateWithFlags(&arrived_, cudaEventDisableTiming) != cudaSuccess)) {
            err = "no stream for the photos";
            return false;
        }
        const cudaStream_t way = apart ? up_ : stream;

        // The pieces, and first of all the threads that write them.
        size_t body_at = head;
        int made = 0;
        for (int i = 0; i < n; ++i) {
            const Photo& p = photos[i];
            const Call& c = *p.call;
            const uint8_t* from = reinterpret_cast<const uint8_t*>(c.pixels) + (size_t)p.y0 * c.stride + (size_t)p.x0 * c.pixel_bytes;
            const size_t line = (size_t)p.cols * 3;
            const int step = p.step();
            for (int r = 0; r < p.rows; r += step, ++made) {
                Piece& q = pieces_[made];
                q.from = from + (size_t)r * c.stride; q.to = s->host + body_at + (size_t)r * line;
                q.stride = c.stride; q.rows = std::min(step, p.rows - r); q.cols = p.cols; q.pixel_bytes = c.pixel_bytes; q.past = body >= PAST;
                q.done.store(false, std::memory_order_relaxed);
            }
            body_at += p.body;
        }
        crew_.start(write, pieces_.get(), made, body >= WORTH ? std::min(Crew::spare(THREADS), made - 1) : 0);

        size_t items_at = 0, head_at = (size_t)n * sizeof(Item), mid_at = head + body;
        const void* table = nullptr;
        const float* table_at = nullptr;
        int block_a = 0, block_b = 0;
        body_at = head;
        for (int i = 0; i < n; ++i) {
            const Photo& p = photos[i];
            const Call& c = *p.call;
            const auto put = [&](const void* from, size_t bytes) {
                memcpy(s->host + head_at, from, bytes);
                const uint8_t* at = s->card + head_at;
                head_at += bytes;
                return at;
            };
            const auto ints = [&](const std::vector<int>& v, int less) {
                int* to = reinterpret_cast<int*>(s->host + head_at);
                const int* at = (const int*)put(v.data(), v.size() * sizeof(int));
                if (less) for (size_t k = 0; k < v.size(); ++k) to[k] -= less;
                return at;
            };
            if (table != reinterpret_cast<const void*>(c.table)) {
                table = reinterpret_cast<const void*>(c.table);
                table_at = (const float*)put(table, sizeof(float[3][256]));
            }
            const auto side = [&](const Axis& a, int from) {
                KernelAxis k{};
                k.first = ints(a.first, from); k.count = ints(a.count, 0); k.taps = ints(a.taps, 0); k.width = a.width; k.bits = a.bits;
                return k;
            };
            const KernelAxis x = side(*p.x, p.x0), y = side(*p.y, p.y0);
            Item item{s->card + body_at, s->card + mid_at, p.out, table_at, c.turned ? y : x, c.turned ? x : y,
                      p.cols * 3, p.mid_w, p.mid_h, c.out_w, c.out_h, c.turned, block_a, block_b};
            memcpy(s->host + items_at, &item, sizeof(item));
            items_at += sizeof(Item);
            body_at += p.body;
            mid_at += p.mid;
            block_a += (int)(((size_t)p.mid_w * p.mid_h + 255) / 256);
            block_b += (int)(((size_t)c.out_w * c.out_h + 255) / 256);
        }

        s->busy = true;  // whatever fails below, copies may be under way
        bool ok = true;
        size_t sent = 0;
        const auto send = [&](size_t to) {
            if (ok && to > sent) ok = cudaMemcpyAsync(s->card + sent, s->host + sent, to - sent, cudaMemcpyHostToDevice, way) == cudaSuccess;
            sent = std::max(sent, to);
        };
        // Taken in order and sent in order, whoever writes them.
        for (int next = 0, idle = 0; next < made;) {
            const bool worked = crew_.help();
            const int before = next;
            while (next < made && pieces_[next].done.load(std::memory_order_acquire)) ++next;
            if (next == made) send(head + body);
            else if (next > before) {
                const Piece& q = pieces_[next - 1];
                const size_t ready = (size_t)(q.to - s->host) + (size_t)q.rows * q.cols * 3;
                if (ready - sent >= PIECE) send(ready);
            }
            if (worked || next > before) idle = 0;
            else if (++idle < 4096) relax();  // the rest is being written this moment
            else std::this_thread::yield();
        }
        if (ok && apart) ok = cudaEventRecord(arrived_, way) == cudaSuccess && cudaStreamWaitEvent(stream, arrived_, 0) == cudaSuccess;
        ItemsParams p{(const Item*)s->card, n, photos[0].call->out_f16 ? 1 : 0};
        void* args[] = {&p};
        ok = ok && cuLaunchKernel(first_, (unsigned)block_a, 1, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr) == CUDA_SUCCESS &&
             cuLaunchKernel(second_, (unsigned)block_b, 1, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr) == CUDA_SUCCESS;
        if (!ok && apart) cudaStreamSynchronize(way);
        if (cudaEventRecord(s->done, stream) != cudaSuccess) { cudaStreamSynchronize(stream); s->busy = false; ok = false; }
        if (!ok) err = "a photo did not reach the card";
        return ok;
    }

    static void relax() {
#if defined(__x86_64__)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

public:
    void destroy() {
        crew_.stop();
        for (Slot& s : slots_) { release(s); if (s.done) cudaEventDestroy(s.done); s.done = nullptr; }
        if (up_) cudaStreamDestroy(up_);
        if (arrived_) cudaEventDestroy(arrived_);
        up_ = nullptr;
        arrived_ = nullptr;
    }

    // 0 where the work is on the stream, 1 where the bits are not certain and the caller keeps the original, -1 on an error.
    int run(tfcuda::Context& ctx, const Call* calls, int count, std::string& err) {
        photos_.resize((size_t)std::max(count, 0));
        for (int i = 0; i < count; ++i)
            if (const int rc = plan(ctx, calls[i], photos_[i], err)) return rc;
        if (count && !load(ctx, err)) return -1;
        for (int i = 0; i < count;) {
            size_t bytes = 0;
            int n = 0;
            for (; i + n < count; ++n) {
                const size_t more = photos_[i + n].head + photos_[i + n].body + photos_[i + n].mid;
                if (n && (bytes + more > GROUP || calls[i + n].stream != calls[i].stream || calls[i + n].out_f16 != calls[i].out_f16)) break;
                bytes += more;
            }
            if (!group(&photos_[i], n, count > 1, err)) return -1;
            i += n;
        }
        return 0;
    }

    // The masks of some images, in host memory.
    int masks(const Masks* calls, int count, std::string& err) {
        constexpr int64_t STEP = 32 << 10;  // pixels, which stay in the first cache while the labels go by
        int64_t parts = 0, bytes = 0;
        for (int i = 0; i < count; ++i) {
            const Masks& c = calls[i];
            if (c.size < 0 || c.count < 0 || c.count > 256 || c.size > ((int64_t)1 << 32) || (c.size && c.count && (!c.pixels || !c.labels || !c.out))) { err = "invalid masks"; return -1; }
            parts += (c.size + STEP - 1) / STEP;
            bytes += c.size * c.count;
        }
        const auto all = std::make_unique<Part[]>((size_t)parts);
        int made = 0;
        for (int i = 0; i < count; ++i)
            for (int64_t at = 0; at < calls[i].size; at += STEP, ++made) { all[made].of = &calls[i]; all[made].from = at; all[made].size = std::min(STEP, calls[i].size - at); all[made].past = bytes >= (int64_t)PAST; }
        crew_.start(mark, all.get(), made, bytes >= (int64_t)WORTH ? std::min(Crew::spare(THREADS), made - 1) : 0);
        while (crew_.help()) {}
        for (int i = 0; i < made; ++i) for (int idle = 0; !all[i].done.load(std::memory_order_acquire); ++idle) { if (idle < 4096) relax(); else std::this_thread::yield(); }
        return 0;
    }

    // 0 where the work is on the stream, -1 on an error.
    int classes(tfcuda::Context& ctx, const Scores& c, std::string& err) {
        if (c.classes < 1 || c.classes > 256 || c.wide != ((c.classes + 3) & ~3) || std::min({c.h, c.w, c.out_h, c.out_w}) < 1 ||
            std::max({c.h, c.w, c.out_h, c.out_w}) > (1 << 14)) {
            err = "invalid scores";
            return -1;
        }
        const size_t width = c.f16 ? 2 : 4, places = (size_t)c.h * c.w;
        tfcuda::DeviceSpan scores, turned, out;
        if (!tfcuda::make_device_span(c.scores, places * c.classes * width, width, c.stream, ctx.device_id, scores, err) ||
            !tfcuda::make_device_span(c.turned, places * c.wide * width, 4 * width, c.stream, ctx.device_id, turned, err) ||
            !tfcuda::make_device_span(c.out, 256 + (size_t)c.out_h * c.out_w, 4, c.stream, ctx.device_id, out, err) || !load(ctx, err)) return -1;
        const cudaStream_t stream = reinterpret_cast<cudaStream_t>(c.stream);
        uint8_t* seen = out.as<uint8_t>();
        ScoresParams p{scores.ptr, turned.ptr, seen + 256, seen, c.classes, c.wide, c.h, c.w, c.out_h, c.out_w};
        void* args[] = {&p};
        const bool ok = cudaMemsetAsync(seen, 0, 256, stream) == cudaSuccess &&
            cuLaunchKernel(turn_[c.f16 ? 1 : 0], (unsigned)((places + 63) / 64), (unsigned)((c.wide + 15) / 16), 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr) == CUDA_SUCCESS &&
            cuLaunchKernel(pick_[c.f16 ? 1 : 0], (unsigned)((c.out_w + 31) / 32), (unsigned)((c.out_h + 7) / 8), 1, 32, 8, 1, 0, (CUstream)stream, args, nullptr) == CUDA_SUCCESS;
        if (!ok) { err = "the classes of the pixels were not computed"; return -1; }
        return 0;
    }

    // What its people need of a photo, and where it lies in what is sent.
    struct Cut { tfcuda::DeviceSpan out; std::vector<int> row_at; int x0, x1, y0, y1; size_t boxes_at, head, total; };

    // Returns as people() does.
    static int cut(tfcuda::Context& ctx, const People& c, Cut& k, std::string& err) {
        if (!c.pixels || !c.table || !c.boxes || (c.pixel_bytes != 3 && c.pixel_bytes != 4) || std::min({c.width, c.height, c.out_w, c.out_h, c.people}) <= 0 ||
            std::max({c.width, c.height, c.out_w, c.out_h}) > (1 << 14) || c.stride < (int64_t)c.width * c.pixel_bytes) {
            err = "invalid people of a photo";
            return -1;
        }
        const int64_t places = (int64_t)c.people * c.out_w * c.out_h;
        if (places > INT32_MAX / 4) return 1;
        const size_t width = c.out_f16 ? 2 : 4;
        if (!tfcuda::make_device_span(c.out, (size_t)places * 3 * width, width, c.stream, ctx.device_id, k.out, err)) return -1;

        const double* boxes = reinterpret_cast<const double*>(c.boxes);
        k.row_at.assign((size_t)c.height, -1);  // where a row of the photo lies in what is sent
        k.x0 = c.width; k.x1 = 0; k.y0 = c.height; k.y1 = 0;
        for (int i = 0; i < c.people; ++i) {
            const double* b = boxes + 4 * i;
            for (int y = 0; y < c.out_h; ++y) {
                const double at = place(b[0], b[1], y);
                if (!(at >= 0 && at <= c.height - 1)) continue;
                const int row = (int)at, next = std::min(row + 1, c.height - 1);
                k.row_at[row] = k.row_at[next] = 0;
                k.y0 = std::min(k.y0, row); k.y1 = std::max(k.y1, next + 1);
            }
            for (int x = 0; x < c.out_w; ++x) {
                const double at = place(b[2], b[3], x);
                if (!(at >= 0 && at <= c.width - 1)) continue;
                k.x0 = std::min(k.x0, (int)at); k.x1 = std::max(k.x1, std::min((int)at + 2, c.width));
            }
        }
        if (k.x1 <= k.x0 || k.y1 <= k.y0) k.x0 = k.x1 = k.y0 = k.y1 = 0;  // nobody is in the photo
        int rows = 0;
        for (int y = k.y0; y < k.y1; ++y) if (k.row_at[y] == 0) k.row_at[y] = rows++;
        k.boxes_at = ((size_t)(k.y1 - k.y0) * sizeof(int) + 15) & ~(size_t)15;
        k.head = (k.boxes_at + (size_t)c.people * 4 * sizeof(double) + 255) & ~(size_t)255;
        k.total = k.head + (size_t)rows * (k.x1 - k.x0) * 3;
        return k.total > LARGEST ? 1 : 0;
    }

    // A photo goes to the card once for all its people, and only the rows and columns that they read. The room for all
    // photos is there before the work of the first one starts.
    // 0 where the work is on the stream, 1 where a photo is too large and the caller keeps the original, -1 on an error.
    int people(tfcuda::Context& ctx, const People* calls, int count, std::string& err) {
        std::vector<Cut> cuts((size_t)std::max(count, 0));
        size_t room[SLOTS] = {};
        for (int i = 0; i < count; ++i) {
            if (const int rc = cut(ctx, calls[i], cuts[i], err)) return rc;
            size_t& most = room[(next_ + i) % SLOTS];
            most = std::max(most, cuts[i].total);
        }
        if (count && !load(ctx, err)) return -1;
        for (int i = 0; i < SLOTS; ++i)
            if (room[i] && !ready(slots_[i], room[i], err)) return -1;
        for (int i = 0; i < count; ++i)
            if (!warp(calls[i], cuts[i], err)) return -1;
        return 0;
    }

    bool warp(const People& c, const Cut& k, std::string& err) {
        const std::vector<int>& row_at = k.row_at;
        const int x0 = k.x0, y0 = k.y0, y1 = k.y1, cols = k.x1 - k.x0;
        const size_t boxes_at = k.boxes_at, head = k.head, total = k.total;
        const int64_t places = (int64_t)c.people * c.out_w * c.out_h;
        Slot* s = take(total, err);
        if (!s) return false;
        if (y1 > y0) memcpy(s->host, row_at.data() + y0, (size_t)(y1 - y0) * sizeof(int));
        memcpy(s->host + boxes_at, reinterpret_cast<const void*>(c.boxes), (size_t)c.people * 4 * sizeof(double));

        const cudaStream_t stream = reinterpret_cast<cudaStream_t>(c.stream);
        s->busy = true;  // whatever fails below, copies may be under way
        size_t sent = 0;
        bool ok = true;
        const auto send = [&](size_t ready) {
            ok = ok && cudaMemcpyAsync(s->card + sent, s->host + sent, ready - sent, cudaMemcpyHostToDevice, stream) == cudaSuccess;
            sent = ready;
        };
        uint8_t* to = s->host + head;
        for (int y = y0; y < y1 && ok; ++y) {
            if (row_at[y] < 0) continue;
            const uint8_t* from = reinterpret_cast<const uint8_t*>(c.pixels) + (size_t)y * c.stride + (size_t)x0 * c.pixel_bytes;
            if (c.pixel_bytes == 3) memcpy(to, from, (size_t)cols * 3);
            else pack(to, from, cols, false);
            to += (size_t)cols * 3;
            if ((size_t)(to - s->host) - sent >= PIECE) send(to - s->host);
        }
        if (sent < total) send(total);
        if (ok) {
            PeopleParams p{s->card + head, (const int*)s->card, (const double*)(s->card + boxes_at), k.out.ptr, cols * 3, y0, x0, c.width, c.height,
                           c.people, c.out_w, c.out_h, c.out_f16 ? 1 : 0, 0, {}};
            memcpy(p.table, reinterpret_cast<const void*>(c.table), sizeof(p.table));
            void* args[] = {&p};
            ok = cuLaunchKernel(people_, (unsigned)((places + 255) / 256), 1, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr) == CUDA_SUCCESS;
        }
        if (cudaEventRecord(s->done, stream) != cudaSuccess) { cudaStreamSynchronize(stream); s->busy = false; ok = false; }
        if (!ok) err = "the people of a photo did not reach the card";
        return ok;
    }

    // 0 where the work is on the stream, -1 on an error.
    int peaks(tfcuda::Context& ctx, const Peaks& c, std::string& err) {
        if (!c.weights || std::min({c.count, c.h, c.w}) < 1 || std::max(c.h, c.w) > (1 << 14) || c.radius < 0 || c.radius > PEAK_RADIUS) {
            err = "invalid heatmaps";
            return -1;
        }
        tfcuda::DeviceSpan maps, out;
        if (!tfcuda::make_device_span(c.maps, (size_t)c.count * c.h * c.w * sizeof(float), sizeof(float), c.stream, ctx.device_id, maps, err) ||
            !tfcuda::make_device_span(c.out, (size_t)c.count * sizeof(Peak), sizeof(float), c.stream, ctx.device_id, out, err) || !load(ctx, err)) return -1;
        PeaksParams p{maps.as<float>(), out.as<Peak>(), c.count, c.h, c.w, c.radius, {}};
        memcpy(p.weights, reinterpret_cast<const void*>(c.weights), ((size_t)c.radius + 1) * sizeof(double));
        void* args[] = {&p};
        if (cuLaunchKernel(peaks_, (unsigned)c.count, 1, 1, 256, 1, 1, 0, reinterpret_cast<CUstream>(c.stream), args, nullptr) != CUDA_SUCCESS) {
            err = "the peaks of the heatmaps were not computed";
            return -1;
        }
        return 0;
    }
};

}  // namespace tfphoto
