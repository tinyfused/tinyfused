// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace htdemucs {

constexpr const char* source_names[] = {"drums", "bass", "other", "vocals"};
constexpr int max_segment_samples = 524288;
constexpr int threads = 128;
constexpr int reduction_threads = 256;
constexpr int attention_queries = 4;
constexpr int stat_chunk = 4096;
constexpr int norm_chunk = 2048;
constexpr int outer_rows = 32;  // Tokens of one ht_outer_conv group.

struct Config {
    int sources, channels, growth, depth, n_fft, hop, stride, kernel_size;
    int context, context_enc, norm_starts, norm_groups, dconv_mode, dconv_depth, dconv_comp;
    int t_layers, t_heads, bottom_channels, hidden_channels, cross_first, freq_embedding;
    int segment_samples;

    template<class Read>
    static Config read(Read integer) {
        Config c{
            integer("sources", 4, 4), integer("channels", 1, 512), integer("growth", 1, 4),
            integer("depth", 1, 6), integer("n_fft", 16, 4096), integer("hop", 4, 1024),
            integer("stride", 2, 8), integer("kernel_size", 4, 32),
            integer("context", 0, 3), integer("context_enc", 0, 3),
            integer("norm_starts", 0, 6), integer("norm_groups", 1, 32),
            integer("dconv_mode", 0, 3), integer("dconv_depth", 1, 4), integer("dconv_comp", 1, 32),
            integer("t_layers", 1, 16), integer("t_heads", 1, 64),
            integer("bottom_channels", 4, 1024), integer("hidden_channels", 4, 8192),
            integer("cross_first", 0, 1), integer("freq_embedding", 0, 1),
            integer("segment_samples", 0, max_segment_samples)
        };
        if ((c.n_fft & (c.n_fft - 1)) || c.hop * 4 != c.n_fft ||
            c.bottom_channels % 4 || c.bottom_channels % c.t_heads ||
            c.bottom_channels / c.t_heads > 128 ||
            c.kernel_size != c.stride + 2 * (c.kernel_size / 4))
            throw std::runtime_error("Invalid HTDemucs FFT, convolution or attention geometry");
        int bins = c.n_fft / 2, width = c.channels, time_stride = 1;
        for (int i = 0; i < c.depth; ++i) {
            time_stride *= c.stride;
            int decoded_width = i ? width / c.growth : 2 * c.sources;
            if (width > 1024 || (c.dconv_mode && width < c.dconv_comp) ||
                (i >= c.norm_starts && (width % c.norm_groups || decoded_width % c.norm_groups)))
                throw std::runtime_error("Invalid HTDemucs stage channels");
            if (bins <= c.kernel_size) {
                if (i + 1 != c.depth || time_stride != c.hop)
                    throw std::runtime_error("Unsupported HTDemucs branch merge geometry");
            } else if (bins % c.stride) {
                throw std::runtime_error("Frequency bins must be divisible by the stride");
            }
            bins /= c.stride;
            width *= c.growth;
        }
        return c;
    }
};

inline int ceil_div(int value, int divisor) { return 1 + (value - 1) / divisor; }

enum class Kernel {
    Tables, Stft, Stats, StatsEnd, Standardize, Unfold, Norm, Point, Transpose,
    Crop, Attention, Istft, Overlap, Gemm, NormPartials,
    OuterConv, OuterIn, OuterOut, OuterTranspose, Count
};
// Both backends load this prefix. Metal binds the kernels of the outer level separately.
inline constexpr std::array<const char*, size_t(Kernel::OuterConv)> kernel_names{
    "ht_tables", "ht_stft", "ht_stats", "ht_stats_end", "ht_standardize", "ht_unfold",
    "ht_norm", "ht_point", "ht_transpose", "ht_crop", "ht_attention", "ht_istft",
    "ht_overlap", "ht_gemm", "ht_norm_partials"
};

enum class DispatchPath { Portable, Metal4, Ampere };
// FloatOuter keeps the outer level in FP32: the standardized input, the first encoder level
// and the last decoder level. A quiet stem is a small difference of the large values there.
// Models that fail supports_float_decoder, such as those with a norm in the outer level,
// keep it in half precision.
enum class Precision { Mixed, FloatOuter, FloatActivations };
enum class NormOutput { Packed, Float };

// Channels with the ht_glu_statistics_* and ht_glu_residual_* kernels of the CUDA backend.
inline constexpr std::array<int, 4> glu_channels{48, 96, 192, 384};
// The place of a channel count in that list, or its length for any other count.
inline size_t glu_index(int channels) {
    return size_t(std::find(glu_channels.begin(), glu_channels.end(), channels) - glu_channels.begin());
}

inline bool supports_float_decoder(const Config& cfg, int length) {
    return length == cfg.segment_samples && length > 1 && cfg.channels == 48 &&
           cfg.n_fft == 4096 && cfg.kernel_size == 8 && cfg.stride == 4 &&
           cfg.depth == 4 && cfg.norm_starts > 0 && (cfg.dconv_mode & 2) &&
           cfg.dconv_depth == 2 && cfg.dconv_comp == 8;
}

struct Params {
    int m = 0, n = 0, k = 0;                    // Matrix size or operation geometry.
    int f = 0, t = 0, c = 0;                    // Frequency, time and channel lengths.
    int of = 0, ot = 0, sf = 0, st = 0;         // Output extents and strides.
    int kf = 0, kt = 0, pf = 0, pt = 0;         // Kernel extents and padding.
    int dilation = 1, mode = 0, fp32 = 0, base = 0;
};

enum Epilogue { Store, Gelu, Residual, PairedGlu, StoreFloat };
enum Point { Add = 1, Activate, Glu, Embed, PositionFreq, PositionTime };
enum Norm { Plain, NormGelu, NormGlu, NormResidual, NormSaveResidual };
enum Scope { Global, Frequency, Token };
enum UnfoldMode { ScalarPatch, DConvPatch, SpatialPatch, DConvProjection, DConvOutput,
                  GluStatistics, GluResidual, GluRewrite };

struct Ref {
    enum Location { Unused, Weights, Arena, Input, Output };
    Location location = Unused;
    size_t off = 0;
    int index = -1;

    Ref shifted(size_t bytes) const { return {location, off + bytes, index}; }
};

struct Tensor {
    Ref ref;
    int f, t, c;
    bool fp32 = false;
    int rows() const { return f * t; }
    size_t count() const { return size_t(rows()) * c; }
};

struct Dispatch {
    Kernel kernel;
    int groups, lanes;
    Params p;
    std::array<Ref, 8> args{};
};

// Bound the amount of work queued before yielding a 60 Hz frame period.
class Pacer {
public:
    bool interactive = false;
    static constexpr int64_t budget = 1'000'000'000;

    int groups(const Dispatch& op) const {
        if (!interactive) return op.groups;
        return int(std::min<int64_t>(op.groups, std::max<int64_t>(1, budget / group_cost(op))));
    }

    int rows(const Dispatch& op) const {
        if (!interactive) return op.p.m;
        int64_t count = budget / gemm_cost(op.p, 1);
        return int(std::min<int64_t>(op.p.m, std::max<int64_t>(32, count / 32 * 32)));
    }

    static int64_t gemm_cost(const Params& p, int rows) {
        return (p.mode == PairedGlu ? 4LL : 2LL) * rows * p.n * p.k;
    }

    template<class Flush>
    void queue(int64_t cost, Flush flush) {
        if (!interactive) return;
        if (pending && pending + cost > budget) {
            flush();
            auto now = Clock::now();
            std::this_thread::sleep_until(std::max(now, period_start + period));
            period_start = Clock::now();
            pending = 0;
        }
        pending += cost;
    }

    void reset(bool mode) {
        interactive = mode;
        pending = 0;
        period_start = Clock::now();
    }

    static int64_t dispatch_cost(const Dispatch& op, int groups) {
        return groups * group_cost(op);
    }

private:
    static int64_t group_cost(const Dispatch& op) {
        const Params& p = op.p;
        if (op.kernel == Kernel::Attention) return int64_t(p.n) * (p.c / p.k) * 16;
        if (op.kernel == Kernel::Stft || op.kernel == Kernel::Istft) return int64_t(p.m) * 32;
        if (op.kernel == Kernel::Unfold && p.mode >= DConvProjection) return dconv_cost(p);
        if (op.kernel == Kernel::OuterConv) return 2LL * outer_rows * p.n * p.c * p.kf * p.kt;
        return op.lanes * 64;
    }

    static int64_t dconv_cost(const Params& p) {
        if (p.mode > DConvOutput) return 4LL * p.of * p.c * p.k;
        return p.mode == DConvOutput ? 4LL * p.t * p.c * (p.c / 8)
                                     : 2LL * 32 * (3 * p.c) * (p.c / 8);
    }

    using Clock = std::chrono::steady_clock;
    static constexpr auto period = std::chrono::nanoseconds(16666667);
    Clock::time_point period_start{};
    int64_t pending = 0;
};

struct TensorSpec {
    size_t offset, bytes;
    std::vector<int> shape;
    std::string dtype;
};

using Manifest = std::unordered_map<std::string, TensorSpec>;

inline void validate_spans(const Manifest& tensors) {
    std::map<size_t, size_t> spans;
    for (const auto& item : tensors) {
        const auto& tensor = item.second;
        auto next = spans.lower_bound(tensor.offset);
        if ((next != spans.end() && tensor.offset + tensor.bytes > next->first) ||
            (next != spans.begin() && std::prev(next)->second > tensor.offset))
            throw std::runtime_error("Overlapping HTDemucs weight spans");
        spans.emplace_hint(next, tensor.offset, tensor.offset + tensor.bytes);
    }
}

class Graph {
    struct Lifetime {
        size_t bytes, off = 0;
        int first = -1, last = -1;
    };

public:
    Config cfg;
    int samples, frames;
    std::vector<Dispatch> operations;
    size_t arena_bytes = 0;

    Graph(Config c, int length, const Manifest& manifest,
          DispatchPath path = DispatchPath::Portable, Precision precision = Precision::Mixed) :
        cfg(c), samples(length), frames(ceil_div(length, c.hop)), tensors(manifest),
        metal4(path == DispatchPath::Metal4 && precision != Precision::FloatActivations),
        cuda(path == DispatchPath::Ampere && precision == Precision::Mixed),
        float_activations(precision == Precision::FloatActivations),
        cuda_float_dconv(path == DispatchPath::Ampere && float_activations),
        float_outer(precision == Precision::FloatOuter && path != DispatchPath::Ampere &&
                    supports_float_decoder(c, length)) {
        forward();
        place_buffers();
        if (bound.size() != tensors.size())
            throw std::runtime_error("Unexpected HTDemucs tensors in manifest");
    }

private:
    const Manifest& tensors;
    bool metal4, cuda, float_activations, cuda_float_dconv, float_outer;
    std::unordered_map<std::string, Ref> bound;
    std::vector<Lifetime> lifetimes;

    Ref allocate(size_t bytes) {
        if (bytes > size_t(INT32_MAX))
            throw std::runtime_error("HTDemucs scratch tensor exceeds GPU index range");
        int id = int(lifetimes.size());
        lifetimes.push_back({(bytes + 255) & ~size_t(255)});
        return {Ref::Arena, 0, id};
    }

    Tensor make(int f, int t, int c, bool fp32 = false) {
        return {allocate(size_t(f) * t * c * (fp32 || float_activations ? 4 : 2)), f, t, c, fp32};
    }

    Ref weight(const std::string& name, int nr, int nc = 0, bool half = false) {
        auto already = bound.find(name);
        if (already != bound.end()) return already->second;
        auto it = tensors.find(name);
        auto shape = nc ? std::vector<int>{nr, nc} : std::vector<int>{nr};
        size_t bytes = size_t(nr) * (nc ? nc : 1) * (half ? 2 : 4);
        if (it == tensors.end() || it->second.shape != shape ||
            it->second.bytes != bytes || it->second.dtype != (half ? "float16" : "float32"))
            throw std::runtime_error("Missing or invalid HTDemucs tensor " + name);
        Ref result{Ref::Weights, it->second.offset};
        bound.emplace(name, result);
        return result;
    }

    void group(Kernel kernel, int groups, int lanes, Params p, std::initializer_list<Ref> args) {
        int step = int(operations.size());
        Dispatch job{kernel, groups, lanes, p};
        std::copy(args.begin(), args.end(), job.args.begin());
        for (Ref ref : args) {
            if (ref.location != Ref::Arena) continue;
            auto& life = lifetimes[ref.index];
            if (life.first < 0) life.first = step;
            life.last = step;
        }
        operations.push_back(job);
    }

    void items(Kernel kernel, size_t count, Params p, std::initializer_list<Ref> args) {
        if (count > size_t(INT32_MAX))
            throw std::runtime_error("HTDemucs dispatch exceeds GPU index range");
        group(kernel, ceil_div(int(count), threads), threads, p, args);
    }

    void place_buffers() {
        std::vector<std::vector<int>> starts(operations.size()), ends(operations.size());
        for (int id = 0; id < int(lifetimes.size()); ++id) {
            const auto& life = lifetimes[id];
            if (life.first < 0) throw std::logic_error("Unused HTDemucs scratch tensor");
            starts[life.first].push_back(id);
            ends[life.last].push_back(id);
        }
        std::map<size_t, size_t> free;
        for (size_t step = 0; step < operations.size(); ++step) {
            for (int id : starts[step]) {
                auto& life = lifetimes[id];
                auto fit = std::find_if(free.begin(), free.end(),
                                        [&](const auto& region) { return region.second >= life.bytes; });
                if (fit == free.end()) {
                    life.off = arena_bytes;
                    arena_bytes += life.bytes;
                } else {
                    life.off = fit->first;
                    size_t tail = fit->second - life.bytes;
                    free.erase(fit);
                    if (tail) free.emplace(life.off + life.bytes, tail);
                }
            }
            for (int id : ends[step]) {
                auto life = lifetimes[id];
                auto next = free.lower_bound(life.off);
                if (next != free.end() && next->first == life.off + life.bytes) {
                    life.bytes += next->second;
                    next = free.erase(next);
                }
                if (next != free.begin()) {
                    auto prev = std::prev(next);
                    if (prev->first + prev->second == life.off) {
                        life.off = prev->first;
                        life.bytes += prev->second;
                        free.erase(prev);
                    }
                }
                free.emplace_hint(next, life.off, life.bytes);
            }
        }
        for (auto& op : operations) {
            for (auto& ref : op.args) {
                if (ref.location == Ref::Arena) ref.off += lifetimes[ref.index].off;
            }
        }
    }

    void gemm(Tensor x, Tensor y, Ref w, Ref b, Epilogue epi, bool transpose_conv = false) {
        Params p{x.rows(), y.c, x.c};
        p.mode = epi;
        p.c = transpose_conv;
        group(Kernel::Gemm, ceil_div(p.m, 32) * ceil_div(p.n, 64), threads, p,
              {x.ref, w, b, y.ref});
    }

    Tensor linear(Tensor x, int out, const std::string& key, Epilogue epi = Store) {
        Tensor y = make(x.f, x.t, out);
        gemm(x, y, weight(key + ".w", out, x.c, true), weight(key + ".b", out), epi);
        return y;
    }

    Tensor unfold(Tensor x, int of, int ot, int kf, int kt, int sf, int st, int pf, int pt,
                  int dilation = 1) {
        if (kf == 1 && kt == 1 && sf == 1 && st == 1) return x;
        Tensor y = make(of, ot, x.c * kf * kt);
        Params p{};
        p.f = x.f; p.t = x.t; p.c = x.c;
        p.of = of; p.ot = ot; p.kf = kf; p.kt = kt;
        p.sf = sf; p.st = st; p.pf = pf; p.pt = pt; p.dilation = dilation;
        p.fp32 = x.fp32;
        // DConv reads four adjacent input channels and writes three taps
        // per channel, preserving the existing GEMM weight layout.
        const bool vector_dconv = kf == 1 && kt == 3 && sf == 1 && st == 1 &&
                                  pf == 0 && x.c % 4 == 0;
        const bool vector_patch = metal4 && x.c % 4 == 0 &&
            ((kf == 3 && kt == 3) || (kf == 8 && kt == 1) || (kf == 1 && kt == 8));
        p.mode = vector_dconv ? DConvPatch : vector_patch ? SpatialPatch : ScalarPatch;
        items(Kernel::Unfold, y.count() / (vector_dconv || vector_patch ? 4 : 1), p, {x.ref, y.ref});
        return y;
    }

    Tensor point(Tensor x, Point kind, Ref extra = {}) {
        int channels = kind == Glu ? x.c / 2 : x.c;
        Tensor y = make(x.f, x.t, channels, x.fp32);
        Params p{};
        p.f = x.f; p.t = x.t; p.c = channels; p.mode = kind; p.fp32 = x.fp32;
        items(Kernel::Point, y.count(), p, {x.ref, extra, y.ref});
        return y;
    }

    Tensor norm(Tensor x, const std::string& key, Scope scope, int groups = 1,
                Norm kind = Plain, bool fp32 = false, Ref residual = {}, Ref scale = {},
                NormOutput output = NormOutput::Packed) {
        Tensor y = make(x.f, x.t, (kind == NormGlu || kind == NormResidual) ? x.c / 2 : x.c,
                        output != NormOutput::Packed);
        Params p{};
        p.sf = static_cast<int>(output);  // Norm has no frequency stride.
        p.f = x.f; p.t = x.t; p.c = x.c; p.n = groups;
        p.k = scope; p.mode = kind; p.fp32 = fp32;
        int blocks = scope == Token ? x.rows() : scope == Frequency ? x.f * groups : groups;
        const int rows = scope == Token ? 1 : scope == Frequency ? x.t : x.rows();
        const int width = x.c / groups;
        Ref partials;
        // Large groups need independent workgroups for statistics and output.
        // Store Welford triples so merging tiles retains variance accuracy.
        if (rows * width > 2 * norm_chunk) {
            p.m = ceil_div(rows * width, norm_chunk);
            p.of = ceil_div(rows * (y.c / groups), norm_chunk);
            partials = allocate(size_t(blocks) * p.m * 3 * sizeof(float));
            group(Kernel::NormPartials, blocks * p.m, reduction_threads, p, {x.ref, partials});
            blocks *= p.of;
        }
        group(Kernel::Norm, blocks, reduction_threads, p,
              {x.ref, weight(key + ".w", x.c), weight(key + ".b", x.c), y.ref, residual, scale, partials});
        return y;
    }

    // Convolution and activation of the outer level, read straight from its FP32 input.
    Tensor outer_conv(Tensor x, const std::string& key, Epilogue epi, Params p) {
        Tensor y = make(p.of, p.ot, 48, true);
        const int columns = epi == PairedGlu ? 2 * y.c : y.c;
        p.f = x.f; p.t = x.t; p.c = x.c; p.n = columns; p.mode = epi;
        group(Kernel::OuterConv, ceil_div(y.rows(), outer_rows), threads, p,
              {x.ref, weight(key + ".w", columns, x.c * p.kf * p.kt, true), weight(key + ".b", columns), y.ref});
        return y;
    }

    Tensor outer_rewrite(Tensor x, const std::string& key, int context, bool freq) {
        Params p{};
        p.of = x.f; p.ot = x.t; p.sf = p.st = 1;
        p.kt = 2 * context + 1; p.pt = context;
        p.kf = freq ? p.kt : 1; p.pf = freq ? context : 0;
        return outer_conv(x, key + ".rewrite", PairedGlu, p);
    }

    // The residual path stays in FP32 as well. Rounding it to half loses quiet stems
    // through cancellation in the final transpose.
    Tensor outer_residuals(Tensor x, const std::string& key) {
        for (int d = 0; d < 2; ++d) {
            const std::string sub = key + ".d" + std::to_string(d);
            Params p{};
            p.f = x.f; p.t = x.t; p.dilation = 1 << d;
            auto in = make(x.f, x.t, 6, true);
            items(Kernel::OuterIn, in.count(), p, {x.ref, weight(sub + ".in.w", 6, 144, true),
                  weight(sub + ".in.b", 6), in.ref});
            auto h = norm(in, sub + ".norm_in", Frequency, 1, NormGelu, true, {}, {}, NormOutput::Float);
            auto out = make(x.f, x.t, 96, true);
            items(Kernel::OuterOut, out.count(), p, {h.ref, weight(sub + ".out.w", 96, 6, true),
                  weight(sub + ".out.b", 96), out.ref});
            x = norm(out, sub + ".norm_out", Frequency, 1, NormResidual, true, x.ref,
                     weight(sub + ".scale", 48), NormOutput::Float);
        }
        return x;
    }

    Tensor outer_encode(Tensor x, const std::string& key, bool freq, int kernel, int pad) {
        Params p{};
        p.of = p.ot = p.kf = p.kt = p.sf = p.st = 1;
        if (freq) {
            p.of = (x.f + 2 * pad - kernel) / cfg.stride + 1; p.ot = x.t;
            p.kf = kernel; p.sf = cfg.stride; p.pf = pad;
        } else {
            p.ot = ceil_div(x.t, cfg.stride);
            p.kt = kernel; p.st = cfg.stride; p.pt = pad;
        }
        x = outer_conv(x, key + ".conv", Gelu, p);
        if (cfg.dconv_mode & 1) x = outer_residuals(x, key);
        return outer_rewrite(x, key, cfg.context_enc, freq);
    }

    Tensor outer_transpose(Tensor x, Tensor target, const std::string& key, bool freq, int pad) {
        auto y = make(target.f, target.t, cfg.sources * target.c, true);
        Params p{};
        p.f = x.f; p.t = x.t; p.c = y.c;
        p.of = y.f; p.ot = y.t; p.mode = freq; p.pf = pad;
        items(Kernel::OuterTranspose, y.count(), p, {x.ref, weight(key + ".conv.w", 8 * y.c, 48, true),
              weight(key + ".conv.b", y.c), y.ref});
        return y;
    }

    // About 512 workgroups, each with a multiple of 32 rows of one band.
    static Params glu_projection(int bands, int rows, int in, int out) {
        Params p{};
        p.f = bands; p.t = rows; p.k = in; p.c = out;
        p.of = std::min(rows, ceil_div(ceil_div(bands * rows, 512), 32) * 32);
        p.m = ceil_div(rows, p.of);
        return p;
    }

    // x += scale * GLU(norm(1x1 convolution of y)) without writing the convolution to memory.
    void glu_residual(const Tensor& x, const Tensor& y, const std::string& sub) {
        Params p = glu_projection(x.f, x.t, y.c, x.c);
        const int groups = x.f * p.m, lanes = x.c == 48 ? 96 : x.c;
        Ref w = weight(sub + ".out.w", 2 * x.c, y.c, true), b = weight(sub + ".out.b", 2 * x.c);
        Ref partials = allocate(size_t(groups) * 3 * sizeof(float));
        p.mode = GluStatistics;
        group(Kernel::Unfold, groups, lanes, p, {y.ref, w, b, partials});
        p.mode = GluResidual;
        group(Kernel::Unfold, groups, lanes, p,
              {y.ref, w, b, weight(sub + ".norm_out.w", 2 * x.c), weight(sub + ".norm_out.b", 2 * x.c),
               weight(sub + ".scale", x.c), x.ref, partials});
    }

    Tensor dconv(Tensor x, const std::string& key) {
        int hidden = x.c / cfg.dconv_comp;
        for (int d = 0; d < cfg.dconv_depth; ++d) {
            std::string sub = key + ".d" + std::to_string(d);
            int dilation = 1 << d;
            Tensor y;
            if ((metal4 || cuda || cuda_float_dconv) && cfg.dconv_comp == 8 && (x.c == 48 || x.c == 96)) {
                y = make(x.f, x.t, hidden);
                Params p{};
                p.f = x.f; p.t = x.t; p.c = x.c; p.dilation = dilation; p.mode = DConvProjection;
                group(Kernel::Unfold, ceil_div(x.rows(), 32), threads, p,
                      {x.ref, weight(sub + ".in.w", hidden, 3 * x.c, true),
                       weight(sub + ".in.b", hidden), y.ref});
            } else {
                y = unfold(x, x.f, x.t, 1, 3, 1, 1, 0, dilation, dilation);
                y = linear(y, hidden, sub + ".in");
            }
            y = norm(y, sub + ".norm_in", Frequency, 1, NormGelu);
            if ((metal4 || cuda) && cfg.dconv_comp == 8 && (x.c == 48 || x.c == 96) &&
                x.f >= 16 && x.t <= 48) {
                Params p{};
                p.f = x.f; p.t = x.t; p.c = x.c; p.mode = DConvOutput;
                // Each workgroup owns a whole frequency band and updates the residual in place.
                group(Kernel::Unfold, x.f, reduction_threads, p,
                      {y.ref, weight(sub + ".out.w", 2 * x.c, hidden, true),
                       weight(sub + ".out.b", 2 * x.c), weight(sub + ".norm_out.w", 2 * x.c),
                       weight(sub + ".norm_out.b", 2 * x.c), weight(sub + ".scale", x.c), x.ref});
                continue;
            }
            if (cuda_float_dconv && cfg.dconv_comp == 8 && glu_index(x.c) < glu_channels.size()) {
                glu_residual(x, y, sub);
                continue;
            }
            y = linear(y, 2 * x.c, sub + ".out");
            x = norm(y, sub + ".norm_out", Frequency, 1, NormResidual, false, x.ref,
                     weight(sub + ".scale", x.c));
        }
        return x;
    }

    Tensor rewrite(Tensor x, const std::string& key, int context, bool freq, bool normalized) {
        int k = 2 * context + 1;
        Tensor patch = unfold(x, x.f, x.t, freq ? k : 1, k, 1, 1, freq ? context : 0, context);
        if ((metal4 || cuda) && !normalized) {
            Tensor y = make(x.f, x.t, x.c);
            Params p{patch.rows(), x.c, patch.c};
            p.mode = PairedGlu;
            Ref w = weight(key + ".rewrite.w", 2 * x.c, patch.c, true);
            Ref b = weight(key + ".rewrite.b", 2 * x.c);
            Ref fallback = metal4 ? allocate(y.count() * 2 * sizeof(uint16_t)) : Ref{};
            group(Kernel::Gemm, ceil_div(p.m, 32) * ceil_div(p.n, 64), threads, p,
                  {patch.ref, w, b, y.ref, fallback});
            return y;
        }
        if (cuda_float_dconv && !normalized && x.c == 48 && patch.c == 48) {
            Tensor y = make(x.f, x.t, x.c);
            Params p = glu_projection(1, x.rows(), patch.c, x.c);
            p.mode = GluRewrite;
            group(Kernel::Unfold, p.m, 96, p,
                  {patch.ref, weight(key + ".rewrite.w", 2 * x.c, patch.c, true),
                   weight(key + ".rewrite.b", 2 * x.c), y.ref});
            return y;
        }
        Tensor y = linear(patch, 2 * x.c, key + ".rewrite");
        if (normalized && cfg.norm_groups == 1)
            return norm(y, key + ".rewrite_norm", Global, 1, NormGlu);
        if (normalized) y = norm(y, key + ".rewrite_norm", Global, cfg.norm_groups);
        return point(y, Glu);
    }

    Tensor encode(Tensor x, const std::string& key, int channels, int level, bool freq,
                  int kernel, int pad, bool empty, Ref inject = {}) {
        if (float_outer && level == 0) return outer_encode(x, key, freq, kernel, pad);
        int of = freq ? (x.f + 2 * pad - kernel) / cfg.stride + 1 : 1;
        int ot = freq ? x.t : ceil_div(x.t, cfg.stride);
        Tensor patch = unfold(x, of, ot, freq ? kernel : 1, freq ? 1 : kernel,
                              freq ? cfg.stride : 1, freq ? 1 : cfg.stride,
                              freq ? pad : 0, freq ? 0 : pad);
        bool normalized = level >= cfg.norm_starts;
        Tensor y = linear(patch, channels, key + ".conv",
                          empty || normalized || inject.location != Ref::Unused ? Store : Gelu);
        if (empty) return y;
        if (inject.location != Ref::Unused) y = point(y, Add, inject);
        if (normalized) y = norm(y, key + ".norm", Global, cfg.norm_groups, NormGelu);
        else if (inject.location != Ref::Unused) y = point(y, Activate);
        if (cfg.dconv_mode & 1) y = dconv(y, key);
        return rewrite(y, key, cfg.context_enc, freq, normalized);
    }

    Tensor decode(Tensor x, Tensor skip, Tensor target, const std::string& key, int level,
                  bool freq, int kernel, int pad, bool empty, Tensor* pre = nullptr) {
        bool normalized = level >= cfg.norm_starts;
        if (!empty) {
            x = point(x, Add, skip.ref);
            if (float_outer && level == 0) {
                x = outer_residuals(outer_rewrite(x, key, cfg.context, freq), key);
                return outer_transpose(x, target, key, freq, pad);
            }
            x = rewrite(x, key, cfg.context, freq, normalized);
            if (cfg.dconv_mode & 2) x = dconv(x, key);
        }
        if (pre) *pre = x;
        int channels = level ? target.c : cfg.sources * target.c;
        // The outer level adds its FP32 skip to the output of the level before it. A norm
        // reads and writes half precision, so the crop after it is the first FP32 tensor.
        const bool wide = float_outer && level == 1, fp32 = wide && !normalized;
        Tensor projected = make(x.f, x.t, kernel * channels, fp32);
        gemm(x, projected, weight(key + ".conv.w", kernel * channels, x.c, true), {}, fp32 ? StoreFloat : Store, true);

        Params p{};
        p.f = x.f; p.t = x.t; p.c = channels; p.k = kernel;
        p.of = (freq && normalized) ? (x.f - 1) * cfg.stride + kernel : target.f;
        p.ot = (!freq && normalized) ? (x.t - 1) * cfg.stride + kernel : target.t;
        p.mode = freq;
        p.n = cfg.stride;
        p.pf = normalized ? 0 : pad;
        p.fp32 = !normalized && level != 0;  // Apply GELU in the gather when possible.
        Tensor y = make(p.of, p.ot, channels, fp32);
        p.m = fp32;  // p.fp32 already stands for the GELU.
        items(Kernel::Transpose, y.count(), p,
              {projected.ref, weight(key + ".conv.b", channels), y.ref});
        if (!normalized) return y;
        y = norm(y, key + ".norm", Global, cfg.norm_groups);
        Tensor cropped = make(target.f, target.t, channels, wide);
        p.fp32 = wide;
        p.pf = freq ? pad : 0; p.pt = freq ? 0 : pad;
        p.f = y.f; p.t = y.t; p.of = cropped.f; p.ot = cropped.t; p.mode = level != 0;
        items(Kernel::Crop, cropped.count(), p, {y.ref, cropped.ref});
        return cropped;
    }

    Tensor transformer(Tensor x, Tensor other, const std::string& key, bool cross) {
        int d = x.c;
        Tensor residual = make(x.f, x.t, d, true);
        Tensor q = norm(x, key + ".query", Token, 1, NormSaveResidual, false, residual.ref);
        Ref w = weight(key + ".qkv.w", 3 * d, d, true), b = weight(key + ".qkv.b", 3 * d);
        Tensor qkv = make(x.f, x.t, cross ? d : 3 * d), kv = qkv;
        gemm(q, qkv, w, b, Store);
        if (cross) {
            Tensor k = norm(other, key + ".key", Token);
            kv = make(other.f, other.t, 2 * d);
            gemm(k, kv, w.shifted(size_t(d) * d * 2), b.shifted(size_t(d) * 4), Store);
        }
        Tensor attention = make(x.f, x.t, d);
        Params p{x.rows(), kv.rows(), cfg.t_heads};
        p.c = d; p.mode = cross;
        group(Kernel::Attention, ceil_div(p.m, attention_queries) * cfg.t_heads, threads, p,
              {qkv.ref, kv.ref, attention.ref});
        gemm(attention, residual, weight(key + ".attn.w", d, d, true),
             weight(key + ".attn.b", d), Residual);
        Tensor ff = norm(residual, key + ".ff_norm", Token, 1, Plain, true);
        ff = linear(ff, cfg.hidden_channels, key + ".ff_in", Gelu);
        gemm(ff, residual, weight(key + ".ff_out.w", d, ff.c, true),
             weight(key + ".ff_out.b", d), Residual);
        return norm(residual, key + ".out_norm", Global, 1, Plain, true);
    }

    Tensor standardize(Ref input, int f, int t, int channels, bool planar, Ref& moments) {
        int count = f * t * channels;
        int blocks = ceil_div(count, stat_chunk);
        Ref parts = allocate(size_t(blocks) * 3 * 4);
        moments = allocate(2 * 4);
        Params p{count, blocks};
        group(Kernel::Stats, blocks, reduction_threads, p, {input, parts});
        group(Kernel::StatsEnd, 1, reduction_threads, p, {parts, moments});
        Tensor y = make(f, t, channels, float_outer);
        p.c = channels; p.t = t; p.mode = planar; p.fp32 = y.fp32;
        items(Kernel::Standardize, count, p, {input, moments, y.ref});
        return y;
    }

    void forward() {
        const int half_fft = cfg.n_fft / 2;
        Ref tables = allocate(size_t(cfg.n_fft) * 3 * 4);
        Params fft{cfg.n_fft, cfg.hop, samples};
        fft.t = frames;
        items(Kernel::Tables, cfg.n_fft, fft, {tables});
        Tensor spec = make(half_fft, frames, 4, true);
        group(Kernel::Stft, 2 * frames, reduction_threads, fft,
              {{Ref::Input}, tables, spec.ref});
        Ref freq_stats, time_stats;
        Tensor f = standardize(spec.ref, half_fft, frames, 4, false, freq_stats);
        Tensor t = standardize({Ref::Input}, 1, samples, 2, true, time_stats);
        std::array<Tensor, 6> f_targets{}, t_targets{}, f_skips{}, t_skips{};
        std::array<int, 6> freq_kernel{}, freq_pad{};
        bool merged = false;
        int channels = cfg.channels;
        for (int level = 0; level < cfg.depth; ++level) {
            std::string suffix = ".e" + std::to_string(level);
            f_targets[level] = f;
            t_targets[level] = t;
            merged = f.f <= cfg.kernel_size;
            freq_kernel[level] = merged ? f.f : cfg.kernel_size;
            freq_pad[level] = merged ? 0 : cfg.kernel_size / 4;
            t = encode(t, "t" + suffix, channels, level, false, cfg.kernel_size,
                       cfg.kernel_size / 4, merged);
            f = encode(f, "f" + suffix, channels, level, true, freq_kernel[level],
                       freq_pad[level], false, merged ? t.ref : Ref{});
            if (level == 0 && cfg.freq_embedding)
                f = point(f, Embed, weight("freq_embedding", f.f, f.c));
            f_skips[level] = f;
            t_skips[level] = t;
            channels *= cfg.growth;
        }
        int width = f.c;
        f = linear(f, cfg.bottom_channels, "f.up");
        t = linear(t, cfg.bottom_channels, "t.up");
        f = point(norm(f, "f.pre", Token), PositionFreq);
        t = point(norm(t, "t.pre", Token), PositionTime);
        for (int layer = 0; layer < cfg.t_layers; ++layer) {
            std::string suffix = ".tr" + std::to_string(layer);
            bool cross = (layer + cfg.cross_first) % 2;
            Tensor previous = f;
            f = transformer(f, t, "f" + suffix, cross);
            t = transformer(t, previous, "t" + suffix, cross);
        }
        f = linear(f, width, "f.down");
        // A merged time branch is replaced by the pre-transpose frequency tensor.
        // Validate its checkpoint projection even though this topology cannot observe it.
        if (merged) {
            weight("t.down.w", width, t.c, true);
            weight("t.down.b", width);
        } else {
            t = linear(t, width, "t.down");
        }

        for (int level = cfg.depth - 1; level >= 0; --level) {
            std::string suffix = ".d" + std::to_string(level);
            Tensor pre;
            bool empty = merged && level == cfg.depth - 1;
            f = decode(f, f_skips[level], f_targets[level], "f" + suffix, level, true,
                       freq_kernel[level], freq_pad[level], false, &pre);
            t = decode(empty ? pre : t, t_skips[level], t_targets[level], "t" + suffix, level,
                       false, cfg.kernel_size, cfg.kernel_size / 4, empty);
        }

        fft.c = cfg.sources * 2;
        fft.fp32 = float_outer;
        Ref inverse = allocate(size_t(fft.c) * frames * cfg.n_fft * 4);
        group(Kernel::Istft, fft.c * frames, reduction_threads, fft,
              {f.ref, freq_stats, tables, inverse});
        items(Kernel::Overlap, size_t(samples) * fft.c, fft,
              {inverse, t.ref, time_stats, tables, {Ref::Output}});
    }
};

template<class Run>
void separate_track(const Config& cfg, const float* input, int length, float* output, Run run) {
    int segment = cfg.segment_samples ? cfg.segment_samples : std::min(length, max_segment_samples);
    if (length == segment) {
        run(input, segment, output);
        return;
    }
    const size_t channels = size_t(2 * cfg.sources);
    std::vector<float> audio(size_t(2) * segment), stems(channels * size_t(segment));
    if (length < segment) {
        for (int c = 0; c < 2; ++c)
            std::copy_n(input + size_t(c) * length, length, audio.data() + size_t(c) * segment);
        run(audio.data(), segment, stems.data());
        for (size_t c = 0; c < channels; ++c)
            std::copy_n(stems.data() + c * segment, length, output + c * length);
        return;
    }

    std::vector<float> envelope(length);
    std::fill_n(output, channels * size_t(length), 0.0f);
    int64_t stride = std::max(1, 3 * segment / 4);
    for (int64_t start = 0; start < length; start += stride) {
        int count = int(std::min<int64_t>(segment, length - start));
        int left = (segment - count) / 2;
        int64_t first = start - left;
        int64_t copy_start = std::max<int64_t>(0, first);
        int64_t copy_end = std::min<int64_t>(length, first + segment);
        std::fill(audio.begin(), audio.end(), 0.0f);
        for (int c = 0; c < 2; ++c)
            std::copy_n(input + size_t(c) * length + copy_start, copy_end - copy_start,
                        audio.data() + size_t(c) * segment + (copy_start - first));
        run(audio.data(), segment, stems.data());
        for (int i = 0; i < count; ++i) {
            int position = i + left;
            float weight = float(std::min(i + 1, segment - i));
            envelope[size_t(start) + i] += weight;
            for (size_t c = 0; c < channels; ++c)
                output[c * length + start + i] += stems[c * segment + position] * weight;
        }
    }
    for (size_t c = 0; c < channels; ++c)
        for (int i = 0; i < length; ++i)
            output[c * length + i] /= envelope[i];
}

} // namespace htdemucs
