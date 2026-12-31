// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace deepfilternet3 {

inline constexpr int max_fft = 2048;
inline constexpr int max_hidden = 512;
inline constexpr int threads = 128;
inline constexpr int gru_threads = 256;
inline constexpr size_t alignment = 256;

inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

inline int round8(int n) { return (n + 7) & ~7; }

inline int checked_items(int rows, int width) {
    const auto count = int64_t(rows) * width;
    require(count > 0 && count <= std::numeric_limits<int>::max() - threads,
            "DeepFilterNet3 clip or tensor is too large");
    return int(count);
}

struct Config {
    int sr, fft, hop, erb, df, order, channels, emb_hidden, df_hidden, groups;
    int df_ahead, conv_ahead, enc_layers, erb_layers, df_layers;
    int enc_concat, enc_skip, erb_skip, df_skip;
    int input_kt, input_kf, conv_kt, conv_kf, up_kt, up_kf, path_kt;
    float alpha, lsnr_min, lsnr_max, pf_beta;
    std::vector<int> erb_widths;

    int bins() const { return fft / 2 + 1; }
    int embedding() const { return channels * (erb / 4); }
    int enc_width() const { return embedding() * (1 + enc_concat); }
};

template<class Int, class Float>
Config read_config(Int integer, Float real, std::vector<int> widths) {
    Config c{};
    c.sr = integer("sr", 48000, 48000, 48000);
    c.fft = integer("fft", 960, 4, max_fft);
    c.hop = integer("hop", 480, 1, c.fft / 2);
    c.erb = integer("nb_erb", 32, 8, c.bins());
    c.df = integer("nb_df", 96, 2, c.bins() - 2);
    c.order = integer("df_order", 5, 1, 16);
    c.channels = integer("conv_ch", 64, 1, 256);
    c.emb_hidden = integer("emb_hidden", 256, 1, max_hidden);
    c.df_hidden = integer("df_hidden", 256, 1, max_hidden);
    c.groups = integer("groups", 8, 1, 256);
    c.df_ahead = integer("df_lookahead", 2, 0, c.order - 1);
    c.conv_ahead = integer("conv_lookahead", 2, c.df_ahead, 16);
    c.enc_layers = integer("enc_layers", 1, 1, 8);
    c.erb_layers = integer("erb_layers", 2, 1, 8);
    c.df_layers = integer("df_layers", 2, 1, 8);
    c.enc_concat = integer("enc_concat", 0, 0, 1);
    c.enc_skip = integer("enc_skip", 0, 0, 2);
    c.erb_skip = integer("erb_skip", 0, 0, 2);
    c.df_skip = integer("df_skip", 0, 0, 2);
    c.input_kt = integer("conv_in_kt", 3, 1, 16);
    c.input_kf = integer("conv_in_kf", 3, 1, 15);
    c.conv_kt = integer("conv_kt", 1, 1, 16);
    c.conv_kf = integer("conv_kf", 3, 1, 15);
    c.up_kt = integer("convt_kt", 1, 1, 16);
    c.up_kf = integer("convt_kf", 3, 1, 15);
    c.path_kt = integer("df_pathway_kt", 5, 1, 16);
    c.alpha = real("norm_alpha", 0.99f, 0.0f, std::nextafter(1.0f, 0.0f));
    c.lsnr_min = real("lsnr_min", -15.0f, -100.0f, 100.0f);
    c.lsnr_max = real("lsnr_max", 35.0f, c.lsnr_min, 100.0f);
    c.pf_beta = real("pf_beta", 0.0f, 0.0f, 1.0f);
    require(c.fft % 2 == 0 && c.fft % c.hop == 0 && c.erb % 8 == 0 && c.df % 2 == 0,
            "Invalid DeepFilterNet3 FFT/hop or ERB/DF dimensions");
    require(c.input_kf % 2 && c.conv_kf % 2 && c.up_kf == 3,
            "Invalid DeepFilterNet3 convolution kernel sizes");
    require(int(widths.size()) == c.erb, "Invalid DeepFilterNet3 ERB widths");
    int total = 0;
    for (int width : widths) {
        require(width > 0 && width <= c.bins() - total, "Invalid DeepFilterNet3 ERB width");
        total += width;
    }
    require(total == c.bins(), "DeepFilterNet3 ERB widths must cover the spectrum");
    c.erb_widths = std::move(widths);
    return c;
}

struct Tensor {
    size_t offset, bytes;
    std::vector<int> shape;
    std::string dtype;
};

using Tensors = std::map<std::string, Tensor>;

template<class Range>
void validate_spans(const Tensors& tensors, Range in_bounds) {
    std::map<size_t, size_t> spans;
    for (const auto& entry : tensors) {
        const auto& t = entry.second;
        size_t element = t.dtype == "f16" ? 2 : t.dtype == "f32" ? 4 : 0;
        require(element && !t.shape.empty() && t.shape.size() <= 4 && t.offset % alignment == 0 &&
                t.bytes && in_bounds(t.offset, t.bytes), "Invalid DeepFilterNet3 tensor span for " + entry.first);
        size_t expected = element;
        for (int dim : t.shape) {
            require(dim > 0 && size_t(dim) <= t.bytes / expected,
                    "Invalid DeepFilterNet3 tensor dimension for " + entry.first);
            expected *= size_t(dim);
        }
        require(expected == t.bytes && spans.emplace(t.offset, t.bytes).second,
                "Invalid DeepFilterNet3 tensor size or duplicate offset for " + entry.first);
    }
    size_t end = 0;
    for (const auto& span : spans) {
        require(span.first >= end, "Overlapping DeepFilterNet3 tensors");
        end = span.first + span.second;
    }
}

// This layout is shared with both runtime-compiled shader sources.
struct Params {
    int frames = 0, samples = 0, fft = 0, hop = 0, erb = 0, df = 0, order = 0, ahead = 0;
    int base = 0, count = 0, rows = 0, ci = 0, co = 0, fi = 0, fo = 0, kt = 0, kf = 0;
    int stride = 0, flags = 0, k = 0, n = 0, groups = 0, act = 0, aux = 0;
    int radices[12]{};
    float alpha = 0, low = 0, high = 0, beta = 0;
};
static_assert(sizeof(Params) == 40 * sizeof(int));

enum Flag {
    Transpose = 1, Residual = 2, Intermediate = 4, Concat = 8, HasBias = 16,
    VectorConv = 32, HalfOutput = 64
};
enum Activation { None, Relu, Sigmoid, Tanh, Lsnr };
enum class GruSchedule { Sliced, Persistent, ParallelDecoders, ChainedDecoders };
enum class Kernel {
    Stft, Features, GatherConv, SpatialConv, FinishConv, Combine, GroupLinear, PackLinear,
    Gemm, FinishLinear, Gru, Filter, Istft, OverlapAdd, FeatureMagnitudes, Count
};

inline constexpr std::array<const char*, size_t(Kernel::Count)> kernel_names{
    "df3_stft", "df3_features", "df3_gather_conv", "df3_spatial_conv", "df3_finish_conv",
    "df3_combine", "df3_group_linear", "df3_pack_linear", "df3_gemm", "df3_finish_linear",
    "df3_gru", "df3_filter", "df3_istft", "df3_overlap_add", "df3_feature_magnitudes"
};

enum Buffer { Weights, Tables, Input, Output, Scratch, FirstTensor };
struct Ref {
    int slot = Scratch;
    size_t offset = 0;
};

struct Dispatch {
    Kernel kernel;
    Params p;
    std::array<Ref, 18> args{};
    int group_count;
    int thread_count;
    int64_t cost;
};

inline Params spectral_params(const Config& c) {
    Params p;
    p.fft = c.fft;
    p.hop = c.hop;
    p.erb = c.erb;
    p.df = c.df;
    p.order = c.order;
    int remaining = c.fft;
    int i = 0;
    for (int radix : {7, 5, 4, 3, 2}) {
        while (remaining % radix == 0) {
            p.radices[i++] = radix;
            remaining /= radix;
        }
    }
    require(remaining == 1, "DeepFilterNet3 FFT has an unsupported radix");
    return p;
}

inline std::vector<float> make_tables(const Config& c) {
    const Params p = spectral_params(c);
    // Window, complex roots, digit-reversal permutation, band edges, bin-to-band map.
    std::vector<float> tables(4 * c.fft + c.erb + 1 + c.bins());
    constexpr double pi = 3.14159265358979323846;
    for (int i = 0; i < c.fft; ++i) {
        const double s = std::sin(pi * (i + 0.5) / c.fft);
        tables[i] = float(std::sin(0.5 * pi * s * s));
        tables[c.fft + 2 * i] = float(std::cos(2 * pi * i / c.fft));
        tables[c.fft + 2 * i + 1] = float(std::sin(2 * pi * i / c.fft));
        int digits = i, stride = c.fft, j = 0;
        for (int radix : p.radices) {
            if (!radix) break;
            stride /= radix;
            j += (digits % radix) * stride;
            digits /= radix;
        }
        tables[3 * c.fft + i] = float(j);
    }
    int bin = 0;
    const int edge = 4 * c.fft;
    for (int band = 0; band < c.erb; ++band) {
        tables[edge + band] = float(bin);
        for (int i = 0; i < c.erb_widths[band]; ++i) {
            tables[edge + c.erb + 1 + bin++] = float(band);
        }
    }
    tables[edge + c.erb] = float(bin);
    return tables;
}

struct Plan {
    std::vector<Dispatch> ops;
    size_t scratch = 0;
};

class Builder {
public:
    Builder(const Config& config, const Tensors& tensors, int samples, bool interactive,
            bool fuse_conv = false, bool half_projections = false,
            GruSchedule gru_schedule = GruSchedule::Sliced)
        : c(config), weights(tensors), paced(interactive), fuse_conv_relu(fuse_conv),
          half_projections(half_projections), gru_schedule(gru_schedule) {
        p = spectral_params(c);
        p.samples = samples;
        p.frames = int((int64_t(samples) + c.fft) / c.hop);
        p.alpha = c.alpha;
        p.low = c.lsnr_min;
        p.high = c.lsnr_max;
        p.beta = c.pf_beta;
    }

    Plan build() {
        const int e = c.erb, d = c.df, ch = c.channels, bins = c.bins();
        Ref spec = temp(p.frames, bins * 2);
        blocks(Kernel::Stft, p.frames, paced ? 48 : 512, threads, p, {{Input}, {Tables}, spec}, 28 * c.fft);

        Ref erb = temp(p.frames, e);
        Ref df = temp(p.frames, 2 * d);
        Ref state = temp(1, e + d);
        Ref magnitudes = temp(p.frames, e + d);
        tiled_items(Kernel::FeatureMagnitudes, checked_items(p.frames, e + d), p,
                    {spec, {Tables}, magnitudes}, 24);
        const int feature_slice = paced ? 64 : p.frames;
        for (int first = 0; first < p.frames; first += feature_slice) {
            Params q = p;
            q.base = first;
            q.rows = std::min(p.frames - first, feature_slice);
            q.ahead = c.conv_ahead;
            items(Kernel::Features, e + d, q, {spec, magnitudes, erb, df, state}, q.rows * 12);
        }

        Ref e0 = conv("enc.erb_conv0", erb, {}, e, e, 1, ch, c.input_kt, c.input_kf);
        Ref e1 = conv("enc.erb_conv1", e0, {}, e, e / 2, ch, ch, c.conv_kt, c.conv_kf, 2);
        Ref e2 = conv("enc.erb_conv2", e1, {}, e / 2, e / 4, ch, ch, c.conv_kt, c.conv_kf, 2);
        Ref e3 = conv("enc.erb_conv3", e2, {}, e / 4, e / 4, ch, ch, c.conv_kt, c.conv_kf);
        Ref c0 = conv("enc.df_conv0", df, {}, d, d, 2, ch, c.input_kt, c.input_kf);
        Ref c1 = conv("enc.df_conv1", c0, {}, d, d / 2, ch, ch, c.conv_kt, c.conv_kf, 2);
        const int width = c.embedding();
        Ref projected = linear("enc.df_fc_emb", c1, ch * (d / 2), width, Relu);
        Ref fused = combine(e3, projected, width, c.enc_concat != 0);
        Ref emb = gru("enc.emb_gru", fused, c.enc_width(), c.emb_hidden, width, c.enc_layers);
        emb = skip("enc.emb_gru.gru_skip", emb, fused, c.enc_width(), width, c.enc_skip);
        linear("enc.lsnr", emb, width, 1, Lsnr, tensor("enc.lsnr.bias", {1}, "f32"));

        const bool same_shape = !paced && c.emb_hidden == 256 && c.df_hidden == 256 && c.erb_layers == c.df_layers;
        const bool chain = gru_schedule == GruSchedule::ChainedDecoders && same_shape && c.erb_layers == 2;
        const bool pair_decoders = chain || (gru_schedule == GruSchedule::ParallelDecoders && same_shape);
        Ref dec, filt;
        if (chain) {
            std::tie(dec, filt) = chained_decoder_grus(emb, width);
        } else if (pair_decoders) {
            std::tie(dec, filt) = decoder_grus(emb, width);
        } else {
            dec = gru("erb_dec.emb_gru", emb, width, c.emb_hidden, width, c.erb_layers);
        }
        dec = skip("erb_dec.emb_gru.gru_skip", dec, emb, width, width, c.erb_skip);
        Ref path = conv("erb_dec.conv3p", e3, {}, e / 4, e / 4, ch, ch, 1, 1);
        dec = conv("erb_dec.convt3", path, dec, e / 4, e / 4, ch, ch, c.conv_kt, c.conv_kf);
        path = conv("erb_dec.conv2p", e2, {}, e / 4, e / 4, ch, ch, 1, 1);
        dec = conv("erb_dec.convt2", path, dec, e / 4, e / 2, ch, ch, c.up_kt, c.up_kf, 2, true);
        path = conv("erb_dec.conv1p", e1, {}, e / 2, e / 2, ch, ch, 1, 1);
        dec = conv("erb_dec.convt1", path, dec, e / 2, e, ch, ch, c.up_kt, c.up_kf, 2, true);
        path = conv("erb_dec.conv0p", e0, {}, e, e, ch, ch, 1, 1);
        Ref mask = conv("erb_dec.conv0_out", path, dec, e, e, ch, 1, c.conv_kt, c.conv_kf, 1, false, Sigmoid);

        if (!pair_decoders) filt = gru("df_dec.df_gru", emb, width, c.df_hidden, 0, c.df_layers);
        filt = skip("df_dec.df_skip", filt, emb, width, c.df_hidden, c.df_skip);
        Ref coefs = linear("df_dec.df_out", filt, c.df_hidden, d * c.order * 2, Tanh);
        Ref df_path = conv("df_dec.df_convp", c0, {}, d, d, ch, c.order * 2, c.path_kt, 1);
        Ref enhanced = temp(p.frames, bins * 2);
        Params q = p;
        q.ahead = c.df_ahead;
        tiled_items(Kernel::Filter, checked_items(p.frames, bins), q,
                    {spec, mask, coefs, df_path, {Tables}, enhanced}, 8 * c.order);
        Ref time = temp(p.frames, c.fft);
        blocks(Kernel::Istft, p.frames, paced ? 48 : 512, threads, p, {enhanced, {Tables}, time}, 28 * c.fft);
        tiled_items(Kernel::OverlapAdd, p.samples, p, {time, {Output}}, 2 * c.fft / c.hop);
        assign_scratch();
        return std::move(plan);
    }

private:
    struct Temporary {
        size_t bytes;
        int first = -1;
        int last = -1;
        size_t offset = 0;
    };
    const Config& c;
    const Tensors& weights;
    bool paced;
    bool fuse_conv_relu;
    bool half_projections;
    GruSchedule gru_schedule;
    Params p;
    Plan plan;
    std::vector<Temporary> temps;

    Ref temp(int rows, int width, size_t element = sizeof(float)) {
        const size_t bytes = size_t(checked_items(rows, width)) * element;
        int slot = FirstTensor + int(temps.size());
        temps.push_back({(bytes + alignment - 1) & ~(alignment - 1)});
        return {slot};
    }

    const Tensor& get(const std::string& name) const {
        auto it = weights.find(name);
        require(it != weights.end(), "Missing DeepFilterNet3 tensor " + name);
        return it->second;
    }

    Ref tensor(const std::string& name, std::initializer_list<int> shape, const char* dtype = "f16") const {
        const Tensor& t = get(name);
        require(t.dtype == dtype && std::equal(t.shape.begin(), t.shape.end(), shape.begin(), shape.end()),
                "Invalid DeepFilterNet3 tensor shape or dtype for " + name);
        return {Weights, t.offset};
    }

    void dispatch(Kernel kernel, int count, int threads_per_group, Params q,
                  std::initializer_list<Ref> refs, int64_t cost) {
        Dispatch op{kernel, q, {}, count, threads_per_group, cost};
        std::copy(refs.begin(), refs.end(), op.args.begin());
        for (Ref ref : refs) {
            if (ref.slot < FirstTensor) continue;
            auto& t = temps[ref.slot - FirstTensor];
            if (t.first < 0) t.first = int(plan.ops.size());
            t.last = int(plan.ops.size());
        }
        plan.ops.push_back(op);
    }

    void items(Kernel kernel, int count, Params q, std::initializer_list<Ref> refs, int cost = 1) {
        q.count = count;
        dispatch(kernel, (count + threads - 1) / threads, threads, q, refs, int64_t(cost) * count);
    }

    void tiled_items(Kernel kernel, int count, Params q, std::initializer_list<Ref> refs, int cost) {
        int slice = paced ? std::max(1024, 4000000 / cost) : count;
        for (int first = 0; first < count;) {
            q.base = first;
            int size = std::min(count - first, slice);
            items(kernel, size, q, refs, cost);
            first += size;
        }
    }

    void blocks(Kernel kernel, int count, int slice, int lanes, Params q,
                std::initializer_list<Ref> refs, int cost) {
        for (int first = 0; first < count;) {
            q.base = first;
            q.count = std::min(count - first, slice);
            dispatch(kernel, q.count, lanes, q, refs, int64_t(cost) * q.count);
            first += q.count;
        }
    }

    Ref combine(Ref x, Ref y, int width, bool concat) {
        Params q = p;
        q.ci = width;
        q.co = concat ? 2 * width : width;
        q.flags = concat ? Concat : 0;
        Ref out = temp(p.frames, q.co);
        tiled_items(Kernel::Combine, checked_items(p.frames, q.co), q, {x, y, out}, 3);
        return out;
    }

    void gemm(int m, int n, int k, Ref x, Ref w, Ref out, int act = None, Ref bias = {},
              bool half_output = false) {
        Params q = p;
        q.rows = m;
        q.n = n;
        q.k = k;
        q.act = act;
        q.flags = (bias.slot == Weights ? HasBias : 0) | (half_output ? HalfOutput : 0);
        // The Metal 3 fallback uses four SIMD groups per 16x16 tile.
        dispatch(Kernel::Gemm, ((m + 15) / 16) * ((n + 15) / 16), threads, q, {x, w, out, bias},
                 int64_t(m) * n * k);
    }

    int tile_rows(int rows, int n, int k) const {
        const int budget = paced ? 12000000 : 100000000;
        return std::min(rows, std::max(16, std::min(8192, budget / n / k) / 16 * 16));
    }

    Ref conv(const std::string& name, Ref x, Ref residual, int fi, int fo, int ci, int co,
             int kt, int kf, int stride = 1, bool transpose = false, int act = Relu) {
        Params q = p;
        q.fi = fi;
        q.fo = fo;
        q.ci = ci;
        q.co = co;
        q.kt = kt;
        q.kf = kf;
        q.stride = stride;
        q.act = act;
        q.flags = (transpose ? Transpose : 0) | (residual.slot >= FirstTensor ? Residual : 0);
        Ref bias = tensor(name + ".bias", {co}, "f32");
        const auto& weight = get(name + ".weight");
        const bool point = weights.count(name + ".point") != 0;
        const bool spatial = weight.shape.size() == 4;
        require(!point || spatial, "Invalid DeepFilterNet3 pointwise convolution " + name);
        if (spatial) {
            const int per_group = weight.shape[2];
            require(per_group > 0 && ci % per_group == 0 && co % (ci / per_group) == 0,
                    "Invalid DeepFilterNet3 convolution groups for " + name);
            q.groups = ci / per_group;
            if (co % 4 == 0 && (q.groups == 1 || (q.groups == ci && co == ci)))
                q.flags |= VectorConv;
        }
        q.k = round8(spatial ? co : ci * kt * kf);
        q.n = round8(co);
        Ref w = spatial ? tensor(name + ".weight", {kt, kf, ci / q.groups, co})
                        : tensor(name + ".weight", {q.n, q.k});
        Ref pw = point ? tensor(name + ".point", {q.n, q.k}) : w;
        const int rows = checked_items(p.frames, fo);
        Ref out = temp(rows, co);
        const int vector = q.flags & VectorConv ? 4 : 1;
        int slice = tile_rows(rows, q.n, (spatial && !point) ? ci / q.groups * kt * kf : q.k);
        if (spatial && !point) {
            for (int first = 0; first < rows; first += slice) {
                q.aux = first;
                q.rows = std::min(rows - first, slice);
                items(Kernel::SpatialConv, checked_items(q.rows, co / vector), q,
                      {x, residual, w, bias, out}, ci / q.groups * kt * kf);
            }
            return out;
        }
        Ref packed = temp(slice, q.k, 2);
        // A dense result can store its activation and bias in the GEMM
        // when there is no padded channel to strip from each row.
        const bool direct = fuse_conv_relu && co == q.n && act == Relu;
        Ref result = direct ? out : temp(slice, q.n);
        for (int first = 0; first < rows; first += slice) {
            q.aux = first;
            q.rows = std::min(rows - first, slice);
            if (spatial) {
                q.flags |= Intermediate;
                items(Kernel::SpatialConv, checked_items(q.rows, q.k / vector), q,
                      {x, residual, w, bias, packed}, ci / q.groups * kt * kf);
            } else {
                items(Kernel::GatherConv, checked_items(q.rows, q.k), q, {x, residual, packed}, 3);
            }
            if (direct) {
                Ref dst = result;
                dst.offset += size_t(first) * co * sizeof(float);
                gemm(q.rows, q.n, q.k, packed, pw, dst, act, bias);
            } else {
                gemm(q.rows, q.n, q.k, packed, pw, result);
                items(Kernel::FinishConv, checked_items(q.rows, co), q, {result, bias, out}, 3);
            }
        }
        return out;
    }

    Ref linear(const std::string& name, Ref x, int ci, int co, int act = None, Ref bias = {},
               bool half_output = false) {
        const auto& shape = get(name).shape;
        require(shape.size() == 3 && shape[0] > 0 && shape[0] <= 256 &&
                ci % shape[0] == 0 && co % shape[0] == 0,
                "Invalid DeepFilterNet3 linear groups for " + name);
        Params q = p;
        q.ci = ci;
        q.co = co;
        q.groups = shape[0];
        q.act = act;
        q.flags = (bias.slot == Weights ? HasBias : 0) | (half_output ? HalfOutput : 0);
        if (q.groups > 1) {
            q.k = ci / q.groups;
            q.n = co / q.groups;
            Ref w = tensor(name, {q.groups, q.n, q.k});
            Ref out = temp(p.frames, co, half_output ? 2 : sizeof(float));
            tiled_items(Kernel::GroupLinear, checked_items(p.frames, co), q, {x, w, bias, out}, q.k);
            return out;
        }
        q.k = round8(ci);
        q.n = round8(co);
        return dense(x, tensor(name, {1, q.n, q.k}), bias, q);
    }

    Ref dense(Ref x, Ref w, Ref bias, Params q, bool half_input = false) {
        const int slice = tile_rows(p.frames, q.n, q.k);
        const bool half_output = q.flags & HalfOutput;
        const size_t element = half_output ? 2 : sizeof(float);
        Ref out = temp(p.frames, q.co, element);
        Ref in = half_input ? x : temp(slice, q.k, 2);
        const bool direct = q.co == q.n && (q.act == None || half_output);
        Ref sum = direct ? out : temp(slice, q.n);
        for (int first = 0; first < p.frames; first += slice) {
            q.aux = first;
            q.rows = std::min(p.frames - first, slice);
            Ref source = in;
            if (half_input) source.offset += size_t(first) * q.k * 2;
            else items(Kernel::PackLinear, checked_items(q.rows, q.k), q, {x, in});
            if (direct) {
                Ref dst = sum;
                dst.offset += size_t(first) * q.co * element;
                gemm(q.rows, q.n, q.k, source, w, dst, q.act, bias, half_output);
            } else {
                gemm(q.rows, q.n, q.k, source, w, sum);
                items(Kernel::FinishLinear, checked_items(q.rows, q.co), q, {sum, bias, out}, 3);
            }
        }
        return out;
    }

    struct GruLayer { Ref gates, weights, bias, output; };

    GruLayer project_gru(const std::string& name, Ref input, int h, int layer, bool half_input) {
        const std::string prefix = name + ".layer" + std::to_string(layer);
        Params q = p;
        q.ci = h;
        q.co = 3 * h;
        q.k = round8(h);
        q.n = round8(3 * h);
        Ref gates = dense(input, tensor(prefix + ".ih", {q.n, q.k}), {}, q, half_input);
        return {gates, tensor(prefix + ".hh", {h, h, 4}),
                tensor(prefix + ".bias", {2, 3 * h}, "f32"), temp(p.frames, h)};
    }

    // `units` counts the recurrences and projections that advance together.
    void scan_gru(int h, int units, std::initializer_list<Ref> refs) {
        Params q = p;
        q.ci = h;
        const int slice = paced ? 8 : gru_schedule != GruSchedule::Sliced && h == 256 ? 512 : 64;
        for (int first = 0; first < p.frames;) {
            q.base = first;
            q.count = std::min(p.frames - first, slice);
            dispatch(Kernel::Gru, units, gru_threads, q, refs, int64_t(units) * q.count * h * h * 3);
            first += q.count;
        }
    }

    Ref gru(const std::string& name, Ref x, int ci, int h, int co, int layers) {
        // Emit FP16 in the producer when the input projection needs no padding.
        const bool half_input = half_projections && h % 8 == 0;
        Ref out = linear(name + ".in", x, ci, h, Relu, {}, half_input);
        for (int layer = 0; layer < layers; ++layer) {
            const auto job = project_gru(name, out, h, layer, half_input && layer == 0);
            scan_gru(h, 1, {job.gates, job.weights, job.bias, job.output});
            out = job.output;
        }
        return co ? linear(name + ".out", out, h, co, Relu) : out;
    }

    std::pair<Ref, Ref> decoder_grus(Ref emb, int width) {
        const std::string erb = "erb_dec.emb_gru", df = "df_dec.df_gru";
        const int h = c.emb_hidden;
        Ref dec = linear(erb + ".in", emb, width, h, Relu, {}, half_projections);
        Ref filt = linear(df + ".in", emb, width, h, Relu, {}, half_projections);
        for (int layer = 0; layer < c.erb_layers; ++layer) {
            const auto a = project_gru(erb, dec, h, layer, half_projections && layer == 0);
            const auto b = project_gru(df, filt, h, layer, half_projections && layer == 0);
            scan_gru(h, 2, {a.gates, a.weights, a.bias, a.output, b.gates, b.weights, b.bias, b.output});
            dec = a.output;
            filt = b.output;
        }
        return {linear(erb + ".out", dec, h, width, Relu), filt};
    }

    struct GruChain { GruLayer first; Ref projection; GruLayer second; };

    GruChain chain_grus(const std::string& name, Ref emb, int width, int h) {
        const GruLayer first = project_gru(name, linear(name + ".in", emb, width, h, Relu), h, 0, false);
        const std::string next = name + ".layer1";
        return {first, tensor(next + ".ih", {3 * h, h}),
                {temp(p.frames, 3 * h), tensor(next + ".hh", {h, h, 4}), tensor(next + ".bias", {2, 3 * h}, "f32"),
                 temp(p.frames, h)}};
    }

    // Both layers of both decoders in one scan. The second layer follows the first a few frames behind.
    std::pair<Ref, Ref> chained_decoder_grus(Ref emb, int width) {
        const int h = c.emb_hidden;
        const GruChain a = chain_grus("erb_dec.emb_gru", emb, width, h), b = chain_grus("df_dec.df_gru", emb, width, h);
        scan_gru(h, 6, {a.first.gates, a.first.weights, a.first.bias, a.first.output, a.projection,
                        a.second.gates, a.second.weights, a.second.bias, a.second.output,
                        b.first.gates, b.first.weights, b.first.bias, b.first.output, b.projection,
                        b.second.gates, b.second.weights, b.second.bias, b.second.output});
        return {linear("erb_dec.emb_gru.out", a.second.output, h, width, Relu), b.second.output};
    }

    Ref skip(const std::string& name, Ref output, Ref input, int ci, int co, int mode) {
        if (!mode) return output;
        if (mode == 2) input = linear(name, input, ci, co);
        else require(ci == co, "Invalid DeepFilterNet3 identity skip width for " + name);
        return combine(output, input, co, false);
    }

    void assign_scratch() {
        std::vector<Temporary*> live;
        for (int step = 0; step < int(plan.ops.size()); ++step) {
            live.erase(std::remove_if(live.begin(), live.end(), [step](const Temporary* t) {
                return t->last < step;
            }), live.end());
            auto& op = plan.ops[step];
            for (auto& ref : op.args) {
                if (ref.slot < FirstTensor) continue;
                auto& t = temps[ref.slot - FirstTensor];
                if (t.first == step && std::find(live.begin(), live.end(), &t) == live.end()) {
                    size_t offset = 0;
                    auto it = live.begin();
                    for (; it != live.end(); ++it) {
                        if (t.bytes <= (*it)->offset - offset) break;
                        offset = (*it)->offset + (*it)->bytes;
                    }
                    t.offset = offset;
                    plan.scratch = std::max(plan.scratch, offset + t.bytes);
                    live.insert(it, &t);
                }
                ref = {Scratch, t.offset + ref.offset};
            }
        }
    }
};

// A paced batch is sized in estimated operations, then yielded on a monotonic 60 Hz clock.
inline constexpr int64_t interactive_batch = 18000000;

class Pacer {
public:
    bool full(int64_t cost) {
        work += cost;
        return work >= interactive_batch;
    }

    void yield() {
        std::this_thread::sleep_until(start + std::chrono::nanoseconds(16666667));
        start = std::chrono::steady_clock::now();
        work = 0;
    }

private:
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    int64_t work = 0;
};

} // namespace deepfilternet3
