// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace nemotron {

constexpr int kVisionHead = 80;
constexpr int kTextHead = 64;
constexpr int kSplit = 128;
constexpr int kThreads = 128;
constexpr int kDecodeBatch = 8;

inline unsigned div_up(int x, int y) { return static_cast<unsigned>((x + y - 1) / y); }

struct Config {
    int height, width, patch, cls, vision_dim, vision_ffn, vision_layers;
    int dim, ffn, layers, heads, vocab, max_context, eos, start, summary;
    int patches() const { return (height / patch) * (width / patch); }
    int sequence() const { return patches() + cls; }
    int encoded() const { return patches() / 4 + 1; }
    int patch_dim() const { return 3 * patch * patch; }
    void validate() const {
        if (height <= 0 || height > 2048 || width <= 0 || width > 2048 ||
            patch <= 0 || patch > 16 || height % patch || width % (4 * patch) ||
            patch_dim() % 8 || patches() > 16384 || cls <= 0 || cls > 8 ||
            vision_dim <= 0 || vision_dim > 1280 || vision_dim % kVisionHead ||
            vision_ffn <= 0 || vision_ffn > 5120 || vision_ffn % 8 ||
            vision_layers <= 0 || vision_layers > 32 ||
            heads <= 0 || heads > 16 || dim != kTextHead * heads ||
            ffn <= 0 || ffn > 4096 || ffn % 32 || layers <= 0 || layers > 10 ||
            vocab <= 0 || vocab > 72256 || max_context <= 0 || max_context > 9000 ||
            eos < 0 || eos >= vocab || start < 0 || start >= vocab ||
            summary <= 0 || summary > cls)
            throw std::runtime_error("Unsupported Nemotron Parse geometry");
    }
};

struct Patch { int width, height, size, columns; };
struct Assemble { int cls, dim, n; };
struct Norm { int rows, dim, add_bias, out_half; float eps; };
struct Post { int n, dim, op; };
struct VisionAttention { int S, H, q_begin; float scale; };
struct Summary { int n, dim, cls; };
struct State {
    int position, prefix, limit, count, done, eos, force_eos, inspect, token;
    float penalty;
};
struct Embed { int dim; float scale; };
struct Gemv { int n, k, bias, op, head, escapes; };
struct Attention { int dim, heads, capacity, chunks, causal; };
struct Sample { int vocab; };

struct Linear {
    size_t w = 0, b = 0, q = 0, s = 0;
    int n = 0, k = 0, bf = -1;
    bool biased = false;
};
struct LayerNorm { size_t w, b; };
struct VisionLayer { LayerNorm ln1, ln2; Linear qkv, out, up, down; };
struct TextLayer { LayerNorm ln1, ln2, ln3; Linear qkv, self_out, kv, cross_q, cross_out, up, down; };

enum Kernel : unsigned {
    patches, assemble, norm, post, vision_attention, summary, to_half,
    embed, dec_norm, write_kv, split_attention, merge_attention, select, advance,
    gemv_half, gemv_q8, gemv_bf12, pack_bf12, vision_prepare, kernel_count
};

constexpr const char* kernel_names[kernel_count] = {
    "np_patches", "np_assemble", "np_norm", "np_post", "np_vision_attention",
    "np_summary", "np_to_half", "np_embed", "np_dec_norm", "np_write_kv",
    "np_split_attention", "np_merge_attention", "np_select", "np_advance",
    "np_gemv_half", "np_gemv_q8", "np_gemv_bf12", "np_pack_bf12", "np_vision_prepare",
};

template<class Gpu>
struct Model {
    using Buffer = typename Gpu::Buffer;
    Gpu& gpu;
    Config c;
    int capacity = 0;
    bool fixed_context = false;
    bool encoded = false;
    bool cross_ready = false;

    std::vector<VisionLayer> vision;
    std::vector<TextLayer> text;
    Linear patch, conv1, conv2, sum_proj, embedding;
    LayerNorm neck1{}, neck2{}, neck3{}, emb_norm{}, final_norm{};
    size_t cls = 0, pos = 0, indices = 0;

    Buffer pixels{}, patch_rows{}, residual{}, vh{}, qkv{}, packed_qkv{}, attn{}, ffn{}, projected{};
    Buffer features{}, output{}, summary_rows{}, neck_input{};
    Buffer cross_scratch{}, cross_cache{}, self_cache{}, partial{};
    Buffer state{}, prompt{}, tokens{}, seen{}, x{}, xn{}, q{}, f{}, logits{}, choices{};

    explicit Model(Gpu& device, Config config, int max_context) : gpu(device), c(config) {
        c.validate();
        fixed_context = max_context != 0;
        capacity = fixed_context ? max_context : std::min(c.max_context, 256);
        if (capacity <= 0 || capacity > c.max_context)
            throw std::runtime_error("Decoder context exceeds checkpoint capacity");
    }

    void bind_weights() {
        auto mat = [&](const std::string& p, int n, int k, bool bias = true, bool quant = false) {
            size_t count = size_t(n) * k;
            Linear m;
            m.w = gpu.require(p + ".w", count * 2);
            m.n = n;
            m.k = k;
            m.biased = bias;
            if (bias) m.b = gpu.require(p + ".b", size_t(n) * 4);
            if (quant) {
                m.q = gpu.require(p + ".q", count);
                m.s = gpu.require(p + ".s", count / 16);
            }
            return m;
        };
        auto ln = [&](const std::string& p, int d) {
            return LayerNorm{gpu.require(p + ".w", size_t(d) * 4),
                             gpu.require(p + ".b", size_t(d) * 4)};
        };
        const int v = c.vision_dim, d = c.dim, vf = c.vision_ffn, df = c.ffn;
        patch = mat("patch", v, c.patch_dim(), false);
        cls = gpu.require("cls", size_t(c.cls) * v * 4);
        pos = gpu.require("pos", size_t(c.patches()) * v * 4);
        indices = gpu.require("summary_indices", size_t(c.summary) * 4);
        conv1 = mat("conv1", d, v);
        conv2 = mat("conv2", d, 4 * d, false);
        sum_proj = mat("summary", d, c.summary * v);
        neck1 = ln("neck1", d);
        neck2 = ln("neck2", d);
        neck3 = ln("neck3", d);
        for (int i = 0; i < c.vision_layers; ++i) {
            const std::string p = "v." + std::to_string(i) + ".";
            vision.push_back({ln(p + "ln1", v), ln(p + "ln2", v),
                              mat(p + "qkv", 3 * v, v), mat(p + "out", v, v),
                              mat(p + "up", vf, v), mat(p + "down", v, vf)});
        }
        embedding = mat("embed", c.vocab, d, false, true);
        emb_norm = ln("embed_ln", d);
        final_norm = ln("final_ln", d);
        for (int i = 0; i < c.layers; ++i) {
            const std::string p = "d." + std::to_string(i) + ".";
            text.push_back({
                ln(p + "ln1", d), ln(p + "ln2", d), ln(p + "ln3", d),
                mat(p + "qkv", 3 * d, d, true, true),
                mat(p + "self_out", d, d, true, true), mat(p + "kv", 2 * d, d),
                mat(p + "cross_q", d, d, true, true),
                mat(p + "cross_out", d, d, true, true),
                mat(p + "up", df, d, true, true), mat(p + "down", d, df, true, true),
            });
        }
    }

    void allocate() {
        const size_t v = c.vision_dim, d = c.dim, n = c.sequence(), p = c.patches(), s = c.encoded();
        pixels = gpu.allocate(size_t(c.height) * c.width * 3 * 4, true);
        patch_rows = gpu.allocate(p * c.patch_dim() * 2);
        residual = gpu.allocate(n * v * 4);
        vh = gpu.allocate(n * v * 2);
        qkv = gpu.allocate(n * 3 * v * 4);
        packed_qkv = gpu.allocate(n * 3 * v * 2);
        attn = gpu.allocate(n * v * 2);
        ffn = gpu.allocate(n * c.vision_ffn * 2);
        projected = gpu.allocate(std::max({n * v, p * d, s * d}) * 4);
        features = gpu.allocate(p * d * 2);
        output = gpu.allocate(s * d * 4, true);
        neck_input = gpu.allocate(std::max(s * d, size_t(c.summary) * v) * 2);
        summary_rows = gpu.allocate(d * 4);
        cross_scratch = gpu.allocate(s * 2 * d * 4);
        cross_cache = gpu.allocate(c.layers * s * 2 * d * 2);
        self_cache = gpu.allocate(c.layers * size_t(capacity) * 2 * d * 2);
        partial = gpu.allocate(partial_bytes(capacity));
        state = gpu.allocate(sizeof(State), true);
        prompt = gpu.allocate(size_t(capacity) * 4, true);
        tokens = gpu.allocate(size_t(capacity) * 4, true);
        seen = gpu.allocate(size_t(c.vocab) * 4);
        x = gpu.allocate(d * 4);
        xn = gpu.allocate(d * 4);
        q = gpu.allocate(3 * d * 4);
        f = gpu.allocate(size_t(c.ffn) * 4);
        logits = gpu.allocate(size_t(c.vocab) * 4, true);
        choices = gpu.allocate(div_up(c.vocab, kThreads) * 8);
    }

    size_t partial_bytes(int length) const {
        return size_t(std::max(div_up(length, kSplit), div_up(c.encoded(), kSplit))) *
            c.heads * (kTextHead + 2) * 4;
    }

    void grow_context(int length) {
        if (length <= capacity) return;
        const int next = std::max(length, capacity * 2);
        gpu.reset_graphs();
        gpu.resize(self_cache, size_t(c.layers) * next * 2 * c.dim * 2);
        gpu.resize(partial, partial_bytes(next));
        gpu.resize(prompt, size_t(next) * 4, true);
        gpu.resize(tokens, size_t(next) * 4, true);
        capacity = next;
    }

    Buffer weight(size_t off) { return gpu.weight(off); }

    void multiply(Buffer input, const Linear& m, Buffer out, int rows, bool float_output,
                  bool interactive) {
        const int batch = interactive ? 384 : rows;
        for (int first = 0; first < rows; first += batch) {
            gpu.gemm(input.at(size_t(first) * m.k * 2), weight(m.w),
                     out.at(size_t(first) * m.n * (float_output ? 4 : 2)),
                     std::min(batch, rows - first), m.n, m.k, float_output);
            if (interactive) gpu.yield();
        }
    }

    void normalize(Buffer input, const LayerNorm& ln, Buffer out, int rows, int d,
                   float eps, bool half_output, const Linear* biased = nullptr) {
        gpu.run(norm, rows, 1, kThreads, input, weight(ln.w), weight(ln.b),
                weight(biased ? biased->b : 0), out,
                Norm{rows, d, biased != nullptr, half_output, eps});
    }

    void patch_page(const float* page, bool interactive) {
        const int p = c.patches(), v = c.vision_dim, k = c.patch_dim();
        gpu.upload(pixels, page, size_t(c.width) * c.height * 3 * 4);
        gpu.run(patches, div_up(p * k, kThreads), 1, kThreads, pixels, patch_rows,
                Patch{c.width, c.height, c.patch, c.width / c.patch});
        if (interactive) gpu.yield();
        multiply(patch_rows, patch, projected, p, true, interactive);
        gpu.run(assemble, div_up(c.sequence() * v, kThreads), 1, kThreads,
                projected, weight(cls), weight(pos), residual, Assemble{c.cls, v, p});
    }

    void vision_stack(bool interactive) {
        const int n = c.sequence(), v = c.vision_dim, f = c.vision_ffn;
        for (const auto& layer : vision) {
            normalize(residual, layer.ln1, vh, n, v, 1e-6f, true);
            multiply(vh, layer.qkv, qkv, n, true, interactive);
            gpu.run(vision_prepare, div_up(n * 3 * v / 4, kThreads), 1, kThreads,
                    qkv, weight(layer.qkv.b), packed_qkv, Post{n, v, 0});
            if (interactive) gpu.yield();
            const int qt = Gpu::query_tile;
            const int blocks = static_cast<int>(div_up(n, qt));
            const int batch = interactive ? 2 : blocks;
            for (int b = 0; b < blocks; b += batch) {
                gpu.run(vision_attention, std::min(batch, blocks - b), v / kVisionHead, Gpu::vision_threads,
                        packed_qkv, attn,
                        VisionAttention{n, v / kVisionHead, b * qt, 1.0f / std::sqrt(float(kVisionHead))});
                if (interactive) gpu.yield();
            }
            multiply(attn, layer.out, projected, n, true, interactive);
            gpu.run(post, div_up(n * v, kThreads), 1, kThreads, projected, weight(layer.out.b),
                    residual, Post{n * v, v, 0});
            normalize(residual, layer.ln2, vh, n, v, 1e-6f, true);
            multiply(vh, layer.up, ffn, n, false, interactive);
            gpu.run(post, div_up(n * f, kThreads), 1, kThreads, ffn, weight(layer.up.b),
                    ffn, Post{n * f, f, 1});
            if (interactive) gpu.yield();
            multiply(ffn, layer.down, projected, n, true, interactive);
            gpu.run(post, div_up(n * v, kThreads), 1, kThreads, projected, weight(layer.down.b),
                    residual, Post{n * v, v, 0});
        }
    }

    void encode_page(const float* page, float* result, bool interactive) {
        encoded = false;
        cross_ready = false;
        patch_page(page, interactive);
        vision_stack(interactive);
        const int p = c.patches(), n = c.encoded(), d = c.dim, v = c.vision_dim;
        const int spatial = n - 1;
        gpu.run(to_half, div_up(p * v, kThreads), 1, kThreads,
                residual.at(size_t(c.cls) * v * 4), weight(0), vh, Post{p * v, v, 2});
        multiply(vh, conv1, projected, p, true, interactive);
        normalize(projected, neck1, features, p, d, 1e-6f, true, &conv1);
        multiply(features, conv2, projected, spatial, true, interactive);
        normalize(projected, neck2, output, spatial, d, 1e-6f, false);
        gpu.run(summary, div_up(c.summary * v, kThreads), 1, kThreads, residual,
                weight(indices), neck_input, Summary{c.summary * v, v, c.cls});
        multiply(neck_input, sum_proj, summary_rows, 1, true, interactive);
        normalize(summary_rows, neck3, output.at(size_t(spatial) * d * 4), 1, d, 1e-6f, false, &sum_proj);
        gpu.finish();
        if (result) gpu.download(output, result, size_t(n) * d * 4);
        encoded = true;
        gpu.flush_tuning();
    }

    void project_cross_cache(bool interactive) {
        const int n = c.encoded(), d = c.dim;
        gpu.run(to_half, div_up(n * d, kThreads), 1, kThreads,
                output, weight(0), neck_input, Post{n * d, d, 2});
        for (int i = 0; i < c.layers; ++i) {
            const Linear& kv = text[i].kv;
            multiply(neck_input, kv, cross_scratch, n, true, interactive);
            gpu.run(to_half, div_up(n * 2 * d, kThreads), 1, kThreads, cross_scratch, weight(kv.b),
                    cross_cache.at(size_t(i) * n * 2 * d * 2), Post{n * 2 * d, 2 * d, 3});
            if (interactive) gpu.yield();
        }
        gpu.finish();
        gpu.flush_tuning();
    }

    std::vector<Linear*> quant_matrices() {
        std::vector<Linear*> result{&embedding};
        for (auto& layer : text) {
            result.insert(result.end(), {&layer.qkv, &layer.self_out, &layer.cross_q,
                                         &layer.cross_out, &layer.up, &layer.down});
        }
        return result;
    }

    void gemv(const Linear& m, Buffer input, Buffer out, int format, int op = 0, bool head = false) {
        int effective = format == 2 && m.bf < 0 ? 0 : format;
        Buffer a = weight(effective == 1 ? m.q : m.w), b = weight(m.s);
        Buffer ep = weight(0), ec = ep, ev = ep;
        int escapes = 0;
        if (effective == 2) gpu.bf_buffers(m.bf, a, b, ep, ec, ev, escapes);
        gpu.run(static_cast<Kernel>(gemv_half + effective), div_up(m.n, 16), 1, kThreads,
                state, input, a, b, ep, ec, ev, weight(m.b), out,
                Gemv{m.n, m.k, m.biased, op, head, escapes});
    }

    void decoder_ln(const LayerNorm& ln, Buffer input, Buffer out) {
        gpu.run(dec_norm, 1, 1, kThreads, state, input, weight(ln.w), weight(ln.b),
                out, Norm{1, c.dim, 0, 0, 1e-5f});
    }

    void attend(Buffer cache, Buffer query, Buffer out, int length, bool causal) {
        const int splits = static_cast<int>(div_up(length, kSplit));
        Attention a{c.dim, c.heads, length, splits, causal};
        gpu.run(split_attention, splits, c.heads, kThreads, state, query, cache, partial, a);
        gpu.run(merge_attention, c.heads, 1, kTextHead, state, partial, out, a);
    }

    // token: false while the prompt goes on after this step
    void step(int format, bool interactive = false, bool token = true) {
        if constexpr (Gpu::tiled_steps)
            if (gpu.step(*this, token)) return;
        const int d = c.dim, n = c.encoded();
        gpu.run(embed, div_up(d, kThreads), 1, kThreads, state, prompt, weight(embedding.w),
                seen, x, Embed{d, std::sqrt(float(d))});
        decoder_ln(emb_norm, x, x);
        for (int i = 0; i < c.layers; ++i) {
            const auto& layer = text[i];
            Buffer self = self_cache.at(size_t(i) * capacity * 2 * d * 2);
            Buffer cross = cross_cache.at(size_t(i) * n * 2 * d * 2);
            decoder_ln(layer.ln1, x, xn);
            gemv(layer.qkv, xn, q, format);
            gpu.run(write_kv, div_up(2 * d, kThreads), 1, kThreads, state, q, self, Embed{d, 0});
            attend(self, q, xn, capacity, true);
            gemv(layer.self_out, xn, x, format, 1);
            decoder_ln(layer.ln2, x, xn);
            gemv(layer.cross_q, xn, q, format);
            attend(cross, q, xn, n, false);
            gemv(layer.cross_out, xn, x, format, 1);
            decoder_ln(layer.ln3, x, xn);
            gemv(layer.up, xn, f, format, 2);
            gemv(layer.down, f, x, format, 1);
            if (interactive && (i + 1) % 2 == 0) gpu.yield();
        }
        decoder_ln(final_norm, x, xn);
        gemv(embedding, xn, logits, format, 0, true);
        gpu.run(select, div_up(c.vocab, kThreads), 1, kThreads, state, logits, seen, choices, Sample{c.vocab});
        gpu.run(advance, 1, 1, kThreads, state, choices, tokens, Sample{c.vocab});
    }

    int decode(const int* ids, int prefix, int count, float penalty, int format, bool interactive,
               bool graph, bool force_eos, int* generated, float* first_logits) {
        if (!encoded) throw std::runtime_error("Encode a page before decoding");
        if (!ids || prefix < 1 || prefix > c.max_context || count < 1 || count > c.max_context ||
            (fixed_context && count > capacity - prefix + 1) ||
            !std::isfinite(penalty) || penalty <= 0 || format < 0 || format > 2 ||
            (first_logits != nullptr && count != 1) || (!generated && !first_logits))
            throw std::runtime_error("Invalid decoder request or context capacity exceeded");
        for (int i = 0; i < prefix; ++i)
            if (ids[i] < 0 || ids[i] >= c.vocab) throw std::runtime_error("Decoder token out of range");

        grow_context(prefix + count - 1);
        if constexpr (Gpu::tiled_steps) gpu.arrange(*this, format);
        if (format == 2) gpu.prepare_bf12(quant_matrices());
        State initial{0, prefix, count, 0, 0, c.eos, force_eos, first_logits != nullptr, 0, penalty};
        gpu.upload(prompt, ids, size_t(prefix) * 4);
        gpu.upload(state, &initial, sizeof(initial));
        gpu.clear(seen, size_t(c.vocab) * 4);
        if (!cross_ready) {
            project_cross_cache(interactive);
            cross_ready = true;
        }
        for (int i = 0; i < prefix - 1; ++i) {
            step(format, interactive, false);
            if (interactive) gpu.yield();
        }
        gpu.finish();
        State current{};
        for (int offset = 0; offset < count && !current.done;) {
            const int batch = std::min(interactive ? 1 : kDecodeBatch * 4, count - offset);
            int i = 0;
            if (graph && first_logits && gpu.supports_graph()) {
                gpu.replay(format, [&] {
                    for (int j = 0; j < kDecodeBatch; ++j) step(format);
                });
                i = batch;
            } else if (graph && batch >= kDecodeBatch && gpu.supports_graph()) {
                for (; i + kDecodeBatch <= batch; i += kDecodeBatch)
                    gpu.replay(format, [&] {
                        for (int j = 0; j < kDecodeBatch; ++j) step(format);
                    });
            }
            for (; i < batch; ++i) step(format, interactive);
            gpu.finish();
            gpu.download(state, &current, sizeof(current));
            offset += batch;
        }
        if (generated) gpu.download(tokens, generated, size_t(current.count) * 4);
        if (first_logits) gpu.download(logits, first_logits, size_t(c.vocab) * 4);
        return current.count;
    }
};

}  // namespace nemotron
