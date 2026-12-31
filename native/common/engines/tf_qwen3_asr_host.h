// SPDX-License-Identifier: MIT
// Shared Qwen3-ASR execution schedule for Metal and CUDA.
#pragma once

#include "tf_packed_seq.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen3_asr {

constexpr int mel_bins = 128;
constexpr int chunk_frames = 100;
constexpr int window_tokens = 104;
constexpr int max_frames = 120000;
constexpr int text_head_dim = 128;
constexpr int audio_head_dim = 64;
constexpr int decode_tile = 128;
constexpr int graph_steps = 8;
constexpr float text_scale = 0.08838834764831845f;
constexpr float swiglu_scale = 0.125f;

inline int ceil_div(int n, int d) { return (n + d - 1) / d; }
inline int audio_rows(int frames) {
    return frames / chunk_frames * 13 + ceil_div(frames % chunk_frames, 8);
}

inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

struct Config {
    int audio_dim, audio_layers, audio_heads, audio_ffn, conv_channels;
    int dim, layers, heads, kv_heads, ffn, vocab, max_pos;
    int audio_start_id, audio_end_id, audio_token_id;
    float rms_eps;
    int q_dim() const { return heads * text_head_dim; }
    int kv_dim() const { return kv_heads * text_head_dim; }
    int qkv_dim() const { return q_dim() + 2 * kv_dim(); }
};

template <typename GetInt>
Config config_from(GetInt get, float eps) {
    Config c{
        get("audio_dim"), get("audio_layers"), get("audio_heads"), get("audio_ffn"),
        get("conv_channels"), get("dim"), get("layers"), get("heads"), get("kv_heads"),
        get("ffn"), get("vocab"), get("max_pos"), get("audio_start_id"),
        get("audio_end_id"), get("audio_token_id"), eps,
    };
    require(c.audio_heads > 0 && c.audio_heads <= 32 && c.audio_dim == 64 * c.audio_heads &&
            c.audio_layers > 0 && c.audio_layers <= 64 &&
            c.audio_ffn > 0 && c.audio_ffn <= 8192 && c.audio_ffn % 8 == 0 &&
            c.conv_channels > 0 && c.conv_channels <= 512 && c.conv_channels % 8 == 0 &&
            c.dim > 0 && c.dim <= 4096 && c.dim % 32 == 0 &&
            c.ffn > 0 && c.ffn <= 8192 && c.ffn % 32 == 0 &&
            c.heads > 0 && c.heads <= 32 && c.kv_heads > 0 && c.heads % c.kv_heads == 0 &&
            c.heads / c.kv_heads <= 4 && c.layers > 0 && c.layers <= 64 &&
            c.max_pos > 0 && c.max_pos <= 65536 && c.vocab > 0 && c.vocab <= 262144 &&
            c.audio_start_id >= 0 && c.audio_start_id < c.vocab &&
            c.audio_end_id >= 0 && c.audio_end_id < c.vocab &&
            c.audio_token_id >= 0 && c.audio_token_id < c.vocab &&
            c.audio_start_id != c.audio_end_id && c.audio_start_id != c.audio_token_id &&
            c.audio_end_id != c.audio_token_id && std::isfinite(c.rms_eps) && c.rms_eps > 0,
            "Unsupported Qwen3-ASR geometry");
    return c;
}

struct DispatchSize {
    unsigned x, y = 1, z = 1;
    DispatchSize(int x_in, int y_in = 1, int z_in = 1)
        : x(static_cast<unsigned>(x_in)), y(static_cast<unsigned>(y_in)), z(static_cast<unsigned>(z_in)) {}
};

#define ASR_KERNELS(X) \
    X(mel_stft) X(mel_max_stage1) X(mel_max_stage2) X(mel_norm_inplace) \
    X(mel_col) X(conv_col) X(conv_gather) X(bias_half) X(bias_float) X(audio_position) \
    X(layernorm) X(audio_qkv) X(audio_flash) X(embed_rows) X(rmsnorm_f16) \
    X(prefill_rope) X(text_flash) X(swiglu_f16) X(dec_embed) X(decode_rope) \
    X(dec_attn_split) X(dec_attn_merge) X(sample) X(pack_bf12)

enum class Kernel {
#define ASR_KERNEL_ENUM(name) name,
    ASR_KERNELS(ASR_KERNEL_ENUM)
#undef ASR_KERNEL_ENUM
    count
};

inline constexpr const char* kernel_names[] = {
#define ASR_KERNEL_NAME(name) "asr_" #name,
    ASR_KERNELS(ASR_KERNEL_NAME)
#undef ASR_KERNEL_NAME
};
#undef ASR_KERNELS

struct AsrState {
    int pos, step, max_steps, done, cur_tok, max_pos, n_eos;
    int eos[4];
    int do_sample, top_k;
    float temperature, top_p;
    uint32_t seed_lo, seed_hi;
    float rms_eps;
};
static_assert(sizeof(AsrState) == 72);

struct AsrMelParams { int n_samples, right_pad, n_frames, n_mels; };
struct AsrConv { int height, width, channels, start, frames; };
struct AsrGather { int width, channels, rows; };
struct AsrBias { int rows, dim, gelu; };
struct AsrAttention { int start, length, heads, kv_heads, stride; float scale; };
struct AsrQkv { int rows, heads, kv_heads, stride; float eps; };
struct AsrNormParams { int M, D; float eps; };
struct AsrRowsParams { int T, D, n_audio, vocab; };
struct AsrActParams { int M, F; float out_scale; };
struct AsrGemvParams { int N, K, n_esc, pad; };
struct AsrDecAttnParams { int H, KVH, max_pos, max_chunks; float scale; };
struct AsrSampleParams { int vocab, steps_cap; };

struct Matrix {
    size_t f16, q8, s8, q4, s4;
    int rows, cols, bf12 = -1;
    float dense = 0;  // not 0: the backend has the FP16 weights packed, divided by this
};

struct Linear { size_t w, b; };
struct Norm { size_t w, b; };
struct AudioLayer { Norm in, post; Linear qkv, out, fc1, fc2; };
struct TextLayer { size_t in, post, q_norm, k_norm; Matrix qkv, out, gu, down; };

template <typename Backend>
class Engine {
    using Buffer = typename Backend::Buffer;
    using View = typename Backend::View;

    std::array<size_t, 6> frontend{};
    std::array<Linear, 3> conv{};
    size_t conv_out = 0, pos = 0;
    Norm audio_norm{};
    Linear proj1{}, proj2{};
    std::vector<AudioLayer> audio_layers;
    std::vector<TextLayer> text_layers;
    size_t embed = 0, norm = 0, rope = 0;
    Matrix head{};
    Buffer pcm_buf{}, mel_buf{}, mel_part{}, mel_max{};
    Buffer cols{}, conv_fp32{}, conv_fp16{}, conv_rows{};
    Buffer audio{}, audio_res{}, audio_normed{}, audio_qkv_buf{}, aq{}, ak{}, av{}, aa{}, af{}, aact{};
    Buffer ids{}, res{}, xn{}, qkv_buf{}, q{}, attn{}, gu{}, act{}, kc{}, vc{};
    Buffer state{}, dx{}, dqkv{}, dq{}, da{}, dact{}, logits{}, part{}, tokens{};
    int stored_audio_rows = 0, last_pos = -1, max_chunks = 0;
    bool logits_ready = false, bf12_attempted = false, dense_attempted = false;

    View v(const Buffer& b, size_t offset = 0) { return gpu.view(b, offset); }
    View w(size_t offset) { return gpu.weight(offset); }

    void alloc(Buffer& buffer, size_t count, size_t size) { gpu.reserve(buffer, count * size); }

    template <typename... Args>
    void linear_grid(Kernel kernel, int n, Args... args) {
        gpu.run(kernel, {ceil_div(n, 256)}, {256}, args...);
    }

    void add_bias(View dst, size_t bias, int rows, int dim) {
        linear_grid(Kernel::bias_float, rows * dim, dst, w(bias), AsrBias{rows, dim, 0});
    }

    void gelu(View in, View out, size_t bias, int rows, int dim) {
        linear_grid(Kernel::bias_half, rows * dim, in, w(bias), out, AsrBias{rows, dim, 1});
    }

    void ln(View in, View out, const Norm& n, int rows) {
        gpu.run(Kernel::layernorm, {rows}, {128}, in, w(n.w), w(n.b), out,
                AsrNormParams{rows, cfg.audio_dim, 1e-5f});
    }

    void rms(size_t weight, int rows) {
        gpu.run(Kernel::rmsnorm_f16, {rows}, {128}, v(res), w(weight), v(xn),
                AsrNormParams{rows, cfg.dim, cfg.rms_eps});
    }

    void mm(View in, size_t weight, View out, int m, int n, int k,
            bool fp32 = true, bool add = false, float alpha = 1) {
        gpu.gemm(in, w(weight), out, m, n, k, fp32, add, alpha);
    }

    void flash(View query, View keys, View values, View out, const AsrAttention& p, bool causal) {
        gpu.run(causal ? Kernel::text_flash : Kernel::audio_flash,
                {ceil_div(p.length, Backend::query_tile), p.heads}, {64},
                query, keys, values, out, p);
    }

    void make_mel(const float* pcm, int samples, int pad) {
        int frames = (samples + pad) / 160;
        int n = frames * mel_bins;
        int partials = std::min(ceil_div(n, 256), 256);
        alloc(pcm_buf, samples, 4);
        alloc(mel_buf, n, 4);
        alloc(mel_part, partials, 4);
        alloc(mel_max, 1, 4);
        gpu.upload(v(pcm_buf), pcm, size_t(samples) * 4);
        gpu.run(Kernel::mel_stft, {frames}, {256}, v(pcm_buf), w(frontend[0]), w(frontend[1]),
                w(frontend[2]), w(frontend[3]), w(frontend[4]), w(frontend[5]), v(mel_buf),
                AsrMelParams{samples, pad, frames, mel_bins});
        gpu.run(Kernel::mel_max_stage1, {partials}, {256}, v(mel_buf), v(mel_part), n);
        gpu.run(Kernel::mel_max_stage2, {1}, {256}, v(mel_part), v(mel_max), partials);
        linear_grid(Kernel::mel_norm_inplace, n, v(mel_buf), v(mel_max), n);
        gpu.pace();
    }

    void convolution(int frames, int rows) {
        int channels = cfg.conv_channels, width = std::min(frames, chunk_frames);
        int pixels = 64 * ceil_div(width, 2);
        int second_pixels = 32 * ceil_div(width, 4);
        const int col_elements = std::max(pixels * 16, second_pixels * 9 * channels);
        alloc(cols, col_elements, 2);
        alloc(conv_fp32, std::max(pixels * channels, 13 * cfg.audio_dim), 4);
        alloc(conv_fp16, size_t(pixels) * channels, 2);
        alloc(conv_rows, size_t(13) * channels * 16, 2);
        alloc(audio_res, size_t(rows) * cfg.audio_dim, 4);
        for (int start = 0, offset = 0; start < frames; start += chunk_frames, offset += 13) {
            int nh = mel_bins, nw = width;
            for (int i = 0; i < 3; ++i) {
                int cin = i == 0 ? 1 : channels;
                int cols_n = i == 0 ? 16 : 9 * cin;
                int m = ceil_div(nh, 2) * ceil_div(nw, 2);
                AsrConv p{nh, nw, cin, start, frames};
                if (i == 0) {
                    linear_grid(Kernel::mel_col, m * cols_n, v(mel_buf), v(cols), p);
                } else {
                    linear_grid(Kernel::conv_col, m * cols_n / 4, v(conv_fp16), v(cols), p);
                }
                mm(v(cols), conv[i].w, v(conv_fp32), m, channels, cols_n);
                gelu(v(conv_fp32), v(conv_fp16), conv[i].b, m, channels);
                nh = ceil_div(nh, 2);
                nw = ceil_div(nw, 2);
                gpu.pace();
            }
            int valid = std::min(nw, rows - offset);
            linear_grid(Kernel::conv_gather, valid * channels * 16, v(conv_fp16), v(conv_rows),
                        AsrGather{nw, channels, valid});
            mm(v(conv_rows), conv_out, v(conv_fp32), valid, cfg.audio_dim, 16 * channels);
            linear_grid(Kernel::audio_position, valid * cfg.audio_dim, v(conv_fp32), w(pos),
                        v(audio_res, size_t(offset) * cfg.audio_dim * 4), valid * cfg.audio_dim);
        }
    }

    void encode_mel(int frames, float* out) {
        int rows = audio_rows(frames), d = cfg.audio_dim, f = cfg.audio_ffn, h = cfg.audio_heads;
        std::vector<int32_t> cu{0};
        for (int i = window_tokens; i < rows; i += window_tokens) cu.push_back(i);
        cu.push_back(rows);
        std::string error;
        bool ok = tfcommon::check_cu_seqlens(cu.data(), int(cu.size()) - 1, window_tokens, error);
        require(ok, error);
        convolution(frames, rows);
        alloc(audio, size_t(rows) * cfg.dim, 4);
        alloc(audio_normed, size_t(rows) * d, 2);
        alloc(audio_qkv_buf, size_t(rows) * d * 3, 4);
        for (Buffer* b : {&aq, &ak, &av, &aa}) alloc(*b, size_t(rows) * d, 2);
        alloc(af, size_t(rows) * std::max(d, f), 4);
        alloc(aact, size_t(rows) * std::max(d, f), 2);
        for (const AudioLayer& l : audio_layers) {
            ln(v(audio_res), v(audio_normed), l.in, rows);
            mm(v(audio_normed), l.qkv.w, v(audio_qkv_buf), rows, 3 * d, d);
            gpu.run(Kernel::audio_qkv, {ceil_div(3 * d / 4, 64), ceil_div(rows, 4)}, {64, 4},
                    v(audio_qkv_buf), w(l.qkv.b), v(aq), v(ak), v(av), AsrQkv{rows, h, h, rows, 0});
            for (size_t i = 1; i < cu.size(); ++i) {
                flash(v(aq), v(ak), v(av), v(aa),
                      AsrAttention{cu[i - 1], cu[i] - cu[i - 1], h, h, rows, 0.125f}, false);
            }
            mm(v(aa), l.out.w, v(audio_res), rows, d, d, true, true);
            add_bias(v(audio_res), l.out.b, rows, d);
            ln(v(audio_res), v(audio_normed), l.post, rows);
            mm(v(audio_normed), l.fc1.w, v(af), rows, f, d);
            gelu(v(af), v(aact), l.fc1.b, rows, f);
            mm(v(aact), l.fc2.w, v(audio_res), rows, d, f, true, true);
            add_bias(v(audio_res), l.fc2.b, rows, d);
            gpu.pace();
        }
        ln(v(audio_res), v(audio_normed), audio_norm, rows);
        mm(v(audio_normed), proj1.w, v(af), rows, d, d);
        gelu(v(af), v(aact), proj1.b, rows, d);
        mm(v(aact), proj2.w, v(audio), rows, cfg.dim, d);
        add_bias(v(audio), proj2.b, rows, cfg.dim);
        if (out) gpu.download(out, v(audio), size_t(rows) * cfg.dim * 4);
        gpu.finish();
        gpu.flush_cache();
        stored_audio_rows = rows;
    }

    void ensure_bf12() {
        if (bf12_attempted) return;
        std::vector<Matrix*> matrices{&head};
        for (auto& layer : text_layers) {
            for (Matrix* m : {&layer.qkv, &layer.out, &layer.gu, &layer.down}) matrices.push_back(m);
        }
        gpu.build_bf12(matrices);
        bf12_attempted = true;
    }

    // Whether decode_step(0) runs on packed weights, which it then makes.
    bool dense() {
        if constexpr (Backend::packs_dense) {
            if (!dense_attempted && cfg.heads == 2 * cfg.kv_heads) {
                std::vector<Matrix*> matrices{&head}, gates;
                for (auto& layer : text_layers) {
                    for (Matrix* m : {&layer.qkv, &layer.out, &layer.down}) matrices.push_back(m);
                    gates.push_back(&layer.gu);
                }
                gpu.build_dense(matrices, gates);
                dense_attempted = true;
            }
            return head.dense != 0;
        }
        return false;
    }

    void gemv(const Matrix& m, int fmt, int epi, View in, size_t scale, View out, int n) {
        auto parts = gpu.planes(m, fmt);
        gpu.run_gemv(parts.format, epi, {ceil_div(n, 16)}, {128}, v(state), in, w(scale),
                     parts.w0, parts.w1, parts.ep, parts.ec, parts.ev, out,
                     AsrGemvParams{n, m.cols, parts.escapes, 0});
    }

    void decode_step(int fmt) {
        const bool packed = fmt == 0 && dense();
        linear_grid(Kernel::dec_embed, cfg.dim, v(state), w(embed), v(dx), cfg.dim);
        size_t pitch = size_t(cfg.kv_dim()) * capacity * 2;
        AsrQkv params{1, cfg.heads, cfg.kv_heads, capacity, cfg.rms_eps};
        AsrDecAttnParams ap{cfg.heads, cfg.kv_heads, capacity, max_chunks, text_scale};
        for (int i = 0; i < cfg.layers; ++i) {
            const TextLayer& l = text_layers[i];
            auto k = v(kc, i * pitch), value = v(vc, i * pitch);
            auto rotate = [&] {
                gpu.run(Kernel::decode_rope, {cfg.heads + 2 * cfg.kv_heads}, {32},
                        v(state), v(dqkv), w(rope), w(l.q_norm), w(l.k_norm), v(dq), k, value, params);
            };
            if constexpr (Backend::packs_dense) {
                if (packed) {
                    gpu.dense_normed(v(state), v(dx), w(l.in), l.qkv, 0, v(dqkv));
                    rotate();
                    gpu.dense_attention(v(state), v(dq), k, value, v(part), v(da), ap);
                    gpu.dense_project(v(state), v(da), l.out, 1, v(dx));
                    gpu.dense_normed(v(state), v(dx), w(l.post), l.gu, 2, v(dact));
                    gpu.dense_project(v(state), v(dact), l.down, 1, v(dx));
                    continue;
                }
            }
            gemv(l.qkv, fmt, 0, v(dx), l.in, v(dqkv), cfg.qkv_dim());
            rotate();
            gpu.run(Kernel::dec_attn_split, {max_chunks, cfg.kv_heads}, {128},
                    v(state), v(dq), k, value, v(part), ap);
            gpu.run(Kernel::dec_attn_merge, {cfg.heads}, {128}, v(state), v(part), v(da), ap);
            gemv(l.out, fmt, 1, v(da), 0, v(dx), cfg.dim);
            gemv(l.gu, fmt, 2, v(dx), l.post, v(dact), cfg.ffn);
            gemv(l.down, fmt, 1, v(dact), 0, v(dx), cfg.dim);
            if ((i + 1) % 4 == 0) gpu.pace();
        }
        if constexpr (Backend::packs_dense) {
            if (packed) {
                gpu.dense_head(v(state), v(dx), w(norm), head, v(logits));
                return;
            }
        }
        gemv(head, fmt, 0, v(dx), norm, v(logits), cfg.vocab);
    }

    void sample() {
        gpu.run(Kernel::sample, {1}, {1024}, v(state), v(logits), v(tokens),
                AsrSampleParams{cfg.vocab, capacity});
    }

    void reset() { last_pos = -1; logits_ready = false; }

public:
    Backend& gpu;
    Config cfg;
    int capacity = 0;

    Engine(Backend& backend, Config c, int max_ctx) : gpu(backend), cfg(c), capacity(max_ctx) {
        require(max_ctx > 0 && max_ctx <= cfg.max_pos, "Invalid KV-cache capacity");
        auto bind = [&](const std::string& name, size_t count, size_t item) {
            return gpu.offset(name, count * item);
        };
        auto linear = [&](const std::string& name, int n, int k) {
            return Linear{bind(name + "_w", size_t(n) * k, 2), bind(name + "_b", n, 4)};
        };
        auto norm_pair = [&](const std::string& name, int n) {
            return Norm{bind(name + "_w", n, 4), bind(name + "_b", n, 4)};
        };
        auto matrix = [&](const std::string& name, int n, int k) {
            size_t count = size_t(n) * k;
            return Matrix{bind(name, count, 2), bind(name + ".q8", count, 1),
                          bind(name + ".s8", count / 32, 2), bind(name + ".q4", count / 2, 1),
                          bind(name + ".s4", count / 32, 2), n, k};
        };
        frontend = {bind("f.hann", 400, 4), bind("f.mel", mel_bins * 201, 4),
                    bind("f.dft_cos", 400, 4), bind("f.dft_sin", 400, 4),
                    bind("f.tw_cos", 400, 4), bind("f.tw_sin", 400, 4)};
        int d = cfg.audio_dim, cch = cfg.conv_channels;
        for (int i = 0; i < 3; ++i) {
            conv[i] = linear("a.conv" + std::to_string(i + 1), cch, i == 0 ? 16 : 9 * cch);
        }
        conv_out = bind("a.conv_out", size_t(d) * cch * 16, 2);
        pos = bind("a.pos", 13 * d, 4);
        audio_norm = norm_pair("a.ln", d);
        proj1 = linear("a.proj1", d, d);
        proj2 = linear("a.proj2", cfg.dim, d);
        for (int i = 0; i < cfg.audio_layers; ++i) {
            std::string p = "a." + std::to_string(i) + ".";
            audio_layers.push_back({norm_pair(p + "ln1", d), norm_pair(p + "ln2", d),
                                    linear(p + "qkv", 3 * d, d), linear(p + "o", d, d),
                                    linear(p + "fc1", cfg.audio_ffn, d),
                                    linear(p + "fc2", d, cfg.audio_ffn)});
        }
        d = cfg.dim;
        embed = bind("t.embed", size_t(cfg.vocab) * d, 2);
        head = matrix("t.head", cfg.vocab, d);
        norm = bind("t.norm", d, 4);
        rope = bind("t.rope", size_t(cfg.max_pos) * text_head_dim, 4);
        for (int i = 0; i < cfg.layers; ++i) {
            std::string p = "t." + std::to_string(i) + ".";
            text_layers.push_back({bind(p + "in_norm", d, 4), bind(p + "post_norm", d, 4),
                                   bind(p + "q_norm", text_head_dim, 4), bind(p + "k_norm", text_head_dim, 4),
                                   matrix(p + "qkv_w", cfg.qkv_dim(), d), matrix(p + "o_w", d, cfg.q_dim()),
                                   matrix(p + "gu_w", 2 * cfg.ffn, d), matrix(p + "down_w", d, cfg.ffn)});
        }
        max_chunks = ceil_div(capacity, decode_tile);
        size_t kv_count = size_t(cfg.layers) * capacity * cfg.kv_dim();
        alloc(kc, kv_count, 2);
        alloc(vc, kv_count, 2);
        alloc(state, sizeof(AsrState), 1);
        alloc(dx, d, 4);
        alloc(dqkv, cfg.qkv_dim(), 4);
        alloc(dq, cfg.q_dim(), 4);
        alloc(da, cfg.q_dim(), 4);
        alloc(dact, cfg.ffn, 4);
        alloc(logits, cfg.vocab, 4);
        alloc(tokens, capacity, 4);
        alloc(part, size_t(cfg.heads) * max_chunks * (text_head_dim + 2), 4);
        alloc(audio, 1, 4);
    }

    void features(const float* pcm, int samples, int right_pad, float* out, bool interactive) {
        require(pcm && out && samples >= 160 && right_pad >= 0 &&
                int64_t(samples) + right_pad <= int64_t(max_frames) * 160, "Invalid PCM input or padding");
        gpu.begin(interactive);
        make_mel(pcm, samples, right_pad);
        gpu.download(out, v(mel_buf), size_t((samples + right_pad) / 160) * mel_bins * 4);
        gpu.finish();
    }

    void encode(const float* pcm, int samples, float* out, bool interactive) {
        require(pcm && samples >= 160 && samples <= max_frames * 160, "Invalid PCM input");
        clear_audio();
        gpu.begin(interactive);
        make_mel(pcm, samples, 0);
        encode_mel(samples / 160, out);
    }

    void encode_features(const float* mel, int frames, float* out, bool interactive) {
        require(mel && frames > 0 && frames <= max_frames, "Invalid mel input");
        clear_audio();
        gpu.begin(interactive);
        size_t count = size_t(frames) * mel_bins;
        alloc(mel_buf, count, 4);
        gpu.upload(v(mel_buf), mel, count * 4);
        encode_mel(frames, out);
    }

    void clear_audio() { stored_audio_rows = 0; reset(); }

    void prefill(const int* prompt, int rows, float* out, bool interactive) {
        require(prompt && rows > 0 && rows <= capacity, "Invalid prompt length");
        reset();
        std::vector<int> source(prompt, prompt + rows);
        int used = 0;
        for (int& token : source) {
            require(token >= 0 && token < cfg.vocab, "Prompt token is outside the vocabulary");
            if (token == cfg.audio_token_id) token = -1 - used++;
        }
        require(used == stored_audio_rows, "Prompt audio span must match the encoded audio rows");
        int d = cfg.dim, f = cfg.ffn;
        alloc(ids, rows, 4);
        alloc(res, size_t(rows) * d, 4);
        alloc(xn, size_t(rows) * d, 2);
        alloc(qkv_buf, size_t(rows) * cfg.qkv_dim(), 4);
        alloc(q, size_t(rows) * cfg.q_dim(), 2);
        alloc(attn, size_t(rows) * cfg.q_dim(), 2);
        alloc(gu, size_t(rows) * 2 * f, 2);
        alloc(act, size_t(rows) * f, 2);
        gpu.begin(interactive);
        gpu.upload(v(ids), source.data(), size_t(rows) * 4);
        gpu.run(Kernel::embed_rows, {ceil_div(d / 4, 64), ceil_div(rows, 4)}, {64, 4},
                v(ids), w(embed), v(audio), v(res), AsrRowsParams{rows, d, stored_audio_rows, cfg.vocab});
        size_t pitch = size_t(cfg.kv_dim()) * capacity * 2;
        for (int i = 0; i < cfg.layers; ++i) {
            const auto& l = text_layers[i];
            auto keys = v(kc, i * pitch), values = v(vc, i * pitch);
            rms(l.in, rows);
            mm(v(xn), l.qkv.f16, v(qkv_buf), rows, cfg.qkv_dim(), d);
            gpu.run(Kernel::prefill_rope, {(cfg.heads + 2 * cfg.kv_heads) * rows}, {32},
                    v(qkv_buf), w(rope), w(l.q_norm), w(l.k_norm), v(q), keys, values,
                    AsrQkv{rows, cfg.heads, cfg.kv_heads, capacity, cfg.rms_eps});
            flash(v(q), keys, values, v(attn),
                  AsrAttention{0, rows, cfg.heads, cfg.kv_heads, capacity, text_scale}, true);
            mm(v(attn), l.out.f16, v(res), rows, d, cfg.q_dim(), true, true);
            rms(l.post, rows);
            mm(v(xn), l.gu.f16, v(gu), rows, 2 * f, d, false);
            gpu.run(Kernel::swiglu_f16, {ceil_div(f / 4, 64), ceil_div(rows, 4)}, {64, 4},
                    v(gu), v(act), AsrActParams{rows, f, swiglu_scale});
            mm(v(act), l.down.f16, v(res), rows, d, f, true, true, 1 / swiglu_scale);
            gpu.pace();
        }
        AsrState init{};
        init.rms_eps = cfg.rms_eps;
        gpu.upload(v(state), &init, sizeof(init));
        gemv(head, 0, 0, v(res, size_t(rows - 1) * d * 4), norm, v(logits), cfg.vocab);
        if (out) gpu.download(out, v(logits), size_t(cfg.vocab) * 4);
        gpu.finish();
        gpu.flush_cache();
        last_pos = rows - 1;
        logits_ready = true;
    }

    void step(int token, int fmt, float* out) {
        require(last_pos >= 0 && last_pos + 1 < capacity, "Decode needs a prefill and free KV space");
        require(token >= 0 && token < cfg.vocab && fmt >= 0 && fmt <= 3 && out, "Invalid decode arguments");
        int next = last_pos + 1;
        reset();
        if (fmt == 2) ensure_bf12();
        AsrState init{};
        init.pos = next;
        init.cur_tok = token;
        init.rms_eps = cfg.rms_eps;
        gpu.begin(false);
        gpu.upload(v(state), &init, sizeof(init));
        decode_step(fmt);
        gpu.download(out, v(logits), size_t(cfg.vocab) * 4);
        gpu.finish();
        last_pos = next;
        logits_ready = true;
    }

    void last_logits(float* out) {
        require(logits_ready && out, "No logits are available");
        gpu.begin(false);
        gpu.download(out, v(logits), size_t(cfg.vocab) * 4);
        gpu.finish();
    }

    void bf12_stats(int* out) {
        require(out != nullptr, "Missing BF12 stats buffer");
        out[0] = 0;
        out[1] = 1 + 4 * cfg.layers;
        out[2] = 0;
        auto count = [&](const Matrix& m) {
            if (m.bf12 >= 0) {
                ++out[0];
                out[2] += gpu.planes(m, 2).escapes;
            }
        };
        count(head);
        for (const auto& layer : text_layers) {
            for (const Matrix* m : {&layer.qkv, &layer.out, &layer.gu, &layer.down}) count(*m);
        }
    }

    int generate(int fmt, AsrState init, bool interactive, bool graph, int* out) {
        require(logits_ready && last_pos >= 0, "Generation needs a prefill or decode step");
        require(out && fmt >= 0 && fmt <= 3 && init.max_steps > 0 &&
                init.max_steps <= capacity - last_pos && init.n_eos >= 0 && init.n_eos <= 4 &&
                init.top_k >= 0 && init.top_k <= 64 && init.top_p > 0 && init.top_p <= 1 &&
                init.temperature > 0 && std::isfinite(init.temperature),
                "Invalid sampling parameters or insufficient KV space");
        for (int i = 0; i < init.n_eos; ++i) {
            require(init.eos[i] >= 0 && init.eos[i] < cfg.vocab, "EOS token is outside the vocabulary");
        }
        init.pos = last_pos;
        init.rms_eps = cfg.rms_eps;
        init.max_pos = capacity;
        reset();
        if (fmt == 2) ensure_bf12();
        gpu.begin(interactive);
        gpu.upload(v(state), &init, sizeof(init));
        sample();
        gpu.pace();
        int remaining = init.max_steps - 1;
        AsrState result{};
        auto next = [&] { decode_step(fmt); sample(); };
        if constexpr (Backend::packs_dense) {
            if (fmt == 0 && dense() && remaining > 0) {
                const bool greedy = !init.do_sample;
                gpu.dense_steps(graph, greedy, remaining, v(state), result, [&] {
                    decode_step(fmt);
                    if (greedy) gpu.dense_pick(v(state), v(tokens), AsrSampleParams{cfg.vocab, capacity});
                    else sample();
                });
                remaining = 0;
            }
        }
        while (remaining > 0) {
            int batch = std::min(remaining, graph_steps);
            gpu.replay(graph && batch == graph_steps, fmt, batch, next);
            gpu.download(&result, v(state), sizeof(result));
            gpu.finish();
            remaining -= batch;
            if (result.done || remaining == 0) break;
            gpu.begin(interactive);
        }
        if (init.max_steps == 1) {
            gpu.download(&result, v(state), sizeof(result));
            gpu.finish();
        }
        require(result.step > 0 && result.step <= init.max_steps, "Invalid GPU decoder state");
        gpu.begin(false);
        gpu.download(out, v(tokens), size_t(result.step) * 4);
        gpu.finish();
        logits_ready = true;
        return result.step;
    }
};

}  // namespace qwen3_asr
