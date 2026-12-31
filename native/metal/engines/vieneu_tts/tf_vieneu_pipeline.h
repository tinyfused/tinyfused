// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace vieneu {

constexpr int width = 768, books = 16, vocab = 419, codes = 1024;
constexpr int context = 1024, frame_values = 7680;
constexpr int semantic_layers = 12, depth_positions = 17;
constexpr int codec_dim = 256, codec_max_frames = 1024;
constexpr int max_rows = codec_max_frames * 32;

struct Rows { int count, width, mode, start; };
struct Norm { int rows, dim, layer_norm, half_output; float eps; };
struct Project { int rows, dim, heads, kv_heads, rope, base, dynamic; };
struct Attend { int rows, heads, kv_heads, dim, window, base, dynamic; };
struct Gemv { int n, k, format, epi; };
struct Sample { int slot, greedy, top_k, teacher; float temperature, top_p; };
struct Stage { int in, out, layers, patch, rate, seconds; };
constexpr Stage stages[] = {
    {192, 768, 4, 4, 50, 10}, {384, 768, 2, 2, 100, 8},
    {384, 768, 2, 2, 200, 6}, {384, 240, 4, 2, 400, 4},
};

template <typename View>
struct Matrix {
    View f, q, scale, hi, lo, ptr, col, val;
    int n = 0, k = 0;
};

template <typename View>
struct Layer {
    Matrix<View> qkv, o, ff, down;
    View n1, n2, qn, kn, b1, b2, s1, s2;
};

template <typename GPU>
class Pipeline {
    using V = typename GPU::View;
    using M = Matrix<V>;
    using L = Layer<V>;

public:
    GPU gpu;
    int acoustic_layers = 0, channels = 0;
    bool speaker = false;
    int position = 0;

    void bind() {
        acoustic_layers = gpu.setting("acoustic_layers");
        channels = gpu.setting("codec_channels");
        const int use_speaker = gpu.setting("speaker");
        if ((acoustic_layers != 1 && acoustic_layers != 2) ||
            (channels != 1 && channels != 2) || (use_speaker != 0 && use_speaker != 1))
            throw std::runtime_error("Unsupported VieNeu weight layout");
        speaker = use_speaker != 0;
        zero = gpu.alloc(width * sizeof(float));
        std::array<float, width> zeros{};
        gpu.upload(zero, zeros.data(), sizeof(zeros));
        text = matrix("text", vocab, width, true);
        for (int i = 0; i < books; ++i)
            audio[i] = matrix("audio." + std::to_string(i), codes, width, true);
        // Embedding rows are consecutive in the binary only within each codebook.
        // The shader reads a compact array of offsets into the mapped weight blob.
        std::array<uint64_t, books> offsets{};
        for (int c = 0; c < books; ++c) offsets[c] = gpu.offset(audio[c].f);
        book_offsets = gpu.alloc(sizeof(offsets));
        gpu.upload(book_offsets, offsets.data(), sizeof(offsets));
        tnorm = vec("t.norm", width);
        anorm = vec("a.norm", width);
        slots = vec("a.slots", depth_positions * width);
        rope = vec("rope", 32768 * 64);
        if (speaker) {
            spk_w = matrix("speaker.w", width, 192);
            spk_b = vec("speaker.b", width);
            spk_n = vec("speaker.n", width);
            spk_nb = vec("speaker.nb", width);
        }
        for (int i = 0; i < semantic_layers; ++i) {
            semantic[i] = layer("t." + std::to_string(i), width, 64, 1280, 3072, false);
            semantic_k[i] = gpu.alloc(context * 256 * 2);
            semantic_v[i] = gpu.alloc(context * 256 * 2);
        }
        for (int i = 0; i < acoustic_layers; ++i) {
            depth[i] = layer("a." + std::to_string(i), width, 96, 2304, 2048, false);
            depth_k[i] = gpu.alloc(depth_positions * width * 2);
            depth_v[i] = gpu.alloc(depth_positions * width * 2);
        }
        codec_books = vec("c.books", books * codes * 8);
        codec_weights = vec("c.weights", books * 512 * 8);
        codec_biases = vec("c.biases", books * 512);
        codec_proj = matrix("c.qweight", width, 512, false, true);
        codec_bias = vec("c.qbias", width);
        for (int stage = 0; stage < 4; ++stage) {
            const Stage& s = stages[stage];
            const std::string name = "c." + std::to_string(stage);
            codec_in[stage] = matrix(name + ".in", codec_dim, s.in, false, true);
            codec_out[stage] = matrix(name + ".out", s.out, codec_dim, false, true);
            for (int j = 0; j < s.layers; ++j)
                codec[stage][j] = layer(name + "." + std::to_string(j), codec_dim, 64, 768, 1024, true);
        }

        // Separate workspaces let a graph keep stable addresses while codec
        // buffers grow with the number of frames independently.
        alloc_work(language, context, width, 6144, 2304, 3072, false);
        prompt = gpu.alloc(context * depth_positions * sizeof(int));
        speaker_input = gpu.alloc(192 * sizeof(float));
        speaker_hidden = gpu.alloc(width * sizeof(float));
        speaker_vector = gpu.alloc(width * sizeof(float));
        hidden = gpu.alloc(width * sizeof(float));
        last_text = gpu.alloc(vocab * sizeof(float));
        eos = gpu.alloc(vocab * sizeof(float));
        depth_logits = gpu.alloc(books * codes * sizeof(float));
        result_codes = gpu.alloc(books * sizeof(int));
        supplied_codes = gpu.alloc(books * sizeof(int));
        uniforms = gpu.alloc(books * sizeof(float));
        gpu_position = gpu.alloc(sizeof(int));
        options = gpu.alloc(sizeof(Sample));
        depth_text = gpu.alloc(sizeof(int));
    }

    void prefill(const int* tokens, int n, const float* speaker_input_ptr, int format,
                 bool interactive, float* out_h, float* out_l) {
        position = 0;
        gpu.begin(interactive);
        gpu.upload(prompt, tokens, size_t(n) * depth_positions * sizeof(int));
        if (speaker_input_ptr) {
            gpu.upload(speaker_input, speaker_input_ptr, 192 * sizeof(float));
            cast(speaker_input, language.normal, 192);
            mm(language.normal, spk_w, speaker_hidden, 1, 0, 0, spk_b);
            norm(speaker_hidden, spk_n, spk_nb, speaker_vector, 1, width, true, false);
        }
        const int pos = n;
        gpu.upload(gpu_position, &pos, sizeof(pos));
        gpu.launch("vt_embed", groups(n * width, 128), 128, text.f, gpu.blob(), book_offsets,
                   prompt, speaker_input_ptr ? speaker_vector : zero, language.x, Rows{n, width, 0, 0});
        for (int i = 0; i < semantic_layers; ++i) {
            block(language, semantic[i], semantic_k[i], semantic_v[i], n, width,
                  12, 4, 64, 3072, 1, 0, false, 0, format);
            gpu.slice();
        }
        finish_semantic(n, format);
        gpu.finish();
        gpu.download(hidden, out_h, width * sizeof(float));
        gpu.download(last_text, out_l, vocab * sizeof(float));
        position = n;
        has_speaker = speaker_input_ptr != nullptr;
    }

    void infer_depth(const float* in_hidden, int text_id, const int* teacher,
                     const float* draws, const Sample& sample, int format, bool graph,
                     bool interactive, bool advance, int* out_codes, float* out_logits, float* out_eos) {
        if (advance && (position < 1 || position >= context))
            throw std::runtime_error("No room to advance the semantic cache");
        gpu.begin(interactive);
        if (in_hidden) gpu.upload(hidden, in_hidden, width * sizeof(float));
        if (teacher) gpu.upload(supplied_codes, teacher, books * sizeof(int));
        gpu.upload(uniforms, draws, books * sizeof(float));
        gpu.upload(options, &sample, sizeof(sample));
        gpu.upload(depth_text, &text_id, sizeof(text_id));

        const auto run = [&] {
            for (int slot = 0; slot < depth_positions; ++slot) {
                const V embedding = slot <= 1 ? text.f : audio[slot - 2].f;
                gpu.launch("vt_slot", 6, 128, hidden, embedding, slots, result_codes,
                           depth_text, language.x, Rows{1, width, slot, 0});
                for (int i = 0; i < acoustic_layers; ++i)
                    block(language, depth[i], depth_k[i], depth_v[i],
                          1, width, 8, 8, 96, 2048, 0, slot, false, 0, format);
                norm(language.x, anorm, zero, language.normal, 1, width, false, true);
                if (slot == 0) {
                    mm(language.normal, text, eos, 1, format);
                } else {
                    const V logits = gpu.sub(depth_logits, (slot - 1) * codes * sizeof(float));
                    mm(language.normal, audio[slot - 1], logits, 1, format);
                    gpu.launch("vt_sample", 1, 256, logits, supplied_codes, uniforms, options,
                               result_codes, Rows{1, codes, 0, slot - 1});
                }
                gpu.slice();
            }
            if (advance) {
                gpu.launch("vt_embed", 6, 128, text.f, gpu.blob(), book_offsets, result_codes,
                           has_speaker ? speaker_vector : zero, language.x, Rows{1, width, 1, 5});
                for (int i = 0; i < semantic_layers; ++i) {
                    block(language, semantic[i], semantic_k[i], semantic_v[i], 1, width,
                          12, 4, 64, 3072, 1, 0, true, 0, format);
                    gpu.slice();
                }
                finish_semantic(1, format);
                gpu.launch("vt_advance", 1, 1, gpu_position, Rows{});
            }
        };
        gpu.replay(graph, format + 3 * int(advance) + 6 * int(has_speaker), run);
        gpu.finish();
        gpu.download(result_codes, out_codes, books * sizeof(int));
        if (out_logits) gpu.download(depth_logits, out_logits, books * codes * sizeof(float));
        gpu.download(eos, out_eos, vocab * sizeof(float));
        if (advance) ++position;
    }

    void decode(const int* frame_codes, int count, bool interleaved, bool interactive, float* out) {
        const int rows = count * 32;
        if (rows > codec_capacity) {
            const int new_capacity = std::min(max_rows, std::max(rows, std::max(32, codec_capacity * 2)));
            codec_capacity = 0;
            alloc_work(wave, new_capacity, codec_dim, 1024, 768, 1024, true);
            wave_in = gpu.alloc(size_t(new_capacity) * 768 * sizeof(float) / 4);
            // The penultimate output has half the final row count, but
            // 768 channels rather than 240.
            wave_out = gpu.alloc(size_t(new_capacity) * 384 * sizeof(float));
            packed = gpu.alloc(size_t(new_capacity) * 384 * sizeof(float));
            codec_k = gpu.alloc(size_t(new_capacity) * codec_dim * sizeof(float));
            codec_v = gpu.alloc(size_t(new_capacity) * codec_dim * sizeof(float));
            wav_codes = gpu.alloc(size_t(new_capacity / 32) * books * sizeof(int));
            codec_capacity = new_capacity;
        }
        gpu.begin(interactive);
        gpu.upload(wav_codes, frame_codes, size_t(count) * books * sizeof(int));
        gpu.launch("vt_dequant", groups(count * 512, 128), 128, wav_codes, codec_books,
                   codec_weights, codec_biases, packed, Rows{count, 512, 0, 0});
        gpu.gemm(packed, codec_proj.f, wave_in, count, width, 512, codec_bias, true);
        int length = count;
        for (int i = 0; i < 4; ++i) {
            const Stage& s = stages[i];
            gpu.launch("vt_patch", groups(length * s.patch * s.in, 128), 128,
                       i == 0 ? wave_in : wave_out, packed, Rows{length, s.in, s.patch, 0});
            length *= s.patch;
            gpu.gemm(packed, codec_in[i].f, wave.x, length, codec_dim, s.in, {}, true);
            gpu.slice();
            for (int l = 0; l < s.layers; ++l) {
                block(wave, codec[i][l], codec_k, codec_v, length, codec_dim,
                      4, 4, 64, 1024, 2, 0, false, s.rate * channels * s.seconds / 2, 0);
                gpu.slice();
            }
            gpu.gemm(wave.x, codec_out[i].f, wave_out, length, s.out, codec_dim, {}, true);
            gpu.slice();
        }
        const int output_channels = interleaved ? 1 : channels;
        const int n = count * frame_values / output_channels;
        if (output_channels == 2)
            gpu.launch("vt_mono", groups(n, 128), 128, wave_out, packed, Rows{n, 0, 0, 0});
        gpu.finish();
        gpu.download(output_channels == 2 ? packed : wave_out, out, size_t(n) * sizeof(float));
    }

private:
    struct Work { V x, tmp, normal, act, q; };
    Work language{}, wave{};
    V zero{}, tnorm{}, anorm{}, slots{}, rope{}, book_offsets{};
    V prompt{}, speaker_input{}, speaker_hidden{}, speaker_vector{}, hidden{}, last_text{}, eos{}, depth_logits{};
    V result_codes{}, supplied_codes{}, uniforms{}, options{}, depth_text{}, gpu_position{}, spk_b{}, spk_n{}, spk_nb{};
    V codec_books{}, codec_weights{}, codec_biases{}, codec_bias{}, wave_in{}, wave_out{}, packed{}, codec_k{}, codec_v{}, wav_codes{};
    M text{}, spk_w{}, codec_proj{};
    std::array<M, books> audio{};
    std::array<M, 4> codec_in{}, codec_out{};
    std::array<L, semantic_layers> semantic{};
    std::array<V, semantic_layers> semantic_k{}, semantic_v{};
    std::array<L, 2> depth{};
    std::array<V, 2> depth_k{}, depth_v{};
    std::array<std::array<L, 4>, 4> codec{};
    int codec_capacity = 0;
    bool has_speaker = false;

    static int groups(int n, int t) { return (n + t - 1) / t; }

    V vec(const std::string& name, int count) { return gpu.weight(name, size_t(count) * 4); }

    M matrix(const std::string& name, int n, int k, bool quant = false, bool fp32 = false) {
        const size_t count = size_t(n) * k;
        M m{};
        m.n = n;
        m.k = k;
        m.f = gpu.weight(name, count * (fp32 ? 4 : 2));
        if (quant) {
            m.q = gpu.weight(name + ".q8", count);
            m.scale = gpu.weight(name + ".s8", count / 16);
            m.hi = gpu.weight(name + ".hi", count);
            m.lo = gpu.weight(name + ".lo", count / 2);
            m.ptr = gpu.weight(name + ".ep", size_t(n + 1) * 4);
            // Variable-length escape arrays must match the validated CSR index.
            const size_t escapes = gpu.validate_escapes(m.ptr, n, k, name);
            m.col = gpu.weight(name + ".ec", escapes * 2);
            m.val = gpu.weight(name + ".ev", escapes * 2);
        }
        return m;
    }

    L layer(const std::string& name, int d, int dh, int qkv, int ffn, bool codec_layer) {
        L w{};
        w.qkv = matrix(name + ".qkv", qkv, d, !codec_layer, codec_layer);
        w.o = matrix(name + ".o", d, d, !codec_layer, codec_layer);
        w.ff = matrix(name + ".ff", codec_layer ? ffn : 2 * ffn, d, !codec_layer, codec_layer);
        w.down = matrix(name + ".down", d, ffn, !codec_layer, codec_layer);
        w.n1 = vec(name + ".n1", d);
        w.n2 = vec(name + ".n2", d);
        if (codec_layer) {
            w.b1 = vec(name + ".b1", d);
            w.b2 = vec(name + ".b2", d);
            w.s1 = vec(name + ".s1", d);
            w.s2 = vec(name + ".s2", d);
            w.qn = w.kn = zero;
        } else {
            w.qn = vec(name + ".qn", dh);
            w.kn = vec(name + ".kn", dh);
            w.b1 = w.b2 = w.s1 = w.s2 = zero;
        }
        return w;
    }

    void alloc_work(Work& w, int rows, int d, int f, int q, int act, bool replace) {
        if (replace) {
            gpu.release(w.x); gpu.release(w.tmp); gpu.release(w.normal);
            gpu.release(w.act); gpu.release(w.q);
            gpu.release(wave_in); gpu.release(wave_out); gpu.release(packed);
            gpu.release(codec_k); gpu.release(codec_v); gpu.release(wav_codes);
        }
        w.x = gpu.alloc(size_t(rows) * d * 4);
        w.tmp = gpu.alloc(size_t(rows) * std::max(f, q) * 4);
        const int element_bytes = replace ? 4 : 2;
        w.normal = gpu.alloc(size_t(rows) * d * element_bytes);
        w.act = gpu.alloc(size_t(rows) * act * element_bytes);
        w.q = gpu.alloc(size_t(rows) * d * element_bytes);
    }

    void cast(V x, V y, int n) {
        gpu.launch("vt_cast", groups(n, 128), 128, x, y, Rows{n, 0, 0, 0});
    }

    void norm(V x, V w, V b, V y, int n, int d, bool ln, bool half) {
        gpu.launch("vt_norm", n, 128, x, w, b, y, Norm{n, d, int(ln), int(half), ln ? 1e-5f : 1e-6f});
    }

    // Decode uses the packed GEMV formats. Multi-row work goes through the
    // backend's tensor-core GEMM with an FP32 result and FP32 residual state.
    void mm(V x, const M& w, V y, int rows, int format = 0, int epi = 0, V bias = {}, bool fp32 = false) {
        if (rows == 1 && w.k % 32 == 0 && (w.q || epi == 1)) {
            const int n = epi == 1 ? w.n / 2 : w.n;
            gpu.gemv(x, w, y, Gemv{n, w.k, format, epi});
        } else {
            gpu.gemm(x, w.f, y, rows, w.n, w.k, bias, fp32);
        }
    }

    void block(Work& w, const L& l, V k, V v, int n, int d, int h, int hk, int dh, int f,
               int rope_type, int base, bool dynamic, int window, int format) {
        const bool codec_layer = rope_type == 2;
        norm(w.x, l.n1, l.b1, w.normal, n, d, codec_layer, !codec_layer);
        mm(w.normal, l.qkv, w.tmp, n, format, 0, {}, codec_layer);
        if (codec_layer) {
            gpu.launch("vt_codec_qkv", n * (h + 2 * hk), 32, w.tmp, w.q, k, v, rope,
                       Project{n, dh, h, hk, rope_type, base, int(dynamic)});
        } else {
            gpu.launch("vt_qkv", n * (h + 2 * hk), 32, w.tmp, w.q, k, v, l.qn, l.kn, rope, gpu_position,
                       Project{n, dh, h, hk, rope_type, base, int(dynamic)});
        }
        const Attend p{n, h, hk, dh, window, base, int(dynamic)};
        gpu.attention(w.q, k, v, w.normal, gpu_position, p, codec_layer);
        mm(w.normal, l.o, w.tmp, n, format, 0, {}, codec_layer);
        gpu.launch("vt_residual", groups(n * d, 128), 128, w.x, w.tmp, l.s1,
                   Rows{n, d, int(codec_layer), 0});
        norm(w.x, l.n2, l.b2, w.normal, n, d, codec_layer, !codec_layer);
        if (n == 1 && !codec_layer) {
            mm(w.normal, l.ff, w.act, n, format, 1);
        } else {
            mm(w.normal, l.ff, w.tmp, n, 0, 0, {}, codec_layer);
            gpu.launch(codec_layer ? "vt_codec_gelu" : "vt_act", groups(n * f, 128), 128, w.tmp, w.act,
                       Rows{n, f, int(codec_layer), 0});
        }
        mm(w.act, l.down, w.tmp, n, format, 0, {}, codec_layer);
        gpu.launch("vt_residual", groups(n * d, 128), 128, w.x, w.tmp, l.s2,
                   Rows{n, d, int(codec_layer), 0});
    }

    void finish_semantic(int n, int format) {
        const V x = gpu.sub(language.x, size_t(n - 1) * width * sizeof(float));
        norm(x, tnorm, zero, hidden, 1, width, false, false);
        cast(hidden, language.normal, width);
        mm(language.normal, text, last_text, 1, format);
    }
};

inline void check_tokens(const int* rows, int n) {
    if (!rows || n < 1 || n > context) throw std::invalid_argument("Invalid prompt length");
    for (int i = 0; i < n; ++i) {
        if (rows[i * depth_positions] < 0 || rows[i * depth_positions] >= vocab)
            throw std::invalid_argument("Text token out of range");
        for (int j = 1; j < depth_positions; ++j)
            if (rows[i * depth_positions + j] < 0 || rows[i * depth_positions + j] > codes)
                throw std::invalid_argument("Prompt audio token out of range");
    }
}

inline void check_codes(const int* values, size_t n) {
    if (!values || std::any_of(values, values + n, [](int x) { return x < 0 || x >= codes; }))
        throw std::invalid_argument("Audio code out of range");
}

}  // namespace vieneu
