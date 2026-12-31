// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>


namespace zonos3 {

constexpr int width = 1024;
constexpr int codebooks = 10;
constexpr int audio_vocab = 4098;
constexpr int text_rows = 8197;
constexpr int layers = 11;
constexpr int sources = 2 * layers + 1;
constexpr int max_context = 32768;
constexpr int prompt_rows = 128;  // rows of a prompt that pass the layers together
constexpr int max_codec_frames = 1024;
constexpr int samples_per_frame = 2940;

struct Params {
    uint32_t u[20];
    int i[8];
    float f[4];
};
static_assert(sizeof(Params) == 128);

struct Arena {
    uint32_t size = 0;
    uint32_t bytes(uint32_t count) {
        uint32_t start = (size + 255u) & ~255u;
        if (count > std::numeric_limits<uint32_t>::max() - start - 255u)
            throw std::runtime_error("ZONOS3 workspace size overflow");
        size = start + count;
        return start;
    }
    uint32_t floats(uint32_t count) { return bytes(count * sizeof(float)); }
};

inline uint32_t groups(int n, int block = 256) { return uint32_t((n + block - 1) / block); }

struct Entry {
    uint64_t offset;
    uint64_t bytes;
    std::string kind;
};

struct Matrix {
    uint32_t data = 0, scale = 0;
    int in = 0, out = 0, bits = 16;
};

struct Registry {
    std::unordered_map<std::string, Entry> entries;
    std::unordered_map<std::string, uint64_t> offsets;
    uint64_t size = 0;

    void add(const std::string& name, uint64_t offset, uint64_t bytes, const std::string& kind) {
        entries.emplace(name, Entry{offset, bytes, kind});
        offsets.emplace(name, offset);
    }

    uint32_t tensor(const std::string& name, uint64_t bytes, const char* kind) const {
        std::string missing;
        uint64_t offset = native_core::tfw_require(offsets, name, missing);
        if (!missing.empty()) throw std::runtime_error("Missing ZONOS3 tensor " + missing);
        const auto& entry = entries.at(name);
        if (offset > size || bytes > size - offset || offset > UINT32_MAX ||
            bytes > UINT32_MAX - offset || (offset & 255) || entry.bytes != bytes || entry.kind != kind)
            throw std::runtime_error("Invalid ZONOS3 tensor range or storage type for " + name);
        return uint32_t(offset);
    }

    uint32_t f32(const std::string& name, uint64_t count) const { return tensor(name, count * 4, "F32"); }
    uint32_t f16(const std::string& name, uint64_t count) const { return tensor(name, count * 2, "F16"); }
    Matrix matrix(const std::string& name, int in, int out, int bits = 16, int experts = 1) const {
        uint64_t count = uint64_t(in) * uint64_t(out) * uint64_t(experts);
        if (bits == 16) return {f16(name, count), 0, in, out, bits};
        const char* kind = bits == 4 ? "Q4_0" : "Q8_0";
        return {tensor(name, count * bits / 8, kind), f16(name + ".scale", count / 32), in, out, bits};
    }
};

struct Block {
    uint32_t attn_norm = 0, ffn_norm = 0;
    Matrix mixer_out;
    bool global = false;
    Matrix q, k, v, gate, gdn_in;
    uint32_t temp = 0, conv = 0, gdn_norm = 0, a_log = 0, dt_bias = 0;
    Matrix dense_gate, dense_up, dense_down;
    Matrix router, latent_down, latent_up, expert_gate, expert_up, expert_down;
    uint32_t router_norm = 0, router_bias = 0;
    uint32_t history = 0, recurrent = 0, keys = 0, values = 0;
};

struct Backbone {
    Arena arena;
    uint32_t position = arena.floats(1);
    uint32_t rows = arena.floats(max_context * (codebooks + 1));
    uint32_t speaker = arena.floats(192);
    uint32_t speaker_hidden = arena.floats(width);
    uint32_t deltas = arena.floats(sources * width);
    uint32_t bank = arena.floats(sources * width * prompt_rows);  // [source, row, width]
    uint32_t mixed = arena.floats(width * prompt_rows);
    uint32_t hidden = arena.floats(width * prompt_rows);
    uint32_t normalized = arena.floats(width * prompt_rows);
    uint32_t proj = arena.floats(2056 * prompt_rows);
    uint32_t conv_out = arena.floats(1536 * prompt_rows);
    uint32_t mix_out = arena.floats(512 * prompt_rows);
    uint32_t global_q = arena.floats(512 * prompt_rows);
    uint32_t global_k = arena.floats(128 * prompt_rows);
    uint32_t global_v = arena.floats(128 * prompt_rows);
    uint32_t global_gate = arena.floats(16 * prompt_rows);
    uint32_t gate = arena.floats(3072 * prompt_rows);
    uint32_t up = arena.floats(3072 * prompt_rows);
    uint32_t latent = arena.floats(512 * prompt_rows);
    uint32_t expert_out = arena.floats(512 * prompt_rows);
    uint32_t logits = arena.floats(codebooks * audio_vocab);
    uint32_t router_scores = arena.floats(64 * prompt_rows);
    uint32_t routes = arena.floats(2 * (layers - 1) * prompt_rows);
    uint32_t route_weights = arena.floats(2 * prompt_rows);
    uint32_t draw = arena.bytes(256);
    uint32_t draws = arena.bytes(max_context * codebooks * sizeof(double));
    uint32_t stream = arena.floats(max_context * codebooks);
    std::array<uint32_t, codebooks + 1> embeddings{};
    std::array<uint32_t, 3> conditions{};
    uint32_t queries = 0, out_norm = 0, speaker_bias = 0;
    Matrix out, speaker_matrix;
    std::array<Block, layers> blocks{};

    explicit Backbone(const Registry& r) {
        for (int c = 0; c < codebooks; ++c)
            embeddings[c] = r.f16("audio_embd." + std::to_string(c) + ".weight", audio_vocab * width);
        embeddings[codebooks] = r.f16("text_embd.weight", text_rows * width);
        for (int c = 0; c < 3; ++c)
            conditions[c] = r.f16("cond_embd." + std::to_string(c) + ".weight", (c == 2 ? 31 : 11) * width);
        queries = r.f16("attnres_q.weight", sources * width);
        out_norm = r.f32("output_norm.weight", width);
        out = r.matrix("output.weight", width, audio_vocab * codebooks);
        speaker_matrix = r.matrix("speaker_proj.weight", 192, width);
        speaker_bias = r.f32("speaker_proj.bias", width);
        for (int l = 0; l < layers; ++l) {
            auto& b = blocks[l];
            std::string p = "blk." + std::to_string(l) + ".";
            b.attn_norm = r.f32(p + "attn_norm.weight", width);
            b.ffn_norm = r.f32(p + "ffn_norm.weight", width);
            b.mixer_out = r.matrix(p + "attn_output.weight", 512, width, 8);
            b.global = l == 3 || l == 7;
            if (b.global) {
                b.q = r.matrix(p + "attn_q.weight", width, 512, 8);
                b.k = r.matrix(p + "attn_k.weight", width, 128, 8);
                b.v = r.matrix(p + "attn_v.weight", width, 128, 8);
                b.gate = r.matrix(p + "attn_gate.weight", width, 16, 8);
                b.temp = r.f32(p + "attn_temp", 16);
                b.keys = arena.floats(128 * max_context);
                b.values = arena.floats(128 * max_context);
            } else {
                b.gdn_in = r.matrix(p + "gdn_in.weight", width, 2056, 8);
                b.conv = r.f32(p + "gdn_conv.weight", 1536 * 4);
                b.gdn_norm = r.f32(p + "gdn_norm.weight", 128);
                b.a_log = r.f32(p + "gdn_A_log", 4);
                b.dt_bias = r.f32(p + "gdn_dt_bias", 4);
                b.history = arena.floats(1536 * 3);
                b.recurrent = arena.floats(4 * 128 * 128);
            }
            if (l == 0) {
                b.dense_gate = r.matrix(p + "ffn_gate.weight", width, 2048);
                b.dense_up = r.matrix(p + "ffn_up.weight", width, 2048);
                b.dense_down = r.matrix(p + "ffn_down.weight", 2048, width);
            } else {
                b.router = r.matrix(p + "router.weight", width, 64);
                b.router_norm = r.f32(p + "router_norm.weight", width);
                b.router_bias = r.f32(p + "router_bias", 64);
                b.latent_down = r.matrix(p + "ffn_latent_down.weight", width, 256);
                b.latent_up = r.matrix(p + "ffn_latent_up.weight", 256, width);
                b.expert_gate = r.matrix(p + "ffn_gate_exps.weight", 256, 1536, 4, 64);
                b.expert_up = r.matrix(p + "ffn_up_exps.weight", 256, 1536, 4, 64);
                b.expert_down = r.matrix(p + "ffn_down_exps.weight", 1536, 256, 4, 64);
            }
        }
    }
};

template <class Gpu>
struct Ops {
    Gpu& gpu;

    void vec(const Matrix& mat, uint32_t input, uint32_t out, int rows = 1, int special = 0, uint32_t selected = 0) {
        if (rows > 1 && mat.bits != 4) {  // the experts of a row are its own, everything else has one matrix for all rows
            const int tile = mat.in > width ? 4 : 8;
            gpu.run(mat.bits == 16 ? "gemm_half" : "gemm_q8", {{mat.data, input, out, mat.scale}, {mat.in, mat.out, rows, tile}, {}},
                    groups(mat.out, 32), groups(rows, tile));
            return;
        }
        const char* kernel = mat.bits == 16 ? "gemv_half" : (mat.bits == 8 ? "gemv_q8" : "gemv_q4");
        gpu.run(kernel, {{mat.data, input, out, mat.scale, selected}, {mat.in, mat.out, special}, {}},
                groups(mat.out, 4), mat.bits == 4 ? 2 * rows : 1, 128);
    }

    void norm(uint32_t in, uint32_t out, int dim, uint32_t scale, bool has_scale,
              int count = 1, uint32_t bias = 0, bool layer_norm = false, float eps = 1e-5f) {
        gpu.run("norm", {{in, out, scale, bias}, {dim, layer_norm, has_scale}, {eps}}, count);
    }

    void elt(int op, uint32_t out, uint32_t in, int dim, int count = 1, uint32_t other = 0, uint32_t weight = 0) {
        gpu.run("elementwise", {{out, in, other, weight}, {dim * count, dim, op}, {}}, groups(dim * count));
    }

    void attn(uint32_t query, uint32_t key, uint32_t value, uint32_t out, int dh, int heads,
              int kv_heads, int context, int count = 1, bool incremental = false, uint32_t gate = 0,
              uint32_t position = 0) {
        gpu.run("attention", {{query, key, value, out, gate, position}, {dh, heads, kv_heads, incremental, context}, {}},
                heads, count);
    }
};

// Input rows [first, first + rows) of the current call. Each kernel handles all of them. A row alone can differ in its
// last bits, because gemv_half and gemv_q8 add in another order on some cards. speaker_row and condition_row count from
// `first`.
template <class Gpu>
void backbone_rows(Gpu& gpu, const Backbone& m, int first, int rows, int speaker_row, int condition_row,
                   const int32_t* buckets, bool steered, bool output) {
    Ops<Gpu> op{gpu};
    if (speaker_row >= 0 && speaker_row < rows) op.vec(m.speaker_matrix, m.speaker, m.speaker_hidden);
    Params embedding{};
    std::copy(m.embeddings.begin(), m.embeddings.end(), embedding.u);
    std::copy(m.conditions.begin(), m.conditions.end(), embedding.u + 11);
    embedding.u[14] = m.rows + uint32_t(first * (codebooks + 1) * sizeof(int));
    embedding.u[15] = m.speaker_hidden;
    embedding.u[16] = m.speaker_bias;
    embedding.u[17] = m.hidden;
    embedding.i[0] = speaker_row;
    embedding.i[1] = condition_row;
    if (buckets) std::copy(buckets, buckets + 3, embedding.i + 2);
    gpu.run("embed", embedding, 1, rows);
    op.norm(m.hidden, m.bank, width, 0, false, rows);
    auto bank = [&](int depth) { return m.bank + uint32_t(depth * rows * width * 4); };
    auto route = [&](int depth, uint32_t scale, int row, int count) {
        gpu.run("attnres", {{bank(0) + uint32_t(row * width * 4), m.queries + uint32_t(depth * width * 2), m.mixed}, {depth + 1, rows}, {}},
                1, count);
        op.norm(m.mixed, m.hidden, width, scale, true, count);
    };
    auto steer = [&](int depth) {
        if (steered) op.elt(7, bank(depth), m.deltas + uint32_t(depth * width * 4), width, rows);
    };
    steer(0);
    for (int l = 0; l < layers; ++l) {
        const auto& b = m.blocks[l];
        route(2 * l, b.attn_norm, 0, rows);
        if (b.global) {
            op.vec(b.q, m.hidden, m.proj, rows);
            op.vec(b.k, m.hidden, m.global_k, rows);
            op.vec(b.v, m.hidden, m.global_v, rows);
            op.vec(b.gate, m.hidden, m.global_gate, rows);
            gpu.run("global_rope", {{m.proj, m.global_k, m.global_v, m.global_q, m.position, b.temp, b.keys, b.values}, {}, {}},
                    20, rows, 32);
            op.attn(m.global_q, b.keys, b.values, m.mix_out, 32, 16, 4, max_context, rows, true, m.global_gate, m.position);
        } else {
            op.vec(b.gdn_in, m.hidden, m.proj, rows);
            gpu.run("gdn_conv", {{m.proj, b.history, b.conv, m.conv_out}, {rows}, {}}, 6, rows);
            if (rows > 1) gpu.run("gdn_keep", {{m.proj, b.history}, {rows}, {}}, 6);
            gpu.run("gdn_scan", {{m.conv_out, m.proj, b.a_log, b.dt_bias, b.recurrent, m.mix_out}, {rows}, {}}, 8, 4, 128);
            gpu.run("gdn_gate", {{m.mix_out, m.proj, b.gdn_norm, m.conv_out}, {}, {}}, 4, rows, 32);
        }
        op.vec(b.mixer_out, b.global ? m.mix_out : m.conv_out, bank(2 * l + 1), rows);
        steer(2 * l + 1);
        route(2 * l + 1, b.ffn_norm, 0, rows);
        if (l == 0) {
            op.vec(b.dense_gate, m.hidden, m.gate, rows);
            op.vec(b.dense_up, m.hidden, m.up, rows);
            op.elt(0, m.gate, m.gate, 2048, rows, m.up);
            op.vec(b.dense_down, m.gate, bank(2), rows);
        } else {
            uint32_t selected = m.routes + uint32_t(2 * (l - 1) * rows * 4);
            op.norm(m.hidden, m.normalized, width, b.router_norm, true, rows);
            op.vec(b.router, m.normalized, m.router_scores, rows);
            op.vec(b.latent_down, m.hidden, m.latent, rows);
            gpu.run("top2", {{m.router_scores, b.router_bias, selected, m.route_weights}, {}, {}}, 1, rows, 32);
            op.vec(b.expert_gate, m.latent, m.gate, rows, 0, selected);
            op.vec(b.expert_up, m.latent, m.up, rows, 0, selected);
            op.elt(0, m.gate, m.gate, 1536, 2 * rows, m.up);
            op.vec(b.expert_down, m.gate, m.expert_out, rows, 1, selected);
            op.elt(1, m.latent, m.expert_out, 256, rows, m.route_weights);
            op.vec(b.latent_up, m.latent, bank(2 * l + 2), rows);
        }
        steer(2 * l + 2);
    }
    if (output) {
        route(sources - 1, m.out_norm, rows - 1, 1);
        op.vec(m.out, m.hidden, m.logits, 1, 1);
    }
    gpu.run("tick", {{m.position}, {rows}, {}}, 1, 1, 1);
}

inline void validate_rows(const int32_t* ids, int count, int pos, const float* speaker, int speaker_row,
                          const int32_t* condition, int condition_row, const float* delta, float* logits) {
    if (!ids || !logits || count < 1 || count > max_context - pos ||
        speaker_row < -1 || speaker_row >= count || condition_row < -1 || (condition_row > count - 3 && condition_row >= 0) ||
        (speaker_row >= 0 && !speaker) || (condition_row >= 0 && !condition) ||
        (speaker_row >= 0 && condition_row >= 0 && speaker_row >= condition_row && speaker_row < condition_row + 3))
        throw std::invalid_argument("Invalid ZONOS3 backbone prompt span");
    if (speaker_row >= 0 && !std::all_of(speaker, speaker + 192, [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("Nonfinite ZONOS3 speaker embedding");
    if (delta && !std::all_of(delta, delta + sources * width, [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("Nonfinite ZONOS3 steering deltas");
    if (condition_row >= 0)
        for (int i = 0; i < 3; ++i)
            if (condition[i] < 0 || condition[i] > (i == 2 ? 30 : 10)) throw std::invalid_argument("Invalid condition bucket");
    for (int row = 0; row < count; ++row)
        for (int cb = 0; cb <= codebooks; ++cb) {
            int id = ids[row * (codebooks + 1) + cb];
            if (id < 0 || id >= (cb == codebooks ? text_rows : audio_vocab))
                throw std::invalid_argument("ZONOS3 prompt token is out of range");
        }
}

struct ConvNeXt {
    uint32_t dw, dw_bias, norm, norm_bias, up_bias, down_bias;
    Matrix up, down;
    ConvNeXt(const Registry& r, const std::string& p)
        : dw(r.f32(p + ".dw.weight", 768 * 7)), dw_bias(r.f32(p + ".dw.bias", 768)),
          norm(r.f32(p + ".norm.weight", 768)), norm_bias(r.f32(p + ".norm.bias", 768)),
          up_bias(r.f32(p + ".pw1.bias", 2048)), down_bias(r.f32(p + ".pw2.bias", 768)),
          up(r.matrix(p + ".pw1.weight", 768, 2048)), down(r.matrix(p + ".pw2.weight", 2048, 768)) {}
};

struct MossBlock {
    uint32_t norm1, bias1, norm2, bias2, attn_scale, ffn_scale;
    Matrix qkv, wo, up, down;
    MossBlock(const Registry& r, const std::string& p, int dim)
        : norm1(r.f32(p + ".norm1.weight", dim)), bias1(r.f32(p + ".norm1.bias", dim)),
          norm2(r.f32(p + ".norm2.weight", dim)), bias2(r.f32(p + ".norm2.bias", dim)),
          attn_scale(r.f32(p + ".attn_scale", dim)), ffn_scale(r.f32(p + ".ffn_scale", dim)),
          qkv(r.matrix(p + ".qkv.weight", dim, dim * 3)), wo(r.matrix(p + ".wo.weight", dim, dim)),
          up(r.matrix(p + ".ffn1.weight", dim, dim * 4)), down(r.matrix(p + ".ffn2.weight", dim * 4, dim)) {}
};

struct Stage {
    int dim, context;
    Matrix in, out;
    std::array<MossBlock, 2> blocks;
    Stage(const Registry& r, const std::string& p, int input, int hidden, int output, int ctx)
        : dim(hidden), context(ctx), in(r.matrix(p + ".in.weight", input, dim)),
          out(output ? r.matrix(p + ".out.weight", dim, output) : Matrix{}),
          blocks{MossBlock(r, p + ".l0", dim), MossBlock(r, p + ".l1", dim)} {}
};

struct Codec {
    uint32_t semantic_table, semantic_bias, semantic_out_bias, residual_bias, norm, norm_bias, fir, resampler;
    Matrix semantic_out;
    std::array<Matrix, 2> projection;
    std::array<uint32_t, 9> residual_tables{};
    std::array<uint32_t, 2> projection_bias, window;
    std::array<Stage, 5> stages;
    std::vector<ConvNeXt> semantic, head;

    explicit Codec(const Registry& r)
        : semantic_table(r.f32("codec.sem.table", 4096 * 768)), semantic_bias(r.f32("codec.sem.bias", 768)),
          semantic_out_bias(r.f32("codec.sem_head.out.bias", 1024)), residual_bias(r.f32("codec.res.bias", 1024)),
          norm(r.f32("codec.head.norm.weight", 768)), norm_bias(r.f32("codec.head.norm.bias", 768)),
          fir(r.f32("codec.head.mixer.weight", 254)), resampler(r.f32("codec.resample.kernel", 735 * 770)),
          semantic_out(r.matrix("codec.sem_head.out.weight", 768, 1024)),
          projection{r.matrix("codec.head.out.0.weight", 768, 738), r.matrix("codec.head.out.1.weight", 768, 2210)},
          projection_bias{r.f32("codec.head.out.0.bias", 738), r.f32("codec.head.out.1.bias", 2210)},
          window{r.f32("codec.head.window.0", 736), r.f32("codec.head.window.1", 2208)},
          stages{Stage(r, "codec.stage.0", 1024, 1280, 1280, 150), Stage(r, "codec.stage.1", 640, 768, 768, 300),
                 Stage(r, "codec.stage.2", 384, 768, 768, 480), Stage(r, "codec.stage.3", 384, 768, 768, 480),
                 Stage(r, "codec.stage.4", 384, 768, 0, 480)} {
        for (int c = 0; c < 9; ++c)
            residual_tables[c] = r.f32("codec.res." + std::to_string(c) + ".table", 4096 * 1024);
        for (int i = 0; i < 4; ++i) semantic.emplace_back(r, "codec.sem_head." + std::to_string(i));
        for (int i = 0; i < 8; ++i) head.emplace_back(r, "codec.head." + std::to_string(i));
    }
};

struct DecodeWork {
    Arena arena;
    uint32_t codes, x, norm, scratch, wide, input_half, q, k, v, twiddle_short, twiddle_long;
    uint32_t short_audio, long_audio, internal_audio, audio;

    explicit DecodeWork(int frames) {
        int rows = 16 * frames;
        int channels = 768 * rows;
        codes = arena.floats(10 * frames);
        x = arena.floats(channels);
        norm = arena.floats(channels);
        scratch = arena.floats(4416 * rows);
        wide = arena.floats(4416 * rows);
        input_half = arena.bytes(3072 * rows * 2);
        q = arena.floats(channels);
        k = arena.floats(channels);
        v = arena.floats(channels);
        twiddle_short = arena.floats(2 * 736);
        twiddle_long = arena.floats(2 * 2208);
        short_audio = arena.floats(2944 * frames);
        long_audio = arena.floats(2944 * frames);
        internal_audio = arena.floats(2944 * frames);
        audio = arena.floats(samples_per_frame * frames);
    }
};

inline std::vector<float> twiddles(int n) {
    std::vector<float> table(2 * size_t(n));
    for (int k = 0; k < n; ++k) {
        const double phase = k * (6.2831853071795864769 / n);
        table[2 * k] = float(std::cos(phase));
        table[2 * k + 1] = float(std::sin(phase));
    }
    return table;
}

template <class Gpu>
void decode(Gpu& gpu, const Codec& m, const DecodeWork& b, int frames) {
    Ops<Gpu> op{gpu};
    auto mat = [&](const Matrix& weight, uint32_t in, uint32_t out, int rows) {
        uint32_t count = uint32_t(rows * weight.in);
        gpu.run("to_half", {{in, b.input_half, count}, {}, {}}, groups(int(count)));
        gpu.gemm(weight, b.input_half, out, rows);
    };
    auto convnext = [&](const ConvNeXt& block, int rows) {
        gpu.run("depthwise", {{b.x, b.norm, block.dw, block.dw_bias}, {768}, {}}, 3, rows);
        op.norm(b.norm, b.norm, 768, block.norm, true, rows, block.norm_bias, true, 1e-6f);
        mat(block.up, b.norm, b.wide, rows);
        op.elt(5, b.wide, b.wide, 2048, rows, 0, block.up_bias);
        mat(block.down, b.wide, b.norm, rows);
        op.elt(3, b.x, b.norm, 768, rows, 0, block.down_bias);
        gpu.boundary();
    };
    gpu.run("semantic_lookup", {{b.codes, m.semantic_table, m.semantic_bias, b.x}, {}, {}}, 3, frames);
    for (const auto& block : m.semantic) convnext(block, frames);
    mat(m.semantic_out, b.x, b.norm, frames);
    op.elt(6, b.norm, b.norm, 1024, frames, 0, m.semantic_out_bias);
    Params residual{};
    residual.u[0] = b.codes;
    std::copy(m.residual_tables.begin(), m.residual_tables.end(), residual.u + 1);
    residual.u[10] = m.residual_bias;
    residual.u[11] = b.norm;
    gpu.run("residual_lookup", residual, 4, frames);
    int rows = frames;
    for (const auto& stage : m.stages) {
        int dim = stage.dim;
        mat(stage.in, b.norm, b.x, rows);
        for (const auto& block : stage.blocks) {
            op.norm(b.x, b.norm, dim, block.norm1, true, rows, block.bias1, true);
            mat(block.qkv, b.norm, b.scratch, rows);
            gpu.run("codec_rope", {{b.scratch, b.q, b.k, b.v}, {dim}, {}}, groups(dim), rows);
            op.attn(b.q, b.k, b.v, b.norm, 64, dim / 64, dim / 64, stage.context, rows);
            mat(block.wo, b.norm, b.scratch, rows);
            op.elt(2, b.x, b.scratch, dim, rows, 0, block.attn_scale);
            op.norm(b.x, b.norm, dim, block.norm2, true, rows, block.bias2, true);
            mat(block.up, b.norm, b.wide, rows);
            op.elt(4, b.wide, b.wide, dim * 4, rows);
            mat(block.down, b.wide, b.norm, rows);
            op.elt(2, b.x, b.norm, dim, rows, 0, block.ffn_scale);
            gpu.boundary();
        }
        if (stage.out.out) {
            mat(stage.out, b.x, b.scratch, rows);
            gpu.run("unpatch", {{b.scratch, b.norm}, {stage.out.out}, {}}, groups(stage.out.out), rows);
            rows *= 2;
        }
    }
    for (const auto& block : m.head) convnext(block, rows);
    op.norm(b.x, b.norm, 768, m.norm, true, rows, m.norm_bias, true, 1e-6f);
    for (int branch = 0; branch < 2; ++branch) {
        int fft = branch ? 2208 : 736;
        mat(m.projection[branch], b.norm, b.scratch, rows);
        gpu.run("fft_polar", {{b.scratch, m.projection_bias[branch], b.wide}, {fft}, {}}, groups(fft / 2 + 1), rows);
        uint32_t twiddle = branch ? b.twiddle_long : b.twiddle_short;
        gpu.run("fft_inner", {{b.wide, b.scratch, twiddle}, {fft}, {}}, groups(fft), rows);
        gpu.run("fft_outer", {{b.scratch, b.wide, twiddle}, {fft}, {}}, groups(fft), rows);
        gpu.run("overlap_add", {{b.wide, m.window[branch], branch ? b.long_audio : b.short_audio}, {fft, rows}, {}},
                groups(rows * 184));
        gpu.boundary();
    }
    gpu.run("fir_mix", {{b.short_audio, b.long_audio, b.internal_audio, m.fir}, {frames * 2944}, {}}, groups(frames * 2944));
    gpu.run("resample", {{b.internal_audio, m.resampler, b.audio}, {frames * samples_per_frame, frames * 2944}, {}},
            groups(frames * samples_per_frame, 4), 1, 128);
}

inline void validate_codes(const int32_t* codes, int frames, const float* audio) {
    if (!codes || !audio || frames < 1 || frames > max_codec_frames)
        throw std::invalid_argument("Invalid ZONOS3 codec span");
    if (std::any_of(codes, codes + frames * codebooks, [](int32_t id) { return id < 0 || id >= 4096; }))
        throw std::invalid_argument("ZONOS3 codec token is out of range");
}

inline constexpr const char* kernel_names[] = {
    "embed", "norm", "attnres", "gemv_half", "gemv_q8", "gemv_q4", "gemm_half", "gemm_q8", "top2", "elementwise",
    "gdn_conv", "gdn_keep", "gdn_scan", "gdn_gate", "global_rope", "attention", "tick", "sample", "advance", "to_half", "semantic_lookup",
    "residual_lookup", "depthwise", "codec_rope", "unpatch", "fft_polar", "fft_inner", "fft_outer",
    "overlap_add", "fir_mix", "resample",
};

} // namespace zonos3
