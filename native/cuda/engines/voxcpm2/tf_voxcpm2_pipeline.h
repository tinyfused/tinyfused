// SPDX-License-Identifier: MIT
// Shared orchestration for the Metal and CUDA VoxCPM2 backends.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int kHead = 128;
constexpr int kSplits = 8;

static void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

struct StackConfig {
    int dim, ffn, heads, layers;
    float residual;
};

struct Config {
    StackConfig base, res, enc, dit;
    int vocab, kv, max_length, patch, feat, fsq, channels, sample_rate;
    float embed_scale, eps, fsq_scale;
    bool mean_mode;
    std::vector<int> rates, boundaries;
    int hop = 1;

    explicit Config(const Manifest& m) {
        auto stack = [&](const char* name) {
            return StackConfig{
                m.integer(name, "dim", 32, 4096), m.integer(name, "ffn", 32, 16384),
                m.integer(name, "heads", 1, 32), m.integer(name, "layers", 1, 64),
                m.real(name, "residual", 0, 100)};
        };
        base = stack("base"); res = stack("res"); enc = stack("enc"); dit = stack("dit");
        vocab = m.integer("", "vocab", 105, 262144);
        kv = m.integer("", "kv_heads", 1, 16);
        max_length = m.integer("", "max_length", 1, 32768);
        patch = m.integer("", "patch", 1, 16);
        feat = m.integer("", "feat", 32, 128);
        fsq = m.integer("", "fsq", 32, 4096);
        channels = m.integer("", "channels", 32, 2048);
        sample_rate = m.integer("", "sample_rate", 1, 96000);
        embed_scale = m.real("", "embed_scale", 0, 100);
        eps = m.real("", "epsilon", 1.e-12f, 1);
        fsq_scale = m.real("", "fsq_scale", 1, 1024);
        mean_mode = m.integer("", "mean_mode", 0, 1) != 0;
        rates = m.integers("rates", 2, 8, 6);
        boundaries = m.integers("sr_bin_boundaries", 1, 96000, 32);
        for (const auto& s : {base, res, enc, dit}) {
            require(s.dim % 32 == 0 && s.ffn % 32 == 0 && s.heads % kv == 0,
                    "Invalid transformer geometry");
        }
        require(base.dim == res.dim && feat % 32 == 0 && fsq % 32 == 0,
                "Invalid projection geometry");
        require(!rates.empty() && channels % (32 << (rates.size() - 1)) == 0,
                "Invalid AudioVAE channels or rates");
        require(!boundaries.empty() && std::is_sorted(boundaries.begin(), boundaries.end()) &&
                    std::adjacent_find(boundaries.begin(), boundaries.end()) == boundaries.end(),
                "Invalid AudioVAE sample rate boundaries");
        for (int rate : rates) hop *= rate;
        require(hop <= 1920 && 2 * patch + 3 <= max_length, "Invalid hop or rotary context");
    }
};

enum Format { Half, Bf12, Q8, Q4 };
enum MixOp { Copy, Zero, Add, Bias, Silu, Swiglu, Fsq, Snake, FilmSnake, Tanh };
struct Cast { int count; };
struct Matrix { int n, k, format, escapes; };
struct Norm { int rows, dim; float eps; };
struct Mix { int rows, dim, op; float scale; };
struct Position { int value; };
struct Embed { int id, dim; float scale; };
struct Project { int rows, heads, kv, rotary, causal, keys; };
struct Attention { int rows, heads, kv, causal, keys, splits; };
struct Time { int dim; float time, delta; };
struct Euler { int count; float delta; };
struct Depth { int rows, dim, dilation, pad; };
struct Up { int rows, dim, stride; };

struct Linear {
    Matrix shape{};
    View w, low, scale, rows, cols, esc, bias, dense;
};
struct Layer {
    View norm, post, cache;
    Linear qkv, o, gu, down;
};
struct Stack {
    StackConfig shape{};
    bool causal = false, rotary = false;
    View norm;
    std::vector<Layer> layers;
};
struct Filter {
    View weight, bias, history;
};
struct AudioUnit {
    View snake, post;
    Filter depth;
    Linear point;
};
struct AudioStage {
    int rate = 0;
    View scale, bias, snake, history;
    Linear up;
    std::array<AudioUnit, 3> units;
};

// Keep graph addresses stable. Host inputs use explicit staging and every C ABI
// call waits for completion before returning, including in interactive mode.
class Engine : public Backend {
    int format = Half;
    int cap, position = 0;
    int codec_rate = 0;
    bool prompt_ready = false, codec_ready = false;
    bool half_bf12 = false;

    View rope, embedding, cls, pos, guidance, latent, previous, stop_result;
    View token, enc_input, enc_result, base_raw, base_hidden, res_hidden, stop_hidden, stop;
    View join, code, dit_input, condition, mu, time, delta, time_input, time_mid, velocity;
    View norm_buf, qkv_buf, q_buf, attention, partial, gu_buf, ffn_buf, update, local_cache;
    View cast_buf, expanded;
    View wave, audio_x, audio_y, audio_z, audio_expanded, audio_in;
    Stack base_stack, res_stack, enc_stack, dit_stack;
    Linear enc_in, enc_lm, fsq_in, fsq_out, stop_in, stop_out, fusion;
    Linear dit_base, dit_res, dit_in, dit_cond, dit_out, time_in, time_out, delta_in, delta_out;
    Filter audio_first, audio_last;
    Linear audio_proj;
    View audio_snake;
    std::vector<AudioStage> stages;
    std::vector<std::pair<View, int>> histories;

    View floats(int count) { return allocate(size_t(count) * sizeof(float)); }
    static View at(View v, int offset) { return v.sub(size_t(offset) * sizeof(float)); }

    View tensor(const std::string& name, size_t count) {
        return weight(name, count * sizeof(float));
    }

    Linear matrix(const std::string& name, int n, int k, bool bias = false, bool compact = true) {
        Linear l;
        const int encoding = compact ? format : Half;
        size_t count = size_t(n) * k;
        l.shape = {n, k, encoding, 0};
        size_t bytes = encoding == Half ? 2 * count : encoding == Q4 ? count / 2 : count;
        l.w = weight(name, bytes);
        if (encoding == Bf12) {
            l.shape.escapes = manifest.escape_count(name, count);
            size_t entries = std::max(1, l.shape.escapes);
            l.low = weight(name + ".low", count / 2);
            l.rows = weight(name + ".rows", size_t(n + 1) * sizeof(unsigned));
            l.cols = weight(name + ".cols", entries * 2);
            l.esc = weight(name + ".esc", entries * 2);
        } else if (encoding == Q8 || encoding == Q4) {
            l.scale = weight(name + ".scale", count / 16);
        }
        if (bias) l.bias = tensor(name + ".b", n);
        return l;
    }

    Stack stack(const char* name, StackConfig shape, bool causal, bool rotary) {
        Stack s{shape, causal, rotary, tensor(std::string(name) + ".norm", shape.dim), {}};
        s.layers.reserve(shape.layers);
        int q = shape.heads * kHead;
        for (int i = 0; i < shape.layers; ++i) {
            auto prefix = std::string(name) + "." + std::to_string(i) + ".";
            s.layers.push_back({
                tensor(prefix + "norm", shape.dim), tensor(prefix + "post", shape.dim),
                causal ? allocate(size_t(cap) * cfg.kv * (4 * kHead)) : local_cache,
                matrix(prefix + "qkv", q + 2 * cfg.kv * kHead, shape.dim),
                matrix(prefix + "o", shape.dim, q), matrix(prefix + "gu", shape.ffn * 2, shape.dim),
                matrix(prefix + "down", shape.dim, shape.ffn)});
        }
        return s;
    }

    View history(int count) {
        auto v = floats(count);
        histories.emplace_back(v, count);
        return v;
    }

    Filter filter(const std::string& name, int dim, int pad, bool final = false) {
        View w = final ? weight(name, size_t(dim) * 14) : tensor(name, dim * 7);
        return {w, tensor(name + ".b", final ? 1 : dim), history(dim * pad)};
    }

    void init_audio() {
        int dim = cfg.channels;
        int max_count = cfg.patch * std::max(cfg.feat, dim);
        int rows = cfg.patch;
        for (int rate : cfg.rates) {
            rows *= rate;
            max_count = std::max(max_count, rows * (dim / 2));
            dim /= 2;
        }
        audio_x = floats(max_count); audio_y = floats(max_count); audio_z = floats(max_count);
        audio_expanded = floats(max_count * 2);
        audio_in = floats(cfg.patch * cfg.feat); wave = floats(rows);
        audio_first = filter("audio.in", cfg.feat, 6);
        audio_proj = matrix("audio.proj", cfg.channels, cfg.feat, true, false);
        dim = cfg.channels;
        const int buckets = int(cfg.boundaries.size()) + 1;
        for (int rate : cfg.rates) {
            const auto prefix = "audio." + std::to_string(stages.size()) + ".";
            AudioStage stage;
            stage.rate = rate;
            stage.scale = tensor(prefix + "scale", buckets * dim);
            stage.bias = tensor(prefix + "bias", buckets * dim);
            stage.snake = tensor(prefix + "snake", dim);
            stage.up = matrix(prefix + "up", dim * rate, dim, false, false);
            stage.up.bias = tensor(prefix + "up.b", dim / 2);
            dim /= 2;
            stage.history = history(dim * rate);
            for (int i = 0, dilation = 1; i < 3; ++i, dilation *= 3) {
                const auto n = prefix + std::to_string(i) + ".";
                stage.units[i] = {tensor(n + "snake", dim), tensor(n + "post", dim),
                                  filter(n + "depth", dim, 6 * dilation),
                                  matrix(n + "point", dim, dim, true, false)};
            }
            stages.push_back(stage);
        }
        audio_snake = tensor("audio.snake", dim);
        audio_last = filter("audio.out", dim, 6, true);
        cast_buf = allocate(size_t(std::max(max_count, local_rows() * max_inner())) * 2);
    }

    int local_rows() const { return (2 * cfg.patch + 3) * 2; }
    int max_inner() const {
        return std::max({cfg.base.ffn, cfg.res.ffn, cfg.enc.ffn, cfg.dit.ffn,
                         cfg.base.dim * 2, cfg.enc.heads * kHead, cfg.dit.heads * kHead});
    }

    void mix(MixOp op, int rows, int dim, View a, View dst, View b = {}, float scale = 1,
             View c = {}, View d = {}) {
        gpu("vox_mix", rows * dim, {a, b, c, d, dst}, Mix{rows, dim, op, scale});
    }

    void copy(View src, View dst, int count) { mix(Copy, 1, count, src, dst); }
    void zero(View dst, int count) { mix(Zero, 1, count, {}, dst); }

    void unpack(const Linear& l, View dst) {
        const auto p = l.shape;
        gpu("vox_unpack", p.n * p.k, {l.w, l.low, l.scale, dst}, p);
        if (p.escapes) gpu("vox_escapes", p.n * 32, {l.rows, l.cols, l.esc, dst}, p);
    }

    void warm_diffusion_weights() {
        // Every Euler evaluation reuses the same batched transformer projections.
        if (format == Half) return;
        for (auto& layer : dit_stack.layers) {
            for (Linear* l : {&layer.qkv, &layer.o, &layer.gu, &layer.down}) {
                l->dense = allocate(size_t(l->shape.n) * l->shape.k * 2);
                unpack(*l, l->dense);
                pace();
            }
        }
        finish();
    }

    void linear(const Linear& l, int m, View x, View y, bool apply_bias = true) {
        const auto p = l.shape;
        const bool large = p.n * p.k >= (1 << 20);
        if (m == 1 && !(p.format == Bf12 && half_bf12)) {
            gpu("vox_matvec", p.n * 32, {x, l.w, l.low, l.scale, l.rows, l.cols, l.esc, y}, p);
        } else {
            View w = l.dense ? l.dense : l.w;
            if (p.format != Half && !l.dense) {
                unpack(l, expanded);
                w = expanded;
                if (large) pace();
            }
            gpu("vox_cast", m * p.k, {x, cast_buf}, Cast{m * p.k});
            gemm(cast_buf, w, y, m, p.n, p.k);
        }
        if (apply_bias && l.bias) mix(Bias, m, p.n, y, y, l.bias);
        if (large) pace();
    }

    void transformer(Stack& s, View x, int rows, int seq) {
        const int d = s.shape.dim, h = s.shape.heads, f = s.shape.ffn;
        Norm n{rows, d, cfg.eps};
        Attention a{rows, h, cfg.kv, s.causal, seq, s.causal ? kSplits : 1};
        for (const auto& layer : s.layers) {
            gpu("vox_rms", rows * 32, {x, layer.norm, norm_buf}, n);
            linear(layer.qkv, rows, norm_buf, qkv_buf);
            gpu("vox_project", rows * layer.qkv.shape.n, {qkv_buf, rope, pos, q_buf, layer.cache},
                Project{rows, h, cfg.kv, s.rotary, s.causal, seq});
            gpu("vox_attention", rows * h * a.splits * 32, {q_buf, layer.cache, pos, partial, attention}, a);
            if (a.splits > 1) gpu("vox_merge", rows * h * kHead, {partial, attention}, a);
            linear(layer.o, rows, attention, update);
            mix(Add, rows, d, x, x, update, s.shape.residual);
            gpu("vox_rms", rows * 32, {x, layer.post, norm_buf}, n);
            linear(layer.gu, rows, norm_buf, gu_buf);
            mix(Swiglu, rows, f, gu_buf, ffn_buf);
            linear(layer.down, rows, ffn_buf, update);
            mix(Add, rows, d, x, x, update, s.shape.residual);
            pace();
        }
        gpu("vox_rms", rows * 32, {x, s.norm, x}, n);
    }

    void encode(View patch) {
        int d = cfg.enc.dim;
        copy(cls, enc_input, d);
        linear(enc_in, cfg.patch, patch, at(enc_input, d));
        transformer(enc_stack, enc_input, cfg.patch + 1, cfg.patch + 1);
        linear(enc_lm, 1, enc_input, enc_result);
    }

    void lm(View input, bool audio) {
        int d = cfg.base.dim;
        copy(input, base_raw, d);
        transformer(base_stack, base_raw, 1, 1);
        if (audio) {
            linear(fsq_in, 1, base_raw, code);
            mix(Fsq, 1, cfg.fsq, code, code, {}, cfg.fsq_scale);
            linear(fsq_out, 1, code, base_hidden);
        } else {
            copy(base_raw, base_hidden, d);
        }
        copy(base_hidden, join, d);
        if (audio) copy(input, at(join, d), d);
        else zero(at(join, d), d);
        linear(fusion, 1, join, res_hidden);
        transformer(res_stack, res_hidden, 1, 1);
        linear(stop_in, 1, base_hidden, stop_hidden);
        mix(Silu, 1, d, stop_hidden, stop_hidden);
        linear(stop_out, 1, stop_hidden, stop);
    }

    void timestep(const Linear& in, const Linear& out, View src, View dst) {
        linear(in, 1, src, time_mid);
        mix(Silu, 1, cfg.dit.dim, time_mid, time_mid);
        linear(out, 1, time_mid, dst);
    }

    static float schedule(int i, int total) {
        float t = float(total - i) / float(total);
        return i == 0 ? 1.0f : t + (std::cos(1.57079632679f * t) - 1.0f + t);
    }

    void diffuse(int steps) {
        int dim = cfg.dit.dim, patch = cfg.patch, seq = 2 * patch + 3;
        linear(dit_base, 1, base_hidden, mu);
        linear(dit_res, 1, res_hidden, at(mu, dim));
        linear(dit_cond, patch, previous, condition);
        const int zero_steps = std::max(1, (steps + 1) / 25);
        if (!cfg.mean_mode && steps > zero_steps) {
            gpu("vox_time", dim, {time_input, delta}, Time{dim, 0, 0});
            timestep(delta_in, delta_out, delta, delta);
        }
        for (int i = zero_steps; i < steps; ++i) {
            float t = schedule(i, steps), dt = t - schedule(i + 1, steps);
            gpu("vox_time", dim, {time_input, time}, Time{dim, t, cfg.mean_mode ? dt : 0.0f});
            if (cfg.mean_mode) timestep(delta_in, delta_out, time, delta);
            timestep(time_in, time_out, time_input, time);
            mix(Add, 1, dim, time, time, delta);
            copy(mu, dit_input, 2 * dim);
            zero(at(dit_input, seq * dim), 2 * dim);
            linear(dit_in, patch, latent, at(dit_input, (3 + patch) * dim));
            for (int batch = 0; batch < 2; ++batch) {
                int start = (batch * seq + 2) * dim;
                copy(time, at(dit_input, start), dim);
                copy(condition, at(dit_input, start + dim), patch * dim);
                if (batch == 1) copy(at(dit_input, (3 + patch) * dim),
                                     at(dit_input, (seq + 3 + patch) * dim), patch * dim);
            }
            transformer(dit_stack, dit_input, 2 * seq, seq);
            for (int b = 0; b < 2; ++b) {
                linear(dit_out, patch, at(dit_input, (b * seq + 3 + patch) * dim),
                       at(velocity, b * patch * cfg.feat));
            }
            gpu("vox_euler", 32, {velocity, guidance, latent}, Euler{patch * cfg.feat, dt}, 32);
            pace();
        }
    }

    void update_history(View input, View hist, Depth p) {
        gpu("vox_history", p.dim, {input, hist}, p);
    }

    void depth(const Filter& f, View input, View y, int rows, int dim, int dilation) {
        Depth p{rows, dim, dilation, 6 * dilation};
        gpu("vox_depth", rows * dim, {input, f.history, f.weight, f.bias, y}, p);
        update_history(input, f.history, p);
    }

public:
    const Config cfg;

    Engine(const char* shader, const char* tfw, int limit, bool interactive, int device)
        : Backend(shader, tfw, interactive, device), cap(limit), cfg(manifest) {
        require(cap > 0 && cap <= cfg.max_length, "max_context is outside the rotary context");
        format = manifest.precision();
        half_bf12 = disable_bf12();
        int dim = cfg.base.dim, max_dim = std::max({dim, cfg.enc.dim, cfg.dit.dim});
        int max_heads = std::max({cfg.base.heads, cfg.res.heads, cfg.enc.heads, cfg.dit.heads});
        int max_ffn = std::max({cfg.base.ffn, cfg.res.ffn, cfg.enc.ffn, cfg.dit.ffn});
        int rows = local_rows(), seq = rows / 2;
        int p = cfg.patch, d = cfg.dit.dim, count = p * cfg.feat;
        rope = tensor("rope", size_t(cfg.max_length) * kHead);
        embedding = weight("embed", size_t(cfg.vocab) * dim * 2);
        cls = tensor("enc.cls", cfg.enc.dim);
        pos = allocate(sizeof(int)); guidance = floats(1);
        latent = floats(count); previous = floats(count); stop_result = floats(2);
        token = floats(dim); enc_result = floats(dim); enc_input = floats((p + 1) * cfg.enc.dim);
        base_raw = floats(dim); base_hidden = floats(dim); res_hidden = floats(dim);
        stop_hidden = floats(dim); stop = floats(2);
        join = floats(dim * 2); code = floats(cfg.fsq);
        dit_input = floats(rows * d); condition = floats(p * d); mu = floats(2 * d);
        time = floats(d); delta = floats(d); time_input = floats(d); time_mid = floats(d);
        velocity = floats(count * 2);
        norm_buf = floats(rows * max_dim); update = floats(rows * max_dim);
        qkv_buf = floats(rows * (max_heads + 2 * cfg.kv) * kHead);
        q_buf = floats(rows * max_heads * kHead); attention = floats(rows * max_heads * kHead);
        partial = floats(max_heads * kSplits * (kHead + 2));
        gu_buf = floats(rows * max_ffn * 2); ffn_buf = floats(rows * max_ffn);
        local_cache = allocate(size_t(2 * seq) * cfg.kv * (4 * kHead));
        if (format != Half) {
            int largest = std::max({dim * 2 * dim, cfg.fsq * dim, max_ffn * max_dim * 2,
                                    (max_heads + 2 * cfg.kv) * kHead * max_dim});
            expanded = allocate(size_t(largest) * 2);
        }
        base_stack = stack("base", cfg.base, true, true);
        res_stack = stack("res", cfg.res, true, false);
        enc_stack = stack("enc", cfg.enc, false, true);
        dit_stack = stack("dit", cfg.dit, false, true);
        enc_in = matrix("enc.in", cfg.enc.dim, cfg.feat, true);
        enc_lm = matrix("enc.lm", dim, cfg.enc.dim, true);
        fsq_in = matrix("fsq.in", cfg.fsq, dim, true);
        fsq_out = matrix("fsq.out", dim, cfg.fsq, true);
        stop_in = matrix("stop.in", dim, dim, true);
        stop_out = matrix("stop.out", 2, dim);
        fusion = matrix("fusion", dim, dim * 2, true);
        dit_base = matrix("dit.base", d, dim, true);
        dit_res = matrix("dit.res", d, dim, true);
        dit_in = matrix("dit.in", d, cfg.feat, true);
        dit_cond = matrix("dit.cond", d, cfg.feat, true);
        dit_out = matrix("dit.out", cfg.feat, d, true);
        time_in = matrix("dit.time.in", d, d, true);
        time_out = matrix("dit.time.out", d, d, true);
        delta_in = matrix("dit.delta.in", d, d, true);
        delta_out = matrix("dit.delta.out", d, d, true);
        init_audio();
        warm_diffusion_weights();
    }

    void prefill(const int* tokens, const float* patches, int count) {
        require(tokens && count > 0 && count <= cap, "Invalid prompt length");
        const int stride = cfg.patch * cfg.feat;
        for (int i = 0; i < count; ++i) {
            require((tokens[i] >= 0 && tokens[i] < cfg.vocab) || (tokens[i] == -1 && patches),
                    "Invalid prompt token or missing audio patch");
        }
        prompt_ready = false;
        zero(previous, stride);
        zero(enc_result, cfg.base.dim);
        for (int i = 0; i < count; ++i) {
            gpu("vox_position", 1, {pos}, Position{i});
            bool audio = tokens[i] == -1;
            if (audio) {
                write(patches + size_t(i) * stride, previous, size_t(stride) * 4);
                encode(previous);
            } else {
                gpu("vox_embed", cfg.base.dim, {embedding, token}, Embed{tokens[i], cfg.base.dim, cfg.embed_scale});
            }
            lm(audio ? enc_result : token, audio);
            pace();
        }
        if (tokens[count - 1] != -1) zero(previous, stride);
        finish();
        position = count;
        prompt_ready = true;
    }

    void step(const float* noise, int steps, float rate, bool graph, float* patch, float* logits) {
        require(prompt_ready && position < cap, "Prefill is required or the context is exhausted");
        require(noise && patch && logits && steps >= 1 && steps <= 64 && std::isfinite(rate) &&
                    rate >= 0 && rate <= 100, "Invalid diffusion inputs");
        int count = cfg.patch * cfg.feat;
        prompt_ready = false;
        write(noise, latent, size_t(count) * sizeof(float));
        write(&rate, guidance, sizeof(rate));
        gpu("vox_position", 1, {pos}, Position{position});
        run_step(graph, unsigned(steps), [&] {
            copy(stop, stop_result, 2);
            diffuse(steps);
            copy(latent, previous, count);
            encode(latent);
            lm(enc_result, true);
        });
        finish();
        read(latent, patch, size_t(count) * sizeof(float));
        read(stop_result, logits, 2 * sizeof(float));
        ++position;
        prompt_ready = true;
    }

    void inspect(float* enc, float* raw, float* base, float* res, float* logits) {
        require(prompt_ready && enc && raw && base && res && logits, "No transformer state to inspect");
        size_t bytes = size_t(cfg.base.dim) * sizeof(float);
        read(enc_result, enc, bytes);
        read(base_raw, raw, bytes);
        read(base_hidden, base, bytes);
        read(res_hidden, res, bytes);
        read(stop, logits, 2 * sizeof(float));
    }

    void reset_audio(int rate) {
        require(rate > 0 && rate <= 96000, "Invalid sample rate conditioning");
        codec_ready = false;
        for (const auto& h : histories) zero(h.first, h.second);
        finish();
        codec_rate = rate;
        codec_ready = true;
    }

    void decode(const float* x, int rows, float* output) {
        require(codec_ready && x && output && rows > 0 && rows <= cfg.patch, "Invalid AudioVAE chunk");
        codec_ready = false;
        int bucket = int(std::lower_bound(cfg.boundaries.begin(), cfg.boundaries.end(), codec_rate)
                         - cfg.boundaries.begin());
        write(x, audio_in, size_t(rows) * cfg.feat * sizeof(float));
        depth(audio_first, audio_in, audio_y, rows, cfg.feat, 1);
        linear(audio_proj, rows, audio_y, audio_x);
        int dim = cfg.channels;
        for (const auto& stage : stages) {
            mix(FilmSnake, rows, dim, audio_x, audio_y, stage.snake, 1,
                at(stage.scale, bucket * dim), at(stage.bias, bucket * dim));
            linear(stage.up, rows, audio_y, audio_expanded, false);
            dim /= 2;
            const int hop = dim * stage.rate;
            gpu("vox_up", rows * hop, {audio_expanded, stage.history, stage.up.bias, audio_x},
                Up{rows, dim, stage.rate});
            copy(at(audio_expanded, (2 * rows - 1) * hop), stage.history, hop);
            rows *= stage.rate;
            pace();
            int dilation = 1;
            for (const auto& unit : stage.units) {
                mix(Snake, rows, dim, audio_x, audio_y, unit.snake);
                depth(unit.depth, audio_y, audio_z, rows, dim, dilation);
                mix(Snake, rows, dim, audio_z, audio_z, unit.post);
                linear(unit.point, rows, audio_z, audio_y);
                mix(Add, rows, dim, audio_x, audio_x, audio_y);
                dilation *= 3;
                pace();
            }
        }
        mix(Snake, rows, dim, audio_x, audio_y, audio_snake);
        Depth p{rows, dim, 1, 6};
        gpu("vox_audio_out", rows * 32, {audio_y, audio_last.history, audio_last.weight, audio_last.bias, wave}, p);
        update_history(audio_y, audio_last.history, p);
        finish();
        read(wave, output, size_t(rows) * sizeof(float));
        codec_ready = true;
    }
};
