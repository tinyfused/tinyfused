// SPDX-License-Identifier: MIT
// Shared host-side CLAP schedule, instantiated with the Metal and CUDA drivers.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace clap {

constexpr int mel_frames = 1001;
constexpr int mel_bins = 64;
constexpr int max_batch = 32;
constexpr int embed_dim = 512;
constexpr int text_dim = 768;
constexpr int text_limit = 512;
constexpr std::array<int, 4> depths{2, 2, 6, 2};

enum Slot {
    Weights, Input, Flags, State, Work, Delta, Hidden, Qkv, Attn, Local, Head, Proj, Output, Slots
};

struct Ref {
    Slot slot = Weights;
    size_t off = 0;
    Ref() = default;
    Ref(Slot s, size_t offset = 0) : slot(s), off(offset) {}
};

// Matches the device parameters in both backends.
struct Params {
    int rows = 0;
    int d = 0;
    int k = 0;
    int grid = 0;
    int shift = 0;
    int batch = 0;
    int seq = 0;
    int mode = 0;
    int base = 0;
    float eps = 0.0f;
};
static_assert(sizeof(Params) == 40);

enum class Kernel {
    Patch, BiasAct, Norm, AffInput, AffMix, Pool, Merge, Embed, AudioAttn, TextAttn, Normalize, Count
};

constexpr std::array<const char*, size_t(Kernel::Count)> kernel_names{
    "clap_patch", "clap_bias_act", "clap_norm", "clap_aff_input", "clap_aff_mix",
    "clap_pool", "clap_merge", "clap_embed", "clap_audio_attn", "clap_text_attn", "clap_normalize"
};

enum Activation { Identity, Gelu, Relu, Tanh, Add };
enum NormInput { Plain, PreResidual, PostResidual, MergeResidual };

// Whether a driver's norm kernel takes the residual sum, and the patch merge, that come before it.
// A driver says so with `static constexpr bool fuses_sums = true`.
template <class Driver, class = void>
struct FusesSums : std::false_type {};
template <class Driver>
struct FusesSums<Driver, std::enable_if_t<Driver::fuses_sums>> : std::true_type {};

struct Affine {
    Ref w, b;
};

struct Layer {
    Affine qkv, out, up, down, norm_a, norm_f;
    Ref relative;
};

struct Schedule {
    Affine bn, patch, crops, patch_norm, local_up, local_down, global_up, global_down;
    std::array<std::array<Layer, 6>, 4> audio_layers;
    std::array<Affine, 3> merge_norm;
    std::array<Ref, 3> merge;
    Affine final_norm, audio_up, audio_down;
    Ref word, pos, type;
    Affine emb_norm;
    std::array<Layer, 12> text_layers;
    Affine pool, text_up, text_down;

    template <class Lookup>
    void bind(Lookup weight) {
        auto vec = [&](const std::string& name, size_t d) { return weight(name, 4 * d); };
        auto norm = [&](const std::string& name, size_t d) {
            return Affine{vec(name + ".w", d), vec(name + ".b", d)};
        };
        auto linear = [&](const std::string& name, size_t n, size_t k) {
            return Affine{weight(name + ".w", 2 * n * k), vec(name + ".b", n)};
        };
        auto layer = [&](const std::string& name, int d, bool audio) {
            Layer x;
            x.qkv = linear(name + ".qkv", 3 * d, d);
            x.out = linear(name + ".out", d, d);
            x.up = linear(name + ".up", 4 * d, d);
            x.down = linear(name + ".down", d, 4 * d);
            x.norm_a = norm(name + ".norm_a", d);
            x.norm_f = norm(name + ".norm_f", d);
            if (audio) x.relative = vec(name + ".relative", size_t(225) * (d / 24));
            return x;
        };
        bn = norm("a.bn", 64);
        patch = linear("a.patch", 96, 16);
        crops = linear("a.crops", 96, 48);
        patch_norm = norm("a.patch_norm", 96);
        local_up = linear("a.local_up", 24, 96);
        local_down = linear("a.local_down", 96, 24);
        global_up = linear("a.global_up", 24, 96);
        global_down = linear("a.global_down", 96, 24);
        for (size_t s = 0; s < depths.size(); ++s) {
            std::string stage = "a." + std::to_string(s);
            int d = 96 << s;
            for (int l = 0; l < depths[s]; ++l)
                audio_layers[s][l] = layer(stage + "." + std::to_string(l), d, true);
            if (s < merge.size()) {
                merge_norm[s] = norm(stage + ".merge_norm", 4 * d);
                merge[s] = weight(stage + ".merge.w", size_t(2 * d) * (4 * d) * 2);
            }
        }
        final_norm = norm("a.final_norm", 768);
        audio_up = linear("a.project_up", 512, 768);
        audio_down = linear("a.project_down", 512, 512);
        word = weight("t.word", size_t(50265) * text_dim * 2);
        pos = weight("t.pos", size_t(514) * text_dim * 2);
        type = weight("t.type", text_dim * 2);
        emb_norm = norm("t.emb_norm", text_dim);
        for (size_t l = 0; l < text_layers.size(); ++l)
            text_layers[l] = layer("t." + std::to_string(l), text_dim, false);
        pool = linear("t.pool", 768, 768);
        text_up = linear("t.project_up", 512, 768);
        text_down = linear("t.project_down", 512, 512);
        vec("logit_scale_a", 1);
        vec("logit_scale_t", 1);
    }

    static std::array<size_t, Slots> scratch(int batch, int seq, bool fusion) {
        const size_t rows = size_t(batch) * (seq ? seq : 4096);
        const size_t c = seq ? text_dim : 96;
        const size_t h = rows * c * 2;
        std::array<size_t, Slots> sizes{};
        sizes[Input] = seq ? rows * 3 * sizeof(int)
                           : size_t(batch) * 4 * mel_frames * mel_bins * sizeof(float);
        sizes[Flags] = size_t(batch) * sizeof(int);
        sizes[State] = sizes[Work] = sizes[Delta] = sizes[Attn] = h;
        sizes[Hidden] = 4 * h;
        sizes[Qkv] = 3 * h;
        sizes[Local] = fusion ? h : 0;
        sizes[Head] = sizes[Proj] = size_t(batch) * text_dim * 2;
        sizes[Output] = size_t(batch) * embed_dim * sizeof(float);
        return sizes;
    }

    template <class Driver>
    void audio(Driver& gpu, int batch, bool fusion) const {
        constexpr int tiles = 64 * 64;
        constexpr bool fused = FusesSums<Driver>::value;
        int rows = batch * tiles;
        auto patchify = [&](int width, const Affine& linear, Slot dst) {
            gpu.items(Kernel::Patch, rows * 4 * width, {rows, width},
                      {Input, Flags, bn.w, bn.b, Work});
            gpu.gemm(rows, 96, 4 * width, Work, linear.w, dst);
        };
        patchify(4, patch, State);
        activate(gpu, rows, 96, State, patch.b, Identity);
        if (fusion) {
            patchify(12, crops, Local);
            gpu.items(Kernel::AffInput, rows * 96, {rows, 96},
                      {State, Local, crops.b, Flags, Work});
            gpu.group(Kernel::Pool, batch * 3, 128, {batch, 96, tiles}, {Work, Head});
            gpu.gemm(rows, 24, 96, Work, local_up.w, Hidden);
            activate(gpu, rows, 24, Hidden, local_up.b, Relu);
            gpu.gemm(rows, 96, 24, Hidden, local_down.w, Delta);
            gpu.gemm(batch, 24, 96, Head, global_up.w, Proj);
            activate(gpu, batch, 24, Proj, global_up.b, Relu);
            gpu.gemm(batch, 96, 24, Proj, global_down.w, Head);
            gpu.items(Kernel::AffMix, rows * 96, {rows, 96},
                      {State, Local, Delta, Head, local_down.b, global_down.b, Flags});
        }
        layer_norm(gpu, rows, 96, State, State, patch_norm, 1e-5f);

        for (size_t s = 0; s < depths.size(); ++s) {
            int grid = 64 >> s;
            int d = 96 << s;
            rows = batch * grid * grid;
            for (int l = 0; l < depths[s]; ++l) {
                const auto& w = audio_layers[s][l];
                if (fused && l > 0)
                    layer_norm(gpu, rows, d, Delta, Work, w.norm_a, 1e-5f,
                               PreResidual, audio_layers[s][l - 1].down.b);
                else
                    layer_norm(gpu, rows, d, State, Work, w.norm_a, 1e-5f);
                project_qkv(gpu, rows, d, Work, w.qkv);
                const int shift = grid > 8 && (l & 1) ? 4 : 0;
                gpu.audio_attention({rows, d, 0, grid, shift, batch, 64},
                                    {Qkv, w.qkv.b, w.relative, Flags, Attn});
                gpu.gemm(rows, d, d, Attn, w.out.w, Delta);
                layer_norm(gpu, rows, d, Delta, Work, w.norm_f, 1e-5f,
                           PreResidual, w.out.b);
                gpu.gemm(rows, 4 * d, d, Work, w.up.w, Hidden);
                activate(gpu, rows, 4 * d, Hidden, w.up.b, Gelu);
                gpu.gemm(rows, d, 4 * d, Hidden, w.down.w, Delta);
                if (!fused) activate(gpu, rows, d, Delta, w.down.b, Add, State);
            }
            if (s < merge.size()) {
                if (fused) {
                    const Ref bias = audio_layers[s][depths[s] - 1].down.b;
                    gpu.group(Kernel::Norm, rows / 4, 128,
                              {rows / 4, 4 * d, 0, grid, 0, 0, 0, MergeResidual, 0, 1e-5f},
                              {Delta, Work, merge_norm[s].w, merge_norm[s].b, State, bias});
                } else {
                    gpu.items(Kernel::Merge, rows * d, {rows, d, 0, grid}, {State, Work});
                    layer_norm(gpu, rows / 4, 4 * d, Work, Work, merge_norm[s], 1e-5f);
                }
                gpu.gemm(rows / 4, 2 * d, 4 * d, Work, merge[s], State);
            }
        }
        if (fused)
            layer_norm(gpu, rows, text_dim, Delta, State, final_norm, 1e-5f,
                       PostResidual, audio_layers[3][depths[3] - 1].down.b);
        else
            layer_norm(gpu, rows, text_dim, State, State, final_norm, 1e-5f);
        gpu.group(Kernel::Pool, batch * (text_dim / 32), 128,
                  {batch, text_dim, 64}, {State, Head});
        project(gpu, batch, Head, audio_up, audio_down);
    }

    template <class Driver>
    void text(Driver& gpu, int batch, int seq) const {
        int rows = batch * seq;
        constexpr int d = text_dim;
        Params embed{rows, d};
        embed.eps = 1e-12f;
        gpu.group(Kernel::Embed, rows, 128, embed,
                  {Input, word, pos, type, emb_norm.w, emb_norm.b, State});
        for (const auto& w : text_layers) {
            project_qkv(gpu, rows, d, State, w.qkv);
            gpu.text_attention({rows, d, 0, 0, 0, batch, seq},
                               {Qkv, w.qkv.b, w.qkv.b, Input, Attn});
            gpu.gemm(rows, d, d, Attn, w.out.w, Delta);
            layer_norm(gpu, rows, d, Delta, State, w.norm_a, 1e-12f,
                       PostResidual, w.out.b);
            gpu.gemm(rows, 4 * d, d, State, w.up.w, Hidden);
            activate(gpu, rows, 4 * d, Hidden, w.up.b, Gelu);
            gpu.gemm(rows, d, 4 * d, Hidden, w.down.w, Delta);
            layer_norm(gpu, rows, d, Delta, State, w.norm_f, 1e-12f,
                       PostResidual, w.down.b);
        }
        gpu.items(Kernel::Pool, batch * d, {batch, d, seq, 0, 0, 0, 0, 1},
                  {State, Head});
        gpu.gemm(batch, d, d, Head, pool.w, Proj);
        activate(gpu, batch, d, Proj, pool.b, Tanh);
        project(gpu, batch, Proj, text_up, text_down);
    }

private:
    // The attention kernels add the bias, unless the driver's matmul has added it.
    template <class Driver>
    static void project_qkv(Driver& gpu, int rows, int d, Slot input, const Affine& qkv) {
        if constexpr (FusesSums<Driver>::value) gpu.affine(rows, 3 * d, d, input, qkv, Qkv);
        else gpu.gemm(rows, 3 * d, d, input, qkv.w, Qkv);
    }

    template <class Driver>
    static void activate(Driver& gpu, int rows, int d, Slot input, Ref bias,
                         Activation act, Slot residual = State) {
        gpu.items(Kernel::BiasAct, rows * d, {rows, d, 0, 0, 0, 0, 0, act},
                  {input, bias, residual});
    }

    template <class Driver>
    static void layer_norm(Driver& gpu, int rows, int d, Slot input, Slot output,
                           const Affine& norm, float eps, NormInput mode = Plain, Ref bias = {}) {
        gpu.group(Kernel::Norm, rows, d <= 192 ? 32 : 128,
                  {rows, d, 0, 0, 0, 0, 0, mode, 0, eps},
                  {input, output, norm.w, norm.b, State, bias});
    }

    template <class Driver>
    static void project(Driver& gpu, int batch, Slot input, const Affine& up, const Affine& down) {
        gpu.gemm(batch, embed_dim, text_dim, input, up.w, Work);
        activate(gpu, batch, embed_dim, Work, up.b, Relu);
        gpu.gemm(batch, embed_dim, embed_dim, Work, down.w, Delta);
        gpu.group(Kernel::Normalize, batch, 128, {batch, embed_dim}, {Delta, down.b, Output});
    }
};

inline bool validate_text(const int* tokens, int batch, int seq) {
    if (!tokens || batch < 1 || batch > max_batch || seq < 1 || seq > text_limit)
        return false;
    for (int b = 0; b < batch; ++b) {
        bool visible = false;
        for (int i = 0; i < seq; ++i) {
            const int* row = tokens + 3 * (b * seq + i);
            if (row[0] < 0 || row[0] >= 50265 || row[1] < 0 || row[1] >= 514 ||
                (row[2] != 0 && row[2] != 1))
                return false;
            visible |= row[2] != 0;
        }
        if (!visible) return false;
    }
    return true;
}

inline bool validate_audio(const float* mel, const int* flags, int batch, bool& fusion) {
    if (!mel || !flags || batch < 1 || batch > max_batch) return false;
    for (int b = 0; b < batch; ++b) {
        if (flags[b] != 0 && flags[b] != 1) return false;
        fusion |= flags[b] != 0;
    }
    return true;
}

} // namespace clap
