// SPDX-License-Identifier: MIT
// The decoder of the codec of Qwen3-TTS, from the 16 codes of each frame to 1920 samples: a decoder of 8 layers that sees 72
// frames, two steps that double the rows, then the convolutions that take nearly all of the time. No row depends on a later
// one. Activations go from kernel to kernel in FP16, residuals of the layers and all sums are FP32. The weights belong to the
// caller.
#pragma once

namespace {

class TtsCodec {
    using Buffer = CudaBackend::Buffer;
    using View = CudaBackend::View;
    static constexpr int latent = 1024, widest = 1536, stages = 4, units = 3;
    static constexpr int layers = 8, dim = 512, ffn = 1024, window = 72, doublings = 2;
    static constexpr int rates[stages] = {8, 5, 4, 3}, dilations[units] = {1, 3, 9};
    static constexpr int samples = 8 * 5 * 4 * 3, last_channels = widest >> stages;
    enum { add = 1, keep = 2, snake = 4 };

    struct Conv { View w, bias, wave; };
    struct Unit { int length, dilation, last; };
    // Weights that add to a residual have its factors in them, times a power of two that keeps FP16 exact enough.
    struct Layer { View in, qkv, out, post, gates, down; float out_scale, down_scale; };
    struct Doubling { Conv up; View depth, depth_bias, norm, norm_bias, wide, wide_bias, narrow, narrow_bias, gamma; };
    // As in tf_qwen3_asr_cuda.cuh.
    struct Shape { int length, in, out, period, taps, dilation, flags; };

public:
    static constexpr int weight_count = 9 + 6 * layers + 11 * doublings + 3 * (1 + stages * (1 + 2 * units)) + 2;
    CudaBackend gpu;

    // scales: of the two matrices of each layer that add to its residual, what undoes their power of two.
    TtsCodec(const char* shader, const void* const* weights, int count, const float* scales, int table, float rms_eps, float ln_eps)
        : table(table), rms_eps(rms_eps), ln_eps(ln_eps) {
        require(count == weight_count && scales && table > 0 && rms_eps > 0 && ln_eps > 0, "Unsupported Qwen3-TTS codec");
        for (int i = 0; i < count; ++i) require(weights[i] != nullptr, "Missing Qwen3-TTS codec weight");
        gpu.start(shader);
        auto next = [&] { return View{const_cast<void*>(*weights++)}; };
        for (View* v : {&tables, &first.w, &first.bias, &enter, &enter_bias, &inverse, &norm, &leave.w, &leave.bias}) *v = next();
        for (Layer& l : stack) {
            l = {next(), next(), next(), next(), next(), next(), scales[0], scales[1]};
            scales += 2;
        }
        for (Doubling& d : ups) d = {{next(), next(), View{nullptr}}, next(), next(), next(), next(), next(), next(), next(), next(), next()};
        for (Conv& c : convs) c = {next(), next(), next()};
        last = {next(), next(), View{nullptr}};
        k_conv = gpu.kernel("tts_conv");
        k_unit = gpu.kernel("tts_unit_96");
        k_wave = gpu.kernel("tts_wave");
        k_codes = gpu.kernel("tts_codes");
        k_rope = gpu.kernel("tts_codec_rope");
        k_attention = gpu.kernel("tts_codec_attention");
        k_depth = gpu.kernel("tts_codec_depth");
        k_scale = gpu.kernel("tts_codec_scale");
    }
    ~TtsCodec() { gpu.abort(); }

    // codes: [texts, 16, frames]. wave: [texts, (frames - from) * 1920], without the samples of the first `from` frames, which
    // the convolutions then take for zeros.
    void run(const long long* codes, int texts, int frames, int from, float* wave) {
        require(codes && wave && texts > 0 && frames > 0 && frames <= 1 << 16 && from >= 0 && from < frames, "Invalid Qwen3-TTS codec input");
        // The last stage needs the most room. Some texts at a time keep each buffer below 512 MB, and the GPU busy.
        const size_t each = size_t(frames - from) * 4 * samples * last_channels;
        const int most = int(std::max<size_t>(1, (size_t(1) << 28) / each));
        for (Buffer* b : {&now, &then, &residual}) gpu.reserve(*b, std::min(texts, most) * std::max(each, size_t(frames) * 4 * latent) * 2);
        for (int first = 0; first < texts; first += most) {
            const int n = std::min(most, texts - first);
            View x = rows_of(View{const_cast<long long*>(codes) + size_t(first) * 16 * frames}, n, frames);
            if (from) {
                const size_t row = latent * 2, line = size_t(frames - from) * 4 * row;
                gpu.reserve(rest, n * line);
                gpu.check_cuda(cudaMemcpy2DAsync(rest.ptr, line, static_cast<uint8_t*>(x.ptr) + size_t(from) * 4 * row, size_t(frames) * 4 * row,
                                                 line, n, cudaMemcpyDeviceToDevice, gpu.ctx.stream), "CUDA copy");
                x = gpu.view(rest, 0);
            }
            decode(x, n, (frames - from) * 4, View{wave + size_t(first) * (frames - from) * 4 * samples});
        }
        gpu.finish();
        gpu.flush_cache();
    }

private:
    std::array<Conv, 1 + stages * (1 + 2 * units)> convs;
    Conv last, first, leave;
    std::array<Layer, layers> stack;
    std::array<Doubling, doublings> ups;
    View tables, enter, enter_bias, inverse, norm;
    int table;
    float rms_eps, ln_eps;
    Buffer now, then, residual, rest;
    Buffer x32, xn, wide32, q, k, v, a, act;
    CUfunction k_conv, k_unit, k_wave, k_codes, k_rope, k_attention, k_depth, k_scale;

    // From codes to 4 rows of 1024 channels for each frame, in one of the buffers of the convolutions.
    View rows_of(View codes, int texts, int frames) {
        const int m = texts * frames;
        const size_t rows = size_t(m) << doublings;
        gpu.reserve(x32, size_t(m) * dim * 4);
        gpu.reserve(xn, rows * latent * 2);
        gpu.reserve(wide32, std::max(size_t(m) * 3 * latent, rows * 4 * latent) * 4);
        for (Buffer* b : {&q, &k, &v, &a}) gpu.reserve(*b, size_t(m) * latent * 2);
        gpu.reserve(act, std::max(size_t(m) * 2 * ffn, rows * 4 * latent) * 2);
        const View y0 = gpu.view(now, 0), y1 = gpu.view(then, 0), x = gpu.view(x32, 0), n = gpu.view(xn, 0), w = gpu.view(wide32, 0), z = gpu.view(act, 0);
        const View vq = gpu.view(q, 0), vk = gpu.view(k, 0), vv = gpu.view(v, 0), va = gpu.view(a, 0);
        auto causal = [&](View from, const Conv& c, View to, int length, int in, int out, int period, int taps) {
            gpu.run(k_conv, {ceil_div(out, 96), ceil_div(length, 128), texts}, {384}, from, c.w, c.bias, View{nullptr}, View{nullptr}, to,
                    Shape{length, in, out, period, taps, 1, 0});
        };
        auto rms = [&](View weight) { gpu.run(Kernel::rmsnorm_f16, {m}, {128}, x, weight, n, AsrNormParams{m, dim, rms_eps}); };
        gpu.run(k_codes, {frames, texts}, {128}, codes, tables, y0, frames, table);
        causal(y0, first, y1, frames, dim, latent, latent, 3);
        gpu.gemm(y1, enter, x, m, dim, latent, true, false, 1);
        gpu.run(Kernel::bias_float, {ceil_div(m * dim, 256)}, {256}, x, enter_bias, AsrBias{m, dim, 0});
        for (const Layer& l : stack) {
            rms(l.in);
            gpu.gemm(n, l.qkv, w, m, 3 * latent, dim, true, false, 1);
            gpu.run(k_rope, {6 * m}, {256}, w, inverse, vq, vk, vv, m, frames);
            gpu.run(k_attention, {2 * m}, {256}, vq, vk, vv, va, m, frames, int(window));
            gpu.gemm(va, l.out, x, m, dim, latent, true, true, l.out_scale);
            rms(l.post);
            gpu.gemm(n, l.gates, z, m, 2 * ffn, dim, false, false, 1);
            gpu.run(Kernel::swiglu_f16, {ceil_div(ffn / 4, 64), ceil_div(m, 4)}, {64, 4}, z, va, AsrActParams{m, ffn, swiglu_scale});
            gpu.gemm(va, l.down, x, m, dim, ffn, true, true, l.down_scale / swiglu_scale);
        }
        rms(norm);
        causal(n, leave, y0, frames, dim, latent, latent, 1);
        View from = y0, to = y1;
        for (const Doubling& d : ups) {
            causal(from, d.up, to, frames, latent, 2 * latent, latent, 1);
            frames *= 2;
            const int r = texts * frames;
            gpu.run(k_depth, {2 * r}, {256}, to, d.depth, d.depth_bias, w, r, frames);
            gpu.run(Kernel::layernorm, {r}, {128}, w, d.norm, d.norm_bias, n, AsrNormParams{r, latent, ln_eps});
            gpu.gemm(n, d.wide, w, r, 4 * latent, latent, true, false, 1);
            gpu.run(Kernel::bias_half, {16 * r}, {256}, w, d.wide_bias, z, AsrBias{r, 4 * latent, 1});
            gpu.gemm(z, d.narrow, w, r, latent, 4 * latent, true, false, 1);
            gpu.run(k_scale, {r}, {256}, to, w, d.narrow_bias, d.gamma, r);
            std::swap(from, to);
        }
        return from;
    }

    void decode(View x, int texts, int length, View wave) {
        View y = gpu.view(now, 0), spare = gpu.view(then, 0);
        if (y.ptr == x.ptr) std::swap(y, spare);
        const View kept = gpu.view(residual, 0);
        const Conv* c = convs.data();
        auto conv = [&](int in, int out, int period, int taps, int dilation, int flags) {
            gpu.run(k_conv, {ceil_div(out, 96), ceil_div(length, 128), texts}, {384}, x, c->w, c->bias, c->wave, kept, y,
                    Shape{length, in, out, period, taps, dilation, flags});
            ++c;
            x = y;
            std::swap(y, spare);
        };
        conv(latent, widest, widest, 7, 1, snake);
        for (int s = 0; s < stages; ++s) {
            const int in = widest >> s, out = in / 2;
            const bool joined = out == 96;  // one kernel holds all channels
            conv(in, rates[s] * out, out, 2, 1, joined ? 0 : keep | snake);
            length *= rates[s];
            for (int u = 0; u < units; ++u) {
                const bool more = u + 1 < units;
                if (joined) {
                    const int shared = (128 + 6 * dilations[u]) * (out + 8) * 2 + out * 96;  // bytes, at most 46 KB
                    gpu.run_shared(k_unit, shared, {ceil_div(length, 128), texts}, {384}, x, c[-1].wave, c->w, c->bias, c->wave,
                                   c[1].w, c[1].bias, c[1].wave, y, Unit{length, dilations[u], !more});
                    c += 2;
                    x = y;
                    std::swap(y, spare);
                    continue;
                }
                conv(out, out, out, 7, dilations[u], snake);
                conv(out, out, out, 1, 1, more ? add | keep | snake : add | snake);
            }
        }
        gpu.run(k_wave, {ceil_div(length, 128), texts}, {128}, x, last.w, last.bias, wave, length);
    }
};

template <class F>
int codec_invoke(void* ptr, F&& fn) {
    last_error.clear();
    if (!ptr) { last_error = "Invalid Qwen3-TTS codec handle"; return -1; }
    auto* e = static_cast<TtsCodec*>(ptr);
    TFCUDA_GUARD_CALL((&e->gpu), last_error, -1);
    try {
        fn(*e);
        return 0;
    } catch (const std::exception& error) {
        e->gpu.abort();
        last_error = error.what();
        return -1;
    }
}
}  // namespace

extern "C" {

void* tf_qwen3_codec_create(const char* shader, const void* const* weights, int count, const float* scales, int table, float rms_eps, float ln_eps) {
    last_error.clear();
    try {
        require(weights != nullptr, "Missing Qwen3-TTS codec weights");
        return new TtsCodec(shader, weights, count, scales, table, rms_eps, ln_eps);
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

void tf_qwen3_codec_destroy(void* ptr) { delete static_cast<TtsCodec*>(ptr); }

int tf_qwen3_codec_run(void* h, const long long* codes, int texts, int frames, int from, float* wave) {
    return codec_invoke(h, [&](TtsCodec& e) { e.run(codes, texts, frames, from, wave); });
}

}  // extern "C"
