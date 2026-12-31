// SPDX-License-Identifier: MIT
// AudioVAE operations on tensors borrowed from the caller. They run on the caller's
// stream, in its order, without copies or synchronization.
#pragma once

struct Audio {
    enum Op { Snake, Depth, Overlap, Ops };
    struct Shape { int channels, frames, step; };

    tfcuda::Context ctx;
    std::array<CUfunction, Ops> kernels{};

    Audio(const char* shader, int device) {
        const std::string code = shader ? tfcuda::read_text_file_str(shader) : "";
        check(!code.empty(), "Could not read the VoxCPM2 AudioVAE shader");
        const char* names[] = {"vox_audio_snake", "vox_audio_depth", "vox_audio_overlap"};
        bool ready = tfcuda::init_context(ctx, device, 0);
        CUmodule mod = ready ? tfcuda::compile_or_load_module(ctx, "tf_voxcpm2_audio", code) : nullptr;
        for (int op = 0; mod && op < Ops; ++op) kernels[op] = tfcuda::get_kernel(ctx, mod, names[op]);
        if (!mod || std::count(kernels.begin(), kernels.end(), nullptr)) {
            const std::string message = ctx.last_error;
            tfcuda::destroy_context(ctx);
            throw std::runtime_error(message);
        }
    }

    ~Audio() { tfcuda::destroy_context(ctx); }

    // Launched work belongs to the caller's stream; there is nothing to drain here.
    void discard() noexcept {}

    float* borrow(uintptr_t ptr, size_t count, uintptr_t stream) {
        tfcuda::DeviceSpanT<float> span;
        check(tfcuda::make_device_span_t(ptr, count, stream, ctx.device_id, span, ctx.last_error), ctx.last_error);
        return span.data;
    }

    void run(int op, Shape p, uintptr_t x, uintptr_t w, uintptr_t b, uintptr_t y, uintptr_t stream) {
        constexpr int limit = 1 << 24, block = 256;
        check(op >= 0 && op < Ops && p.channels > 0 && p.frames > 0 && p.step > 0 && p.step <= 16 &&
              p.channels <= limit / p.frames && (op != Overlap || p.frames % p.step == 0),
              "Invalid VoxCPM2 AudioVAE shape");
        const size_t c = p.channels, n = c * p.frames;
        float* in = borrow(x, op == Overlap ? 2 * n : n, stream);
        float* weight = op == Overlap ? nullptr : borrow(w, op == Depth ? 7 * c : c, stream);
        float* bias = op == Snake ? nullptr : borrow(b, c, stream);
        float* out = borrow(y, n, stream);
        void* args[] = {&in, &weight, &bias, &out, &p};
        const auto status = cuLaunchKernel(kernels[op], (n + block - 1) / block, 1, 1, block, 1, 1, 0,
                                           reinterpret_cast<CUstream>(stream), args, nullptr);
        check(status == CUDA_SUCCESS, "VoxCPM2 AudioVAE launch failed");
    }
};
