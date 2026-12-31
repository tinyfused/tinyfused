// SPDX-License-Identifier: MIT
#pragma once
#include <atomic>
#include "tf_arcface_fold.h"

// The plan engine owns the scratch allocation and its stream. Only the
// InsightFace translation unit loads these entry points.
namespace tfarc {
// The operands of the steps that a convolution took over. Without any, all of them are null.
struct Taken {
    const float *x = nullptr, *shortcut = nullptr;
    float* total = nullptr;
    const float *scale = nullptr, *shift = nullptr;
};

struct Kernels {
    tfcuda::Context& ctx;
    unsigned char* lhs;
    CUfunction face_patches, patches, conv_input, bias, row_linear;
    std::atomic<uint64_t> completions{0};
    static constexpr unsigned scratch_bytes = (1 << 20) * sizeof(float);
    std::vector<Taken> taken;
    std::vector<bool> skipped;  // steps that a convolution took over

    template<class Load, class Source>
    Kernels(tfcuda::Context& context, unsigned char* buffer, const v02::Plan& plan, bool mixed, Load load, Source source)
        : ctx(context), lhs(buffer), taken(plan.dispatches.size()), skipped(plan.dispatches.size()) {
        face_patches = load("if_patches_3x3");
        patches = load("v02_patches");
        conv_input = load("v02_conv_input");
        bias = load("v02_bias");
        row_linear = load("if_row_linear");
        const Folding folding(plan);
        for (size_t i = 0; i < taken.size(); ++i) {
            const auto& conv = plan.dispatches[i];
            const auto g = v02::gemm_shape(conv.step);
            if (!gathers(conv.step) || !(mixed ? g.rows > 0 : dense(conv.step))) continue;
            const auto fold = folding.find(int(i), !mixed && batch_rows(g) < g.rows);
            if (fold.map < 0) continue;
            const auto& map = plan.dispatches[fold.map];
            taken[i] = {source(map.sources[0]), nullptr, nullptr, source(map.sources[1]),
                        map.step.op == 16 ? source(map.sources[2]) : nullptr};
            skipped[fold.map] = true;
            if (fold.sum < 0) continue;
            const auto& sum = plan.dispatches[fold.sum];
            taken[i].x = source(sum.sources[0]);
            taken[i].shortcut = source(sum.sources[1]);
            taken[i].total = const_cast<float*>(source({sum.output, 0}));
            skipped[fold.sum] = true;
        }
    }

    void launch(CUfunction fn, unsigned n, void** args) {
        if (!tfcuda::launch_kernel(ctx, fn, (n + 127u) / 128u, 1, 1, 128, 1, 1, 0, args))
            throw std::runtime_error(ctx.last_error);
    }

    static bool gathers(const v02::Step& s) {
        const auto* p = s.p;
        return s.op == 7 && !p[13] && p[12] == 1 && p[6] == 3 && p[7] == 3 &&
            p[10] == 1 && p[11] == 1 && p[4] % 4 == 0 &&
            (p[8] == 1 || p[8] == 2) && (p[9] == 1 || p[9] == 2) &&
            p[2] == 1 + (p[0] - 1) / p[8] && p[3] == 1 + (p[1] - 1) / p[9];
    }

    void expand(const float* x, Taken t, v02::Step s, int offset, int half_out) {
        if (t.x) x = t.x;
        if (gathers(s) && !(uintptr_t(x) & 15)) {
            // FP32 streams whole output rows of im2col through bounded scratch.
            unsigned first_row = unsigned(offset) / (9u * s.p[4]);
            void* args[] = {&x, &lhs, &s, &first_row, &half_out, &t.shortcut, &t.total, &t.scale, &t.shift};
            launch(face_patches, s.count / 12, args);
            return;
        }
        void* args[] = {&x, &lhs, &s, &offset};
        launch(half_out ? conv_input : patches, s.count, args);
    }

    static bool dense(const v02::Step& s) {
        const auto g = v02::gemm_shape(s);
        if (g.rows < 16 || g.cols < 16 || g.width < 32 || (g.width | g.cols) % 4) return false;
        return s.op == 3 || (g.width <= 16384 && int64_t(g.rows) * g.width <= INT32_MAX);
    }

    // A few long rows are too thin for a GEMM and too long for one thread per output.
    bool encode_rows(const float** src, float* y, v02::Step s) {
        const int rows = s.p[0], width = s.p[1], cols = s.p[2];
        if (s.op != 3 || rows >= 16 || width < 256 || width % 4 ||
            ((uintptr_t(src[0]) | uintptr_t(src[1])) & 15)) return false;
        void* args[] = {src, src + 1, src + 2, &y, &s};
        if (!tfcuda::launch_kernel(ctx, row_linear, cols, rows, 1, 256, 1, 1, 0, args))
            throw std::runtime_error(ctx.last_error);
        return true;
    }

    // Stream im2col through one bounded allocation per plan, even when
    // the full patch tensor is much larger. No temporary for linear layers.
    static int batch_rows(v02::Gemm g) {
        return std::min(g.rows, ((1 << 20) / g.width / 16) * 16);
    }

    void encode_dense(const float* x, const Taken& t, const float* w, const float* b, float* y, v02::Step s) {
        auto g = v02::gemm_shape(s);
        const bool fuse = ctx.sm_arch >= 80 && !((uintptr_t(b) | uintptr_t(y)) & 15);
        const int rows = s.op == 7 ? batch_rows(g) : g.rows;
        for (int start = 0; start < g.rows; start += rows) {
            const int count = std::min(rows, g.rows - start);
            if (s.op == 7) {
                int offset = start * g.width;
                s.count = count * g.width;
                expand(x, t, s, offset, 0);
            }
            const void* input = s.op == 7 ? static_cast<const void*>(lhs) : x;
            if (!tfcuda::lt_gemm_nt(ctx, count, g.cols, g.width, CUDA_R_32F, input,
                    CUDA_R_32F, w, CUDA_R_32F, y + start * g.cols, 1, 0,
                    fuse ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT,
                    fuse ? b : nullptr)) throw std::runtime_error(ctx.last_error);
        }
        if (!fuse) {
            int n = g.rows * g.cols;
            void* args[] = {&y, &b, &n, &g.cols};
            launch(bias, n, args);
        }
    }

};
}  // namespace tfarc
