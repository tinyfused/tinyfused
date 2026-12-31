// SPDX-License-Identifier: MIT
#pragma once
#include "tf_turn_prefix.h"
#include "tf_turn_kernels.h"
#include <atomic>

namespace tfturn {
// The enclosing plan owns the CUDA context, streams and scratch allocation.
// Keep specialized operators out of the generic voice, face and pose dispatcher.
class Kernels {
    tfcuda::Context& ctx;
    unsigned char* lhs;
    CUfunction rows, time_norm, patches, bias, attention, position, pool;

    void launch(CUfunction fn, unsigned x, unsigned y, unsigned threads, void** args) {
        if (!tfcuda::launch_kernel(ctx, fn, x, y, 1, threads, 1, 1, 0, args))
            throw std::runtime_error(ctx.last_error);
    }

    // Stream im2col through one bounded allocation per plan, even when
    // the full patch tensor is much larger. No temporary for linear layers.
    static int batch_rows(v02::Gemm g) {
        return std::min(g.rows, ((1 << 20) / g.width / 16) * 16);
    }

    void encode_dense(const float* x, const float* w, const float* b, float* y, v02::Step s) {
        auto g = v02::gemm_shape(s);
        const bool fuse = ctx.sm_arch >= 80;
        const int rows = s.op == 7 ? batch_rows(g) : g.rows;
        for (int start = 0; start < g.rows; start += rows) {
            const int count = std::min(rows, g.rows - start);
            if (s.op == 7) {
                int offset = start * g.width;
                s.count = count * g.width;
                void* args[] = {&x, &lhs, &s, &offset};
                launch(patches, (s.count + 127) / 128, 1, 128, args);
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
            launch(bias, (n + 127) / 128, 1, 128, args);
        }
    }

public:
    template<class Loader>
    Kernels(tfcuda::Context& context, unsigned char* scratch, Loader load)
        : ctx(context), lhs(scratch), rows(load("v02_rows")),
          time_norm(load("v02_time_norm_welford")), patches(load("v02_patches")),
          bias(load("v02_bias")), attention(load("v02_attention_turn4")),
          position(load("v02_turn_pos_implicit")), pool(load("v02_turn_pool_index")) {}

    // Only called after validation of all 184 steps, including the two
    // different length computations and the full-width normalization.
    bool encode(size_t index, v02::Step step, const float** src, float* dst) {
        void* args[] = {src, src+1, src+2, src+3, &dst, &step};
        if (index == 4) {
            launch(time_norm, 128, 1, 512, args);
        } else if (index == 21) {
            int n = step.p[1];
            void* conv[] = {src, src+1, src+2, &dst, &n};
            launch(position, (n+16)/16, 16, 128, conv);
        } else if (index == 173) {
            void* length[] = {src, &dst};
            launch(pool, 1, 1, 1, length);
        } else if (step.op == 9 && step.p[0] >= 192) {
            launch(attention, (step.p[0]+15)/16, 12, 128, args);
        } else if (step.op == 4 || step.op == 13) {
            launch(rows, step.op == 4 ? step.p[0] : 1, 1, 256, args);
        } else {
            const auto g = v02::gemm_shape(step);
            if (g.rows < 16 || g.cols < 16 || g.width < 32) return false;
            encode_dense(src[0], src[1], src[2], dst, step);
        }
        return true;
    }

    // Smaller M can select a different split-K reduction from M=799 even in
    // IEEE FP32. Keep the full graph's algorithm on the private short plan
    // only if cuBLASLt validates it for the smaller descriptors and scratch.
    // This does not alter the disk autotune cache or any other engine.
    bool pin_prefix_gemms(int width) {
        bool any = false;
        for (auto& entry : ctx.gemm_cache) {
            auto key = entry.first;
            if (key.M != width || key.batch_count != 1) continue;
            key.M = tfturn::full;
            const auto prior = ctx.gemm_cache.find(key);
            if (prior == ctx.gemm_cache.end() || !prior->second.valid) return false;
            auto& target = entry.second;
            cublasLtMatmulHeuristicResult_t test{};
            const auto& algo = prior->second.algo;
            if (cublasLtMatmulAlgoCheck(ctx.lt_handle, target.op_desc,
                    target.layout_b, target.layout_a, target.layout_c, target.layout_c,
                    &algo, &test) != CUBLAS_STATUS_SUCCESS ||
                    test.state != CUBLAS_STATUS_SUCCESS ||
                    test.workspaceSize > ctx.lt_workspace_bytes) return false;
            target.algo = algo;
            any = true;
        }
        return any;
    }

    std::atomic<uint64_t> completions{0};
    std::atomic<int> last_rows{0};
};
} // namespace tfturn
