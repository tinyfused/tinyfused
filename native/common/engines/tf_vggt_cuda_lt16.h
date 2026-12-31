// SPDX-License-Identifier: MIT
#pragma once

#include <map>
#include <tuple>

namespace vggt {

// Row-major NT with a separate plan cache because the shared CUDA runner
// uses FP32 accumulation. Plans are initialized on the eager graph warmup.
class Lt16 {
    struct Plan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lhs = nullptr, rhs = nullptr, dst = nullptr;
        cublasLtMatmulHeuristicResult_t candidate{};
        bool ready = false;

        ~Plan() {
            if (desc) cublasLtMatmulDescDestroy(desc);
            if (lhs) cublasLtMatrixLayoutDestroy(lhs);
            if (rhs) cublasLtMatrixLayoutDestroy(rhs);
            if (dst) cublasLtMatrixLayoutDestroy(dst);
        }

        bool init(tfcuda::Context& ctx, int m, int n, int k, int batch) {
            // Column-major views compute C^T = B * A^T.
            const cublasOperation_t transpose = CUBLAS_OP_T;
            tfcuda::lt_check(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_16F, CUDA_R_16F),
                             "create FP16 matmul descriptor");
            tfcuda::lt_check(cublasLtMatmulDescSetAttribute(
                desc, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)), "set FP16 matmul transpose");
            tfcuda::lt_check(cublasLtMatrixLayoutCreate(&lhs, CUDA_R_16F, k, n, k), "create FP16 lhs layout");
            tfcuda::lt_check(cublasLtMatrixLayoutCreate(&rhs, CUDA_R_16F, k, m, k), "create FP16 rhs layout");
            tfcuda::lt_check(cublasLtMatrixLayoutCreate(&dst, CUDA_R_16F, n, m, n), "create FP16 dst layout");
            if (batch > 1) {
                auto set_batch = [batch](cublasLtMatrixLayout_t layout, int64_t stride) {
                    tfcuda::lt_check(cublasLtMatrixLayoutSetAttribute(
                        layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)), "set FP16 batch count");
                    tfcuda::lt_check(cublasLtMatrixLayoutSetAttribute(
                        layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)), "set FP16 batch stride");
                };
                set_batch(lhs, int64_t(n) * k);
                set_batch(rhs, int64_t(m) * k);
                set_batch(dst, int64_t(n) * m);
            }
            tfcuda::LtPreference pref;
            pref.workspace(ctx.lt_workspace_bytes);
            pref.alignment();
            int found = 0;
            const auto status = cublasLtMatmulAlgoGetHeuristic(
                ctx.lt_handle, desc, lhs, rhs, dst, dst, pref.handle, 1, &candidate, &found);
            if (status == CUBLAS_STATUS_NOT_SUPPORTED) return false;
            tfcuda::lt_check(status, "get FP16 cuBLASLt heuristic");
            return found && tfcuda::lt_candidate(candidate);
        }
    };
    std::map<std::tuple<int, int, int, int>, Plan> cache;

public:
    bool run(tfcuda::Context& ctx, int m, int n, int k,
             const void* a, const void* b, void* c, int batch = 1) {
        if (!tfcuda::lt_aligned(a, b, c) ||
            (batch > 1 && (int64_t(m) * k % 8 || int64_t(n) * k % 8 || int64_t(m) * n % 8)))
            return false;
        auto [it, inserted] = cache.try_emplace({m, n, k, batch});
        auto& plan = it->second;
        if (inserted) {
            try {
                plan.ready = plan.init(ctx, m, n, k, batch);
            } catch (...) {
                cache.erase(it);
                throw;
            }
        }
        if (!plan.ready) return false;
        tfcuda::lt_check_workspace(plan.candidate.workspaceSize, ctx.lt_workspace, ctx.lt_workspace_bytes);
        constexpr uint16_t one = 0x3c00, zero = 0;
        auto status = cublasLtMatmul(ctx.lt_handle, plan.desc, &one, b, plan.lhs, a, plan.rhs,
                                    &zero, c, plan.dst, c, plan.dst, &plan.candidate.algo,
                                    ctx.lt_workspace, ctx.lt_workspace_bytes, ctx.stream);
        if (status == CUBLAS_STATUS_NOT_SUPPORTED) {
            plan.ready = false;
            return false;
        }
        tfcuda::lt_check(status, "launch FP16 cuBLASLt matmul");
        return true;
    }
};
}
