// SPDX-License-Identifier: MIT
#pragma once

#include <map>
#include <tuple>

namespace tfaudio {

// The shared CUDA GEMM uses FP32 accumulation. Keep the low-precision plans
// separate so their algorithms and scale types cannot alias that cache.
class CudaGemm {
    struct Plan {
        cublasLtMatmulDesc_t operation = nullptr;
        cublasLtMatrixLayout_t lhs = nullptr, rhs = nullptr, result = nullptr;
        cublasLtMatmulAlgo_t algorithm{};
        bool ready = false;

        ~Plan() {
            if (operation) cublasLtMatmulDescDestroy(operation);
            if (lhs) cublasLtMatrixLayoutDestroy(lhs);
            if (rhs) cublasLtMatrixLayoutDestroy(rhs);
            if (result) cublasLtMatrixLayoutDestroy(result);
        }

        bool init(tfcuda::Context& ctx, int m, int n, int k, bool quantized) {
            const auto compute = quantized ? CUBLAS_COMPUTE_32I : CUBLAS_COMPUTE_16F;
            const auto scale = quantized ? CUDA_R_32I : CUDA_R_16F;
            const auto input = quantized ? CUDA_R_8I : CUDA_R_16F;
            const auto output = quantized ? CUDA_R_32I : CUDA_R_16F;
            const cublasOperation_t transpose = CUBLAS_OP_T;
            // Row-major NT becomes col-major TN with the weights first.
            if (cublasLtMatmulDescCreate(&operation, compute, scale) ||
                cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA,
                                               &transpose, sizeof(transpose)) ||
                cublasLtMatrixLayoutCreate(&lhs, input, k, n, k) ||
                cublasLtMatrixLayoutCreate(&rhs, input, k, m, k) ||
                cublasLtMatrixLayoutCreate(&result, output, n, m, n))
                return false;

            cublasLtMatmulPreference_t preference = nullptr;
            if (cublasLtMatmulPreferenceCreate(&preference)) return false;
            cublasLtMatmulHeuristicResult_t candidate{};
            int found = 0;
            auto status = cublasLtMatmulPreferenceSetAttribute(
                preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &ctx.lt_workspace_bytes, sizeof(ctx.lt_workspace_bytes));
            if (status == CUBLAS_STATUS_SUCCESS)
                status = cublasLtMatmulAlgoGetHeuristic(ctx.lt_handle, operation, lhs, rhs,
                                                       result, result, preference, 1, &candidate, &found);
            cublasLtMatmulPreferenceDestroy(preference);
            if (status != CUBLAS_STATUS_SUCCESS || !found || candidate.state != CUBLAS_STATUS_SUCCESS)
                return false;
            algorithm = candidate.algo;
            return true;
        }
    };
    std::map<std::tuple<int, int, int, bool>, Plan> plans;

public:
    bool run(tfcuda::Context& ctx, int m, int n, int k, const void* a, const void* b,
             void* out, bool quantized) {
        auto [it, inserted] = plans.try_emplace({m, n, k, quantized});
        auto& plan = it->second;
        if (inserted) plan.ready = plan.init(ctx, m, n, k, quantized);
        if (!plan.ready) return false;

        const int32_t int_one = 1, int_zero = 0;
        const uint16_t half_one = 0x3c00, half_zero = 0;
        const void* alpha = quantized ? static_cast<const void*>(&int_one) : &half_one;
        const void* beta = quantized ? static_cast<const void*>(&int_zero) : &half_zero;
        const auto status = cublasLtMatmul(ctx.lt_handle, plan.operation, alpha,
                                          b, plan.lhs, a, plan.rhs, beta,
                                          out, plan.result, out, plan.result, &plan.algorithm,
                                          ctx.lt_workspace, ctx.lt_workspace_bytes, ctx.stream);
        if (status == CUBLAS_STATUS_NOT_SUPPORTED) return false;
        if (status != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("Low-precision audio GEMM failed (" +
                                     std::to_string(int(status)) + ")");
        return true;
    }
};

} // namespace tfaudio
