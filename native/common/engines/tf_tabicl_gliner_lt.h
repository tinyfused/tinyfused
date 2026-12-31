// SPDX-License-Identifier: MIT
#pragma once

#include "tf_cuda_core.h"

#include <cuda_fp16.h>
#include <array>
#include <fstream>
#include <map>
#include <memory>

namespace tftext {

// The row-major result is the transpose of the column-major Lt result.
// This places the output channels on Lt's bias axis.
class LtTextGemm {
    struct Plan {
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t w = nullptr, x = nullptr, y = nullptr;
        std::array<cublasLtMatmulHeuristicResult_t, 8> algorithms{};
        int count = 0;
        int selected = -1;

        ~Plan() {
            if (y) cublasLtMatrixLayoutDestroy(y);
            if (x) cublasLtMatrixLayoutDestroy(x);
            if (w) cublasLtMatrixLayoutDestroy(w);
            if (op) cublasLtMatmulDescDestroy(op);
        }
    };

    std::map<std::array<int, 5>, std::unique_ptr<Plan>> plans;
    std::map<size_t, __half*> biases;

public:
    ~LtTextGemm() {
        for (auto& entry : biases) cudaFree(entry.second);
    }

    void add_bias(tfcuda::Context& ctx, std::ifstream& file, size_t offset, int count) {
        auto [it, inserted] = biases.emplace(offset, nullptr);
        if (!inserted) return;
        std::vector<float> fp32(count);
        file.seekg(std::streamoff(offset));
        if (!file.read(reinterpret_cast<char*>(fp32.data()), count * sizeof(float)))
            throw std::runtime_error("Unable to read projection bias");
        std::vector<__half> fp16(count);
        for (int i = 0; i < count; ++i) {
            fp16[i] = __float2half(fp32[i]);
            if (!std::isfinite(__half2float(fp16[i]))) return;
        }
        const size_t bytes = count * sizeof(__half);
        if (cudaMalloc(&it->second, bytes) != cudaSuccess ||
            tfcuda::upload(ctx, it->second, fp16.data(), bytes) != cudaSuccess)
            throw std::runtime_error("Unable to upload FP16 projection bias");
    }

    bool half(tfcuda::Context& ctx, int m, int n, int k, const void* x, const void* w,
              size_t bias_offset, void* y, cublasLtEpilogue_t epi) {
        const auto bias = biases.find(bias_offset);
        if (bias == biases.end() || !bias->second) return false;
        const __half one = __float2half(1), zero = __float2half(0);
        return matmul(ctx, m, n, k, x, w, bias->second, y, epi, false, &one, &zero);
    }

    bool integer(tfcuda::Context& ctx, int m, int n, int k, const void* x, const void* w, void* y) {
        const int one = 1, zero = 0;
        return matmul(ctx, m, n, k, x, w, nullptr, y, CUBLASLT_EPILOGUE_DEFAULT, true, &one, &zero);
    }

private:
    bool matmul(tfcuda::Context& ctx, int m, int n, int k, const void* x, const void* w,
                const void* bias, void* y, cublasLtEpilogue_t epi, bool quantized,
                const void* one, const void* zero) {
        if (ctx.sm_arch < 80 || n % 8 || k % (quantized ? 16 : 8) ||
            !tfcuda::lt_aligned(x, w, y))
            return false;
        const std::array<int, 5> key{m, n, k, int(epi), int(quantized)};
        auto it = plans.find(key);
        if (it == plans.end()) {
            auto prepared = std::make_unique<Plan>();
            prepare(ctx, *prepared, m, n, k, epi, quantized, bias);
            it = plans.emplace(key, std::move(prepared)).first;
        }
        auto& plan = *it->second;
        if (!plan.count) return false;
        if (bias)
            tfcuda::lt_check(cublasLtMatmulDescSetAttribute(
                plan.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)),
                "set cuBLASLt projection bias");
        auto run = [&](int i) {
            const auto& candidate = plan.algorithms[i];
            tfcuda::lt_check_workspace(candidate.workspaceSize, ctx.lt_workspace, ctx.lt_workspace_bytes);
            const auto status = cublasLtMatmul(
                ctx.lt_handle, plan.op, one, w, plan.w, x, plan.x, zero, y, plan.y,
                y, plan.y, &candidate.algo, ctx.lt_workspace, candidate.workspaceSize, ctx.stream);
            if (status == CUBLAS_STATUS_NOT_SUPPORTED) {
                plan.algorithms[i].state = status;
                return false;
            }
            tfcuda::lt_check(status, "launch cuBLASLt projection");
            plan.selected = i;
            return true;
        };
        if (plan.selected >= 0 && run(plan.selected)) return true;
        for (int i = 0; i < plan.count; ++i) {
            if (tfcuda::lt_candidate(plan.algorithms[i]) && run(i)) return true;
        }
        plan.count = 0;
        return false;
    }

    static void prepare(tfcuda::Context& ctx, Plan& plan, int m, int n, int k,
                        cublasLtEpilogue_t epi, bool quantized, const void* bias) {
        const auto input = quantized ? CUDA_R_8I : CUDA_R_16F;
        const auto output = quantized ? CUDA_R_32I : CUDA_R_16F;
        const auto compute = quantized ? CUBLAS_COMPUTE_32I : CUBLAS_COMPUTE_16F;
        const cublasOperation_t transpose = CUBLAS_OP_T;
        tfcuda::lt_check(cublasLtMatmulDescCreate(&plan.op, compute, output), "create projection descriptor");
        tfcuda::lt_check(cublasLtMatmulDescSetAttribute(
            plan.op, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)), "set projection transpose");
        tfcuda::lt_check(cublasLtMatmulDescSetAttribute(
            plan.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)), "set projection epilogue");
        if (bias)
            tfcuda::lt_check(cublasLtMatmulDescSetAttribute(
                plan.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)), "set projection bias");
        tfcuda::lt_check(cublasLtMatrixLayoutCreate(&plan.w, input, k, n, k), "create projection weight layout");
        tfcuda::lt_check(cublasLtMatrixLayoutCreate(&plan.x, input, k, m, k), "create projection input layout");
        tfcuda::lt_check(cublasLtMatrixLayoutCreate(&plan.y, output, n, m, n), "create projection output layout");

        tfcuda::LtPreference preference;
        preference.alignment();
        preference.workspace(ctx.lt_workspace_bytes);
        const auto status = cublasLtMatmulAlgoGetHeuristic(
            ctx.lt_handle, plan.op, plan.w, plan.x, plan.y, plan.y, preference.handle,
            int(plan.algorithms.size()), plan.algorithms.data(), &plan.count);
        if (status == CUBLAS_STATUS_NOT_SUPPORTED) {
            plan.count = 0;
            return;
        }
        tfcuda::lt_check(status, "get cuBLASLt projection heuristics");
    }
};

} // namespace tftext
