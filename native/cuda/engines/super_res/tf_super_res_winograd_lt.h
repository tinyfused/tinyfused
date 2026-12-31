// SPDX-License-Identifier: MIT
#pragma once

#include "engines/tf_super_res_winograd.h"

namespace super_res {

enum class WinogradPrecision { Float, FloatToHalf, Half, Int8 };
using WinogradAlignment = std::array<uint32_t, 3>;

inline uint32_t winograd_alignment(const void* ptr, size_t batch_bytes) {
    // Both the allocation offset and the stride between transform points
    // constrain the alignment. cuBLASLt needs no guarantee above 256 bytes.
    const uintptr_t bits = reinterpret_cast<uintptr_t>(ptr) | batch_bytes | 256;
    return static_cast<uint32_t>(bits & -bits);
}

inline WinogradAlignment winograd_alignment(
    const WinogradParams& p, const void* weights, const void* input,
    const void* output, WinogradPrecision mode, int input_rows
) {
    const bool int8 = mode == WinogradPrecision::Int8;
    return {
        winograd_alignment(weights, size_t(p.conv.ic) * p.conv.n * (int8 ? 1 : 2)),
        winograd_alignment(input, size_t(int8 ? p.conv.ic : p.stride) * input_rows * (int8 ? 1 : 2)),
        winograd_alignment(output, size_t(p.conv.n) * p.rows *
            (int8 || mode == WinogradPrecision::Float ? 4 : 2)),
    };
}

inline void check_winograd_lt(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("super_res Winograd cuBLASLt: ") +
                                 cublasLtGetStatusString(status));
}

inline void check_winograd_cuda(cudaError_t status, const char* action) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("super_res Winograd ") + action + ": " +
                                 cudaGetErrorString(status));
}

struct WinogradEvents {
    cudaEvent_t begin = nullptr, end = nullptr;

    ~WinogradEvents() {
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
    }

    void create() {
        check_winograd_cuda(cudaEventCreate(&begin), "create tuning start event");
        check_winograd_cuda(cudaEventCreate(&end), "create tuning end event");
    }

    void close() {
        const auto first = cudaEventDestroy(begin);
        const auto second = cudaEventDestroy(end);
        begin = end = nullptr;
        check_winograd_cuda(first, "destroy tuning start event");
        check_winograd_cuda(second, "destroy tuning end event");
    }
};

class WinogradMatmul {
public:
    ~WinogradMatmul() {
        if (op) cublasLtMatmulDescDestroy(op);
        for (auto layout : layouts)
            if (layout) cublasLtMatrixLayoutDestroy(layout);
    }

    bool init(tfcuda::Context& ctx, const WinogradParams& p, const void* weights,
              const void* input, void* output, WinogradPrecision precision,
              const WinogradAlignment& alignment, int input_rows) {
        mode = precision;
        const bool int8 = mode == WinogradPrecision::Int8;
        const bool half = mode == WinogradPrecision::Half;
        check_winograd_lt(cublasLtMatmulDescCreate(&op, int8 ? CUBLAS_COMPUTE_32I :
                                                        half ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F,
                                                        int8 ? CUDA_R_32I : half ? CUDA_R_16F : CUDA_R_32F));
        const cublasOperation_t transpose = CUBLAS_OP_T;
        check_winograd_lt(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA,
                                                        &transpose, sizeof(transpose)));
        const int n = p.conv.n, k = p.conv.ic;
        const int points = winograd_points(p.tile);
        const auto operand = int8 ? CUDA_R_8I : CUDA_R_16F;
        matrix(0, operand, k, n, k, points);
        matrix(1, operand, k, p.rows, int8 ? k : p.stride, points, input_rows);
        matrix(2, int8 ? CUDA_R_32I : mode == WinogradPrecision::Float ? CUDA_R_32F : CUDA_R_16F,
               n, p.rows, n, points);

        tfcuda::LtPreference pref;
        pref.workspace(ctx.lt_workspace_bytes);
        pref.alignment(alignment[0], alignment[1], alignment[2]);
        constexpr int candidates = 8;
        cublasLtMatmulHeuristicResult_t results[candidates]{};
        int count = 0;
        const auto status = cublasLtMatmulAlgoGetHeuristic(
            ctx.lt_handle, op, layouts[0], layouts[1], layouts[2], layouts[2],
            pref.handle, candidates, results, &count);
        if (status == CUBLAS_STATUS_NOT_SUPPORTED) return false;
        tfcuda::lt_check(status, "get Winograd cuBLASLt heuristics");
        for (int i = 0; i < count; ++i) {
            if (tfcuda::lt_candidate(results[i])) algorithms.push_back(results[i]);
        }
        if (ctx.autotune_enabled && algorithms.size() > 1)
            tune(ctx, weights, input, output);
        return !algorithms.empty();
    }

    bool run(tfcuda::Context& ctx, const void* weights, const void* input, void* output) {
        while (selected < algorithms.size()) {
            if (try_multiply(ctx, weights, input, output, algorithms[selected])) return true;
            ++selected;
        }
        return false;
    }

private:
    WinogradPrecision mode = WinogradPrecision::Float;
    cublasLtMatmulDesc_t op = nullptr;
    std::array<cublasLtMatrixLayout_t, 3> layouts{};
    std::vector<cublasLtMatmulHeuristicResult_t> algorithms;
    size_t selected = 0;

    void tune(tfcuda::Context& ctx, const void* weights, const void* input, void* output) {
        // Tune on the inference stream so the input transform is complete.
        // Graph construction warms this shape before entering capture.
        WinogradEvents events;
        events.create();
        float best = std::numeric_limits<float>::max();
        size_t fastest = 0;
        std::vector<cublasLtMatmulHeuristicResult_t> viable;
        for (const auto& candidate : algorithms) {
            if (!try_multiply(ctx, weights, input, output, candidate)) continue;
            check_winograd_cuda(cudaEventRecord(events.begin, ctx.stream), "record tuning start event");
            bool ok = true;
            for (int repeat = 0; ok && repeat < 3; ++repeat)
                ok = try_multiply(ctx, weights, input, output, candidate);
            // Synchronize even if a later launch rejected the candidate: an
            // earlier successful launch may have reported a deferred fault.
            check_winograd_cuda(cudaEventRecord(events.end, ctx.stream), "record tuning end event");
            check_winograd_cuda(cudaEventSynchronize(events.end), "synchronize tuning event");
            if (!ok) continue;
            float ms = 0;
            check_winograd_cuda(cudaEventElapsedTime(&ms, events.begin, events.end), "time tuning events");
            if (ms < best) {
                best = ms;
                fastest = viable.size();
            }
            viable.push_back(candidate);
        }
        events.close();
        if (!viable.empty()) std::swap(viable.front(), viable[fastest]);
        algorithms = std::move(viable);
    }

    void matrix(int index, cudaDataType_t dtype, int rows, int cols, int stride, int points, int spacing = 0) {
        auto& layout = layouts[index];
        check_winograd_lt(cublasLtMatrixLayoutCreate(&layout, dtype, rows, cols, stride));
        const int64_t batch_stride = int64_t(stride) * (spacing ? spacing : cols);
        check_winograd_lt(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                          &points, sizeof(points)));
        check_winograd_lt(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                          &batch_stride, sizeof(batch_stride)));
    }

    bool try_multiply(tfcuda::Context& ctx, const void* weights, const void* input,
                      void* output, const cublasLtMatmulHeuristicResult_t& candidate) const {
        tfcuda::lt_check_workspace(candidate.workspaceSize, ctx.lt_workspace, ctx.lt_workspace_bytes);
        const float one = 1, zero = 0;
        const __half half_one(1.f), half_zero(0.f);
        const int32_t int_one = 1, int_zero = 0;
        const void* alpha = mode == WinogradPrecision::Half ? static_cast<const void*>(&half_one) :
                            mode == WinogradPrecision::Int8 ? static_cast<const void*>(&int_one) : &one;
        const void* beta = mode == WinogradPrecision::Half ? static_cast<const void*>(&half_zero) :
                           mode == WinogradPrecision::Int8 ? static_cast<const void*>(&int_zero) : &zero;
        const auto status = cublasLtMatmul(ctx.lt_handle, op, alpha, weights, layouts[0], input, layouts[1],
                                           beta, output, layouts[2], output, layouts[2], &candidate.algo,
                                           ctx.lt_workspace, ctx.lt_workspace_bytes, ctx.stream);
        if (status == CUBLAS_STATUS_NOT_SUPPORTED) return false;
        tfcuda::lt_check(status, "launch Winograd cuBLASLt matmul");
        return true;
    }
};

} // namespace super_res
