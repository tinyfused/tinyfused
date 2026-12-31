// SPDX-License-Identifier: MIT
// One launch whose blocks stay on the card and meet at tf_grid_sync after every step.
#pragma once

#include "tf_cuda_core.h"

#include <stdexcept>
#include <string>

namespace tfcuda {

struct PersistentKernel {
    CUfunction function = nullptr;
    void* arrived = nullptr; // counter of tf_grid_sync
    int blocks = 0, threads = 0;

    explicit operator bool() const { return function != nullptr; }

    // Leaves the kernel off on cards before Volta, without cooperative launch, or with too few places for all
    // blocks at once. Every other failure throws, because the slower old kernel would hide it.
    void load(Context& ctx, CUmodule module, const char* name, int block_count, int thread_count) {
        int cooperative = 0, resident = 0;
        if (ctx.sm_arch < 70) return;
        check(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, ctx.device_id), name);
        if (!cooperative) return;
        const CUfunction found = get_kernel(ctx, module, name);
        if (!found) throw std::runtime_error(ctx.last_error);
        check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&resident, found, thread_count, 0), name);
        if (resident * ctx.sm_count < block_count) return;
        check(cudaMalloc(&arrived, sizeof(unsigned)), name);
        check(cudaMemsetAsync(arrived, 0, sizeof(unsigned), ctx.stream), name);
        blocks = block_count;
        threads = thread_count;
        function = found;
    }

    void launch(Context& ctx, void** args) const {
        check(cuLaunchCooperativeKernel(function, blocks, 1, 1, threads, 1, 1, 0, ctx.stream, args), "cooperative launch");
    }

    void release() {
        if (arrived) cudaFree(arrived);
        arrived = nullptr;
        function = nullptr;
    }

private:
    static void check(cudaError_t status, const char* what) {
        if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
    static void check(CUresult status, const char* what) {
        if (status == CUDA_SUCCESS) return;
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        throw std::runtime_error(std::string(what) + ": " + (message ? message : "unknown CUDA error"));
    }
};

} // namespace tfcuda
