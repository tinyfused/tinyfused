// SPDX-License-Identifier: MIT
// Q4 decoder weights made from the Q8 weights on the GPU, behind TF_VLM_Q4=1 in both VLM engines.
#pragma once

#include "tf_cuda_core.h"

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace tf_vlm_q4 {

struct Matrix {
    const void *q8, *scale;
    int rows, cols;
    uint8_t** out;
    __half** out_scale;
};

inline bool enabled() {
    const char* value = std::getenv("TF_VLM_Q4");
    return value && value[0] == '1';
}

// The output projection stays in Q8 with TF_VLM_Q4_LMHEAD=0.
inline bool includes_lm_head() {
    const char* value = std::getenv("TF_VLM_Q4_LMHEAD");
    return !(value && value[0] == '0');
}

// Packs the matrices in groups of 32 columns. Returns false when there is nothing to pack or a call failed.
// No output is set then, so the Q8 weights stay in use.
template <class Alloc>
bool pack(tfcuda::Context& ctx, CUfunction kernel, const std::vector<Matrix>& matrices, Alloc alloc) {
    auto aligned = [](size_t bytes) { return (bytes + 255) & ~size_t(255); };
    auto groups = [](const Matrix& m) { return size_t(m.rows) * size_t(m.cols / 32); };
    std::vector<Matrix> chosen;
    size_t q4_bytes = 0, scale_bytes = 0;
    for (const Matrix& m : matrices) {
        if (!m.q8 || !m.scale || m.cols % 32) continue;
        chosen.push_back(m);
        q4_bytes += aligned(groups(m) * 16);
        scale_bytes += aligned(groups(m) * 2);
    }
    uint8_t *q4 = nullptr, *scale = nullptr;
    if (!kernel || chosen.empty() || !alloc(q4, q4_bytes) || !alloc(scale, scale_bytes)) return false;
    uint8_t *q4_at = q4, *scale_at = scale;
    for (const Matrix& m : chosen) {
        int count = int(groups(m));
        void* args[] = {(void*)&m.q8, (void*)&m.scale, &q4_at, &scale_at, &count};
        if (!tfcuda::launch_kernel(ctx, kernel, unsigned((count + 255) / 256), 1, 1, 256, 1, 1, 0, args)) return false;
        q4_at += aligned(groups(m) * 16);
        scale_at += aligned(groups(m) * 2);
    }
    if (cudaStreamSynchronize(ctx.stream) != cudaSuccess) return false;
    for (const Matrix& m : chosen) {
        *m.out = q4;
        *m.out_scale = reinterpret_cast<__half*>(scale);
        q4 += aligned(groups(m) * 16);
        scale += aligned(groups(m) * 2);
    }
    return true;
}

}  // namespace tf_vlm_q4
