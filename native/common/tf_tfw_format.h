// SPDX-License-Identifier: MIT
// tinyfused shared .tfw (TinyFused Weights) mmap binary container specification.
//
// Shared across Apple Silicon Metal (native/tf_metal_core/) and NVIDIA CUDA
// (native/tf_cuda_core/) bare-metal inference engines.
//
// Container layout:
//   1. <model>.tfw       Raw binary weight blob, padded to TF_TFW_PAGE_ALIGN
//                        (16,384 bytes = Apple Silicon VM page size, also a
//                        multiple of 4,096 B x86_64/Linux page size).
//                        Individual tensor payloads are aligned to at least
//                        TF_TFW_VEC_ALIGN (16 B) or TF_TFW_TENSOR_ALIGN (256 B)
//                        for coalesced SIMD/Metal/CUDA loads and zero-copy
//                        mmap -> GPU buffer creation (newBufferWithBytesNoCopy
//                        on Apple Silicon, cudaHostRegister / async H2D on CUDA).
//   2. <model>.tfw.json  UTF-8 JSON sidecar manifest containing:
//                        - Model architecture hyperparameters (top-level or
//                          under "config")
//                        - Deterministic cache signature ("sig")
//                        - Total payload size ("total_bytes")
//                        - Tensor offset table ("offsets" or "tensors") mapping
//                          tensor key -> byte offset in <model>.tfw (and
//                          optional shape/dtype metadata)
//
// Quantization group formats:
//   - Q8_G32: int8[N, K] payload + fp16[N, K/32] per-32-element group scales
//   - Q4_G32: uint8[N, K/2] packed 4-bit payload + fp16[N, K/32] group scales
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace tfcommon {

inline constexpr size_t kTfwPageAlign = 16384;
inline constexpr size_t kTfwTensorAlign = 256;
inline constexpr size_t kTfwVecAlign = 16;
inline constexpr int kTfwQ8GroupSize = 32;
inline constexpr int kTfwQ4GroupSize = 32;

enum class TfwDtype : uint32_t {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
    Q8_G32 = 3,
    Q4_G32 = 4,
    INT32 = 5,
    UINT8 = 6,
};

inline constexpr size_t tfw_align_up(size_t value, size_t align) {
    return (value + align - 1) & ~(align - 1);
}

inline std::string tfw_sidecar_path(const std::string& tfw_path) {
    return tfw_path + ".json";
}

inline uint64_t tfw_fnv1a64(const void* data, size_t nbytes) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0; i < nbytes; ++i) {
        hash ^= static_cast<uint64_t>(bytes[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

inline uint64_t tfw_fnv1a64(const std::string& text) {
    return tfw_fnv1a64(text.data(), text.size());
}

} // namespace tfcommon
