// SPDX-License-Identifier: MIT
#pragma once

// Both engines compile Metal source at runtime. Prefix their sources with the
// same implementation so the checkpoint-specific wrappers can stay separate.
namespace tfaudio {
inline constexpr char metal4_flash[] = R"MSL(
#if __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

namespace audio_flash {
using namespace mpp::tensor_ops;

// Key tiles of 32 instead of 64 gave wrong results on M3 Pro. A tile of 64 masks the
// missing keys of a short context.
constant int BM = 32, BN = 64, D = 64, Threads = 128;

struct Tile {
    alignas(8) half prob[BM * BN];
    float scores[BM * BN];
    float rescale[BM], inverse_denominator[BM];
};

inline void run(device const half* query, device const half* key,
                device const half* value, device half* out,
                int queries, int keys, int query_stride, int kv_stride,
                int out_stride, float scale, uint tid, uint lane,
                threadgroup Tile& tile) {
    using Matrix = dextents<int32_t, 2>;
    using P = extents<int32_t, BN, BM>;
    auto q = tensor<device half, Matrix, tensor_inline>(
        const_cast<device half*>(query), Matrix(D, queries), array<int32_t, 2>{1, query_stride});
    auto k = tensor<device half, Matrix, tensor_inline>(
        const_cast<device half*>(key), Matrix(D, keys), array<int32_t, 2>{1, kv_stride});
    auto v = tensor<device half, Matrix, tensor_inline>(
        const_cast<device half*>(value), Matrix(D, keys), array<int32_t, 2>{1, kv_stride});
    auto prob = tensor<threadgroup half, P, tensor_inline>(tile.prob, P{});

    constexpr auto qk_desc = matmul2d_descriptor(BM, BN, D, false, true, false);
    constexpr auto pv_desc = matmul2d_descriptor(BM, D, BN, false, false, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    // A fixed K reads the whole tile. The last tile takes K from its tensors, because
    // the memory after the last value can hold NaN, which a weight of zero keeps.
    constexpr auto last_desc = matmul2d_descriptor(BM, D, int(dynamic_extent), false, false, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<4>> qk;
    matmul2d<pv_desc, execution_simdgroups<4>> pv;
    matmul2d<last_desc, execution_simdgroups<4>> last_pv;
    auto first_v = v.slice(0, 0);
    auto output = pv.get_destination_cooperative_tensor<decltype(prob), decltype(first_v), float>();

    float maximum[BM / 4], sum[BM / 4];
    for (int i = 0; i < BM / 4; ++i) {
        maximum[i] = -INFINITY;
        sum[i] = 0;
    }
    const uint warp = tid / 32;
    scale *= 1.4426950408889634f;

    for (int start = 0; start < keys; start += BN) {
        const int remaining = min(BN, keys - start);
        const bool last = start + BN >= keys;
        auto kt = k.slice(0, start);
        auto vt = v.slice(0, start);
        auto scores = qk.get_destination_cooperative_tensor<decltype(q), decltype(kt), float>();
        qk.run(q, kt, scores);
        auto shared_scores = tensor<threadgroup float, P, tensor_inline>(tile.scores, P{});
        scores.store(shared_scores);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (uint i = 0; i < BM / 4; ++i) {
            uint row = warp + 4 * i;
            uint index = row * BN + lane;
            float a = int(lane) < remaining ? tile.scores[index] * scale : -INFINITY;
            float b = int(lane) + 32 < remaining ? tile.scores[index + 32] * scale : -INFINITY;
            float peak = max(maximum[i], simd_max(max(a, b)));
            float old = exp2(maximum[i] - peak);
            float pa = exp2(a - peak);
            float pb = exp2(b - peak);
            sum[i] = fma(sum[i], old, simd_sum(pa + pb));
            maximum[i] = peak;
            tile.prob[index] = half(pa);
            tile.prob[index + 32] = half(pb);
            if (lane == 0) {
                tile.rescale[row] = old;
                if (last) tile.inverse_denominator[row] = 1.0f / sum[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll")
        for (uint16_t i = 0; i < output.get_capacity(); ++i) {
            if (!output.is_valid_element(i)) continue;
            if (start == 0) output[i] = 0.0f;
            else output[i] *= tile.rescale[output.get_multidimensional_index(i)[1]];
        }
        if (remaining == BN) {
            pv.run(prob, vt, output);
        } else {
            auto weights = tensor<threadgroup half, Matrix, tensor_inline>(
                tile.prob, Matrix(remaining, BM), array<int32_t, 2>{1, BN});
            auto values = tensor<device half, Matrix, tensor_inline>(
                const_cast<device half*>(value) + start * kv_stride, Matrix(D, remaining),
                array<int32_t, 2>{1, kv_stride});
            last_pv.run(weights, values, output);
        }
        if (!last) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("unroll")
    for (uint16_t i = 0; i < output.get_capacity(); ++i) {
        if (!output.is_valid_element(i)) continue;
        auto idx = output.get_multidimensional_index(i);
        if (idx[1] < queries)
            out[idx[1] * out_stride + idx[0]] = half(output[i] * tile.inverse_denominator[idx[1]]);
    }
}
} // namespace audio_flash
#endif
)MSL";
} // namespace tfaudio
