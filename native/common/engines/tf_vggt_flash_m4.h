// SPDX-License-Identifier: MIT
#pragma once

// Prepended to the VGGT and RF-DETR runtime Metal sources.
inline constexpr const char* tf_vision_flash_m4_source = R"MSL(
#if __METAL_VERSION__ >= 400 && !defined(TF_DISABLE_VISION_M4)
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

template<int Keys, bool Compensate>
struct VisionFlashScratch {
    float scores[32 * Keys], row_scale[32];
    half prob[32 * Keys], correction[Compensate ? 32 * Keys : 1];
};

template<int Depth, int Keys, bool Compensate>
inline void vision_flash_m4(device const half* q, device const half* k, device const half* v,
                            device half* out, int queries, int keys, int stride, int out_stride,
                            uint tid, threadgroup VisionFlashScratch<Keys, Compensate>& sm) {
    constexpr int Tile = 32;
    using ExtP = extents<int32_t, Keys, Tile>;
    using DeviceExt = dextents<int32_t, 2>;
    using DeviceTile = tensor<device half, DeviceExt, tensor_inline>;
    using TileP = tensor<threadgroup half, ExtP, tensor_inline>;
    constexpr auto score_desc = matmul2d_descriptor(Tile, Keys, Depth, false, true, false);
    constexpr auto value_desc = matmul2d_descriptor(Tile, Depth, Keys, false, false, false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<score_desc, execution_simdgroups<4>> score_op;
    matmul2d<value_desc, execution_simdgroups<4>> value_op;
    // A fixed K reads the whole tile. The last tile takes K from its tensors, because
    // the memory after the last value can hold NaN, which a weight of zero keeps.
    constexpr auto last_desc = matmul2d_descriptor(Tile, Depth, int(dynamic_extent), false, false, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<last_desc, execution_simdgroups<4>> last_op;
    DeviceTile qt(const_cast<device half*>(q), DeviceExt(Depth, queries), array<int32_t, 2>{1, stride});
    DeviceTile kt(const_cast<device half*>(k), DeviceExt(Depth, keys), array<int32_t, 2>{1, stride});
    DeviceTile vt(const_cast<device half*>(v), DeviceExt(Depth, keys), array<int32_t, 2>{1, stride});
    auto k0 = kt.slice(0, 0);
    auto v0 = vt.slice(0, 0);
    auto scores = score_op.template get_destination_cooperative_tensor<decltype(qt), decltype(k0), float>();
    auto output = value_op.template get_destination_cooperative_tensor<TileP, decltype(v0), float>();
    TileP pt(sm.prob, ExtP());
    tensor<threadgroup float, ExtP, tensor_inline> st(sm.scores, ExtP());
    const int lane = tid % 32, simd = tid / 32;
    const float inv_depth = rsqrt(float(Depth));
    float high[Tile / 4], total[Tile / 4] = {};
    #pragma unroll
    for (int i = 0; i < Tile / 4; ++i) high[i] = -INFINITY;

    for (int first = 0; first < keys; first += Keys) {
        const int count = min(Keys, keys - first);
        auto keys_tile = kt.slice(0, first);
        score_op.run(qt, keys_tile, scores);
        scores.store(st);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int i = 0; i < Tile / 4; ++i) {
            const int row = simd + 4 * i;
            const int elem = row * Keys + lane;
            float logits[Keys / 32], top = -INFINITY;
            #pragma unroll
            for (int j = 0; j < Keys / 32; ++j) {
                const int col = lane + 32 * j;
                logits[j] = (row < queries && col < count) ? sm.scores[elem + 32 * j] * inv_depth : -INFINITY;
                top = max(top, logits[j]);
            }
            const float next = max(high[i], simd_max(top));
            const float alpha = (first == 0 || high[i] == -INFINITY) ? 0.0f : fast::exp(high[i] - next);
            high[i] = next;
            float sum = 0;
            #pragma unroll
            for (int j = 0; j < Keys / 32; ++j) {
                const int col = lane + 32 * j;
                const float weight = (row < queries && col < count) ? fast::exp(logits[j] - next) : 0.0f;
                const half rounded = half(weight);
                sm.prob[elem + 32 * j] = rounded;
                if constexpr (Compensate) sm.correction[elem + 32 * j] = half(weight - float(rounded));
                sum += weight;
            }
            total[i] = fma(alpha, total[i], simd_sum(sum));
            if (lane == 0) sm.row_scale[row] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < output.get_capacity(); ++i) {
            if (output.is_valid_element(i)) {
                const int row = output.get_multidimensional_index(i)[1];
                output[i] = first == 0 ? 0.0f : output[i] * sm.row_scale[row];
            }
        }
        if (count == Keys) {
            auto values = vt.slice(0, first);
            value_op.run(pt, values, output);
            if constexpr (Compensate) {
                TileP low(sm.correction, ExtP());
                value_op.run(low, values, output);
            }
        } else {
            using LastP = tensor<threadgroup half, DeviceExt, tensor_inline>;
            const array<int32_t, 2> pitch{1, Keys};
            DeviceTile values(const_cast<device half*>(v) + first * stride, DeviceExt(Depth, count),
                              array<int32_t, 2>{1, stride});
            LastP weights(sm.prob, DeviceExt(count, Tile), pitch);
            last_op.run(weights, values, output);
            if constexpr (Compensate) {
                LastP low(sm.correction, DeviceExt(count, Tile), pitch);
                last_op.run(low, values, output);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < Tile / 4; ++i) {
            const int row = simd + 4 * i;
            sm.row_scale[row] = row < queries && total[i] > 0.0f ? 1.0f / total[i] : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint i = 0; i < output.get_capacity(); ++i) {
        if (!output.is_valid_element(i)) continue;
        const auto coord = output.get_multidimensional_index(i);
        const int row = coord[1], col = coord[0];
        if (row < queries) out[row * out_stride + col] = half(output[i] * sm.row_scale[row]);
    }
}
#endif
)MSL";
