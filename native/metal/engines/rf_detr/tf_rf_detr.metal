// SPDX-License-Identifier: Apache-2.0
#define RF_ITEM(name, body) \
kernel void rf_##name(RF_OUT void* o [[buffer(0)]], RF_IN void* a [[buffer(1)]], \
                      RF_IN void* b [[buffer(2)]], RF_IN void* c [[buffer(3)]], \
                      RF_IN void* d [[buffer(4)]], constant Params& p [[buffer(6)]], \
                      uint index [[thread_position_in_grid]]) { \
    int i = int(index) + p.base; \
    if (i < p.work) { body; } \
}
RF_ITEMS
#undef RF_ITEM

kernel void rf_norm(device half* out [[buffer(0)]], device const void* x [[buffer(1)]],
                    device const half* w [[buffer(2)]], device const half* b [[buffer(3)]],
                    device const half* residual [[buffer(4)]], device half* saved [[buffer(5)]],
                    constant Params& p [[buffer(6)]], uint group [[threadgroup_position_in_grid]],
                    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    int row = int(group) * 4 + int(simd) + p.base;
    if (row < p.work) norm(row, int(lane), p, out, x, w, b, residual, saved);
}

kernel void rf_flash(device half* out [[buffer(0)]], device const half* q [[buffer(1)]],
                     device const half* k [[buffer(2)]], device const half* v [[buffer(3)]],
                     constant Params& p [[buffer(6)]], uint group [[threadgroup_position_in_grid]],
                     uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    int item = int(group) * 4 + int(simd) + p.base;
    if (item < p.work) flash(item, int(lane), p, out, q, k, v);
}

template<int Depth>
struct FlashScratch {
    half tail[8 * Depth];
    // The second FP16 tile preserves the low bits of the FP32 softmax weights.
    half prob[8 * 32], correction[8 * 32];
    float tile[8 * 32];
    float diag[8 * 8];
};

template<int Depth>
void flash_mma(device half* out, device const half* q, device const half* k, device const half* v,
               constant Params& p, int tile, uint lane, threadgroup FlashScratch<Depth>& sm) {
    constexpr int Q = 8, K = 32;
    const int seq = p.v[3], stride = p.v[4], heads = p.v[2];
    const int start = tile / (heads * p.v[5]) * seq;
    const int first = tile % p.v[5] * Q;
    const int head = tile / p.v[5] % heads * Depth;
    const int q_rows = min(Q, seq - first);
    q += (start + first) * stride + head;
    k += start * stride + head;
    v += start * stride + head;

    simdgroup_half8x8 queries[Depth / 8];
    simdgroup_float8x8 output[Depth / 8];
    if (q_rows != Q) {
        for (int i = int(lane) * 4; i < Q * Depth; i += 32 * 4) {
            const int row = i / Depth, col = i % Depth;
            *reinterpret_cast<threadgroup half4*>(sm.tail + i) =
                row < q_rows ? *reinterpret_cast<device const half4*>(q + row * stride + col) : half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (int d = 0; d < Depth / 8; ++d) {
        if (q_rows == Q) simdgroup_load(queries[d], q + d * 8, stride);
        else simdgroup_load(queries[d], sm.tail + d * 8, Depth);
        output[d] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    }
    sm.diag[lane * 2] = 0;
    sm.diag[lane * 2 + 1] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float scale = rsqrt(float(Depth));
    float high[Q], total[Q] = {};
    #pragma unroll
    for (int r = 0; r < Q; ++r) high[r] = -INFINITY;

    // One SIMD group owns eight queries and streams successive key tiles.
    for (int key = 0; key < seq; key += K) {
        const int count = min(K, seq - key), full = count & ~7;
        if (full < count) {
            for (int i = int(lane) * 4; i < 8 * Depth; i += 32 * 4) {
                const int row = i / Depth, col = i % Depth;
                *reinterpret_cast<threadgroup half4*>(sm.tail + i) =
                    full + row < count ? *reinterpret_cast<device const half4*>(
                        k + (key + full + row) * stride + col) : half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (int j = 0; j < K; j += 8) {
            if (j >= count) break;
            simdgroup_float8x8 scores = make_filled_simdgroup_matrix<float, 8, 8>(0);
            #pragma unroll
            for (int d = 0; d < Depth / 8; ++d) {
                simdgroup_half8x8 keys;
                if (j < full) simdgroup_load(keys, k + (key + j) * stride + d * 8, stride, 0, true);
                else simdgroup_load(keys, sm.tail + d * 8, Depth, 0, true);
                simdgroup_multiply_accumulate(scores, queries[d], keys, scores);
            }
            simdgroup_store(scores, sm.tile + j, K);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool rescale = false;
        #pragma unroll
        for (int r = 0; r < Q; ++r) {
            float score = int(lane) < count ? sm.tile[r * K + lane] * scale : -INFINITY;
            const float top = simd_max(score);
            const float next = max(high[r], top);
            const float alpha = key == 0 ? 1.0f : exp(high[r] - next);
            const float weight = exp(score - next);
            total[r] = fma(alpha, total[r], simd_sum(weight));
            high[r] = next;
            rescale |= alpha != 1.0f;
            const half rounded = half(weight);
            sm.prob[r * K + lane] = rounded;
            sm.correction[r * K + lane] = half(weight - float(rounded));
            if (lane == uint(r)) sm.diag[r * 9] = alpha;
        }
        if (full < count) {
            for (int i = int(lane) * 4; i < 8 * Depth; i += 32 * 4) {
                const int row = i / Depth, col = i % Depth;
                *reinterpret_cast<threadgroup half4*>(sm.tail + i) =
                    full + row < count ? *reinterpret_cast<device const half4*>(
                        v + (key + full + row) * stride + col) : half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rescale) {
            simdgroup_float8x8 alpha;
            simdgroup_load(alpha, sm.diag, 8);
            #pragma unroll
            for (int d = 0; d < Depth / 8; ++d) simdgroup_multiply(output[d], alpha, output[d]);
        }
        #pragma unroll
        for (int j = 0; j < K; j += 8) {
            if (j >= count) break;
            simdgroup_half8x8 prob, correction;
            simdgroup_load(prob, sm.prob + j, K);
            simdgroup_load(correction, sm.correction + j, K);
            #pragma unroll
            for (int d = 0; d < Depth / 8; ++d) {
                simdgroup_half8x8 values;
                if (j < full) simdgroup_load(values, v + (key + j) * stride + d * 8, stride);
                else simdgroup_load(values, sm.tail + d * 8, Depth);
                simdgroup_multiply_accumulate(output[d], prob, values, output[d]);
                simdgroup_multiply_accumulate(output[d], correction, values, output[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (int d = 0; d < Depth / 8; ++d) {
        simdgroup_store(output[d], sm.tile, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int i = int(lane) * 2, r = i / 8, c = i % 8;
        if (r < q_rows) {
            const int to = (start + first + r) * p.v[1] + head + d * 8 + c;
            *reinterpret_cast<device half2*>(out + to) =
                half2(*reinterpret_cast<threadgroup float2*>(sm.tile + i) / total[r]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define RF_FLASH_MMA(depth) \
kernel void rf_flash_##depth(device half* out [[buffer(0)]], device const half* q [[buffer(1)]], \
                             device const half* k [[buffer(2)]], device const half* v [[buffer(3)]], \
                             constant Params& p [[buffer(6)]], uint group [[threadgroup_position_in_grid]], \
                             uint lane [[thread_index_in_threadgroup]]) { \
    threadgroup FlashScratch<depth> scratch; \
    flash_mma(out, q, k, v, p, int(group) + p.base, lane, scratch); \
}
RF_FLASH_MMA(32)
RF_FLASH_MMA(64)
RF_FLASH_MMA(128)
#undef RF_FLASH_MMA

#if __METAL_VERSION__ >= 400 && !defined(TF_DISABLE_VISION_M4)
#define RF_FLASH_M4(depth) \
kernel void rf_flash_m4_##depth(device half* out [[buffer(0)]], device const half* q [[buffer(1)]], \
                                device const half* k [[buffer(2)]], device const half* v [[buffer(3)]], \
                                constant Params& p [[buffer(6)]], uint3 tile [[threadgroup_position_in_grid]], \
                                uint tid [[thread_index_in_threadgroup]]) { \
    const int seq = p.v[3], stride = p.v[4], row = int(tile.x) * 32; \
    const int start = int(tile.z) * seq, head = int(tile.y) * depth; \
    threadgroup VisionFlashScratch<64, true> scratch; \
    vision_flash_m4<depth>(q + (start + row) * stride + head, k + start * stride + head, \
                    v + start * stride + head, out + (start + row) * p.v[1] + head, \
                    min(32, seq - row), seq, stride, p.v[1], tid, scratch); \
}
RF_FLASH_M4(32)
RF_FLASH_M4(64)
RF_FLASH_M4(128)
#undef RF_FLASH_M4
#endif

kernel void rf_topk(device int* out [[buffer(0)]], device const float* score [[buffer(1)]],
                    constant Params& p [[buffer(6)]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float best[1024];
    threadgroup int indices[1024];
    if (p.v[0] <= 1024) topk_sort(int(lane), p, out, score, best, indices);
    else topk(int(lane), p, out, score, best, indices);
}

// Metal 3 tiled GEMM. Each SIMD group owns an 8x16 output tile.
kernel void rf_gemm(device void* out [[buffer(0)]], device const half* x [[buffer(1)]],
                    device const half* w [[buffer(2)]], device const half* bias [[buffer(3)]],
                    constant Params& p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    int m = p.work, n = p.v[1], k = p.v[2];
    int row = int(group.y) * 16 + p.base, col = int(group.x) * 32;
    int sm = int(simd) / 2 * 8, sn = int(simd) % 2 * 16;
    threadgroup half lhs[16 * 16], rhs[32 * 16];
    threadgroup float values[16 * 32];
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int start = 0; start < k; start += 16) {
        for (uint j = tid; j < 16 * 16; j += 128) {
            int r = row + int(j / 16), c = start + int(j % 16);
            lhs[j] = r < m && c < k ? x[r * k + c] : half(0);
        }
        for (uint j = tid; j < 32 * 16; j += 128) {
            int r = col + int(j / 16), c = start + int(j % 16);
            rhs[j] = r < n && c < k ? w[r * k + c] : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < 16; j += 8) {
            simdgroup_half8x8 a, b0, b1;
            simdgroup_load(a, lhs + sm * 16 + j, 16);
            simdgroup_load(b0, rhs + sn * 16 + j, 16, 0, true);
            simdgroup_load(b1, rhs + (sn + 8) * 16 + j, 16, 0, true);
            simdgroup_multiply_accumulate(acc0, a, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a, b1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc0, values + sm * 32 + sn, 32);
    simdgroup_store(acc1, values + sm * 32 + sn + 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < 16 * 32; j += 128) {
        int r = row + int(j / 32), c = col + int(j % 32);
        if (r < m && c < n) rf_store_gemm(r * n + c, p.v[3], out, values[j] + float(bias[c]));
    }
}
