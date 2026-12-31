// SPDX-License-Identifier: MIT
#pragma once

// ViTPose Plus Small FP32 kernels from the M3 Pro plan at 9062f585.
// The host validates exact shapes, buffer roles and alignment before encoding.
namespace pose {
inline constexpr char shaders[] = R"MSL(
#include <metal_simdgroup_matrix>

template<uint Rows>
inline void vp_fetch(device const float4* src, uint k4, uint tid, thread float4* regs) {
    _Pragma("unroll")
    for (uint r = 0; r < Rows / 16; ++r)
        regs[r] = src[(r * 16 + tid / 8) * k4 + tid % 8];
}

template<uint Rows>
inline void vp_stage(threadgroup float* dst, uint tid, thread const float4* regs) {
    _Pragma("unroll")
    for (uint r = 0; r < Rows / 16; ++r)
        *(threadgroup float4*)(dst + (r * 16 + tid / 8) * 36 + (tid % 8) * 4) = regs[r];
}

template<uint BM, uint BN>
kernel void vp_tiled_f32(device const float4* x [[buffer(0)]],
                         device const float4* w [[buffer(1)]],
                         device const float* bias [[buffer(2)]],
                         device float* out [[buffer(3)]],
                         constant Step& s [[buffer(4)]],
                         uint2 tile [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint TM = BM / 16, TN = BN / 16;
    const uint k4 = s.p[1] / 4, n = s.p[2];
    const uint row = tile.y * BM, col = tile.x * BN;
    const uint sm = (sg / 2) * (BM / 2), sn = (sg % 2) * (BN / 2);
    threadgroup float a[BM * 36], b[BN * 36], seed[8 * BN];
    float4 va[TM], vb[TN];
    vp_fetch<BM>(x + row * k4, k4, tid, va);
    vp_fetch<BN>(w + col * k4, k4, tid, vb);
    const float init = bias[col + tid % BN];
    for (uint i = tid; i < 8 * BN; i += 128) seed[i] = init;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 c[TM][TN];
    _Pragma("unroll")
    for (uint j = 0; j < TN; ++j) {
        simdgroup_load(c[0][j], seed + sn + j * 8, BN);
        _Pragma("unroll")
        for (uint i = 1; i < TM; ++i) c[i][j] = c[0][j];
    }
    for (uint q = 0; q < k4; q += 8) {
        vp_stage<BM>(a, tid, va);
        vp_stage<BN>(b, tid, vb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Fetch the next 32 coefficients while the current tile is live.
        if (q + 8 < k4) {
            vp_fetch<BM>(x + row * k4 + q + 8, k4, tid, va);
            vp_fetch<BN>(w + col * k4 + q + 8, k4, tid, vb);
        }
        _Pragma("unroll")
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 ax[TM], bw[TN];
            _Pragma("unroll")
            for (uint i = 0; i < TM; ++i)
                simdgroup_load(ax[i], a + (sm + i * 8) * 36 + kk, 36);
            _Pragma("unroll")
            for (uint j = 0; j < TN; ++j)
                simdgroup_load(bw[j], b + (sn + j * 8) * 36 + kk, 36, 0, true);
            _Pragma("unroll")
            for (uint i = 0; i < TM; ++i)
                _Pragma("unroll")
                for (uint j = 0; j < TN; ++j)
                    simdgroup_multiply_accumulate(c[i][j], ax[i], bw[j], c[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("unroll")
    for (uint i = 0; i < TM; ++i)
        _Pragma("unroll")
        for (uint j = 0; j < TN; ++j)
            simdgroup_store(c[i][j], out + (row + sm + i * 8) * n + col + sn + j * 8, n);
}

#define VP_TILE(NAME, BM, BN) template [[host_name(NAME)]] kernel void vp_tiled_f32<BM, BN>(device const float4*, device const float4*, device const float*, device float*, constant Step&, uint2, uint, uint)

VP_TILE("vp_tiled_32x64", 32, 64);


#undef VP_TILE
kernel void vp_patch_f32(device const packed_float3* rgb [[buffer(0)]],
                         device packed_float3* patches [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    const uint patch = i / 256;
    const int y = int((patch / 12) * 16 + (i / 16) % 16) - 2;
    const int x = int((patch % 12) * 16 + i % 16) - 2;
    float3 value = 0.0f;
    if (y >= 0 && x >= 0) value = float3(rgb[y * 192 + x]);
    patches[i] = packed_float3(value);
}
kernel void vp_pad_f32(device const float4* x [[buffer(0)]],
                       device float4* padded [[buffer(1)]],
                       constant Step& s [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    const uint h = s.p[0], w = s.p[1], c4 = s.p[4] / 4;
    const uint y = (i / c4) % (h + 2), col = (i / c4) / (h + 2);
    float4 value = 0.0f;
    if (y && y <= h && col && col <= w)
        value = x[((y - 1) * w + col - 1) * c4 + i % c4];
    padded[i] = value;
}

// Fix output x and y parity. For each of the four surviving taps,
// multiply sixteen vertically adjacent input pixels by sixteen filters.
// Store directly to every second output row in NHWC order.
kernel void vp_deconv_f32(device const float* padded [[buffer(0)]],
                          device const float* weights [[buffer(1)]],
                          device const float* bias [[buffer(2)]],
                          device float* out [[buffer(3)]],
                          constant Step& s [[buffer(4)]],
                          uint3 tile [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint h = s.p[0], ow = s.p[3], ci = s.p[4], co = s.p[5];
    const uint ox = tile.y, px = ox % 2, py = tile.z % 2;
    const uint row = (tile.z / 2) * 16;
    const uint col = tile.x * 64 + sg * 16;
    threadgroup float seed[8 * 64];
    const float b = bias[tile.x * 64 + tid % 64];
    for (uint j = tid; j < 8 * 64; j += 128) seed[j] = b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 c00, c01;
    simdgroup_load(c00, seed + sg * 16, 64);
    simdgroup_load(c01, seed + sg * 16 + 8, 64);
    simdgroup_float8x8 c10 = c00, c11 = c01;
    const uint ws = 16 * ci;
    for (uint tap = 0; tap < 4; ++tap) {
        const uint iy = 1 + row + py - tap / 2;
        const uint ix = 1 + ox / 2 + px - tap % 2;
        const uint ky = 1 - py + 2 * (tap / 2);
        const uint kx = 1 - px + 2 * (tap % 2);
        device const float* x = padded + (ix * (h + 2) + iy) * ci;
        device const float* w = weights + col * ws + (ky * 4 + kx) * ci;
        for (uint j = 0; j < ci; j += 8) {
            simdgroup_float8x8 x0, x1, w0, w1;
            simdgroup_load(x0, x + j, ci);
            simdgroup_load(x1, x + 8 * ci + j, ci);
            simdgroup_load(w0, w + j, ws, 0, true);
            simdgroup_load(w1, w + 8 * ws + j, ws, 0, true);
            simdgroup_multiply_accumulate(c00, x0, w0, c00);
            simdgroup_multiply_accumulate(c01, x0, w1, c01);
            simdgroup_multiply_accumulate(c10, x1, w0, c10);
            simdgroup_multiply_accumulate(c11, x1, w1, c11);
        }
    }
    const uint stride = 2 * ow * co;
    device float* y = out + ((2 * row + py) * ow + ox) * co + col;
    simdgroup_store(c00, y, stride);
    simdgroup_store(c01, y + 8, stride);
    simdgroup_store(c10, y + 8 * stride, stride);
    simdgroup_store(c11, y + 8 * stride + 8, stride);
}
inline void vp_dc2_fetch(device const float4* padded, device const float4* w,
                         uint ox, uint py, uint q, uint tid,
                         thread float4* va, thread float4* vb) {
    const uint tap = q / 64, offset = q % 64;
    const uint ix = 1 + ox / 2 + ox % 2 - tap % 2, iy = 1 + py - tap / 2;
    const uint ky = 1 - py + 2 * (tap / 2), kx = 1 - ox % 2 + 2 * (tap % 2);
    vp_fetch<32>(padded + (ix * 34 + iy) * 64 + offset, 64, tid, va);
    vp_fetch<64>(w + (ky * 4 + kx) * 64 + offset, 16 * 64, tid, vb);
}

kernel void vp_dc2_f32(device const float4* padded [[buffer(0)]],
                       device const float4* weights [[buffer(1)]],
                       device const float* bias [[buffer(2)]],
                       device float* out [[buffer(3)]],
                       uint3 tile [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    // All 32 rows of an output column at fixed parity, by 64 channels.
    const uint col = tile.x * 64, ox = tile.y, py = tile.z;
    const uint sm = (sg / 2) * 16, sn = (sg % 2) * 32;
    device const float4* w = weights + col * 16 * 64;
    threadgroup float a[32 * 36], b[64 * 36], seed[8 * 64];
    float4 va[2], vb[4];
    vp_dc2_fetch(padded, w, ox, py, 0, tid, va, vb);
    const float init = bias[col + tid % 64];
    for (uint i = tid; i < 8 * 64; i += 128) seed[i] = init;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 c[2][4];
    _Pragma("unroll")
    for (uint j = 0; j < 4; ++j) {
        simdgroup_load(c[0][j], seed + sn + j * 8, 64);
        c[1][j] = c[0][j];
    }
    for (uint q = 0; q < 4 * 64; q += 8) {
        vp_stage<32>(a, tid, va);
        vp_stage<64>(b, tid, vb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q + 8 < 4 * 64) vp_dc2_fetch(padded, w, ox, py, q + 8, tid, va, vb);
        _Pragma("unroll")
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 ax[2], bw[4];
            _Pragma("unroll")
            for (uint i = 0; i < 2; ++i)
                simdgroup_load(ax[i], a + (sm + i * 8) * 36 + kk, 36);
            _Pragma("unroll")
            for (uint j = 0; j < 4; ++j)
                simdgroup_load(bw[j], b + (sn + j * 8) * 36 + kk, 36, 0, true);
            _Pragma("unroll")
            for (uint i = 0; i < 2; ++i)
                _Pragma("unroll")
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(c[i][j], ax[i], bw[j], c[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    constexpr uint stride = 2 * 48 * 256;
    device float* y = out + (py * 48 + ox) * 256 + col + sn;
    _Pragma("unroll")
    for (uint i = 0; i < 2; ++i)
        _Pragma("unroll")
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(c[i][j], y + (sm + i * 8) * stride + j * 8, stride);
}
// ViTPose Plus Small: one SIMD group owns eight queries of one head.
// The 8x192 score tile fits in 6 KiB. Share each K/V read across all
// eight rows and keep Q, K, V, logits and probabilities entirely FP32.
kernel void vp_attention_192x32(device const float* q [[buffer(0)]],
                                device const float* k [[buffer(1)]],
                                device const float* v [[buffer(2)]],
                                device float* out [[buffer(3)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint n = 192, heads = 12, stride = heads * 32;
    const uint head = (group % heads) * 32;
    const uint base = (group / heads) * 8 * stride + head;
    threadgroup float scores[8 * n];
    simdgroup_float8x8 query[4];
    _Pragma("unroll")
    for (uint d = 0; d < 4; ++d)
        simdgroup_load(query[d], q + base + d * 8, stride);
    for (uint key = 0; key < n; key += 8) {
        auto tile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        _Pragma("unroll")
        for (uint d = 0; d < 4; ++d) {
            simdgroup_float8x8 keys;
            simdgroup_load(keys, k + key * stride + head + d * 8, stride, 0, true);
            simdgroup_multiply_accumulate(tile, query[d], keys, tile);
        }
        simdgroup_store(tile, scores + key, n);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < 8; ++r) {
        float s[6], peak = -3.402823466e38f;
        _Pragma("unroll")
        for (uint j = 0; j < 6; ++j) {
            s[j] = scores[r * n + j * 32 + lane] * (1.0f / sqrt(32.0f));
            peak = max(peak, s[j]);
        }
        peak = simd_max(peak);
        float sum = 0;
        _Pragma("unroll")
        for (uint j = 0; j < 6; ++j) {
            s[j] = exp(s[j] - peak);
            sum += s[j];
        }
        const float inv = 1.0f / simd_sum(sum);
        _Pragma("unroll")
        for (uint j = 0; j < 6; ++j)
            scores[r * n + j * 32 + lane] = s[j] * inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc[4];
    _Pragma("unroll")
    for (uint d = 0; d < 4; ++d)
        acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint key = 0; key < n; key += 8) {
        simdgroup_float8x8 probabilities;
        simdgroup_load(probabilities, scores + key, n);
        _Pragma("unroll")
        for (uint d = 0; d < 4; ++d) {
            simdgroup_float8x8 values;
            simdgroup_load(values, v + key * stride + head + d * 8, stride);
            simdgroup_multiply_accumulate(acc[d], probabilities, values, acc[d]);
        }
    }
    _Pragma("unroll")
    for (uint d = 0; d < 4; ++d)
        simdgroup_store(acc[d], out + base + d * 8, stride);
}
)MSL";
} // namespace pose
