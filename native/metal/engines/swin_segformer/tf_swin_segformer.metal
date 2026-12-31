// SPDX-License-Identifier: MIT
// tinyfused Bare-Metal Swin Transformer & SegFormer Kernels (tf_swin_segformer.metal)
// Covers Package 14: Swin (cyclic-roll shifted-window 2D-RPB MHSA + patch merge) & SegFormer (SRA + Mix-FFN + All-MLP).

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct SwinRollParams    { int B, H, W, C, ws, shift; };
struct SwinRollPadParams { int B, H, W, Hp, Wp, C, ws, shift; };
struct SwinMdParams      { int M, D; };
struct SwinMhaParams     { int B_win, nW, Sq, Sk, H, Dh, has_rpb, has_mask; float scale; };
struct SwinMergeParams   { int B, H, W, C; };
struct SegFoldParams     { int B, H, W, C, h[4], w[4]; };
struct SwinLayoutParams  { int B, C, H, W, is_f16; };
struct SwinGemmParams    { int M, N, K, has_bias, has_res, act, write_f32, write_f16; };

// 2-pass centered FP32 LayerNorm:
// - Single-simdgroup (tpg=32, ZERO threadgroup_barriers!) when C<=256 && (C&3)==0 (covers Swin S0/S1 & ALL 4 SegFormer stages!)
// - 1-read register-cached multi-simdgroup when C<=1024 && (C&3)==0.
kernel void swin_layernorm_f32(
    device const float* src [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* dst_f32 [[buffer(3)]],
    device half* dst_f16 [[buffer(4)]],
    constant CnnLnParams& p [[buffer(5)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int m = int(bid);
    if (m >= p.M) return;
    if ((p.C & 3) == 0 && tpg == 32) {
        int C4 = p.C >> 2;
        device const float4* row4 = (device const float4*)(src + size_t(m) * p.C);
        device const float4* w4 = (device const float4*)w;
        device const float4* b4 = (device const float4*)b;
        device float4* d32 = (device float4*)(dst_f32 + size_t(m) * p.C);
        device half4* d16 = (device half4*)(dst_f16 + size_t(m) * p.C);
        float4 v0 = (int(tid) < C4) ? row4[tid] : float4(0.0f);
        float4 v1 = (int(tid + 32) < C4) ? row4[tid + 32] : float4(0.0f);
        float s1 = (int(tid) < C4 ? (v0.x + v0.y + v0.z + v0.w) : 0.0f)
                 + (int(tid + 32) < C4 ? (v1.x + v1.y + v1.z + v1.w) : 0.0f);
        float mean = simd_sum(s1) / float(p.C);
        float s2 = 0.0f;
        if (int(tid) < C4) { float4 d = v0 - mean; s2 += dot(d, d); }
        if (int(tid + 32) < C4) { float4 d = v1 - mean; s2 += dot(d, d); }
        float inv = rsqrt(max(simd_sum(s2) / float(p.C), 0.0f) + p.eps);
        if (int(tid) < C4) {
            float4 o = (v0 - mean) * inv * w4[tid] + b4[tid];
            if (p.write_f32) d32[tid] = o;
            if (p.write_f16) d16[tid] = half4(o);
        }
        if (int(tid + 32) < C4) {
            float4 o = (v1 - mean) * inv * w4[tid + 32] + b4[tid + 32];
            if (p.write_f32) d32[tid + 32] = o;
            if (p.write_f16) d16[tid + 32] = half4(o);
        }
        return;
    }
    threadgroup float sm[8];
    threadgroup float s_mean, s_inv;
    uint wid = tid >> 5, nw = tpg >> 5;
    if ((p.C & 3) == 0) {
        int C4 = p.C >> 2;
        device const float4* row4 = (device const float4*)(src + size_t(m) * p.C);
        device const float4* w4 = (device const float4*)w;
        device const float4* b4 = (device const float4*)b;
        device float4* d32 = (device float4*)(dst_f32 + size_t(m) * p.C);
        device half4* d16 = (device half4*)(dst_f16 + size_t(m) * p.C);
        if (C4 <= int(tpg) * 2) {
            float4 v0 = (int(tid) < C4) ? row4[tid] : float4(0.0f);
            float4 v1 = (int(tid + tpg) < C4) ? row4[tid + tpg] : float4(0.0f);
            float s1 = (int(tid) < C4 ? (v0.x + v0.y + v0.z + v0.w) : 0.0f)
                     + (int(tid + tpg) < C4 ? (v1.x + v1.y + v1.z + v1.w) : 0.0f);
            s1 = simd_sum(s1);
            if ((tid & 31) == 0) sm[wid] = s1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float ts = 0.0f;
                for (uint j = 0; j < nw; ++j) ts += sm[j];
                s_mean = ts / float(p.C);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float mean = s_mean;
            float s2 = 0.0f;
            if (int(tid) < C4) { float4 d = v0 - mean; s2 += dot(d, d); }
            if (int(tid + tpg) < C4) { float4 d = v1 - mean; s2 += dot(d, d); }
            s2 = simd_sum(s2);
            if ((tid & 31) == 0) sm[wid] = s2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float tv = 0.0f;
                for (uint j = 0; j < nw; ++j) tv += sm[j];
                s_inv = rsqrt(max(tv / float(p.C), 0.0f) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = s_inv;
            if (int(tid) < C4) {
                float4 o = (v0 - mean) * inv * w4[tid] + b4[tid];
                if (p.write_f32) d32[tid] = o;
                if (p.write_f16) d16[tid] = half4(o);
            }
            if (int(tid + tpg) < C4) {
                float4 o = (v1 - mean) * inv * w4[tid + tpg] + b4[tid + tpg];
                if (p.write_f32) d32[tid + tpg] = o;
                if (p.write_f16) d16[tid + tpg] = half4(o);
            }
            return;
        }
        float s1 = 0.0f;
        for (int c4 = int(tid); c4 < C4; c4 += int(tpg)) { float4 v = row4[c4]; s1 += v.x + v.y + v.z + v.w; }
        s1 = simd_sum(s1);
        if ((tid & 31) == 0) sm[wid] = s1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float ts = 0.0f;
            for (uint j = 0; j < nw; ++j) ts += sm[j];
            s_mean = ts / float(p.C);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = s_mean, s2 = 0.0f;
        for (int c4 = int(tid); c4 < C4; c4 += int(tpg)) { float4 d = row4[c4] - mean; s2 += dot(d, d); }
        s2 = simd_sum(s2);
        if ((tid & 31) == 0) sm[wid] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tv = 0.0f;
            for (uint j = 0; j < nw; ++j) tv += sm[j];
            s_inv = rsqrt(max(tv / float(p.C), 0.0f) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = s_inv;
        for (int c4 = int(tid); c4 < C4; c4 += int(tpg)) {
            float4 o = (row4[c4] - mean) * inv * w4[c4] + b4[c4];
            if (p.write_f32) d32[c4] = o;
            if (p.write_f16) d16[c4] = half4(o);
        }
        return;
    }
    device const float* row = src + size_t(m) * p.C;
    float s1 = 0.0f;
    for (int c = int(tid); c < p.C; c += int(tpg)) s1 += row[c];
    s1 = simd_sum(s1);
    if ((tid & 31) == 0) sm[wid] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts = 0.0f;
        for (uint j = 0; j < nw; ++j) ts += sm[j];
        s_mean = ts / float(p.C);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean, s2 = 0.0f;
    for (int c = int(tid); c < p.C; c += int(tpg)) { float d = row[c] - mean; s2 += d * d; }
    s2 = simd_sum(s2);
    if ((tid & 31) == 0) sm[wid] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tv = 0.0f;
        for (uint j = 0; j < nw; ++j) tv += sm[j];
        s_inv = rsqrt(max(tv / float(p.C), 0.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_inv;
    size_t base = size_t(m) * p.C;
    for (int c = int(tid); c < p.C; c += int(tpg)) {
        float v = (row[c] - mean) * inv * w[c] + b[c];
        if (p.write_f32) dst_f32[base + c] = v;
        if (p.write_f16) dst_f16[base + c] = half(v);
    }
}

// Templated fused simdgroup_half8x8 -> simdgroup_float8x8 GEMM + bias + act + residual with register prefetching.
// BM=64,BN=64 (TM=4,TN=4) for large M; BM=32,BN=64 (TM=2,TN=4) for small/medium M (2x wave occupancy!).
template <int BM, int BN>
kernel void swin_gemm_epilogue_t(
    device const half* A [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* res [[buffer(3)]],
    device float* dst_f32 [[buffer(4)]],
    device half* dst_f16 [[buffer(5)]],
    constant SwinGemmParams& p [[buffer(6)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int BK = 32, LD = 40;
    constexpr int TM = BM / 16, TN = BN / 16; // 4 simdgroups (2x2)
    constexpr int RA = BM / 32, RB = BN / 32; // rows loaded per thread (128 threads = 32 rows x 4 groups of 8 halves)
    const int row0 = int(tile.y) * BM, col0 = int(tile.x) * BN;
    const int sm = int(sg >> 1) * (BM / 2), sn = int(sg & 1) * (BN / 2);
    threadgroup half sA[BM * LD];
    threadgroup half sB[BN * LD];
    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll")
    for (int i = 0; i < TM; ++i)
        _Pragma("unroll")
        for (int j = 0; j < TN; ++j)
            acc[i][j] = simdgroup_float8x8(0.0f);

    const int r_loc = int(tid >> 2);       // 0..31
    const int k_loc = int(tid & 3) * 8;    // 0, 8, 16, 24
    const bool full_m = (row0 + BM <= p.M);
    const bool full_n = (col0 + BN <= p.N);
    const bool k_aligned = ((p.K & 7) == 0);

    half4 pa_reg[RA][2], pb_reg[RB][2];
    auto fetch_a = [&](int k0) {
        if (full_m && k0 + BK <= p.K && k_aligned) {
            _Pragma("unroll")
            for (int r = 0; r < RA; ++r) {
                device const half4* pa = (device const half4*)(A + size_t(row0 + r * 32 + r_loc) * p.K + k0 + k_loc);
                pa_reg[r][0] = pa[0]; pa_reg[r][1] = pa[1];
            }
        } else {
            for (int r = 0; r < RA; ++r) {
                int gr = row0 + r * 32 + r_loc;
                half tmp[8] = {0,0,0,0,0,0,0,0};
                if (gr < p.M) {
                    device const half* pa = A + size_t(gr) * p.K + k0 + k_loc;
                    for (int t = 0; t < 8; ++t) if (k0 + k_loc + t < p.K) tmp[t] = pa[t];
                }
                pa_reg[r][0] = half4(tmp[0], tmp[1], tmp[2], tmp[3]);
                pa_reg[r][1] = half4(tmp[4], tmp[5], tmp[6], tmp[7]);
            }
        }
    };
    auto fetch_b = [&](int k0) {
        if (full_n && k0 + BK <= p.K && k_aligned) {
            _Pragma("unroll")
            for (int r = 0; r < RB; ++r) {
                device const half4* pb = (device const half4*)(W + size_t(col0 + r * 32 + r_loc) * p.K + k0 + k_loc);
                pb_reg[r][0] = pb[0]; pb_reg[r][1] = pb[1];
            }
        } else {
            for (int r = 0; r < RB; ++r) {
                int gc = col0 + r * 32 + r_loc;
                half tmp[8] = {0,0,0,0,0,0,0,0};
                if (gc < p.N) {
                    device const half* pb = W + size_t(gc) * p.K + k0 + k_loc;
                    for (int t = 0; t < 8; ++t) if (k0 + k_loc + t < p.K) tmp[t] = pb[t];
                }
                pb_reg[r][0] = half4(tmp[0], tmp[1], tmp[2], tmp[3]);
                pb_reg[r][1] = half4(tmp[4], tmp[5], tmp[6], tmp[7]);
            }
        }
    };

    if (p.K > 0) { fetch_a(0); fetch_b(0); }
    for (int k0 = 0; k0 < p.K; k0 += BK) {
        _Pragma("unroll")
        for (int r = 0; r < RA; ++r) {
            threadgroup half4* da = (threadgroup half4*)(sA + (r * 32 + r_loc) * LD + k_loc);
            da[0] = pa_reg[r][0]; da[1] = pa_reg[r][1];
        }
        _Pragma("unroll")
        for (int r = 0; r < RB; ++r) {
            threadgroup half4* db = (threadgroup half4*)(sB + (r * 32 + r_loc) * LD + k_loc);
            db[0] = pb_reg[r][0]; db[1] = pb_reg[r][1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + BK < p.K) { fetch_a(k0 + BK); fetch_b(k0 + BK); }
        _Pragma("unroll")
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 ax[TM], bw[TN];
            _Pragma("unroll")
            for (int i = 0; i < TM; ++i)
                simdgroup_load(ax[i], sA + (sm + i * 8) * LD + kk, LD);
            _Pragma("unroll")
            for (int j = 0; j < TN; ++j)
                simdgroup_load(bw[j], sB + (sn + j * 8) * LD + kk, LD, 0, true);
            _Pragma("unroll")
            for (int i = 0; i < TM; ++i)
                _Pragma("unroll")
                for (int j = 0; j < TN; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], ax[i], bw[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: vectorized float4/half4 stores using sB (5120 B >= 4 * 8 * 32 * 4 = 4096 B).
    threadgroup float* sOut = (threadgroup float*)sB + int(sg) * 256;
    const int lane = int(tid & 31);
    const int lr = lane >> 2;        // 0..7
    const int lc0 = (lane & 3) * 8;  // 0, 8, 16, 24
    const int gc_base = col0 + sn + lc0;
    const bool vec_ok = (gc_base + 8 <= p.N) && ((p.N & 3) == 0);
    float4 bv0 = float4(0.0f), bv1 = float4(0.0f);
    if (p.has_bias && vec_ok) {
        bv0 = *(device const float4*)(bias + gc_base);
        bv1 = *(device const float4*)(bias + gc_base + 4);
    }
    _Pragma("unroll")
    for (int i = 0; i < TM; ++i) {
        _Pragma("unroll")
        for (int j = 0; j < TN; ++j) simdgroup_store(acc[i][j], sOut + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int gr = row0 + sm + i * 8 + lr;
        if (gr < p.M) {
            size_t row_off = size_t(gr) * p.N + gc_base;
            if (vec_ok) {
                float4 v0 = *(threadgroup const float4*)(sOut + lr * 32 + lc0);
                float4 v1 = *(threadgroup const float4*)(sOut + lr * 32 + lc0 + 4);
                if (p.has_bias) { v0 += bv0; v1 += bv1; }
                v0 = cnn_act(v0, p.act);
                v1 = cnn_act(v1, p.act);
                if (p.has_res) {
                    v0 += *(device const float4*)(res + row_off);
                    v1 += *(device const float4*)(res + row_off + 4);
                }
                if (p.write_f32) {
                    *(device float4*)(dst_f32 + row_off) = v0;
                    *(device float4*)(dst_f32 + row_off + 4) = v1;
                }
                if (p.write_f16) {
                    *(device half4*)(dst_f16 + row_off) = half4(v0);
                    *(device half4*)(dst_f16 + row_off + 4) = half4(v1);
                }
            } else {
                for (int t = 0; t < 8; ++t) {
                    int gc = gc_base + t;
                    if (gc < p.N) {
                        float v = sOut[lr * 32 + lc0 + t];
                        if (p.has_bias) v += bias[gc];
                        v = cnn_act(v, p.act);
                        if (p.has_res) v += res[row_off + t];
                        if (p.write_f32) dst_f32[row_off + t] = v;
                        if (p.write_f16) dst_f16[row_off + t] = half(v);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
template [[host_name("swin_gemm_epilogue_f16")]] kernel decltype(swin_gemm_epilogue_t<64, 64>) swin_gemm_epilogue_t<64, 64>;
template [[host_name("swin_gemm_epilogue_32x64_f16")]] kernel decltype(swin_gemm_epilogue_t<32, 64>) swin_gemm_epilogue_t<32, 64>;

// 3x3 depthwise convolution with bias and GELU for the MLPs of SegFormer.
kernel void seg_dwconv3x3_gelu(
    device const float* src [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device half* dst [[buffer(4)]],
    constant CnnDwConvParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x) * 4, row = int(gid.y);
    int M = p.B * p.H_out * p.W_out;
    if (c >= p.C || row >= M) return;
    int hw = p.H_out * p.W_out;
    int bn = row / hw, rem = row - bn * hw;
    int oh = rem / p.W_out, ow = rem - oh * p.W_out;
    float4 acc = *(device const float4*)(b + c);
    const int y0 = oh - 1, x0 = ow - 1;
    const int kh0 = max(0, -y0), kh1 = min(3, p.H_in - y0), kw0 = max(0, -x0), kw1 = min(3, p.W_in - x0);
    device const float* image = src + size_t(bn) * p.H_in * p.W_in * p.C + c;
    for (int kh = kh0; kh < kh1; ++kh) {
        device const float* line = image + size_t(y0 + kh) * p.W_in * p.C;
        device const float* taps = w + kh * 3 * p.C + c;
        for (int kw = kw0; kw < kw1; ++kw) {
            float4 xv = *(device const float4*)(line + size_t(x0 + kw) * p.C);
            float4 wv = *(device const float4*)(taps + kw * p.C);
            acc = fma(xv, wv, acc);
        }
    }
    *(device half4*)(dst + size_t(row) * p.C + c) = half4(cnn_gelu(acc));
}

template <typename T> inline void swin_copy(device half* dst, device const half* src) {
    *(device typename CnnLane<T>::H*)dst = *(device const typename CnnLane<T>::H*)src;
}

template <typename T>
kernel void swin_roll_win_part_f16_t(
    device const half* src [[buffer(0)]], device half* dst [[buffer(1)]],
    constant SwinRollParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x) * CnnLane<T>::N, row = int(gid.y);
    if (c >= p.C || row >= p.B * p.H * p.W) return;
    int b = row / (p.H * p.W), rem = row - b * (p.H * p.W);
    int ry = rem / p.W, rx = rem - ry * p.W;
    int sy = (ry + p.shift) % p.H, sx = (rx + p.shift) % p.W;
    int nw_h = p.H / p.ws, nw_w = p.W / p.ws;
    int wy = ry / p.ws, wx = rx / p.ws, ly = ry - wy * p.ws, lx = rx - wx * p.ws;
    size_t out_row = ((size_t(b) * nw_h + wy) * nw_w + wx) * (p.ws * p.ws) + ly * p.ws + lx;
    swin_copy<T>(dst + out_row * p.C + c, src + ((size_t(b) * p.H + sy) * p.W + sx) * p.C + c);
}
CNN_ONE_AND_BY4(swin_roll_win_part_f16)

template <typename T>
kernel void swin_win_unpart_unroll_f16_t(
    device const half* src [[buffer(0)]], device half* dst [[buffer(1)]],
    constant SwinRollParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x) * CnnLane<T>::N, row = int(gid.y);
    if (c >= p.C || row >= p.B * p.H * p.W) return;
    int b = row / (p.H * p.W), rem = row - b * (p.H * p.W);
    int ry = rem / p.W, rx = rem - ry * p.W;
    int sy = (ry + p.shift) % p.H, sx = (rx + p.shift) % p.W;
    int nw_h = p.H / p.ws, nw_w = p.W / p.ws;
    int wy = ry / p.ws, wx = rx / p.ws, ly = ry - wy * p.ws, lx = rx - wx * p.ws;
    size_t in_row = ((size_t(b) * nw_h + wy) * nw_w + wx) * (p.ws * p.ws) + ly * p.ws + lx;
    swin_copy<T>(dst + ((size_t(b) * p.H + sy) * p.W + sx) * p.C + c, src + in_row * p.C + c);
}
CNN_ONE_AND_BY4(swin_win_unpart_unroll_f16)

template <typename T>
kernel void swin_roll_win_part_pad_f16_t(
    device const half* src [[buffer(0)]], device half* dst [[buffer(1)]],
    constant SwinRollPadParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x) * CnnLane<T>::N, row = int(gid.y);
    if (c >= p.C || row >= p.B * p.Hp * p.Wp) return;
    int b = row / (p.Hp * p.Wp), rem = row - b * (p.Hp * p.Wp);
    int ry = rem / p.Wp, rx = rem - ry * p.Wp;
    int sy = (ry + p.shift) % p.Hp, sx = (rx + p.shift) % p.Wp;
    int nw_h = p.Hp / p.ws, nw_w = p.Wp / p.ws;
    int wy = ry / p.ws, wx = rx / p.ws, ly = ry - wy * p.ws, lx = rx - wx * p.ws;
    size_t out_row = ((size_t(b) * nw_h + wy) * nw_w + wx) * (p.ws * p.ws) + ly * p.ws + lx;
    device half* dp = dst + out_row * p.C + c;
    if (sy < p.H && sx < p.W) {
        swin_copy<T>(dp, src + ((size_t(b) * p.H + sy) * p.W + sx) * p.C + c);
    } else {
        *(device typename CnnLane<T>::H*)dp = vec_half(T(0.0f));
    }
}
CNN_ONE_AND_BY4(swin_roll_win_part_pad_f16)

template <typename T>
kernel void swin_win_unpart_unroll_pad_f16_t(
    device const half* src [[buffer(0)]], device half* dst [[buffer(1)]],
    constant SwinRollPadParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x) * CnnLane<T>::N, row = int(gid.y);
    if (c >= p.C || row >= p.B * p.H * p.W) return;
    int b = row / (p.H * p.W), rem = row - b * (p.H * p.W);
    int sy = rem / p.W, sx = rem - sy * p.W;
    int ry = (sy - p.shift + p.Hp) % p.Hp, rx = (sx - p.shift + p.Wp) % p.Wp;
    int nw_h = p.Hp / p.ws, nw_w = p.Wp / p.ws;
    int wy = ry / p.ws, wx = rx / p.ws, ly = ry - wy * p.ws, lx = rx - wx * p.ws;
    size_t in_row = ((size_t(b) * nw_h + wy) * nw_w + wx) * (p.ws * p.ws) + ly * p.ws + lx;
    swin_copy<T>(dst + ((size_t(b) * p.H + sy) * p.W + sx) * p.C + c, src + in_row * p.C + c);
}
CNN_ONE_AND_BY4(swin_win_unpart_unroll_pad_f16)

kernel void swin_split_qkv_f16(
    device const half* qkv [[buffer(0)]], device const float* b [[buffer(1)]],
    device half* Q [[buffer(2)]], device half* K [[buffer(3)]], device half* V [[buffer(4)]],
    constant SwinMdParams& p [[buffer(5)]], uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= p.D || m >= p.M) return;
    size_t sb = size_t(m) * (3 * p.D), db = size_t(m) * p.D + d;
    Q[db] = half(float(qkv[sb + d]) + b[d]);
    K[db] = half(float(qkv[sb + p.D + d]) + b[p.D + d]);
    V[db] = half(float(qkv[sb + 2 * p.D + d]) + b[2 * p.D + d]);
}

template <typename T>
kernel void swin_add_bias_f16_t(
    device half* x [[buffer(0)]], device const float* b [[buffer(1)]],
    constant SwinMdParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x) * CnnLane<T>::N, m = int(gid.y);
    if (d >= p.D || m >= p.M) return;
    device typename CnnLane<T>::H* at = (device typename CnnLane<T>::H*)(x + size_t(m) * p.D + d);
    *at = vec_half(T(*at) + cnn_get<T>(b + d));
}
CNN_ONE_AND_BY4(swin_add_bias_f16)

kernel void swin_win_mha_f16(
    device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]], device const half* V [[buffer(2)]],
    device const float* rpb [[buffer(3)]], device const float* mask [[buffer(4)]],
    device half* Out [[buffer(5)]], constant SwinMhaParams& p [[buffer(6)]],
    uint3 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    constexpr int NQ = 4, BK = 32;
    int warp = int(tid) >> 5, lane = int(tid) & 31;
    int qi = int(bid.x) * NQ + warp, h = int(bid.y), bw = int(bid.z);
    if (h >= p.H || bw >= p.B_win) return;
    int D = p.H * p.Dh;
    device const half* kb = K + size_t(bw) * p.Sk * D + h * p.Dh;
    device const half* vb = V + size_t(bw) * p.Sk * D + h * p.Dh;
    int win_id = (p.nW > 0) ? (bw % p.nW) : 0;

    float rq[4] = {0, 0, 0, 0}, acc[4] = {0, 0, 0, 0};
    bool valid = (qi < p.Sq);
    if (valid) {
        device const half* qr = Q + (size_t(bw) * p.Sq + qi) * D + h * p.Dh;
        for (int j = 0; j < 4; ++j) { int d = lane + j * 32; if (d < p.Dh) rq[j] = float(qr[d]) * p.scale; }
    }
    threadgroup half sK[BK * 128], sV[BK * 128];
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k0 = 0; k0 < p.Sk; k0 += BK) {
        int lim = min(BK, p.Sk - k0);
        for (int idx = int(tid); idx < lim * p.Dh; idx += 128) {
            int r = idx / p.Dh, c = idx - r * p.Dh;
            sK[r * p.Dh + c] = kb[size_t(k0 + r) * D + c];
            sV[r * p.Dh + c] = vb[size_t(k0 + r) * D + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            for (int r = 0; r < lim; ++r) {
                float dp = 0.0f;
                for (int j = 0; j < 4; ++j) { int d = lane + j * 32; if (d < p.Dh) dp = fma(rq[j], float(sK[r * p.Dh + d]), dp); }
                float sc = simd_sum(dp);
                int ki = k0 + r;
                if (p.has_rpb)  sc += rpb[(size_t(h) * p.Sq + qi) * p.Sk + ki];
                if (p.has_mask) sc += mask[(size_t(win_id) * p.Sq + qi) * p.Sk + ki];
                float m_new = max(m_i, sc);
                float alpha = (m_i == -INFINITY) ? 0.0f : exp(max(m_i - m_new, -80.0f));
                float w = exp(max(sc - m_new, -80.0f));
                l_i = l_i * alpha + w; m_i = m_new;
                for (int j = 0; j < 4; ++j) { int d = lane + j * 32; if (d < p.Dh) acc[j] = fma(w, float(sV[r * p.Dh + d]), acc[j] * alpha); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid) {
        float inv = 1.0f / max(l_i, 1e-20f);
        device half* dst = Out + (size_t(bw) * p.Sq + qi) * D + h * p.Dh;
        for (int j = 0; j < 4; ++j) { int d = lane + j * 32; if (d < p.Dh) dst[d] = half(acc[j] * inv); }
    }
}

kernel void swin_patch_merge_f32(
    device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
    constant SwinMergeParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int Ho = (p.H + 1) >> 1, Wo = (p.W + 1) >> 1;
    int c = int(gid.x), row = int(gid.y);
    if (c >= p.C || row >= p.B * Ho * Wo) return;
    int b = row / (Ho * Wo), rem = row - b * (Ho * Wo);
    int oh = rem / Wo, ow = rem - oh * Wo;
    int y0 = 2 * oh, y1 = y0 + 1, x0 = 2 * ow, x1 = x0 + 1;
    device const float* sb = src + size_t(b) * p.H * p.W * p.C;
    device float* db = dst + size_t(row) * (4 * p.C);
    db[0 * p.C + c] = (y0 < p.H && x0 < p.W) ? sb[(size_t(y0) * p.W + x0) * p.C + c] : 0.0f;
    db[1 * p.C + c] = (y1 < p.H && x0 < p.W) ? sb[(size_t(y1) * p.W + x0) * p.C + c] : 0.0f;
    db[2 * p.C + c] = (y0 < p.H && x1 < p.W) ? sb[(size_t(y0) * p.W + x1) * p.C + c] : 0.0f;
    db[3 * p.C + c] = (y1 < p.H && x1 < p.W) ? sb[(size_t(y1) * p.W + x1) * p.C + c] : 0.0f;
}

kernel void swin_nchw_to_nhwc_f32(
    device const uchar* src_raw [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant SwinLayoutParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint hw = uint(p.H) * uint(p.W);
    if (p.C == 3) {
        const uint tot_px = uint(p.B) * hw;
        if (gid >= tot_px) return;
        const uint b = gid / hw;
        const uint px = gid - b * hw;
        const size_t base = size_t(b) * 3 * size_t(hw) + size_t(px);
        float r, g, bl;
        if (p.is_f16) {
            device const half* s = (device const half*)src_raw;
            r = float(s[base]);
            g = float(s[base + hw]);
            bl = float(s[base + 2 * hw]);
        } else {
            device const float* s = (device const float*)src_raw;
            r = s[base];
            g = s[base + hw];
            bl = s[base + 2 * hw];
        }
        const size_t o = size_t(gid) * 3;
        dst[o] = r;
        dst[o + 1] = g;
        dst[o + 2] = bl;
        return;
    }
    const uint C = uint(p.C);
    const uint chw = C * hw;
    const uint tot = uint(p.B) * chw;
    if (gid >= tot) return;
    const uint b = gid / chw;
    const uint rem = gid - b * chw;
    const uint c = rem / hw;
    const uint px = rem - c * hw;
    const float v = p.is_f16
        ? float(((device const half*)src_raw)[gid])
        : ((device const float*)src_raw)[gid];
    dst[(size_t(b) * size_t(hw) + size_t(px)) * size_t(C) + size_t(c)] = v;
}

kernel void swin_nhwc_f32_to_nchw(
    device const float* src [[buffer(0)]],
    device uchar* dst_raw [[buffer(1)]],
    constant SwinLayoutParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint hw = uint(p.H) * uint(p.W);
    const uint C = uint(p.C);
    const uint chw = C * hw;
    const uint tot = uint(p.B) * chw;
    if (gid >= tot) return;
    const uint b = gid / chw;
    const uint rem = gid - b * chw;
    const uint c = rem / hw;
    const uint px = rem - c * hw;
    const float v = src[(size_t(b) * size_t(hw) + size_t(px)) * size_t(C) + size_t(c)];
    if (p.is_f16) {
        ((device half*)dst_raw)[gid] = half(v);
    } else {
        ((device float*)dst_raw)[gid] = v;
    }
}

// SegFormer decode head up to its ReLU, for four channels per thread. The packer folds the projection of each stage into the fuse
// convolution, so what is left is a sum of four bilinear upsamplings. Grid: [C / 4, B * H * W].
inline float4 seg_bilinear(device const float* src, int h, int w, int C, int b, int oh, int ow, int H, int W, int c) {
    device const float* base = src + size_t(b) * h * w * C + c;
    if (h == H && w == W) return float4(*(device const packed_float4*)(base + (size_t(oh) * w + ow) * C));
    const float fy = (float(oh) + 0.5f) * (float(h) / float(H)) - 0.5f, fx = (float(ow) + 0.5f) * (float(w) / float(W)) - 0.5f;
    const int y0 = max(int(floor(fy)), 0), y1 = min(y0 + 1, h - 1), x0 = max(int(floor(fx)), 0), x1 = min(x0 + 1, w - 1);
    const float wy = clamp(fy - float(y0), 0.0f, 1.0f), wx = clamp(fx - float(x0), 0.0f, 1.0f);
    const float4 a = mix(float4(*(device const packed_float4*)(base + (size_t(y0) * w + x0) * C)),
                         float4(*(device const packed_float4*)(base + (size_t(y0) * w + x1) * C)), wx);
    const float4 d = mix(float4(*(device const packed_float4*)(base + (size_t(y1) * w + x0) * C)),
                         float4(*(device const packed_float4*)(base + (size_t(y1) * w + x1) * C)), wx);
    return mix(a, d, wy);
}

kernel void seg_fold_head_f16(
    device const float* f0 [[buffer(0)]], device const float* f1 [[buffer(1)]],
    device const float* f2 [[buffer(2)]], device const float* f3 [[buffer(3)]],
    device const float* scale [[buffer(4)]], device const float* bias [[buffer(5)]],
    device half* out [[buffer(6)]], constant SegFoldParams& p [[buffer(7)]], uint2 gid [[thread_position_in_grid]])
{
    const int c = int(gid.x) * 4, line = int(gid.y) / p.W, ow = int(gid.y) - line * p.W, b = line / p.H, oh = line - b * p.H;
    float4 v = seg_bilinear(f0, p.h[0], p.w[0], p.C, b, oh, ow, p.H, p.W, c) + seg_bilinear(f1, p.h[1], p.w[1], p.C, b, oh, ow, p.H, p.W, c)
             + seg_bilinear(f2, p.h[2], p.w[2], p.C, b, oh, ow, p.H, p.W, c) + seg_bilinear(f3, p.h[3], p.w[3], p.C, b, oh, ow, p.H, p.W, c);
    v = v * float4(*(device const packed_float4*)(scale + c)) + float4(*(device const packed_float4*)(bias + c));
    *(device packed_half4*)(out + size_t(gid.y) * p.C + c) = half4(max(v, 0.0f));
}
