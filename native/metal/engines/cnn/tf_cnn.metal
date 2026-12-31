// SPDX-License-Identifier: MIT
// tinyfused Bare-Metal General CNN Engine Extensions (tf_cnn.metal)
// Concatenated after tf_metal_cnn_core.metal by MetalBase::init().
// Provides:
//   - Fused simdgroup_half8x8 -> simdgroup_float8x8 GEMM (1x1 conv & linear) + bn_scale + bias + act + gamma + res
//   - Fused Implicit-GEMM 3x3 Conv2d (ZERO im2col buffer!) + bn_scale + bias + act + gamma + res
//   - 2-pass centered FP32 LayerNorm (1-read register cache, zero-barrier tpg=32 for C<=256)
//   - Post-GEMM FP32 bn_scale fusion and GPU-side NCHW <-> NHWC FP16/FP32 staging.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct CnnScaleBiasActParams {
    int M, C, C_src_stride, has_bn_scale, has_bias, has_gamma, has_res, act, res_before_act, write_f32, write_f16;
};

struct CnnLayoutParams {
    int B, C, H, W, is_f16;
};

struct CnnGemmParams {
    int M, N, K;
    int has_bn_scale, has_bias, has_gamma, has_res, act, res_before_act;
    int in_is_f16, res_is_f16, write_f32, write_f16;
};

struct CnnConv3x3Params {
    int B, H_in, W_in, C_in, H_out, W_out, C_out;
    int sh, sw, ph, pw;
    int has_bn_scale, has_bias, has_gamma, has_res, act, res_before_act;
    int in_is_f16, res_is_f16, write_f32, write_f16;
};

template <typename T>
kernel void cnn_scale_bias_act_res_f32_t(
    device const float* src [[buffer(0)]],
    device const float* bn_scale [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* gamma [[buffer(3)]],
    device const float* res [[buffer(4)]],
    device float* dst_f32 [[buffer(5)]],
    device half* dst_f16 [[buffer(6)]],
    constant CnnScaleBiasActParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x) * CnnLane<T>::N, m = int(gid.y);
    if (c >= p.C || m >= p.M) return;
    size_t idx = size_t(m) * p.C + c;
    T v = cnn_get<T>(src + size_t(m) * p.C_src_stride + c);
    if (p.has_bn_scale) v *= cnn_get<T>(bn_scale + c);
    if (p.has_bias) v += cnn_get<T>(bias + c);
    if (p.has_res && p.res_before_act) {
        v += cnn_get<T>(res + idx);
        v = cnn_act(v, p.act);
    } else {
        v = cnn_act(v, p.act);
        if (p.has_gamma) v *= cnn_get<T>(gamma + c);
        if (p.has_res) v += cnn_get<T>(res + idx);
    }
    cnn_put(v, dst_f32, dst_f16, idx, p.write_f32, p.write_f16);
}
CNN_ONE_AND_BY4(cnn_scale_bias_act_res_f32)

// Fast FP16->FP16 im2col for M4Gemm-backed 3x3 convolutions (2x less DRAM read than FP32 im2col).
template <int N>
kernel void cnn_im2col_wide_f16(
    device const half* src [[buffer(0)]],
    device half* col [[buffer(1)]],
    constant CnnIm2ColParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int per = p.C_in / (4 * N), kk = int(gid.x) / per, c = (int(gid.x) - kk * per) * 4 * N;
    const int kh = kk / p.Kw, kw = kk - kh * p.Kw;
    const int line = int(gid.y) / p.W_out, ow = int(gid.y) - line * p.W_out, b = line / p.H_out, oh = line - b * p.H_out;
    const int ih = oh * p.sh - p.ph + kh * p.dh, iw = ow * p.sw - p.pw + kw * p.dw;
    device half4* out = (device half4*)(col + (size_t(gid.y) * (p.Kh * p.Kw) + kk) * p.C_in + c);
    if (ih >= 0 && ih < p.H_in && iw >= 0 && iw < p.W_in) {
        device const half4* in = (device const half4*)(src + ((size_t(b) * p.H_in + ih) * p.W_in + iw) * p.C_in + c);
        _Pragma("unroll")
        for (int j = 0; j < N; ++j) out[j] = in[j];
    } else {
        _Pragma("unroll")
        for (int j = 0; j < N; ++j) out[j] = half4(0.0h);
    }
}
template [[host_name("cnn_im2col4_f16_to_f16")]] kernel decltype(cnn_im2col_wide_f16<1>) cnn_im2col_wide_f16<1>;
template [[host_name("cnn_im2col16_f16_to_f16")]] kernel decltype(cnn_im2col_wide_f16<4>) cnn_im2col_wide_f16<4>;

// Specialized 4-pixel-wide streaming 7x7 stride-1 pad-3 FP32 depthwise conv (ConvNeXt!).
// Streams 10 input pixels per row through a single float4 register (zero x[10] register pressure, 2.8x fewer DRAM reads!).
kernel void cnn_dwconv7x7_s1_f32_by4(
    device const float* src [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* dst_f32 [[buffer(3)]],
    device half* dst_f16 [[buffer(4)]],
    constant CnnDwConvParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int C4 = p.C >> 2;
    const int c4 = int(gid.x);
    const int w4 = (p.W_out + 3) >> 2;
    const int row_blk = int(gid.y);
    const int tot_rows = p.B * p.H_out * w4;
    if (c4 >= C4 || row_blk >= tot_rows) return;

    const int ow_blk = row_blk % w4;
    const int bh = row_blk / w4;
    const int bn = bh / p.H_out;
    const int oh = bh - bn * p.H_out;
    const int ow0 = ow_blk * 4;

    device const float4* s4 = (device const float4*)src;
    device const float4* w4p = (device const float4*)w;
    float4 bv = p.has_bias ? ((device const float4*)b)[c4] : float4(0.0f);
    float4 acc0 = bv, acc1 = bv, acc2 = bv, acc3 = bv;

    const size_t img_base = size_t(bn) * size_t(p.H_in) * size_t(p.W_in) * size_t(C4) + size_t(c4);
    for (int kh = 0; kh < 7; ++kh) {
        const int ih = oh - 3 + kh;
        if (ih < 0 || ih >= p.H_in) continue;
        const size_t line_base = img_base + size_t(ih) * size_t(p.W_in) * size_t(C4);
        const int w_row = kh * 7;
        float4 wv[7];
        _Pragma("unroll")
        for (int kw = 0; kw < 7; ++kw) {
            wv[kw] = w4p[size_t(w_row + kw) * size_t(C4) + size_t(c4)];
        }
        _Pragma("unroll")
        for (int j = 0; j < 10; ++j) {
            const int iw = ow0 - 3 + j;
            if (iw >= 0 && iw < p.W_in) {
                const float4 xv = s4[line_base + size_t(iw) * size_t(C4)];
                if (j <= 6)           acc0 = fma(xv, wv[j],     acc0);
                if (j >= 1 && j <= 7) acc1 = fma(xv, wv[j - 1], acc1);
                if (j >= 2 && j <= 8) acc2 = fma(xv, wv[j - 2], acc2);
                if (j >= 3)           acc3 = fma(xv, wv[j - 3], acc3);
            }
        }
    }
    if (p.act != 0) {
        acc0 = cnn_act(acc0, p.act);
        acc1 = cnn_act(acc1, p.act);
        acc2 = cnn_act(acc2, p.act);
        acc3 = cnn_act(acc3, p.act);
    }
    const size_t out_line = (size_t(bn) * size_t(p.H_out) + size_t(oh)) * size_t(p.W_out) * size_t(C4) + size_t(c4);
    device float4* d32 = (device float4*)dst_f32;
    device half4* d16 = (device half4*)dst_f16;
    float4 outs[4] = { acc0, acc1, acc2, acc3 };
    _Pragma("unroll")
    for (int j = 0; j < 4; ++j) {
        if (ow0 + j < p.W_out) {
            const size_t oidx = out_line + size_t(ow0 + j) * size_t(C4);
            if (p.write_f32) d32[oidx] = outs[j];
            if (p.write_f16) d16[oidx] = half4(outs[j]);
        }
    }
}

// 2-pass centered FP32 LayerNorm (eliminates E[x^2]-E[x]^2 cancellation + 1-read register cache).
// From here on a thread takes four channels, and C counts them in fours.

// The pixels at x in the three lines under a kernel, zero outside of the image.
inline void cnn_column(thread half4 (&v)[3], thread device const half4* (&from)[3], thread int (&step)[3], device const half4* zeros, int x, int W)
{
    const bool inside = x >= 0 && x < W;
    BLOCK_EACH(y, 3) v[y] = *(inside ? from[y] + x * step[y] : zeros);
}

// A depthwise convolution of FP16 images with a 3 x 3 kernel. A SIMD group makes a line of 128 channels, and the pixels under the kernel
// stay in registers while it moves on by one. `sums` gets the sum of every line, with which cnn_squeeze begins.
kernel void cnn_dwconv3x3_lines(
    device const half4* src [[buffer(0)]],
    device const float4* w [[buffer(1)]], // [9][C]
    device const float4* b [[buffer(2)]],
    device float4* dst_f32 [[buffer(3)]],
    device half4* dst_f16 [[buffer(4)]],
    constant CnnDwConvParams& p [[buffer(5)]],
    device const half4* zeros [[buffer(6)]],
    device float4* sums [[buffer(7)]],
    constant int& with_sums [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int C = p.C / 4, c = int(tg.x) * 32 + int(lane), line = int(tg.y), image = line / p.H_out, y0 = (line - image * p.H_out) * p.sh - p.ph;
    if (c >= C) return;
    device const half4* from[3];
    int step[3];
    float4 taps[3][3];
    BLOCK_EACH(y, 3) {
        const bool inside = y0 + y >= 0 && y0 + y < p.H_in;
        from[y] = inside ? src + size_t(image * p.H_in + y0 + y) * p.W_in * C + c : zeros;
        step[y] = inside ? C : 0;
        BLOCK_EACH(x, 3) taps[x][y] = w[(y * 3 + x) * C + c];
    }
    const float4 bias = p.has_bias ? b[c] : float4(0.0f);
    const size_t to = size_t(line) * p.W_out * C + c;
    const bool by_one = p.sw == 1;
    half4 v[3][3];
    if (by_one) BLOCK_EACH(x, 2) cnn_column(v[x + 1], from, step, zeros, x - p.pw, p.W_in);
    float4 sum = 0.0f;
    for (int i = 0; i < p.W_out; ++i) {
        const int x0 = i * p.sw - p.pw;
        if (by_one) BLOCK_EACH(y, 3) { v[0][y] = v[1][y]; v[1][y] = v[2][y]; }
        else BLOCK_EACH(x, 2) cnn_column(v[x], from, step, zeros, x0 + x, p.W_in);
        cnn_column(v[2], from, step, zeros, x0 + 2, p.W_in);
        float4 y = bias;
        BLOCK_EACH(x, 3) BLOCK_EACH(k, 3) y = fma(taps[x][k], float4(v[x][k]), y);
        y = cnn_act(y, p.act);
        sum += y;
        if (p.write_f32) dst_f32[to + size_t(i) * C] = y;
        if (p.write_f16) dst_f16[to + size_t(i) * C] = half4(y);
    }
    if (with_sums) sums[size_t(line) * C + c] = sum;
}

// Column c of the eight rows from `at` on, zero for rows that do not exist. A load takes far longer than what is done with its values, so
// eight are on their way together.
template <typename T>
inline void cnn_eight(thread float4 (&v)[8], device const T* rows, int at, int count, int C, int c)
{
    BLOCK_EACH(k, 8) v[k] = float4(rows[size_t(min(at + k, count - 1)) * C + c]);
    BLOCK_EACH(k, 8) v[k] = at + k < count ? v[k] : float4(0.0f);
}

// The sums of the lines of FP16 images, as cnn_dwconv3x3_lines leaves them.
kernel void cnn_line_sums(
    device const half4* src [[buffer(0)]],
    device float4* sums [[buffer(1)]],
    constant int2& size [[buffer(2)]], // W, C
    uint2 at [[thread_position_in_grid]])
{
    float4 sum = 0.0f, v[8];
    for (int x = 0; x < size.x; x += 8) {
        cnn_eight(v, src + size_t(at.y) * size.x * size.y, x, size.x, size.y, int(at.x));
        BLOCK_EACH(k, 8) sum += v[k];
    }
    sums[size_t(at.y) * size.y + at.x] = sum;
}

struct CnnSqueezeParams { int H, HW, C, mid, act, gate, has_b0, has_b1; };

// The gates of a squeeze-and-excitation, an image per threadgroup: the means of the channels, a layer from them to `mid` values and one
// back. A thread keeps its channels all the way: four, or eight where the threads are too few.
kernel void cnn_squeeze(
    device const float4* sums [[buffer(0)]], // [B][H][C]
    device const half4* w0 [[buffer(1)]],    // [mid][C]
    device const float* b0 [[buffer(2)]],
    device const half4* w1 [[buffer(3)]],    // [mid][C]
    device const float4* b1 [[buffer(4)]],
    device half4* gates [[buffer(5)]],       // [B][C]
    constant CnnSqueezeParams& p [[buffer(6)]],
    threadgroup float* hidden [[threadgroup(0)]], // [SIMD groups][mid]
    uint image [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const int C = p.C / 4, turns = int(threads) < C ? 2 : 1;
    int c[2];
    float4 mean[2], v[8];
    BLOCK_EACH(i, 2) {
        c[i] = min(int(t) + i * int(threads), C - 1);
        mean[i] = 0.0f;
        if (i >= turns) continue;
        for (int h = 0; h < p.H; h += 8) {
            cnn_eight(v, sums + size_t(image) * p.H * C, h, p.H, C, c[i]);
            BLOCK_EACH(k, 8) mean[i] += v[k];
        }
        mean[i] = int(t) + i * int(threads) < C ? mean[i] / float(p.HW) : float4(0.0f);
    }
    for (int j = 0; j < p.mid; j += 8) {
        float y[8] = {};
        BLOCK_EACH(i, 2) if (i < turns) {
            cnn_eight(v, w0, j, p.mid, C, c[i]);
            BLOCK_EACH(k, 8) y[k] += dot(v[k], mean[i]);
        }
        BLOCK_EACH(k, 8) {
            const float sum = simd_sum(y[k]);
            if (lane == 0 && j + k < p.mid) hidden[int(sg) * p.mid + j + k] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = int(t); j < p.mid; j += int(threads)) {
        float y = p.has_b0 ? b0[j] : 0.0f;
        for (int g = 0; g < int(threads / 32); ++g) y += hidden[g * p.mid + j];
        hidden[j] = cnn_act(y, p.act);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    BLOCK_EACH(i, 2) if (i < turns) {
        float4 y = p.has_b1 ? b1[c[i]] : float4(0.0f);
        for (int j = 0; j < p.mid; j += 8) {
            cnn_eight(v, w1, j, p.mid, C, c[i]);
            BLOCK_EACH(k, 8) y += v[k] * hidden[min(j + k, p.mid - 1)];
        }
        if (int(t) + i * int(threads) < C) gates[size_t(image) * C + c[i]] = half4(cnn_act(y, p.gate));
    }
}

struct CnnGateParams { int HW, C, write_f32, write_f16; };

// Images times their gates, where the next step cannot do that itself.
kernel void cnn_gate(
    device const half4* src [[buffer(0)]],
    device const half4* gates [[buffer(1)]],
    device float4* dst_f32 [[buffer(2)]],
    device half4* dst_f16 [[buffer(3)]],
    constant CnnGateParams& p [[buffer(4)]],
    uint2 at [[thread_position_in_grid]])
{
    const size_t i = size_t(at.y) * p.C + at.x;
    const float4 v = float4(src[i]) * float4(gates[size_t(int(at.y) / p.HW) * p.C + at.x]);
    if (p.write_f32) dst_f32[i] = v;
    if (p.write_f16) dst_f16[i] = half4(v);
}

kernel void cnn_layernorm_centered_f32(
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
            float mean = s_mean, s2 = 0.0f;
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

// Fused simdgroup_half8x8 -> simdgroup_float8x8 GEMM (1x1 Conv2d / Linear) with full CNN epilogue:
//   v = acc * bn_scale + bias -> act -> * gamma + res -> dst_f32 / dst_f16
// Supports BOTH FP16 and FP32 input A (eliminating f32_to_f16 passes!).
template <int BM, int BN>
kernel void cnn_gemm_epilogue_t(
    device const uchar* A_raw [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const float* bn_scale [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* gamma [[buffer(4)]],
    device const uchar* res_raw [[buffer(5)]],
    device float* dst_f32 [[buffer(6)]],
    device half* dst_f16 [[buffer(7)]],
    constant CnnGemmParams& p [[buffer(8)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int BK = 32, LD = 40;
    constexpr int TM = BM / 16, TN = BN / 16;
    constexpr int RA = BM / 32, RB = BN / 32;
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

    const int r_loc = int(tid >> 2);
    const int k_loc = int(tid & 3) * 8;
    const bool full_m = (row0 + BM <= p.M);
    const bool full_n = (col0 + BN <= p.N);
    const bool k_aligned = ((p.K & 7) == 0);
    device const half* A16 = (device const half*)A_raw;
    device const float* A32 = (device const float*)A_raw;

    half4 pa_reg[RA][2], pb_reg[RB][2];
    auto fetch_a = [&](int k0) {
        if (full_m && k0 + BK <= p.K && k_aligned) {
            if (p.in_is_f16) {
                _Pragma("unroll")
                for (int r = 0; r < RA; ++r) {
                    device const half4* pa = (device const half4*)(A16 + size_t(row0 + r * 32 + r_loc) * p.K + k0 + k_loc);
                    pa_reg[r][0] = pa[0]; pa_reg[r][1] = pa[1];
                }
            } else {
                _Pragma("unroll")
                for (int r = 0; r < RA; ++r) {
                    device const float4* pa = (device const float4*)(A32 + size_t(row0 + r * 32 + r_loc) * p.K + k0 + k_loc);
                    pa_reg[r][0] = half4(pa[0]); pa_reg[r][1] = half4(pa[1]);
                }
            }
        } else {
            for (int r = 0; r < RA; ++r) {
                int gr = row0 + r * 32 + r_loc;
                half tmp[8] = {0,0,0,0,0,0,0,0};
                if (gr < p.M) {
                    if (p.in_is_f16) {
                        device const half* pa = A16 + size_t(gr) * p.K + k0 + k_loc;
                        for (int t = 0; t < 8; ++t) if (k0 + k_loc + t < p.K) tmp[t] = pa[t];
                    } else {
                        device const float* pa = A32 + size_t(gr) * p.K + k0 + k_loc;
                        for (int t = 0; t < 8; ++t) if (k0 + k_loc + t < p.K) tmp[t] = half(pa[t]);
                    }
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

    threadgroup float* sOut = (threadgroup float*)sB + int(sg) * 256;
    const int lane = int(tid & 31);
    const int lr = lane >> 2, lc0 = (lane & 3) * 8;
    const int gc_base = col0 + sn + lc0;
    const bool vec_ok = (gc_base + 8 <= p.N) && ((p.N & 3) == 0);
    float4 sc0 = float4(1.0f), sc1 = float4(1.0f);
    float4 bv0 = float4(0.0f), bv1 = float4(0.0f);
    float4 gv0 = float4(1.0f), gv1 = float4(1.0f);
    if (vec_ok) {
        if (p.has_bn_scale) { sc0 = *(device const float4*)(bn_scale + gc_base); sc1 = *(device const float4*)(bn_scale + gc_base + 4); }
        if (p.has_bias)     { bv0 = *(device const float4*)(bias + gc_base);     bv1 = *(device const float4*)(bias + gc_base + 4); }
        if (p.has_gamma)    { gv0 = *(device const float4*)(gamma + gc_base);    gv1 = *(device const float4*)(gamma + gc_base + 4); }
    }
    device const float* res32 = (device const float*)res_raw;
    device const half* res16 = (device const half*)res_raw;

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
                if (p.has_bn_scale) { v0 *= sc0; v1 *= sc1; }
                if (p.has_bias)     { v0 += bv0; v1 += bv1; }
                if (p.has_res && p.res_before_act) {
                    v0 += p.res_is_f16 ? float4(*(device const half4*)(res16 + row_off))     : *(device const float4*)(res32 + row_off);
                    v1 += p.res_is_f16 ? float4(*(device const half4*)(res16 + row_off + 4)) : *(device const float4*)(res32 + row_off + 4);
                    v0 = cnn_act(v0, p.act);
                    v1 = cnn_act(v1, p.act);
                } else {
                    v0 = cnn_act(v0, p.act);
                    v1 = cnn_act(v1, p.act);
                    if (p.has_gamma) { v0 *= gv0; v1 *= gv1; }
                    if (p.has_res) {
                        v0 += p.res_is_f16 ? float4(*(device const half4*)(res16 + row_off))     : *(device const float4*)(res32 + row_off);
                        v1 += p.res_is_f16 ? float4(*(device const half4*)(res16 + row_off + 4)) : *(device const float4*)(res32 + row_off + 4);
                    }
                }
                if (p.write_f32) { *(device float4*)(dst_f32 + row_off) = v0; *(device float4*)(dst_f32 + row_off + 4) = v1; }
                if (p.write_f16) { *(device half4*)(dst_f16 + row_off) = half4(v0); *(device half4*)(dst_f16 + row_off + 4) = half4(v1); }
            } else {
                for (int t = 0; t < 8; ++t) {
                    int gc = gc_base + t;
                    if (gc < p.N) {
                        float v = sOut[lr * 32 + lc0 + t];
                        if (p.has_bn_scale) v *= bn_scale[gc];
                        if (p.has_bias) v += bias[gc];
                        if (p.has_res && p.res_before_act) {
                            v += p.res_is_f16 ? float(res16[row_off + t]) : res32[row_off + t];
                            v = cnn_act(v, p.act);
                        } else {
                            v = cnn_act(v, p.act);
                            if (p.has_gamma) v *= gamma[gc];
                            if (p.has_res) v += p.res_is_f16 ? float(res16[row_off + t]) : res32[row_off + t];
                        }
                        if (p.write_f32) dst_f32[row_off + t] = v;
                        if (p.write_f16) dst_f16[row_off + t] = half(v);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
template [[host_name("cnn_gemm_64x64_f16")]] kernel decltype(cnn_gemm_epilogue_t<64, 64>) cnn_gemm_epilogue_t<64, 64>;
template [[host_name("cnn_gemm_32x64_f16")]] kernel decltype(cnn_gemm_epilogue_t<32, 64>) cnn_gemm_epilogue_t<32, 64>;

// Fused Implicit-GEMM 3x3 Conv2d (dilation=1, (C_in & 7) == 0): ZERO im2col buffer, ZERO b_tmp!
template <int BM, int BN>
kernel void cnn_conv3x3_implicit_t(
    device const uchar* src_raw [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const float* bn_scale [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* gamma [[buffer(4)]],
    device const uchar* res_raw [[buffer(5)]],
    device float* dst_f32 [[buffer(6)]],
    device half* dst_f16 [[buffer(7)]],
    constant CnnConv3x3Params& p [[buffer(8)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int BK = 32, LD = 40;
    constexpr int TM = BM / 16, TN = BN / 16;
    constexpr int RA = BM / 32, RB = BN / 32;
    const int M = p.B * p.H_out * p.W_out;
    const int K = 9 * p.C_in;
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

    const int r_loc = int(tid >> 2);
    const int k_loc = int(tid & 3) * 8;
    const int hw_out = p.H_out * p.W_out;
    int rb_b[RA], rb_oh[RA], rb_ow[RA];
    _Pragma("unroll")
    for (int r = 0; r < RA; ++r) {
        int gr = row0 + r * 32 + r_loc;
        if (gr < M) {
            int bn = gr / hw_out, rem = gr - bn * hw_out;
            rb_b[r] = bn;
            rb_oh[r] = rem / p.W_out;
            rb_ow[r] = rem - rb_oh[r] * p.W_out;
        } else {
            rb_b[r] = -1; rb_oh[r] = 0; rb_ow[r] = 0;
        }
    }
    const bool full_n = (col0 + BN <= p.C_out);
    device const half* S16 = (device const half*)src_raw;
    device const float* S32 = (device const float*)src_raw;

    for (int kk_idx = 0; kk_idx < 9; ++kk_idx) {
        const int kh = kk_idx / 3, kw = kk_idx - kh * 3;
        const int w_koff = kk_idx * p.C_in;
        for (int c0 = 0; c0 < p.C_in; c0 += BK) {
            const int ci = c0 + k_loc;
            const bool c_ok = (ci + 8 <= p.C_in);
            _Pragma("unroll")
            for (int r = 0; r < RA; ++r) {
                int rr = r * 32 + r_loc;
                threadgroup half4* da = (threadgroup half4*)(sA + rr * LD + k_loc);
                int bn = rb_b[r];
                int ih = rb_oh[r] * p.sh - p.ph + kh;
                int iw = rb_ow[r] * p.sw - p.pw + kw;
                if (bn >= 0 && c_ok && ih >= 0 && ih < p.H_in && iw >= 0 && iw < p.W_in) {
                    size_t off = ((size_t(bn) * p.H_in + ih) * p.W_in + iw) * p.C_in + ci;
                    if (p.in_is_f16) {
                        device const half4* sp = (device const half4*)(S16 + off);
                        da[0] = sp[0]; da[1] = sp[1];
                    } else {
                        device const float4* sp = (device const float4*)(S32 + off);
                        da[0] = half4(sp[0]); da[1] = half4(sp[1]);
                    }
                } else {
                    da[0] = half4(0.0h); da[1] = half4(0.0h);
                }
            }
            if (full_n && c_ok) {
                _Pragma("unroll")
                for (int r = 0; r < RB; ++r) {
                    int rr = r * 32 + r_loc;
                    device const half4* pb = (device const half4*)(W + size_t(col0 + rr) * K + w_koff + ci);
                    threadgroup half4* db = (threadgroup half4*)(sB + rr * LD + k_loc);
                    db[0] = pb[0]; db[1] = pb[1];
                }
            } else {
                _Pragma("unroll")
                for (int r = 0; r < RB; ++r) {
                    int rr = r * 32 + r_loc;
                    int gc = col0 + rr;
                    threadgroup half4* db = (threadgroup half4*)(sB + rr * LD + k_loc);
                    if (gc < p.C_out && c_ok) {
                        device const half4* pb = (device const half4*)(W + size_t(gc) * K + w_koff + ci);
                        db[0] = pb[0]; db[1] = pb[1];
                    } else {
                        db[0] = half4(0.0h); db[1] = half4(0.0h);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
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
    }

    threadgroup float* sOut = (threadgroup float*)sB + int(sg) * 256;
    const int lane = int(tid & 31);
    const int lr = lane >> 2, lc0 = (lane & 3) * 8;
    const int gc_base = col0 + sn + lc0;
    const bool vec_ok = (gc_base + 8 <= p.C_out) && ((p.C_out & 3) == 0);
    float4 sc0 = float4(1.0f), sc1 = float4(1.0f);
    float4 bv0 = float4(0.0f), bv1 = float4(0.0f);
    if (vec_ok) {
        if (p.has_bn_scale) { sc0 = *(device const float4*)(bn_scale + gc_base); sc1 = *(device const float4*)(bn_scale + gc_base + 4); }
        if (p.has_bias)     { bv0 = *(device const float4*)(bias + gc_base);     bv1 = *(device const float4*)(bias + gc_base + 4); }
    }
    device const float* res32 = (device const float*)res_raw;
    device const half* res16 = (device const half*)res_raw;

    _Pragma("unroll")
    for (int i = 0; i < TM; ++i) {
        _Pragma("unroll")
        for (int j = 0; j < TN; ++j) simdgroup_store(acc[i][j], sOut + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int gr = row0 + sm + i * 8 + lr;
        if (gr < M) {
            size_t row_off = size_t(gr) * p.C_out + gc_base;
            if (vec_ok) {
                float4 v0 = *(threadgroup const float4*)(sOut + lr * 32 + lc0);
                float4 v1 = *(threadgroup const float4*)(sOut + lr * 32 + lc0 + 4);
                if (p.has_bn_scale) { v0 *= sc0; v1 *= sc1; }
                if (p.has_bias)     { v0 += bv0; v1 += bv1; }
                if (p.has_res && p.res_before_act) {
                    v0 += p.res_is_f16 ? float4(*(device const half4*)(res16 + row_off))     : *(device const float4*)(res32 + row_off);
                    v1 += p.res_is_f16 ? float4(*(device const half4*)(res16 + row_off + 4)) : *(device const float4*)(res32 + row_off + 4);
                    v0 = cnn_act(v0, p.act);
                    v1 = cnn_act(v1, p.act);
                } else {
                    v0 = cnn_act(v0, p.act);
                    v1 = cnn_act(v1, p.act);
                    if (p.has_res) {
                        v0 += p.res_is_f16 ? float4(*(device const half4*)(res16 + row_off))     : *(device const float4*)(res32 + row_off);
                        v1 += p.res_is_f16 ? float4(*(device const half4*)(res16 + row_off + 4)) : *(device const float4*)(res32 + row_off + 4);
                    }
                }
                if (p.write_f32) { *(device float4*)(dst_f32 + row_off) = v0; *(device float4*)(dst_f32 + row_off + 4) = v1; }
                if (p.write_f16) { *(device half4*)(dst_f16 + row_off) = half4(v0); *(device half4*)(dst_f16 + row_off + 4) = half4(v1); }
            } else {
                for (int t = 0; t < 8; ++t) {
                    int gc = gc_base + t;
                    if (gc < p.C_out) {
                        float v = sOut[lr * 32 + lc0 + t];
                        if (p.has_bn_scale) v *= bn_scale[gc];
                        if (p.has_bias) v += bias[gc];
                        if (p.has_res && p.res_before_act) {
                            v += p.res_is_f16 ? float(res16[row_off + t]) : res32[row_off + t];
                            v = cnn_act(v, p.act);
                        } else {
                            v = cnn_act(v, p.act);
                            if (p.has_res) v += p.res_is_f16 ? float(res16[row_off + t]) : res32[row_off + t];
                        }
                        if (p.write_f32) dst_f32[row_off + t] = v;
                        if (p.write_f16) dst_f16[row_off + t] = half(v);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
template [[host_name("cnn_conv3x3_64x64_f16")]] kernel decltype(cnn_conv3x3_implicit_t<64, 64>) cnn_conv3x3_implicit_t<64, 64>;
template [[host_name("cnn_conv3x3_32x64_f16")]] kernel decltype(cnn_conv3x3_implicit_t<32, 64>) cnn_conv3x3_implicit_t<32, 64>;

kernel void cnn_nchw_to_nhwc_f32(
    device const uchar* src_raw [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant CnnLayoutParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint hw = uint(p.H) * uint(p.W);
    if (p.C == 3) {
        // Fast coalesced RGB path: 1 thread per pixel, 32-bit index math (12x-38x faster than 64-bit scalar div!).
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

kernel void cnn_nhwc_f32_to_nchw(
    device const float* src [[buffer(0)]],
    device uchar* dst_raw [[buffer(1)]],
    constant CnnLayoutParams& p [[buffer(2)]],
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

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

constant int  CNN_M4_ACT       [[function_constant(0)]]; // as in cnn_act
constant bool CNN_M4_BN        [[function_constant(1)]];
constant bool CNN_M4_DOWN      [[function_constant(2)]]; // the tiles of all rows for the same outputs first
constant bool CNN_M4_GAMMA     [[function_constant(3)]];
constant bool CNN_M4_RES       [[function_constant(4)]];
constant bool CNN_M4_RES_FIRST [[function_constant(5)]]; // the residual is added before the activation
constant bool CNN_M4_F32       [[function_constant(6)]]; // written in FP32, for residuals and for kernels that read FP32
constant bool CNN_M4_F16       [[function_constant(7)]]; // written in FP16, for the convolutions that read it
constant bool CNN_M4_GATED     [[function_constant(8)]]; // the channels of every image are first multiplied by its gates
constant bool CNN_M4_PAIR_RES  [[function_constant(9)]]; // the residual is a slot of pairs, see cnn_rest
constant bool CNN_M4_PAIRS     [[function_constant(10)]]; // what the FP16 output leaves out is written behind it

struct CnnConvParams {
    CnnGemmParams g; // M = B * H_out * W_out, K = kh * kw * C_in, or kh times a line for cnn_m4_conv_lines
    int H_in, W_in, C_in, H_out, W_out, kh, kw, sh, sw, ph, pw;
};

template <typename F>
inline F cnn_m4_act(F v)
{
    return CNN_M4_ACT == 2 ? v / (1.0f + exp(clamp(-v, F(-80.0f), F(80.0f)))) : cnn_act(v, CNN_M4_ACT);
}

// A slot of pairs holds values as halves, which convolutions read, and behind all of them a byte for each: what the half leaves out,
// in parts of 1/256 of its last bit. That is off by less than 2^-18 of the value and takes half the memory of FP16 beside FP32.
template <typename F> struct CnnByte;
template <> struct CnnByte<float> { typedef char T; };
template <> struct CnnByte<float2> { typedef char2 T; };
inline uint cnn_exponent(half h) { return max(uint(as_type<ushort>(h)) >> 10 & 31u, 1u); }
inline uint2 cnn_exponent(half2 h) { return max(uint2(as_type<ushort2>(h)) >> 10 & 31u, 1u); }
inline float cnn_power(uint e) { return as_type<float>(e << 23); } // 2 ^ (e - 127)
inline float2 cnn_power(uint2 e) { return as_type<float2>(e << 23); }

template <typename F, typename H>
inline typename CnnByte<F>::T cnn_rest(F v, H h)
{
    return typename CnnByte<F>::T(clamp(rint((v - F(h)) * cnn_power(160u - cnn_exponent(h))), F(-128.0f), F(127.0f)));
}

template <typename F, typename H>
inline F cnn_residual(device const float* res, size_t at, constant CnnGemmParams& p)
{
    if (!CNN_M4_PAIR_RES) return *(device const F*)(res + at);
    device const half* halves = (device const half*)res;
    const H h = *(device const H*)(halves + at);
    return F(h) + F(*(device const typename CnnByte<F>::T*)((device const char*)(halves + size_t(p.M) * p.N) + at)) * cnn_power(cnn_exponent(h) + 94u);
}

// The outputs from n on of row m, one (float, half) or two (float2, half2).
template <typename F, typename H>
inline void cnn_m4_apply_epilogue(
    F v, int m, int n,
    device const float* bn_scale,
    device const float* bias,
    device const float* gamma,
    device const float* res,
    device float* dst_f32,
    device half* dst_f16,
    constant CnnGemmParams& p)
{
    const size_t at = size_t(m) * size_t(p.N) + size_t(n);
    if (CNN_M4_BN)  v *= *(device const F*)(bn_scale + n);
    if (p.has_bias) v += *(device const F*)(bias + n);
    if (CNN_M4_RES && CNN_M4_RES_FIRST) {
        v = cnn_m4_act(v + cnn_residual<F, H>(res, at, p));
    } else {
        v = cnn_m4_act(v);
        if (CNN_M4_GAMMA) v *= *(device const F*)(gamma + n);
        if (CNN_M4_RES)   v += cnn_residual<F, H>(res, at, p);
    }
    if (CNN_M4_F32) *(device F*)(dst_f32 + at) = v;
    if (CNN_M4_F16) *(device H*)(dst_f16 + at) = H(v);
    if (CNN_M4_PAIRS) *(device typename CnnByte<F>::T*)((device char*)(dst_f16 + size_t(p.M) * p.N) + at) = cnn_rest(v, H(v));
}

// Ends the sums of a tile of blocks. N is even.
template <int P, int RM, int RN>
inline void cnn_m4_end_blocks(
    thread float2 (&sum)[RM][RN], int m0, int n0, uint lane, uint sg,
    device const float* bn_scale, device const float* bias, device const float* gamma, device const float* res,
    device float* dst_f32, device half* dst_f16, constant CnnGemmParams& p)
{
    BLOCK_EACH(r, RM) {
        const int m = m0 + r * 8 + block_row(lane);
        if ((P > 1 && r % P != int(sg)) || m >= p.M) continue;
        BLOCK_EACH(b, RN) {
            const int n = n0 + b * 8 + block_col(lane);
            if (n < p.N) cnn_m4_apply_epilogue<float2, half2>(sum[r][b], m, n, bn_scale, bias, gamma, res, dst_f32, dst_f16, p);
        }
    }
}

template <int RM>
struct CnnGated {
    device const half* gates[RM];
    half2 operator()(half2 v, int r, int k) const thread { return v * *(device const half2*)(gates[r] + k); }
};

// The product in registers (tf_metal_blocks.metal) with the epilogue.
template <int RM, int RN, int U, int P>
kernel void cnn_m4_blocks(
    device const half* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const float* bn_scale [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* gamma [[buffer(4)]],
    device const float* res [[buffer(5)]],
    device float* dst_f32 [[buffer(6)]],
    device half* dst_f16 [[buffer(7)]],
    constant CnnGemmParams& p [[buffer(8)]],
    device const half* gates [[buffer(9), function_constant(CNN_M4_GATED)]], // [B][K]
    constant int& pixels [[buffer(10), function_constant(CNN_M4_GATED)]],    // of an image
    threadgroup float2* part [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const int m0 = int(CNN_M4_DOWN ? tg.x : tg.y) * RM * 8, n0 = int(CNN_M4_DOWN ? tg.y : tg.x) * RN * 8;
    float2 sum[RM][RN];
    if (CNN_M4_GATED) {
        CnnGated<RM> gated;
        BLOCK_EACH(r, RM) gated.gates[r] = gates + size_t(min(m0 + r * 8 + block_row(lane), p.M - 1) / pixels) * p.K + block_col(lane);
        block_sums<RM, RN, U, P>(sum, X, W, p.M, p.N, p.K, m0, n0, false, part, lane, sg, gated);
    } else {
        block_sums<RM, RN, U, P>(sum, X, W, p.M, p.N, p.K, m0, n0, false, part, lane, sg);
    }
    cnn_m4_end_blocks<P>(sum, m0, n0, lane, sg, bn_scale, bias, gamma, res, dst_f32, dst_f16, p);
}
#define CNN_BLOCKS(RM, RN, U, P) template [[host_name("cnn_m4_blocks_" #RM "x" #RN "x" #U "_" #P)]] kernel decltype(cnn_m4_blocks<RM, RN, U, P>) cnn_m4_blocks<RM, RN, U, P>;
CNN_BLOCKS(2, 2, 4, 1) CNN_BLOCKS(2, 2, 4, 4) CNN_BLOCKS(3, 2, 4, 1) CNN_BLOCKS(2, 3, 4, 1) CNN_BLOCKS(4, 2, 2, 1) CNN_BLOCKS(4, 2, 2, 4) CNN_BLOCKS(4, 2, 4, 1)

// The first pixel under the kernel for a row of X, and its image.
struct CnnUnder { int image, y, x; };
inline CnnUnder cnn_under(int m, constant CnnConvParams& c)
{
    const int line = m / c.W_out, image = line / c.H_out;
    return { image, (line - image * c.H_out) * c.sh - c.ph, (m - line * c.W_out) * c.sw - c.pw };
}

// A convolution as the same product, whose rows of X are never written out: the channels of a row are those of the pixels under the
// kernel, one pixel after the other. A pixel outside of the image reads `zeros`. C_in is a multiple of 8 * U.
template <int RM, int RN, int U, int P>
kernel void cnn_m4_conv(
    device const half* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const float* bn_scale [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* gamma [[buffer(4)]],
    device const float* res [[buffer(5)]],
    device float* dst_f32 [[buffer(6)]],
    device half* dst_f16 [[buffer(7)]],
    constant CnnConvParams& c [[buffer(8)]],
    device const half* zeros [[buffer(9)]],
    threadgroup float2* part [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constant CnnGemmParams& p = c.g;
    const int m0 = int(CNN_M4_DOWN ? tg.x : tg.y) * RM * 8, n0 = int(CNN_M4_DOWN ? tg.y : tg.x) * RN * 8;
    const int col = block_col(lane);
    simdgroup_matrix<float, 8, 8> y[RM][RN];
    device const half *x[RM], *w[RN], *next[RN], *image[RM];
    CnnUnder at[RM];
    BLOCK_EACH(r, RM) {
        at[r] = cnn_under(min(m0 + r * 8 + block_row(lane), p.M - 1), c);
        image[r] = X + size_t(at[r].image) * c.H_in * c.W_in * c.C_in + col;
        BLOCK_EACH(n, RN) block_pair(y[r][n]) = float2(0.0f);
    }
    block_weights(w, next, W, p.N, p.K, n0, false, lane);
    const int2 share = block_share(p.K, 8 * U, P, sg);
    for (int k = share.x; k < share.y;) {
        const int pixel = k / c.C_in, ky = pixel / c.kw, kx = pixel - ky * c.kw, first = pixel * c.C_in, end = min(first + c.C_in, share.y);
        BLOCK_EACH(r, RM) {
            const int iy = at[r].y + ky, ix = at[r].x + kx;
            const bool inside = iy >= 0 && iy < c.H_in && ix >= 0 && ix < c.W_in;
            x[r] = (inside ? image[r] + (iy * c.W_in + ix) * c.C_in : zeros + col) - first;
        }
        block_rows<U>(y, x, w, next, k, end, (p.M - m0 + 7) >> 3);
        k = end;
    }
    float2 sum[RM][RN];
    block_total<P>(sum, y, part, lane, sg);
    cnn_m4_end_blocks<P>(sum, m0, n0, lane, sg, bn_scale, bias, gamma, res, dst_f32, dst_f16, p);
}
#define CNN_CONV(RM, RN, U, P) template [[host_name("cnn_m4_conv_" #RM "x" #RN "x" #U "_" #P)]] kernel decltype(cnn_m4_conv<RM, RN, U, P>) cnn_m4_conv<RM, RN, U, P>;
CNN_CONV(2, 2, 4, 4) CNN_CONV(3, 2, 4, 1) CNN_CONV(2, 3, 4, 1) CNN_CONV(4, 2, 2, 1) CNN_CONV(4, 2, 2, 4) CNN_CONV(3, 3, 2, 1) CNN_CONV(3, 3, 1, 1) CNN_CONV(4, 2, 1, 1)

// The sums of a tile of cnn_m4_conv_lines. All: everything that it reads lies in the images.
template <bool All, int RM, int RN, int U>
inline void cnn_add_lines(thread simdgroup_matrix<float, 8, 8> (&y)[RM][RN], device const float* X, thread device const half* (&w)[RN],
                          thread device const half* (&next)[RN], thread const CnnUnder (&at)[RM], int col, constant CnnConvParams& c)
{
    const int wide = c.W_in * c.C_in, under = c.kw * c.C_in;
    for (int ky = 0; ky < c.kh; ++ky) {
        simdgroup_matrix<half, 8, 8> a[U][RM], b[U][RN];
        BLOCK_EACH(r, RM) {
            const int iy = at[r].y + ky;
            const bool inside = All || (iy >= 0 && iy < c.H_in);
            device const float* line = X + (size_t(at[r].image) * c.H_in + (All ? iy : clamp(iy, 0, c.H_in - 1))) * wide;
            BLOCK_EACH(u, U) {
                const int2 k = u * 8 + col + int2(0, 1), i = at[r].x * c.C_in + k, near = clamp(i, 0, wide - 1);
                const float2 v = All ? float2(*(device const packed_float2*)(line + i.x)) : float2(line[near.x], line[near.y]);
                block_pair(a[u][r]) = select(half2(0.0h), half2(v), k < under && (All || (inside && i >= 0 && i < wide)));
            }
        }
        BLOCK_EACH(u, U) BLOCK_EACH(n, RN) block_pair(b[u][n]) = half2(w[n][(ky * U + u) * 8], next[n][(ky * U + u) * 8]);
        BLOCK_EACH(u, U) BLOCK_EACH(r, RM) BLOCK_EACH(n, RN) simdgroup_multiply_accumulate(y[r][n], a[u][r], b[u][n], y[r][n]);
    }
}

// The first convolution of a network, of FP32 pixels with a few channels. The values under a line of the kernel are neighbours in the
// image. W holds each line of the kernel filled up with zeros to 8 * U values.
template <int RM, int RN, int U>
kernel void cnn_m4_conv_lines(
    device const float* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const float* bn_scale [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* gamma [[buffer(4)]],
    device const float* res [[buffer(5)]],
    device float* dst_f32 [[buffer(6)]],
    device half* dst_f16 [[buffer(7)]],
    constant CnnConvParams& c [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    constant CnnGemmParams& p = c.g;
    const int m0 = int(CNN_M4_DOWN ? tg.x : tg.y) * RM * 8, n0 = int(CNN_M4_DOWN ? tg.y : tg.x) * RN * 8;
    simdgroup_matrix<float, 8, 8> y[RM][RN];
    device const half *w[RN], *next[RN];
    CnnUnder at[RM];
    bool all = true;
    BLOCK_EACH(r, RM) {
        at[r] = cnn_under(min(m0 + r * 8 + block_row(lane), p.M - 1), c);
        all = all && at[r].y >= 0 && at[r].y + c.kh <= c.H_in && at[r].x >= 0 && at[r].x * c.C_in + U * 8 <= c.W_in * c.C_in;
        BLOCK_EACH(n, RN) block_pair(y[r][n]) = float2(0.0f);
    }
    block_weights(w, next, W, p.N, p.K, n0, false, lane);
    if (simd_all(all)) cnn_add_lines<true, RM, RN, U>(y, X, w, next, at, block_col(lane), c);
    else cnn_add_lines<false, RM, RN, U>(y, X, w, next, at, block_col(lane), c);
    float2 sum[RM][RN];
    block_total<1>(sum, y, (threadgroup float2*)nullptr, lane, 0);
    cnn_m4_end_blocks<1>(sum, m0, n0, lane, 0, bn_scale, bias, gamma, res, dst_f32, dst_f16, p);
}
#define CNN_LINES(RM, RN, U) template [[host_name("cnn_m4_lines_" #RM "x" #RN "x" #U "_1")]] kernel decltype(cnn_m4_conv_lines<RM, RN, U>) cnn_m4_conv_lines<RM, RN, U>;
CNN_LINES(2, 4, 2) CNN_LINES(2, 4, 3)

// Single-pass Metal 4 matmul2d with compile-time specialized CNN epilogue (zero register bloat, zero b_tmp!).
template <int TM, int TN, int NSG>
kernel void cnn_m4_gemm_t(
    device const half* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const float* bn_scale [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* gamma [[buffer(4)]],
    device const float* res [[buffer(5)]],
    device float* dst_f32 [[buffer(6)]],
    device half* dst_f16 [[buffer(7)]],
    constant CnnGemmParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    const int m0 = int(tg.y) * TM;
    const int n0 = int(tg.x) * TN;
    if (m0 >= p.M || n0 >= p.N) return;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half*)X, dextents<int32_t, 2>(p.K, p.M));
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half*)W, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, acc);

    const bool inside = (m0 + TM <= p.M) && (n0 + TN <= p.N);
    _Pragma("unroll")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + idx[0];
        const int m = m0 + idx[1];
        if (!inside && (n >= p.N || m >= p.M)) continue;
        cnn_m4_apply_epilogue<float, half>(acc[i], m, n, bn_scale, bias, gamma, res, dst_f32, dst_f16, p);
    }
}

template [[host_name("cnn_m4_gemm_16x16_1")]] kernel decltype(cnn_m4_gemm_t<16, 16, 1>) cnn_m4_gemm_t<16, 16, 1>;
template [[host_name("cnn_m4_gemm_32x16_1")]] kernel decltype(cnn_m4_gemm_t<32, 16, 1>) cnn_m4_gemm_t<32, 16, 1>;
template [[host_name("cnn_m4_gemm_32x32_4")]] kernel decltype(cnn_m4_gemm_t<32, 32, 4>) cnn_m4_gemm_t<32, 32, 4>;
template [[host_name("cnn_m4_gemm_64x16_2")]] kernel decltype(cnn_m4_gemm_t<64, 16, 2>) cnn_m4_gemm_t<64, 16, 2>;
template [[host_name("cnn_m4_gemm_64x32_4")]] kernel decltype(cnn_m4_gemm_t<64, 32, 4>) cnn_m4_gemm_t<64, 32, 4>;

// Split-K (SK=4) Metal 4 matmul2d for few-row, large-K shapes (Stage 3/4: M=49, M=196) to saturate all GPU cores!
template <int TM, int TN, int NSG, int SK>
kernel void cnn_m4_gemm_splitk_t(
    device const half* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device float* part [[buffer(2)]],
    constant CnnGemmParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    const int m0 = int(tg.y) * TM;
    const int n0 = int(tg.x) * TN;
    const int sk = int(tg.z);
    if (m0 >= p.M || n0 >= p.N) return;

    const int kChunk = ((p.K + 16 * SK - 1) / (16 * SK)) * 16;
    const int k0 = sk * kChunk;
    const int kLen = min(kChunk, p.K - k0);
    if (kLen <= 0) return;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half*)X + k0, dextents<int32_t, 2>(kLen, p.M), array<int32_t, 2>{1, p.K});
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half*)W + k0, dextents<int32_t, 2>(kLen, p.N), array<int32_t, 2>{1, p.K});
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, acc);

    const size_t plane = size_t(p.M) * size_t(p.N);
    device float* out = part + size_t(sk) * plane;
    const bool inside = (m0 + TM <= p.M) && (n0 + TN <= p.N);
    _Pragma("unroll")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        const int n = n0 + idx[0];
        const int m = m0 + idx[1];
        if (inside || (n < p.N && m < p.M)) {
            out[size_t(m) * size_t(p.N) + size_t(n)] = acc[i];
        }
    }
}

template [[host_name("cnn_m4_gemm_splitk4_16x16_1")]] kernel decltype(cnn_m4_gemm_splitk_t<16, 16, 1, 4>) cnn_m4_gemm_splitk_t<16, 16, 1, 4>;

// Fused Split-K (SK=4) reduction + compile-time specialized CNN epilogue (zero extra pass!).
kernel void cnn_m4_splitk4_reduce(
    device const float* part [[buffer(0)]],
    device const float* bn_scale [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* gamma [[buffer(3)]],
    device const float* res [[buffer(4)]],
    device float* dst_f32 [[buffer(5)]],
    device half* dst_f16 [[buffer(6)]],
    constant CnnGemmParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int n = int(gid.x), m = int(gid.y);
    if (n >= p.N || m >= p.M) return;
    const size_t plane = size_t(p.M) * size_t(p.N);
    const size_t oidx = size_t(m) * size_t(p.N) + size_t(n);
    const int kChunk = ((p.K + 63) / 64) * 16;
    float y = 0.0f;
    _Pragma("unroll")
    for (int sk = 0; sk < 4; ++sk) {
        if (sk * kChunk < p.K) y += part[size_t(sk) * plane + oidx];
    }
    cnn_m4_apply_epilogue<float, half>(y, m, n, bn_scale, bias, gamma, res, dst_f32, dst_f16, p);
}
#endif
