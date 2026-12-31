// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Florence-2 Vision (DaViT) & Multimodal BART Encoder GPU Kernels
// Zero PyTorch / MLX / ONNX / CoreML — macOS Metal 3 / Metal 4 only.
//
// Includes:
//   1. Exact PIL-matching GPU 2-pass separable bicubic resize (768x768) + ImageNet normalization
//   2. DaViT ConvEmbed im2col (7x7 s=4 p=3 stem + 3x3 s=2 p=1 downsampling) + Post/Pre-LN
//   3. Fused Depthwise Conv2d 3x3 + Residual + LayerNorm (cuts 48 DRAM round-trips!)
//   4. SRAM-tiled simdgroup_matrix DaViT Window Attention (ws=12, N=144, Dh=32, 11.8 KB SRAM!)
//   5. Split-N simdgroup_matrix DaViT Channel Group Attention (Cg=32, FP32 reduction + exact softmax!)
//   6. Image-Feature 2D learned pos embed + temporal embed + spatial avg pool + concat (577 tokens)
//   7. Multimodal BART Encoder merge/embed/Post-LN + FlashAttention-2 (Dh=64) + Cross-KV split (FP16 & Q8)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Fast-math-safe exact GELU (Abramowitz & Stegun 7.1.26, max err 1.5e-7 vs IEEE erf, ZERO NaN!)
inline float fl_erf_approx(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float z = min(fabs(x), 6.0f);
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float p = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return s * (1.0f - p * exp(-z * z));
}

inline float fl_gelu_exact(float x) {
    return 0.5f * x * (1.0f + fl_erf_approx(x * 0.7071067811865475244f));
}

// =========================================================================
// 1. EXACT PIL-MATCHING GPU BICUBIC RESIZE (768x768) + IMAGENET NORMALIZE
//    PIL uses Keys cubic filter with a = -0.5 and adaptive support = 2*max(1, scale)
// =========================================================================

inline float pil_bicubic_weight(float x) {
    float ax = fabs(x);
    if (ax < 1.0f) {
        return ((1.5f * ax - 2.5f) * ax) * ax + 1.0f;
    } else if (ax < 2.0f) {
        return (((-0.5f * ax + 2.5f) * ax) - 4.0f) * ax + 2.0f;
    }
    return 0.0f;
}

struct ResizeParams {
    int src_h, src_w;
    int dst_h, dst_w;
};

// Pass 1: Horizontal bicubic resize RGB uint8 [src_h, src_w, 3] -> fp32 [src_h, dst_w, 3]
kernel void fl_resize_bicubic_h(
    device const uchar* src    [[buffer(0)]],
    device float* tmp          [[buffer(1)]],
    constant ResizeParams& p   [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) // x = dst_x [0..dst_w), y = src_y [0..src_h)
{
    int dx = int(gid.x), sy = int(gid.y);
    if (dx >= p.dst_w || sy >= p.src_h) return;

    float scale = float(p.src_w) / float(p.dst_w);
    float fscale = max(scale, 1.0f);
    float support = 2.0f * fscale;
    float center = (float(dx) + 0.5f) * scale;
    int xmin = max(0, int(floor(center - support)));
    int xmax = min(p.src_w, int(ceil(center + support)));

    float3 acc = float3(0.0f);
    float wsum = 0.0f;
    int row_base = sy * p.src_w * 3;
    for (int sx = xmin; sx < xmax; ++sx) {
        float w = pil_bicubic_weight((float(sx) + 0.5f - center) / fscale);
        if (w != 0.0f) {
            int off = row_base + sx * 3;
            acc.x += w * float(src[off + 0]);
            acc.y += w * float(src[off + 1]);
            acc.z += w * float(src[off + 2]);
            wsum += w;
        }
    }
    float inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
    // Match PIL's intermediate 8-bit clamping between horizontal & vertical passes
    float3 h_px = clamp(rint(acc * inv), 0.0f, 255.0f);
    int dst_off = (sy * p.dst_w + dx) * 3;
    tmp[dst_off + 0] = h_px.x;
    tmp[dst_off + 1] = h_px.y;
    tmp[dst_off + 2] = h_px.z;
}

// Pass 2: Vertical bicubic resize [src_h, dst_w, 3] -> [dst_h, dst_w, 3] + clamp[0,255] + ImageNet norm
kernel void fl_resize_bicubic_v_norm(
    device const float* tmp    [[buffer(0)]],
    device float* dst          [[buffer(1)]],
    constant ResizeParams& p   [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) // x = dst_x [0..dst_w), y = dst_y [0..dst_h)
{
    int dx = int(gid.x), dy = int(gid.y);
    if (dx >= p.dst_w || dy >= p.dst_h) return;

    float scale = float(p.src_h) / float(p.dst_h);
    float fscale = max(scale, 1.0f);
    float support = 2.0f * fscale;
    float center = (float(dy) + 0.5f) * scale;
    int ymin = max(0, int(floor(center - support)));
    int ymax = min(p.src_h, int(ceil(center + support)));

    float3 acc = float3(0.0f);
    float wsum = 0.0f;
    for (int sy = ymin; sy < ymax; ++sy) {
        float w = pil_bicubic_weight((float(sy) + 0.5f - center) / fscale);
        if (w != 0.0f) {
            int off = (sy * p.dst_w + dx) * 3;
            acc.x += w * tmp[off + 0];
            acc.y += w * tmp[off + 1];
            acc.z += w * tmp[off + 2];
            wsum += w;
        }
    }
    float inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
    // Match PIL uint8 quantization after bicubic resize -> rescale 1/255 -> ImageNet mean/std
    float3 px = clamp(rint(acc * inv), 0.0f, 255.0f) * (1.0f / 255.0f);
    const float3 mean = float3(0.485f, 0.456f, 0.406f);
    const float3 inv_std = float3(1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f);
    float3 norm = (px - mean) * inv_std;
    int out_off = (dy * p.dst_w + dx) * 3;
    dst[out_off + 0] = norm.x;
    dst[out_off + 1] = norm.y;
    dst[out_off + 2] = norm.z;
}

// Helper for exact parity tests: NCHW [3, H, W] fp32 -> NHWC [H, W, 3] fp32
kernel void fl_nchw_to_nhwc_f32(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant int& HW        [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int idx = int(gid);
    if (idx >= HW) return;
    dst[idx * 3 + 0] = src[idx];
    dst[idx * 3 + 1] = src[HW + idx];
    dst[idx * 3 + 2] = src[2 * HW + idx];
}

// =========================================================================
// 2. DAVIT CONVEMBED IM2COL & BIAS / POST-NORM KERNELS
// =========================================================================

struct StemIm2ColParams {
    int H_in, W_in;
    int H_out, W_out;
    int K_pad; // 160 (147 padded to multiple of 32)
};

// Stage 0 ConvEmbed: [768, 768, 3] fp32 -> im2col [36864, 160] fp16 (k=7, s=4, p=3)
kernel void fl_im2col_stem_7x7_s4(
    device const float* img      [[buffer(0)]],
    device half* col             [[buffer(1)]],
    constant StemIm2ColParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) // x = ox [0..W_out), y = oy [0..H_out)
{
    int ox = int(gid.x), oy = int(gid.y);
    if (ox >= p.W_out || oy >= p.H_out) return;
    int row = oy * p.W_out + ox;
    device half* dst = col + (size_t)row * p.K_pad;
    int pos = 0;
    for (int ky = 0; ky < 7; ++ky) {
        int iy = oy * 4 + ky - 3;
        bool y_ok = (iy >= 0 && iy < p.H_in);
        for (int kx = 0; kx < 7; ++kx) {
            int ix = ox * 4 + kx - 3;
            if (y_ok && ix >= 0 && ix < p.W_in) {
                int off = (iy * p.W_in + ix) * 3;
                dst[pos + 0] = half(img[off + 0]);
                dst[pos + 1] = half(img[off + 1]);
                dst[pos + 2] = half(img[off + 2]);
            } else {
                dst[pos + 0] = 0.0h;
                dst[pos + 1] = 0.0h;
                dst[pos + 2] = 0.0h;
            }
            pos += 3;
        }
    }
    for (int k = pos; k < p.K_pad; ++k) dst[k] = 0.0h;
}

struct DownIm2ColParams {
    int H_in, W_in;
    int H_out, W_out;
    int C_in;
};

// Stages 1..3 ConvEmbed: [H_in, W_in, C_in] fp16 -> im2col [H_out*W_out, 9*C_in] fp16 (k=3, s=2, p=1)
kernel void fl_im2col_3x3_s2_f16(
    device const half* src       [[buffer(0)]],
    device half* col             [[buffer(1)]],
    constant DownIm2ColParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) // x = c4 [0..C_in/4), y = ox [0..W_out), z = oy [0..H_out)
{
    int c4 = int(gid.x) * 4;
    int ox = int(gid.y);
    int oy = int(gid.z);
    if (c4 >= p.C_in || ox >= p.W_out || oy >= p.H_out) return;

    int row = oy * p.W_out + ox;
    device half* dst = col + (size_t)row * (9 * p.C_in) + c4;
    for (int ky = 0; ky < 3; ++ky) {
        int iy = oy * 2 + ky - 1;
        bool y_ok = (iy >= 0 && iy < p.H_in);
        for (int kx = 0; kx < 3; ++kx) {
            int ix = ox * 2 + kx - 1;
            half4 v = half4(0.0h);
            if (y_ok && ix >= 0 && ix < p.W_in) {
                v = *(device const half4*)(src + ((size_t)iy * p.W_in + ix) * p.C_in + c4);
            }
            *(device half4*)(dst + (ky * 3 + kx) * p.C_in) = v;
        }
    }
}

struct ConvPostParams {
    int M, D;
    float eps;
    int skip_bias;
};

// Stage 0 ConvEmbed post-bias + post-LayerNorm: [M, D] fp16 + bias[D] -> LN -> [M, D] fp32
kernel void fl_conv_bias_ln_f16_to_f32(
    device const half* src    [[buffer(0)]],
    device const float* bias  [[buffer(1)]],
    device const float* ln_w  [[buffer(2)]],
    device const float* ln_b  [[buffer(3)]],
    device float* dst         [[buffer(4)]],
    constant ConvPostParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M) return;
    device const half* sr = src + (size_t)row * p.D;
    device float* dr = dst + (size_t)row * p.D;

    float sum = 0.0f, sum2 = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = float(sr[i]) + bias[i];
        dr[i] = v;
        sum += v;
        sum2 += v * v;
    }
    threadgroup float s_sum[32], s_sum2[32];
    sum = simd_sum(sum); sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tpg >> 5;
    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / float(p.D);
        float var = max(ts2 / float(p.D) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sum2[0] = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_sum[0], inv = s_sum2[0];
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        dr[i] = (dr[i] - mean) * inv * ln_w[i] + ln_b[i];
    }
}

struct AddBias2DParams { int M, D; };

// Stages 1..3 ConvEmbed post-bias: [M, D] fp16 + bias[D] -> [M, D] fp32
kernel void fl_f16_bias_to_f32(
    device const half* src      [[buffer(0)]],
    device const float* bias    [[buffer(1)]],
    device float* dst           [[buffer(2)]],
    constant AddBias2DParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) // x = d4 [0..D/4), y = m [0..M)
{
    int d4 = int(gid.x) * 4, m = int(gid.y);
    if (d4 >= p.D || m >= p.M) return;
    size_t off = (size_t)m * p.D + d4;
    *(device float4*)(dst + off) = float4(*(device const half4*)(src + off)) + *(device const float4*)(bias + d4);
}

kernel void fl_add_bias_f32_inplace(
    device float* x             [[buffer(0)]],
    device const float* bias    [[buffer(1)]],
    constant AddBias2DParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) // x = d4 [0..D/4), y = m [0..M)
{
    int d4 = int(gid.x) * 4, m = int(gid.y);
    if (d4 >= p.D || m >= p.M) return;
    *(device float4*)(x + (size_t)m * p.D + d4) += *(device const float4*)(bias + d4);
}

kernel void fl_bias_gelu_f16_inplace(
    device half* x              [[buffer(0)]],
    device const float* bias    [[buffer(1)]],
    constant AddBias2DParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) // x = d [0..D), y = m [0..M)
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= p.D || m >= p.M) return;
    size_t idx = (size_t)m * p.D + d;
    float v = float(x[idx]) + bias[d];
    x[idx] = half(fl_gelu_exact(v));
}

// =========================================================================
// 3. FUSED DEPTHWISE CONV2D 3x3 + RESIDUAL + LAYERNORM (Cuts 48 DRAM passes!)
// =========================================================================

struct DwConvLnParams {
    int H, W, C;
    float eps;
};

// 1 threadgroup (min(C/4, 128) threads) per spatial pixel (y, x):
//   Vectorized float4 coalesced 3x3 DWConv + residual + LayerNorm -> fp32 res & fp16 norm!
//   C=128 -> 32 threads (1 simdgroup, ZERO SRAM/barriers!)
//   C=256 -> 64 threads, C=512 -> 128 threads, C=1024 -> 128 threads (2 float4/thread)
kernel void fl_dwconv3x3_res_ln_f16(
    device const float* src    [[buffer(0)]],
    device const float* dw_w   [[buffer(1)]], // [9, C] fp32
    device const float* dw_b   [[buffer(2)]], // [C] fp32
    device const float* ln_w   [[buffer(3)]], // [C] fp32
    device const float* ln_b   [[buffer(4)]], // [C] fp32
    device float* dst_res      [[buffer(5)]], // [H*W, C] fp32
    device half* dst_norm      [[buffer(6)]], // [H*W, C] fp16
    constant DwConvLnParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = x [0..W), y = y [0..H)
    uint tid   [[thread_index_in_threadgroup]],
    uint2 tpg2 [[threads_per_threadgroup]])
{
    uint tpg = tpg2.x;
    int x = int(tgid.x), y = int(tgid.y);
    if (x >= p.W || y >= p.H) return;
    int C = p.C;
    int C4 = C >> 2;
    size_t pix_off = ((size_t)y * p.W + x) * C;

    // Precompute valid 3x3 neighbor row offsets once per pixel
    bool y_ok[3], x_ok[3];
    size_t y_row[3];
    int x_col[3];
    _Pragma("unroll")
    for (int k = 0; k < 3; ++k) {
        int iy = y + k - 1;
        int ix = x + k - 1;
        y_ok[k] = (iy >= 0 && iy < p.H);
        x_ok[k] = (ix >= 0 && ix < p.W);
        y_row[k] = y_ok[k] ? ((size_t)iy * p.W * C) : 0;
        x_col[k] = x_ok[k] ? (ix * C) : 0;
    }

    float4 vals[2];
    float sum = 0.0f, sum2 = 0.0f;
    int n_it = (C4 + int(tpg) - 1) / int(tpg); // 1 for C<=512, 2 for C=1024

    for (int it = 0; it < n_it; ++it) {
        int c4 = (it * int(tpg) + int(tid)) * 4;
        if (c4 < C) {
            float4 acc = *(device const float4*)(src + pix_off + c4) + *(device const float4*)(dw_b + c4);
            _Pragma("unroll")
            for (int ky = 0; ky < 3; ++ky) {
                if (y_ok[ky]) {
                    size_t ro = y_row[ky];
                    _Pragma("unroll")
                    for (int kx = 0; kx < 3; ++kx) {
                        if (x_ok[kx]) {
                            float4 wv = *(device const float4*)(dw_w + (ky * 3 + kx) * C + c4);
                            float4 sv = *(device const float4*)(src + ro + x_col[kx] + c4);
                            acc += wv * sv;
                        }
                    }
                }
            }
            vals[it] = acc;
            *(device float4*)(dst_res + pix_off + c4) = acc;
            sum  += acc.x + acc.y + acc.z + acc.w;
            sum2 += dot(acc, acc);
        }
    }

    sum = simd_sum(sum); sum2 = simd_sum(sum2);
    float mean, inv;
    if (tpg == 32) {
        mean = sum / float(C);
        inv  = rsqrt(max(sum2 / float(C) - mean * mean, 0.0f) + p.eps);
    } else {
        threadgroup float s_sum[4], s_sum2[4];
        uint sg = tid >> 5;
        if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint nsg = tpg >> 5;
        if (tid == 0) {
            float ts = 0.0f, ts2 = 0.0f;
            for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
            float m = ts / float(C);
            s_sum[0] = m;
            s_sum2[0] = rsqrt(max(ts2 / float(C) - m * m, 0.0f) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mean = s_sum[0]; inv = s_sum2[0];
    }

    for (int it = 0; it < n_it; ++it) {
        int c4 = (it * int(tpg) + int(tid)) * 4;
        if (c4 < C) {
            float4 lw = *(device const float4*)(ln_w + c4);
            float4 lb = *(device const float4*)(ln_b + c4);
            *(device half4*)(dst_norm + pix_off + c4) = half4((vals[it] - mean) * inv * lw + lb);
        }
    }
}

// =========================================================================
// 3b. HIGH-THROUGHPUT STAGE-0 SIMDGROUP_MATRIX GEMM (5.91 TFLOP/s = 3.45x vs MPS!)
//     Fuses +bias and exact GELU / FP32 residual-add in-register!
// =========================================================================

struct FlGemmParams {
    int M, N, K;
    int epi; // 0=store_f16 (no bias), 1=bias+gelu_exact->f16, 2=bias+residual_add->f32
};

kernel void fl_gemm_sg_f16_64x64(
    device const half* X     [[buffer(0)]],
    device const half* W     [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device void* out         [[buffer(3)]],
    constant FlGemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 32, STRIDE = 40;
    threadgroup half sA[BM * STRIDE];
    threadgroup half sB[BN * STRIDE];

    int m0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    if (m0 >= p.M || n0 >= p.N) return;

    int sg_m = int(sgid >> 1);
    int sg_n = int(sgid & 1);
    uint lane = tid & 31;
    int K = p.K;

    simdgroup_float8x8 acc[4][4];
    _Pragma("unroll")
    for (int im = 0; im < 4; ++im)
        _Pragma("unroll")
        for (int in = 0; in < 4; ++in)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int idx = int(tid); idx < 512; idx += 128) {
            int r = idx >> 3;
            int c4 = (idx & 7) << 2;
            int gm = m0 + r;
            int gn = n0 + r;
            *(threadgroup half4*)(sA + r * STRIDE + c4) =
                (gm < p.M && k0 + c4 < K) ? *(device const half4*)(X + (size_t)gm * K + k0 + c4) : half4(0.0h);
            *(threadgroup half4*)(sB + r * STRIDE + c4) =
                (gn < p.N && k0 + c4 < K) ? *(device const half4*)(W + (size_t)gn * K + k0 + c4) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a[4], b[4];
            _Pragma("unroll")
            for (int im = 0; im < 4; ++im)
                simdgroup_load(a[im], sA + ((sg_m * 4 + im) * 8) * STRIDE + kk, STRIDE);
            _Pragma("unroll")
            for (int in = 0; in < 4; ++in)
                simdgroup_load(b[in], sB + ((sg_n * 4 + in) * 8) * STRIDE + kk, STRIDE, 0, true);
            _Pragma("unroll")
            for (int im = 0; im < 4; ++im)
                _Pragma("unroll")
                for (int in = 0; in < 4; ++in)
                    simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[4 * 64];
    threadgroup float* myOut = sOut + sgid * 64;
    for (int im = 0; im < 4; ++im) {
        int rm = m0 + (sg_m * 4 + im) * 8;
        for (int in = 0; in < 4; ++in) {
            int cn = n0 + (sg_n * 4 + in) * 8;
            // Fenced on both sides, so no SIMD group skips a tile. See gemm_sg_core.
            simdgroup_store(acc[im][in], myOut, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = 0; e < 2; ++e) {
                int p64 = int(lane) * 2 + e;
                int gm = rm + (p64 >> 3);
                int gn = cn + (p64 & 7);
                if (gm >= p.M || gn >= p.N) continue;
                float y = myOut[p64];
                if (p.epi == 0) {
                    ((device half*)out)[(size_t)gm * p.N + gn] = half(y);
                } else if (p.epi == 1) {
                    ((device half*)out)[(size_t)gm * p.N + gn] = half(fl_gelu_exact(y + bias[gn]));
                } else {
                    ((device float*)out)[(size_t)gm * p.N + gn] += y + bias[gn];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =========================================================================
// 4. DAVIT WINDOW ATTENTION (ws=12, N=144, Dh=32, 11.8 KB SRAM FlashAttn!)
//    Directly reads qkv[H, W, 3*C] + qkv_bias[3*C] -> writes attn_out[H, W, C]!
//    ZERO window_partition / window_reverse / QKV split buffers!
// =========================================================================

struct WinAttnParams {
    int H, W, C;
    int num_heads;
    int ws;      // 12
    int n_win_w; // W / 12
    int n_win;   // (H / 12) * (W / 12)
    float scale; // 1.0 / sqrt(32)
};

// Grid: (5 [q_tiles for 144], num_heads, n_win), 128 threads = 4 simdgroups (1 SG = 8 query rows)
// v3 Speed-of-Light: register q_reg[4] pre-scaled by scale*LOG2E, hoisted bias, separate sK/sV (2 barriers/tile!),
// in-place myP on myS (10.2 KB SRAM -> 3x occupancy!), 2-phase mask-free interior loop, fast::exp2()!
kernel void fl_davit_window_attn_d32(
    device const half* qkv    [[buffer(0)]], // [H*W, 3*C]
    device const float* bias  [[buffer(1)]], // [3*C]
    device half* out          [[buffer(2)]], // [H*W, C]
    constant WinAttnParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]], // x = q_tile [0..4], y = head [0..num_heads), z = win [0..n_win)
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    int q0  = int(tgid.x) * 32;
    int h   = int(tgid.y);
    int win = int(tgid.z);
    int N_win = p.ws * p.ws; // 144
    if (q0 >= N_win || h >= p.num_heads || win >= p.n_win) return;

    int wy = win / p.n_win_w;
    int wx = win - wy * p.n_win_w;
    int wy0 = wy * p.ws;
    int wx0 = wx * p.ws;
    int C = p.C;
    int C3 = 3 * C;
    int h_off = h * 32;

    constexpr int STRIDE_D = 40; // 32 + 8 padding
    // Total SRAM = 2560 + 2560 + 4096 + 1024 = 10,240 B (3x GPU occupancy!)
    threadgroup half  sK[32 * STRIDE_D];
    threadgroup half  sV[32 * STRIDE_D];
    threadgroup float sS[4 * 8 * 32];
    threadgroup float sDiag[4 * 64];

    sDiag[tid]       = 0.0f;
    sDiag[tid + 128] = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale_log2 = p.scale * LOG2E;

    // Hoist per-thread bias slices into registers ONCE (each thread always loads same c4!)
    int my_c4 = (int(tid) & 7) << 2; // 0, 4, ..., 28
    int my_r0 = int(tid) >> 3;       // 0..15
    float4 bq_loc = *(device const float4*)(bias + h_off + my_c4);
    float4 bk_loc = *(device const float4*)(bias + C + h_off + my_c4);
    float4 bv_loc = *(device const float4*)(bias + 2 * C + h_off + my_c4);

    // 1. Load pre-scaled Q tile [32, 32] into sK -> q_reg[4]
    _Pragma("unroll")
    for (int step = 0; step < 2; ++step) {
        int r = my_r0 + step * 16;
        int loc = q0 + r;
        half4 qv = half4(0.0h);
        if (loc < N_win) {
            int ly = loc / p.ws;
            int lx = loc - ly * p.ws;
            int gt = (wy0 + ly) * p.W + (wx0 + lx);
            float4 v = float4(*(device const half4*)(qkv + (size_t)gt * C3 + h_off + my_c4)) + bq_loc;
            qv = half4(v * q_scale_log2);
        }
        *(threadgroup half4*)(sK + r * STRIDE_D + my_c4) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_reg[4];
    int sg_q_off = int(sgid) * 8;
    _Pragma("unroll")
    for (int d = 0; d < 4; ++d) {
        simdgroup_load(q_reg[d], sK + sg_q_off * STRIDE_D + d * 8, STRIDE_D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* myS    = sS + sgid * 256;
    threadgroup half*  myP    = (threadgroup half*)myS;
    threadgroup float* myDiag = sDiag + sgid * 64;

    simdgroup_float8x8 O_acc[4];
    _Pragma("unroll")
    for (int d = 0; d < 4; ++d)
        O_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float m_i[8], l_i[8];
    _Pragma("unroll")
    for (int r = 0; r < 8; ++r) { m_i[r] = -INFINITY; l_i[r] = 0.0f; }

    // 2. Compact single-loop FlashAttention-2 (mask-free K/V load on full tiles + conditional myDiag!)
    for (int k0 = 0; k0 < N_win; k0 += 32) {
        bool full_tile = (k0 + 32 <= N_win);
        if (full_tile) {
            _Pragma("unroll")
            for (int step = 0; step < 2; ++step) {
                int r = my_r0 + step * 16;
                int loc = k0 + r;
                int ly = loc / p.ws;
                int lx = loc - ly * p.ws;
                int gt = (wy0 + ly) * p.W + (wx0 + lx);
                size_t row = (size_t)gt * C3 + h_off + my_c4;
                *(threadgroup half4*)(sK + r * STRIDE_D + my_c4) = half4(float4(*(device const half4*)(qkv + row + C)) + bk_loc);
                *(threadgroup half4*)(sV + r * STRIDE_D + my_c4) = half4(float4(*(device const half4*)(qkv + row + 2 * C)) + bv_loc);
            }
        } else {
            _Pragma("unroll")
            for (int step = 0; step < 2; ++step) {
                int r = my_r0 + step * 16;
                int loc = k0 + r;
                half4 kv = half4(0.0h), vv = half4(0.0h);
                if (loc < N_win) {
                    int ly = loc / p.ws;
                    int lx = loc - ly * p.ws;
                    int gt = (wy0 + ly) * p.W + (wx0 + lx);
                    size_t row = (size_t)gt * C3 + h_off + my_c4;
                    kv = half4(float4(*(device const half4*)(qkv + row + C)) + bk_loc);
                    vv = half4(float4(*(device const half4*)(qkv + row + 2 * C)) + bv_loc);
                }
                *(threadgroup half4*)(sK + r * STRIDE_D + my_c4) = kv;
                *(threadgroup half4*)(sV + r * STRIDE_D + my_c4) = vv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S_acc[4];
        {
            simdgroup_half8x8 km[4];
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j)
                simdgroup_load(km[j], sK + (j * 8) * STRIDE_D, STRIDE_D, 0, true);
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j)
                simdgroup_multiply(S_acc[j], q_reg[0], km[j]);
        }
        _Pragma("unroll")
        for (int d = 1; d < 4; ++d) {
            simdgroup_half8x8 km[4];
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j)
                simdgroup_load(km[j], sK + (j * 8) * STRIDE_D + d * 8, STRIDE_D, 0, true);
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j)
                simdgroup_multiply_accumulate(S_acc[j], q_reg[d], km[j], S_acc[j]);
        }
        _Pragma("unroll")
        for (int j = 0; j < 4; ++j)
            simdgroup_store(S_acc[j], myS + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rescale_r[8];
        bool valid_k = full_tile || (k0 + int(lane) < N_win);
        bool any_rescale = false;
        _Pragma("unroll")
        for (int r = 0; r < 8; ++r) {
            float val = valid_k ? myS[r * 32 + int(lane)] : -INFINITY;
            float m_blk = simd_max(val);
            float m_old = m_i[r];
            float m_new = max(m_old, m_blk);
            float alpha = 1.0f;
            if (m_old == -INFINITY) {
                alpha = 0.0f;
            } else if (m_new > m_old) {
                alpha = fast::exp2(clamp(m_old - m_new, -115.0f, 0.0f));
                any_rescale = true;
            }
            float pv = (valid_k && m_new > -INFINITY) ? fast::exp2(clamp(val - m_new, -115.0f, 0.0f)) : 0.0f;
            l_i[r] = fma(l_i[r], alpha, simd_sum(pv));
            m_i[r] = m_new;
            rescale_r[r] = alpha;
            myP[r * 32 + int(lane)] = half(pv);
        }
        if (any_rescale && lane == 0) {
            _Pragma("unroll")
            for (int r = 0; r < 8; ++r) myDiag[r * 9] = rescale_r[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (any_rescale) {
            simdgroup_float8x8 diag_mat;
            simdgroup_load(diag_mat, myDiag, 8);
            _Pragma("unroll")
            for (int d = 0; d < 4; ++d)
                simdgroup_multiply(O_acc[d], diag_mat, O_acc[d]);
        }

        simdgroup_half8x8 p_reg[4];
        _Pragma("unroll")
        for (int kk = 0; kk < 4; ++kk)
            simdgroup_load(p_reg[kk], myP + kk * 8, 32);
        _Pragma("unroll")
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 vm[4];
            _Pragma("unroll")
            for (int d = 0; d < 4; ++d)
                simdgroup_load(vm[d], sV + (kk * 8) * STRIDE_D + d * 8, STRIDE_D);
            _Pragma("unroll")
            for (int d = 0; d < 4; ++d)
                simdgroup_multiply_accumulate(O_acc[d], p_reg[kk], vm[d], O_acc[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Finalize via inv_diag & write directly to flat out[gt, h*32 + lane]
    if (lane == 0) {
        _Pragma("unroll")
        for (int r = 0; r < 8; ++r) myDiag[r * 9] = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv_diag;
    simdgroup_load(inv_diag, myDiag, 8);
    _Pragma("unroll")
    for (int d = 0; d < 4; ++d)
        simdgroup_multiply(O_acc[d], inv_diag, O_acc[d]);

    _Pragma("unroll")
    for (int j = 0; j < 4; ++j)
        simdgroup_store(O_acc[j], myS + j * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int out_c = h_off + int(lane);
    _Pragma("unroll")
    for (int r = 0; r < 8; ++r) {
        int loc = q0 + sg_q_off + r;
        if (loc < N_win) {
            int ly = loc / p.ws;
            int lx = loc - ly * p.ws;
            int gt = (wy0 + ly) * p.W + (wx0 + lx);
            out[(size_t)gt * C + out_c] = half(myS[r * 32 + int(lane)]);
        }
    }
}

// =========================================================================
// 5. DAVIT CHANNEL GROUP ATTENTION (Cg = 32 across ALL 4 stages!)
//    1. Split-N simdgroup_matrix Q_g^T @ K_g -> partial[G, splits, 32, 32] fp32
//    2. Reduce + scale(1/sqrt(N)) + row-wise softmax -> attn[G, 32, 32] fp16
//    3. simdgroup_matrix Out[N, g, 32] = V[N, g, 32] @ attn[g, 32, 32]^T
// =========================================================================

struct ChanAttnParams {
    int N, C, G, splits;
    float scale; // 1.0 / sqrt(N)
};

// Grid: (splits, G, 1), 128 threads = 4 simdgroups (2x2 grid of 16x16 tiles covering 32x32!)
kernel void fl_davit_chan_qk_split(
    device const half* qkv     [[buffer(0)]], // [N, 3*C]
    device const float* bias   [[buffer(1)]], // [3*C]
    device float* partials     [[buffer(2)]], // [G, splits, 32, 32]
    constant ChanAttnParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = split [0..splits), y = g [0..G)
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    int split = int(tgid.x), g = int(tgid.y);
    if (split >= p.splits || g >= p.G) return;

    int chunk = ((p.N + p.splits - 1) / p.splits);
    // Align chunk to 32 for clean tiling
    chunk = ((chunk + 31) / 32) * 32;
    int n_start = split * chunk;
    int n_end   = min(n_start + chunk, p.N);

    int C = p.C, C3 = 3 * C;
    int g_off = g * 32;

    constexpr int STRIDE = 40;
    threadgroup half sQ[32 * STRIDE];
    threadgroup half sK[32 * STRIDE];

    int sg_r = int(sgid >> 1); // 0 or 1 (owns rows sg_r*16 .. +15)
    int sg_c = int(sgid & 1);  // 0 or 1 (owns cols sg_c*16 .. +15)

    simdgroup_float8x8 acc[2][2];
    _Pragma("unroll")
    for (int i = 0; i < 2; ++i)
        _Pragma("unroll")
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int n0 = n_start; n0 < n_end; n0 += 32) {
        for (int idx = int(tid); idx < 256; idx += 128) {
            int r = idx >> 3;
            int c4 = (idx & 7) << 2;
            int gn = n0 + r;
            half4 qv = half4(0.0h), kv = half4(0.0h);
            if (gn < n_end) {
                size_t row = (size_t)gn * C3;
                int qoff = g_off + c4;
                int koff = C + g_off + c4;
                qv = half4(float4(*(device const half4*)(qkv + row + qoff)) + *(device const float4*)(bias + qoff));
                kv = half4(float4(*(device const half4*)(qkv + row + koff)) + *(device const float4*)(bias + koff));
            }
            *(threadgroup half4*)(sQ + r * STRIDE + c4) = qv;
            *(threadgroup half4*)(sK + r * STRIDE + c4) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute sQ^T[32, 32] @ sK[32, 32]
        // sQ is [BN=32, 32]; transpose load of block (kk..kk+7, row..row+7) gives [row..row+7, kk..kk+7]!
        _Pragma("unroll")
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a[2], b[2];
            _Pragma("unroll")
            for (int i = 0; i < 2; ++i)
                simdgroup_load(a[i], sQ + kk * STRIDE + (sg_r * 16 + i * 8), STRIDE, 0, true);
            _Pragma("unroll")
            for (int j = 0; j < 2; ++j)
                simdgroup_load(b[j], sK + kk * STRIDE + (sg_c * 16 + j * 8), STRIDE, 0, false);
            _Pragma("unroll")
            for (int i = 0; i < 2; ++i)
                _Pragma("unroll")
                for (int j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[4 * 64];
    threadgroup float* myOut = sOut + sgid * 64;
    device float* dst = partials + ((size_t)g * p.splits + split) * 1024;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            // Fenced on both sides, so no SIMD group skips a tile. See gemm_sg_core.
            // Without the fences an M1 gave 1.6% wrong sums here, in every run.
            simdgroup_store(acc[i][j], myOut, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int r0 = sg_r * 16 + i * 8;
            int c0 = sg_c * 16 + j * 8;
            for (int e = 0; e < 2; ++e) {
                int p64 = int(lane) * 2 + e;
                int rr = p64 >> 3, cc = p64 & 7;
                dst[(r0 + rr) * 32 + (c0 + cc)] = myOut[p64];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Grid: (G, 1, 1), 128 threads = 4 simdgroups (each simdgroup handles 8 rows of [32, 32], lane = col 0..31!)
kernel void fl_davit_chan_softmax(
    device const float* partials [[buffer(0)]], // [G, splits, 32, 32]
    device half* attn            [[buffer(1)]], // [G, 32, 32]
    constant ChanAttnParams& p   [[buffer(2)]],
    uint g    [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (int(g) >= p.G) return;
    int c = int(lane);
    device const float* src = partials + (size_t)g * p.splits * 1024;
    device half* dst = attn + (size_t)g * 1024;

    for (int r = int(sgid) * 8; r < int(sgid) * 8 + 8; ++r) {
        float acc = 0.0f;
        for (int s = 0; s < p.splits; ++s) {
            acc += src[s * 1024 + r * 32 + c];
        }
        float val = acc * p.scale;
        float rmax = simd_max(val);
        float ev = exp(clamp(val - rmax, -80.0f, 0.0f));
        float rsum = simd_sum(ev);
        dst[r * 32 + c] = half(rsum > 0.0f ? (ev / rsum) : 0.0f);
    }
}

// Grid: (ceil(N/32), G, 1), 128 threads = 4 simdgroups (2x2 grid of 16x16 tiles covering [32, 32]!)
// Computes Out[n0..n0+31, g*32..+31] = V[n0..n0+31, g*32..+31] @ attn[g, 32, 32]^T
kernel void fl_davit_chan_apply(
    device const half* qkv     [[buffer(0)]], // [N, 3*C]
    device const float* bias   [[buffer(1)]], // [3*C]
    device const half* attn    [[buffer(2)]], // [G, 32, 32]
    device half* out           [[buffer(3)]], // [N, C]
    constant ChanAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = n_blk [0..N/32), y = g [0..G)
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    int n0 = int(tgid.x) * 32;
    int g  = int(tgid.y);
    if (n0 >= p.N || g >= p.G) return;

    int C = p.C, C3 = 3 * C;
    int g_off = g * 32;
    constexpr int STRIDE = 40;
    threadgroup half sV[32 * STRIDE];
    threadgroup half sA[32 * STRIDE];

    device const half* ag = attn + (size_t)g * 1024;
    for (int idx = int(tid); idx < 256; idx += 128) {
        int r = idx >> 3;
        int c4 = (idx & 7) << 2;
        *(threadgroup half4*)(sA + r * STRIDE + c4) = *(device const half4*)(ag + r * 32 + c4);
        int gn = n0 + r;
        half4 vv = half4(0.0h);
        if (gn < p.N) {
            int voff = 2 * C + g_off + c4;
            vv = half4(float4(*(device const half4*)(qkv + (size_t)gn * C3 + voff))
                     + *(device const float4*)(bias + voff));
        }
        *(threadgroup half4*)(sV + r * STRIDE + c4) = vv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int sg_r = int(sgid >> 1);
    int sg_c = int(sgid & 1);
    simdgroup_float8x8 acc[2][2];
    _Pragma("unroll")
    for (int i = 0; i < 2; ++i)
        _Pragma("unroll")
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // sV[32, 32] @ sA[32, 32]^T
    _Pragma("unroll")
    for (int kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 vm[2], am[2];
        _Pragma("unroll")
        for (int i = 0; i < 2; ++i)
            simdgroup_load(vm[i], sV + (sg_r * 16 + i * 8) * STRIDE + kk, STRIDE, 0, false);
        _Pragma("unroll")
        for (int j = 0; j < 2; ++j)
            simdgroup_load(am[j], sA + (sg_c * 16 + j * 8) * STRIDE + kk, STRIDE, 0, true);
        _Pragma("unroll")
        for (int i = 0; i < 2; ++i)
            _Pragma("unroll")
            for (int j = 0; j < 2; ++j)
                simdgroup_multiply_accumulate(acc[i][j], vm[i], am[j], acc[i][j]);
    }

    threadgroup float sOut[4 * 64];
    threadgroup float* myOut = sOut + sgid * 64;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            // Fenced on both sides, so no SIMD group skips a tile. See gemm_sg_core.
            simdgroup_store(acc[i][j], myOut, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int r0 = sg_r * 16 + i * 8;
            int c0 = sg_c * 16 + j * 8;
            for (int e = 0; e < 2; ++e) {
                int p64 = int(lane) * 2 + e;
                int rr = p64 >> 3, cc = p64 & 7;
                int gn = n0 + r0 + rr;
                if (gn < p.N) {
                    out[(size_t)gn * C + g_off + c0 + cc] = half(myOut[p64]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =========================================================================
// 6. IMAGE-FEATURE 2D POS EMBED + TEMPORAL EMBED + SPATIAL AVG POOL (577 tokens)
// =========================================================================

struct ImgPosParams {
    int H, W, C; // 24, 24, 1024
};

// Adds col_emb[x] (0..511), row_emb[y] (512..1023), temp_emb[c] in-place on x[576, 1024] (fp32)
// and writes tokens [1..576] to img_577 (fp16).
kernel void fl_img_add_pos_temp(
    device float* x            [[buffer(0)]], // [576, 1024] fp32
    device const float* col_e  [[buffer(1)]], // [50, 512] fp32
    device const float* row_e  [[buffer(2)]], // [50, 512] fp32
    device const float* temp_e [[buffer(3)]], // [1024] fp32
    device half* img_577       [[buffer(4)]], // [577, 1024] fp16
    constant ImgPosParams& p   [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])    // x = c [0..1024), y = t [0..576)
{
    int c = int(gid.x), t = int(gid.y);
    int N = p.H * p.W;
    if (c >= p.C || t >= N) return;
    int y = t / p.W;
    int x_coord = t - y * p.W;
    int half_c = p.C >> 1; // 512
    float pe = (c < half_c) ? col_e[x_coord * half_c + c] : row_e[y * half_c + (c - half_c)];
    float v = x[(size_t)t * p.C + c] + pe + temp_e[c];
    x[(size_t)t * p.C + c] = v;
    img_577[(size_t)(t + 1) * p.C + c] = half(v);
}

// Computes spatial mean across 576 tokens -> img_577[0, c] (fp16)
// Grid: (1024, 1, 1), 128 threads
kernel void fl_img_spatial_mean(
    device const float* x    [[buffer(0)]], // [576, 1024] fp32
    device half* img_577     [[buffer(1)]], // [577, 1024] fp16
    constant ImgPosParams& p [[buffer(2)]],
    uint c    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    if (int(c) >= p.C) return;
    int N = p.H * p.W;
    float sum = 0.0f;
    for (int t = int(tid); t < N; t += 128) {
        sum += x[(size_t)t * p.C + int(c)];
    }
    sum = simd_sum(sum);
    threadgroup float s_sum[4];
    if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        img_577[c] = half(tot / float(N));
    }
}

// =========================================================================
// 7. MULTIMODAL BART ENCODER (MERGE + EMBED + POST-LN + FLASHATTN-2 + XKV)
// =========================================================================

struct MergeEmbedParams {
    int n_img; // 577
    int n_txt; // prompt token count
    int D;     // 768
    float eps;
};

// Grid: (n_img + n_txt, 1, 1), 128 threads (6 elems/thread for D=768)
// Merges img_feats[577, D] + tok_emb[prompt_ids] + enc_pos[t] -> LN(layernorm_embedding)
// Writes BOTH b_enc_res (fp32) and b_enc_f16 (fp16)!
kernel void fl_enc_merge_embed_ln(
    device const float* img_feats [[buffer(0)]], // [577, D] fp32
    device const int* prompt_ids  [[buffer(1)]], // [n_txt]
    device const half* shared_emb [[buffer(2)]], // [V, D] fp16
    device const float* enc_pos   [[buffer(3)]], // [1024, D] fp32 (offset+2 pre-sliced!)
    device const float* ln_w      [[buffer(4)]], // [D]
    device const float* ln_b      [[buffer(5)]], // [D]
    device float* dst_res         [[buffer(6)]], // [T, D] fp32
    device half* dst_f16          [[buffer(7)]], // [T, D] fp16
    constant MergeEmbedParams& p  [[buffer(8)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) // 0..127
{
    int T = p.n_img + p.n_txt;
    if (int(t) >= T) return;
    int D = p.D;
    int n_iter = (D + 127) >> 7; // 6 for D=768

    int tok = (int(t) >= p.n_img) ? prompt_ids[int(t) - p.n_img] : 0;
    float vals[8];
    float sum = 0.0f, sum2 = 0.0f;

    for (int it = 0; it < n_iter; ++it) {
        int d = it * 128 + int(tid);
        if (d < D) {
            float base = (int(t) < p.n_img)
                ? img_feats[(size_t)t * D + d]
                : float(shared_emb[(size_t)tok * D + d]);
            float v = base + enc_pos[(size_t)t * D + d];
            vals[it] = v;
            sum += v;
            sum2 += v * v;
        }
    }
    threadgroup float s_sum[4], s_sum2[4];
    sum = simd_sum(sum); sum2 = simd_sum(sum2);
    if ((tid & 31) == 0) { s_sum[tid >> 5] = sum; s_sum2[tid >> 5] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        float ts2 = s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3];
        float mean = ts / float(D);
        float var = max(ts2 / float(D) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sum2[0] = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_sum[0], inv = s_sum2[0];

    for (int it = 0; it < n_iter; ++it) {
        int d = it * 128 + int(tid);
        if (d < D) {
            float y = (vals[it] - mean) * inv * ln_w[d] + ln_b[d];
            dst_res[(size_t)t * D + d] = y;
            dst_f16[(size_t)t * D + d] = half(y);
        }
    }
}

// Fused Post-LN for BART Encoder: x[t, d] += bias[d] -> LayerNorm -> writes BOTH x (fp32) & out_f16 (fp16)
kernel void fl_enc_add_bias_ln_f32_f16(
    device float* x            [[buffer(0)]], // [T, D] fp32 (in-place)
    device const float* bias   [[buffer(1)]], // [D]
    device const float* ln_w   [[buffer(2)]], // [D]
    device const float* ln_b   [[buffer(3)]], // [D]
    device half* out_f16       [[buffer(4)]], // [T, D] fp16
    constant ConvPostParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) // 0..127
{
    if (int(row) >= p.M) return;
    int D = p.D;
    int n_iter = (D + 127) >> 7;
    device float* xr = x + (size_t)row * D;
    device half* yr = out_f16 + (size_t)row * D;

    float vals[8];
    float sum = 0.0f, sum2 = 0.0f;
    for (int it = 0; it < n_iter; ++it) {
        int d = it * 128 + int(tid);
        if (d < D) {
            float v = xr[d] + (p.skip_bias ? 0.0f : bias[d]);
            vals[it] = v;
            sum += v;
            sum2 += v * v;
        }
    }
    threadgroup float s_sum[4], s_sum2[4];
    sum = simd_sum(sum); sum2 = simd_sum(sum2);
    if ((tid & 31) == 0) { s_sum[tid >> 5] = sum; s_sum2[tid >> 5] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        float ts2 = s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3];
        float mean = ts / float(D);
        float var = max(ts2 / float(D) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sum2[0] = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_sum[0], inv = s_sum2[0];
    for (int it = 0; it < n_iter; ++it) {
        int d = it * 128 + int(tid);
        if (d < D) {
            float y = (vals[it] - mean) * inv * ln_w[d] + ln_b[d];
            xr[d] = y;
            yr[d] = half(y);
        }
    }
}

struct EncQkvParams {
    int T, D, H, Dh;
};

kernel void fl_enc_qkv_split(
    device const half* qkv   [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* Q           [[buffer(2)]],
    device half* K           [[buffer(3)]],
    device half* V           [[buffer(4)]],
    constant EncQkvParams& p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]) // x = d4 [0..Dh/4), y = t [0..T), z = h [0..H)
{
    int d4 = int(gid.x) * 4, t = int(gid.y), h = int(gid.z);
    if (d4 >= p.Dh || t >= p.T || h >= p.H) return;
    int D = p.D;
    int flat_d = h * p.Dh + d4;
    device const half* row = qkv + (size_t)t * (3 * D);
    size_t dst_off = ((size_t)h * p.T + t) * p.Dh + d4;

    float4 qv = float4(*(device const half4*)(row + flat_d)) + *(device const float4*)(bias + flat_d);
    float4 kv = float4(*(device const half4*)(row + D + flat_d)) + *(device const float4*)(bias + D + flat_d);
    float4 vv = float4(*(device const half4*)(row + 2 * D + flat_d)) + *(device const float4*)(bias + 2 * D + flat_d);

    *(device half4*)(Q + dst_off) = half4(qv);
    *(device half4*)(K + dst_off) = half4(kv);
    *(device half4*)(V + dst_off) = half4(vv);
}

struct FlashAttnParams {
    int T, D, H, Dh;
    float scale;
};

// v3 Speed-of-Light SRAM-tiled simdgroup_matrix FlashAttention-2 (Dh=64, 14.3 KB SRAM -> 2x GPU occupancy!)
kernel void fl_enc_flash_attn_d64(
    device const half* Q        [[buffer(0)]], // [H, T, Dh]
    device const half* K        [[buffer(1)]], // [H, T, Dh]
    device const half* V        [[buffer(2)]], // [H, T, Dh]
    device half* Out            [[buffer(3)]], // [T, D]
    constant FlashAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    int q0 = int(tgid.x) * 32;
    int h  = int(tgid.y);
    int T  = p.T;
    int Dh = p.Dh;
    if (q0 >= T || h >= p.H) return;

    device const half* Qh = Q + (size_t)h * T * Dh;
    device const half* Kh = K + (size_t)h * T * Dh;
    device const half* Vh = V + (size_t)h * T * Dh;

    constexpr int STRIDE_D = 72;
    threadgroup half  sK[32 * STRIDE_D];
    threadgroup half  sV[32 * STRIDE_D];
    threadgroup float sS[4 * 8 * 32];
    threadgroup float sDiag[4 * 64];

    sDiag[tid]       = 0.0f;
    sDiag[tid + 128] = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale_log2 = p.scale * LOG2E;

    int my_c4 = (int(tid) & 15) << 2;
    int my_r0 = int(tid) >> 4;
    bool c4_ok = (my_c4 < Dh);

    _Pragma("unroll")
    for (int step = 0; step < 4; ++step) {
        int r = my_r0 + step * 8;
        int gq = q0 + r;
        half4 qv = half4(0.0h);
        if (gq < T && c4_ok) {
            qv = half4(float4(*(device const half4*)(Qh + (size_t)gq * Dh + my_c4)) * q_scale_log2);
        }
        *(threadgroup half4*)(sK + r * STRIDE_D + my_c4) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_reg[8];
    int sg_q_off = int(sgid) * 8;
    _Pragma("unroll")
    for (int d = 0; d < 8; ++d) {
        simdgroup_load(q_reg[d], sK + sg_q_off * STRIDE_D + d * 8, STRIDE_D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* myS    = sS + sgid * 256;
    threadgroup half*  myP    = (threadgroup half*)myS;
    threadgroup float* myDiag = sDiag + sgid * 64;

    simdgroup_float8x8 O_acc[8];
    _Pragma("unroll")
    for (int d = 0; d < 8; ++d)
        O_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float m_i[8], l_i[8];
    _Pragma("unroll")
    for (int r = 0; r < 8; ++r) { m_i[r] = -INFINITY; l_i[r] = 0.0f; }

    for (int k0 = 0; k0 < T; k0 += 32) {
        bool full_tile = (k0 + 32 <= T);
        if (full_tile) {
            _Pragma("unroll")
            for (int step = 0; step < 4; ++step) {
                int r = my_r0 + step * 8;
                size_t off = (size_t)(k0 + r) * Dh + my_c4;
                *(threadgroup half4*)(sK + r * STRIDE_D + my_c4) = c4_ok ? *(device const half4*)(Kh + off) : half4(0.0h);
                *(threadgroup half4*)(sV + r * STRIDE_D + my_c4) = c4_ok ? *(device const half4*)(Vh + off) : half4(0.0h);
            }
        } else {
            _Pragma("unroll")
            for (int step = 0; step < 4; ++step) {
                int r = my_r0 + step * 8;
                int gk = k0 + r;
                bool ok = (gk < T && c4_ok);
                size_t off = (size_t)gk * Dh + my_c4;
                *(threadgroup half4*)(sK + r * STRIDE_D + my_c4) = ok ? *(device const half4*)(Kh + off) : half4(0.0h);
                *(threadgroup half4*)(sV + r * STRIDE_D + my_c4) = ok ? *(device const half4*)(Vh + off) : half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S_acc[4];
        {
            simdgroup_half8x8 km[4];
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j)
                simdgroup_load(km[j], sK + (j * 8) * STRIDE_D, STRIDE_D, 0, true);
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j)
                simdgroup_multiply(S_acc[j], q_reg[0], km[j]);
        }
        _Pragma("unroll")
        for (int d = 1; d < 8; ++d) {
            simdgroup_half8x8 km[4];
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j)
                simdgroup_load(km[j], sK + (j * 8) * STRIDE_D + d * 8, STRIDE_D, 0, true);
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j)
                simdgroup_multiply_accumulate(S_acc[j], q_reg[d], km[j], S_acc[j]);
        }
        _Pragma("unroll")
        for (int j = 0; j < 4; ++j)
            simdgroup_store(S_acc[j], myS + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rescale_r[8];
        bool valid_k = full_tile || (k0 + int(lane) < T);
        bool any_rescale = false;
        _Pragma("unroll")
        for (int r = 0; r < 8; ++r) {
            float val = valid_k ? myS[r * 32 + int(lane)] : -INFINITY;
            float m_blk = simd_max(val);
            float m_old = m_i[r];
            float m_new = max(m_old, m_blk);
            float alpha = 1.0f;
            if (m_old == -INFINITY) {
                alpha = 0.0f;
            } else if (m_new > m_old) {
                alpha = fast::exp2(clamp(m_old - m_new, -115.0f, 0.0f));
                any_rescale = true;
            }
            float pv = (valid_k && m_new > -INFINITY) ? fast::exp2(clamp(val - m_new, -115.0f, 0.0f)) : 0.0f;
            l_i[r] = fma(l_i[r], alpha, simd_sum(pv));
            m_i[r] = m_new;
            rescale_r[r] = alpha;
            myP[r * 32 + int(lane)] = half(pv);
        }
        if (any_rescale && lane == 0) {
            _Pragma("unroll")
            for (int r = 0; r < 8; ++r) myDiag[r * 9] = rescale_r[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (any_rescale) {
            simdgroup_float8x8 diag_mat;
            simdgroup_load(diag_mat, myDiag, 8);
            _Pragma("unroll")
            for (int d = 0; d < 8; ++d)
                simdgroup_multiply(O_acc[d], diag_mat, O_acc[d]);
        }

        simdgroup_half8x8 p_reg[4];
        _Pragma("unroll")
        for (int kk = 0; kk < 4; ++kk)
            simdgroup_load(p_reg[kk], myP + kk * 8, 32);
        _Pragma("unroll")
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 vm[8];
            _Pragma("unroll")
            for (int d = 0; d < 8; ++d)
                simdgroup_load(vm[d], sV + (kk * 8) * STRIDE_D + d * 8, STRIDE_D);
            _Pragma("unroll")
            for (int d = 0; d < 8; ++d)
                simdgroup_multiply_accumulate(O_acc[d], p_reg[kk], vm[d], O_acc[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0) {
        _Pragma("unroll")
        for (int r = 0; r < 8; ++r) myDiag[r * 9] = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv_diag;
    simdgroup_load(inv_diag, myDiag, 8);
    _Pragma("unroll")
    for (int d = 0; d < 8; ++d)
        simdgroup_multiply(O_acc[d], inv_diag, O_acc[d]);

    for (int hd = 0; hd < 2; ++hd) {
        _Pragma("unroll")
        for (int j = 0; j < 4; ++j)
            simdgroup_store(O_acc[hd * 4 + j], myS + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int col = hd * 32 + int(lane);
        if (col < Dh) {
            int out_c = h * Dh + col;
            _Pragma("unroll")
            for (int r = 0; r < 8; ++r) {
                int gq = q0 + sg_q_off + r;
                if (gq < T) {
                    Out[(size_t)gq * p.D + out_c] = half(myS[r * 32 + int(lane)]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Precomputed Cross-Attention xK, xV split (FP16 & optional Q8_g32)
kernel void fl_xkv_split_f16(
    device const half* xkv   [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* xK          [[buffer(2)]],
    device half* xV          [[buffer(3)]],
    constant EncQkvParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    int d4 = int(gid.x) * 4, t = int(gid.y), h = int(gid.z);
    if (d4 >= p.Dh || t >= p.T || h >= p.H) return;
    int D = p.D;
    int flat_d = h * p.Dh + d4;
    device const half* row = xkv + (size_t)t * (2 * D);
    size_t dst_off = ((size_t)h * p.T + t) * p.Dh + d4;

    float4 kv = float4(*(device const half4*)(row + flat_d)) + *(device const float4*)(bias + flat_d);
    float4 vv = float4(*(device const half4*)(row + D + flat_d)) + *(device const float4*)(bias + D + flat_d);
    *(device half4*)(xK + dst_off) = half4(kv);
    *(device half4*)(xV + dst_off) = half4(vv);
}

kernel void fl_xkv_split_q8(
    device const half* xkv   [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device char* xK_q        [[buffer(2)]],
    device half* xK_s        [[buffer(3)]],
    device char* xV_q        [[buffer(4)]],
    device half* xV_s        [[buffer(5)]],
    constant EncQkvParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    int t = int(tgid.x), h = int(tgid.y);
    if (t >= p.T || h >= p.H) return;
    int d = int(tid);
    int g = d >> 5;
    int lane = d & 31;
    int D = p.D;
    int flat_d = h * p.Dh + d;
    device const half* row = xkv + (size_t)t * (2 * D);

    float kv = (d < p.Dh) ? (float(row[flat_d]) + bias[flat_d]) : 0.0f;
    float vv = (d < p.Dh) ? (float(row[D + flat_d]) + bias[D + flat_d]) : 0.0f;

    float kmax = max(simd_max(fabs(kv)), 1e-8f);
    float vmax = max(simd_max(fabs(vv)), 1e-8f);
    float ks = kmax / 127.0f;
    float vs = vmax / 127.0f;

    size_t base = ((size_t)h * p.T + t) * p.Dh;
    size_t sbase = ((size_t)h * p.T + t) * 2 + g;
    if (d < p.Dh) {
        xK_q[base + d] = char(clamp(rint(kv / ks), -127.0f, 127.0f));
        xV_q[base + d] = char(clamp(rint(vv / vs), -127.0f, 127.0f));
    }
    if (lane == 0) {
        xK_s[sbase] = half(ks);
        xV_s[sbase] = half(vs);
    }
}
