// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Florence-2 Vision (DaViT) & Multimodal BART Encoder Kernels (tf_florence2_cuda.cuh)
// Runtime-compiled via NVRTC -> CUBIN (ZERO PyTorch / ONNX / cuDNN!).
//
// Includes:
//   1. Exact PIL-matching GPU 2-pass separable bicubic resize (768x768) + ImageNet norm
//   2. DaViT ConvEmbed im2col (7x7 s=4 p=3 stem + 3x3 s=2 p=1 downsampling) + Post/Pre-LN
//   3. Vectorized float4 Fused projection bias + Depthwise Conv2d 3x3 + Residual + LayerNorm
//   4. Tensor Core `mma.sync.m16n8k16` DaViT Window Attention (ws=12, N=144, Dh=32, 5.1 KB SRAM!)
//   5. Tensor Core `mma.sync.m16n8k16` Split-N DaViT Channel Group Attention (Cg=32)
//   6. Image-Feature 2D learned pos embed + temporal embed + spatial avg pool (577 tokens)
//   7. Multimodal BART Encoder merge/embed/Post-LN + Tensor Core FlashAttention-2 (Dh=64, fused QKV bias!)
//      + Cross-KV split (FP16 & Q8_g32)
// On sm_75 the four attention kernels take two `mma.sync.m16n8k8` for each `mma.sync.m16n8k16`.

#include "tf_cuda_common.cuh"

// Local compatibility aliases pointing to unified tf_cuda_common.cuh
__device__ __forceinline__ float warp_sum(float v) { return tf_warp_sum(v); }
__device__ __forceinline__ float warp_max(float v) { return tf_warp_max(v); }
__device__ __forceinline__ float clampf(float x, float lo, float hi) { return tf_clampf(x, lo, hi); }
__device__ __forceinline__ float fl_gelu_exact(float x) { return tf_geluf(x); }
__device__ __forceinline__ uint32_t pack_f2_h2(float a, float b) { return tf_pack_f32x2_to_f16x2(a, b); }
__device__ __forceinline__ uint32_t pack_h_h(__half a, __half b) { return tf_pack_h2_u32(a, b); }
__device__ __forceinline__ uint2 float4_to_half4_u2(float4 v) { return tf_pack_float4_u2(v); }
__device__ __forceinline__ float4 half4_u2_to_float4(uint2 u) { return tf_unpack_half4_u2(u); }
#if TF_HAS_MMA_SM75
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    tf_mma_m16n8k16_f16_f32_compat(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}
#endif

// =========================================================================
// Parameter Structs (match host C++ structs byte-for-byte)
// =========================================================================
struct NormParams       { int M, D; float eps; };
struct ResizeParams     { int src_h, src_w, dst_h, dst_w; };
struct StemIm2ColParams { int H_in, W_in, H_out, W_out, K_pad, y0; };
struct DownIm2ColParams { int H_in, W_in, H_out, W_out, C_in; };
struct ConvPostParams   { int M, D; float eps; };
struct AddBias2DParams  { int M, D; };
struct DwConvLnParams   { int H, W, C, y0, rows; float eps; };
struct WinAttnParams    { int H, W, C, num_heads, ws, n_win_w, n_win; float scale; };
struct ChanAttnParams   { int N, C, G, splits; float scale; };
struct ImgPosParams     { int H, W, C; };
struct MergeEmbedParams { int n_img, n_txt, D; float eps; };
struct EncQkvParams     { int T, D, H, Dh; };
struct FlashAttnParams  { int T, D, H, Dh; float scale; };

// =========================================================================
// 0. Standard LayerNorms (FP32 -> FP16 and In-Place FP32)
// =========================================================================
extern "C" __global__ void layernorm_f32_to_f16(
    const float* __restrict__ x,
    const float* __restrict__ add,  // bias of the projection that wrote x
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ y,
    NormParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    int D4 = p.D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)row * p.D);
    uint2* y4 = reinterpret_cast<uint2*>(y + (size_t)row * p.D);
    const float4* a4 = reinterpret_cast<const float4*>(add);
    auto load = [&](int i) {
        const float4 v = x4[i], a = a4[i];
        return make_float4(v.x + a.x, v.y + a.y, v.z + a.z, v.w + a.w);
    };
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = reinterpret_cast<const float4*>(b);

    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = load(i);
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        sum += v.x + v.y + v.z + v.w;
        sum2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / (float)p.D;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)p.D - mean * mean, 0.0f) + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : load(i);
        idx++;
        float4 ww = w4[i], bb = b4[i];
        y4[i] = float4_to_half4_u2(make_float4(
            (v.x - mean) * inv * ww.x + bb.x,
            (v.y - mean) * inv * ww.y + bb.y,
            (v.z - mean) * inv * ww.z + bb.z,
            (v.w - mean) * inv * ww.w + bb.w));
    }
}

extern "C" __global__ void layernorm_f32_inplace(
    float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    NormParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    int D4 = p.D >> 2;
    float4* x4 = reinterpret_cast<float4*>(x + (size_t)row * p.D);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = reinterpret_cast<const float4*>(b);

    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = x4[i];
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        sum += v.x + v.y + v.z + v.w;
        sum2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / (float)p.D;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)p.D - mean * mean, 0.0f) + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : x4[i];
        idx++;
        float4 ww = w4[i], bb = b4[i];
        x4[i] = make_float4(
            (v.x - mean) * inv * ww.x + bb.x,
            (v.y - mean) * inv * ww.y + bb.y,
            (v.z - mean) * inv * ww.z + bb.z,
            (v.w - mean) * inv * ww.w + bb.w);
    }
}

// =========================================================================
// 1. EXACT PIL-MATCHING GPU BICUBIC RESIZE (768x768) + IMAGENET NORMALIZE
// =========================================================================
__device__ __forceinline__ float pil_bicubic_weight(float x) {
    float ax = fabsf(x);
    if (ax < 1.0f) {
        return ((1.5f * ax - 2.5f) * ax) * ax + 1.0f;
    } else if (ax < 2.0f) {
        return (((-0.5f * ax + 2.5f) * ax) - 4.0f) * ax + 2.0f;
    }
    return 0.0f;
}

extern "C" __global__ void fl_resize_bicubic_h(
    const uint8_t* __restrict__ src,
    float* __restrict__ tmp,
    ResizeParams p)
{
    int dx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int sy = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (dx >= p.dst_w || sy >= p.src_h) return;

    float scale = (float)p.src_w / (float)p.dst_w;
    float fscale = fmaxf(scale, 1.0f);
    float support = 2.0f * fscale;
    float center = ((float)dx + 0.5f) * scale;
    int xmin = max(0, (int)floorf(center - support));
    int xmax = min(p.src_w, (int)ceilf(center + support));

    float ax = 0.0f, ay = 0.0f, az = 0.0f, wsum = 0.0f;
    size_t row_base = (size_t)sy * p.src_w * 3;
    for (int sx = xmin; sx < xmax; ++sx) {
        float w = pil_bicubic_weight(((float)sx + 0.5f - center) / fscale);
        if (w != 0.0f) {
            size_t off = row_base + (size_t)sx * 3;
            ax += w * (float)src[off + 0];
            ay += w * (float)src[off + 1];
            az += w * (float)src[off + 2];
            wsum += w;
        }
    }
    float inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
    size_t dst_off = ((size_t)sy * p.dst_w + dx) * 3;
    tmp[dst_off + 0] = clampf(rintf(ax * inv), 0.0f, 255.0f);
    tmp[dst_off + 1] = clampf(rintf(ay * inv), 0.0f, 255.0f);
    tmp[dst_off + 2] = clampf(rintf(az * inv), 0.0f, 255.0f);
}

extern "C" __global__ void fl_resize_bicubic_v_norm(
    const float* __restrict__ tmp,
    float* __restrict__ dst,
    ResizeParams p)
{
    int dx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int dy = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (dx >= p.dst_w || dy >= p.dst_h) return;

    float scale = (float)p.src_h / (float)p.dst_h;
    float fscale = fmaxf(scale, 1.0f);
    float support = 2.0f * fscale;
    float center = ((float)dy + 0.5f) * scale;
    int ymin = max(0, (int)floorf(center - support));
    int ymax = min(p.src_h, (int)ceilf(center + support));

    float ax = 0.0f, ay = 0.0f, az = 0.0f, wsum = 0.0f;
    for (int sy = ymin; sy < ymax; ++sy) {
        float w = pil_bicubic_weight(((float)sy + 0.5f - center) / fscale);
        if (w != 0.0f) {
            size_t off = ((size_t)sy * p.dst_w + dx) * 3;
            ax += w * tmp[off + 0];
            ay += w * tmp[off + 1];
            az += w * tmp[off + 2];
            wsum += w;
        }
    }
    float inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
    float px0 = clampf(rintf(ax * inv), 0.0f, 255.0f) * (1.0f / 255.0f);
    float px1 = clampf(rintf(ay * inv), 0.0f, 255.0f) * (1.0f / 255.0f);
    float px2 = clampf(rintf(az * inv), 0.0f, 255.0f) * (1.0f / 255.0f);
    size_t out_off = ((size_t)dy * p.dst_w + dx) * 3;
    dst[out_off + 0] = (px0 - 0.485f) * (1.0f / 0.229f);
    dst[out_off + 1] = (px1 - 0.456f) * (1.0f / 0.224f);
    dst[out_off + 2] = (px2 - 0.406f) * (1.0f / 0.225f);
}

template <typename In>
__device__ __forceinline__ void fl_nchw_to_nhwc(const In* __restrict__ src, float* __restrict__ dst, int HW)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= HW) return;
    dst[(size_t)idx * 3 + 0] = (float)src[idx];
    dst[(size_t)idx * 3 + 1] = (float)src[HW + idx];
    dst[(size_t)idx * 3 + 2] = (float)src[2 * HW + idx];
}

extern "C" __global__ void fl_nchw_to_nhwc_f32(const float* __restrict__ src, float* __restrict__ dst, int HW) {
    fl_nchw_to_nhwc(src, dst, HW);
}

extern "C" __global__ void fl_nchw_f16_to_nhwc_f32(const __half* __restrict__ src, float* __restrict__ dst, int HW) {
    fl_nchw_to_nhwc(src, dst, HW);
}

// =========================================================================
// 2. DAVIT CONVEMBED IM2COL & BIAS / POST-NORM KERNELS
// =========================================================================
// Each thread writes eight of the K_pad values of a row, so a warp stores one contiguous piece.
extern "C" __global__ void fl_im2col_stem_7x7_s4(
    const float* __restrict__ img,
    __half* __restrict__ col,
    StemIm2ColParams p)
{
    const int parts = p.K_pad / 8, i = (int)(blockIdx.x * blockDim.x + threadIdx.x), row = i / parts, k0 = i % parts * 8;
    if (row >= p.H_out * p.W_out) return;
    const int y0 = (p.y0 + row / p.W_out) * 4 - 3, x0 = (row % p.W_out * 4 - 3) * 3, width = p.W_in * 3;
    float v[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int k = k0 + e, y = y0 + k / 21, x = x0 + k % 21;
        const float s = img[(size_t)min(max(y, 0), p.H_in - 1) * width + min(max(x, 0), width - 1)];
        v[e] = k < 147 && y >= 0 && y < p.H_in && x >= 0 && x < width ? s : 0.0f;
    }
    const uint2 lo = float4_to_half4_u2(make_float4(v[0], v[1], v[2], v[3])), hi = float4_to_half4_u2(make_float4(v[4], v[5], v[6], v[7]));
    *reinterpret_cast<uint4*>(col + (size_t)row * p.K_pad + k0) = make_uint4(lo.x, lo.y, hi.x, hi.y);
}

extern "C" __global__ void fl_im2col_3x3_s2_f16(
    const __half* __restrict__ src,
    __half* __restrict__ col,
    DownIm2ColParams p)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int ox = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int oy = (int)(blockIdx.z * blockDim.z + threadIdx.z);
    if (c4 >= p.C_in || ox >= p.W_out || oy >= p.H_out) return;

    int row = oy * p.W_out + ox;
    __half* dst = col + (size_t)row * (9 * p.C_in) + c4;
    for (int ky = 0; ky < 3; ++ky) {
        int iy = oy * 2 + ky - 1;
        bool y_ok = (iy >= 0 && iy < p.H_in);
        for (int kx = 0; kx < 3; ++kx) {
            int ix = ox * 2 + kx - 1;
            uint2 v = make_uint2(0u, 0u);
            if (y_ok && ix >= 0 && ix < p.W_in) {
                v = *reinterpret_cast<const uint2*>(src + ((size_t)iy * p.W_in + ix) * p.C_in + c4);
            }
            *reinterpret_cast<uint2*>(dst + (ky * 3 + kx) * p.C_in) = v;
        }
    }
}

// x[M, D] = LayerNorm(x + bias) in place. A warp owns one row of 128 channels.
extern "C" __global__ void fl_stem_bias_ln(
    float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    ConvPostParams p)
{
    constexpr int R = 4;
    const int c = (int)(threadIdx.x & 31) * 4, m = (int)(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * R;
    const float4 b = *reinterpret_cast<const float4*>(bias + c), lw = *reinterpret_cast<const float4*>(ln_w + c), lb = *reinterpret_cast<const float4*>(ln_b + c);
    float4 v[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) v[r] = *reinterpret_cast<const float4*>(x + (size_t)min(m + r, p.M - 1) * 128 + c);
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const float4 a = make_float4(v[r].x + b.x, v[r].y + b.y, v[r].z + b.z, v[r].w + b.w);
        const float mean = warp_sum(a.x + a.y + a.z + a.w) / 128.0f, sq = warp_sum(tf_dot4(a, a)) / 128.0f;
        const float inv = rsqrtf(fmaxf(sq - mean * mean, 0.0f) + p.eps);
        if (m + r < p.M)
            *reinterpret_cast<float4*>(x + (size_t)(m + r) * 128 + c) = make_float4(
                (a.x - mean) * inv * lw.x + lb.x, (a.y - mean) * inv * lw.y + lb.y, (a.z - mean) * inv * lw.z + lb.z, (a.w - mean) * inv * lw.w + lb.w);
    }
}

extern "C" __global__ void fl_add_bias_f32_inplace(
    float* __restrict__ x,
    const float* __restrict__ bias,
    AddBias2DParams p)
{
    int d4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int m  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d4 >= p.D || m >= p.M) return;
    size_t off = (size_t)m * p.D + d4;
    float4 xv = *reinterpret_cast<const float4*>(x + off);
    float4 bv = *reinterpret_cast<const float4*>(bias + d4);
    *reinterpret_cast<float4*>(x + off) = make_float4(xv.x + bv.x, xv.y + bv.y, xv.z + bv.z, xv.w + bv.w);
}

// Eight channels of two rows per thread; D is a multiple of eight.
extern "C" __global__ void fl_bias_gelu_f16_inplace(
    __half* __restrict__ x,
    const float* __restrict__ bias,
    AddBias2DParams p)
{
    constexpr int R = 2;
    const int d = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 8, m = (int)blockIdx.y * R;
    if (d >= p.D) return;
    const float4 b0 = *reinterpret_cast<const float4*>(bias + d), b1 = *reinterpret_cast<const float4*>(bias + d + 4);
    uint4 v[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) v[r] = *reinterpret_cast<const uint4*>(x + (size_t)min(m + r, p.M - 1) * p.D + d);
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float4 lo = half4_u2_to_float4(make_uint2(v[r].x, v[r].y)), hi = half4_u2_to_float4(make_uint2(v[r].z, v[r].w));
        lo = make_float4(fl_gelu_exact(lo.x + b0.x), fl_gelu_exact(lo.y + b0.y), fl_gelu_exact(lo.z + b0.z), fl_gelu_exact(lo.w + b0.w));
        hi = make_float4(fl_gelu_exact(hi.x + b1.x), fl_gelu_exact(hi.y + b1.y), fl_gelu_exact(hi.z + b1.z), fl_gelu_exact(hi.w + b1.w));
        const uint2 a = float4_to_half4_u2(lo), b = float4_to_half4_u2(hi);
        if (m + r < p.M) *reinterpret_cast<uint4*>(x + (size_t)(m + r) * p.D + d) = make_uint4(a.x, a.y, b.x, b.y);
    }
}

// =========================================================================
// 3. FUSED BIAS + DEPTHWISE CONV2D 3x3 + RESIDUAL + LAYERNORM
// =========================================================================
// One block owns 2 x 8 pixels and walks down the rows. A thread keeps its four channels, so it reads the
// weights once and four new values for every two pixels, one row before they are needed.
// `add` is the bias of the projection that wrote src, or null. Rows p.y0.. of the image go to rows 0.. of dst_norm.
template <int ROUNDS>
__device__ __forceinline__ void fl_dwconv_tile(
    const float* __restrict__ src, const float* __restrict__ add,
    const float* __restrict__ dw_w, const float* __restrict__ dw_b,
    const float* __restrict__ ln_w, const float* __restrict__ ln_b,
    float* __restrict__ dst_res, __half* __restrict__ dst_norm, const DwConvLnParams& p)
{
    constexpr int T = 2, ROWS = 8;
    const int x0 = (int)blockIdx.x * T, r0 = (int)blockIdx.y * ROWS, r1 = min(r0 + ROWS, p.rows);
    const int tid = (int)threadIdx.x, tpg = (int)blockDim.x, C = p.C;
    float4 w[ROUNDS][9], b[ROUNDS], a[ROUNDS], lw[ROUNDS], lb[ROUNDS], q[ROUNDS][3][T + 2], in[ROUNDS][T + 2];
    // Threads beyond the last channel read channel 0, add nothing to the sums and store nothing.
    int at[ROUNDS];
    bool own[ROUNDS];
    #pragma unroll
    for (int r = 0; r < ROUNDS; ++r) {
        own[r] = (tid + r * tpg) * 4 < C;
        const int c4 = at[r] = own[r] ? (tid + r * tpg) * 4 : 0;
        #pragma unroll
        for (int k = 0; k < 9; ++k) w[r][k] = *reinterpret_cast<const float4*>(dw_w + k * C + c4);
        b[r] = *reinterpret_cast<const float4*>(dw_b + c4);
        lw[r] = *reinterpret_cast<const float4*>(ln_w + c4);
        lb[r] = *reinterpret_cast<const float4*>(ln_b + c4);
        a[r] = add ? *reinterpret_cast<const float4*>(add + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    auto load = [&](int y, int r) {
        #pragma unroll
        for (int t = 0; t < T + 2; ++t)
            in[r][t] = *reinterpret_cast<const float4*>(
                src + ((size_t)min(max(y, 0), p.H - 1) * p.W + min(max(x0 + t - 1, 0), p.W - 1)) * C + at[r]);
    };
    auto take = [&](int y, int r, float4* to) {
        #pragma unroll
        for (int t = 0; t < T + 2; ++t) {
            const bool ok = y >= 0 && y < p.H && x0 + t >= 1 && x0 + t <= p.W;
            const float4 v = in[r][t];
            to[t] = ok ? make_float4(v.x + a[r].x, v.y + a[r].y, v.z + a[r].z, v.w + a[r].w) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    #pragma unroll
    for (int r = 0; r < ROUNDS; ++r)
        #pragma unroll
        for (int t = 0; t < T + 2; ++t) in[r][t] = q[r][1][t] = q[r][2][t] = make_float4(0.f, 0.f, 0.f, 0.f);
    __shared__ float part[8][2 * T];
    // The first three rounds only fill the window.
    for (int row = r0 - 3; row < r1; ++row) {
        const int y = p.y0 + row;
        #pragma unroll
        for (int r = 0; r < ROUNDS; ++r) {
            #pragma unroll
            for (int t = 0; t < T + 2; ++t) { q[r][0][t] = q[r][1][t]; q[r][1][t] = q[r][2][t]; }
            take(y + 1, r, q[r][2]);
            load(y + 2, r);
        }
        if (row < r0) continue;
        float4 val[ROUNDS][T];
        float sum[T], sum2[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) sum[t] = sum2[t] = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROUNDS; ++r) {
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 s0 = q[r][1][t + 1];
                float4 v = make_float4(s0.x + b[r].x, s0.y + b[r].y, s0.z + b[r].z, s0.w + b[r].w);
                #pragma unroll
                for (int k = 0; k < 9; ++k) {
                    const float4 u = q[r][k / 3][t + k % 3], c = w[r][k];
                    v = make_float4(fmaf(c.x, u.x, v.x), fmaf(c.y, u.y, v.y), fmaf(c.z, u.z, v.z), fmaf(c.w, u.w, v.w));
                }
                val[r][t] = v;
                if (!own[r]) continue;
                if (x0 + t < p.W) *reinterpret_cast<float4*>(dst_res + ((size_t)y * p.W + x0 + t) * C + at[r]) = v;
                sum[t] += v.x + v.y + v.z + v.w;
                sum2[t] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        // 2T sums over the warp in five steps: the first ones halve the number of values a lane keeps.
        float s8[2 * T];
        #pragma unroll
        for (int t = 0; t < T; ++t) { s8[t] = sum[t]; s8[t + T] = sum2[t]; }
        #pragma unroll
        for (int bit = 16, half = T; bit; bit >>= 1, half >>= 1) {
            const bool up = tid & bit;
            if (half == 0) s8[0] += __shfl_xor_sync(0xffffffffu, s8[0], bit);
            #pragma unroll
            for (int i = 0; i < half; ++i)
                s8[i] = (up ? s8[i + half] : s8[i]) + __shfl_xor_sync(0xffffffffu, up ? s8[i] : s8[i + half], bit);
        }
        if (tid % (16 / T) == 0) part[tid >> 5][(tid & 31) / (16 / T)] = s8[0];
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            float ts = 0.0f, ts2 = 0.0f;
            for (int j = 0; j < tpg >> 5; ++j) { ts += part[j][t]; ts2 += part[j][t + T]; }
            const float mean = ts / (float)C, inv = rsqrtf(fmaxf(ts2 / (float)C - mean * mean, 0.0f) + p.eps);
            #pragma unroll
            for (int r = 0; r < ROUNDS; ++r) {
                const float4 v = val[r][t];
                if (own[r] && x0 + t < p.W)
                    *reinterpret_cast<uint2*>(dst_norm + ((size_t)row * p.W + x0 + t) * C + at[r]) = float4_to_half4_u2(make_float4(
                        (v.x - mean) * inv * lw[r].x + lb[r].x, (v.y - mean) * inv * lw[r].y + lb[r].y,
                        (v.z - mean) * inv * lw[r].z + lb[r].z, (v.w - mean) * inv * lw[r].w + lb[r].w));
            }
        }
        __syncthreads();
    }
}

#define FL_DW_PARAMS \
    const float* __restrict__ src, const float* __restrict__ add, const float* __restrict__ dw_w, \
    const float* __restrict__ dw_b, const float* __restrict__ ln_w, const float* __restrict__ ln_b, \
    float* __restrict__ dst_res, __half* __restrict__ dst_norm, DwConvLnParams p
// At least C / 4 threads in whole warps, up to 128, or 256 for more than 1024 channels.
extern "C" __global__ void fl_dwconv3x3_res_ln_f16(FL_DW_PARAMS)
{
    fl_dwconv_tile<1>(src, add, dw_w, dw_b, ln_w, ln_b, dst_res, dst_norm, p);
}
extern "C" __global__ void fl_dwconv3x3_res_ln_f16_wide(FL_DW_PARAMS)
{
    fl_dwconv_tile<2>(src, add, dw_w, dw_b, ln_w, ln_b, dst_res, dst_norm, p);
}

// =========================================================================
// 4. TENSOR CORE DAVIT WINDOW ATTENTION (ws=12, N=144, Dh=32, 5.1 KB SRAM!)
//    Grid: (ceil(144/64)=3, num_heads, n_win), 128 threads = 4 warps (16 rows/warp)
// =========================================================================
extern "C" __global__ void fl_davit_window_attn_d32(
    const __half* __restrict__ qkv,  // [H*W, 3*C]
    const float* __restrict__ bias,  // [3*C]
    __half* __restrict__ out,        // [H*W, C]
    WinAttnParams p)
{
#if TF_HAS_MMA_SM75
    int q0  = (int)blockIdx.x * 64;
    int h   = (int)blockIdx.y;
    int win = (int)blockIdx.z;
    int N_win = p.ws * p.ws; // 144
    if (q0 >= N_win || h >= p.num_heads || win >= p.n_win) return;

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int t_grp = lane & 3;

    int wy = win / p.n_win_w;
    int wx = win - wy * p.n_win_w;
    int C = p.C, C3 = 3 * C;
    int h_off = h * 32;

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale = p.scale * LOG2E;

    // 1. Load Q[16, 32] directly into q_reg[2][4]
    int loc0 = q0 + warp * 16 + grp;
    int loc1 = loc0 + 8;
    int gt0 = -1, gt1 = -1;
    if (loc0 < N_win) { int ly = loc0 / p.ws; gt0 = (wy * p.ws + ly) * p.W + (wx * p.ws + (loc0 - ly * p.ws)); }
    if (loc1 < N_win) { int ly = loc1 / p.ws; gt1 = (wy * p.ws + ly) * p.W + (wx * p.ws + (loc1 - ly * p.ws)); }

    uint32_t q_reg[2][4];
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        int c_lo = kk * 16 + t_grp * 2;
        int c_hi = c_lo + 8;
        float2 bq_lo = *reinterpret_cast<const float2*>(bias + h_off + c_lo);
        float2 bq_hi = *reinterpret_cast<const float2*>(bias + h_off + c_hi);
        if (gt0 >= 0) {
            size_t ro = (size_t)gt0 * C3 + h_off;
            float2 q0_lo = __half22float2(*reinterpret_cast<const __half2*>(qkv + ro + c_lo));
            float2 q0_hi = __half22float2(*reinterpret_cast<const __half2*>(qkv + ro + c_hi));
            q_reg[kk][0] = pack_f2_h2((q0_lo.x + bq_lo.x) * q_scale, (q0_lo.y + bq_lo.y) * q_scale);
            q_reg[kk][2] = pack_f2_h2((q0_hi.x + bq_hi.x) * q_scale, (q0_hi.y + bq_hi.y) * q_scale);
        } else { q_reg[kk][0] = 0u; q_reg[kk][2] = 0u; }
        if (gt1 >= 0) {
            size_t ro = (size_t)gt1 * C3 + h_off;
            float2 q1_lo = __half22float2(*reinterpret_cast<const __half2*>(qkv + ro + c_lo));
            float2 q1_hi = __half22float2(*reinterpret_cast<const __half2*>(qkv + ro + c_hi));
            q_reg[kk][1] = pack_f2_h2((q1_lo.x + bq_lo.x) * q_scale, (q1_lo.y + bq_lo.y) * q_scale);
            q_reg[kk][3] = pack_f2_h2((q1_hi.x + bq_hi.x) * q_scale, (q1_hi.y + bq_hi.y) * q_scale);
        } else { q_reg[kk][1] = 0u; q_reg[kk][3] = 0u; }
    }

    int my_c4 = (tid & 7) << 2; // 0..28
    int my_r0 = tid >> 3;       // 0..15 (2 steps cover 32 rows!)
    float4 bk_loc = *reinterpret_cast<const float4*>(bias + C + h_off + my_c4);
    float4 bv_loc = *reinterpret_cast<const float4*>(bias + 2 * C + h_off + my_c4);

    constexpr int STRIDE_D = 40;
    __shared__ __align__(16) __half sK[32 * STRIDE_D];
    __shared__ __align__(16) __half sV[32 * STRIDE_D];

    float o_acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f; }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;

    // Phase 1 & 2: Mask-free interior tiles (k0 + 32 <= N_win -> 0, 32, 64, 96 for ws=12!)
    int k_full_end = (N_win & ~31);
    for (int k0 = 0; k0 < k_full_end; k0 += 32) {
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int r = my_r0 + step * 16;
            int loc = k0 + r;
            int ly = loc / p.ws;
            int lx = loc - ly * p.ws;
            int gt = (wy * p.ws + ly) * p.W + (wx * p.ws + lx);
            size_t ro = (size_t)gt * C3 + h_off + my_c4;
            float4 kf = half4_u2_to_float4(tf_ld_cs_u2(qkv + ro + C));
            float4 vf = half4_u2_to_float4(tf_ld_cs_u2(qkv + ro + 2 * C));
            kf.x += bk_loc.x; kf.y += bk_loc.y; kf.z += bk_loc.z; kf.w += bk_loc.w;
            vf.x += bv_loc.x; vf.y += bv_loc.y; vf.z += bv_loc.z; vf.w += bv_loc.w;
            *reinterpret_cast<uint2*>(sK + r * STRIDE_D + my_c4) = float4_to_half4_u2(kf);
            *reinterpret_cast<uint2*>(sV + r * STRIDE_D + my_c4) = float4_to_half4_u2(vf);
        }
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f; }
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK + (nt * 8 + k_ld_row) * STRIDE_D + kk * 16 + k_ld_col);
                mma_m16n8k16_f32_f16(
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                    q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                    b0, b1,
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
            }
        }

        float mb0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                          fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
        float mb1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                          fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        if (k0 == 0) {
            m0 = mb0; m1 = mb1; l0 = 0.0f; l1 = 0.0f;
        } else {
            if (mb0 > m0) {
                float a0 = tf_ex2_ftz(fmaxf(m0 - mb0, -115.0f));
                #pragma unroll
                for (int j = 0; j < 4; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
                l0 *= a0; m0 = mb0;
            }
            if (mb1 > m1) {
                float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
                #pragma unroll
                for (int j = 0; j < 4; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
                l1 *= a1; m1 = mb1;
            }
        }

        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p0 = tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f));
            float p1 = tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f));
            float p2 = tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f));
            float p3 = tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f));
            lb0 += p0 + p1; lb1 += p2 + p3;
            p_reg[nt >> 1][(nt & 1) * 2 + 0] = pack_f2_h2(p0, p1);
            p_reg[nt >> 1][(nt & 1) * 2 + 1] = pack_f2_h2(p2, p3);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t vb0, vb1;
                tf_ldmatrix_x2_trans(vb0, vb1, sV + (kk * 16 + v_ld_row) * STRIDE_D + j * 8);
                mma_m16n8k16_f32_f16(
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
            }
        }
        __syncthreads();
    }

    // Phase 3: Boundary tail tile (k_full_end .. N_win - 1; for ws=12, k0=128, 16 valid cols -> nt=0..1!)
    if (k_full_end < N_win) {
        int k0 = k_full_end;
        int rem = N_win - k0;
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int r = my_r0 + step * 16;
            int loc = k0 + r;
            uint2 ku = make_uint2(0u, 0u), vu = make_uint2(0u, 0u);
            if (loc < N_win) {
                int ly = loc / p.ws;
                int lx = loc - ly * p.ws;
                int gt = (wy * p.ws + ly) * p.W + (wx * p.ws + lx);
                size_t ro = (size_t)gt * C3 + h_off + my_c4;
                float4 kf = half4_u2_to_float4(tf_ld_cs_u2(qkv + ro + C));
                float4 vf = half4_u2_to_float4(tf_ld_cs_u2(qkv + ro + 2 * C));
                kf.x += bk_loc.x; kf.y += bk_loc.y; kf.z += bk_loc.z; kf.w += bk_loc.w;
                vf.x += bv_loc.x; vf.y += bv_loc.y; vf.z += bv_loc.z; vf.w += bv_loc.w;
                ku = float4_to_half4_u2(kf);
                vu = float4_to_half4_u2(vf);
            }
            *reinterpret_cast<uint2*>(sK + r * STRIDE_D + my_c4) = ku;
            *reinterpret_cast<uint2*>(sV + r * STRIDE_D + my_c4) = vu;
        }
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f; }
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (nt * 8 < rem) {
                    uint32_t b0, b1;
                    tf_ldmatrix_x2(b0, b1, sK + (nt * 8 + k_ld_row) * STRIDE_D + kk * 16 + k_ld_col);
                    mma_m16n8k16_f32_f16(
                        s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                        q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                        b0, b1,
                        s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
                }
            }
        }

        float mb0 = -INFINITY, mb1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int gk0 = k0 + nt * 8 + t_grp * 2;
            if (gk0 >= N_win)     { s_acc[nt][0] = -INFINITY; s_acc[nt][2] = -INFINITY; }
            if (gk0 + 1 >= N_win) { s_acc[nt][1] = -INFINITY; s_acc[nt][3] = -INFINITY; }
            mb0 = fmaxf(mb0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            mb1 = fmaxf(mb1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1)); mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1)); mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        if (m0 == -INFINITY) { m0 = mb0; l0 = 0.0f; }
        else if (mb0 > m0) {
            float a0 = tf_ex2_ftz(fmaxf(m0 - mb0, -115.0f));
            #pragma unroll
            for (int j = 0; j < 4; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
            l0 *= a0; m0 = mb0;
        }
        if (m1 == -INFINITY) { m1 = mb1; l1 = 0.0f; }
        else if (mb1 > m1) {
            float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
            #pragma unroll
            for (int j = 0; j < 4; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
            l1 *= a1; m1 = mb1;
        }

        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int gk0 = k0 + nt * 8 + t_grp * 2;
            bool ok0 = (gk0 < N_win), ok1 = (gk0 + 1 < N_win);
            float p0 = (ok0 && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f)) : 0.0f;
            float p1 = (ok1 && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f)) : 0.0f;
            float p2 = (ok0 && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f)) : 0.0f;
            float p3 = (ok1 && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f)) : 0.0f;
            lb0 += p0 + p1; lb1 += p2 + p3;
            p_reg[nt >> 1][(nt & 1) * 2 + 0] = pack_f2_h2(p0, p1);
            p_reg[nt >> 1][(nt & 1) * 2 + 1] = pack_f2_h2(p2, p3);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            if (kk * 16 < rem) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t vb0, vb1;
                    tf_ldmatrix_x2_trans(vb0, vb1, sV + (kk * 16 + v_ld_row) * STRIDE_D + j * 8);
                    mma_m16n8k16_f32_f16(
                        o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                        p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                        vb0, vb1,
                        o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
                }
            }
        }
    }

    float inv0 = 1.0f / fmaxf(l0, 1e-20f);
    float inv1 = 1.0f / fmaxf(l1, 1e-20f);
    if (gt0 >= 0) {
        size_t oo = (size_t)gt0 * C + h_off;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            *reinterpret_cast<uint32_t*>(out + oo + j * 8 + t_grp * 2) = pack_f2_h2(o_acc[j][0] * inv0, o_acc[j][1] * inv0);
    }
    if (gt1 >= 0) {
        size_t oo = (size_t)gt1 * C + h_off;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            *reinterpret_cast<uint32_t*>(out + oo + j * 8 + t_grp * 2) = pack_f2_h2(o_acc[j][2] * inv1, o_acc[j][3] * inv1);
    }
#endif
}

// =========================================================================
// 5. TENSOR CORE DAVIT CHANNEL GROUP ATTENTION (Cg = 32)
// =========================================================================
// Grid: (splits, G, 1), 128 threads = 4 warps (2x2 grid of 16x16 covering 32x32!)
extern "C" __global__ void fl_davit_chan_qk_split(
    const __half* __restrict__ qkv,  // [N, 3*C]
    const float* __restrict__ bias,  // [3*C]
    float* __restrict__ partials,    // [G, splits, 32, 32]
    ChanAttnParams p)
{
#if TF_HAS_MMA_SM75
    int split = (int)blockIdx.x, g = (int)blockIdx.y;
    if (split >= p.splits || g >= p.G) return;

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int t_grp = lane & 3;
    int sg_r = warp >> 1; // 0 or 1 (rows sg_r*16..+15)
    int sg_c = warp & 1;  // 0 or 1 (cols sg_c*16..+15)

    int chunk = ((p.N + p.splits - 1) / p.splits);
    chunk = ((chunk + 31) / 32) * 32;
    int n_start = split * chunk;
    int n_end   = min(n_start + chunk, p.N);

    int C = p.C, C3 = 3 * C;
    int g_off = g * 32;
    int my_c4 = (tid & 7) << 2;
    int my_r0 = tid >> 3;
    float4 bq_loc = *reinterpret_cast<const float4*>(bias + g_off + my_c4);
    float4 bk_loc = *reinterpret_cast<const float4*>(bias + C + g_off + my_c4);

    constexpr int STRIDE = 40;
    __shared__ __half sQ[32 * STRIDE];
    __shared__ __half sK[32 * STRIDE];

    float acc[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) { acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f; }

    for (int n0 = n_start; n0 < n_end; n0 += 32) {
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int r = my_r0 + step * 16;
            int gn = n0 + r;
            uint2 qu = make_uint2(0u, 0u), ku = make_uint2(0u, 0u);
            if (gn < n_end) {
                size_t row = (size_t)gn * C3 + g_off + my_c4;
                float4 qf = half4_u2_to_float4(*reinterpret_cast<const uint2*>(qkv + row));
                float4 kf = half4_u2_to_float4(*reinterpret_cast<const uint2*>(qkv + row + C));
                qf.x += bq_loc.x; qf.y += bq_loc.y; qf.z += bq_loc.z; qf.w += bq_loc.w;
                kf.x += bk_loc.x; kf.y += bk_loc.y; kf.z += bk_loc.z; kf.w += bk_loc.w;
                qu = float4_to_half4_u2(qf);
                ku = float4_to_half4_u2(kf);
            }
            *reinterpret_cast<uint2*>(sQ + r * STRIDE + my_c4) = qu;
            *reinterpret_cast<uint2*>(sK + r * STRIDE + my_c4) = ku;
        }
        __syncthreads();

        // Compute sQ^T[32, 32] @ sK[32, 32]
        int qr0 = sg_r * 16 + grp;
        int qr1 = qr0 + 8;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k_lo = kk * 16 + t_grp * 2;
            int k_hi = k_lo + 8;
            uint32_t a0 = pack_h_h(sQ[k_lo * STRIDE + qr0], sQ[(k_lo + 1) * STRIDE + qr0]);
            uint32_t a1 = pack_h_h(sQ[k_lo * STRIDE + qr1], sQ[(k_lo + 1) * STRIDE + qr1]);
            uint32_t a2 = pack_h_h(sQ[k_hi * STRIDE + qr0], sQ[(k_hi + 1) * STRIDE + qr0]);
            uint32_t a3 = pack_h_h(sQ[k_hi * STRIDE + qr1], sQ[(k_hi + 1) * STRIDE + qr1]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int kc = sg_c * 16 + nt * 8 + grp;
                uint32_t b0 = pack_h_h(sK[k_lo * STRIDE + kc], sK[(k_lo + 1) * STRIDE + kc]);
                uint32_t b1 = pack_h_h(sK[k_hi * STRIDE + kc], sK[(k_hi + 1) * STRIDE + kc]);
                mma_m16n8k16_f32_f16(
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
            }
        }
        __syncthreads();
    }

    float* dst = partials + ((size_t)g * p.splits + split) * 1024;
    int r0 = sg_r * 16 + grp;
    int r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int c0 = sg_c * 16 + nt * 8 + t_grp * 2;
        dst[r0 * 32 + c0]     = acc[nt][0];
        dst[r0 * 32 + c0 + 1] = acc[nt][1];
        dst[r1 * 32 + c0]     = acc[nt][2];
        dst[r1 * 32 + c0 + 1] = acc[nt][3];
    }
#endif
}

// Grid: (G, 1, 1), 128 threads = 4 warps (8 rows/warp, lane = col 0..31)
extern "C" __global__ void fl_davit_chan_softmax(
    const float* __restrict__ partials,
    __half* __restrict__ attn,
    ChanAttnParams p)
{
    int g = (int)blockIdx.x;
    if (g >= p.G) return;
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int c = tid & 31;
    const float* src = partials + (size_t)g * p.splits * 1024;
    __half* dst = attn + (size_t)g * 1024;

    for (int r = warp * 8; r < warp * 8 + 8; ++r) {
        float acc = 0.0f;
        for (int s = 0; s < p.splits; ++s) acc += src[s * 1024 + r * 32 + c];
        float val = acc * p.scale;
        float rmax = warp_max(val);
        float ev = expf(clampf(val - rmax, -80.0f, 0.0f));
        float rsum = warp_sum(ev);
        dst[r * 32 + c] = __float2half(rsum > 0.0f ? (ev / rsum) : 0.0f);
    }
}

// Grid: (ceil(N/64), G, 1), 128 threads = 4 warps (16 tokens/warp x 32 channels!)
// Out[n0..n0+63, g*32..+31] = V[n0..n0+63, g*32..+31] @ attn[g, 32, 32]^T
extern "C" __global__ void fl_davit_chan_apply(
    const __half* __restrict__ qkv,
    const float* __restrict__ bias,
    const __half* __restrict__ attn,
    __half* __restrict__ out,
    ChanAttnParams p)
{
#if TF_HAS_MMA_SM75
    int n0 = (int)blockIdx.x * 64;
    int g  = (int)blockIdx.y;
    if (n0 >= p.N || g >= p.G) return;

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int t_grp = lane & 3;

    int C = p.C, C3 = 3 * C;
    int g_off = g * 32;
    constexpr int STRIDE = 40;
    __shared__ __half sA[32 * STRIDE];

    const __half* ag = attn + (size_t)g * 1024;
    for (int idx = tid; idx < 256; idx += 128) {
        int r = idx >> 3;
        int c4 = (idx & 7) << 2;
        *reinterpret_cast<uint2*>(sA + r * STRIDE + c4) = *reinterpret_cast<const uint2*>(ag + r * 32 + c4);
    }
    __syncthreads();

    int gn0 = n0 + warp * 16 + grp;
    int gn1 = gn0 + 8;
    uint32_t v_reg[2][4];
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        int c_lo = kk * 16 + t_grp * 2;
        int c_hi = c_lo + 8;
        float2 bv_lo = *reinterpret_cast<const float2*>(bias + 2 * C + g_off + c_lo);
        float2 bv_hi = *reinterpret_cast<const float2*>(bias + 2 * C + g_off + c_hi);
        if (gn0 < p.N) {
            size_t ro = (size_t)gn0 * C3 + 2 * C + g_off;
            float2 v0_lo = __half22float2(*reinterpret_cast<const __half2*>(qkv + ro + c_lo));
            float2 v0_hi = __half22float2(*reinterpret_cast<const __half2*>(qkv + ro + c_hi));
            v_reg[kk][0] = pack_f2_h2(v0_lo.x + bv_lo.x, v0_lo.y + bv_lo.y);
            v_reg[kk][2] = pack_f2_h2(v0_hi.x + bv_hi.x, v0_hi.y + bv_hi.y);
        } else { v_reg[kk][0] = 0u; v_reg[kk][2] = 0u; }
        if (gn1 < p.N) {
            size_t ro = (size_t)gn1 * C3 + 2 * C + g_off;
            float2 v1_lo = __half22float2(*reinterpret_cast<const __half2*>(qkv + ro + c_lo));
            float2 v1_hi = __half22float2(*reinterpret_cast<const __half2*>(qkv + ro + c_hi));
            v_reg[kk][1] = pack_f2_h2(v1_lo.x + bv_lo.x, v1_lo.y + bv_lo.y);
            v_reg[kk][3] = pack_f2_h2(v1_hi.x + bv_hi.x, v1_hi.y + bv_hi.y);
        } else { v_reg[kk][1] = 0u; v_reg[kk][3] = 0u; }
    }

    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) { acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f; }

    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        int kb = kk * 16;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int an = nt * 8 + grp;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(sA + an * STRIDE + kb + t_grp * 2);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(sA + an * STRIDE + kb + t_grp * 2 + 8);
            mma_m16n8k16_f32_f16(
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                v_reg[kk][0], v_reg[kk][1], v_reg[kk][2], v_reg[kk][3],
                b0, b1,
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
        }
    }

    if (gn0 < p.N) {
        size_t oo = (size_t)gn0 * C + g_off;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            *reinterpret_cast<uint32_t*>(out + oo + nt * 8 + t_grp * 2) = pack_f2_h2(acc[nt][0], acc[nt][1]);
    }
    if (gn1 < p.N) {
        size_t oo = (size_t)gn1 * C + g_off;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            *reinterpret_cast<uint32_t*>(out + oo + nt * 8 + t_grp * 2) = pack_f2_h2(acc[nt][2], acc[nt][3]);
    }
#endif
}

// =========================================================================
// 6. IMAGE-FEATURE 2D POS EMBED + TEMPORAL EMBED + SPATIAL AVG POOL (577)
// =========================================================================
extern "C" __global__ void fl_img_add_pos_temp(
    float* __restrict__ x,
    const float* __restrict__ col_e,
    const float* __restrict__ row_e,
    const float* __restrict__ temp_e,
    __half* __restrict__ img_577,
    ImgPosParams p)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int N = p.H * p.W;
    if (c >= p.C || t >= N) return;
    int y = t / p.W;
    int xc = t - y * p.W;
    int half_c = p.C >> 1;
    float pe = (c < half_c) ? col_e[xc * half_c + c] : row_e[y * half_c + (c - half_c)];
    float v = x[(size_t)t * p.C + c] + pe + temp_e[c];
    x[(size_t)t * p.C + c] = v;
    img_577[(size_t)(t + 1) * p.C + c] = __float2half(v);
}

extern "C" __global__ void fl_img_spatial_mean(
    const float* __restrict__ x,
    __half* __restrict__ img_577,
    ImgPosParams p)
{
    int c = (int)blockIdx.x;
    if (c >= p.C) return;
    int tid = (int)threadIdx.x;
    int N = p.H * p.W;
    float sum = 0.0f;
    for (int t = tid; t < N; t += 128) sum += x[(size_t)t * p.C + c];
    sum = warp_sum(sum);
    __shared__ float s_sum[4];
    if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        img_577[c] = __float2half((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / (float)N);
    }
}

// =========================================================================
// 7. MULTIMODAL BART ENCODER (MERGE/EMBED + POST-LN + FLASHATTN-2 + XKV)
// =========================================================================
extern "C" __global__ void fl_enc_merge_embed_ln(
    const float* __restrict__ img_feats,
    const int* __restrict__ prompt_ids,
    const __half* __restrict__ shared_emb,
    const float* __restrict__ enc_pos,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float* __restrict__ dst_res,
    __half* __restrict__ dst_f16,
    MergeEmbedParams p)
{
    int t = (int)blockIdx.x;
    int T = p.n_img + p.n_txt;
    if (t >= T) return;
    int tid = (int)threadIdx.x;
    int D = p.D;
    int D4 = D >> 2;
    int tok = (t >= p.n_img) ? prompt_ids[t - p.n_img] : 0;
    const float4* ep4  = reinterpret_cast<const float4*>(enc_pos + (size_t)t * D);
    const float4* img4 = reinterpret_cast<const float4*>(img_feats + (size_t)t * D);
    const uint2*  emb4 = reinterpret_cast<const uint2*>(shared_emb + (size_t)tok * D);
    float4*       dr4  = reinterpret_cast<float4*>(dst_res + (size_t)t * D);
    uint2*        df4  = reinterpret_cast<uint2*>(dst_f16 + (size_t)t * D);
    const float4* lw4  = reinterpret_cast<const float4*>(ln_w);
    const float4* lb4  = reinterpret_cast<const float4*>(ln_b);

    auto load_elem4 = [&](int i) -> float4 {
        float4 base = (t < p.n_img) ? img4[i] : half4_u2_to_float4(emb4[i]);
        float4 pos  = ep4[i];
        return make_float4(base.x + pos.x, base.y + pos.y, base.z + pos.z, base.w + pos.w);
    };

    // Explicit scalar float4 registers (0 B stack frame! Covers D <= 1024 in 1 pass!)
    float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sum = 0.0f, sum2 = 0.0f;
    if (tid < D4) {
        v0 = load_elem4(tid);
        sum  += v0.x + v0.y + v0.z + v0.w;
        sum2 += v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w;
    }
    if (tid + 128 < D4) {
        v1 = load_elem4(tid + 128);
        sum  += v1.x + v1.y + v1.z + v1.w;
        sum2 += v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    }
    for (int i = tid + 256; i < D4; i += 128) {
        float4 v = load_elem4(i);
        dr4[i] = v;
        sum  += v.x + v.y + v.z + v.w;
        sum2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float s_sum[4], s_sum2[4], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    if ((tid & 31) == 0) { s_sum[tid >> 5] = sum; s_sum2[tid >> 5] = sum2; }
    __syncthreads();
    if (tid == 0) {
        float ts = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        float ts2 = s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3];
        float mean = ts / (float)D;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)D - mean * mean, 0.0f) + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    auto store_out = [&](int i, float4 v) {
        float4 w = lw4[i], b = lb4[i];
        float4 y = make_float4(
            (v.x - mean) * inv * w.x + b.x,
            (v.y - mean) * inv * w.y + b.y,
            (v.z - mean) * inv * w.z + b.z,
            (v.w - mean) * inv * w.w + b.w);
        dr4[i] = y;
        df4[i] = float4_to_half4_u2(y);
    };
    if (tid < D4) store_out(tid, v0);
    if (tid + 128 < D4) store_out(tid + 128, v1);
    for (int i = tid + 256; i < D4; i += 128) store_out(i, dr4[i]);
}

extern "C" __global__ void fl_enc_add_bias_ln_f32_f16(
    float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ out_f16,
    ConvPostParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x;
    int D = p.D;
    int D4 = D >> 2;
    float4*       xr4 = reinterpret_cast<float4*>(x + (size_t)row * D);
    uint2*        yr4 = reinterpret_cast<uint2*>(out_f16 + (size_t)row * D);
    const float4* b4  = reinterpret_cast<const float4*>(bias);
    const float4* lw4 = reinterpret_cast<const float4*>(ln_w);
    const float4* lb4 = reinterpret_cast<const float4*>(ln_b);

    float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sum = 0.0f, sum2 = 0.0f;
    if (tid < D4) {
        float4 xv = xr4[tid], bv = b4[tid];
        v0 = make_float4(xv.x + bv.x, xv.y + bv.y, xv.z + bv.z, xv.w + bv.w);
        sum  += v0.x + v0.y + v0.z + v0.w;
        sum2 += v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w;
    }
    if (tid + 128 < D4) {
        float4 xv = xr4[tid + 128], bv = b4[tid + 128];
        v1 = make_float4(xv.x + bv.x, xv.y + bv.y, xv.z + bv.z, xv.w + bv.w);
        sum  += v1.x + v1.y + v1.z + v1.w;
        sum2 += v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    }
    for (int i = tid + 256; i < D4; i += 128) {
        float4 xv = xr4[i], bv = b4[i];
        float4 v = make_float4(xv.x + bv.x, xv.y + bv.y, xv.z + bv.z, xv.w + bv.w);
        xr4[i] = v;
        sum  += v.x + v.y + v.z + v.w;
        sum2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float s_sum[4], s_sum2[4], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    if ((tid & 31) == 0) { s_sum[tid >> 5] = sum; s_sum2[tid >> 5] = sum2; }
    __syncthreads();
    if (tid == 0) {
        float ts = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        float ts2 = s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3];
        float mean = ts / (float)D;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)D - mean * mean, 0.0f) + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    auto store_out = [&](int i, float4 v) {
        float4 w = lw4[i], b = lb4[i];
        float4 y = make_float4(
            (v.x - mean) * inv * w.x + b.x,
            (v.y - mean) * inv * w.y + b.y,
            (v.z - mean) * inv * w.z + b.z,
            (v.w - mean) * inv * w.w + b.w);
        xr4[i] = y;
        yr4[i] = float4_to_half4_u2(y);
    };
    if (tid < D4) store_out(tid, v0);
    if (tid + 128 < D4) store_out(tid + 128, v1);
    for (int i = tid + 256; i < D4; i += 128) store_out(i, xr4[i]);
}

// Fused QKV-Bias Tensor Core FlashAttention-2 for BART Encoder (Dh=64, BM=64, BN=32, 9.2 KB SRAM!)
// Upgraded: ldmatrix.x2 + ldmatrix.x2.trans (drops regs 166 -> <=128!), 3-phase mask-free interior, ex2.ftz!
extern "C" __global__ void fl_enc_flash_attn_d64(
    const __half* __restrict__ QKV,
    const float* __restrict__ qkv_bias,
    __half* __restrict__ Out,
    FlashAttnParams p)
{
#if TF_HAS_MMA_SM75
    int q0 = (int)blockIdx.x * 64;
    int h  = (int)blockIdx.y;
    int T  = p.T;
    if (q0 >= T || h >= p.H) return;

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int t_grp = lane & 3;

    int D = p.D;
    int C3 = 3 * D;
    int h_off = h * 64;
    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale = p.scale * LOG2E;

    int gq0 = q0 + warp * 16 + grp;
    int gq1 = gq0 + 8;
    uint32_t q_reg[4][4];
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        int c_lo = kk * 16 + t_grp * 2;
        int c_hi = c_lo + 8;
        float2 bq_lo = *reinterpret_cast<const float2*>(qkv_bias + h_off + c_lo);
        float2 bq_hi = *reinterpret_cast<const float2*>(qkv_bias + h_off + c_hi);
        if (gq0 < T) {
            size_t ro = (size_t)gq0 * C3 + h_off;
            float2 q0_lo = __half22float2(*reinterpret_cast<const __half2*>(QKV + ro + c_lo));
            float2 q0_hi = __half22float2(*reinterpret_cast<const __half2*>(QKV + ro + c_hi));
            q_reg[kk][0] = pack_f2_h2((q0_lo.x + bq_lo.x) * q_scale, (q0_lo.y + bq_lo.y) * q_scale);
            q_reg[kk][2] = pack_f2_h2((q0_hi.x + bq_hi.x) * q_scale, (q0_hi.y + bq_hi.y) * q_scale);
        } else { q_reg[kk][0] = 0u; q_reg[kk][2] = 0u; }
        if (gq1 < T) {
            size_t ro = (size_t)gq1 * C3 + h_off;
            float2 q1_lo = __half22float2(*reinterpret_cast<const __half2*>(QKV + ro + c_lo));
            float2 q1_hi = __half22float2(*reinterpret_cast<const __half2*>(QKV + ro + c_hi));
            q_reg[kk][1] = pack_f2_h2((q1_lo.x + bq_lo.x) * q_scale, (q1_lo.y + bq_lo.y) * q_scale);
            q_reg[kk][3] = pack_f2_h2((q1_hi.x + bq_hi.x) * q_scale, (q1_hi.y + bq_hi.y) * q_scale);
        } else { q_reg[kk][1] = 0u; q_reg[kk][3] = 0u; }
    }

    int my_c4 = (tid & 15) << 2;
    int my_r0 = tid >> 4;
    float4 bk_loc = *reinterpret_cast<const float4*>(qkv_bias + D + h_off + my_c4);
    float4 bv_loc = *reinterpret_cast<const float4*>(qkv_bias + 2 * D + h_off + my_c4);

    constexpr int K_STRIDE = 72;
    __shared__ __align__(16) __half sK[32 * K_STRIDE];
    __shared__ __align__(16) __half sV[32 * K_STRIDE];

    float o_acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f; }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;

    // Phase 1 & 2: Mask-free interior tiles (k0 + 32 <= T)
    int k_full_end = (T & ~31);
    for (int k0 = 0; k0 < k_full_end; k0 += 32) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int r = my_r0 + step * 8;
            size_t ro = (size_t)(k0 + r) * C3 + h_off + my_c4;
            float4 kf = half4_u2_to_float4(tf_ld_cs_u2(QKV + ro + D));
            float4 vf = half4_u2_to_float4(tf_ld_cs_u2(QKV + ro + 2 * D));
            kf.x += bk_loc.x; kf.y += bk_loc.y; kf.z += bk_loc.z; kf.w += bk_loc.w;
            vf.x += bv_loc.x; vf.y += bv_loc.y; vf.z += bv_loc.z; vf.w += bv_loc.w;
            *reinterpret_cast<uint2*>(sK + r * K_STRIDE + my_c4) = float4_to_half4_u2(kf);
            *reinterpret_cast<uint2*>(sV + r * K_STRIDE + my_c4) = float4_to_half4_u2(vf);
        }
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f; }
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK + (nt * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                mma_m16n8k16_f32_f16(
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                    q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                    b0, b1,
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
            }
        }

        float mb0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                          fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
        float mb1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                          fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1)); mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1)); mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        if (k0 == 0) {
            m0 = mb0; m1 = mb1; l0 = 0.0f; l1 = 0.0f;
        } else {
            if (mb0 > m0) {
                float a0 = tf_ex2_ftz(fmaxf(m0 - mb0, -115.0f));
                #pragma unroll
                for (int j = 0; j < 8; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
                l0 *= a0; m0 = mb0;
            }
            if (mb1 > m1) {
                float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
                #pragma unroll
                for (int j = 0; j < 8; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
                l1 *= a1; m1 = mb1;
            }
        }

        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p0 = tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f));
            float p1 = tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f));
            float p2 = tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f));
            float p3 = tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f));
            lb0 += p0 + p1; lb1 += p2 + p3;
            p_reg[nt >> 1][(nt & 1) * 2 + 0] = pack_f2_h2(p0, p1);
            p_reg[nt >> 1][(nt & 1) * 2 + 1] = pack_f2_h2(p2, p3);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t vb0, vb1;
                tf_ldmatrix_x2_trans(vb0, vb1, sV + (kk * 16 + v_ld_row) * K_STRIDE + j * 8);
                mma_m16n8k16_f32_f16(
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
            }
        }
        __syncthreads();
    }

    // Phase 3: Boundary tail tile (k_full_end .. T - 1)
    if (k_full_end < T) {
        int k0 = k_full_end;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int r = my_r0 + step * 8;
            int gk = k0 + r;
            uint2 ku = make_uint2(0u, 0u), vu = make_uint2(0u, 0u);
            if (gk < T) {
                size_t ro = (size_t)gk * C3 + h_off + my_c4;
                float4 kf = half4_u2_to_float4(tf_ld_cs_u2(QKV + ro + D));
                float4 vf = half4_u2_to_float4(tf_ld_cs_u2(QKV + ro + 2 * D));
                kf.x += bk_loc.x; kf.y += bk_loc.y; kf.z += bk_loc.z; kf.w += bk_loc.w;
                vf.x += bv_loc.x; vf.y += bv_loc.y; vf.z += bv_loc.z; vf.w += bv_loc.w;
                ku = float4_to_half4_u2(kf);
                vu = float4_to_half4_u2(vf);
            }
            *reinterpret_cast<uint2*>(sK + r * K_STRIDE + my_c4) = ku;
            *reinterpret_cast<uint2*>(sV + r * K_STRIDE + my_c4) = vu;
        }
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f; }
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK + (nt * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                mma_m16n8k16_f32_f16(
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                    q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                    b0, b1,
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
            }
        }

        float mb0 = -INFINITY, mb1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int gk0 = k0 + nt * 8 + t_grp * 2;
            if (gk0 >= T)     { s_acc[nt][0] = -INFINITY; s_acc[nt][2] = -INFINITY; }
            if (gk0 + 1 >= T) { s_acc[nt][1] = -INFINITY; s_acc[nt][3] = -INFINITY; }
            mb0 = fmaxf(mb0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            mb1 = fmaxf(mb1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1)); mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1)); mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        if (m0 == -INFINITY) { m0 = mb0; l0 = 0.0f; }
        else if (mb0 > m0) {
            float a0 = tf_ex2_ftz(fmaxf(m0 - mb0, -115.0f));
            #pragma unroll
            for (int j = 0; j < 8; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
            l0 *= a0; m0 = mb0;
        }
        if (m1 == -INFINITY) { m1 = mb1; l1 = 0.0f; }
        else if (mb1 > m1) {
            float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
            #pragma unroll
            for (int j = 0; j < 8; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
            l1 *= a1; m1 = mb1;
        }

        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int gk0 = k0 + nt * 8 + t_grp * 2;
            bool ok0 = (gk0 < T), ok1 = (gk0 + 1 < T);
            float p0 = (ok0 && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f)) : 0.0f;
            float p1 = (ok1 && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f)) : 0.0f;
            float p2 = (ok0 && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f)) : 0.0f;
            float p3 = (ok1 && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f)) : 0.0f;
            lb0 += p0 + p1; lb1 += p2 + p3;
            p_reg[nt >> 1][(nt & 1) * 2 + 0] = pack_f2_h2(p0, p1);
            p_reg[nt >> 1][(nt & 1) * 2 + 1] = pack_f2_h2(p2, p3);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t vb0, vb1;
                tf_ldmatrix_x2_trans(vb0, vb1, sV + (kk * 16 + v_ld_row) * K_STRIDE + j * 8);
                mma_m16n8k16_f32_f16(
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
            }
        }
    }

    float inv0 = 1.0f / fmaxf(l0, 1e-20f);
    float inv1 = 1.0f / fmaxf(l1, 1e-20f);
    if (gq0 < T) {
        size_t oo = (size_t)gq0 * D + h_off;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            *reinterpret_cast<uint32_t*>(Out + oo + j * 8 + t_grp * 2) = pack_f2_h2(o_acc[j][0] * inv0, o_acc[j][1] * inv0);
    }
    if (gq1 < T) {
        size_t oo = (size_t)gq1 * D + h_off;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            *reinterpret_cast<uint32_t*>(Out + oo + j * 8 + t_grp * 2) = pack_f2_h2(o_acc[j][2] * inv1, o_acc[j][3] * inv1);
    }
#endif
}

// Precomputed Cross-Attention xK, xV split (FP16 & Q8_g32)
extern "C" __global__ void fl_xkv_split_f16(
    const __half* __restrict__ xkv,
    const float* __restrict__ bias,
    __half* __restrict__ xK,
    __half* __restrict__ xV,
    EncQkvParams p)
{
    int d4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int t  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int h  = (int)(blockIdx.z * blockDim.z + threadIdx.z);
    if (d4 >= p.Dh || t >= p.T || h >= p.H) return;
    int D = p.D;
    int flat_d = h * p.Dh + d4;
    const __half* row = xkv + (size_t)t * (2 * D);
    size_t dst_off = ((size_t)h * p.T + t) * p.Dh + d4;

    float4 kf = half4_u2_to_float4(*reinterpret_cast<const uint2*>(row + flat_d));
    float4 kb = *reinterpret_cast<const float4*>(bias + flat_d);
    float4 vf = half4_u2_to_float4(*reinterpret_cast<const uint2*>(row + D + flat_d));
    float4 vb = *reinterpret_cast<const float4*>(bias + D + flat_d);
    *reinterpret_cast<uint2*>(xK + dst_off) = float4_to_half4_u2(make_float4(kf.x + kb.x, kf.y + kb.y, kf.z + kb.z, kf.w + kb.w));
    *reinterpret_cast<uint2*>(xV + dst_off) = float4_to_half4_u2(make_float4(vf.x + vb.x, vf.y + vb.y, vf.z + vb.z, vf.w + vb.w));
}

extern "C" __global__ void fl_xkv_split_q8(
    const __half* __restrict__ xkv,
    const float* __restrict__ bias,
    int8_t* __restrict__ xK_q,
    __half* __restrict__ xK_s,
    int8_t* __restrict__ xV_q,
    __half* __restrict__ xV_s,
    EncQkvParams p)
{
    int t = (int)blockIdx.x, h = (int)blockIdx.y;
    if (t >= p.T || h >= p.H) return;
    int d = (int)threadIdx.x;
    int g = d >> 5;
    int lane = d & 31;
    int D = p.D;
    int flat_d = h * p.Dh + d;
    const __half* row = xkv + (size_t)t * (2 * D);

    float kv = (d < p.Dh) ? (__half2float(row[flat_d]) + bias[flat_d]) : 0.0f;
    float vv = (d < p.Dh) ? (__half2float(row[D + flat_d]) + bias[D + flat_d]) : 0.0f;

    float kmax = fmaxf(warp_max(fabsf(kv)), 1e-8f);
    float vmax = fmaxf(warp_max(fabsf(vv)), 1e-8f);
    float ks = kmax / 127.0f;
    float vs = vmax / 127.0f;

    size_t base = ((size_t)h * p.T + t) * p.Dh;
    size_t sbase = ((size_t)h * p.T + t) * 2 + g;
    if (d < p.Dh) {
        xK_q[base + d] = (int8_t)clampf(rintf(kv / ks), -127.0f, 127.0f);
        xV_q[base + d] = (int8_t)clampf(rintf(vv / vs), -127.0f, 127.0f);
    }
    if (lane == 0) {
        xK_s[sbase] = __float2half(ks);
        xV_s[sbase] = __float2half(vs);
    }
}
