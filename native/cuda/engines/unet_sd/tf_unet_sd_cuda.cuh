// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA UNet (SD 1.5 / SDXL / ControlNet) & VAE Decoder Kernels (tf_unet_sd_cuda.cuh)
// Reuses shared tf_cnn_core.cuh (NHWC Conv2d im2col, GroupNorm+SiLU, LayerNorm, Upsample2x, Concat).

#include "tf_cnn_core.cuh"

// Diffusers-exact sinusoidal timestep embedding: [B] -> [B, D] FP32 (cos first, sin second)
extern "C" __global__ void unet_sin_embed_f32(
    const float* __restrict__ timesteps,
    float* __restrict__ out,
    int B, int D, float max_period)
{
    int half = D >> 1;
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int b = (int)blockIdx.y;
    if (i >= half || b >= B) return;
    float freq = expf(-logf(max_period) * (float)i / (float)half);
    float arg = timesteps[b] * freq;
    float s, c;
    __sincosf(arg, &s, &c);
    out[(size_t)b * D + i] = c;
    out[(size_t)b * D + half + i] = s;
}

// Broadcast-add projected timestep embedding [B, C] + bias[C] onto NHWC [B, HW, C]
// Vectorized float4 when (C & 3) == 0 (caller launches gx = ((C>>2) + 63)/64).
extern "C" __global__ void unet_add_temb_f32(
    float* __restrict__ x,
    const float* __restrict__ temb,
    const float* __restrict__ bias,
    int B, int HW, int C)
{
    int M = B * HW;
    if ((C & 3) == 0) {
        int C4 = C >> 2;
        int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
        if (c4 >= C4) return;
        float4 bv = bias ? reinterpret_cast<const float4*>(bias)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4* x4 = reinterpret_cast<float4*>(x);
        const float4* t4 = reinterpret_cast<const float4*>(temb);
        for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M; row += (int)(gridDim.y * blockDim.y)) {
            int b = row / HW;
            float4 tv = t4[(size_t)b * C4 + c4];
            size_t idx = (size_t)row * C4 + c4;
            float4 xv = x4[idx];
            xv.x += tv.x + bv.x; xv.y += tv.y + bv.y;
            xv.z += tv.z + bv.z; xv.w += tv.w + bv.w;
            x4[idx] = xv;
        }
        return;
    }
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    float bv = bias ? bias[c] : 0.0f;
    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M; row += (int)(gridDim.y * blockDim.y)) {
        int b = row / HW;
        x[(size_t)row * C + c] += temb[(size_t)b * C + c] + bv;
    }
}

// GEGLU for Diffusers SpatialTransformer: in [M, 2*N] FP16 + bias[2*N] -> out [M, N] FP16
// Diffusers order: x, gate = chunk(2) -> x * gelu(gate)
// Vectorized 128-bit uint4 (8 halves/thread) when (N & 7) == 0 (caller launches gx = ((N>>3) + 63)/64).
extern "C" __global__ void unet_geglu_f16(
    const __half* __restrict__ in_x,
    const float* __restrict__ bias,
    __half* __restrict__ out_x,
    int M, int N)
{
    if ((N & 7) == 0) {
        int c8 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 8;
        if (c8 >= N) return;
        float4 bx0 = bias ? *reinterpret_cast<const float4*>(bias + c8) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 bx1 = bias ? *reinterpret_cast<const float4*>(bias + c8 + 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 bg0 = bias ? *reinterpret_cast<const float4*>(bias + N + c8) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 bg1 = bias ? *reinterpret_cast<const float4*>(bias + N + c8 + 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
            size_t base = (size_t)m * (size_t)(2 * N);
            uint4 rx = *reinterpret_cast<const uint4*>(in_x + base + c8);
            uint4 rg = *reinterpret_cast<const uint4*>(in_x + base + N + c8);
            float4 x0 = tf_unpack_half4_u2(make_uint2(rx.x, rx.y));
            float4 x1 = tf_unpack_half4_u2(make_uint2(rx.z, rx.w));
            float4 g0 = tf_unpack_half4_u2(make_uint2(rg.x, rg.y));
            float4 g1 = tf_unpack_half4_u2(make_uint2(rg.z, rg.w));
            float4 o0 = make_float4(
                (x0.x + bx0.x) * tf_geluf(g0.x + bg0.x),
                (x0.y + bx0.y) * tf_geluf(g0.y + bg0.y),
                (x0.z + bx0.z) * tf_geluf(g0.z + bg0.z),
                (x0.w + bx0.w) * tf_geluf(g0.w + bg0.w));
            float4 o1 = make_float4(
                (x1.x + bx1.x) * tf_geluf(g1.x + bg1.x),
                (x1.y + bx1.y) * tf_geluf(g1.y + bg1.y),
                (x1.z + bx1.z) * tf_geluf(g1.z + bg1.z),
                (x1.w + bx1.w) * tf_geluf(g1.w + bg1.w));
            uint2 u0 = tf_pack_float4_u2(o0);
            uint2 u1 = tf_pack_float4_u2(o1);
            *reinterpret_cast<uint4*>(out_x + (size_t)m * N + c8) = make_uint4(u0.x, u0.y, u1.x, u1.y);
        }
        return;
    }
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= N) return;
    float bx = bias ? bias[c] : 0.0f;
    float bg = bias ? bias[N + c] : 0.0f;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        size_t base = (size_t)m * (size_t)(2 * N);
        float x = __half2float(in_x[base + c]) + bx;
        float g = __half2float(in_x[base + N + c]) + bg;
        out_x[(size_t)m * N + c] = __float2half(x * tf_geluf(g));
    }
}

// Row-wise softmax [M, N] FP32 -> FP16 times out_scale. cnn_softmax_f32_to_f16 with one more factor: with N above 4096
// most probabilities are below the smallest normal FP16 number, and out_scale lifts them out of that range.
extern "C" __global__ void unet_softmax_scaled_f32_to_f16(
    const float* __restrict__ src, __half* __restrict__ dst, int M, int N, float scale, float out_scale)
{
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const float* row = src + (size_t)m * N;
    __half* out = dst + (size_t)m * N;
    __shared__ float sm[32], s_val;
    float mx = -INFINITY;
    for (int i = tid; i < N; i += tpg) mx = fmaxf(mx, row[i]);
    mx = tf_warp_max(mx);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) sm[wid] = mx;
    __syncthreads();
    if (tid == 0) {
        float g = sm[0];
        for (int j = 1; j < nw; ++j) g = fmaxf(g, sm[j]);
        s_val = g;
    }
    __syncthreads();
    float gmx = s_val, sum = 0.0f;
    for (int i = tid; i < N; i += tpg) sum += tf_expf((row[i] - gmx) * scale);
    sum = tf_warp_sum(sum);
    if ((tid & 31) == 0) sm[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float g = 0.0f;
        for (int j = 0; j < nw; ++j) g += sm[j];
        s_val = out_scale / fmaxf(g, 1e-20f);
    }
    __syncthreads();
    float inv = s_val;
    for (int i = tid; i < N; i += tpg) out[i] = __float2half(tf_expf((row[i] - gmx) * scale) * inv);
}

// Add FP16 bias in-place on [M, D] (for Q/K/V when bias is present, e.g. VAE mid attn)
extern "C" __global__ void unet_add_bias_f16(
    __half* __restrict__ x, const float* __restrict__ b, int M, int D)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        size_t idx = (size_t)m * D + d;
        x[idx] = __float2half(__half2float(x[idx]) + b[d]);
    }
}

extern "C" __global__ void unet_add_vec_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] += src[i];
}

// NCHW [B, C, H, W] -> NHWC [B, H, W, C] FP32 (from FP32 or FP16)
extern "C" __global__ void unet_nchw_to_nhwc_f32(
    const float* __restrict__ src, float* __restrict__ dst, int B, int C, int H, int W)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int tot = B * C * H * W;
    if (idx >= tot) return;
    int w = idx % W;
    int t = idx / W;
    int h = t % H;
    t /= H;
    int c = t % C;
    int b = t / C;
    dst[(((size_t)b * H + h) * W + w) * C + c] = src[idx];
}

extern "C" __global__ void unet_nchw_f16_to_nhwc_f32(
    const __half* __restrict__ src, float* __restrict__ dst, int B, int C, int H, int W)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int tot = B * C * H * W;
    if (idx >= tot) return;
    int w = idx % W;
    int t = idx / W;
    int h = t % H;
    t /= H;
    int c = t % C;
    int b = t / C;
    dst[(((size_t)b * H + h) * W + w) * C + c] = __half2float(src[idx]);
}

// NHWC [B, H, W, C] FP32 -> NCHW [B, C, H, W] (FP32 or FP16)
extern "C" __global__ void unet_nhwc_f32_to_nchw_f32(
    const float* __restrict__ src, float* __restrict__ dst, int B, int C, int H, int W)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int tot = B * C * H * W;
    if (idx >= tot) return;
    int w = idx % W;
    int t = idx / W;
    int h = t % H;
    t /= H;
    int c = t % C;
    int b = t / C;
    dst[idx] = src[(((size_t)b * H + h) * W + w) * C + c];
}

extern "C" __global__ void unet_nhwc_f32_to_nchw_f16(
    const float* __restrict__ src, __half* __restrict__ dst, int B, int C, int H, int W)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int tot = B * C * H * W;
    if (idx >= tot) return;
    int w = idx % W;
    int t = idx / W;
    int h = t % H;
    t /= H;
    int c = t % C;
    int b = t / C;
    dst[idx] = __float2half(src[(((size_t)b * H + h) * W + w) * C + c]);
}

// Add NCHW residual (ControlNet down/mid) onto NHWC FP32 tensor in-place
extern "C" __global__ void unet_add_nchw_to_nhwc_f32(
    float* __restrict__ dst_nhwc, const float* __restrict__ res_nchw, int B, int C, int H, int W)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int tot = B * C * H * W;
    if (idx >= tot) return;
    int w = idx % W;
    int t = idx / W;
    int h = t % H;
    t /= H;
    int c = t % C;
    int b = t / C;
    dst_nhwc[(((size_t)b * H + h) * W + w) * C + c] += res_nchw[idx];
}

extern "C" __global__ void unet_add_nchw_f16_to_nhwc_f32(
    float* __restrict__ dst_nhwc, const __half* __restrict__ res_nchw, int B, int C, int H, int W)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int tot = B * C * H * W;
    if (idx >= tot) return;
    int w = idx % W;
    int t = idx / W;
    int h = t % H;
    t /= H;
    int c = t % C;
    int b = t / C;
    dst_nhwc[(((size_t)b * H + h) * W + w) * C + c] += __half2float(res_nchw[idx]);
}

extern "C" __global__ void unet_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = __half2float(src[i]);
}

// Row-strip 3x3 stride-1 padding-1 im2col for B=1 NHWC [H, W, C] -> [strip_h * W, 9 * C] FP16.
// Zero-seam exact halo read caps im2col scratch <= 128 MiB even at 1024x1024 VAE decode!
extern "C" __global__ void unet_im2col_strip_f32_to_f16(
    const float* __restrict__ src, __half* __restrict__ col,
    int H, int W, int C, int h0, int strip_h)
{
    int k_idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int K = 9 * C;
    int M = strip_h * W;
    if (k_idx >= K) return;
    int c = k_idx % C;
    int kw_kh = k_idx / C;
    int kh = kw_kh / 3;
    int kw = kw_kh % 3;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        int oh = h0 + m / W;
        int ow = m % W;
        int ih = oh + kh - 1;
        int iw = ow + kw - 1;
        float v = (ih >= 0 && ih < H && iw >= 0 && iw < W)
            ? src[((size_t)ih * W + iw) * C + c]
            : 0.0f;
        col[(size_t)m * K + k_idx] = __float2half(v);
    }
}

extern "C" __global__ void unet_im2col_strip_f16_to_f16(
    const __half* __restrict__ src, __half* __restrict__ col,
    int H, int W, int C, int h0, int strip_h)
{
    int M = strip_h * W;
    if ((C & 7) == 0) {
        int k8 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
        int C8 = C >> 3;
        int K8 = 9 * C8;
        if (k8 >= K8) return;
        int c8 = k8 % C8;
        int kw_kh = k8 / C8;
        int kh = kw_kh / 3;
        int kw = kw_kh % 3;
        uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
            int oh = h0 + m / W;
            int ow = m % W;
            int ih = oh + kh - 1;
            int iw = ow + kw - 1;
            uint4 v = (ih >= 0 && ih < H && iw >= 0 && iw < W)
                ? reinterpret_cast<const uint4*>(src)[((size_t)ih * W + iw) * C8 + c8]
                : zero4;
            reinterpret_cast<uint4*>(col)[(size_t)m * K8 + k8] = v;
        }
        return;
    }
    int k4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int C4 = C >> 2;
    int K4 = 9 * C4;
    if (k4 >= K4) return;
    int c4 = k4 % C4;
    int kw_kh = k4 / C4;
    int kh = kw_kh / 3;
    int kw = kw_kh % 3;
    uint2 zero2 = make_uint2(0u, 0u);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        int oh = h0 + m / W;
        int ow = m % W;
        int ih = oh + kh - 1;
        int iw = ow + kw - 1;
        uint2 v = (ih >= 0 && ih < H && iw >= 0 && iw < W)
            ? reinterpret_cast<const uint2*>(src)[((size_t)ih * W + iw) * C4 + c4]
            : zero2;
        reinterpret_cast<uint2*>(col)[(size_t)m * K4 + k4] = v;
    }
}

// The same from FP32, four channels per thread (C % 4 == 0)
extern "C" __global__ void unet_im2col_strip_vec4_f32_to_f16(
    const float* __restrict__ src, __half* __restrict__ col,
    int H, int W, int C, int h0, int strip_h)
{
    int k4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int C4 = C >> 2;
    int K4 = 9 * C4;
    int M = strip_h * W;
    if (k4 >= K4) return;
    int c4 = k4 % C4;
    int kw_kh = k4 / C4;
    int kh = kw_kh / 3;
    int kw = kw_kh % 3;
    uint2 zero2 = make_uint2(0u, 0u);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        int oh = h0 + m / W;
        int ow = m % W;
        int ih = oh + kh - 1;
        int iw = ow + kw - 1;
        uint2 v = (ih >= 0 && ih < H && iw >= 0 && iw < W)
            ? tf_pack_float4_u2(reinterpret_cast<const float4*>(src)[((size_t)ih * W + iw) * C4 + c4])
            : zero2;
        reinterpret_cast<uint2*>(col)[(size_t)m * K4 + k4] = v;
    }
}

// Fused Nearest2x upsample + row-strip 3x3 stride-1 padding-1 im2col:
// reads FP32 NHWC [H_in, W_in, C] at (ih>>1, iw>>1) -> writes FP16 [strip_h * W_out, 9 * C].
// Bit-for-bit identical to Nearest2x + im2col while eliminating the full-res upsample buffer!
extern "C" __global__ void unet_im2col_up2x_strip_vec4_f32_to_f16(
    const float* __restrict__ src, __half* __restrict__ col,
    int H_in, int W_in, int H_out, int W_out, int C, int h0, int strip_h)
{
    int k4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int C4 = C >> 2;
    int K4 = 9 * C4;
    int M = strip_h * W_out;
    if (k4 >= K4) return;
    int c4 = k4 % C4;
    int kw_kh = k4 / C4;
    int kh = kw_kh / 3;
    int kw = kw_kh % 3;
    uint2 zero2 = make_uint2(0u, 0u);
    const float4* s4 = reinterpret_cast<const float4*>(src);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        int oh = h0 + m / W_out;
        int ow = m % W_out;
        int ih = oh + kh - 1;
        int iw = ow + kw - 1;
        uint2 v = (ih >= 0 && ih < H_out && iw >= 0 && iw < W_out)
            ? tf_pack_float4_u2(s4[((size_t)(ih >> 1) * W_in + (iw >> 1)) * C4 + c4])
            : zero2;
        reinterpret_cast<uint2*>(col)[(size_t)m * K4 + k4] = v;
    }
}

extern "C" __global__ void unet_im2col_up2x_strip_f32_to_f16(
    const float* __restrict__ src, __half* __restrict__ col,
    int H_in, int W_in, int H_out, int W_out, int C, int h0, int strip_h)
{
    int k_idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int K = 9 * C;
    int M = strip_h * W_out;
    if (k_idx >= K) return;
    int c = k_idx % C;
    int kw_kh = k_idx / C;
    int kh = kw_kh / 3;
    int kw = kw_kh % 3;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        int oh = h0 + m / W_out;
        int ow = m % W_out;
        int ih = oh + kh - 1;
        int iw = ow + kw - 1;
        float v = (ih >= 0 && ih < H_out && iw >= 0 && iw < W_out)
            ? src[((size_t)(ih >> 1) * W_in + (iw >> 1)) * C + c]
            : 0.0f;
        col[(size_t)m * K + k_idx] = __float2half(v);
    }
}

// =========================================================================
// Tiled/Blocked Winograd F(2x2, 3x3) for SD VAE Decoder ONLY (#S38)
// Processes strip_th tile-rows [th0 .. th0 + strip_th - 1] inside capped 16 MiB
// scratch with exact zero-seam halo reads (ZERO extra VRAM!).
// =========================================================================
extern "C" __global__ void unet_wino2x2_strip_in_vec4_f16_to_f16(
    const __half* __restrict__ src,
    __half* __restrict__ V_dst,
    int H, int W, int Ci, int th0, int strip_th)
{
    int Ci4 = Ci >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= Ci4) return;
    int nW = (W + 1) >> 1;
    int P_s = strip_th * nW;
    const uint2* s4 = reinterpret_cast<const uint2*>(src);
    uint2* v4 = reinterpret_cast<uint2*>(V_dst);
    size_t plane_stride4 = (size_t)P_s * Ci4;
    auto sub4 = [](float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); };
    auto add4 = [](float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); };
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int p = (int)(blockIdx.y * blockDim.y + threadIdx.y); p < P_s; p += (int)(gridDim.y * blockDim.y)) {
        int lth = p / nW;
        int tx = p - lth * nW;
        int th = th0 + lth;
        int y0 = th * 2 - 1, x0 = tx * 2 - 1;

        float4 t[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int x = x0 + j;
            bool xok = ((unsigned)x < (unsigned)W);
            float4 d0 = (xok && (unsigned)(y0 + 0) < (unsigned)H) ? tf_unpack_half4_u2(s4[((size_t)(y0 + 0) * W + x) * Ci4 + c4]) : z4;
            float4 d1 = (xok && (unsigned)(y0 + 1) < (unsigned)H) ? tf_unpack_half4_u2(s4[((size_t)(y0 + 1) * W + x) * Ci4 + c4]) : z4;
            float4 d2 = (xok && (unsigned)(y0 + 2) < (unsigned)H) ? tf_unpack_half4_u2(s4[((size_t)(y0 + 2) * W + x) * Ci4 + c4]) : z4;
            float4 d3 = (xok && (unsigned)(y0 + 3) < (unsigned)H) ? tf_unpack_half4_u2(s4[((size_t)(y0 + 3) * W + x) * Ci4 + c4]) : z4;
            t[0][j] = sub4(d0, d2);
            t[1][j] = add4(d1, d2);
            t[2][j] = sub4(d2, d1);
            t[3][j] = sub4(d1, d3);
        }
        size_t idx4 = (size_t)p * Ci4 + c4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v4[(size_t)(i * 4 + 0) * plane_stride4 + idx4] = tf_pack_float4_u2(sub4(t[i][0], t[i][2]));
            v4[(size_t)(i * 4 + 1) * plane_stride4 + idx4] = tf_pack_float4_u2(add4(t[i][1], t[i][2]));
            v4[(size_t)(i * 4 + 2) * plane_stride4 + idx4] = tf_pack_float4_u2(sub4(t[i][2], t[i][1]));
            v4[(size_t)(i * 4 + 3) * plane_stride4 + idx4] = tf_pack_float4_u2(sub4(t[i][1], t[i][3]));
        }
    }
}

extern "C" __global__ void unet_wino2x2_strip_in_vec4_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ V_dst,
    int H, int W, int Ci, int th0, int strip_th)
{
    int Ci4 = Ci >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= Ci4) return;
    int nW = (W + 1) >> 1;
    int P_s = strip_th * nW;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    uint2* v4 = reinterpret_cast<uint2*>(V_dst);
    size_t plane_stride4 = (size_t)P_s * Ci4;
    auto sub4 = [](float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); };
    auto add4 = [](float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); };
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int p = (int)(blockIdx.y * blockDim.y + threadIdx.y); p < P_s; p += (int)(gridDim.y * blockDim.y)) {
        int lth = p / nW;
        int tx = p - lth * nW;
        int th = th0 + lth;
        int y0 = th * 2 - 1, x0 = tx * 2 - 1;

        float4 t[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int x = x0 + j;
            bool xok = ((unsigned)x < (unsigned)W);
            float4 d0 = (xok && (unsigned)(y0 + 0) < (unsigned)H) ? s4[((size_t)(y0 + 0) * W + x) * Ci4 + c4] : z4;
            float4 d1 = (xok && (unsigned)(y0 + 1) < (unsigned)H) ? s4[((size_t)(y0 + 1) * W + x) * Ci4 + c4] : z4;
            float4 d2 = (xok && (unsigned)(y0 + 2) < (unsigned)H) ? s4[((size_t)(y0 + 2) * W + x) * Ci4 + c4] : z4;
            float4 d3 = (xok && (unsigned)(y0 + 3) < (unsigned)H) ? s4[((size_t)(y0 + 3) * W + x) * Ci4 + c4] : z4;
            t[0][j] = sub4(d0, d2);
            t[1][j] = add4(d1, d2);
            t[2][j] = sub4(d2, d1);
            t[3][j] = sub4(d1, d3);
        }
        size_t idx4 = (size_t)p * Ci4 + c4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v4[(size_t)(i * 4 + 0) * plane_stride4 + idx4] = tf_pack_float4_u2(sub4(t[i][0], t[i][2]));
            v4[(size_t)(i * 4 + 1) * plane_stride4 + idx4] = tf_pack_float4_u2(add4(t[i][1], t[i][2]));
            v4[(size_t)(i * 4 + 2) * plane_stride4 + idx4] = tf_pack_float4_u2(sub4(t[i][2], t[i][1]));
            v4[(size_t)(i * 4 + 3) * plane_stride4 + idx4] = tf_pack_float4_u2(sub4(t[i][1], t[i][3]));
        }
    }
}

extern "C" __global__ void unet_wino2x2_up2x_strip_in_vec4_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ V_dst,
    int H_in, int W_in, int H_out, int W_out, int Ci, int th0, int strip_th)
{
    int Ci4 = Ci >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= Ci4) return;
    int nW = (W_out + 1) >> 1;
    int P_s = strip_th * nW;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    uint2* v4 = reinterpret_cast<uint2*>(V_dst);
    size_t plane_stride4 = (size_t)P_s * Ci4;
    auto sub4 = [](float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); };
    auto add4 = [](float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); };
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int p = (int)(blockIdx.y * blockDim.y + threadIdx.y); p < P_s; p += (int)(gridDim.y * blockDim.y)) {
        int lth = p / nW;
        int tx = p - lth * nW;
        int th = th0 + lth;
        int y0 = th * 2 - 1, x0 = tx * 2 - 1;

        float4 t[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int x = x0 + j;
            bool xok = ((unsigned)x < (unsigned)W_out);
            int ix = x >> 1;
            float4 d0 = (xok && (unsigned)(y0 + 0) < (unsigned)H_out) ? s4[((size_t)((y0 + 0) >> 1) * W_in + ix) * Ci4 + c4] : z4;
            float4 d1 = (xok && (unsigned)(y0 + 1) < (unsigned)H_out) ? s4[((size_t)((y0 + 1) >> 1) * W_in + ix) * Ci4 + c4] : z4;
            float4 d2 = (xok && (unsigned)(y0 + 2) < (unsigned)H_out) ? s4[((size_t)((y0 + 2) >> 1) * W_in + ix) * Ci4 + c4] : z4;
            float4 d3 = (xok && (unsigned)(y0 + 3) < (unsigned)H_out) ? s4[((size_t)((y0 + 3) >> 1) * W_in + ix) * Ci4 + c4] : z4;
            t[0][j] = sub4(d0, d2);
            t[1][j] = add4(d1, d2);
            t[2][j] = sub4(d2, d1);
            t[3][j] = sub4(d1, d3);
        }
        size_t idx4 = (size_t)p * Ci4 + c4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v4[(size_t)(i * 4 + 0) * plane_stride4 + idx4] = tf_pack_float4_u2(sub4(t[i][0], t[i][2]));
            v4[(size_t)(i * 4 + 1) * plane_stride4 + idx4] = tf_pack_float4_u2(add4(t[i][1], t[i][2]));
            v4[(size_t)(i * 4 + 2) * plane_stride4 + idx4] = tf_pack_float4_u2(sub4(t[i][2], t[i][1]));
            v4[(size_t)(i * 4 + 3) * plane_stride4 + idx4] = tf_pack_float4_u2(sub4(t[i][1], t[i][3]));
        }
    }
}

extern "C" __global__ void unet_wino2x2_strip_out_vec4_f16_to_f32(
    const __half* __restrict__ M_src,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ dst,
    int H, int W, int Co, int th0, int strip_th, int act)
{
    int Co4 = Co >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= Co4) return;
    int nW = (W + 1) >> 1;
    int P_s = strip_th * nW;
    const uint2* m4 = reinterpret_cast<const uint2*>(M_src);
    size_t plane_stride4 = (size_t)P_s * Co4;
    auto add4 = [](float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); };
    auto sub4 = [](float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); };
    float4 bv = bias ? reinterpret_cast<const float4*>(bias)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4* d4 = reinterpret_cast<float4*>(dst);
    const float4* r4 = res ? reinterpret_cast<const float4*>(res) : nullptr;

    for (int p = (int)(blockIdx.y * blockDim.y + threadIdx.y); p < P_s; p += (int)(gridDim.y * blockDim.y)) {
        size_t idx4 = (size_t)p * Co4 + c4;
        float4 t[2][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 m0 = tf_unpack_half4_u2(tf_ld_cs_u2(m4 + (size_t)(0 * 4 + j) * plane_stride4 + idx4));
            float4 m1 = tf_unpack_half4_u2(tf_ld_cs_u2(m4 + (size_t)(1 * 4 + j) * plane_stride4 + idx4));
            float4 m2 = tf_unpack_half4_u2(tf_ld_cs_u2(m4 + (size_t)(2 * 4 + j) * plane_stride4 + idx4));
            float4 m3 = tf_unpack_half4_u2(tf_ld_cs_u2(m4 + (size_t)(3 * 4 + j) * plane_stride4 + idx4));
            t[0][j] = add4(add4(m0, m1), m2);
            t[1][j] = sub4(sub4(m1, m2), m3);
        }
        int lth = p / nW;
        int tx = p - lth * nW;
        int y0 = (th0 + lth) * 2, x0 = tx * 2;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int y = y0 + i;
            if (y >= H) continue;
            float4 y_out[2];
            y_out[0] = add4(add4(t[i][0], t[i][1]), t[i][2]);
            y_out[1] = sub4(sub4(t[i][1], t[i][2]), t[i][3]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int x = x0 + j;
                if (x >= W) continue;
                size_t o4 = ((size_t)y * W + x) * Co4 + c4;
                float4 v = add4(y_out[j], bv);
                if (act != 0) {
                    v.x = cnn_act(v.x, act); v.y = cnn_act(v.y, act);
                    v.z = cnn_act(v.z, act); v.w = cnn_act(v.w, act);
                }
                if (r4) v = add4(v, r4[o4]);
                d4[o4] = v;
            }
        }
    }
}

// Dedicated 16-byte cp.async double-buffered FlashAttention-2 for Dh=40 (SD 1.5 / tiny-sd 320ch 8-head stage).
// 40 = 5 * 8 halves (16-byte aligned!), so K/V tiles stream via 5 async 16B loads/row overlapped with MMA,
// and NJ = 5 (vs 6 in DH_PAD=48) trims 17% of P@V MMAs and registers with identical FP32 online-softmax math.
#if defined(TF_HAS_MMA_SM75) && TF_HAS_MMA_SM75
extern "C" __global__ void unet_fa2_hd40_f16(
    const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V,
    __half* __restrict__ Out,
    int B, int Sq, int Sk, int H, int Hkv, int Dh, int is_causal, float scale)
{
    int Dkv = Hkv * 40;
    if (Dh != 40 || is_causal != 0 || ((Dkv & 7) != 0) ||
        ((((size_t)K | (size_t)V) & 15u) != 0u)) {
        tf_fa2_mma_impl<48>(Q, K, V, Out, B, Sq, Sk, H, Hkv, Dh, is_causal, scale);
        return;
    }

    int b  = (int)blockIdx.z;
    int h  = (int)blockIdx.y;
    int q0 = (int)blockIdx.x * 64;
    if (b >= B || h >= H || q0 >= Sq) return;

    int tid   = (int)threadIdx.x; // 0..127 (4 warps)
    int warp  = tid >> 5;
    int lane  = tid & 31;
    int grp   = lane >> 2;
    int t_grp = lane & 3;

    int hk = (Hkv == H) ? h : (h / (H / Hkv));
    int Dq = H * 40;
    size_t b_q_base  = (size_t)b * (size_t)Sq * (size_t)Dq + (size_t)h * 40;
    size_t b_kv_base = (size_t)b * (size_t)Sk * (size_t)Dkv + (size_t)hk * 40;

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale = scale * LOG2E;

    constexpr int KK = 3;
    constexpr int NJ = 5;
    constexpr int DH8 = 5;
    constexpr int K_STRIDE = 56; // 48 + 8 half padding: 16B aligned & bank-conflict-free for ldmatrix

    // Load Q [64, 40] directly into MMA A-fragments (columns 40..47 are zeroed in kk=2).
    int gq0 = q0 + warp * 16 + grp;
    int gq1 = gq0 + 8;
    uint32_t q_reg[KK][4];
    #pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
        int c_lo = kk * 16 + t_grp * 2;
        int c_hi = c_lo + 8;
        if (gq0 < Sq) {
            const __half* qr0 = Q + b_q_base + (size_t)gq0 * Dq;
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(qr0 + c_lo));
            q_reg[kk][0] = tf_pack_f32x2_to_f16x2(f0.x * q_scale, f0.y * q_scale);
            if (kk < 2) {
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(qr0 + c_hi));
                q_reg[kk][2] = tf_pack_f32x2_to_f16x2(f1.x * q_scale, f1.y * q_scale);
            } else {
                q_reg[kk][2] = 0u;
            }
        } else {
            q_reg[kk][0] = 0u; q_reg[kk][2] = 0u;
        }
        if (gq1 < Sq) {
            const __half* qr1 = Q + b_q_base + (size_t)gq1 * Dq;
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(qr1 + c_lo));
            q_reg[kk][1] = tf_pack_f32x2_to_f16x2(f0.x * q_scale, f0.y * q_scale);
            if (kk < 2) {
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(qr1 + c_hi));
                q_reg[kk][3] = tf_pack_f32x2_to_f16x2(f1.x * q_scale, f1.y * q_scale);
            } else {
                q_reg[kk][3] = 0u;
            }
        } else {
            q_reg[kk][1] = 0u; q_reg[kk][3] = 0u;
        }
    }

    __shared__ __align__(16) __half sK[2][32 * K_STRIDE];
    __shared__ __align__(16) __half sV[2][32 * K_STRIDE];
    // Zero K padding columns 40..47 once across both double-buffer stages so MMA never sees NaN.
    if (tid < 64) {
        int st = tid >> 5;
        int r = tid & 31;
        *reinterpret_cast<uint4*>(sK[st] + r * K_STRIDE + 40) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float o_acc[NJ][4];
    #pragma unroll
    for (int j = 0; j < NJ; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    int k4_row = ((lane >> 4) << 3) + (lane & 7);
    int k4_col = ((lane >> 3) & 1) * 8;
    int v4_row = lane & 15;
    int v4_col = (lane >> 4) * 8;
    int k_full_end = Sk & ~31;

    auto load_tile_async = [&](int stage, int k_tile, bool check_sk) {
        #pragma unroll
        for (int idx = tid; idx < 32 * DH8; idx += 128) {
            int r = idx / DH8;
            int c8 = (idx - r * DH8) << 3;
            int gk = k_tile + r;
            bool ok = !check_sk || (gk < Sk);
            size_t ro = b_kv_base + (size_t)(ok ? gk : 0) * Dkv + c8;
            tf_cp_async_16_zero(sK[stage] + r * K_STRIDE + c8, K + ro, ok);
            tf_cp_async_16_zero(sV[stage] + r * K_STRIDE + c8, V + ro, ok);
        }
        tf_cp_async_commit();
    };

    // Phase 1: Full interior 32-key tiles with 2-stage cp.async double-buffering.
    if (k_full_end > 0) {
        int stage = 0;
        load_tile_async(stage, 0, false);
        for (int k0 = 0; k0 < k_full_end; k0 += 32) {
            int next_k0 = k0 + 32;
            if (next_k0 < k_full_end) {
                load_tile_async(stage ^ 1, next_k0, false);
                tf_cp_async_wait_group<1>();
            } else {
                tf_cp_async_wait_all();
            }
            __syncthreads();

            const __half* curK = sK[stage];
            const __half* curV = sV[stage];
            float s_acc[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int kk = 0; kk < KK; ++kk) {
                #pragma unroll
                for (int nt2 = 0; nt2 < 2; ++nt2) {
                    uint32_t b0, b1, b2, b3;
                    tf_ldmatrix_x4(b0, b1, b2, b3, curK + (nt2 * 16 + k4_row) * K_STRIDE + kk * 16 + k4_col);
                    int n0 = nt2 * 2, n1 = n0 + 1;
                    tf_mma_m16n8k16_f16_f32_compat(
                        s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3],
                        q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                        b0, b1,
                        s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3]);
                    tf_mma_m16n8k16_f16_f32_compat(
                        s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3],
                        q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                        b2, b3,
                        s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3]);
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
                    for (int j = 0; j < NJ; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
                    l0 *= a0; m0 = mb0;
                }
                if (mb1 > m1) {
                    float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
                    #pragma unroll
                    for (int j = 0; j < NJ; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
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
                p_reg[nt >> 1][(nt & 1) * 2 + 0] = tf_pack_f32x2_to_f16x2(p0, p1);
                p_reg[nt >> 1][(nt & 1) * 2 + 1] = tf_pack_f32x2_to_f16x2(p2, p3);
            }
            lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
            lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
            l0 += lb0; l1 += lb1;

            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                int row_ld = kk * 16 + v4_row;
                #pragma unroll
                for (int j2 = 0; j2 < 2; ++j2) {
                    uint32_t vb0, vb1, vb2, vb3;
                    tf_ldmatrix_x4_trans(vb0, vb1, vb2, vb3, curV + row_ld * K_STRIDE + j2 * 16 + v4_col);
                    int j0 = j2 * 2, j1 = j0 + 1;
                    tf_mma_m16n8k16_f16_f32_compat(
                        o_acc[j0][0], o_acc[j0][1], o_acc[j0][2], o_acc[j0][3],
                        p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                        vb0, vb1,
                        o_acc[j0][0], o_acc[j0][1], o_acc[j0][2], o_acc[j0][3]);
                    tf_mma_m16n8k16_f16_f32_compat(
                        o_acc[j1][0], o_acc[j1][1], o_acc[j1][2], o_acc[j1][3],
                        p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                        vb2, vb3,
                        o_acc[j1][0], o_acc[j1][1], o_acc[j1][2], o_acc[j1][3]);
                }
                {
                    uint32_t vb0, vb1;
                    tf_ldmatrix_x2_trans(vb0, vb1, curV + row_ld * K_STRIDE + 32);
                    tf_mma_m16n8k16_f16_f32_compat(
                        o_acc[4][0], o_acc[4][1], o_acc[4][2], o_acc[4][3],
                        p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                        vb0, vb1,
                        o_acc[4][0], o_acc[4][1], o_acc[4][2], o_acc[4][3]);
                }
            }
            __syncthreads();
            stage ^= 1;
        }
    }

    // Phase 2: Boundary tail tile (k_full_end .. Sk - 1), also via 16B cp.async!
    for (int k0 = k_full_end; k0 < Sk; k0 += 32) {
        load_tile_async(0, k0, true);
        tf_cp_async_wait_all();
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
            #pragma unroll
            for (int nt2 = 0; nt2 < 2; ++nt2) {
                uint32_t b0, b1, b2, b3;
                tf_ldmatrix_x4(b0, b1, b2, b3, sK[0] + (nt2 * 16 + k4_row) * K_STRIDE + kk * 16 + k4_col);
                int n0 = nt2 * 2, n1 = n0 + 1;
                tf_mma_m16n8k16_f16_f32_compat(
                    s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3],
                    q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                    b0, b1,
                    s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3]);
                tf_mma_m16n8k16_f16_f32_compat(
                    s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3],
                    q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                    b2, b3,
                    s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3]);
            }
        }

        float mb0 = -INFINITY, mb1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int gk0 = k0 + nt * 8 + t_grp * 2;
            int gk1 = gk0 + 1;
            if (gk0 >= Sk) { s_acc[nt][0] = -INFINITY; s_acc[nt][2] = -INFINITY; }
            if (gk1 >= Sk) { s_acc[nt][1] = -INFINITY; s_acc[nt][3] = -INFINITY; }
            mb0 = fmaxf(mb0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            mb1 = fmaxf(mb1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1)); mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1)); mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        if (m0 == -INFINITY) { m0 = mb0; l0 = 0.0f; }
        else if (mb0 > m0) {
            float a0 = tf_ex2_ftz(fmaxf(m0 - mb0, -115.0f));
            #pragma unroll
            for (int j = 0; j < NJ; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
            l0 *= a0; m0 = mb0;
        }
        if (m1 == -INFINITY) { m1 = mb1; l1 = 0.0f; }
        else if (mb1 > m1) {
            float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
            #pragma unroll
            for (int j = 0; j < NJ; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
            l1 *= a1; m1 = mb1;
        }

        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int gk0 = k0 + nt * 8 + t_grp * 2;
            int gk1 = gk0 + 1;
            float p0 = (gk0 < Sk && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f)) : 0.0f;
            float p1 = (gk1 < Sk && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f)) : 0.0f;
            float p2 = (gk0 < Sk && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f)) : 0.0f;
            float p3 = (gk1 < Sk && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f)) : 0.0f;
            lb0 += p0 + p1; lb1 += p2 + p3;
            p_reg[nt >> 1][(nt & 1) * 2 + 0] = tf_pack_f32x2_to_f16x2(p0, p1);
            p_reg[nt >> 1][(nt & 1) * 2 + 1] = tf_pack_f32x2_to_f16x2(p2, p3);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int row_ld = kk * 16 + v4_row;
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                uint32_t vb0, vb1, vb2, vb3;
                tf_ldmatrix_x4_trans(vb0, vb1, vb2, vb3, sV[0] + row_ld * K_STRIDE + j2 * 16 + v4_col);
                int j0 = j2 * 2, j1 = j0 + 1;
                tf_mma_m16n8k16_f16_f32_compat(
                    o_acc[j0][0], o_acc[j0][1], o_acc[j0][2], o_acc[j0][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[j0][0], o_acc[j0][1], o_acc[j0][2], o_acc[j0][3]);
                tf_mma_m16n8k16_f16_f32_compat(
                    o_acc[j1][0], o_acc[j1][1], o_acc[j1][2], o_acc[j1][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb2, vb3,
                    o_acc[j1][0], o_acc[j1][1], o_acc[j1][2], o_acc[j1][3]);
            }
            {
                uint32_t vb0, vb1;
                tf_ldmatrix_x2_trans(vb0, vb1, sV[0] + row_ld * K_STRIDE + 32);
                tf_mma_m16n8k16_f16_f32_compat(
                    o_acc[4][0], o_acc[4][1], o_acc[4][2], o_acc[4][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[4][0], o_acc[4][1], o_acc[4][2], o_acc[4][3]);
            }
        }
        __syncthreads();
    }

    float inv_l0 = 1.0f / fmaxf(l0, 1e-20f);
    float inv_l1 = 1.0f / fmaxf(l1, 1e-20f);
    if (gq0 < Sq) {
        __half* dst = Out + b_q_base + (size_t)gq0 * Dq;
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
            int col = j * 8 + t_grp * 2;
            *reinterpret_cast<uint32_t*>(dst + col) =
                tf_pack_f32x2_to_f16x2(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
        }
    }
    if (gq1 < Sq) {
        __half* dst = Out + b_q_base + (size_t)gq1 * Dq;
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
            int col = j * 8 + t_grp * 2;
            *reinterpret_cast<uint32_t*>(dst + col) =
                tf_pack_f32x2_to_f16x2(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
        }
    }
}

// 8-warp (BQ=128, BK=32) FlashAttention-2 for Dh=40: exact same per-thread registers & 14.3 KB SMEM as BQ=64
// (zero register spills, high occupancy) while halving K/V global reads & issuing 1 cp.async/thread + ldmatrix.x4!
extern "C" __global__ void unet_fa2_hd40_bq128_bk32_f16(
    const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V,
    __half* __restrict__ Out,
    int B, int Sq, int Sk, int H, int Hkv, float scale)
{
    int b  = (int)blockIdx.z;
    int h  = (int)blockIdx.y;
    int q0 = (int)blockIdx.x * 128;
    if (b >= B || h >= H || q0 >= Sq) return;

    int tid   = (int)threadIdx.x; // 0..255 (8 warps)
    int warp  = tid >> 5;
    int lane  = tid & 31;
    int grp   = lane >> 2;
    int t_grp = lane & 3;

    int hk = (Hkv == H) ? h : (h / (H / Hkv));
    int Dq = H * 40;
    int Dkv = Hkv * 40;
    size_t b_q_base  = (size_t)b * (size_t)Sq * (size_t)Dq + (size_t)h * 40;
    size_t b_kv_base = (size_t)b * (size_t)Sk * (size_t)Dkv + (size_t)hk * 40;

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale = scale * LOG2E;

    constexpr int KK = 3;
    constexpr int NJ = 5;
    constexpr int DH8 = 5;
    constexpr int K_STRIDE = 56;

    int gq0 = q0 + warp * 16 + grp;
    int gq1 = gq0 + 8;
    uint32_t q_reg[KK][4];
    #pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
        int c_lo = kk * 16 + t_grp * 2;
        int c_hi = c_lo + 8;
        if (gq0 < Sq) {
            const __half* qr0 = Q + b_q_base + (size_t)gq0 * Dq;
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(qr0 + c_lo));
            q_reg[kk][0] = tf_pack_f32x2_to_f16x2(f0.x * q_scale, f0.y * q_scale);
            if (kk < 2) {
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(qr0 + c_hi));
                q_reg[kk][2] = tf_pack_f32x2_to_f16x2(f1.x * q_scale, f1.y * q_scale);
            } else {
                q_reg[kk][2] = 0u;
            }
        } else {
            q_reg[kk][0] = 0u; q_reg[kk][2] = 0u;
        }
        if (gq1 < Sq) {
            const __half* qr1 = Q + b_q_base + (size_t)gq1 * Dq;
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(qr1 + c_lo));
            q_reg[kk][1] = tf_pack_f32x2_to_f16x2(f0.x * q_scale, f0.y * q_scale);
            if (kk < 2) {
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(qr1 + c_hi));
                q_reg[kk][3] = tf_pack_f32x2_to_f16x2(f1.x * q_scale, f1.y * q_scale);
            } else {
                q_reg[kk][3] = 0u;
            }
        } else {
            q_reg[kk][1] = 0u; q_reg[kk][3] = 0u;
        }
    }

    __shared__ __align__(16) __half sK[2][32 * K_STRIDE];
    __shared__ __align__(16) __half sV[2][32 * K_STRIDE];
    if (tid < 64) {
        int st = tid >> 5;
        int r = tid & 31;
        *reinterpret_cast<uint4*>(sK[st] + r * K_STRIDE + 40) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float o_acc[NJ][4];
    #pragma unroll
    for (int j = 0; j < NJ; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    int k4_row = ((lane >> 4) << 3) + (lane & 7);
    int k4_col = ((lane >> 3) & 1) * 8;
    int v4_row = lane & 15;
    int v4_col = (lane >> 4) * 8;
    int k_full_end = Sk & ~31;

    // 256 threads load 32*5 = 160 chunks -> at most 1 cp.async per thread!
    int ld_r = tid / DH8;
    int ld_c8 = (tid - ld_r * DH8) << 3;
    auto load_tile_async = [&](int stage, int k_tile, bool check_sk) {
        if (tid < 32 * DH8) {
            int gk = k_tile + ld_r;
            bool ok = !check_sk || (gk < Sk);
            size_t ro = b_kv_base + (size_t)(ok ? gk : 0) * Dkv + ld_c8;
            tf_cp_async_16_zero(sK[stage] + ld_r * K_STRIDE + ld_c8, K + ro, ok);
            tf_cp_async_16_zero(sV[stage] + ld_r * K_STRIDE + ld_c8, V + ro, ok);
        }
        tf_cp_async_commit();
    };

    if (k_full_end > 0) {
        int stage = 0;
        load_tile_async(stage, 0, false);
        for (int k0 = 0; k0 < k_full_end; k0 += 32) {
            int next_k0 = k0 + 32;
            if (next_k0 < k_full_end) {
                load_tile_async(stage ^ 1, next_k0, false);
                tf_cp_async_wait_group<1>();
            } else {
                tf_cp_async_wait_all();
            }
            __syncthreads();

            const __half* curK = sK[stage];
            const __half* curV = sV[stage];
            float s_acc[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int kk = 0; kk < KK; ++kk) {
                #pragma unroll
                for (int nt2 = 0; nt2 < 2; ++nt2) {
                    uint32_t b0, b1, b2, b3;
                    tf_ldmatrix_x4(b0, b1, b2, b3, curK + (nt2 * 16 + k4_row) * K_STRIDE + kk * 16 + k4_col);
                    int n0 = nt2 * 2, n1 = n0 + 1;
                    tf_mma_m16n8k16_f16_f32_compat(
                        s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3],
                        q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                        b0, b1,
                        s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3]);
                    tf_mma_m16n8k16_f16_f32_compat(
                        s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3],
                        q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                        b2, b3,
                        s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3]);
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
                    float a0 = tf_ex2_ftz(m0 - mb0);
                    #pragma unroll
                    for (int j = 0; j < NJ; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
                    l0 *= a0; m0 = mb0;
                }
                if (mb1 > m1) {
                    float a1 = tf_ex2_ftz(m1 - mb1);
                    #pragma unroll
                    for (int j = 0; j < NJ; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
                    l1 *= a1; m1 = mb1;
                }
            }

            float lb0 = 0.0f, lb1 = 0.0f;
            uint32_t p_reg[2][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float p0 = tf_ex2_ftz(s_acc[nt][0] - m0);
                float p1 = tf_ex2_ftz(s_acc[nt][1] - m0);
                float p2 = tf_ex2_ftz(s_acc[nt][2] - m1);
                float p3 = tf_ex2_ftz(s_acc[nt][3] - m1);
                lb0 += p0 + p1; lb1 += p2 + p3;
                p_reg[nt >> 1][(nt & 1) * 2 + 0] = tf_pack_f32x2_to_f16x2(p0, p1);
                p_reg[nt >> 1][(nt & 1) * 2 + 1] = tf_pack_f32x2_to_f16x2(p2, p3);
            }
            lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
            lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
            l0 += lb0; l1 += lb1;

            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                int row_ld = kk * 16 + v4_row;
                #pragma unroll
                for (int j2 = 0; j2 < 2; ++j2) {
                    uint32_t vb0, vb1, vb2, vb3;
                    tf_ldmatrix_x4_trans(vb0, vb1, vb2, vb3, curV + row_ld * K_STRIDE + j2 * 16 + v4_col);
                    int j0 = j2 * 2, j1 = j0 + 1;
                    tf_mma_m16n8k16_f16_f32_compat(
                        o_acc[j0][0], o_acc[j0][1], o_acc[j0][2], o_acc[j0][3],
                        p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                        vb0, vb1,
                        o_acc[j0][0], o_acc[j0][1], o_acc[j0][2], o_acc[j0][3]);
                    tf_mma_m16n8k16_f16_f32_compat(
                        o_acc[j1][0], o_acc[j1][1], o_acc[j1][2], o_acc[j1][3],
                        p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                        vb2, vb3,
                        o_acc[j1][0], o_acc[j1][1], o_acc[j1][2], o_acc[j1][3]);
                }
                {
                    uint32_t vb0, vb1;
                    tf_ldmatrix_x2_trans(vb0, vb1, curV + row_ld * K_STRIDE + 32);
                    tf_mma_m16n8k16_f16_f32_compat(
                        o_acc[4][0], o_acc[4][1], o_acc[4][2], o_acc[4][3],
                        p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                        vb0, vb1,
                        o_acc[4][0], o_acc[4][1], o_acc[4][2], o_acc[4][3]);
                }
            }
            __syncthreads();
            stage ^= 1;
        }
    }

    for (int k0 = k_full_end; k0 < Sk; k0 += 32) {
        load_tile_async(0, k0, true);
        tf_cp_async_wait_all();
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
            #pragma unroll
            for (int nt2 = 0; nt2 < 2; ++nt2) {
                uint32_t b0, b1, b2, b3;
                tf_ldmatrix_x4(b0, b1, b2, b3, sK[0] + (nt2 * 16 + k4_row) * K_STRIDE + kk * 16 + k4_col);
                int n0 = nt2 * 2, n1 = n0 + 1;
                tf_mma_m16n8k16_f16_f32_compat(
                    s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3],
                    q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                    b0, b1,
                    s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3]);
                tf_mma_m16n8k16_f16_f32_compat(
                    s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3],
                    q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                    b2, b3,
                    s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3]);
            }
        }

        float mb0 = -INFINITY, mb1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int gk0 = k0 + nt * 8 + t_grp * 2;
            int gk1 = gk0 + 1;
            if (gk0 >= Sk) { s_acc[nt][0] = -INFINITY; s_acc[nt][2] = -INFINITY; }
            if (gk1 >= Sk) { s_acc[nt][1] = -INFINITY; s_acc[nt][3] = -INFINITY; }
            mb0 = fmaxf(mb0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            mb1 = fmaxf(mb1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1)); mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1)); mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        if (m0 == -INFINITY) { m0 = mb0; l0 = 0.0f; }
        else if (mb0 > m0) {
            float a0 = tf_ex2_ftz(fmaxf(m0 - mb0, -115.0f));
            #pragma unroll
            for (int j = 0; j < NJ; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
            l0 *= a0; m0 = mb0;
        }
        if (m1 == -INFINITY) { m1 = mb1; l1 = 0.0f; }
        else if (mb1 > m1) {
            float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
            #pragma unroll
            for (int j = 0; j < NJ; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
            l1 *= a1; m1 = mb1;
        }

        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int gk0 = k0 + nt * 8 + t_grp * 2;
            int gk1 = gk0 + 1;
            float p0 = (gk0 < Sk && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f)) : 0.0f;
            float p1 = (gk1 < Sk && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f)) : 0.0f;
            float p2 = (gk0 < Sk && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f)) : 0.0f;
            float p3 = (gk1 < Sk && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f)) : 0.0f;
            lb0 += p0 + p1; lb1 += p2 + p3;
            p_reg[nt >> 1][(nt & 1) * 2 + 0] = tf_pack_f32x2_to_f16x2(p0, p1);
            p_reg[nt >> 1][(nt & 1) * 2 + 1] = tf_pack_f32x2_to_f16x2(p2, p3);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int row_ld = kk * 16 + v4_row;
            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                uint32_t vb0, vb1, vb2, vb3;
                tf_ldmatrix_x4_trans(vb0, vb1, vb2, vb3, sV[0] + row_ld * K_STRIDE + j2 * 16 + v4_col);
                int j0 = j2 * 2, j1 = j0 + 1;
                tf_mma_m16n8k16_f16_f32_compat(
                    o_acc[j0][0], o_acc[j0][1], o_acc[j0][2], o_acc[j0][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[j0][0], o_acc[j0][1], o_acc[j0][2], o_acc[j0][3]);
                tf_mma_m16n8k16_f16_f32_compat(
                    o_acc[j1][0], o_acc[j1][1], o_acc[j1][2], o_acc[j1][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb2, vb3,
                    o_acc[j1][0], o_acc[j1][1], o_acc[j1][2], o_acc[j1][3]);
            }
            {
                uint32_t vb0, vb1;
                tf_ldmatrix_x2_trans(vb0, vb1, sV[0] + row_ld * K_STRIDE + 32);
                tf_mma_m16n8k16_f16_f32_compat(
                    o_acc[4][0], o_acc[4][1], o_acc[4][2], o_acc[4][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[4][0], o_acc[4][1], o_acc[4][2], o_acc[4][3]);
            }
        }
        __syncthreads();
    }

    float inv_l0 = 1.0f / fmaxf(l0, 1e-20f);
    float inv_l1 = 1.0f / fmaxf(l1, 1e-20f);
    if (gq0 < Sq) {
        __half* dst = Out + b_q_base + (size_t)gq0 * Dq;
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
            int col = j * 8 + t_grp * 2;
            *reinterpret_cast<uint32_t*>(dst + col) =
                tf_pack_f32x2_to_f16x2(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
        }
    }
    if (gq1 < Sq) {
        __half* dst = Out + b_q_base + (size_t)gq1 * Dq;
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
            int col = j * 8 + t_grp * 2;
            *reinterpret_cast<uint32_t*>(dst + col) =
                tf_pack_f32x2_to_f16x2(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
        }
    }
}
#endif

// =========================================================================
// FP16-Activation UNet Kernels (halves DRAM traffic + enables native FP16 s16816 GEMMs!)
// =========================================================================

extern "C" __global__ void unet_add_temb_f16(
    __half* __restrict__ x,
    const float* __restrict__ temb,
    const float* __restrict__ bias,
    int B, int HW, int C)
{
    int M = B * HW;
    if ((C & 3) == 0) {
        int C4 = C >> 2;
        int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
        if (c4 >= C4) return;
        float4 bv = bias ? reinterpret_cast<const float4*>(bias)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        uint2* x4 = reinterpret_cast<uint2*>(x);
        const float4* t4 = reinterpret_cast<const float4*>(temb);
        for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M; row += (int)(gridDim.y * blockDim.y)) {
            int b = row / HW;
            float4 tv = t4[(size_t)b * C4 + c4];
            size_t idx = (size_t)row * C4 + c4;
            float4 xv = tf_unpack_half4_u2(x4[idx]);
            xv.x += tv.x + bv.x; xv.y += tv.y + bv.y;
            xv.z += tv.z + bv.z; xv.w += tv.w + bv.w;
            x4[idx] = tf_pack_float4_u2(xv);
        }
        return;
    }
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    float bv = bias ? bias[c] : 0.0f;
    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M; row += (int)(gridDim.y * blockDim.y)) {
        int b = row / HW;
        size_t idx = (size_t)row * C + c;
        x[idx] = __float2half(__half2float(x[idx]) + temb[(size_t)b * C + c] + bv);
    }
}

extern "C" __global__ void unet_ln_f16_to_f16(
    const __half* __restrict__ src,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ dst_f16,
    int M, int C, float eps)
{
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const __half* row = src + (size_t)m * C;
    __half* out = dst_f16 + (size_t)m * C;
    __shared__ float sm1[32], sm2[32], s_mean, s_inv;
    int wid = tid >> 5, nw = tpg >> 5;
    if ((C & 7) == 0) {
        int C8 = C >> 3;
        const uint4* r8 = reinterpret_cast<const uint4*>(row);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        uint4* o8 = reinterpret_cast<uint4*>(out);
        float4 loc0[2], loc1[2];
        float s1 = 0.0f, s2 = 0.0f;
        int cnt = 0;
        for (int i = tid; i < C8; i += tpg) {
            const uint4 xh = r8[i];
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&xh.x));
            const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&xh.y));
            const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&xh.z));
            const float2 e = __half22float2(*reinterpret_cast<const __half2*>(&xh.w));
            float4 v0 = make_float4(a.x, a.y, c.x, c.y);
            float4 v1 = make_float4(d.x, d.y, e.x, e.y);
            if (cnt < 2) { loc0[cnt] = v0; loc1[cnt] = v1; }
            cnt++;
            s1 += v0.x + v0.y + v0.z + v0.w + v1.x + v1.y + v1.z + v1.w;
            s2 += v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w +
                  v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
        }
        s1 = tf_warp_sum(s1); s2 = tf_warp_sum(s2);
        if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
        __syncthreads();
        if (tid == 0) {
            float ts1 = 0.0f, ts2 = 0.0f;
            for (int j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
            float mean = ts1 / (float)C;
            s_mean = mean;
            s_inv = rsqrtf(fmaxf(ts2 / (float)C - mean * mean, 0.0f) + eps);
        }
        __syncthreads();
        float mean = s_mean, inv = s_inv;
        int idx = 0;
        for (int i = tid; i < C8; i += tpg) {
            float4 v0, v1;
            if (idx < 2) {
                v0 = loc0[idx]; v1 = loc1[idx];
            } else {
                const uint4 xh = r8[i];
                const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&xh.x));
                const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&xh.y));
                const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&xh.z));
                const float2 e = __half22float2(*reinterpret_cast<const __half2*>(&xh.w));
                v0 = make_float4(a.x, a.y, c.x, c.y);
                v1 = make_float4(d.x, d.y, e.x, e.y);
            }
            idx++;
            const int i2 = i << 1;
            const float4 ww0 = w4[i2], bb0 = b4[i2];
            const float4 ww1 = w4[i2 + 1], bb1 = b4[i2 + 1];
            uint4 o;
            o.x = tf_pack_f32x2_to_f16x2((v0.x - mean) * inv * ww0.x + bb0.x, (v0.y - mean) * inv * ww0.y + bb0.y);
            o.y = tf_pack_f32x2_to_f16x2((v0.z - mean) * inv * ww0.z + bb0.z, (v0.w - mean) * inv * ww0.w + bb0.w);
            o.z = tf_pack_f32x2_to_f16x2((v1.x - mean) * inv * ww1.x + bb1.x, (v1.y - mean) * inv * ww1.y + bb1.y);
            o.w = tf_pack_f32x2_to_f16x2((v1.z - mean) * inv * ww1.z + bb1.z, (v1.w - mean) * inv * ww1.w + bb1.w);
            o8[i] = o;
        }
        return;
    }
    if ((C & 3) == 0) {
        int C4 = C >> 2;
        const uint2* r4 = reinterpret_cast<const uint2*>(row);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        uint2* o4 = reinterpret_cast<uint2*>(out);
        float4 loc[4];
        float s1 = 0.0f, s2 = 0.0f;
        int cnt = 0;
        for (int i = tid; i < C4; i += tpg) {
            float4 v = tf_unpack_half4_u2(r4[i]);
            if (cnt < 4) loc[cnt] = v;
            cnt++;
            s1 += v.x + v.y + v.z + v.w;
            s2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        s1 = tf_warp_sum(s1); s2 = tf_warp_sum(s2);
        if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
        __syncthreads();
        if (tid == 0) {
            float ts1 = 0.0f, ts2 = 0.0f;
            for (int j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
            float mean = ts1 / (float)C;
            s_mean = mean;
            s_inv = rsqrtf(fmaxf(ts2 / (float)C - mean * mean, 0.0f) + eps);
        }
        __syncthreads();
        float mean = s_mean, inv = s_inv;
        int idx = 0;
        for (int i = tid; i < C4; i += tpg) {
            float4 v = (idx < 4) ? loc[idx] : tf_unpack_half4_u2(r4[i]);
            idx++;
            float4 ww = w4[i], bb = b4[i];
            float4 o = make_float4(
                (v.x - mean) * inv * ww.x + bb.x,
                (v.y - mean) * inv * ww.y + bb.y,
                (v.z - mean) * inv * ww.z + bb.z,
                (v.w - mean) * inv * ww.w + bb.w);
            o4[i] = tf_pack_float4_u2(o);
        }
        return;
    }
    float s1 = 0.0f, s2 = 0.0f;
    for (int i = tid; i < C; i += tpg) {
        float v = __half2float(row[i]);
        s1 += v; s2 += v * v;
    }
    s1 = tf_warp_sum(s1); s2 = tf_warp_sum(s2);
    if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    __syncthreads();
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
        float mean = ts1 / (float)C;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)C - mean * mean, 0.0f) + eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    for (int i = tid; i < C; i += tpg) {
        out[i] = __float2half((__half2float(row[i]) - mean) * inv * w[i] + b[i]);
    }
}

// Strictly deterministic 2-pass FP16->FP16 GroupNorm (zero atomicAdd, bit-exact 0.0 diff across calls!)
extern "C" __global__ void unet_gn_p1_f16(
    const __half* __restrict__ src,
    float* __restrict__ partial_stats,
    int B, int HW, int C, int G, int splits)
{
    int sp = (int)blockIdx.x, g = (int)blockIdx.y, bn = (int)blockIdx.z;
    if (sp >= splits || g >= G || bn >= B) return;
    int CpG = C / G, c0 = g * CpG;
    int hw_per = (HW + splits - 1) / splits;
    int hw_s = sp * hw_per, hw_e = min(HW, hw_s + hw_per);
    const __half* base = src + (size_t)bn * HW * C + c0;
    float anchor = __half2float(base[0]);
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    float s1 = 0.0f, s2 = 0.0f;
    if ((CpG & 3) == 0 && (C & 3) == 0) {
        int CpG4 = CpG >> 2, C4 = C >> 2;
        const uint2* b4 = reinterpret_cast<const uint2*>(base);
        int pos0 = tid / CpG4, cc4 = tid - pos0 * CpG4, pos_stride = tpg / CpG4;
        if (pos_stride > 0 && tid < pos_stride * CpG4) {
            for (int pos = hw_s + pos0; pos < hw_e; pos += pos_stride) {
                float4 v = tf_unpack_half4_u2(b4[(size_t)pos * C4 + cc4]);
                float d0 = v.x - anchor, d1 = v.y - anchor, d2 = v.z - anchor, d3 = v.w - anchor;
                s1 += d0 + d1 + d2 + d3;
                s2 += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            }
        } else if (pos_stride == 0) {
            int tot4 = max(0, hw_e - hw_s) * CpG4;
            for (int idx = tid; idx < tot4; idx += tpg) {
                int lp = idx / CpG4, cc = idx - lp * CpG4;
                float4 v = tf_unpack_half4_u2(b4[(size_t)(hw_s + lp) * C4 + cc]);
                float d0 = v.x - anchor, d1 = v.y - anchor, d2 = v.z - anchor, d3 = v.w - anchor;
                s1 += d0 + d1 + d2 + d3;
                s2 += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            }
        }
    } else if ((CpG & 1) == 0 && (C & 1) == 0) {
        int CpG2 = CpG >> 1, C2 = C >> 1;
        const __half2* b2 = reinterpret_cast<const __half2*>(base);
        int pos0 = tid / CpG2, cc2 = tid - pos0 * CpG2, pos_stride = tpg / CpG2;
        if (pos_stride > 0 && tid < pos_stride * CpG2) {
            for (int pos = hw_s + pos0; pos < hw_e; pos += pos_stride) {
                float2 v = __half22float2(b2[(size_t)pos * C2 + cc2]);
                float d0 = v.x - anchor, d1 = v.y - anchor;
                s1 += d0 + d1; s2 += d0 * d0 + d1 * d1;
            }
        } else if (pos_stride == 0) {
            int tot2 = max(0, hw_e - hw_s) * CpG2;
            for (int idx = tid; idx < tot2; idx += tpg) {
                int lp = idx / CpG2, cc = idx - lp * CpG2;
                float2 v = __half22float2(b2[(size_t)(hw_s + lp) * C2 + cc]);
                float d0 = v.x - anchor, d1 = v.y - anchor;
                s1 += d0 + d1; s2 += d0 * d0 + d1 * d1;
            }
        }
    } else {
        int tot = max(0, hw_e - hw_s) * CpG;
        for (int idx = tid; idx < tot; idx += tpg) {
            int lp = idx / CpG, cc = idx - lp * CpG;
            float d = __half2float(base[(size_t)(hw_s + lp) * C + cc]) - anchor;
            s1 += d; s2 += d * d;
        }
    }
    __shared__ float sm1[32], sm2[32];
    s1 = tf_warp_sum(s1); s2 = tf_warp_sum(s2);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    __syncthreads();
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
        size_t o = ((size_t)(bn * G + g) * splits + sp) * 2;
        partial_stats[o + 0] = ts1;
        partial_stats[o + 1] = ts2;
    }
}

extern "C" __global__ void unet_gn_p2_act_f16(
    const __half* __restrict__ src,
    const float* __restrict__ partial_stats,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ dst_f16,
    int B, int HW, int C, int G, int splits, float eps, int act)
{
    int sp = (int)blockIdx.x, g = (int)blockIdx.y, bn = (int)blockIdx.z;
    if (sp >= splits || g >= G || bn >= B) return;
    int CpG = C / G, c0 = g * CpG;
    int hw_per = (HW + splits - 1) / splits;
    int hw_s = sp * hw_per, hw_e = min(HW, hw_s + hw_per);
    const __half* base = src + (size_t)bn * HW * C + c0;
    __half* o16 = dst_f16 + (size_t)bn * HW * C + c0;
    __shared__ float s_mean, s_inv;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    if (tid == 0) {
        const float* ps = partial_stats + ((size_t)(bn * G + g) * splits) * 2;
        float ts1 = 0.0f, ts2 = 0.0f;
        for (int i = 0; i < splits; ++i) { ts1 += ps[i * 2 + 0]; ts2 += ps[i * 2 + 1]; }
        float total = (float)(HW * CpG);
        float dm = ts1 / total;
        float var = fmaxf(ts2 / total - dm * dm, 0.0f);
        s_mean = __half2float(base[0]) + dm;
        s_inv = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    if ((CpG & 3) == 0 && (C & 3) == 0) {
        int CpG4 = CpG >> 2, C4 = C >> 2;
        const uint2* b4 = reinterpret_cast<const uint2*>(base);
        const float4* w4 = reinterpret_cast<const float4*>(w + c0);
        const float4* bi4 = reinterpret_cast<const float4*>(b + c0);
        uint2* o16_4 = reinterpret_cast<uint2*>(o16);
        int pos0 = tid / CpG4, cc4 = tid - pos0 * CpG4, pos_stride = tpg / CpG4;
        if (pos_stride > 0 && tid < pos_stride * CpG4) {
            float4 ww = w4[cc4], bb = bi4[cc4];
            for (int pos = hw_s + pos0; pos < hw_e; pos += pos_stride) {
                size_t off4 = (size_t)pos * C4 + cc4;
                float4 v = tf_unpack_half4_u2(b4[off4]);
                float4 o = make_float4(
                    cnn_act((v.x - mean) * inv * ww.x + bb.x, act),
                    cnn_act((v.y - mean) * inv * ww.y + bb.y, act),
                    cnn_act((v.z - mean) * inv * ww.z + bb.z, act),
                    cnn_act((v.w - mean) * inv * ww.w + bb.w, act));
                o16_4[off4] = tf_pack_float4_u2(o);
            }
        } else if (pos_stride == 0) {
            int tot4 = max(0, hw_e - hw_s) * CpG4;
            for (int idx = tid; idx < tot4; idx += tpg) {
                int lp = idx / CpG4, cc = idx - lp * CpG4;
                size_t off4 = (size_t)(hw_s + lp) * C4 + cc;
                float4 v = tf_unpack_half4_u2(b4[off4]);
                float4 ww = w4[cc], bb = bi4[cc];
                float4 o = make_float4(
                    cnn_act((v.x - mean) * inv * ww.x + bb.x, act),
                    cnn_act((v.y - mean) * inv * ww.y + bb.y, act),
                    cnn_act((v.z - mean) * inv * ww.z + bb.z, act),
                    cnn_act((v.w - mean) * inv * ww.w + bb.w, act));
                o16_4[off4] = tf_pack_float4_u2(o);
            }
        }
    } else if ((CpG & 1) == 0 && (C & 1) == 0) {
        int CpG2 = CpG >> 1, C2 = C >> 1;
        const __half2* b2 = reinterpret_cast<const __half2*>(base);
        const float2* w2 = reinterpret_cast<const float2*>(w + c0);
        const float2* bi2 = reinterpret_cast<const float2*>(b + c0);
        __half2* o16_2 = reinterpret_cast<__half2*>(o16);
        int pos0 = tid / CpG2, cc2 = tid - pos0 * CpG2, pos_stride = tpg / CpG2;
        if (pos_stride > 0 && tid < pos_stride * CpG2) {
            float2 ww = w2[cc2], bb = bi2[cc2];
            for (int pos = hw_s + pos0; pos < hw_e; pos += pos_stride) {
                size_t off2 = (size_t)pos * C2 + cc2;
                float2 v = __half22float2(b2[off2]);
                o16_2[off2] = __floats2half2_rn(
                    cnn_act((v.x - mean) * inv * ww.x + bb.x, act),
                    cnn_act((v.y - mean) * inv * ww.y + bb.y, act));
            }
        } else if (pos_stride == 0) {
            int tot2 = max(0, hw_e - hw_s) * CpG2;
            for (int idx = tid; idx < tot2; idx += tpg) {
                int lp = idx / CpG2, cc = idx - lp * CpG2;
                size_t off2 = (size_t)(hw_s + lp) * C2 + cc;
                float2 v = __half22float2(b2[off2]);
                float2 ww = w2[cc], bb = bi2[cc];
                o16_2[off2] = __floats2half2_rn(
                    cnn_act((v.x - mean) * inv * ww.x + bb.x, act),
                    cnn_act((v.y - mean) * inv * ww.y + bb.y, act));
            }
        }
    } else {
        int tot = max(0, hw_e - hw_s) * CpG;
        for (int idx = tid; idx < tot; idx += tpg) {
            int lp = idx / CpG, cc = idx - lp * CpG;
            size_t off = (size_t)(hw_s + lp) * C + cc;
            float v = cnn_act((__half2float(base[off]) - mean) * inv * w[c0 + cc] + b[c0 + cc], act);
            o16[off] = __float2half(v);
        }
    }
}

extern "C" __global__ void unet_gn_act_f16(
    const __half* __restrict__ src,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ dst_f16,
    int B, int HW, int C, int G, float eps, int act)
{
    int bn = (int)blockIdx.x, g = (int)blockIdx.y;
    if (bn >= B || g >= G) return;
    int CpG = C / G, c0 = g * CpG;
    const __half* base = src + (size_t)bn * HW * C + c0;
    __half* o16 = dst_f16 + (size_t)bn * HW * C + c0;
    float anchor = __half2float(base[0]);
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    float s1 = 0.0f, s2 = 0.0f;
    if ((CpG & 3) == 0 && (C & 3) == 0) {
        int CpG4 = CpG >> 2, C4 = C >> 2;
        const uint2* b4 = reinterpret_cast<const uint2*>(base);
        int tot4 = HW * CpG4;
        for (int idx = tid; idx < tot4; idx += tpg) {
            int pos = idx / CpG4, cc = idx - pos * CpG4;
            float4 v = tf_unpack_half4_u2(b4[(size_t)pos * C4 + cc]);
            float d0 = v.x - anchor, d1 = v.y - anchor, d2 = v.z - anchor, d3 = v.w - anchor;
            s1 += d0 + d1 + d2 + d3;
            s2 += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
    } else {
        int tot = HW * CpG;
        for (int idx = tid; idx < tot; idx += tpg) {
            int pos = idx / CpG, cc = idx - pos * CpG;
            float d = __half2float(base[(size_t)pos * C + cc]) - anchor;
            s1 += d; s2 += d * d;
        }
    }
    __shared__ float sm1[32], sm2[32], s_mean, s_inv;
    s1 = tf_warp_sum(s1); s2 = tf_warp_sum(s2);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    __syncthreads();
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
        float total = (float)(HW * CpG);
        float dm = ts1 / total;
        s_mean = anchor + dm;
        s_inv = rsqrtf(fmaxf(ts2 / total - dm * dm, 0.0f) + eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    if ((CpG & 3) == 0 && (C & 3) == 0) {
        int CpG4 = CpG >> 2, C4 = C >> 2;
        const uint2* b4 = reinterpret_cast<const uint2*>(base);
        const float4* w4 = reinterpret_cast<const float4*>(w + c0);
        const float4* bi4 = reinterpret_cast<const float4*>(b + c0);
        uint2* o16_4 = reinterpret_cast<uint2*>(o16);
        int tot4 = HW * CpG4;
        for (int idx = tid; idx < tot4; idx += tpg) {
            int pos = idx / CpG4, cc = idx - pos * CpG4;
            size_t off4 = (size_t)pos * C4 + cc;
            float4 v = tf_unpack_half4_u2(b4[off4]);
            float4 ww = w4[cc], bb = bi4[cc];
            float4 o = make_float4(
                cnn_act((v.x - mean) * inv * ww.x + bb.x, act),
                cnn_act((v.y - mean) * inv * ww.y + bb.y, act),
                cnn_act((v.z - mean) * inv * ww.z + bb.z, act),
                cnn_act((v.w - mean) * inv * ww.w + bb.w, act));
            o16_4[off4] = tf_pack_float4_u2(o);
        }
    } else {
        int tot = HW * CpG;
        for (int idx = tid; idx < tot; idx += tpg) {
            int pos = idx / CpG, cc = idx - pos * CpG;
            size_t off = (size_t)pos * C + cc;
            o16[off] = __float2half(cnn_act((__half2float(base[off]) - mean) * inv * w[c0 + cc] + b[c0 + cc], act));
        }
    }
}

extern "C" __global__ void unet_concat2_f16(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    __half* __restrict__ dst,
    int M, int C1, int C2)
{
    if (((C1 | C2) & 7) == 0) {
        int C1_8 = C1 >> 3, C2_8 = C2 >> 3, Ct_8 = C1_8 + C2_8;
        int c8 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
        if (c8 >= Ct_8) return;
        const uint4* a8 = reinterpret_cast<const uint4*>(a);
        const uint4* b8 = reinterpret_cast<const uint4*>(b);
        uint4* d8 = reinterpret_cast<uint4*>(dst);
        for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
            d8[(size_t)m * Ct_8 + c8] = (c8 < C1_8) ? a8[(size_t)m * C1_8 + c8] : b8[(size_t)m * C2_8 + (c8 - C1_8)];
        }
        return;
    }
    int Ct = C1 + C2;
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= Ct) return;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        dst[(size_t)m * Ct + c] = (c < C1) ? a[(size_t)m * C1 + c] : b[(size_t)m * C2 + (c - C1)];
    }
}

extern "C" __global__ void unet_upsample2d_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int B, int H, int W, int C, int Ho, int Wo)
{
    int M = B * Ho * Wo;
    if ((C & 7) == 0) {
        int C8 = C >> 3;
        int c8 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
        if (c8 >= C8) return;
        const uint4* s8 = reinterpret_cast<const uint4*>(src);
        uint4* d8 = reinterpret_cast<uint4*>(dst);
        int hwo = Ho * Wo;
        for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
            int bn = m / hwo, rem = m - bn * hwo;
            int oh = rem / Wo, ow = rem - oh * Wo;
            int ih = min(oh * H / Ho, H - 1), iw = min(ow * W / Wo, W - 1);
            d8[(size_t)m * C8 + c8] = s8[(((size_t)bn * H + ih) * W + iw) * C8 + c8];
        }
        return;
    }
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    int hwo = Ho * Wo;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        int bn = m / hwo, rem = m - bn * hwo;
        int oh = rem / Wo, ow = rem - oh * Wo;
        int ih = min(oh * H / Ho, H - 1), iw = min(ow * W / Wo, W - 1);
        dst[(size_t)m * C + c] = src[(((size_t)bn * H + ih) * W + iw) * C + c];
    }
}

extern "C" __global__ void unet_f32_add_f16_to_f16(
    const float* __restrict__ src,
    const __half* __restrict__ res,
    __half* __restrict__ dst,
    int n)
{
    if ((n & 3) == 0) {
        int n4 = n >> 2;
        int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
        if (i >= n4) return;
        float4 v = reinterpret_cast<const float4*>(src)[i];
        if (res) {
            float4 r = tf_unpack_half4_u2(reinterpret_cast<const uint2*>(res)[i]);
            v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
        }
        reinterpret_cast<uint2*>(dst)[i] = tf_pack_float4_u2(v);
        return;
    }
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        float v = src[i] + (res ? __half2float(res[i]) : 0.0f);
        dst[i] = __float2half(v);
    }
}

extern "C" __global__ void unet_add_vec_f16(__half* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = __float2half(__half2float(dst[i]) + src[i]);
}

extern "C" __global__ void unet_add_nchw_to_nhwc_f16(
    __half* __restrict__ dst_nhwc, const float* __restrict__ res_nchw, int B, int C, int H, int W)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int tot = B * C * H * W;
    if (idx >= tot) return;
    int w = idx % W, t = idx / W, h = t % H; t /= H; int c = t % C, b = t / C;
    size_t off = (((size_t)b * H + h) * W + w) * C + c;
    dst_nhwc[off] = __float2half(__half2float(dst_nhwc[off]) + res_nchw[idx]);
}

extern "C" __global__ void unet_add_nchw_f16_to_nhwc_f16(
    __half* __restrict__ dst_nhwc, const __half* __restrict__ res_nchw, int B, int C, int H, int W)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int tot = B * C * H * W;
    if (idx >= tot) return;
    int w = idx % W, t = idx / W, h = t % H; t /= H; int c = t % C, b = t / C;
    size_t off = (((size_t)b * H + h) * W + w) * C + c;
    dst_nhwc[off] = __float2half(__half2float(dst_nhwc[off]) + __half2float(res_nchw[idx]));
}

// 128-bit uint4 im2col for FP16 NHWC when (C_in & 7) == 0 (2x wider than cnn_im2col_vec4_f16_to_f16!)
extern "C" __global__ void unet_im2col_vec8_f16_to_f16(
    const __half* __restrict__ src, __half* __restrict__ col, CnnIm2ColParams p)
{
    int C8 = p.C_in >> 3;
    int K8 = p.Kh * p.Kw * C8;
    int k8 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (k8 >= K8) return;
    int c8 = k8 % C8;
    int kk = k8 / C8;
    int kh = kk / p.Kw, kw = kk - kh * p.Kw;
    int M = p.B * p.H_out * p.W_out;
    int hw = p.H_out * p.W_out;
    const uint4* s8 = reinterpret_cast<const uint4*>(src);
    uint4* d8 = reinterpret_cast<uint4*>(col);
    uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        int bn = m / hw, rem = m - bn * hw;
        int oh = rem / p.W_out, ow = rem - oh * p.W_out;
        int ih = oh * p.sh - p.ph + kh * p.dh;
        int iw = ow * p.sw - p.pw + kw * p.dw;
        uint4 v = (ih >= 0 && ih < p.H_in && iw >= 0 && iw < p.W_in)
            ? s8[(((size_t)bn * p.H_in + ih) * p.W_in + iw) * C8 + c8]
            : z4;
        d8[(size_t)m * K8 + k8] = v;
    }
}

// 128-bit uint4 split of fused QKV [M, 3*C] FP16 -> Q, K, V [M, C] FP16 (C % 8 == 0).
extern "C" __global__ void unet_split3_f16(
    const __half* __restrict__ src,
    __half* __restrict__ q,
    __half* __restrict__ k,
    __half* __restrict__ v,
    int M, int C)
{
    const int C8 = C >> 3;
    const int c8 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c8 >= C8) return;
    const uint4* s8 = reinterpret_cast<const uint4*>(src);
    uint4* q8 = reinterpret_cast<uint4*>(q);
    uint4* k8 = reinterpret_cast<uint4*>(k);
    uint4* v8 = reinterpret_cast<uint4*>(v);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        const size_t sb = (size_t)m * (size_t)(3 * C8) + (size_t)c8;
        const size_t db = (size_t)m * (size_t)C8 + (size_t)c8;
        q8[db] = s8[sb];
        k8[db] = s8[sb + (size_t)C8];
        v8[db] = s8[sb + (size_t)(2 * C8)];
    }
}

// 128-bit uint4 split of fused KV [M, 2*C] FP16 -> K, V [M, C] FP16 (C % 8 == 0).
extern "C" __global__ void unet_split2_f16(
    const __half* __restrict__ src,
    __half* __restrict__ k,
    __half* __restrict__ v,
    int M, int C)
{
    const int C8 = C >> 3;
    const int c8 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c8 >= C8) return;
    const uint4* s8 = reinterpret_cast<const uint4*>(src);
    uint4* k8 = reinterpret_cast<uint4*>(k);
    uint4* v8 = reinterpret_cast<uint4*>(v);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        const size_t sb = (size_t)m * (size_t)(2 * C8) + (size_t)c8;
        const size_t db = (size_t)m * (size_t)C8 + (size_t)c8;
        k8[db] = s8[sb];
        v8[db] = s8[sb + (size_t)C8];
    }
}

// Fused packed-QKV [B, S, 3*H*64] FP16 FlashAttention-2 (Dh=64, non-causal self-attention) -> Out [B, S, H*64] FP16.
// Eliminates unet_split3_f16 launch & 1.1-2.2 GB DRAM copy across all 70 SDXL self-attention blocks!
// Grid: ((S + 63)/64, H, B), Block: (128, 1, 1).
extern "C" __global__ void unet_fa2_hd64_qkv_f16(
    const __half* __restrict__ QKV,
    __half* __restrict__ Out,
    int B, int S, int H, float scale)
{
    const int b  = (int)blockIdx.z;
    const int h  = (int)blockIdx.y;
    const int q0 = (int)blockIdx.x * 64;
    if (b >= B || h >= H || q0 >= S) return;

    const int tid   = (int)threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int D = H * 64;
    const int D3 = D * 3;
    const size_t b_qkv_base = (size_t)b * (size_t)S * (size_t)D3 + (size_t)h * 64;
    const size_t b_out_base = (size_t)b * (size_t)S * (size_t)D + (size_t)h * 64;
    const __half* Q = QKV;
    const __half* K = QKV + D;
    const __half* V = QKV + 2 * D;

#if defined(TF_HAS_MMA_SM75) && TF_HAS_MMA_SM75
    const int grp   = lane >> 2;
    const int t_grp = lane & 3;

    constexpr float LOG2E = 1.4426950408889634f;
    const float q_scale = scale * LOG2E;
    constexpr int K_STRIDE = 72; // 64 + 8 half padding

    const int gq0 = q0 + warp * 16 + grp;
    const int gq1 = gq0 + 8;
    uint32_t q_reg[4][4];
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const int c_lo = kk * 16 + t_grp * 2;
        const int c_hi = c_lo + 8;
        if (gq0 < S) {
            const __half* qr0 = Q + b_qkv_base + (size_t)gq0 * D3;
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(qr0 + c_lo));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(qr0 + c_hi));
            q_reg[kk][0] = tf_pack_f32x2_to_f16x2(f0.x * q_scale, f0.y * q_scale);
            q_reg[kk][2] = tf_pack_f32x2_to_f16x2(f2.x * q_scale, f2.y * q_scale);
        } else {
            q_reg[kk][0] = 0u; q_reg[kk][2] = 0u;
        }
        if (gq1 < S) {
            const __half* qr1 = Q + b_qkv_base + (size_t)gq1 * D3;
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(qr1 + c_lo));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(qr1 + c_hi));
            q_reg[kk][1] = tf_pack_f32x2_to_f16x2(f1.x * q_scale, f1.y * q_scale);
            q_reg[kk][3] = tf_pack_f32x2_to_f16x2(f3.x * q_scale, f3.y * q_scale);
        } else {
            q_reg[kk][1] = 0u; q_reg[kk][3] = 0u;
        }
    }

    __shared__ __align__(16) __half sK[2][32 * K_STRIDE];
    __shared__ __align__(16) __half sV[2][32 * K_STRIDE];

    float o_acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const int k_ld_row = lane & 7;
    const int k_ld_col = ((lane >> 3) & 1) * 8;
    const int v_ld_row = lane & 15;
    const int k_full_end = S & ~31;

    auto load_tile_async = [&](int stage, int k_tile, bool check_sk) {
        #pragma unroll
        for (int idx = tid; idx < 32 * 8; idx += 128) {
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            const int gk = k_tile + r;
            const bool ok = !check_sk || (gk < S);
            const size_t ro = b_qkv_base + (size_t)(ok ? gk : 0) * D3 + c8;
            tf_cp_async_16_zero(sK[stage] + r * K_STRIDE + c8, K + ro, ok);
            tf_cp_async_16_zero(sV[stage] + r * K_STRIDE + c8, V + ro, ok);
        }
        tf_cp_async_commit();
    };

    if (k_full_end > 0) {
        int stage = 0;
        load_tile_async(stage, 0, false);
        for (int k0 = 0; k0 < k_full_end; k0 += 32) {
            const int next_k0 = k0 + 32;
            if (next_k0 < k_full_end) {
                load_tile_async(stage ^ 1, next_k0, false);
                tf_cp_async_wait_group<1>();
            } else {
                tf_cp_async_wait_all();
            }
            __syncthreads();

            const __half* curK = sK[stage];
            const __half* curV = sV[stage];
            float s_acc[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b0, b1;
                    tf_ldmatrix_x2(b0, b1, curK + (nt * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                    tf_mma_m16n8k16_f16_f32_compat(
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
                    const float a0 = tf_ex2_ftz(fmaxf(m0 - mb0, -115.0f));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
                    l0 *= a0; m0 = mb0;
                }
                if (mb1 > m1) {
                    const float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
                    l1 *= a1; m1 = mb1;
                }
            }
            float lb0 = 0.0f, lb1 = 0.0f;
            uint32_t p_reg[2][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float p0 = tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f));
                const float p1 = tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f));
                const float p2 = tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f));
                const float p3 = tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f));
                lb0 += p0 + p1; lb1 += p2 + p3;
                p_reg[nt >> 1][(nt & 1) * 2 + 0] = tf_pack_f32x2_to_f16x2(p0, p1);
                p_reg[nt >> 1][(nt & 1) * 2 + 1] = tf_pack_f32x2_to_f16x2(p2, p3);
            }
            lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
            lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
            l0 += lb0; l1 += lb1;

            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int row_ld = kk * 16 + v_ld_row;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t vb0, vb1;
                    tf_ldmatrix_x2_trans(vb0, vb1, curV + row_ld * K_STRIDE + j * 8);
                    tf_mma_m16n8k16_f16_f32_compat(
                        o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                        p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                        vb0, vb1,
                        o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
                }
            }
            __syncthreads();
            stage ^= 1;
        }
    }

    for (int k0 = k_full_end; k0 < S; k0 += 32) {
        load_tile_async(0, k0, true);
        tf_cp_async_wait_all();
        __syncthreads();
        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK[0] + (nt * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                tf_mma_m16n8k16_f16_f32_compat(
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                    q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                    b0, b1,
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
            }
        }
        float mb0 = -INFINITY, mb1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int gk0 = k0 + nt * 8 + t_grp * 2;
            if (gk0 >= S) { s_acc[nt][0] = -INFINITY; s_acc[nt][2] = -INFINITY; }
            if (gk0 + 1 >= S) { s_acc[nt][1] = -INFINITY; s_acc[nt][3] = -INFINITY; }
            mb0 = fmaxf(mb0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            mb1 = fmaxf(mb1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1)); mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1)); mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));
        if (m0 == -INFINITY) { m0 = mb0; l0 = 0.0f; }
        else if (mb0 > m0) {
            const float a0 = tf_ex2_ftz(fmaxf(m0 - mb0, -115.0f));
            #pragma unroll
            for (int j = 0; j < 8; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
            l0 *= a0; m0 = mb0;
        }
        if (m1 == -INFINITY) { m1 = mb1; l1 = 0.0f; }
        else if (mb1 > m1) {
            const float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
            #pragma unroll
            for (int j = 0; j < 8; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
            l1 *= a1; m1 = mb1;
        }
        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int gk0 = k0 + nt * 8 + t_grp * 2;
            const float p0 = (gk0 < S && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f)) : 0.0f;
            const float p1 = (gk0 + 1 < S && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f)) : 0.0f;
            const float p2 = (gk0 < S && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f)) : 0.0f;
            const float p3 = (gk0 + 1 < S && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f)) : 0.0f;
            lb0 += p0 + p1; lb1 += p2 + p3;
            p_reg[nt >> 1][(nt & 1) * 2 + 0] = tf_pack_f32x2_to_f16x2(p0, p1);
            p_reg[nt >> 1][(nt & 1) * 2 + 1] = tf_pack_f32x2_to_f16x2(p2, p3);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int row_ld = kk * 16 + v_ld_row;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t vb0, vb1;
                tf_ldmatrix_x2_trans(vb0, vb1, sV[0] + row_ld * K_STRIDE + j * 8);
                tf_mma_m16n8k16_f16_f32_compat(
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = 1.0f / fmaxf(l0, 1e-20f);
    const float inv_l1 = 1.0f / fmaxf(l1, 1e-20f);
    if (gq0 < S) {
        __half* dst = Out + b_out_base + (size_t)gq0 * D;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = j * 8 + t_grp * 2;
            *reinterpret_cast<uint32_t*>(dst + col) =
                tf_pack_f32x2_to_f16x2(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
        }
    }
    if (gq1 < S) {
        __half* dst = Out + b_out_base + (size_t)gq1 * D;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = j * 8 + t_grp * 2;
            *reinterpret_cast<uint32_t*>(dst + col) =
                tf_pack_f32x2_to_f16x2(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
        }
    }
#else
    // Portable SM < 75 fallback: 4 warps x 16 query rows = 64 rows, 2 dims per lane (32 lanes x 2 = 64).
    const int d0 = lane * 2;
    for (int qi = 0; qi < 16; ++qi) {
        const int gq = q0 + warp * 16 + qi;
        if (gq >= S) break;
        const __half* qr = Q + b_qkv_base + (size_t)gq * D3;
        const float qv0 = __half2float(qr[d0]) * scale;
        const float qv1 = __half2float(qr[d0 + 1]) * scale;
        float mx = -INFINITY, sum = 0.0f, o0 = 0.0f, o1 = 0.0f;
        for (int k = 0; k < S; ++k) {
            const size_t ko = b_qkv_base + (size_t)k * D3;
            const float dot = tf_warp_sum(qv0 * __half2float(K[ko + d0]) + qv1 * __half2float(K[ko + d0 + 1]));
            const float nmx = fmaxf(mx, dot);
            const float a = (mx > -INFINITY) ? expf(mx - nmx) : 0.0f;
            const float p = expf(dot - nmx);
            o0 = o0 * a + p * __half2float(V[ko + d0]);
            o1 = o1 * a + p * __half2float(V[ko + d0 + 1]);
            sum = sum * a + p;
            mx = nmx;
        }
        const float inv = 1.0f / fmaxf(sum, 1e-20f);
        __half* dst = Out + b_out_base + (size_t)gq * D;
        dst[d0] = __float2half(o0 * inv);
        dst[d0 + 1] = __float2half(o1 * inv);
    }
#endif
}

// ---------------------------------------------------------------------------
// 3x3 convolution (stride 1, padding 1) as Winograd F(2x2, 3x3) in one kernel, NHWC FP16 in and out, FP32 sums.
// Every frequency is a sum of only 4 pixels, so a warp makes its operands itself, from the L1 cache straight into
// the registers of mma. No transformed picture goes through memory.
// Block: 16 x 16 pixels and 32 output channels. Warp: one row of the frequencies (4 of 16) for 32 tiles, 8 x 4.
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
// W [Co, 9, Ci] -> G [Co / 32][Ci / 32][16 frequencies][4 groups of 8 outputs][32 lanes][8]: a lane reads 16 bytes.
extern "C" __global__ void unet_wino_pack_f16(const __half* __restrict__ W, __half* __restrict__ G, int Co, int Ci) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x, n = blockIdx.y * blockDim.y + threadIdx.y;
    if (k >= Ci || n >= Co) return;
    float g[3][3], t[4][3];
#pragma unroll
    for (int a = 0; a < 9; ++a) g[a / 3][a % 3] = __half2float(W[((size_t)n * 9 + a) * Ci + k]);
#pragma unroll
    for (int b = 0; b < 3; ++b) {
        t[0][b] = g[0][b];
        t[1][b] = 0.5f * (g[0][b] + g[1][b] + g[2][b]);
        t[2][b] = 0.5f * (g[0][b] - g[1][b] + g[2][b]);
        t[3][b] = g[2][b];
    }
    // mma m16n8k16: a lane holds outputs 2 (lane >> 4) x 8 + lane bit 2 of inputs 2 (lane & 3) and 8 further.
    const int r = n & 31, lane = (2 * (r >> 3) + (r & 1)) * 4 + ((k & 31) >> 3);
    __half* o = G + ((size_t)(n >> 5) * (Ci >> 5) + (k >> 5)) * 16384 + (((r >> 1) & 3) * 32 + lane) * 8 + (k & 7);
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        o[(a * 4 + 0) * 1024] = __float2half(t[a][0]);
        o[(a * 4 + 1) * 1024] = __float2half(0.5f * (t[a][0] + t[a][1] + t[a][2]));
        o[(a * 4 + 2) * 1024] = __float2half(0.5f * (t[a][0] - t[a][1] + t[a][2]));
        o[(a * 4 + 3) * 1024] = __float2half(t[a][2]);
    }
}

__device__ __forceinline__ half2 unet_h2(unsigned v) { return *reinterpret_cast<const half2*>(&v); }
__device__ __forceinline__ unsigned unet_u32(half2 v) { return *reinterpret_cast<const unsigned*>(&v); }
__device__ __forceinline__ uint4 unet_add(uint4 a, uint4 b) {
    return make_uint4(unet_u32(__hadd2(unet_h2(a.x), unet_h2(b.x))), unet_u32(__hadd2(unet_h2(a.y), unet_h2(b.y))),
                      unet_u32(__hadd2(unet_h2(a.z), unet_h2(b.z))), unet_u32(__hadd2(unet_h2(a.w), unet_h2(b.w))));
}
__device__ __forceinline__ uint4 unet_sub(uint4 a, uint4 b) {
    return make_uint4(unet_u32(__hsub2(unet_h2(a.x), unet_h2(b.x))), unet_u32(__hsub2(unet_h2(a.y), unet_h2(b.y))),
                      unet_u32(__hsub2(unet_h2(a.z), unet_h2(b.z))), unet_u32(__hsub2(unet_h2(a.w), unet_h2(b.w))));
}
__device__ __forceinline__ uint4 unet_fma(uint4 a, half2 s, uint4 b) {
    return make_uint4(
        unet_u32(__hfma2(unet_h2(a.x), s, unet_h2(b.x))), unet_u32(__hfma2(unet_h2(a.y), s, unet_h2(b.y))),
        unet_u32(__hfma2(unet_h2(a.z), s, unet_h2(b.z))), unet_u32(__hfma2(unet_h2(a.w), s, unet_h2(b.w))));
}

// H and W are multiples of 16, Co of 32. dst may be res, but not src. A place is 16 x 16 pixels; a band of places goes
// through all output channels before the next one starts, so that its pixels are read from memory once.
template <int Ci>
__device__ __forceinline__ void unet_wino_conv(
    const __half* src, const char* G, const float* bias, const __half* res, __half* dst, int B, int H, int W, int Co,
    int band)
{
    __shared__ __align__(16) float sm[2][4][32][32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, i = warp & 3, half = warp >> 2;
    const int g = lane >> 2, t = lane & 3, chunks = Ci >> 5, col = Ci * 2;
    const int ny = H >> 4, nx = W >> 4, places = B * ny * nx, slices = Co >> 5;
    const int first_place = blockIdx.x / (band * slices) * band, now = blockIdx.x - first_place * slices;
    const int wide = min(band, places - first_place), at = first_place + now % wide, slice = now / wide;
    const int b = at / (ny * nx), by = at / nx % ny, bx = at % nx;
    // Row i of the frequencies takes the pixel rows 0 - 2, 1 + 2, 2 - 1 and 1 - 3 of a tile: a + s b.
    const int y0 = by * 16 + half * 8 + (g >> 1) * 2 - 1, x0 = bx * 16 + (g & 1) * 8 - 1;
    const int ya = y0 + ((0x1210 >> (i * 4)) & 3), yb = y0 + ((0x3122 >> (i * 4)) & 3);
    // Outside the picture is zero. Only the first row of a tile or the last can be there: without row a (i = 0) the
    // sum is b - 2 b, without row b (i = 3) a + 0 a. Of the columns only the first and the last can be missing.
    const bool has_a = ya >= 0, has_b = yb < H, first = x0 >= 0, last = x0 + 9 < W;
    const half2 s = __float2half2_rn(!has_a ? -2.0f : !has_b ? 0.0f : i == 1 ? 1.0f : -1.0f);
    const char* image = reinterpret_cast<const char*>(src + (size_t)b * H * W * Ci);
    const char* pa = image + (((long long)(has_a ? ya : yb) * W + x0) * Ci + t * 8) * 2;
    const char* pb = image + (((long long)(has_b ? yb : ya) * W + x0) * Ci + t * 8) * 2;
    const char* pg = G + (size_t)slice * chunks * 32768 + i * 8192 + lane * 16;
    float c[4][2][4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int n = 0; n < 4; ++n) c[j][e][n][0] = c[j][e][n][1] = c[j][e][n][2] = c[j][e][n][3] = 0.0f;
#pragma unroll 1
    for (int h = 0; h < chunks; ++h, pa += 64, pb += 64, pg += 32768) {
        uint4 v[10];
#pragma unroll
        for (int m = 0; m < 10; ++m) {
            if ((m == 0 && !first) || (m == 9 && !last)) { v[m] = make_uint4(0, 0, 0, 0); continue; }
            const uint4 p = *reinterpret_cast<const uint4*>(pa + m * col);
            v[m] = unet_fma(*reinterpret_cast<const uint4*>(pb + m * col), s, p);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 a[4], w[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) w[n] = *reinterpret_cast<const uint4*>(pg + j * 2048 + n * 512);
#pragma unroll
            for (int e = 0; e < 4; ++e)
                a[e] = j == 0   ? unet_sub(v[2 * e], v[2 * e + 2])
                       : j == 1 ? unet_add(v[2 * e + 1], v[2 * e + 2])
                       : j == 2 ? unet_sub(v[2 * e + 2], v[2 * e + 1])
                                : unet_sub(v[2 * e + 1], v[2 * e + 3]);
#pragma unroll
            for (int k = 0; k < 2; ++k)
#pragma unroll
                for (int e = 0; e < 2; ++e)
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        float* d = c[j][e][n];
                        const uint4 l = a[2 * e], r = a[2 * e + 1];
                        if (k == 0)
                            tf_mma_m16n8k16_f16_f32_compat(d[0], d[1], d[2], d[3], l.x, r.x, l.y, r.y, w[n].x, w[n].y,
                                                           d[0], d[1], d[2], d[3]);
                        else
                            tf_mma_m16n8k16_f16_f32_compat(d[0], d[1], d[2], d[3], l.z, r.z, l.w, r.w, w[n].z, w[n].w,
                                                           d[0], d[1], d[2], d[3]);
                    }
        }
    }
    // A warp joins its 4 frequencies to the 2 pixel columns of a tile. The 4 warps of a set meet in shared memory,
    // one column at a time. Tile of row r + 8 k of group e of an mma: 2 e + k to the right of tile (r >> 1, 4 (r & 1)).
    const int set = tid >> 7, tile = (tid >> 2) & 31;
    const int y = by * 16 + set * 8 + (tile >> 3) * 2, x = bx * 16 + (tile & 7) * 2;
    const float* pbias = bias + slice * 32 + t * 8;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (r) __syncthreads();
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float q[8];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int k = (e & 1) * 2 + (n & 1);
                const float f0 = c[0][e >> 1][n >> 1][k], f1 = c[1][e >> 1][n >> 1][k];
                const float f2 = c[2][e >> 1][n >> 1][k], f3 = c[3][e >> 1][n >> 1][k];
                q[n] = r ? f1 - f2 - f3 : f0 + f1 + f2;
            }
            float4* o = reinterpret_cast<float4*>(&sm[half][i][(g >> 1) * 8 + (g & 1) * 4 + e][t * 8]);
            o[0] = make_float4(q[0], q[1], q[2], q[3]);
            o[1] = make_float4(q[4], q[5], q[6], q[7]);
        }
        __syncthreads();
        float z[4][8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 u = *reinterpret_cast<const float4*>(&sm[set][k][tile][t * 8]);
            const float4 d = *reinterpret_cast<const float4*>(&sm[set][k][tile][t * 8 + 4]);
            z[k][0] = u.x; z[k][1] = u.y; z[k][2] = u.z; z[k][3] = u.w;
            z[k][4] = d.x; z[k][5] = d.y; z[k][6] = d.z; z[k][7] = d.w;
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const size_t o = (((size_t)b * H + y + p) * W + x + r) * Co + slice * 32 + t * 8;
            float q[8];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                q[n] = p ? z[1][n] - z[2][n] - z[3][n] : z[0][n] + z[1][n] + z[2][n];
                if (bias) q[n] += pbias[n];
            }
            if (res) {
                const uint4 old = *reinterpret_cast<const uint4*>(res + o);
                const float4 u = tf_unpack_half4_u2(make_uint2(old.x, old.y));
                const float4 d = tf_unpack_half4_u2(make_uint2(old.z, old.w));
                q[0] += u.x; q[1] += u.y; q[2] += u.z; q[3] += u.w;
                q[4] += d.x; q[5] += d.y; q[6] += d.z; q[7] += d.w;
            }
            *reinterpret_cast<uint4*>(dst + o) =
                make_uint4(tf_pack_f32x2_to_f16x2(q[0], q[1]), tf_pack_f32x2_to_f16x2(q[2], q[3]),
                           tf_pack_f32x2_to_f16x2(q[4], q[5]), tf_pack_f32x2_to_f16x2(q[6], q[7]));
        }
    }
}

// The input channels are a constant of the kernel: the loop then reads all pixels of a tile from two addresses.
#define UNET_WINO_ARGS const __half* src, const char* G, const float* bias, const __half* res, __half* dst, int B, int H, int W, int Co, int band
extern "C" __global__ __launch_bounds__(256) void unet_wino_conv_320_f16(UNET_WINO_ARGS) { unet_wino_conv<320>(src, G, bias, res, dst, B, H, W, Co, band); }
extern "C" __global__ __launch_bounds__(256) void unet_wino_conv_640_f16(UNET_WINO_ARGS) { unet_wino_conv<640>(src, G, bias, res, dst, B, H, W, Co, band); }
extern "C" __global__ __launch_bounds__(256) void unet_wino_conv_960_f16(UNET_WINO_ARGS) { unet_wino_conv<960>(src, G, bias, res, dst, B, H, W, Co, band); }
extern "C" __global__ __launch_bounds__(256) void unet_wino_conv_1280_f16(UNET_WINO_ARGS) { unet_wino_conv<1280>(src, G, bias, res, dst, B, H, W, Co, band); }
extern "C" __global__ __launch_bounds__(256) void unet_wino_conv_1920_f16(UNET_WINO_ARGS) { unet_wino_conv<1920>(src, G, bias, res, dst, B, H, W, Co, band); }
extern "C" __global__ __launch_bounds__(256) void unet_wino_conv_2560_f16(UNET_WINO_ARGS) { unet_wino_conv<2560>(src, G, bias, res, dst, B, H, W, Co, band); }
#undef UNET_WINO_ARGS

// First product of the GEGLU feed-forward and the gate in one kernel: out [M, 4 C] = (a + bias) * gelu(b + bias) with
// [a | b] = X [M, C] W [8 C, C]^T. The product on its own writes 8 C numbers for a row, which the gate reads back.
// Warp: 64 rows of X and 32 hidden units, their a and their b. A lane reads 8 neighbouring inputs of a row of X and
// of W, and holds a and b of the same units.
template <int C>
__device__ __forceinline__ void unet_ff_gate(
    const __half* X, const __half* W, const float* bias, __half* out, int M, int rows_first)
{
    constexpr int N = 4 * C, row = C * 2;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int rows = M / 256, cols = N / 64, at = blockIdx.x;
    const int m0 = ((rows_first ? at % rows : at / cols) * 4 + (warp >> 1)) * 64;
    const int h0 = ((rows_first ? at / rows : at % cols) * 2 + (warp & 1)) * 32;
    const char* px = reinterpret_cast<const char*>(X + (size_t)(m0 + g) * C + t * 8);
    const char* pw = reinterpret_cast<const char*>(W + (size_t)(h0 + (g >> 1) * 8 + (g & 1)) * C + t * 8);
    float c[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.0f;
#pragma unroll 1
    for (int h = 0; h < C / 32; ++h, px += 64, pw += 64) {
        uint4 x[8], w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = *reinterpret_cast<const uint4*>(px + i * 8 * row);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            w[j] = *reinterpret_cast<const uint4*>(pw + (long long)((j & 1) * N + (j >> 1) * 2) * row);
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float* d = c[i][j];
                    const uint4 l = x[2 * i], r = x[2 * i + 1];
                    if (k == 0)
                        tf_mma_m16n8k16_f16_f32_compat(d[0], d[1], d[2], d[3], l.x, r.x, l.y, r.y, w[j].x, w[j].y,
                                                       d[0], d[1], d[2], d[3]);
                    else
                        tf_mma_m16n8k16_f16_f32_compat(d[0], d[1], d[2], d[3], l.z, r.z, l.w, r.w, w[j].z, w[j].w,
                                                       d[0], d[1], d[2], d[3]);
                }
    }
    float ba[8], bb[8];
#pragma unroll
    for (int n = 0; n < 8; ++n) { ba[n] = bias[h0 + t * 8 + n]; bb[n] = bias[N + h0 + t * 8 + n]; }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float q[8];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int j = n >> 1 << 1, e = (i & 1) * 2 + (n & 1);
            q[n] = (c[i >> 1][j][e] + ba[n]) * tf_geluf(c[i >> 1][j + 1][e] + bb[n]);
        }
        *reinterpret_cast<uint4*>(out + (size_t)(m0 + i * 8 + g) * N + h0 + t * 8) =
            make_uint4(tf_pack_f32x2_to_f16x2(q[0], q[1]), tf_pack_f32x2_to_f16x2(q[2], q[3]),
                       tf_pack_f32x2_to_f16x2(q[4], q[5]), tf_pack_f32x2_to_f16x2(q[6], q[7]));
    }
}
#define UNET_FF_ARGS const __half* X, const __half* W, const float* bias, __half* out, int M, int rows_first
extern "C" __global__ __launch_bounds__(256) void unet_ff_gate_320_f16(UNET_FF_ARGS) { unet_ff_gate<320>(X, W, bias, out, M, rows_first); }
extern "C" __global__ __launch_bounds__(256) void unet_ff_gate_640_f16(UNET_FF_ARGS) { unet_ff_gate<640>(X, W, bias, out, M, rows_first); }
extern "C" __global__ __launch_bounds__(256) void unet_ff_gate_1280_f16(UNET_FF_ARGS) { unet_ff_gate<1280>(X, W, bias, out, M, rows_first); }
#undef UNET_FF_ARGS

// Self-attention of heads that are D wide, without shared memory and without barriers. Q and K [B S, stride] FP16, V
// transposed [H D, B S] FP16, out [B S, H D] FP16. A warp keeps 16 R queries of one head in registers and walks over the
// keys, 32 at a time; every operand comes from the L1 cache in the layout of the tensor cores. The softmax runs with a
// maximum that grows on the way, as in the kernels above.
// A row of D numbers: a lane holds 8 neighbours of every 32, and 2 of every 8 that are left over.
template <int D>
__device__ __forceinline__ void unet_sa_row(const char* row, int t, uint32_t* r)
{
#pragma unroll
    for (int i = 0; i < D / 32; ++i) {
        const uint4 u = *reinterpret_cast<const uint4*>(row + i * 64 + t * 16);
        r[4 * i] = u.x; r[4 * i + 1] = u.y; r[4 * i + 2] = u.z; r[4 * i + 3] = u.w;
    }
#pragma unroll
    for (int i = D / 32 * 4; i < D / 8; ++i) r[i] = *reinterpret_cast<const uint32_t*>(row + i * 16 + t * 4);
}

template <int D, int R>
__device__ __forceinline__ void unet_self_attn(
    const __half* Q, const __half* K, const __half* VT, __half* out, int B, int S, int H, int stride, float scale)
{
    constexpr int N = D / 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int b = blockIdx.z, h = blockIdx.y, q0 = (blockIdx.x * 4 + warp) * 16 * R;
    const long long row = (long long)stride * 2, row_v = (long long)B * S * 2, row_o = (long long)H * D * 2;
    const char* pq = reinterpret_cast<const char*>(Q) + ((long long)b * S + q0 + g) * row + h * D * 2;
    const char* pk = reinterpret_cast<const char*>(K) + ((long long)b * S + (g >> 1) * 8 + (g & 1)) * row + h * D * 2;
    const char* pv = reinterpret_cast<const char*>(VT) + (long long)h * D * row_v + (long long)b * S * 2;

    uint32_t q[R][2][N];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            unet_sa_row<D>(pq + (r * 16 + e * 8) * row, t, q[r][e]);
#pragma unroll
            for (int i = 0; i < N; ++i) {
                const float2 u = __half22float2(*reinterpret_cast<const __half2*>(&q[r][e][i]));
                const float f = scale * 1.4426950408889634f;   // powers of two below
                q[r][e][i] = tf_pack_f32x2_to_f16x2(u.x * f, u.y * f);
            }
        }
    int dim[N];   // of the D numbers, the one that lane group g holds in register j
#pragma unroll
    for (int j = 0; j < N; ++j) dim[j] = j < D / 32 * 4 ? (j >> 2) * 32 + (g >> 1) * 8 + (j & 3) * 2 + (g & 1) : j * 8 + g;
    float o[R][N][4], top[R][2], sum[R][2];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        top[r][0] = top[r][1] = -INFINITY;
        sum[r][0] = sum[r][1] = 0.0f;
#pragma unroll
        for (int j = 0; j < N; ++j) o[r][j][0] = o[r][j][1] = o[r][j][2] = o[r][j][3] = 0.0f;
    }

#pragma unroll 1
    for (int k0 = 0; k0 < S; k0 += 32) {
        uint32_t k[4][N];
        uint4 v[N];
#pragma unroll
        for (int n = 0; n < 4; ++n) unet_sa_row<D>(pk + (k0 + 2 * n) * row, t, k[n]);
#pragma unroll
        for (int j = 0; j < N; ++j) v[j] = *reinterpret_cast<const uint4*>(pv + dim[j] * row_v + k0 * 2 + t * 16);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float s[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
                for (int i = 0; i + 1 < N; i += 2)
                    tf_mma_m16n8k16_f16_f32_compat(s[n][0], s[n][1], s[n][2], s[n][3],
                                                   q[r][0][i], q[r][1][i], q[r][0][i + 1], q[r][1][i + 1],
                                                   k[n][i], k[n][i + 1], s[n][0], s[n][1], s[n][2], s[n][3]);
                if (N & 1)
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                                 : "+f"(s[n][0]), "+f"(s[n][1]), "+f"(s[n][2]), "+f"(s[n][3])
                                 : "r"(q[r][0][N - 1]), "r"(q[r][1][N - 1]), "r"(k[n][N - 1]));
            }
            uint32_t p[4][2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float m = s[0][2 * e];
#pragma unroll
                for (int n = 0; n < 4; ++n) m = fmaxf(m, fmaxf(s[n][2 * e], s[n][2 * e + 1]));
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                if (m > top[r][e]) {
                    const float less = tf_ex2_ftz(top[r][e] - m);
                    top[r][e] = m;
                    sum[r][e] *= less;
#pragma unroll
                    for (int j = 0; j < N; ++j) { o[r][j][2 * e] *= less; o[r][j][2 * e + 1] *= less; }
                }
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const float x = tf_ex2_ftz(s[n][2 * e] - top[r][e]), y = tf_ex2_ftz(s[n][2 * e + 1] - top[r][e]);
                    sum[r][e] += x + y;
                    p[n][e] = tf_pack_f32x2_to_f16x2(x, y);
                }
            }
#pragma unroll
            for (int j = 0; j < N; ++j) {
                float* d = o[r][j];
                tf_mma_m16n8k16_f16_f32_compat(d[0], d[1], d[2], d[3], p[0][0], p[0][1], p[1][0], p[1][1],
                                               v[j].x, v[j].y, d[0], d[1], d[2], d[3]);
                tf_mma_m16n8k16_f16_f32_compat(d[0], d[1], d[2], d[3], p[2][0], p[2][1], p[3][0], p[3][1],
                                               v[j].z, v[j].w, d[0], d[1], d[2], d[3]);
            }
        }
    }

    char* po = reinterpret_cast<char*>(out) + ((long long)b * S + q0 + g) * row_o + h * D * 2;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float n = sum[r][e];
            n += __shfl_xor_sync(0xffffffffu, n, 1);
            n += __shfl_xor_sync(0xffffffffu, n, 2);
            n = 1.0f / n;
            char* to = po + (r * 16 + e * 8) * row_o;
            uint32_t u[N];
#pragma unroll
            for (int j = 0; j < N; ++j) u[j] = tf_pack_f32x2_to_f16x2(o[r][j][2 * e] * n, o[r][j][2 * e + 1] * n);
#pragma unroll
            for (int i = 0; i < D / 32; ++i)
                *reinterpret_cast<uint4*>(to + i * 64 + t * 16) = make_uint4(u[4 * i], u[4 * i + 1], u[4 * i + 2], u[4 * i + 3]);
#pragma unroll
            for (int i = D / 32 * 4; i < N; ++i) *reinterpret_cast<uint32_t*>(to + i * 16 + t * 4) = u[i];
        }
}
#define UNET_SA_ARGS const __half* Q, const __half* K, const __half* VT, __half* out, int B, int S, int H, int stride, float scale
extern "C" __global__ __launch_bounds__(128) void unet_self_attn_hd40_f16(UNET_SA_ARGS) { unet_self_attn<40, 4>(Q, K, VT, out, B, S, H, stride, scale); }
extern "C" __global__ __launch_bounds__(128) void unet_self_attn_hd64_f16(UNET_SA_ARGS) { unet_self_attn<64, 2>(Q, K, VT, out, B, S, H, stride, scale); }
#undef UNET_SA_ARGS
#endif
