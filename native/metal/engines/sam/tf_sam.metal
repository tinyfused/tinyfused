// SPDX-License-Identifier: MIT
// tinyfused bare-Metal SAM (Segment Anything ViT-B/L/H) Metal Shading Language Kernel Suite
// Zero PyTorch / MLX / CoreML dependencies — macOS Metal 3 & Metal 4 compatible.
//
// Highlights:
//   - Steel-style simdgroup_half8x8 RelPos FlashAttention-2 for BOTH Global (64x64) and
//     Windowed (14x14, 25 windows) blocks: caches 1D decomposed rel-pos projections in
//     threadgroup SRAM and adds Rh[qi, ky] + Rw[qi, kx] inside the online-softmax loop —
//     ZERO 4096x4096 attention or rel-pos bias matrix in DRAM!
//   - Fused padded-token window QKV prep (zero separate window_partition/unpartition copies
//     and 16.4% fewer QKV+Proj GEMM FLOPs on all 8 windowed blocks!).
//   - Antialiased PIL-compatible triangle-filter GPU preprocess -> patch-packed [4096, 768].
//   - Fast-math-safe exact A&S 7.1.26 erf GELU, clamped exp, two-pass FP32 LayerNorm with
//     separate threadgroup reduction buffers (zero WAR race, zero FP16 overflow).
//   - Full FP32 PromptEncoder, TwoWayTransformer MaskDecoder, ConvTranspose2d pixel-shuffle
//     upscaling, and two-step exact align_corners=False bilinear mask postprocessing on GPU.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// =========================================================================
// Fast-Math-Safe Math Helpers
// =========================================================================
inline float sam_exp(float x) {
    return exp(clamp(x, -80.0f, 80.0f));
}

inline float sam_exp2(float x) {
    return fast::exp2(clamp(x, -120.0f, 120.0f));
}

// Abramowitz & Stegun 7.1.26 exact erf (max err 1.5e-7, 0 NaNs under MTLMathModeFast)
inline float sam_erf(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    if (ax >= 6.0f) return s;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return s * (1.0f - poly * exp(-ax * ax));
}

inline float sam_gelu(float x) {
    return 0.5f * x * (1.0f + sam_erf(x * 0.7071067811865475f));
}

// =========================================================================
// 1. GPU PREPROCESS (PIL Triangle-Filter Antialiased Resize + Normalize + Pad -> Patch [4096, 768])
// =========================================================================
struct SamResizeParams {
    int in_h, in_w;
    int out_h, out_w;
    int is_bgr;
    int pad0;
};

kernel void sam_resize_h(
    device const uchar* src [[buffer(0)]],
    device float* tmp [[buffer(1)]],
    constant SamResizeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int ox = int(gid.x);
    int y  = int(gid.y);
    if (ox >= p.out_w || y >= p.in_h) return;

    float scale = float(p.in_w) / float(p.out_w);
    float fscale = max(scale, 1.0f);
    float support = fscale;
    float center = (float(ox) + 0.5f) * scale;
    int xmin = max(0, int(floor(center - support + 0.5f)));
    int xmax = min(p.in_w, int(floor(center + support + 0.5f)));

    float wsum = 0.0f;
    for (int ix = xmin; ix < xmax; ++ix) {
        float d = fabs((float(ix) + 0.5f - center) / fscale);
        if (d < 1.0f) wsum += (1.0f - d);
    }
    float inv = (wsum > 0.0f) ? (4194304.0f / wsum) : 0.0f; // 2^22 exact Pillow fixed-point!
    int3 acc = int3(1 << 21);
    int row_base = y * p.in_w * 3;
    for (int ix = xmin; ix < xmax; ++ix) {
        float d = fabs((float(ix) + 0.5f - center) / fscale);
        if (d < 1.0f) {
            int wi = int(floor((1.0f - d) * inv + 0.5f));
            int off = row_base + ix * 3;
            int r = int(src[off + (p.is_bgr ? 2 : 0)]);
            int g = int(src[off + 1]);
            int b = int(src[off + (p.is_bgr ? 0 : 2)]);
            acc += wi * int3(r, g, b);
        }
    }
    int3 rgb = clamp(acc >> 22, 0, 255);
    int dst_off = (y * p.out_w + ox) * 3;
    tmp[dst_off + 0] = float(rgb.x);
    tmp[dst_off + 1] = float(rgb.y);
    tmp[dst_off + 2] = float(rgb.z);
}

kernel void sam_resize_v_norm_patch(
    device const float* tmp [[buffer(0)]],
    device half* patch_out [[buffer(1)]],
    constant SamResizeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= 1024 || y >= 1024) return;

    int py = y >> 4;
    int px = x >> 4;
    int dy = y & 15;
    int dx = x & 15;
    int base = (py * 64 + px) * 768 + (dy * 16 + dx);

    if (y >= p.out_h || x >= p.out_w) {
        patch_out[base + 0]   = 0.0h;
        patch_out[base + 256] = 0.0h;
        patch_out[base + 512] = 0.0h;
        return;
    }

    float scale = float(p.in_h) / float(p.out_h);
    float fscale = max(scale, 1.0f);
    float support = fscale;
    float center = (float(y) + 0.5f) * scale;
    int ymin = max(0, int(floor(center - support + 0.5f)));
    int ymax = min(p.in_h, int(floor(center + support + 0.5f)));

    float wsum = 0.0f;
    for (int iy = ymin; iy < ymax; ++iy) {
        float d = fabs((float(iy) + 0.5f - center) / fscale);
        if (d < 1.0f) wsum += (1.0f - d);
    }
    float inv = (wsum > 0.0f) ? (4194304.0f / wsum) : 0.0f; // 2^22 exact Pillow fixed-point!
    int3 acc = int3(1 << 21);
    for (int iy = ymin; iy < ymax; ++iy) {
        float d = fabs((float(iy) + 0.5f - center) / fscale);
        if (d < 1.0f) {
            int wi = int(floor((1.0f - d) * inv + 0.5f));
            int off = (iy * p.out_w + x) * 3;
            acc += wi * int3(int(tmp[off + 0]), int(tmp[off + 1]), int(tmp[off + 2]));
        }
    }
    float3 rgb = float3(clamp(acc >> 22, 0, 255));
    patch_out[base + 0]   = half((rgb.x - 123.675f) / 58.395f);
    patch_out[base + 256] = half((rgb.y - 116.28f)  / 57.12f);
    patch_out[base + 512] = half((rgb.z - 103.53f)  / 57.375f);
}

// Direct normalize+pad from pre-resized CHW float32 image (for set_torch_image compatibility)
kernel void sam_norm_patch_chw_f32(
    device const float* chw [[buffer(0)]],
    device half* patch_out [[buffer(1)]],
    constant SamResizeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= 1024 || y >= 1024) return;

    int py = y >> 4, px = x >> 4, dy = y & 15, dx = x & 15;
    int base = (py * 64 + px) * 768 + (dy * 16 + dx);
    if (y >= p.out_h || x >= p.out_w) {
        patch_out[base + 0]   = 0.0h;
        patch_out[base + 256] = 0.0h;
        patch_out[base + 512] = 0.0h;
        return;
    }
    int plane = p.out_h * p.out_w;
    int idx = y * p.out_w + x;
    patch_out[base + 0]   = half((chw[idx]             - 123.675f) / 58.395f);
    patch_out[base + 256] = half((chw[plane + idx]     - 116.28f)  / 57.12f);
    patch_out[base + 512] = half((chw[2 * plane + idx] - 103.53f)  / 57.375f);
}

// =========================================================================
// 2. ENCODER FUSED NORMS, BIAS, GELU & QKV PREP
// =========================================================================
struct SamNormParams {
    int M, D;
    float eps;
    int flag; // 1 = add bias to res in-place; 0 = plain LN
};

// Adds 2D patch_pos_bias[M, D] to res[M, D] in-place AND writes exact two-pass LN(res) -> xnorm (fp16)
kernel void sam_add_pos_ln_f32_to_f16(
    device float* res [[buffer(0)]],
    device const float* pos_bias [[buffer(1)]],
    device const float* ln_w [[buffer(2)]],
    device const float* ln_b [[buffer(3)]],
    device half* xnorm [[buffer(4)]],
    constant SamNormParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M) return;
    int D = p.D;
    device float* rr = res + int(row) * D;
    device const float* pr = pos_bias + int(row) * D;
    device half* yr = xnorm + int(row) * D;

    float sum = 0.0f;
    for (int i = int(tid); i < D; i += int(tpg)) {
        float v = rr[i] + pr[i];
        rr[i] = v;
        sum += v;
    }
    threadgroup float s_mean[32];
    threadgroup float s_var[32];
    sum = simd_sum(sum);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_mean[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tpg >> 5;
    if (tid == 0) {
        float ts = 0.0f;
        for (uint j = 0; j < nsg; ++j) ts += s_mean[j];
        s_mean[0] = ts / float(D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean[0];

    float var_sum = 0.0f;
    for (int i = int(tid); i < D; i += int(tpg)) {
        float d = rr[i] - mean;
        var_sum += d * d;
    }
    var_sum = simd_sum(var_sum);
    if ((tid & 31) == 0) s_var[sg] = var_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tv = 0.0f;
        for (uint j = 0; j < nsg; ++j) tv += s_var[j];
        s_var[0] = rsqrt(max(tv / float(D), 0.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_var[0];
    for (int i = int(tid); i < D; i += int(tpg)) {
        yr[i] = half((rr[i] - mean) * inv * ln_w[i] + ln_b[i]);
    }
}

// Optionally adds 1D bias[D] to res[M, D] in-place AND writes exact two-pass LN(res) -> xnorm (fp16)
kernel void sam_add_bias_ln_f32_to_f16(
    device float* res [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* ln_w [[buffer(2)]],
    device const float* ln_b [[buffer(3)]],
    device half* xnorm [[buffer(4)]],
    constant SamNormParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M) return;
    int D = p.D;
    device float* rr = res + int(row) * D;
    device half* yr = xnorm + int(row) * D;

    float sum = 0.0f;
    if (p.flag != 0) {
        for (int i = int(tid); i < D; i += int(tpg)) {
            float v = rr[i] + bias[i];
            rr[i] = v;
            sum += v;
        }
    } else {
        for (int i = int(tid); i < D; i += int(tpg)) {
            sum += rr[i];
        }
    }
    threadgroup float s_mean[32];
    threadgroup float s_var[32];
    sum = simd_sum(sum);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_mean[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tpg >> 5;
    if (tid == 0) {
        float ts = 0.0f;
        for (uint j = 0; j < nsg; ++j) ts += s_mean[j];
        s_mean[0] = ts / float(D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean[0];

    float var_sum = 0.0f;
    for (int i = int(tid); i < D; i += int(tpg)) {
        float d = rr[i] - mean;
        var_sum += d * d;
    }
    var_sum = simd_sum(var_sum);
    if ((tid & 31) == 0) s_var[sg] = var_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tv = 0.0f;
        for (uint j = 0; j < nsg; ++j) tv += s_var[j];
        s_var[0] = rsqrt(max(tv / float(D), 0.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_var[0];
    for (int i = int(tid); i < D; i += int(tpg)) {
        yr[i] = half((rr[i] - mean) * inv * ln_w[i] + ln_b[i]);
    }
}

// Exact two-pass FP32 LayerNorm in-place (for Neck LN2d and TwoWayTransformer)
kernel void sam_ln_f32_inplace(
    device float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    constant SamNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M) return;
    int D = p.D;
    device float* xr = x + int(row) * D;

    float sum = 0.0f;
    for (int i = int(tid); i < D; i += int(tpg)) sum += xr[i];
    threadgroup float s_mean[32];
    threadgroup float s_var[32];
    sum = simd_sum(sum);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_mean[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tpg >> 5;
    if (tid == 0) {
        float ts = 0.0f;
        for (uint j = 0; j < nsg; ++j) ts += s_mean[j];
        s_mean[0] = ts / float(D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean[0];

    float var_sum = 0.0f;
    for (int i = int(tid); i < D; i += int(tpg)) {
        float d = xr[i] - mean;
        var_sum += d * d;
    }
    var_sum = simd_sum(var_sum);
    if ((tid & 31) == 0) s_var[sg] = var_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tv = 0.0f;
        for (uint j = 0; j < nsg; ++j) tv += s_var[j];
        s_var[0] = rsqrt(max(tv / float(D), 0.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_var[0];
    for (int i = int(tid); i < D; i += int(tpg)) {
        xr[i] = (xr[i] - mean) * inv * w[i] + b[i];
    }
}

// Add 1D bias to res[M, D] and cast to fp16 out[M, D]
kernel void sam_add_bias_f32_to_f16(
    device const float* res [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant SamNormParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x) * 4;
    int r  = int(gid.y);
    if (r >= p.M || c4 >= p.D) return;
    int off = r * p.D + c4;
    float4 v = *(device const float4*)(res + off) + *(device const float4*)(bias + c4);
    *(device half4*)(out + off) = half4(v);
}

// Fused MLP1 bias + exact erf GELU in-place on fp16 [M, D]
kernel void sam_gelu_bias_f16(
    device half* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant SamNormParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x) * 4;
    int r  = int(gid.y);
    if (r >= p.M || c4 >= p.D) return;
    int off = r * p.D + c4;
    float4 v = float4(*(device const half4*)(x + off)) + *(device const float4*)(bias + c4);
    v = float4(sam_gelu(v.x), sam_gelu(v.y), sam_gelu(v.z), sam_gelu(v.w));
    *(device half4*)(x + off) = half4(v);
}

// QKV head-major split + bias for Global Attention: [4096, 2304] -> Q/K/V [12, 4096, 64]
kernel void sam_qkv_prep_global(
    device const half* qkv [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* Q [[buffer(2)]],
    device half* K [[buffer(3)]],
    device half* V [[buffer(4)]],
    constant int2& geometry [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    int heads = geometry.x, dh = geometry.y;
    int d4  = int(gid.x) * 4; // 0..60
    int tok = int(gid.y);     // 0..4095
    int h   = int(gid.z);     // 0..11
    if (d4 >= dh || tok >= 4096 || h >= heads) return;

    int dim = heads * dh;
    int b_off = h * dh + d4;
    int src   = tok * 3 * dim + b_off;
    int dst   = (h * 4096 + tok) * dh + d4;

    float4 q4 = float4(*(device const half4*)(qkv + src))        + *(device const float4*)(bias + b_off);
    float4 k4 = float4(*(device const half4*)(qkv + src + dim))  + *(device const float4*)(bias + b_off + dim);
    float4 v4 = float4(*(device const half4*)(qkv + src + 2 * dim)) + *(device const float4*)(bias + b_off + 2 * dim);

    *(device half4*)(Q + dst) = half4(q4);
    *(device half4*)(K + dst) = half4(k4);
    *(device half4*)(V + dst) = half4(v4);
}

// QKV window-partition + head-major split + bias for Windowed Attention (ws=14, 25 windows):
// Reads ONLY real [64, 64, 2304] QKV; padded pixels (gy>=64 or gx>=64) get exact qkv_bias (qkv(0)=bias)!
kernel void sam_qkv_prep_window(
    device const half* qkv [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* Q [[buffer(2)]],
    device half* K [[buffer(3)]],
    device half* V [[buffer(4)]],
    constant int2& geometry [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    int heads = geometry.x, dh = geometry.y;
    int d4    = int(gid.x) * 4; // 0..60
    int ti    = int(gid.y);     // 0..195
    int slice = int(gid.z);     // 0..299 (win * heads + head)
    if (d4 >= dh || ti >= 196 || slice >= 25 * heads) return;

    int win = slice / heads;
    int h   = slice - win * heads;
    int wy  = win / 5;
    int wx  = win - wy * 5;
    int ly  = ti / 14;
    int lx  = ti - ly * 14;
    int gy  = wy * 14 + ly;
    int gx  = wx * 14 + lx;

    int dim = heads * dh;
    int b_off = h * dh + d4;
    float4 q4 = *(device const float4*)(bias + b_off);
    float4 k4 = *(device const float4*)(bias + b_off + dim);
    float4 v4 = *(device const float4*)(bias + b_off + 2 * dim);

    if (gy < 64 && gx < 64) {
        int src = (gy * 64 + gx) * 3 * dim + b_off;
        q4 += float4(*(device const half4*)(qkv + src));
        k4 += float4(*(device const half4*)(qkv + src + dim));
        v4 += float4(*(device const half4*)(qkv + src + 2 * dim));
    }

    int dst = (slice * 196 + ti) * dh + d4;
    *(device half4*)(Q + dst) = half4(q4);
    *(device half4*)(K + dst) = half4(k4);
    *(device half4*)(V + dst) = half4(v4);
}

// =========================================================================
// 3. BREAKTHROUGH KERNELS: Steel-Style simdgroup_half8x8 RelPos FlashAttention-2 (v4)
//    - Register-resident o_acc (ZERO sO SRAM!) rescaled via simdgroup_multiply ONLY on max rise
//    - Native 1-cycle exp2 with pre-scaled LOG2E rel-pos tables + FP32 0.125*LOG2E FMA
//    - Separate sK/sV (ZERO aliasing, ONLY 2 threadgroup barriers per KV tile!)
//    - ZERO 4096x4096 attention or rel-pos bias matrix in DRAM!
// =========================================================================

// Global 64x64 RelPos FlashAttention-2 (v4):
//   BQ = 64 (1 entire spatial row qy!), 8 SGs x 8 rows/SG (256 threads/TG), BK = 32, D = 64
//   Grid: (64, 12, 1) threadgroups, (256, 1, 1) threads/TG
//   Reads stacked R_hw [12, 4096, 256] (cols 0..126 = Rh*LOG2E, cols 128..254 = Rw*LOG2E)
template <int DH>
kernel void sam_flash_attn_global_relpos(
    device const half* Q    [[buffer(0)]], // [12, 4096, 64]
    device const half* K    [[buffer(1)]], // [12, 4096, 64]
    device const half* V    [[buffer(2)]], // [12, 4096, 64]
    device const half* R_hw [[buffer(3)]], // [12, 4096, 256] pre-scaled by LOG2E
    device half* out        [[buffer(4)]], // [4096, 768] flat!
    constant int& head_off  [[buffer(5)]], // starting head index (0..11) for sub-layer UI chunking
    constant int& dim [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    constexpr int KV_STRIDE = DH;
    constexpr int D_TILES = DH / 8;
    constexpr int D4 = DH / 4;
    const float kScaleLog2E = rsqrt(float(DH)) * 1.4426950408889634f;

    threadgroup half  sK[32 * KV_STRIDE]; // 4,096 B
    threadgroup half  sV[32 * KV_STRIDE]; // 4,096 B
    threadgroup float sS[8 * 8 * 32];     // 8,192 B (myP overlays lower 512B/SG safely!)
    threadgroup float sDiag[8 * 64];      // 2,048 B -> TOTAL = 18,432 B

    uint lane = tid & 31;
    int qy     = int(tgid.x); // 0..63
    int q_base = qy * 64;
    int head   = head_off + int(tgid.y); // 0..11

    device const half* Qh  = Q    + head * 4096 * DH;
    device const half* Kh  = K    + head * 4096 * DH;
    device const half* Vh  = V    + head * 4096 * DH;
    device const half* Rhw = R_hw + head * 4096 * 256;

    // 1. Load Q[q_base..q_base+63, 0..63] into sK (rows 0..31) & sV (rows 32..63)
    for (int idx = int(tid); idx < 32 * D4; idx += 256) {
        int r = idx / D4, c4 = (idx % D4) * 4;
        *(threadgroup half4*)(sK + r * KV_STRIDE + c4) = *(device const half4*)(Qh + (q_base + r) * DH + c4);
        *(threadgroup half4*)(sV + r * KV_STRIDE + c4) = *(device const half4*)(Qh + (q_base + 32 + r) * DH + c4);
    }
    for (int idx = int(tid); idx < 8 * 64; idx += 256) sDiag[idx] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Keep Q permanently in registers; o_acc permanently in registers!
    simdgroup_half8x8 q_reg[D_TILES];
    int qr0 = int(sg) * 8;
    threadgroup half* qSrc = (qr0 < 32) ? (sK + qr0 * KV_STRIDE) : (sV + (qr0 - 32) * KV_STRIDE);
    for (int d = 0; d < D_TILES; ++d) simdgroup_load(q_reg[d], qSrc + d * 8, KV_STRIDE);

    simdgroup_float8x8 o_acc[D_TILES];
    for (int d = 0; d < D_TILES; ++d) o_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float m_i[8], l_i[8];
    for (int r = 0; r < 8; ++r) { m_i[r] = -1e30f; l_i[r] = 0.0f; }

    threadgroup float* myS    = sS    + int(sg) * 256;
    threadgroup half*  myP    = (threadgroup half*)myS;
    threadgroup float* myDiag = sDiag + int(sg) * 64;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Outer KV loop: 128 tiles of BK = 32 (2 tiles per image row ky!)
    for (int kt = 0; kt < 128; ++kt) {
        int k_base = kt * 32;
        int ky     = kt >> 1;
        int kx0    = (kt & 1) << 5;
        int rh_col = qy - ky + 63;

        for (int idx = int(tid); idx < 32 * D4; idx += 256) {
            int r = idx / D4, c4 = (idx % D4) * 4;
            *(threadgroup half4*)(sK + r * KV_STRIDE + c4) = *(device const half4*)(Kh + (k_base + r) * DH + c4);
            *(threadgroup half4*)(sV + r * KV_STRIDE + c4) = *(device const half4*)(Vh + (k_base + r) * DH + c4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q @ K^T ([8, 64] @ [32, 64]^T -> 4 simdgroup_float8x8, zero-init avoided on d=0!)
        simdgroup_float8x8 s_acc[4];
        {
            simdgroup_half8x8 a = q_reg[0];
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j) {
                simdgroup_half8x8 b;
                simdgroup_load(b, sK + (j * 8) * KV_STRIDE, KV_STRIDE, 0, true);
                simdgroup_multiply(s_acc[j], a, b);
            }
        }
        _Pragma("unroll")
        for (int d = 1; d < D_TILES; ++d) {
            simdgroup_half8x8 a = q_reg[d];
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j) {
                simdgroup_half8x8 b;
                simdgroup_load(b, sK + (j * 8) * KV_STRIDE + d * 8, KV_STRIDE, 0, true);
                simdgroup_multiply_accumulate(s_acc[j], a, b, s_acc[j]);
            }
        }
        for (int j = 0; j < 4; ++j) simdgroup_store(s_acc[j], myS + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax with exact decomposed Rh + Rw + conditional alpha & zero-spill myDiag!
        int kx = kx0 + int(lane);
        bool need_rescale = false;
        _Pragma("unroll")
        for (int r = 0; r < 8; ++r) {
            int qx = qr0 + r;
            int qi = q_base + qx;
            device const half* rrow = Rhw + qi * 256;
            float bias = float(rrow[rh_col]) + float(rrow[128 + (qx - kx + 63)]);
            float s = fma(myS[r * 32 + int(lane)], kScaleLog2E, bias);
            if (r == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            float m_ij = simd_max(s);
            float m_new = max(m_i[r], m_ij);
            float alpha = 1.0f;
            if (kt == 0) {
                alpha = 0.0f;
            } else if (m_new > m_i[r]) {
                alpha = sam_exp2(m_i[r] - m_new);
                need_rescale = true;
            }
            if (lane == 0) myDiag[r * 9] = alpha;
            float p = sam_exp2(s - m_new);
            myP[r * 32 + int(lane)] = half(p);
            m_i[r] = m_new;
            l_i[r] = fma(l_i[r], alpha, simd_sum(p));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (need_rescale) {
            simdgroup_float8x8 d_mat;
            simdgroup_load(d_mat, myDiag, 8);
            _Pragma("unroll")
            for (int d = 0; d < D_TILES; ++d) simdgroup_multiply(o_acc[d], d_mat, o_acc[d]);
        }

        // O_acc += myP @ sV directly in registers!
        for (int k = 0; k < 4; ++k) {
            simdgroup_half8x8 p_mat;
            simdgroup_load(p_mat, myP + k * 8, 32);
            for (int d = 0; d < D_TILES; ++d) {
                simdgroup_half8x8 v_mat;
                simdgroup_load(v_mat, sV + (k * 8) * KV_STRIDE + d * 8, KV_STRIDE);
                simdgroup_multiply_accumulate(o_acc[d], p_mat, v_mat, o_acc[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store one 32-column group at a time through the softmax scratch.
    for (int d0 = 0; d0 < D_TILES; d0 += 4) {
        for (int d = 0; d < min(4, D_TILES - d0); ++d) {
            simdgroup_store(o_acc[d0 + d], myS + d * 8, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int col = d0 * 8 + int(lane);
        if (col < DH) {
            for (int r = 0; r < 8; ++r) {
                int qi = q_base + qr0 + r;
                out[qi * dim + head * DH + col] = half(myS[r * 32 + lane] / max(l_i[r], 1e-12f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("sam_flash_attn_global_relpos_64")]]
kernel void sam_flash_attn_global_relpos<64>(device const half*, device const half*, device const half*, device const half*, device half*, constant int&, constant int&, uint2, uint, uint);

template [[host_name("sam_flash_attn_global_relpos_80")]]
kernel void sam_flash_attn_global_relpos<80>(device const half*, device const half*, device const half*, device const half*, device half*, constant int&, constant int&, uint2, uint, uint);

// Windowed 14x14 RelPos FlashAttention-2 (v4, 25 windows x 12 heads = 300 slices, N = 196):
//   BQ = 32 (4 SGs x 8 rows/SG), BK = 32 (7 steps), D = 64, inline SRAM sRelH/sRelW (15.1 KB total!)
//   Unpartitions directly into flat [64, 64, 768], skipping padded pixels!
//   Grid: (7, 300, 1) threadgroups, (128, 1, 1) threads/TG
template <int DH>
kernel void sam_flash_attn_window_relpos(
    device const half* Q     [[buffer(0)]], // [300, 196, 64]
    device const half* K     [[buffer(1)]], // [300, 196, 64]
    device const half* V     [[buffer(2)]], // [300, 196, 64]
    device const half* rel_h [[buffer(3)]], // [27, 64] pre-scaled by LOG2E
    device const half* rel_w [[buffer(4)]], // [27, 64] pre-scaled by LOG2E
    device half* out         [[buffer(5)]], // [4096, 768] flat!
    constant int& heads [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    constexpr int KV_STRIDE = DH;
    constexpr int D_TILES = DH / 8;
    constexpr int D4 = DH / 4;
    const float kScaleLog2E = rsqrt(float(DH)) * 1.4426950408889634f;

    threadgroup half  sK[32 * KV_STRIDE]; // 4,096 B
    threadgroup half  sV[32 * KV_STRIDE]; // 4,096 B
    threadgroup float sS[4 * 8 * 32];     // 4,096 B (myP overlays!)
    threadgroup float sDiag[4 * 64];      // 1,024 B
    threadgroup half  sRelH[32 * 14];     //   896 B
    threadgroup half  sRelW[32 * 14];     //   896 B -> TOTAL = 15,104 B (< 16 KB!)

    uint lane = tid & 31;
    int q_base = int(tgid.x) * 32;
    int slice  = int(tgid.y);
    int dim    = heads * DH;
    int win    = slice / heads;
    int head   = slice - win * heads;
    int wy     = win / 5;
    int wx     = win - wy * 5;

    device const half* Qs = Q + slice * 196 * DH;
    device const half* Ks = K + slice * 196 * DH;
    device const half* Vs = V + slice * 196 * DH;

    // 1. Load Q into sK
    for (int idx = int(tid); idx < 32 * D4; idx += 128) {
        int r = idx / D4, c4 = (idx % D4) * 4;
        int qi = q_base + r;
        *(threadgroup half4*)(sK + r * KV_STRIDE + c4) =
            (qi < 196) ? *(device const half4*)(Qs + qi * DH + c4) : half4(0.0h);
    }
    for (int idx = int(tid); idx < 4 * 64; idx += 128) sDiag[idx] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Keep Q & o_acc in registers
    simdgroup_half8x8 q_reg[D_TILES];
    for (int d = 0; d < D_TILES; ++d) simdgroup_load(q_reg[d], sK + (int(sg) * 8) * KV_STRIDE + d * 8, KV_STRIDE);

    // 3. Precompute sRelH[32, 14] & sRelW[32, 14] (already scaled by LOG2E in rel_h/rel_w!)
    for (int idx = int(tid); idx < 32 * 14; idx += 128) {
        int r = idx / 14, ky = idx - r * 14, qi = q_base + r;
        if (qi < 196) {
            int qy = qi / 14;
            threadgroup const half4* qp = (threadgroup const half4*)(sK + r * KV_STRIDE);
            device const half4* rp = (device const half4*)(rel_h + (qy - ky + 13) * DH);
            float acc = 0.0f;
            for (int c = 0; c < D4; ++c) acc += dot(float4(qp[c]), float4(rp[c]));
            sRelH[idx] = half(acc);
        } else sRelH[idx] = 0.0h;
    }
    for (int idx = int(tid); idx < 32 * 14; idx += 128) {
        int r = idx / 14, kx = idx - r * 14, qi = q_base + r;
        if (qi < 196) {
            int qx = qi % 14;
            threadgroup const half4* qp = (threadgroup const half4*)(sK + r * KV_STRIDE);
            device const half4* rp = (device const half4*)(rel_w + (qx - kx + 13) * DH);
            float acc = 0.0f;
            for (int c = 0; c < D4; ++c) acc += dot(float4(qp[c]), float4(rp[c]));
            sRelW[idx] = half(acc);
        } else sRelW[idx] = 0.0h;
    }

    simdgroup_float8x8 o_acc[D_TILES];
    for (int d = 0; d < D_TILES; ++d) o_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_i[8], l_i[8];
    for (int r = 0; r < 8; ++r) { m_i[r] = -1e30f; l_i[r] = 0.0f; }

    threadgroup float* myS    = sS    + int(sg) * 256;
    threadgroup half*  myP    = (threadgroup half*)myS;
    threadgroup float* myDiag = sDiag + int(sg) * 64;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Outer KV loop: 7 tiles of BK = 32 covering 0..195
    for (int k_base = 0; k_base < 196; k_base += 32) {
        for (int idx = int(tid); idx < 32 * D4; idx += 128) {
            int r = idx / D4, c4 = (idx % D4) * 4;
            int kj = k_base + r;
            *(threadgroup half4*)(sK + r * KV_STRIDE + c4) = (kj < 196) ? *(device const half4*)(Ks + kj * DH + c4) : half4(0.0h);
            *(threadgroup half4*)(sV + r * KV_STRIDE + c4) = (kj < 196) ? *(device const half4*)(Vs + kj * DH + c4) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc[4];
        {
            simdgroup_half8x8 a = q_reg[0];
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j) {
                simdgroup_half8x8 b;
                simdgroup_load(b, sK + (j * 8) * KV_STRIDE, KV_STRIDE, 0, true);
                simdgroup_multiply(s_acc[j], a, b);
            }
        }
        _Pragma("unroll")
        for (int d = 1; d < D_TILES; ++d) {
            simdgroup_half8x8 a = q_reg[d];
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j) {
                simdgroup_half8x8 b;
                simdgroup_load(b, sK + (j * 8) * KV_STRIDE + d * 8, KV_STRIDE, 0, true);
                simdgroup_multiply_accumulate(s_acc[j], a, b, s_acc[j]);
            }
        }
        for (int j = 0; j < 4; ++j) simdgroup_store(s_acc[j], myS + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int kj = k_base + int(lane);
        bool valid_k = (kj < 196);
        int ky = valid_k ? (kj / 14) : 0;
        int kx = valid_k ? (kj - ky * 14) : 0;
        bool need_rescale = false;
        float alphas[8];
        _Pragma("unroll")
        for (int r = 0; r < 8; ++r) {
            int gr = int(sg) * 8 + r;
            float s = valid_k
                ? fma(myS[r * 32 + int(lane)], kScaleLog2E, float(sRelH[gr * 14 + ky]) + float(sRelW[gr * 14 + kx]))
                : -1e30f;
            if (r == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            float m_ij = simd_max(s);
            float m_new = max(m_i[r], m_ij);
            float alpha = 1.0f;
            if (k_base == 0) {
                alpha = 0.0f;
            } else if (m_new > m_i[r]) {
                alpha = sam_exp2(m_i[r] - m_new);
                need_rescale = true;
            }
            alphas[r] = alpha;
            float p = valid_k ? sam_exp2(s - m_new) : 0.0f;
            myP[r * 32 + int(lane)] = half(p);
            m_i[r] = m_new;
            l_i[r] = fma(l_i[r], alpha, simd_sum(p));
        }
        if (need_rescale && lane == 0) {
            _Pragma("unroll")
            for (int r = 0; r < 8; ++r) myDiag[r * 9] = alphas[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (need_rescale) {
            simdgroup_float8x8 d_mat;
            simdgroup_load(d_mat, myDiag, 8);
            _Pragma("unroll")
            for (int d = 0; d < D_TILES; ++d) simdgroup_multiply(o_acc[d], d_mat, o_acc[d]);
        }

        for (int k = 0; k < 4; ++k) {
            simdgroup_half8x8 p_mat;
            simdgroup_load(p_mat, myP + k * 8, 32);
            for (int d = 0; d < D_TILES; ++d) {
                simdgroup_half8x8 v_mat;
                simdgroup_load(v_mat, sV + (k * 8) * KV_STRIDE + d * 8, KV_STRIDE);
                simdgroup_multiply_accumulate(o_acc[d], p_mat, v_mat, o_acc[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store one 32-column group at a time through the softmax scratch.
    for (int d0 = 0; d0 < D_TILES; d0 += 4) {
        for (int d = 0; d < min(4, D_TILES - d0); ++d) {
            simdgroup_store(o_acc[d0 + d], myS + d * 8, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int col = d0 * 8 + int(lane);
        if (col < DH) {
            for (int r = 0; r < 8; ++r) {
                int qi = q_base + int(sg) * 8 + r;
                if (qi >= 196) continue;
                int qy = qi / 14, qx = qi - qy * 14;
                int gy = wy * 14 + qy, gx = wx * 14 + qx;
                if (gy >= 64 || gx >= 64) continue;
                out[(gy * 64 + gx) * dim + head * DH + col] = half(myS[r * 32 + lane] / max(l_i[r], 1e-12f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("sam_flash_attn_window_relpos_64")]]
kernel void sam_flash_attn_window_relpos<64>(device const half*, device const half*, device const half*, device const half*, device const half*, device half*, constant int&, uint2, uint, uint);

template [[host_name("sam_flash_attn_window_relpos_80")]]
kernel void sam_flash_attn_window_relpos<80>(device const half*, device const half*, device const half*, device const half*, device const half*, device half*, constant int&, uint2, uint, uint);

// =========================================================================
// 4. NECK IM2COL (64x64x256 fp16 -> 4096x2304 fp16)
// =========================================================================
kernel void sam_im2col_3x3_f16(
    device const half* src [[buffer(0)]], // [64, 64, 256]
    device half* dst [[buffer(1)]],       // [4096, 2304]
    uint3 gid [[thread_position_in_grid]])
{
    int c4  = int(gid.x) * 4; // 0..252
    int k   = int(gid.y);     // 0..8
    int pix = int(gid.z);     // 0..4095
    if (c4 >= 256 || k >= 9 || pix >= 4096) return;

    int y = pix >> 6;
    int x = pix & 63;
    int ky = k / 3;
    int kx = k - ky * 3;
    int sy = y + ky - 1;
    int sx = x + kx - 1;

    half4 v = half4(0.0h);
    if (sy >= 0 && sy < 64 && sx >= 0 && sx < 64) {
        v = *(device const half4*)(src + (sy * 64 + sx) * 256 + c4);
    }
    *(device half4*)(dst + pix * 2304 + k * 256 + c4) = v;
}

// =========================================================================
// 5. PROMPT ENCODER + MASK DECODER + POSTPROCESS KERNELS (ALL FP32!)
// =========================================================================
struct SamLinearParams {
    int M, N, K;
    int flags; // bit0: relu, bit1: add_residual_to_out
};

// Keep the leading product and both correction terms of the FP32 operands
// in one FP16 GEMM with FP32 accumulation. Scaling keeps the low parts normal.
struct SamPackDecoderParams {
    int rows, cols, weight;
};

kernel void sam_pack_decoder_f32(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant SamPackDecoderParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= uint(p.cols) || gid.y >= uint(p.rows)) return;
    size_t i = size_t(gid.y) * p.cols + gid.x;
    size_t o = size_t(gid.y) * (3 * p.cols) + gid.x;
    float x = src[i];
    half hi = half(x);
    half scaled_hi = half(float(hi) * (1.0f / 64.0f));
    half scaled_lo = half((x - float(hi)) * 64.0f);
    dst[o] = hi;
    dst[o + p.cols] = p.weight ? scaled_lo : scaled_hi;
    dst[o + 2 * p.cols] = p.weight ? scaled_hi : scaled_lo;
}

// Exact FP32 Linear for small-M (tokens / MLPs): Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]
kernel void sam_linear_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant SamLinearParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = int(gid.x);
    int row = int(gid.y);
    if (row >= p.M || col >= p.N) return;

    device const float4* xp = (device const float4*)(X + row * p.K);
    device const float4* wp = (device const float4*)(W + col * p.K);
    int k4 = p.K >> 2;
    float acc = bias[col];
    for (int i = 0; i < k4; ++i) {
        acc += dot(xp[i], wp[i]);
    }
    if (p.flags & 1) acc = max(acc, 0.0f);
    if (p.flags & 2) Y[row * p.N + col] += acc;
    else             Y[row * p.N + col] = acc;
}

// Add 1D bias to [M, D] fp32 matrix in-place (optional residual add from buffer 2 if flag=1)
kernel void sam_add_bias_res_f32(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* res [[buffer(2)]],
    constant SamNormParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x) * 4;
    int r  = int(gid.y);
    if (r >= p.M || c4 >= p.D) return;
    int off = r * p.D + c4;
    float4 v = *(device const float4*)(x + off) + *(device const float4*)(bias + c4);
    if (p.flag != 0) v += *(device const float4*)(res + off);
    *(device float4*)(x + off) = v;
}

// Elementwise out = a + b (fp32, N elements)
kernel void sam_vec_add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& N4 [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= N4) return;
    ((device float4*)out)[gid] = ((device const float4*)a)[gid] + ((device const float4*)b)[gid];
}

// Broadcast add: out[row, c] = img_emb[row, c] + no_mask[c] ([4096, 256])
kernel void sam_add_no_mask_f32(
    device const float* img_emb [[buffer(0)]],
    device const float* no_mask [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x) * 4;
    int r  = int(gid.y);
    if (r >= 4096 || c4 >= 256) return;
    int off = r * 256 + c4;
    *(device float4*)(out + off) = *(device const float4*)(img_emb + off) + *(device const float4*)(no_mask + c4);
}

// Optional mask_input downscaling: 1x256x256 -> Conv(1->4,k2,s2)+LN2d+GELU -> 128x128x4
kernel void sam_mask_down_c0(
    device const float* mask_in [[buffer(0)]], // [256, 256]
    device const float* w [[buffer(1)]],       // [4, 4]
    device const float* b [[buffer(2)]],       // [4]
    device const float* ln_w [[buffer(3)]],    // [4]
    device const float* ln_b [[buffer(4)]],    // [4]
    device float* out [[buffer(5)]],           // [128, 128, 4]
    uint2 gid [[thread_position_in_grid]])
{
    int x = int(gid.x), y = int(gid.y);
    if (x >= 128 || y >= 128) return;
    float p00 = mask_in[(2*y)     * 256 + (2*x)];
    float p01 = mask_in[(2*y)     * 256 + (2*x + 1)];
    float p10 = mask_in[(2*y + 1) * 256 + (2*x)];
    float p11 = mask_in[(2*y + 1) * 256 + (2*x + 1)];
    float4 inp = float4(p00, p01, p10, p11);
    float v[4];
    float mean = 0.0f;
    for (int c = 0; c < 4; ++c) {
        v[c] = dot(inp, *(device const float4*)(w + c * 4)) + b[c];
        mean += v[c];
    }
    mean *= 0.25f;
    float var = 0.0f;
    for (int c = 0; c < 4; ++c) { float d = v[c] - mean; var += d * d; }
    float inv = rsqrt(var * 0.25f + 1e-6f);
    int dst = (y * 128 + x) * 4;
    for (int c = 0; c < 4; ++c) {
        out[dst + c] = sam_gelu((v[c] - mean) * inv * ln_w[c] + ln_b[c]);
    }
}

// Conv(4->16,k2,s2)+LN2d+GELU: [128,128,4] -> [64,64,16]
kernel void sam_mask_down_c3(
    device const float* src [[buffer(0)]],  // [128, 128, 4]
    device const float* w [[buffer(1)]],    // [16, 16] (16, 2, 2, 4)
    device const float* b [[buffer(2)]],    // [16]
    device const float* ln_w [[buffer(3)]], // [16]
    device const float* ln_b [[buffer(4)]], // [16]
    device float* out [[buffer(5)]],        // [64, 64, 16]
    uint2 gid [[thread_position_in_grid]])
{
    int x = int(gid.x), y = int(gid.y);
    if (x >= 64 || y >= 64) return;
    float4 p00 = *(device const float4*)(src + ((2*y)     * 128 + (2*x))     * 4);
    float4 p01 = *(device const float4*)(src + ((2*y)     * 128 + (2*x + 1)) * 4);
    float4 p10 = *(device const float4*)(src + ((2*y + 1) * 128 + (2*x))     * 4);
    float4 p11 = *(device const float4*)(src + ((2*y + 1) * 128 + (2*x + 1)) * 4);
    float v[16];
    float mean = 0.0f;
    for (int c = 0; c < 16; ++c) {
        device const float4* wc = (device const float4*)(w + c * 16);
        v[c] = dot(p00, wc[0]) + dot(p01, wc[1]) + dot(p10, wc[2]) + dot(p11, wc[3]) + b[c];
        mean += v[c];
    }
    mean *= (1.0f / 16.0f);
    float var = 0.0f;
    for (int c = 0; c < 16; ++c) { float d = v[c] - mean; var += d * d; }
    float inv = rsqrt(var * (1.0f / 16.0f) + 1e-6f);
    int dst = (y * 64 + x) * 16;
    for (int c = 0; c < 16; ++c) {
        out[dst + c] = sam_gelu((v[c] - mean) * inv * ln_w[c] + ln_b[c]);
    }
}

// Conv(16->256,k1) + img_emb -> keys [4096, 256]
kernel void sam_mask_down_c6_add(
    device const float* src [[buffer(0)]],     // [4096, 16]
    device const float* w [[buffer(1)]],       // [256, 16]
    device const float* b [[buffer(2)]],       // [256]
    device const float* img_emb [[buffer(3)]], // [4096, 256]
    device float* keys [[buffer(4)]],          // [4096, 256]
    uint2 gid [[thread_position_in_grid]])
{
    int oc  = int(gid.x);
    int pix = int(gid.y);
    if (oc >= 256 || pix >= 4096) return;
    device const float4* sp = (device const float4*)(src + pix * 16);
    device const float4* wp = (device const float4*)(w + oc * 16);
    float acc = b[oc] + dot(sp[0], wp[0]) + dot(sp[1], wp[1]) + dot(sp[2], wp[2]) + dot(sp[3], wp[3]);
    keys[pix * 256 + oc] = img_emb[pix * 256 + oc] + acc;
}

// TwoWayTransformer Self-Attention: [N_tok, 256], 8 heads x Dh=32, scale = 1/sqrt(32)
// Grid: (N_tok, 8, 1) threadgroups, (32, 1, 1) threads/TG (1 simdgroup = 32 dims!)
kernel void sam_dec_self_attn_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant int& N_tok [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    int qi = int(tgid.x);
    int h  = int(tgid.y);
    if (qi >= N_tok || h >= 8) return;

    int col = h * 32 + int(lane);
    float qv = Q[qi * 256 + col];
    float scale = 0.1767766952966369f; // 1 / sqrt(32)

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;
    for (int kj = 0; kj < N_tok; ++kj) {
        float s = simd_sum(qv * K[kj * 256 + col]) * scale;
        float m_new = max(m, s);
        float alpha = (kj == 0) ? 0.0f : sam_exp(m - m_new);
        float p = sam_exp(s - m_new);
        acc = acc * alpha + p * V[kj * 256 + col];
        l = l * alpha + p;
        m = m_new;
    }
    O[qi * 256 + col] = acc / max(l, 1e-12f);
}

// TwoWayTransformer Token-to-Image Cross-Attention: [N_tok, 128] x [4096, 128], 8 heads x Dh=16, scale = 0.25
// Grid: (N_tok, 8, 1) threadgroups, (256, 1, 1) threads/TG
kernel void sam_dec_t2i_attn_f32(
    device const float* Q [[buffer(0)]], // [N_tok, 128]
    device const float* K [[buffer(1)]], // [4096, 128]
    device const float* V [[buffer(2)]], // [4096, 128]
    device float* O [[buffer(3)]],       // [N_tok, 128]
    constant int& N_tok [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int qi = int(tgid.x);
    int h  = int(tgid.y);
    if (qi >= N_tok || h >= 8) return;

    threadgroup float sQ[16];
    threadgroup float sMax[8];
    threadgroup float sSum[8];
    threadgroup float sOut[8 * 16];

    if (tid < 16) sQ[tid] = Q[qi * 128 + h * 16 + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 q0 = float4(sQ[0],  sQ[1],  sQ[2],  sQ[3]);
    float4 q1 = float4(sQ[4],  sQ[5],  sQ[6],  sQ[7]);
    float4 q2 = float4(sQ[8],  sQ[9],  sQ[10], sQ[11]);
    float4 q3 = float4(sQ[12], sQ[13], sQ[14], sQ[15]);

    // Pass 1: exact max across 4096 keys (16 keys/thread)
    float scores[16];
    float m_loc = -1e30f;
    for (int i = 0; i < 16; ++i) {
        int kj = i * 256 + int(tid);
        device const float4* kp = (device const float4*)(K + kj * 128 + h * 16);
        float s = (dot(q0, kp[0]) + dot(q1, kp[1]) + dot(q2, kp[2]) + dot(q3, kp[3])) * 0.25f;
        scores[i] = s;
        m_loc = max(m_loc, s);
    }
    m_loc = simd_max(m_loc);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) sMax[sg] = m_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tm = sMax[0];
        for (int j = 1; j < 8; ++j) tm = max(tm, sMax[j]);
        sMax[0] = tm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_all = sMax[0];

    // Pass 2: exp, sum, weighted V accumulate
    float l_loc = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    for (int i = 0; i < 16; ++i) {
        float p = sam_exp(scores[i] - m_all);
        l_loc += p;
        int kj = i * 256 + int(tid);
        device const float4* vp = (device const float4*)(V + kj * 128 + h * 16);
        o0 += p * vp[0];
        o1 += p * vp[1];
        o2 += p * vp[2];
        o3 += p * vp[3];
    }
    l_loc = simd_sum(l_loc);
    if ((tid & 31) == 0) sSum[sg] = l_loc;

    float o_arr[16] = { o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w,
                        o2.x, o2.y, o2.z, o2.w, o3.x, o3.y, o3.z, o3.w };
    for (int d = 0; d < 16; ++d) {
        float sv = simd_sum(o_arr[d]);
        if ((tid & 31) == 0) sOut[sg * 16 + d] = sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16) {
        float tl = 0.0f;
        float tv = 0.0f;
        for (int j = 0; j < 8; ++j) {
            tl += sSum[j];
            tv += sOut[j * 16 + int(tid)];
        }
        O[qi * 128 + h * 16 + int(tid)] = tv / max(tl, 1e-12f);
    }
}

// TwoWayTransformer Image-to-Token Cross-Attention: [4096, 128] x [N_tok, 128], 8 heads x Dh=16, scale = 0.25
// Grid: (4096, 8, 1) threads
kernel void sam_dec_i2t_attn_f32(
    device const float* Q [[buffer(0)]], // [4096, 128]
    device const float* K [[buffer(1)]], // [N_tok, 128]
    device const float* V [[buffer(2)]], // [N_tok, 128]
    device float* O [[buffer(3)]],       // [4096, 128]
    constant int& N_tok [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int qi = int(gid.x);
    int h  = int(gid.y);
    if (qi >= 4096 || h >= 8) return;

    device const float4* qp = (device const float4*)(Q + qi * 128 + h * 16);
    float4 q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];

    float m = -1e30f;
    float l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    for (int kj = 0; kj < N_tok; ++kj) {
        device const float4* kp = (device const float4*)(K + kj * 128 + h * 16);
        float s = (dot(q0, kp[0]) + dot(q1, kp[1]) + dot(q2, kp[2]) + dot(q3, kp[3])) * 0.25f;
        float m_new = max(m, s);
        float alpha = (kj == 0) ? 0.0f : sam_exp(m - m_new);
        float p = sam_exp(s - m_new);
        device const float4* vp = (device const float4*)(V + kj * 128 + h * 16);
        o0 = o0 * alpha + p * vp[0];
        o1 = o1 * alpha + p * vp[1];
        o2 = o2 * alpha + p * vp[2];
        o3 = o3 * alpha + p * vp[3];
        l = l * alpha + p;
        m = m_new;
    }
    float inv = 1.0f / max(l, 1e-12f);
    device float4* op = (device float4*)(O + qi * 128 + h * 16);
    op[0] = o0 * inv;
    op[1] = o1 * inv;
    op[2] = o2 * inv;
    op[3] = o3 * inv;
}

// Output upscaling stage 0: ConvTranspose2d(256->64, k2, s2) pixel-shuffle + bias + LN2d(64, 1e-6) + GELU
// Input: [4096, 256] ([64, 64, 2, 2, 64]), Output: [128, 128, 64]
// Grid: (128, 128, 1) threadgroups, (32, 1, 1) threads/TG (1 simdgroup handles 64 channels = 2/lane!)
kernel void sam_up0_shuffle_ln_gelu(
    device const float* src [[buffer(0)]],
    device const float* up_b [[buffer(1)]],
    device const float* ln_w [[buffer(2)]],
    device const float* ln_b [[buffer(3)]],
    device float* dst [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    int ox = int(tgid.x);
    int oy = int(tgid.y);
    if (ox >= 128 || oy >= 128) return;

    int src_pix = (oy >> 1) * 64 + (ox >> 1);
    int sub = ((oy & 1) * 2 + (ox & 1)) * 64;
    int c0 = int(lane);
    int c1 = int(lane) + 32;

    float v0 = src[src_pix * 256 + sub + c0] + up_b[c0];
    float v1 = src[src_pix * 256 + sub + c1] + up_b[c1];

    float mean = simd_sum(v0 + v1) * (1.0f / 64.0f);
    float d0 = v0 - mean;
    float d1 = v1 - mean;
    float var = simd_sum(d0 * d0 + d1 * d1) * (1.0f / 64.0f);
    float inv = rsqrt(max(var, 0.0f) + 1e-6f);

    int out_base = (oy * 128 + ox) * 64;
    dst[out_base + c0] = sam_gelu(d0 * inv * ln_w[c0] + ln_b[c0]);
    dst[out_base + c1] = sam_gelu(d1 * inv * ln_w[c1] + ln_b[c1]);
}

// Output upscaling stage 1: ConvTranspose2d(64->32, k2, s2) pixel-shuffle + bias + GELU
// Input: [16384, 128] ([128, 128, 2, 2, 32]), Output: [256, 256, 32]
// Grid: (32, 256, 256) threads
kernel void sam_up1_shuffle_gelu(
    device const float* src [[buffer(0)]],
    device const float* up_b [[buffer(1)]],
    device float* dst [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c  = int(gid.x);
    int ox = int(gid.y);
    int oy = int(gid.z);
    if (c >= 32 || ox >= 256 || oy >= 256) return;

    int src_pix = (oy >> 1) * 128 + (ox >> 1);
    int sub = ((oy & 1) * 2 + (ox & 1)) * 32;
    float v = src[src_pix * 128 + sub + c] + up_b[c];
    dst[(oy * 256 + ox) * 32 + c] = sam_gelu(v);
}

// Mask dot product: low_res_masks [4, 256, 256] = hyper_in [4, 32] @ upscaled [65536, 32]^T
kernel void sam_hyper_mask_dot(
    device const float* hyper_in [[buffer(0)]], // [4, 32]
    device const float* upscaled [[buffer(1)]], // [65536, 32]
    device float* low_res [[buffer(2)]],        // [4, 65536]
    uint gid [[thread_position_in_grid]])
{
    int pix = int(gid);
    if (pix >= 65536) return;
    device const float4* up = (device const float4*)(upscaled + pix * 32);
    float4 u0 = up[0], u1 = up[1], u2 = up[2], u3 = up[3];
    float4 u4 = up[4], u5 = up[5], u6 = up[6], u7 = up[7];
    for (int m = 0; m < 4; ++m) {
        device const float4* hp = (device const float4*)(hyper_in + m * 32);
        float acc = dot(u0, hp[0]) + dot(u1, hp[1]) + dot(u2, hp[2]) + dot(u3, hp[3])
                  + dot(u4, hp[4]) + dot(u5, hp[5]) + dot(u6, hp[6]) + dot(u7, hp[7]);
        low_res[m * 65536 + pix] = acc;
    }
}

// Postprocess Step 1: exact PyTorch align_corners=False bilinear 256x256 -> (1024x1024) cropped to [in_h, in_w]
struct SamBilinearParams {
    int in_h, in_w;
    int out_h, out_w;
    int grid_h, grid_w; // virtual target grid (1024, 1024 for step1; out_h, out_w for step2)
    int c_off, n_ch;
    int return_logits;
    int pad0;
};

kernel void sam_bilinear_step1(
    device const float* src [[buffer(0)]], // [4, 256, 256]
    device float* dst [[buffer(1)]],       // [n_ch, out_h, out_w]
    constant SamBilinearParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    int ox = int(gid.x);
    int oy = int(gid.y);
    int c  = int(gid.z);
    if (ox >= p.out_w || oy >= p.out_h || c >= p.n_ch) return;

    float sy = clamp((float(oy) + 0.5f) * (float(p.in_h) / float(p.grid_h)) - 0.5f, 0.0f, float(p.in_h - 1));
    float sx = clamp((float(ox) + 0.5f) * (float(p.in_w) / float(p.grid_w)) - 0.5f, 0.0f, float(p.in_w - 1));
    int y0 = int(floor(sy));
    int x0 = int(floor(sx));
    int y1 = min(y0 + 1, p.in_h - 1);
    int x1 = min(x0 + 1, p.in_w - 1);
    float wy = sy - float(y0);
    float wx = sx - float(x0);

    device const float* sp = src + (p.c_off + c) * (p.in_h * p.in_w);
    float v00 = sp[y0 * p.in_w + x0];
    float v01 = sp[y0 * p.in_w + x1];
    float v10 = sp[y1 * p.in_w + x0];
    float v11 = sp[y1 * p.in_w + x1];
    float top = v00 + wx * (v01 - v00);
    float bot = v10 + wx * (v11 - v10);
    dst[(c * p.out_h + oy) * p.out_w + ox] = top + wy * (bot - top);
}

// Postprocess Step 2: [n_ch, in_h, in_w] -> [n_ch, orig_h, orig_w] as float logits OR uchar (> 0.0f) mask
kernel void sam_bilinear_step2_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant SamBilinearParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    int ox = int(gid.x);
    int oy = int(gid.y);
    int c  = int(gid.z);
    if (ox >= p.out_w || oy >= p.out_h || c >= p.n_ch) return;

    float sy = clamp((float(oy) + 0.5f) * (float(p.in_h) / float(p.out_h)) - 0.5f, 0.0f, float(p.in_h - 1));
    float sx = clamp((float(ox) + 0.5f) * (float(p.in_w) / float(p.out_w)) - 0.5f, 0.0f, float(p.in_w - 1));
    int y0 = int(floor(sy));
    int x0 = int(floor(sx));
    int y1 = min(y0 + 1, p.in_h - 1);
    int x1 = min(x0 + 1, p.in_w - 1);
    float wy = sy - float(y0);
    float wx = sx - float(x0);

    device const float* sp = src + c * (p.in_h * p.in_w);
    float v00 = sp[y0 * p.in_w + x0];
    float v01 = sp[y0 * p.in_w + x1];
    float v10 = sp[y1 * p.in_w + x0];
    float v11 = sp[y1 * p.in_w + x1];
    float top = v00 + wx * (v01 - v00);
    float bot = v10 + wx * (v11 - v10);
    dst[(c * p.out_h + oy) * p.out_w + ox] = top + wy * (bot - top);
}

kernel void sam_bilinear_step2_bool(
    device const float* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant SamBilinearParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    int ox = int(gid.x);
    int oy = int(gid.y);
    int c  = int(gid.z);
    if (ox >= p.out_w || oy >= p.out_h || c >= p.n_ch) return;

    float sy = clamp((float(oy) + 0.5f) * (float(p.in_h) / float(p.out_h)) - 0.5f, 0.0f, float(p.in_h - 1));
    float sx = clamp((float(ox) + 0.5f) * (float(p.in_w) / float(p.out_w)) - 0.5f, 0.0f, float(p.in_w - 1));
    int y0 = int(floor(sy));
    int x0 = int(floor(sx));
    int y1 = min(y0 + 1, p.in_h - 1);
    int x1 = min(x0 + 1, p.in_w - 1);
    float wy = sy - float(y0);
    float wx = sx - float(x0);

    device const float* sp = src + c * (p.in_h * p.in_w);
    float v00 = sp[y0 * p.in_w + x0];
    float v01 = sp[y0 * p.in_w + x1];
    float v10 = sp[y1 * p.in_w + x0];
    float v11 = sp[y1 * p.in_w + x1];
    float top = v00 + wx * (v01 - v00);
    float bot = v10 + wx * (v11 - v10);
    dst[(c * p.out_h + oy) * p.out_w + ox] = ((top + wy * (bot - top)) > 0.0f) ? 1 : 0;
}
