// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Apple Silicon Vision Transformer + DPT Kernel Suite (tf_vit.metal)
// Zero PyTorch / MLX / CoreML dependencies — Metal 3 / Metal 4 MSL only.
//
// Kernels:
//   1. Patch extraction: NCHW float32 -> [B*N_p, K_pad] fp16, AND raw uint8 RGB + resize + norm -> fp16
//   2. Exact PyTorch-compatible 2D bicubic (a=-0.75, align_corners=False) pos_embed interpolation
//   3. Embed assembly (CLS concat + patch bias + pos_embed)
//   4. 1-Encoder simdgroup_half8x8 FlashAttention-2 (Dh=64 fast path + generic fallback, ZERO S*S DRAM, fused QKV bias!)
//   5. Fused Residual + optional LayerScale + Bias + LayerNorm (fp32 residual -> fp16 norm, register-cached!)
//   6. Fused Bias + Activation (GELU_EXACT A&S 7.1.26, GELU_QUICK, GELU_TANH)
//   7. CLIP CLS-only LayerNorm + optional L2 normalize
//   8. SigLIP Multihead Attention Pooling (MAP) head cross-attention (zero S buffer, parallel online softmax!)
//   9. Depth-Anything-V2 DPT Neck & Head (100% Bare-Metal NHWC):
//        - Tap LayerNorm (drops CLS token directly)
//        - Pixel-unshuffle + bias for ConvTranspose2d (k=4,s=4 and k=2,s=2)
//        - Direct tiled simdgroup_half8x8 NHWC 3x3 Conv2d (ZERO im2col RAM, 9x less DRAM, fused pre/post ReLU & residual!)
//        - Stride-2 im2col for Reassemble stage 3
//        - Exact bilinear align_corners=True upsample
//        - Final 1x1 depth head + ReLU/Sigmoid * max_depth

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Function constants for specialized ViT / DPT pipelines
constant int  VIT_ACT_TYPE   [[function_constant(10)]]; // 0=GELU_EXACT, 1=GELU_QUICK, 2=GELU_TANH
constant bool VIT_HAS_LS     [[function_constant(11)]]; // LayerScale gamma
constant bool VIT_DO_LN      [[function_constant(12)]]; // Fuse next LayerNorm
constant bool CONV_PRE_RELU  [[function_constant(13)]]; // Pre-activation ReLU on Conv3x3 input
constant bool CONV_HAS_BIAS  [[function_constant(14)]]; // Bias add on Conv3x3
constant bool CONV_POST_RELU [[function_constant(15)]]; // Post-activation ReLU on Conv3x3 output
constant int  CONV_RES_MODE  [[function_constant(16)]]; // 0=none, 1=+Res1, 2=+Res1+Res2

// =========================================================================
// Fast-Math-Safe Activations (ZERO NaNs under MTLMathModeFast!)
// =========================================================================
inline float vit_tanh_safe(float x) {
    return tanh(clamp(x, -15.0f, 15.0f));
}

inline float vit_sigmoid_safe(float x) {
    return 1.0f / (1.0f + exp(clamp(-x, -80.0f, 80.0f)));
}

// Exact Abramowitz & Stegun 7.1.26 erf (max error 1.5e-7, 0 NaNs)
inline float vit_erf_as(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                  - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * exp(clamp(-ax * ax, -80.0f, 0.0f));
    return s * y;
}

inline float vit_act(float x) {
    if (VIT_ACT_TYPE == 1) {
        // CLIP QuickGELU: x * sigmoid(1.702 * x)
        return x * vit_sigmoid_safe(1.702f * x);
    } else if (VIT_ACT_TYPE == 2) {
        // SigLIP gelu_pytorch_tanh
        float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1.0f + vit_tanh_safe(inner));
    } else {
        // Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        return 0.5f * x * (1.0f + vit_erf_as(x * 0.7071067811865475f));
    }
}

// =========================================================================
// 1. Patch Extraction Kernels
// =========================================================================
struct PatchExtractParams {
    int B, H, W, P;
    int H_p, W_p, K_raw, K_pad;
    int H_in, W_in;
    float mean0, mean1, mean2;
    float inv_std0, inv_std1, inv_std2;
    int pad;  // zero padding on every image side before patching (ViTPose: 2)
};

// The host compiles one encoder storage layout per weight pack.
// The specialized half-precision attention path is separate.
#ifdef TF_VIT_FP32
typedef float ViTScalar;
typedef float4 ViTVector;

kernel void vit_layernorm_fp32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    threadgroup float scratch[64];
    size_t off = size_t(row) * p.D;
    tfc_norm_row<false, false, false, false>(
        x + off, x + off, nullptr, w, b, true, y + off, p.D, p.eps, scratch, tid, tpg);
}
#else
typedef half ViTScalar;
typedef half4 ViTVector;
#endif

// Exact HF NCHW float32 [B, 3, H, W] -> [B * H_p * W_p, K_pad] encoder precision
kernel void vit_nchw_to_patches_f16(
    device const float* pixels [[buffer(0)]],
    device ViTScalar* patches [[buffer(1)]],
    constant PatchExtractParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) // x = k [0..K_pad), y = row [0..B*H_p*W_p)
{
    int k = int(gid.x);
    int row = int(gid.y);
    int np = p.H_p * p.W_p;
    if (k >= p.K_pad || row >= p.B * np) return;
    if (k >= p.K_raw) {
        patches[row * p.K_pad + k] = ViTScalar(0.0h);
        return;
    }
    int b = row / np;
    int rem_p = row - b * np;
    int py = rem_p / p.W_p;
    int px = rem_p - py * p.W_p;

    int pp = p.P * p.P;
    int c = k / pp;
    int rem_k = k - c * pp;
    int ky = rem_k / p.P;
    int kx = rem_k - ky * p.P;

    int y = py * p.P + ky - p.pad;
    int x = px * p.P + kx - p.pad;
    bool inside = y >= 0 && y < p.H && x >= 0 && x < p.W;
    float v = inside ? pixels[((b * 3 + c) * p.H + y) * p.W + x] : 0.0f;
    patches[row * p.K_pad + k] = ViTScalar(v);
}

// Raw uint8 RGB [B, H_in, W_in, 3] -> bilinear resize (if needed) + normalize -> [B*N_p, K_pad] encoder precision
kernel void vit_rgb_u8_to_patches_f16(
    device const uchar* rgb [[buffer(0)]],
    device ViTScalar* patches [[buffer(1)]],
    constant PatchExtractParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int k = int(gid.x);
    int row = int(gid.y);
    int np = p.H_p * p.W_p;
    if (k >= p.K_pad || row >= p.B * np) return;
    if (k >= p.K_raw) {
        patches[row * p.K_pad + k] = ViTScalar(0.0h);
        return;
    }
    int b = row / np;
    int rem_p = row - b * np;
    int py = rem_p / p.W_p;
    int px = rem_p - py * p.W_p;

    int pp = p.P * p.P;
    int c = k / pp;
    int rem_k = k - c * pp;
    int ky = rem_k / p.P;
    int kx = rem_k - ky * p.P;

    int y = py * p.P + ky - p.pad;
    int x = px * p.P + kx - p.pad;
    if (y < 0 || y >= p.H || x < 0 || x >= p.W) {  // zero padding of the normalized image
        patches[row * p.K_pad + k] = ViTScalar(0.0h);
        return;
    }

    float v;
    device const uchar* img = rgb + (size_t)b * (size_t)p.H_in * (size_t)p.W_in * 3;
    if (p.H_in == p.H && p.W_in == p.W) {
        v = float(img[(y * p.W + x) * 3 + c]) * (1.0f / 255.0f);
    } else {
        float sy = (float(y) + 0.5f) * (float(p.H_in) / float(p.H)) - 0.5f;
        float sx = (float(x) + 0.5f) * (float(p.W_in) / float(p.W)) - 0.5f;
        int y0 = clamp(int(floor(sy)), 0, p.H_in - 1);
        int x0 = clamp(int(floor(sx)), 0, p.W_in - 1);
        int y1 = min(y0 + 1, p.H_in - 1);
        int x1 = min(x0 + 1, p.W_in - 1);
        float wy = clamp(sy - float(y0), 0.0f, 1.0f);
        float wx = clamp(sx - float(x0), 0.0f, 1.0f);
        float v00 = float(img[(y0 * p.W_in + x0) * 3 + c]);
        float v01 = float(img[(y0 * p.W_in + x1) * 3 + c]);
        float v10 = float(img[(y1 * p.W_in + x0) * 3 + c]);
        float v11 = float(img[(y1 * p.W_in + x1) * 3 + c]);
        float top = v00 + wx * (v01 - v00);
        float bot = v10 + wx * (v11 - v10);
        v = (top + wy * (bot - top)) * (1.0f / 255.0f);
    }
    float mean = (c == 0) ? p.mean0 : ((c == 1) ? p.mean1 : p.mean2);
    float invs = (c == 0) ? p.inv_std0 : ((c == 1) ? p.inv_std1 : p.inv_std2);
    patches[row * p.K_pad + k] = ViTScalar((v - mean) * invs);
}

// =========================================================================
// 2. Exact PyTorch Bicubic Position Embedding Interpolation (a = -0.75)
// =========================================================================
struct PosInterpParams {
    int base_h, base_w;
    int dst_h, dst_w;
    int D, has_cls;
};

inline float keys_cubic(float x) {
    float ax = fabs(x);
    constexpr float a = -0.75f;
    if (ax <= 1.0f) {
        return ((a + 2.0f) * ax - (a + 3.0f)) * ax * ax + 1.0f;
    } else if (ax < 2.0f) {
        return (((a * ax - 5.0f * a) * ax + 8.0f * a) * ax - 4.0f * a);
    }
    return 0.0f;
}

kernel void vit_interp_pos_embed_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant PosInterpParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) // x = d [0..D), y = tok [0..has_cls + dst_h*dst_w)
{
    int d = int(gid.x);
    int tok = int(gid.y);
    int total_tok = p.has_cls + p.dst_h * p.dst_w;
    if (d >= p.D || tok >= total_tok) return;

    if (p.has_cls && tok == 0) {
        dst[d] = src[d];
        return;
    }
    int p_idx = tok - p.has_cls;
    int oy = p_idx / p.dst_w;
    int ox = p_idx - oy * p.dst_w;

    float iy = (float(oy) + 0.5f) * (float(p.base_h) / float(p.dst_h)) - 0.5f;
    float ix = (float(ox) + 0.5f) * (float(p.base_w) / float(p.dst_w)) - 0.5f;
    int y0 = int(floor(iy));
    int x0 = int(floor(ix));

    float wy[4], wx[4];
    int ys[4], xs[4];
    for (int k = 0; k < 4; ++k) {
        int off = k - 1;
        wy[k] = keys_cubic(iy - float(y0 + off));
        wx[k] = keys_cubic(ix - float(x0 + off));
        ys[k] = clamp(y0 + off, 0, p.base_h - 1);
        xs[k] = clamp(x0 + off, 0, p.base_w - 1);
    }

    device const float* patch_src = src + p.has_cls * p.D;
    float acc = 0.0f;
    for (int ky = 0; ky < 4; ++ky) {
        float row_acc = 0.0f;
        int row_off = ys[ky] * p.base_w;
        for (int kx = 0; kx < 4; ++kx) {
            row_acc += wx[kx] * patch_src[(row_off + xs[kx]) * p.D + d];
        }
        acc += wy[ky] * row_acc;
    }
    dst[tok * p.D + d] = acc;
}

// =========================================================================
// 3. Embed Assembly: [CLS?] + [REGISTERS?] + (patch_proj + patch_bias?) + pos_embed? -> b_res (fp32)
// =========================================================================
struct EmbedAssembleParams {
    int B, S, N_p, D;
    int has_cls, has_patch_bias, num_regs, has_pos_embed;
};

kernel void vit_embed_assemble_f32(
    device const float* patch_proj [[buffer(0)]], // [B * N_p, D]
    device const float* patch_bias [[buffer(1)]], // [D]
    device const float* cls_token [[buffer(2)]],  // [D]
    device const float* reg_tokens [[buffer(3)]], // [num_regs, D]
    device const float* pos_embed [[buffer(4)]],  // [S, D]
    device float* out_res [[buffer(5)]],          // [B * S, D]
    constant EmbedAssembleParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])        // x = d [0..D), y = row [0..B*S)
{
    int d = int(gid.x);
    int row = int(gid.y);
    if (d >= p.D || row >= p.B * p.S) return;

    int b = row / p.S;
    int s = row - b * p.S;
    int num_prefix = p.has_cls + p.num_regs;
    float v;
    if (p.has_cls && s == 0) {
        v = cls_token[d];
    } else if (s < num_prefix) {
        v = reg_tokens[(size_t)(s - p.has_cls) * p.D + d];
    } else {
        int pidx = b * p.N_p + (s - num_prefix);
        v = patch_proj[(size_t)pidx * p.D + d];
        if (p.has_patch_bias) v += patch_bias[d];
    }
    if (p.has_pos_embed) v += pos_embed[(size_t)s * p.D + d];
    out_res[(size_t)row * p.D + d] = v;
}

// =========================================================================
// 4. Attention for heads that tf_metal_attn.metal has no kernel for, one key at a time
// =========================================================================
struct ViTAttnParams {
    int B, S, H, Dh;
    float scale;
    int is_causal;
};

kernel void vit_flash_attn2_generic(
    device const ViTScalar* QKV [[buffer(0)]],
    device const float* qkv_bias [[buffer(1)]],
    device ViTScalar* Out [[buffer(2)]],
    constant ViTAttnParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]], // x = q_row [0..S), y = head [0..H), z = batch [0..B)
    uint lane [[thread_index_in_simdgroup]])
{
    int b = int(tgid.z), h = int(tgid.y), q_row = int(tgid.x);
    if (b >= p.B || h >= p.H || q_row >= p.S) return;
    int D = p.H * p.Dh;
    int stride_qkv = 3 * D;
    int h_off = h * p.Dh;
    int b_qkv_base = b * p.S * stride_qkv;

    float q_loc[8];
    float acc_loc[8];
    int n_iters = (p.Dh + 31) / 32;
    for (int k = 0; k < n_iters; ++k) {
        int d = int(lane) + k * 32;
        if (d < p.Dh) {
            q_loc[k] = (float(QKV[b_qkv_base + q_row * stride_qkv + h_off + d]) + qkv_bias[h_off + d]) * p.scale;
        } else {
            q_loc[k] = 0.0f;
        }
        acc_loc[k] = 0.0f;
    }

    float m_i = -INFINITY, l_i = 0.0f;
    int j_end = p.is_causal ? (q_row + 1) : p.S;
    for (int j = 0; j < j_end; ++j) {
        int row_off = b_qkv_base + j * stride_qkv + h_off;
        float dot_p = 0.0f;
        for (int k = 0; k < n_iters; ++k) {
            int d = int(lane) + k * 32;
            if (d < p.Dh) {
                float kv = float(QKV[row_off + D + d]) + qkv_bias[D + h_off + d];
                dot_p += q_loc[k] * kv;
            }
        }
        float score = simd_sum(dot_p);
        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(clamp(m_i - m_new, -80.0f, 0.0f));
        float w = exp(clamp(score - m_new, -80.0f, 0.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        for (int k = 0; k < n_iters; ++k) {
            int d = int(lane) + k * 32;
            if (d < p.Dh) {
                float vv = float(QKV[row_off + 2 * D + d]) + qkv_bias[2 * D + h_off + d];
                acc_loc[k] = acc_loc[k] * alpha + w * vv;
            }
        }
    }
    float inv_l = 1.0f / max(l_i, 1e-20f);
    for (int k = 0; k < n_iters; ++k) {
        int d = int(lane) + k * 32;
        if (d < p.Dh) {
            Out[(b * p.S + q_row) * D + h_off + d] = ViTScalar(acc_loc[k] * inv_l);
        }
    }
}

// =========================================================================
// 5. Fused Residual (+ optional LayerScale) + Bias + Next LayerNorm (fp32 -> encoder precision)
// =========================================================================
struct ResLnParams {
    int M, D;
    float eps;
    int bias_fused;
};

// One thread group for each row. With a thread for every 8 channels no channel is read twice.
kernel void vit_res_bias_ln(
    device float4* res [[buffer(0)]],            // [M, D] fp32 residual stream (in/out)
    device const ViTVector* delta [[buffer(1)]], // [M, D] encoder precision GEMM output (used only if VIT_HAS_LS)
    device const float4* bias [[buffer(2)]],     // [D] fp32 proj bias
    device const float4* ls [[buffer(3)]],       // [D] fp32 LayerScale gamma (used only if VIT_HAS_LS)
    device const float4* ln_w [[buffer(4)]],     // [D] fp32 next LN weight
    device const float4* ln_b [[buffer(5)]],     // [D] fp32 next LN bias
    device ViTVector* xnorm [[buffer(6)]],       // [M, D] encoder precision next LN output
    constant ResLnParams& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int D4 = p.D >> 2, step = int(tpg);
    const size_t at = size_t(row) * D4;
    device float4* r = res + at;
    float4 kept[2] = {float4(0.0f), float4(0.0f)}; // the first values of this thread
    float2 s = float2(0.0f);                       // the sums of the values and of their squares
    for (int i = int(tid); i < D4; i += step) {
        float4 v = r[i];
        if (VIT_HAS_LS) v += ls[i] * (float4(delta[at + i]) + bias[i]);
        else if (!p.bias_fused) v += bias[i];
        if (VIT_HAS_LS || !p.bias_fused) r[i] = v;
        if (i < step) kept[0] = v;
        else if (i < 2 * step) kept[1] = v;
        s += float2(dot(v, float4(1.0f)), dot(v, v));
    }
    if (!VIT_DO_LN) return;
    threadgroup float2 part[32];
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = float2(0.0f);
    for (uint j = 0; j < nsg; ++j) s += part[j];
    s /= float(p.D);
    const float inv = rsqrt(max(s.y - s.x * s.x, 0.0f) + p.eps);
    for (int i = int(tid); i < D4; i += step) {
        const float4 v = i < step ? kept[0] : i < 2 * step ? kept[1] : r[i];
        xnorm[at + i] = ViTVector((v - s.x) * inv * ln_w[i] + ln_b[i]);
    }
}

// =========================================================================
// 6. Fused Bias + Activation (in-place on encoder precision [M, N], N multiple of 4)
// =========================================================================
struct BiasActParams {
    int M, N;
};

kernel void vit_bias_act_f16(
    device ViTScalar* x [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant BiasActParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) // x = c4 [0..N/4), y = m [0..M)
{
    int c4 = int(gid.x) * 4;
    int m = int(gid.y);
    if (c4 >= p.N || m >= p.M) return;
    device ViTVector* ptr = (device ViTVector*)(x + m * p.N + c4);
    float4 v = float4(*ptr) + *(device const float4*)(b + c4);
    v.x = vit_act(v.x);
    v.y = vit_act(v.y);
    v.z = vit_act(v.z);
    v.w = vit_act(v.w);
    *ptr = ViTVector(v);
}

// Add fp32 bias to fp16 matrix [M, N] in-place (N multiple of 4)
kernel void vit_add_bias_f16(
    device half* x [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant BiasActParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x) * 4;
    int m = int(gid.y);
    if (c4 >= p.N || m >= p.M) return;
    device half4* ptr = (device half4*)(x + m * p.N + c4);
    *ptr = half4(float4(*ptr) + *(device const float4*)(b + c4));
}

// =========================================================================
// 7. Model Head Kernels (CLIP, DINOv2, SigLIP MAP)
// =========================================================================
struct ClsLnParams {
    int B, S, D;
    float eps;
};

// CLIP post_layernorm on CLS token (s=0) of each batch item -> fp16 [B, D] and fp32 [B, D]
kernel void vit_cls_ln_f32_to_f16(
    device const float* res [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device half* out_f16 [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    constant ClsLnParams& p [[buffer(5)]],
    uint batch [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(batch) >= p.B) return;
    device const float* xr = res + int(batch) * p.S * p.D;
    float sum = 0.0f, sum2 = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = xr[i];
        sum += v;
        sum2 += v * v;
    }
    threadgroup float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = simd_sum(sum); sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint nsg = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / float(p.D);
        float var = max(ts2 / float(p.D) - mean * mean, 0.0f);
        s_mean = mean;
        s_inv = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean, inv = s_inv;
    device half* yf16 = out_f16 + int(batch) * p.D;
    device float* yf32 = out_f32 + int(batch) * p.D;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float y = (xr[i] - mean) * inv * w[i] + b[i];
        yf16[i] = half(y);
        yf32[i] = y;
    }
}

// L2 normalize [B, D] fp32 rows in-place
kernel void vit_l2_norm_f32(
    device float* x [[buffer(0)]],
    constant ClsLnParams& p [[buffer(1)]], // B, D
    uint batch [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(batch) >= p.B) return;
    device float* xr = x + int(batch) * p.D;
    float s2 = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = xr[i];
        s2 += v * v;
    }
    threadgroup float s_sum[32], s_inv;
    s2 = simd_sum(s2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_sum[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint nsg = tpg >> 5;
        float t = 0.0f;
        for (uint j = 0; j < nsg; ++j) t += s_sum[j];
        s_inv = rsqrt(max(t, 1e-12f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_inv;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        xr[i] *= inv;
    }
}

// Extract CLS tokens [B, D] from LayerNorm'd full sequence [B, S, D] fp32
kernel void vit_gather_cls_f32(
    device const float* seq [[buffer(0)]],
    device float* cls_out [[buffer(1)]],
    constant ClsLnParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) // x = d [0..D), y = b [0..B)
{
    int d = int(gid.x), b = int(gid.y);
    if (d < p.D && b < p.B) {
        cls_out[b * p.D + d] = seq[b * p.S * p.D + d];
    }
}

// SigLIP Multihead Attention Pooling (MAP) cross-attention:
//   Q_probe [H, Dh] (precomputed fp32!) attends to KV [B * S, 2 * D] + kv_bias [2 * D]
//   4 simdgroups (128 threads) per (b, h) TG, parallel online softmax + exact merge!
kernel void vit_siglip_map_attn_f16(
    device const float* q_probe [[buffer(0)]], // [D]
    device const half* KV [[buffer(1)]],       // [B * S, 2 * D]
    device const float* kv_bias [[buffer(2)]], // [2 * D]
    device half* out [[buffer(3)]],            // [B, D]
    constant ViTAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = head [0..H), y = batch [0..B)
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int h = int(tgid.x), b = int(tgid.y);
    if (h >= p.H || b >= p.B) return;

    int D = p.H * p.Dh;
    int h_off = h * p.Dh;
    int stride_kv = 2 * D;
    int b_base = b * p.S * stride_kv;

    // Each lane owns up to 4 elements (supports Dh <= 128; for Dh=64: 2 elements/lane)
    float q_loc[4], acc_loc[4];
    int n_it = (p.Dh + 31) / 32;
    for (int k = 0; k < n_it; ++k) {
        int d = int(lane) + k * 32;
        q_loc[k] = (d < p.Dh) ? (q_probe[h_off + d] * p.scale) : 0.0f;
        acc_loc[k] = 0.0f;
    }

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    for (int s = int(sgid); s < p.S; s += 4) {
        int row_off = b_base + s * stride_kv + h_off;
        float dp = 0.0f;
        for (int k = 0; k < n_it; ++k) {
            int d = int(lane) + k * 32;
            if (d < p.Dh) {
                float kv = float(KV[row_off + d]) + kv_bias[h_off + d];
                dp += q_loc[k] * kv;
            }
        }
        float sc = simd_sum(dp);
        float m_new = max(m_sg, sc);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(clamp(m_sg - m_new, -80.0f, 0.0f));
        float w = exp(clamp(sc - m_new, -80.0f, 0.0f));
        l_sg = l_sg * alpha + w;
        m_sg = m_new;
        for (int k = 0; k < n_it; ++k) {
            int d = int(lane) + k * 32;
            if (d < p.Dh) {
                float vv = float(KV[row_off + D + d]) + kv_bias[D + h_off + d];
                acc_loc[k] = acc_loc[k] * alpha + w * vv;
            }
        }
    }

    // Merge 4 simdgroups in SRAM
    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float s_acc[4 * 128];
    if (lane == 0) {
        s_m[sgid] = m_sg;
        s_l[sgid] = l_sg;
    }
    for (int k = 0; k < n_it; ++k) {
        int d = int(lane) + k * 32;
        if (d < p.Dh) s_acc[sgid * 128 + d] = acc_loc[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0) {
        float m_all = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
        float w0 = (s_m[0] == -INFINITY) ? 0.0f : exp(clamp(s_m[0] - m_all, -80.0f, 0.0f));
        float w1 = (s_m[1] == -INFINITY) ? 0.0f : exp(clamp(s_m[1] - m_all, -80.0f, 0.0f));
        float w2 = (s_m[2] == -INFINITY) ? 0.0f : exp(clamp(s_m[2] - m_all, -80.0f, 0.0f));
        float w3 = (s_m[3] == -INFINITY) ? 0.0f : exp(clamp(s_m[3] - m_all, -80.0f, 0.0f));
        float l_all = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
        float inv_l = 1.0f / max(l_all, 1e-20f);
        for (int k = 0; k < n_it; ++k) {
            int d = int(lane) + k * 32;
            if (d < p.Dh) {
                float v = (s_acc[0 * 128 + d] * w0 + s_acc[1 * 128 + d] * w1 +
                           s_acc[2 * 128 + d] * w2 + s_acc[3 * 128 + d] * w3) * inv_l;
                out[b * D + h_off + d] = half(v);
            }
        }
    }
}

// =========================================================================
// 8. Depth-Anything-V2 DPT Neck & Head Kernels (100% Bare-Metal NHWC!)
// =========================================================================

// Tap backbone LayerNorm on patch tokens 1..S-1 (drops CLS token 0 directly!) -> [B * N_p, D] fp16
kernel void dpt_tap_ln_nocls_f32_to_f16(
    device const float* res [[buffer(0)]], // [B * S, D]
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device half* dst [[buffer(3)]],        // [B * (S-1), D]
    constant ClsLnParams& p [[buffer(4)]], // B, S, D, eps
    uint row [[threadgroup_position_in_grid]], // [0 .. B*(S-1))
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int np = p.S - 1;
    if (int(row) >= p.B * np) return;
    int batch = int(row) / np;
    int pidx = int(row) - batch * np;
    device const float* xr = res + (batch * p.S + pidx + 1) * p.D;
    device half* yr = dst + int(row) * p.D;

    float sum = 0.0f, sum2 = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = xr[i];
        sum += v;
        sum2 += v * v;
    }
    threadgroup float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = simd_sum(sum); sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint nsg = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / float(p.D);
        float var = max(ts2 / float(p.D) - mean * mean, 0.0f);
        s_mean = mean;
        s_inv = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean, inv = s_inv;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        yr[i] = half((xr[i] - mean) * inv * w[i] + b[i]);
    }
}

// Pixel-unshuffle + bias for non-overlapping ConvTranspose2d (k=S, stride=S, pad=0)
// src: [B * H * W, S * S * C] fp16 -> dst: [B, H * S, W * S, C] fp16
struct UnshuffleParams {
    int B, H, W, C, S;
};

kernel void dpt_pixel_unshuffle_bias_f16(
    device const half* src [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant UnshuffleParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]) // x = c4 [0..C/4), y = x_out [0..W*S), z = b*H*S + y_out
{
    int c4 = int(gid.x) * 4;
    int ox = int(gid.y);
    int z = int(gid.z);
    int H_out = p.H * p.S;
    int W_out = p.W * p.S;
    if (c4 >= p.C || ox >= W_out || z >= p.B * H_out) return;

    int b = z / H_out;
    int oy = z - b * H_out;
    int iy = oy / p.S;
    int ky = oy - iy * p.S;
    int ix = ox / p.S;
    int kx = ox - ix * p.S;

    int src_row = (b * p.H + iy) * p.W + ix;
    int src_col = (ky * p.S + kx) * p.C + c4;
    float4 v = float4(*(device const half4*)(src + (size_t)src_row * (p.S * p.S * p.C) + src_col));
    v += *(device const float4*)(bias + c4);
    *(device half4*)(dst + ((size_t)z * W_out + ox) * p.C + c4) = half4(v);
}

// Stride-2 3x3 p=1 im2col for Reassemble stage 3 ([B, H, W, C] -> [B*H_out*W_out, 9*C])
struct Im2ColS2Params {
    int B, H, W, H_out, W_out, C;
};

kernel void dpt_im2col_s2_f16(
    device const half* src [[buffer(0)]],
    device half* col [[buffer(1)]],
    constant Im2ColS2Params& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) // x = k4 [0..9*C/4), y = ox [0..W_out), z = b*H_out + oy
{
    int k4 = int(gid.x) * 4;
    int ox = int(gid.y);
    int z = int(gid.z);
    if (k4 >= 9 * p.C || ox >= p.W_out || z >= p.B * p.H_out) return;

    int b = z / p.H_out;
    int oy = z - b * p.H_out;
    int tap = k4 / p.C;
    int c4 = k4 - tap * p.C;
    int ky = tap / 3;
    int kx = tap - ky * 3;
    int iy = oy * 2 + ky - 1;
    int ix = ox * 2 + kx - 1;

    half4 v = half4(0.0h);
    if (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W) {
        v = *(device const half4*)(src + (((size_t)b * p.H + iy) * p.W + ix) * p.C + c4);
    }
    *(device half4*)(col + ((size_t)z * p.W_out + ox) * (9 * p.C) + k4) = v;
}

struct Conv3x3Params {
    int B, H, W, C_in, C_out;
};

// The ReLU before a convolution.
struct Positive { half2 operator()(half2 v, int, int) const thread { return max(v, half2(0.0h)); } };

// The sums of a 3x3 convolution with padding 1 (tf_metal_blocks.metal): RM blocks of 8 pixels from m0 on, one line of the map after the
// other, by RN blocks of 8 outputs from n0 on. The channels come from the map itself, and a pixel outside of it reads `zeros`.
template <int RM, int RN, int U>
inline void dpt_conv_sums(
    thread float2 (&sum)[RM][RN], device const half* X, device const half* W, device const half* zeros,
    constant Conv3x3Params& p, int m0, int n0, uint lane)
{
    const int col = block_col(lane);
    simdgroup_float8x8 y[RM][RN];
    device const half *image[RM], *x[RM], *w[RN], *next[RN];
    int2 at[RM];
    BLOCK_EACH(r, RM) {
        const int m = min(m0 + r * 8 + block_row(lane), p.B * p.H * p.W - 1), line = m / p.W, b = line / p.H;
        at[r] = int2(m - line * p.W, line - b * p.H) - 1;
        image[r] = X + size_t(b) * p.H * p.W * p.C_in + col;
        BLOCK_EACH(n, RN) block_pair(y[r][n]) = float2(0.0f);
    }
    for (int t = 0; t < 9; ++t) {
        BLOCK_EACH(r, RM) {
            const int2 i = at[r] + int2(t % 3, t / 3);
            x[r] = all(i >= 0 && i < int2(p.W, p.H)) ? image[r] + (i.y * p.W + i.x) * p.C_in : zeros + col;
        }
        block_weights(w, next, W + size_t(t) * p.C_out * p.C_in, p.C_out, p.C_in, n0, false, lane);
        if (CONV_PRE_RELU) block_channels<RM, U>(y, x, w, next, 0, p.C_in, Positive());
        else block_channels<RM, U>(y, x, w, next, 0, p.C_in);
    }
    BLOCK_EACH(r, RM) BLOCK_EACH(n, RN) sum[r][n] = block_pair(y[r][n]);
}

template <int RM, int RN, int U>
kernel void dpt_conv3x3(
    device const half* X [[buffer(0)]],       // [B, H, W, C_in]
    device const half* W [[buffer(1)]],       // [9, C_out, C_in]
    device const float* bias [[buffer(2)]],   // [C_out]
    device const half* Res1 [[buffer(3)]],    // [B, H, W, C_out]
    device const half* Res2 [[buffer(4)]],    // [B, H, W, C_out]
    device half* Out [[buffer(5)]],           // [B, H, W, C_out]
    constant Conv3x3Params& p [[buffer(6)]],
    device const half* zeros [[buffer(7)]],   // [C_in]
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int m0 = int(tg.y) * RM * 8, n0 = int(tg.x) * RN * 8;
    float2 sum[RM][RN];
    dpt_conv_sums<RM, RN, U>(sum, X, W, zeros, p, m0, n0, lane);
    BLOCK_EACH(r, RM) BLOCK_EACH(n, RN) {
        const int m = m0 + r * 8 + block_row(lane), c = n0 + n * 8 + block_col(lane);
        if (m >= p.B * p.H * p.W || c >= p.C_out) continue;
        const size_t at = size_t(m) * p.C_out + c;
        float2 v = sum[r][n];
        if (CONV_HAS_BIAS) v += *(device const float2*)(bias + c);
        if (CONV_RES_MODE >= 1) v += float2(*(device const half2*)(Res1 + at));
        if (CONV_RES_MODE == 2) v += float2(*(device const half2*)(Res2 + at));
        if (CONV_POST_RELU) v = max(v, 0.0f);
        *(device half2*)(Out + at) = half2(v);
    }
}
#define DPT_CONV(RM, RN, U) template [[host_name("dpt_conv3x3_" #RM "x" #RN "x" #U)]] kernel decltype(dpt_conv3x3<RM, RN, U>) dpt_conv3x3<RM, RN, U>;
DPT_CONV(3, 2, 4) DPT_CONV(4, 2, 2)

struct DepthEndParams {
    int is_metric;
    float max_depth;
};

inline float dpt_depth(float v, constant DepthEndParams& p)
{
    return (p.is_metric ? vit_sigmoid_safe(v) : max(v, 0.0f)) * p.max_depth;
}

// The last two convolutions of the head: 3x3 to 32 channels, + bias, ReLU, and 1x1 to the depth. The 32 channels stay in registers.
template <int U>
kernel void dpt_head_conv23(
    device const half* X [[buffer(0)]],      // [B, H, W, C_in]
    device const half* W2 [[buffer(1)]],     // [9, 32, C_in]
    device const float* b2 [[buffer(2)]],    // [32]
    device const float* w3 [[buffer(3)]],    // [32]
    device const float* b3 [[buffer(4)]],    // [1]
    device float* dst [[buffer(5)]],         // [B, H, W]
    constant Conv3x3Params& p [[buffer(6)]],
    device const half* zeros [[buffer(7)]],  // [C_in]
    constant DepthEndParams& end [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int m0 = int(tg.y) * 16, col = block_col(lane);
    float2 sum[2][4];
    dpt_conv_sums<2, 4, U>(sum, X, W2, zeros, p, m0, 0, lane);
    BLOCK_EACH(r, 2) {
        float d = 0.0f;
        BLOCK_EACH(n, 4) {
            const int c = n * 8 + col;
            d += dot(max(sum[r][n] + *(device const float2*)(b2 + c), 0.0f), *(device const float2*)(w3 + c));
        }
        d += simd_shuffle_xor(d, 1); // the four lanes of the same pixel
        d += simd_shuffle_xor(d, 8);
        const int m = m0 + r * 8 + block_row(lane);
        if (col == 0 && m < p.B * p.H * p.W) dst[m] = dpt_depth(d + b3[0], end);
    }
}
#define DPT_HEAD(U) template [[host_name("dpt_head_conv23_" #U)]] kernel decltype(dpt_head_conv23<U>) dpt_head_conv23<U>;
DPT_HEAD(2) DPT_HEAD(4)

// Exact PyTorch bilinear upsample (align_corners=True), NHWC half4 vectorized
struct UpsampleParams {
    int B, H_in, W_in, H_out, W_out, C;
};

kernel void dpt_bilinear_ac_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant UpsampleParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) // x = c4 [0..C/4), y = ox [0..W_out), z = b*H_out + oy
{
    int c4 = int(gid.x) * 4;
    int ox = int(gid.y);
    int z = int(gid.z);
    if (c4 >= p.C || ox >= p.W_out || z >= p.B * p.H_out) return;

    int b = z / p.H_out;
    int oy = z - b * p.H_out;

    float fy = (p.H_out > 1) ? (float(oy) * float(p.H_in - 1) / float(p.H_out - 1)) : 0.0f;
    float fx = (p.W_out > 1) ? (float(ox) * float(p.W_in - 1) / float(p.W_out - 1)) : 0.0f;
    int y0 = int(floor(fy));
    int x0 = int(floor(fx));
    int y1 = min(y0 + 1, p.H_in - 1);
    int x1 = min(x0 + 1, p.W_in - 1);
    float wy = fy - float(y0);
    float wx = fx - float(x0);

    size_t b_base = (size_t)b * (size_t)p.H_in * (size_t)p.W_in * (size_t)p.C;
    float4 v00 = float4(*(device const half4*)(src + b_base + ((size_t)y0 * p.W_in + x0) * p.C + c4));
    float4 v01 = float4(*(device const half4*)(src + b_base + ((size_t)y0 * p.W_in + x1) * p.C + c4));
    float4 v10 = float4(*(device const half4*)(src + b_base + ((size_t)y1 * p.W_in + x0) * p.C + c4));
    float4 v11 = float4(*(device const half4*)(src + b_base + ((size_t)y1 * p.W_in + x1) * p.C + c4));

    float4 top = v00 + wx * (v01 - v00);
    float4 bot = v10 + wx * (v11 - v10);
    float4 out = top + wy * (bot - top);
    *(device half4*)(dst + ((size_t)z * p.W_out + ox) * p.C + c4) = half4(out);
}

// The last 1x1 convolution of the head alone
struct DepthHead3Params {
    int B, H, W, C;
};

kernel void dpt_head_conv3_f32(
    device const half* src [[buffer(0)]],   // [B, H, W, C]
    device const float* w [[buffer(1)]],    // [C]
    device const float* bias [[buffer(2)]], // [1]
    device float* dst [[buffer(3)]],        // [B, H, W]
    constant DepthHead3Params& p [[buffer(4)]],
    constant DepthEndParams& end [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])  // x = ox [0..W), y = b*H + oy
{
    int ox = int(gid.x);
    int y = int(gid.y);
    if (ox >= p.W || y >= p.B * p.H) return;

    device const half* ptr = src + ((size_t)y * p.W + ox) * p.C;
    float acc = bias[0];
    for (int c = 0; c < p.C; c += 4) {
        float4 xv = float4(*(device const half4*)(ptr + c));
        float4 wv = *(device const float4*)(w + c);
        acc += dot(xv, wv);
    }
    dst[(size_t)y * p.W + ox] = dpt_depth(acc, end);
}

// =========================================================================
// 9. ViTPose simple decoder (ReLU -> 4x bilinear -> 3x3 conv), commuted
// =========================================================================

// Final backbone LayerNorm + ReLU per token -> fp16 GEMM input [B * S, D]
kernel void vitpose_ln_relu_f32_to_f16(
    device const float* res [[buffer(0)]], // [B * S, D]
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device half* dst [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M) return;
    device const float* xr = res + int(row) * p.D;
    device half* yr = dst + int(row) * p.D;
    float sum = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) sum += xr[i];
    threadgroup float s_part[32], s_mean, s_inv;
    sum = simd_sum(sum);
    uint sg = tid >> 5, nsg = tpg >> 5;
    if ((tid & 31) == 0) s_part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint j = 0; j < nsg; ++j) t += s_part[j];
        s_mean = t / float(p.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean;
    float sq = 0.0f;  // two-pass variance: the ViTPose residual stream has a large mean
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float d = xr[i] - mean;
        sq += d * d;
    }
    sq = simd_sum(sq);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31) == 0) s_part[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint j = 0; j < nsg; ++j) t += s_part[j];
        s_inv = rsqrt(t / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_inv;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        yr[i] = half(max((xr[i] - mean) * inv * w[i] + b[i], 0.0f));
    }
}

struct PoseHeadParams { int B, H_p, W_p, K, rows, scale; };

// proj [B * H_p * W_p, rows] holds tap t = 3 * dy + dx of joint k in column t * K + k.
// Heatmap (y, x) = bias + sum over taps of the bilinearly upsampled (align_corners=False)
// tap channel read at (y + dy - 1, x + dx - 1), zero outside: the 3x3 conv's padding.
kernel void vitpose_tap_upsample_f32(
    device const float* proj [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* out [[buffer(2)]],         // [B, K, H_p * s, W_p * s]
    constant PoseHeadParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])   // x = column, y = row, z = b * K + k
{
    int Ho = p.H_p * p.scale, Wo = p.W_p * p.scale;
    int ox = int(gid.x), oy = int(gid.y), bk = int(gid.z);
    if (ox >= Wo || oy >= Ho || bk >= p.B * p.K) return;
    int b = bk / p.K, k = bk - b * p.K;
    float inv = 1.0f / float(p.scale);
    device const float* src = proj + (size_t)b * p.H_p * p.W_p * p.rows + k;
    float acc = bias[k];
    for (int dy = 0; dy < 3; ++dy) {
        int y = oy + dy - 1;
        if (y < 0 || y >= Ho) continue;
        float sy = max((float(y) + 0.5f) * inv - 0.5f, 0.0f);
        int y0 = min(int(sy), p.H_p - 1);
        int y1 = min(y0 + 1, p.H_p - 1);
        float ly = sy - float(y0);
        for (int dx = 0; dx < 3; ++dx) {
            int x = ox + dx - 1;
            if (x < 0 || x >= Wo) continue;
            float sx = max((float(x) + 0.5f) * inv - 0.5f, 0.0f);
            int x0 = min(int(sx), p.W_p - 1);
            int x1 = min(x0 + 1, p.W_p - 1);
            float lx = sx - float(x0);
            int c = (dy * 3 + dx) * p.K;
            float v00 = src[(y0 * p.W_p + x0) * p.rows + c];
            float v01 = src[(y0 * p.W_p + x1) * p.rows + c];
            float v10 = src[(y1 * p.W_p + x0) * p.rows + c];
            float v11 = src[(y1 * p.W_p + x1) * p.rows + c];
            acc += (1.0f - ly) * ((1.0f - lx) * v00 + lx * v01) + ly * ((1.0f - lx) * v10 + lx * v11);
        }
    }
    out[((size_t)bk * Ho + oy) * Wo + ox] = acc;
}

// =========================================================================
// 10. Package 1 Extensions: CLIP/SigLIP Text Tower, DINOv3 2D RoPE + SwiGLU, ViT Classifier
// =========================================================================
struct TextEmbedParams { int B, S, D, vocab_size, max_pos; float eps; };
struct Rope2DParams    { int B, S, N_p, num_prefix, H, Dh; };
struct SwiGLUParams    { int M, N; };
struct SliceBiasParams { int B, N, N_pad, has_bias; };
struct PoolLnParams    { int B, S, D, pool_mode, eos_token_id; float eps; };

// Fused token_embedding[id] + pos_embedding[s] -> out_res (FP32) AND LayerNorm0 -> out_xnorm (FP16)
kernel void vit_text_embed_ln_f32_to_f16(
    device const int* input_ids [[buffer(0)]],
    device const half* tok_embed [[buffer(1)]],
    device const float* pos_embed [[buffer(2)]],
    device const float* ln_w [[buffer(3)]],
    device const float* ln_b [[buffer(4)]],
    device float* out_res [[buffer(5)]],
    device half* out_xnorm [[buffer(6)]],
    constant TextEmbedParams& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.B * p.S) return;
    int s = int(row) % p.S;
    int tok_id = clamp(input_ids[row], 0, p.vocab_size - 1);
    int pos_id = min(s, p.max_pos - 1);

    int D4 = p.D >> 2;
    device const half4* te4 = (device const half4*)(tok_embed + (size_t)tok_id * p.D);
    device const float4* pe4 = (device const float4*)(pos_embed + (size_t)pos_id * p.D);
    device float4* r4 = (device float4*)(out_res + (size_t)row * p.D);
    device half4* y4 = (device half4*)(out_xnorm + (size_t)row * p.D);
    device const float4* w4 = (device const float4*)ln_w;
    device const float4* b4 = (device const float4*)ln_b;

    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = float4(te4[i]) + pe4[i];
        r4[i] = v;
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        sum += v.x + v.y + v.z + v.w;
        sum2 += dot(v, v);
    }
    threadgroup float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = simd_sum(sum); sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint nsg = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / float(p.D);
        s_mean = mean;
        s_inv = rsqrt(max(ts2 / float(p.D) - mean * mean, 0.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean, inv = s_inv;
    int idx = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = (idx < 4) ? loc[idx] : r4[i];
        idx++;
        y4[i] = half4((v - mean) * inv * w4[i] + b4[i]);
    }
}

// DINOv3 fused QKV bias + 2D RoPE on Q/K (skipping prefix tokens):
// Adds qkv_bias to ALL B*S rows (Q, K, V) and rotates Q & K for patch tokens s >= num_prefix!
// Subsequent FlashAttention-2 receives a zero qkv_bias buffer so R(x W + b) is exact!
kernel void vit_apply_rope2d_qkv_f16(
    device half* QKV [[buffer(0)]],
    device const float* qkv_bias [[buffer(1)]],
    device const float* rope_cos [[buffer(2)]],
    device const float* rope_sin [[buffer(3)]],
    constant Rope2DParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) // x = [0 .. H * (Dh/2)), y = row [0 .. B*S)
{
    int half_dh = p.Dh >> 1;
    int idx = int(gid.x);
    int row = int(gid.y);
    int total_hd = p.H * half_dh;
    if (idx >= total_hd || row >= p.B * p.S) return;

    int b = row / p.S;
    int s = row - b * p.S;
    int h = idx / half_dh;
    int d = idx - h * half_dh;
    int D = p.H * p.Dh;
    size_t base = (size_t)row * (3 * D) + h * p.Dh + d;

    float q0 = float(QKV[base]) + qkv_bias[h * p.Dh + d];
    float q1 = float(QKV[base + half_dh]) + qkv_bias[h * p.Dh + d + half_dh];
    float k0 = float(QKV[base + D]) + qkv_bias[D + h * p.Dh + d];
    float k1 = float(QKV[base + D + half_dh]) + qkv_bias[D + h * p.Dh + d + half_dh];
    float v0 = float(QKV[base + 2 * D]) + qkv_bias[2 * D + h * p.Dh + d];
    float v1 = float(QKV[base + 2 * D + half_dh]) + qkv_bias[2 * D + h * p.Dh + d + half_dh];

    if (s >= p.num_prefix) {
        int patch = s - p.num_prefix;
        float c = rope_cos[(size_t)patch * half_dh + d];
        float sn = rope_sin[(size_t)patch * half_dh + d];
        QKV[base]               = half(q0 * c - q1 * sn);
        QKV[base + half_dh]     = half(q1 * c + q0 * sn);
        QKV[base + D]           = half(k0 * c - k1 * sn);
        QKV[base + D + half_dh] = half(k1 * c + k0 * sn);
    } else {
        QKV[base]               = half(q0);
        QKV[base + half_dh]     = half(q1);
        QKV[base + D]           = half(k0);
        QKV[base + D + half_dh] = half(k1);
    }
    QKV[base + 2 * D]           = half(v0);
    QKV[base + 2 * D + half_dh] = half(v1);
}

// Fused SwiGLU for DINOv3 gated MLP: input [M, 2*N] = [gate, up], bias [2*N] -> out [M, N]
kernel void vit_bias_swiglu_f16(
    device const half* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant SwiGLUParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) // x = c4 [0..N/4), y = m [0..M)
{
    int c4 = int(gid.x) * 4;
    int m = int(gid.y);
    if (c4 >= p.N || m >= p.M) return;
    size_t row_in = (size_t)m * (2 * p.N);
    float4 g = float4(*(device const half4*)(x + row_in + c4)) + *(device const float4*)(bias + c4);
    float4 u = float4(*(device const half4*)(x + row_in + p.N + c4)) + *(device const float4*)(bias + p.N + c4);
    float4 o = float4(
        (g.x * vit_sigmoid_safe(g.x)) * u.x,
        (g.y * vit_sigmoid_safe(g.y)) * u.y,
        (g.z * vit_sigmoid_safe(g.z)) * u.z,
        (g.w * vit_sigmoid_safe(g.w)) * u.w);
    *(device half4*)(out + (size_t)m * p.N + c4) = half4(o);
}

// Pool arbitrary per-batch token (explicit pool_idx, or CLIP argmax/eos, or SigLIP last token S-1)
// and apply post_ln -> FP16 + FP32
kernel void vit_pool_ln_f32_to_f16(
    device const float* res [[buffer(0)]],
    device const int* input_ids [[buffer(1)]],
    device const int* pool_indices [[buffer(2)]],
    device const float* w [[buffer(3)]],
    device const float* b [[buffer(4)]],
    device half* out_f16 [[buffer(5)]],
    device float* out_f32 [[buffer(6)]],
    constant PoolLnParams& p [[buffer(7)]],
    constant int& has_pool_indices [[buffer(8)]],
    uint batch [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(batch) >= p.B) return;
    threadgroup int s_idx;
    if (tid == 0) {
        int idx = 0;
        if (has_pool_indices) {
            idx = pool_indices[batch];
        } else if (p.pool_mode == 1) {
            idx = p.S - 1;
        } else if (p.eos_token_id == 2 || p.eos_token_id < 0) {
            device const int* ids = input_ids + (size_t)batch * p.S;
            int best_v = ids[0], best_i = 0;
            for (int s = 1; s < p.S; ++s) {
                if (ids[s] > best_v) { best_v = ids[s]; best_i = s; }
            }
            idx = best_i;
        } else {
            device const int* ids = input_ids + (size_t)batch * p.S;
            idx = 0;
            for (int s = 0; s < p.S; ++s) {
                if (ids[s] == p.eos_token_id) { idx = s; break; }
            }
        }
        s_idx = clamp(idx, 0, p.S - 1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float* xr = res + ((size_t)batch * p.S + s_idx) * p.D;
    float sum = 0.0f, sum2 = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = xr[i]; sum += v; sum2 += v * v;
    }
    threadgroup float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = simd_sum(sum); sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint nsg = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / float(p.D);
        s_mean = mean;
        s_inv = rsqrt(max(ts2 / float(p.D) - mean * mean, 0.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean, inv = s_inv;
    device half* yf16 = out_f16 + (size_t)batch * p.D;
    device float* yf32 = out_f32 + (size_t)batch * p.D;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float y = (xr[i] - mean) * inv * w[i] + b[i];
        yf16[i] = half(y);
        yf32[i] = y;
    }
}

// Copy [B, N_pad] -> [B, N] FP32 with optional bias
kernel void vit_slice_bias_f32(
    device const float* src [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant SliceBiasParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) // x = n [0..N), y = b [0..B)
{
    int n = int(gid.x), b = int(gid.y);
    if (n >= p.N || b >= p.B) return;
    float v = src[(size_t)b * p.N_pad + n];
    if (p.has_bias) v += bias[n];
    dst[(size_t)b * p.N + n] = v;
}
