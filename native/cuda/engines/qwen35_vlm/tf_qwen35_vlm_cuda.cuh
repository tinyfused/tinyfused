// SPDX-License-Identifier: MIT
// tinyfused bare-CUDA qwen35_vlm kernels: Qwen3.5 hybrid OCR VLMs
// (ATH-MaaS/OvisOCR3, datalab-to/surya-ocr-2.5, openbmb/MiniCPM-OCR-1.0). NVRTC-compiled.
//
// Same math and .tfw as native/metal/engines/qwen35_vlm/tf_qwen35_vlm.metal.
//   Vision : patch cast, learned position grid (bilinear / nearest), two-pass LayerNorm,
//            axial 2-D RoPE + FP16 cast, compact mma.sync FlashAttention-2 for Dh = 64 / 72
//            over packed segments (32-key tiles, < 12 KB smem), GELU, row gathers, the
//            4-token window attention of the MiniCPM layer-6 merger. GEMMs are cuBLASLt.
//   LM     : embedding/image-row gather, RMSNorm, Gated DeltaNet prefill (causal conv + SiLU +
//            L2 norm + decay/beta prep, register-resident recurrent scan, gated RMSNorm), the
//            fused single-launch Gated DeltaNet decode step, gated full attention (q/k norm +
//            interleaved MRoPE prep, causal GQA mma.sync FlashAttention-2 at Dh = 256 with the
//            sigmoid output gate fused, split-warp decode attention).
//   Decode : FP16 / BF12 (2-plane + FP16 CSR escapes) / zero-I2F Q8_g32 GEMVs with fused input
//            RMSNorm and STORE / ADD / SwiGLU / logits+argmax epilogues, GPU-side argmax + EOS
//            bookkeeping. Every decode kernel reads its position from Q35State, so a run of
//            decode steps is captured once into a CUDA Graph and replayed.
//   Packer : BF12 2-plane packer for tfcuda::Bf12Pool::build.

#include "tf_cuda_common.cuh"

#define Q35_MAX_EOS 8
#define Q35_MAX_K   4096   // largest decode GEMV reduction length (staged in shared memory)
#define Q35_DK      128    // Gated DeltaNet key / value head dim (checked by the engine)

// Must match Q35State in tf_qwen35_vlm_engine.cpp byte-for-byte.
struct Q35State {
    int n_ctx;     // tokens already in the KV cache / recurrent state
    int rope_pos;  // rotary position of the next decoded token (all axes)
    int cur_tok;   // token fed to the next decode step
    int done;      // 1 once EOS / max_new / max_ctx is reached
    int n_gen;     // tokens written to out_tokens
    int max_new;
    int max_ctx;
    int n_eos;
    int eos[Q35_MAX_EOS];
};

struct Q35ArgPart { float v; int i; };

struct PatchCastParams { int N, K, Kpad; };
struct PosParams       { int N, D, side; };
struct LnParams        { int M, D; float eps; int out_f16; };
struct VisCastParams   { int N, H, Dh, rope; };
struct VisAttnParams   { int H, stride, n_seg; float scale_log2; };
struct WinAttnParams   { int n_win, H, Dh; float scale; };
struct ActParams       { int n, kind; };
struct RowsParams      { int N, D; };
struct GdnPrepParams   { int T, P, Hk, Hv, conv_k; };
struct RingParams      { int T, P, C, km1, R; };
struct GdnScanParams   { int T, Hk, Hv; };
struct GatedNormParams { int T, Hv, P, z_off; float eps; };
struct GdnStepParams   { int P, Hk, Hv, conv_k, R, z_off; float eps; };
struct FaPrepParams    { int T, P, H, KVH, rot, sec_h, sec_w, max_ctx, use_state; float eps; };
struct LmAttnParams    { int T, H, KVH, max_ctx, P, gate_off; float scale_log2; };
struct DecAttnParams   { int H, KVH, max_ctx, P, gate_off; float scale; };
struct Q35GemvParams   { int N, K, has_norm, write_logits, n_esc; float eps; };
struct ArgFinParams    { int n_part, first; };
struct Bf12PackParams  { int N, K, esc_cap, pad0; };
struct Bf12RawEsc      { int32_t row; uint16_t col; uint16_t val_bits; };

// -------------------------------------------------------------------------
// Scalar helpers (IEEE paths: the engine compiles without --use_fast_math)
// -------------------------------------------------------------------------
__device__ __forceinline__ float q35_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float q35_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float q35_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float q35_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
__device__ __forceinline__ float q35_gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f)); }

__device__ __forceinline__ uint32_t q35_pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void q35_mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Block-wide sum for blockDim.x a multiple of 32 (<= 1024). red holds >= 32 floats.
__device__ __forceinline__ float q35_block_sum(float v, float* red) {
    const int lane = (int)threadIdx.x & 31, warp = (int)threadIdx.x >> 5, nw = (int)blockDim.x >> 5;
    v = tf_warp_sum(v);
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += red[i];
    return t;
}

// =========================================================================
// 1. Vision input prep
// =========================================================================
// f32 patches [N, K] -> f16 [N, Kpad] (zero padded).  grid (N, (Kpad + 255) / 256), block 256
extern "C" __global__ void q35_patch_cast(const float* __restrict__ src, __half* __restrict__ dst, PatchCastParams p)
{
    int k = (int)(blockIdx.y * blockDim.x + threadIdx.x), n = (int)blockIdx.x;
    if (n >= p.N || k >= p.Kpad) return;
    dst[(size_t)n * p.Kpad + k] = __float2half_rn(k < p.K ? src[(size_t)n * p.K + k] : 0.0f);
}

// Qwen3.5 ViT: bilinear (align_corners) resample of the learned side x side grid, added to x.
// rc[t] = (row, col, grid_h, grid_w).  grid (N, (D + 255) / 256), block 256
extern "C" __global__ void q35_vis_pos_bilinear(float* __restrict__ x, const float* __restrict__ pos,
                                                const int4* __restrict__ rc, PosParams p)
{
    int d = (int)(blockIdx.y * blockDim.x + threadIdx.x), t = (int)blockIdx.x;
    if (t >= p.N || d >= p.D) return;
    int4 q = rc[t];
    float side1 = (float)(p.side - 1);
    float sh = (float)q.x * side1 / (float)max(q.z - 1, 1);
    float sw = (float)q.y * side1 / (float)max(q.w - 1, 1);
    float fh = floorf(sh), fw = floorf(sw);
    int ha = min(max((int)fh, 0), p.side - 1), hb = min(max((int)fh + 1, 0), p.side - 1);
    int wa = min(max((int)fw, 0), p.side - 1), wb = min(max((int)fw + 1, 0), p.side - 1);
    float wha = fmaxf(1.0f - fabsf(sh - fh), 0.0f), whb = fmaxf(1.0f - fabsf(sh - fh - 1.0f), 0.0f);
    float wwa = fmaxf(1.0f - fabsf(sw - fw), 0.0f), wwb = fmaxf(1.0f - fabsf(sw - fw - 1.0f), 0.0f);
    float acc = pos[(size_t)(ha * p.side + wa) * p.D + d] * (wha * wwa);
    acc += pos[(size_t)(ha * p.side + wb) * p.D + d] * (wha * wwb);
    acc += pos[(size_t)(hb * p.side + wa) * p.D + d] * (whb * wwa);
    acc += pos[(size_t)(hb * p.side + wb) * p.D + d] * (whb * wwb);
    x[(size_t)t * p.D + d] += acc;
}

// MiniCPM SigLIP: nearest-bucket learned position (aux[t].x = table row), added to x.
extern "C" __global__ void q35_vis_pos_gather(float* __restrict__ x, const float* __restrict__ pos,
                                              const int4* __restrict__ aux, PosParams p)
{
    int d = (int)(blockIdx.y * blockDim.x + threadIdx.x), t = (int)blockIdx.x;
    if (t >= p.N || d >= p.D) return;
    x[(size_t)t * p.D + d] += pos[(size_t)aux[t].x * p.D + d];
}

// =========================================================================
// 2. Norms (two-pass, FP32 statistics). Block per row, 256 threads.
// =========================================================================
extern "C" __global__ void __launch_bounds__(256) q35_layernorm(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, void* __restrict__ y,
    LnParams p)
{
    __shared__ float red[32];
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    const float* xr = x + (size_t)row * p.D;
    float s = 0.0f;
    for (int i = (int)threadIdx.x; i < p.D; i += (int)blockDim.x) s += xr[i];
    float mean = q35_block_sum(s, red) / (float)p.D;
    float s2 = 0.0f;
    for (int i = (int)threadIdx.x; i < p.D; i += (int)blockDim.x) { float d = xr[i] - mean; s2 += d * d; }
    float inv = rsqrtf(q35_block_sum(s2, red) / (float)p.D + p.eps);
    for (int i = (int)threadIdx.x; i < p.D; i += (int)blockDim.x) {
        float v = (xr[i] - mean) * inv * w[i] + b[i];
        if (p.out_f16) static_cast<__half*>(y)[(size_t)row * p.D + i] = __float2half_rn(v);
        else static_cast<float*>(y)[(size_t)row * p.D + i] = v;
    }
}

// RMSNorm (weight already 1 + w).
extern "C" __global__ void __launch_bounds__(256) q35_rmsnorm(
    const float* __restrict__ x, const float* __restrict__ w, void* __restrict__ y, LnParams p)
{
    __shared__ float red[32];
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    const float* xr = x + (size_t)row * p.D;
    float s2 = 0.0f;
    for (int i = (int)threadIdx.x; i < p.D; i += (int)blockDim.x) s2 += xr[i] * xr[i];
    float inv = rsqrtf(q35_block_sum(s2, red) / (float)p.D + p.eps);
    for (int i = (int)threadIdx.x; i < p.D; i += (int)blockDim.x) {
        float v = xr[i] * inv * w[i];
        if (p.out_f16) static_cast<__half*>(y)[(size_t)row * p.D + i] = __float2half_rn(v);
        else static_cast<float*>(y)[(size_t)row * p.D + i] = v;
    }
}

// =========================================================================
// 3. Vision attention
// =========================================================================
// f32 qkv [N, 3D] -> f16 [N, 3D]; with rope = 1 the Qwen3.5 ViT axial 2-D RoPE is applied to q, k:
// head dims [0, Dh/4) rotate with row * inv[j], [Dh/4, Dh/2) with col * inv[j] (rotate_half).
// grid (N, (3D + 255) / 256), block 256
extern "C" __global__ void q35_vis_qkv_cast(const float* __restrict__ src, __half* __restrict__ dst,
                                            const int4* __restrict__ rc, const float* __restrict__ inv_freq,
                                            VisCastParams p)
{
    int c = (int)(blockIdx.y * blockDim.x + threadIdx.x), t = (int)blockIdx.x;
    int D = p.H * p.Dh;
    if (t >= p.N || c >= 3 * D) return;
    size_t base = (size_t)t * 3 * D;
    float v = src[base + c];
    if (p.rope && c < 2 * D) {
        int d = (c % D) % p.Dh;
        int head0 = c - d;
        int half_dim = p.Dh / 2, quarter = p.Dh / 4;
        int j = d % half_dim;
        int4 q = rc[t];
        float ang = (j < quarter ? (float)q.x : (float)q.y) * inv_freq[j % quarter];
        float other = d < half_dim ? -src[base + head0 + d + half_dim] : src[base + head0 + d - half_dim];
        v = v * cosf(ang) + other * sinf(ang);
    }
    dst[base + c] = __float2half_rn(v);
}

// mma.sync FlashAttention-2 over packed non-causal segments (cu_seqlens). QKV f16 [N, 3D]
// (q | k | v, row stride p.stride), Out f16 [N, D]. 4 warps x 16 query rows, 32-key tiles;
// Dh = 72 is zero-padded to 80 for the QK^T k-steps. Smem: Dh 64 -> 9.7 KB, Dh 72 -> 11.4 KB.
// grid (ceil(max_seg / 64), H, n_seg), block 128
template <int DH>
__device__ __forceinline__ void q35_fa2_vis_impl(const __half* __restrict__ QKV, __half* __restrict__ Out,
                                                 const int* __restrict__ cu, VisAttnParams p)
{
    constexpr int DHP = (DH + 15) / 16 * 16;
    constexpr int KSTEP = DHP / 16;
    constexpr int NO = DH / 8;
    constexpr int KB = 32;
    constexpr int LDK = DHP + 8;
    constexpr int LDV = KB + 8;
    constexpr int CH = DH / 8;
    constexpr int CHP = DHP / 8;
    __shared__ __align__(16) unsigned short sK[KB * LDK];
    __shared__ __align__(16) unsigned short sVt[DH * LDV];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int seg = (int)blockIdx.z, h = (int)blockIdx.y;
    if (seg >= p.n_seg) return;
    const int s0 = cu[seg], S = cu[seg + 1] - s0;
    const int q0 = (int)blockIdx.x * 64;
    if (q0 >= S) return;
    const int D = p.H * DH;
    const int gr = lane >> 2, c2 = (lane & 3) * 2;
    const int qw = q0 + warp * 16;
    const __half* base = QKV + (size_t)s0 * p.stride + h * DH;

    uint32_t qa[KSTEP][4];
    {
        const int ra = qw + gr, rb = ra + 8;
#pragma unroll
        for (int kk = 0; kk < KSTEP; ++kk) {
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int col = kk * 16 + hi * 8 + c2;
                const bool in_dim = (kk * 16 + hi * 8) < DH;
                float2 va = make_float2(0.f, 0.f), vb = make_float2(0.f, 0.f);
                if (in_dim && ra < S) va = __half22float2(*reinterpret_cast<const __half2*>(base + (size_t)ra * p.stride + col));
                if (in_dim && rb < S) vb = __half22float2(*reinterpret_cast<const __half2*>(base + (size_t)rb * p.stride + col));
                qa[kk][hi * 2 + 0] = q35_pack_h2(va.x * p.scale_log2, va.y * p.scale_log2);
                qa[kk][hi * 2 + 1] = q35_pack_h2(vb.x * p.scale_log2, vb.y * p.scale_log2);
            }
        }
    }
    float o[NO][4];
#pragma unroll
    for (int j = 0; j < NO; ++j) { o[j][0] = 0.f; o[j][1] = 0.f; o[j][2] = 0.f; o[j][3] = 0.f; }
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.0f, l_b = 0.0f;

    for (int k0 = 0; k0 < S; k0 += KB) {
        __syncthreads();
        for (int idx = tid; idx < KB * CHP; idx += 128) {
            const int key = idx / CHP, ch = idx - key * CHP;
            const int gk = k0 + key;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = make_uint4(0u, 0u, 0u, 0u);
            if (gk < S && ch < CH) {
                const __half* src = base + (size_t)gk * p.stride + ch * 8;
                kv = *reinterpret_cast<const uint4*>(src + D);
                vv = *reinterpret_cast<const uint4*>(src + 2 * D);
            }
            *reinterpret_cast<uint4*>(sK + key * LDK + ch * 8) = kv;
            if (ch < CH) {
                const uint32_t wv[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    sVt[(ch * 8 + 2 * e) * LDV + key] = (unsigned short)(wv[e] & 0xFFFFu);
                    sVt[(ch * 8 + 2 * e + 1) * LDV + key] = (unsigned short)(wv[e] >> 16);
                }
            }
        }
        __syncthreads();
        if (qw >= S) continue;

        float s[KB / 8][4];
#pragma unroll
        for (int nt = 0; nt < KB / 8; ++nt) {
            s[nt][0] = 0.f; s[nt][1] = 0.f; s[nt][2] = 0.f; s[nt][3] = 0.f;
            const unsigned short* krow = sK + (nt * 8 + gr) * LDK + c2;
#pragma unroll
            for (int kk = 0; kk < KSTEP; ++kk) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + kk * 16);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + kk * 16 + 8);
                q35_mma(s[nt], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
            }
        }
        float mx_a = -INFINITY, mx_b = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < KB / 8; ++nt) {
            const int key = k0 + nt * 8 + c2;
            if (key >= S)     { s[nt][0] = -INFINITY; s[nt][2] = -INFINITY; }
            if (key + 1 >= S) { s[nt][1] = -INFINITY; s[nt][3] = -INFINITY; }
            mx_a = fmaxf(mx_a, fmaxf(s[nt][0], s[nt][1]));
            mx_b = fmaxf(mx_b, fmaxf(s[nt][2], s[nt][3]));
        }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        const float ref_a = (mn_a == -INFINITY) ? 0.0f : mn_a, ref_b = (mn_b == -INFINITY) ? 0.0f : mn_b;
        const float al_a = exp2f(m_a - ref_a), al_b = exp2f(m_b - ref_b);
        m_a = mn_a; m_b = mn_b;
        l_a *= al_a; l_b *= al_b;
#pragma unroll
        for (int j = 0; j < NO; ++j) { o[j][0] *= al_a; o[j][1] *= al_a; o[j][2] *= al_b; o[j][3] *= al_b; }
#pragma unroll
        for (int nt = 0; nt < KB / 8; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - ref_a); s[nt][1] = exp2f(s[nt][1] - ref_a);
            s[nt][2] = exp2f(s[nt][2] - ref_b); s[nt][3] = exp2f(s[nt][3] - ref_b);
            l_a += s[nt][0] + s[nt][1];
            l_b += s[nt][2] + s[nt][3];
        }
#pragma unroll
        for (int kj = 0; kj < KB / 16; ++kj) {
            const uint32_t a0 = q35_pack_h2(s[2 * kj][0], s[2 * kj][1]);
            const uint32_t a1 = q35_pack_h2(s[2 * kj][2], s[2 * kj][3]);
            const uint32_t a2 = q35_pack_h2(s[2 * kj + 1][0], s[2 * kj + 1][1]);
            const uint32_t a3 = q35_pack_h2(s[2 * kj + 1][2], s[2 * kj + 1][3]);
#pragma unroll
            for (int dt = 0; dt < NO; ++dt) {
                const unsigned short* vrow = sVt + (dt * 8 + gr) * LDV + kj * 16 + c2;
                q35_mma(o[dt], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(vrow),
                        *reinterpret_cast<const uint32_t*>(vrow + 8));
            }
        }
    }
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 1);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 1);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    const float inv_a = 1.0f / fmaxf(l_a, 1e-30f), inv_b = 1.0f / fmaxf(l_b, 1e-30f);
    const int ra = qw + gr, rb = ra + 8;
#pragma unroll
    for (int dt = 0; dt < NO; ++dt) {
        const int col = h * DH + dt * 8 + c2;
        if (ra < S) *reinterpret_cast<uint32_t*>(Out + (size_t)(s0 + ra) * D + col) = q35_pack_h2(o[dt][0] * inv_a, o[dt][1] * inv_a);
        if (rb < S) *reinterpret_cast<uint32_t*>(Out + (size_t)(s0 + rb) * D + col) = q35_pack_h2(o[dt][2] * inv_b, o[dt][3] * inv_b);
    }
}

extern "C" __global__ void __launch_bounds__(128) q35_fa2_vis_d64(const __half* __restrict__ QKV, __half* __restrict__ Out,
                                                                  const int* __restrict__ cu, VisAttnParams p)
{
    q35_fa2_vis_impl<64>(QKV, Out, cu, p);
}

extern "C" __global__ void __launch_bounds__(128) q35_fa2_vis_d72(const __half* __restrict__ QKV, __half* __restrict__ Out,
                                                                  const int* __restrict__ cu, VisAttnParams p)
{
    q35_fa2_vis_impl<72>(QKV, Out, cu, p);
}

// MiniCPM layer-6 window merger: attention inside each 2x2 window (4 consecutive rows).
// grid (n_win, H), block 32
extern "C" __global__ void q35_window_attn4(const __half* __restrict__ QKV, __half* __restrict__ Out, WinAttnParams p)
{
    const int win = (int)blockIdx.x, h = (int)blockIdx.y, lane = (int)threadIdx.x;
    if (win >= p.n_win) return;
    const int D = p.H * p.Dh, stride = 3 * D;
    const size_t base = (size_t)win * 4 * stride + (size_t)h * p.Dh;
    for (int qi = 0; qi < 4; ++qi) {
        float sc0 = 0.f, sc1 = 0.f, sc2 = 0.f, sc3 = 0.f;
        for (int d = lane; d < p.Dh; d += 32) {
            float qv = __half2float(QKV[base + qi * stride + d]);
            sc0 += qv * __half2float(QKV[base + 0 * stride + D + d]);
            sc1 += qv * __half2float(QKV[base + 1 * stride + D + d]);
            sc2 += qv * __half2float(QKV[base + 2 * stride + D + d]);
            sc3 += qv * __half2float(QKV[base + 3 * stride + D + d]);
        }
        sc0 = tf_warp_sum(sc0) * p.scale; sc1 = tf_warp_sum(sc1) * p.scale;
        sc2 = tf_warp_sum(sc2) * p.scale; sc3 = tf_warp_sum(sc3) * p.scale;
        const float m = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
        const float e0 = expf(sc0 - m), e1 = expf(sc1 - m), e2 = expf(sc2 - m), e3 = expf(sc3 - m);
        const float inv = 1.0f / (e0 + e1 + e2 + e3);
        for (int d = lane; d < p.Dh; d += 32) {
            float acc = e0 * __half2float(QKV[base + 0 * stride + 2 * D + d]) + e1 * __half2float(QKV[base + 1 * stride + 2 * D + d]) +
                        e2 * __half2float(QKV[base + 2 * stride + 2 * D + d]) + e3 * __half2float(QKV[base + 3 * stride + 2 * D + d]);
            Out[((size_t)win * 4 + qi) * D + (size_t)h * p.Dh + d] = __float2half_rn(acc * inv);
        }
    }
}

// =========================================================================
// 4. Elementwise / gathers
// =========================================================================
// y f16 = act(x f32); kind 0 = GELU tanh, 1 = exact GELU.  grid ((n + 255) / 256), block 256
extern "C" __global__ void q35_act_f16(const float* __restrict__ x, __half* __restrict__ y, ActParams p)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= p.n) return;
    float v = x[i];
    y[i] = __float2half_rn(p.kind == 0 ? q35_gelu_tanh(v) : q35_gelu_erf(v));
}

// SwiGLU over a fused [gate | up] row: src f32 [N, 2D] -> dst f16 [N, D].  grid (N, (D + 255)/256)
extern "C" __global__ void q35_swiglu_rows(const float* __restrict__ src, __half* __restrict__ dst, RowsParams p)
{
    int j = (int)(blockIdx.y * blockDim.x + threadIdx.x), t = (int)blockIdx.x;
    if (t >= p.N || j >= p.D) return;
    size_t b = (size_t)t * 2 * p.D + j;
    dst[(size_t)t * p.D + j] = __float2half_rn(q35_silu(src[b]) * src[b + p.D]);
}

extern "C" __global__ void q35_gather_rows(const float* __restrict__ src, float* __restrict__ dst,
                                           const int* __restrict__ perm, RowsParams p)
{
    int d = (int)(blockIdx.y * blockDim.x + threadIdx.x), r = (int)blockIdx.x;
    if (r >= p.N || d >= p.D) return;
    dst[(size_t)r * p.D + d] = src[(size_t)perm[r] * p.D + d];
}

// Mean of 4 consecutive rows: src [N * 4, D] -> dst [N, D].
extern "C" __global__ void q35_mean4(const float* __restrict__ src, float* __restrict__ dst, RowsParams p)
{
    int d = (int)(blockIdx.y * blockDim.x + threadIdx.x), r = (int)blockIdx.x;
    if (r >= p.N || d >= p.D) return;
    size_t b = (size_t)r * 4 * p.D + d;
    dst[(size_t)r * p.D + d] = (src[b] + src[b + p.D] + src[b + 2 * p.D] + src[b + 3 * p.D]) * 0.25f;
}

// =========================================================================
// 5. LM embedding
// =========================================================================
// h[t] = image feature row img_row[t] (>= 0) or embed[ids[t]].  grid (T, (D + 255)/256)
extern "C" __global__ void q35_embed_rows(const int* __restrict__ ids, const int* __restrict__ img_row,
                                          const __half* __restrict__ embed, const float* __restrict__ img,
                                          float* __restrict__ h, RowsParams p)
{
    int d = (int)(blockIdx.y * blockDim.x + threadIdx.x), t = (int)blockIdx.x;
    if (t >= p.N || d >= p.D) return;
    int r = img_row[t];
    h[(size_t)t * p.D + d] = r >= 0 ? img[(size_t)r * p.D + d] : __half2float(embed[(size_t)ids[t] * p.D + d]);
}

extern "C" __global__ void q35_embed_state(const Q35State* __restrict__ st, const __half* __restrict__ embed,
                                           float* __restrict__ h, int D)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (st->done || d >= D) return;
    h[d] = __half2float(embed[(size_t)st->cur_tok * D + d]);
}

// =========================================================================
// 6. Gated DeltaNet (dk = dv = 128)
// =========================================================================
// Prefill prep from a fresh state. proj f32 [T, P] = [q KD | k KD | v VD | z VD | b Hv | a Hv].
// Block per (t, k-head), 128 threads: thread i = q/k channel i of the head and value channel i of
// each v-head of the group. Outputs q (L2-normed, * dk^-1/2), k (L2-normed), v, g, beta.
extern "C" __global__ void __launch_bounds__(128) q35_gdn_prep(
    const float* __restrict__ proj, const float* __restrict__ conv_w, const float* __restrict__ neg_a,
    const float* __restrict__ dt_bias, float* __restrict__ qo, float* __restrict__ ko, float* __restrict__ vo,
    float* __restrict__ go, float* __restrict__ bo, GdnPrepParams p)
{
    __shared__ float red[32];
    const int t = (int)blockIdx.x, hk = (int)blockIdx.y, i = (int)threadIdx.x;
    if (t >= p.T || hk >= p.Hk) return;
    const int KD = p.Hk * Q35_DK, VD = p.Hv * Q35_DK, km1 = p.conv_k - 1;
    auto conv = [&](int c) -> float {
        float acc = 0.0f;
        for (int j = 0; j < p.conv_k; ++j) {
            int ts = t - km1 + j;
            if (ts >= 0) acc += conv_w[(size_t)c * p.conv_k + j] * proj[(size_t)ts * p.P + c];
        }
        return q35_silu(acc);
    };
    float qv = conv(hk * Q35_DK + i);
    float kv = conv(KD + hk * Q35_DK + i);
    float qss = q35_block_sum(qv * qv, red);
    float kss = q35_block_sum(kv * kv, red);
    qo[((size_t)t * p.Hk + hk) * Q35_DK + i] = qv * rsqrtf(qss + 1e-6f) * rsqrtf((float)Q35_DK);
    ko[((size_t)t * p.Hk + hk) * Q35_DK + i] = kv * rsqrtf(kss + 1e-6f);
    const int rep = p.Hv / p.Hk;
    for (int r = 0; r < rep; ++r) {
        const int hv = hk * rep + r;
        vo[((size_t)t * p.Hv + hv) * Q35_DK + i] = conv(2 * KD + hv * Q35_DK + i);
        if (i == 0) {
            float b = proj[(size_t)t * p.P + 2 * KD + 2 * VD + hv];
            float a = proj[(size_t)t * p.P + 2 * KD + 2 * VD + p.Hv + hv];
            go[(size_t)t * p.Hv + hv] = neg_a[hv] * q35_softplus(a + dt_bias[hv]);
            bo[(size_t)t * p.Hv + hv] = q35_sigmoid(b);
        }
    }
}

// Conv history ring [C][R] (R = conv_k slots, slot = position % R): store the last km1 inputs of
// the prompt so the decode step can read positions n_ctx - km1 .. n_ctx - 1 while it writes n_ctx.
extern "C" __global__ void q35_gdn_ring_store(const float* __restrict__ proj, float* __restrict__ ring, RingParams p)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= p.C) return;
    for (int j = 0; j < p.km1; ++j) {
        int pos = p.T - p.km1 + j;
        if (pos >= 0) ring[(size_t)c * p.R + pos % p.R] = proj[(size_t)pos * p.P + c];
    }
}

// Register-resident gated delta rule over T tokens (prefill). state f32 [Hv][128 cols][128 rows].
// One warp owns 4 value columns; lane l holds rows [4l, 4l + 4) of each.
// Per token: S *= exp(g); m = S^T k; d = (v - m) * beta; S += k d^T; y = S^T q.
// grid (Hv, 8), block 128
extern "C" __global__ void __launch_bounds__(128) q35_gdn_scan(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta, float* __restrict__ state, float* __restrict__ y,
    GdnScanParams p)
{
    const int hv = (int)blockIdx.x, warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const int col0 = ((int)blockIdx.y * 4 + warp) * 4;
    if (hv >= p.Hv || col0 >= Q35_DK) return;
    const int hk = hv / (p.Hv / p.Hk);
    float* sbase = state + ((size_t)hv * Q35_DK + col0) * Q35_DK + lane * 4;
    float4 s[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) s[c] = *reinterpret_cast<const float4*>(sbase + c * Q35_DK);
    for (int t = 0; t < p.T; ++t) {
        const float4 kt = *reinterpret_cast<const float4*>(k + ((size_t)t * p.Hk + hk) * Q35_DK + lane * 4);
        const float4 qt = *reinterpret_cast<const float4*>(q + ((size_t)t * p.Hk + hk) * Q35_DK + lane * 4);
        const float decay = expf(g[(size_t)t * p.Hv + hv]);
        const float bt = beta[(size_t)t * p.Hv + hv];
        const float* vt = v + ((size_t)t * p.Hv + hv) * Q35_DK + col0;
        // Algebraic single-pass identity: (S_d + k dlt^T)^T q = S_d^T q + (q.k) dlt
        // Removes the serial dependency of the second warp reduction on dlt and S update.
        const float qk = tf_warp_sum(tf_dot4(qt, kt));
        float out[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            s[c].x *= decay; s[c].y *= decay; s[c].z *= decay; s[c].w *= decay;
            const float m_part = tf_dot4(s[c], kt);
            const float sq_part = tf_dot4(s[c], qt);
            const float m = tf_warp_sum(m_part);
            const float sq = tf_warp_sum(sq_part);
            const float dlt = (vt[c] - m) * bt;
            out[c] = sq + qk * dlt;
            s[c].x += kt.x * dlt; s[c].y += kt.y * dlt; s[c].z += kt.z * dlt; s[c].w += kt.w * dlt;
        }
        if (lane < 4) {
            const float ov = lane == 0 ? out[0] : lane == 1 ? out[1] : lane == 2 ? out[2] : out[3];
            y[((size_t)t * p.Hv + hv) * Q35_DK + col0 + lane] = ov;
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) *reinterpret_cast<float4*>(sbase + c * Q35_DK) = s[c];
}

// out f16 [t, h*128 + j] = y * rsqrt(mean(y^2) + eps) * w[j] * silu(z).  grid (T, Hv), block 32
extern "C" __global__ void q35_gdn_gated_norm(const float* __restrict__ y, const float* __restrict__ proj,
                                              const float* __restrict__ w, __half* __restrict__ out, GatedNormParams p)
{
    const int t = (int)blockIdx.x, h = (int)blockIdx.y, lane = (int)threadIdx.x;
    if (t >= p.T || h >= p.Hv) return;
    const float* yr = y + ((size_t)t * p.Hv + h) * Q35_DK;
    float s2 = 0.0f;
    for (int j = lane; j < Q35_DK; j += 32) s2 += yr[j] * yr[j];
    const float inv = rsqrtf(tf_warp_sum(s2) / (float)Q35_DK + p.eps);
    for (int j = lane; j < Q35_DK; j += 32) {
        const float z = proj[(size_t)t * p.P + p.z_off + h * Q35_DK + j];
        out[(size_t)t * p.Hv * Q35_DK + h * Q35_DK + j] = __float2half_rn(yr[j] * inv * w[j] * q35_silu(z));
    }
}

// Fused 1-token Gated DeltaNet decode step for one v-head: conv (ring history) + SiLU + L2 norm,
// decay / beta, recurrent state update in registers, gated RMSNorm -> out f32 [VD].
// 16 warps x 8 value columns; lane l holds rows [4l, 4l + 4) of each column (32 state registers).
// The current input is written to ring slot n_ctx % R, which no block of this step reads.
// grid (Hv), block 512
extern "C" __global__ void __launch_bounds__(512) q35_gdn_step(
    const Q35State* __restrict__ st, const float* __restrict__ proj, const float* __restrict__ conv_w,
    float* __restrict__ ring, const float* __restrict__ neg_a, const float* __restrict__ dt_bias,
    float* __restrict__ state, const float* __restrict__ gnorm_w, float* __restrict__ out, GdnStepParams p)
{
    __shared__ __align__(16) float sq[Q35_DK];
    __shared__ __align__(16) float sk[Q35_DK];
    __shared__ float sv[Q35_DK];
    __shared__ float sy[Q35_DK];
    __shared__ float red[32];
    __shared__ float s_gb[2];
    if (st->done) return;
    const int hv = (int)blockIdx.x, tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (hv >= p.Hv) return;
    const int rep = p.Hv / p.Hk, hk = hv / rep;
    const int KD = p.Hk * Q35_DK, VD = p.Hv * Q35_DK, km1 = p.conv_k - 1;
    const int pos = st->n_ctx;
    // Threads [0,128) q channels, [128,256) k channels, [256,384) v channels of this head.
    const int part = tid >> 7, i = tid & 127;
    float xv = 0.0f;
    if (part < 3) {
        const int c = part == 0 ? hk * Q35_DK + i : part == 1 ? KD + hk * Q35_DK + i : 2 * KD + hv * Q35_DK + i;
        float acc = 0.0f;
        for (int j = 0; j < km1; ++j) {
            const int ps = pos - km1 + j;
            if (ps >= 0) acc += conv_w[(size_t)c * p.conv_k + j] * ring[(size_t)c * p.R + ps % p.R];
        }
        const float cur = proj[c];
        acc += conv_w[(size_t)c * p.conv_k + km1] * cur;
        xv = q35_silu(acc);
        if (part == 2 || hv % rep == 0) ring[(size_t)c * p.R + pos % p.R] = cur;
    }
    // Squared norms of q (warps 0-3) and k (warps 4-7).
    const float ss = tf_warp_sum(xv * xv);
    if (lane == 0) red[warp] = ss;
    if (tid == 0) {
        const float b = proj[2 * KD + 2 * VD + hv];
        const float a = proj[2 * KD + 2 * VD + p.Hv + hv];
        s_gb[0] = expf(neg_a[hv] * q35_softplus(a + dt_bias[hv]));
        s_gb[1] = q35_sigmoid(b);
    }
    __syncthreads();
    if (part == 0) sq[i] = xv * rsqrtf(red[0] + red[1] + red[2] + red[3] + 1e-6f) * rsqrtf((float)Q35_DK);
    else if (part == 1) sk[i] = xv * rsqrtf(red[4] + red[5] + red[6] + red[7] + 1e-6f);
    else if (part == 2) sv[i] = xv;
    __syncthreads();
    const float decay = s_gb[0], bt = s_gb[1];
    const float4 kt = *reinterpret_cast<const float4*>(sk + lane * 4);
    const float4 qt = *reinterpret_cast<const float4*>(sq + lane * 4);
    const float qk = tf_warp_sum(tf_dot4(qt, kt));
    const int col0 = warp * 8;
    float* sbase = state + ((size_t)hv * Q35_DK + col0) * Q35_DK + lane * 4;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        float4 s = tf_ld_evict_last_f4(sbase + c * Q35_DK);
        s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;
        const float m_part = tf_dot4(s, kt);
        const float sq_part = tf_dot4(s, qt);
        const float m = tf_warp_sum(m_part);
        const float sq_val = tf_warp_sum(sq_part);
        const float dlt = (sv[col0 + c] - m) * bt;
        const float yo = sq_val + qk * dlt;
        s.x += kt.x * dlt; s.y += kt.y * dlt; s.z += kt.z * dlt; s.w += kt.w * dlt;
        *reinterpret_cast<float4*>(sbase + c * Q35_DK) = s;
        if (lane == 0) sy[col0 + c] = yo;
    }
    __syncthreads();
    // Gated RMSNorm over the head's 128 outputs (warps 0-3).
    float yv = tid < Q35_DK ? sy[tid] : 0.0f;
    const float s2 = tf_warp_sum(yv * yv);
    __syncthreads();
    if (lane == 0) red[warp] = s2;
    __syncthreads();
    if (tid < Q35_DK) {
        const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)Q35_DK + p.eps);
        const float z = proj[p.z_off + hv * Q35_DK + tid];
        out[hv * Q35_DK + tid] = yv * inv * gnorm_w[tid] * q35_silu(z);
    }
}

// =========================================================================
// 7. Gated full attention (Dh = 256)
// =========================================================================
// proj f32 [T, P] = [Q H*Dh | K KVH*Dh | V KVH*Dh | gate H*Dh]. Block per (t, head slot):
// slots [0, H) q heads, [H, H+KVH) k heads, [H+KVH, H+2*KVH) v heads; 256 threads.
// q/k RMSNorm (1 + w folded) + interleaved MRoPE on the first `rot` dims; K/V go to the cache.
// Prefill (use_state 0): pos3 int [3, T], cache row t, q f16 [T, H, Dh].
// Decode  (use_state 1): all axes st->rope_pos, cache row st->n_ctx, q f32 [H, Dh].
extern "C" __global__ void __launch_bounds__(256) q35_fa_prep(
    const float* __restrict__ proj, const float* __restrict__ qn_w, const float* __restrict__ kn_w,
    const int* __restrict__ pos3, const float* __restrict__ inv_freq, void* __restrict__ qout,
    __half* __restrict__ kcache, __half* __restrict__ vcache, const Q35State* __restrict__ st, FaPrepParams p)
{
    constexpr int DH = 256;
    __shared__ float red[32];
    __shared__ float xs[DH];
    if (p.use_state && st->done) return;
    const int t = (int)blockIdx.x, slot = (int)blockIdx.y, d = (int)threadIdx.x;
    if (t >= p.T || slot >= p.H + 2 * p.KVH) return;
    const int cache_t = p.use_state ? st->n_ctx : t;
    if (slot >= p.H + p.KVH) {
        const int kh = slot - p.H - p.KVH;
        vcache[((size_t)kh * p.max_ctx + cache_t) * DH + d] =
            __float2half_rn(proj[(size_t)t * p.P + p.H * DH + p.KVH * DH + kh * DH + d]);
        return;
    }
    const bool is_q = slot < p.H;
    const int col = is_q ? slot * DH : p.H * DH + (slot - p.H) * DH;
    float x = proj[(size_t)t * p.P + col + d];
    const float inv = rsqrtf(q35_block_sum(x * x, red) / (float)DH + p.eps);
    x = x * inv * (is_q ? qn_w[d] : kn_w[d]);
    xs[d] = x;
    __syncthreads();
    const int half_rot = p.rot / 2;
    if (d < p.rot) {
        const int j = d % half_rot;
        int axis = 0;
        if (j % 3 == 1 && j < 3 * p.sec_h) axis = 1;
        else if (j % 3 == 2 && j < 3 * p.sec_w) axis = 2;
        const float pos = p.use_state ? (float)st->rope_pos : (float)pos3[axis * p.T + t];
        const float ang = pos * inv_freq[j];
        const float other = d < half_rot ? -xs[d + half_rot] : xs[d - half_rot];
        x = x * cosf(ang) + other * sinf(ang);
    }
    if (is_q) {
        const size_t o = ((size_t)t * p.H + slot) * DH + d;
        if (p.use_state) static_cast<float*>(qout)[o] = x;
        else static_cast<__half*>(qout)[o] = __float2half_rn(x);
    } else {
        kcache[((size_t)(slot - p.H) * p.max_ctx + cache_t) * DH + d] = __float2half_rn(x);
    }
}

// Causal GQA FlashAttention-2 (prefill from position 0), Dh = 256, mma.sync m16n8k16.
// 4 warps share 16 query rows; warp w owns head dims [64w, 64w + 64): its QK^T partial over
// those dims is summed with the other warps' through shared memory, then each warp runs the
// (identical) online softmax and P.V for its 64 output dims. 16-key tiles, 24.8 KB smem.
// Output O * sigmoid(gate) as f16 [T, H*256].  grid (ceil(T/16), H), block 128
extern "C" __global__ void __launch_bounds__(128) q35_fa2_lm(
    const __half* __restrict__ Q, const __half* __restrict__ Kc, const __half* __restrict__ Vc,
    const float* __restrict__ proj, __half* __restrict__ Out, LmAttnParams p)
{
    constexpr int DH = 256, KB = 16, LDK = DH + 8, LDV = KB + 8;
    __shared__ __align__(16) unsigned short sK[KB * LDK];
    __shared__ __align__(16) unsigned short sVt[DH * LDV];
    __shared__ __align__(16) float sS[4 * 2 * 32 * 4];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gr = lane >> 2, c2 = (lane & 3) * 2;
    const int h = (int)blockIdx.y, q0 = (int)blockIdx.x * 16;
    if (q0 >= p.T) return;
    const int kvh = h / (p.H / p.KVH);
    const int dbase = warp * 64;
    const int ra = q0 + gr, rb = ra + 8;

    uint32_t qa[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int col = dbase + kk * 16 + hi * 8 + c2;
            float2 va = make_float2(0.f, 0.f), vb = make_float2(0.f, 0.f);
            if (ra < p.T) va = __half22float2(*reinterpret_cast<const __half2*>(Q + ((size_t)ra * p.H + h) * DH + col));
            if (rb < p.T) vb = __half22float2(*reinterpret_cast<const __half2*>(Q + ((size_t)rb * p.H + h) * DH + col));
            qa[kk][hi * 2 + 0] = q35_pack_h2(va.x * p.scale_log2, va.y * p.scale_log2);
            qa[kk][hi * 2 + 1] = q35_pack_h2(vb.x * p.scale_log2, vb.y * p.scale_log2);
        }
    }
    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) { o[j][0] = 0.f; o[j][1] = 0.f; o[j][2] = 0.f; o[j][3] = 0.f; }
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.0f, l_b = 0.0f;
    const int k_end = min(q0 + 16, p.T);
    const __half* kb = Kc + (size_t)kvh * p.max_ctx * DH;
    const __half* vb_ = Vc + (size_t)kvh * p.max_ctx * DH;

    for (int k0 = 0; k0 < k_end; k0 += KB) {
        __syncthreads();
        for (int idx = tid; idx < KB * (DH / 8); idx += 128) {
            const int key = idx >> 5, ch = idx & 31;
            const int gk = k0 + key;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = make_uint4(0u, 0u, 0u, 0u);
            if (gk < k_end) {
                kv = *reinterpret_cast<const uint4*>(kb + (size_t)gk * DH + ch * 8);
                vv = *reinterpret_cast<const uint4*>(vb_ + (size_t)gk * DH + ch * 8);
            }
            *reinterpret_cast<uint4*>(sK + key * LDK + ch * 8) = kv;
            const uint32_t wv[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                sVt[(ch * 8 + 2 * e) * LDV + key] = (unsigned short)(wv[e] & 0xFFFFu);
                sVt[(ch * 8 + 2 * e + 1) * LDV + key] = (unsigned short)(wv[e] >> 16);
            }
        }
        __syncthreads();
        float s[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            s[nt][0] = 0.f; s[nt][1] = 0.f; s[nt][2] = 0.f; s[nt][3] = 0.f;
            const unsigned short* krow = sK + (nt * 8 + gr) * LDK + dbase + c2;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                q35_mma(s[nt], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3],
                        *reinterpret_cast<const uint32_t*>(krow + kk * 16),
                        *reinterpret_cast<const uint32_t*>(krow + kk * 16 + 8));
            }
            *reinterpret_cast<float4*>(sS + ((warp * 2 + nt) * 32 + lane) * 4) = make_float4(s[nt][0], s[nt][1], s[nt][2], s[nt][3]);
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float4 part = *reinterpret_cast<const float4*>(sS + ((w * 2 + nt) * 32 + lane) * 4);
                acc.x += part.x; acc.y += part.y; acc.z += part.z; acc.w += part.w;
            }
            s[nt][0] = acc.x; s[nt][1] = acc.y; s[nt][2] = acc.z; s[nt][3] = acc.w;
        }
        float mx_a = -INFINITY, mx_b = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int key = k0 + nt * 8 + c2;
            if (key > ra || key >= k_end)         s[nt][0] = -INFINITY;
            if (key + 1 > ra || key + 1 >= k_end) s[nt][1] = -INFINITY;
            if (key > rb || key >= k_end)         s[nt][2] = -INFINITY;
            if (key + 1 > rb || key + 1 >= k_end) s[nt][3] = -INFINITY;
            mx_a = fmaxf(mx_a, fmaxf(s[nt][0], s[nt][1]));
            mx_b = fmaxf(mx_b, fmaxf(s[nt][2], s[nt][3]));
        }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        const float ref_a = (mn_a == -INFINITY) ? 0.0f : mn_a, ref_b = (mn_b == -INFINITY) ? 0.0f : mn_b;
        const float al_a = exp2f(m_a - ref_a), al_b = exp2f(m_b - ref_b);
        m_a = mn_a; m_b = mn_b;
        l_a *= al_a; l_b *= al_b;
#pragma unroll
        for (int j = 0; j < 8; ++j) { o[j][0] *= al_a; o[j][1] *= al_a; o[j][2] *= al_b; o[j][3] *= al_b; }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - ref_a); s[nt][1] = exp2f(s[nt][1] - ref_a);
            s[nt][2] = exp2f(s[nt][2] - ref_b); s[nt][3] = exp2f(s[nt][3] - ref_b);
            l_a += s[nt][0] + s[nt][1];
            l_b += s[nt][2] + s[nt][3];
        }
        const uint32_t a0 = q35_pack_h2(s[0][0], s[0][1]);
        const uint32_t a1 = q35_pack_h2(s[0][2], s[0][3]);
        const uint32_t a2 = q35_pack_h2(s[1][0], s[1][1]);
        const uint32_t a3 = q35_pack_h2(s[1][2], s[1][3]);
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const unsigned short* vrow = sVt + (dbase + dt * 8 + gr) * LDV + c2;
            q35_mma(o[dt], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(vrow),
                    *reinterpret_cast<const uint32_t*>(vrow + 8));
        }
    }
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 1);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 1);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    const float inv_a = 1.0f / fmaxf(l_a, 1e-30f), inv_b = 1.0f / fmaxf(l_b, 1e-30f);
    const int ld = p.H * DH;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        const int col = h * DH + dbase + dt * 8 + c2;
        if (ra < p.T) {
            const float* gt = proj + (size_t)ra * p.P + p.gate_off + col;
            *reinterpret_cast<uint32_t*>(Out + (size_t)ra * ld + col) =
                q35_pack_h2(o[dt][0] * inv_a * q35_sigmoid(gt[0]), o[dt][1] * inv_a * q35_sigmoid(gt[1]));
        }
        if (rb < p.T) {
            const float* gt = proj + (size_t)rb * p.P + p.gate_off + col;
            *reinterpret_cast<uint32_t*>(Out + (size_t)rb * ld + col) =
                q35_pack_h2(o[dt][2] * inv_b * q35_sigmoid(gt[0]), o[dt][3] * inv_b * q35_sigmoid(gt[1]));
        }
    }
}

// Decode attention for one token (keys 0 .. n_ctx): block per q head, 16 warps split the keys,
// lane owns 8 dims; partial (m, l, o) merged through shared memory. Output f32 * sigmoid(gate).
// grid (H), block 512
extern "C" __global__ void __launch_bounds__(512) q35_fa_decode(
    const float* __restrict__ qv, const __half* __restrict__ Kc, const __half* __restrict__ Vc,
    const float* __restrict__ proj, float* __restrict__ out, const Q35State* __restrict__ st, DecAttnParams p)
{
    constexpr int DH = 256, NW = 16;
    __shared__ float sm[NW], sl[NW];
    __shared__ __align__(16) float so[NW * DH];
    if (st->done) return;
    const int h = (int)blockIdx.x, tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_keys = st->n_ctx + 1;
    const int kvh = h / (p.H / p.KVH);
    float qr[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) qr[e] = qv[h * DH + lane * 8 + e] * p.scale;
    float m = -INFINITY, l = 0.0f, acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
    const size_t base = (size_t)kvh * p.max_ctx * DH + lane * 8;
    for (int j = warp; j < n_keys; j += NW) {
        const uint4 ku = *reinterpret_cast<const uint4*>(Kc + base + (size_t)j * DH);
        const float4 ka = tf_unpack_half4_u2(make_uint2(ku.x, ku.y)), kc = tf_unpack_half4_u2(make_uint2(ku.z, ku.w));
        const float part = qr[0] * ka.x + qr[1] * ka.y + qr[2] * ka.z + qr[3] * ka.w +
                           qr[4] * kc.x + qr[5] * kc.y + qr[6] * kc.z + qr[7] * kc.w;
        const float s = tf_warp_sum(part);
        const float m_new = fmaxf(m, s);
        const float alpha = expf(m - m_new);
        const float w = expf(s - m_new);
        l = l * alpha + w;
        const uint4 vu = *reinterpret_cast<const uint4*>(Vc + base + (size_t)j * DH);
        const float4 va = tf_unpack_half4_u2(make_uint2(vu.x, vu.y)), vc = tf_unpack_half4_u2(make_uint2(vu.z, vu.w));
        acc[0] = acc[0] * alpha + w * va.x; acc[1] = acc[1] * alpha + w * va.y;
        acc[2] = acc[2] * alpha + w * va.z; acc[3] = acc[3] * alpha + w * va.w;
        acc[4] = acc[4] * alpha + w * vc.x; acc[5] = acc[5] * alpha + w * vc.y;
        acc[6] = acc[6] * alpha + w * vc.z; acc[7] = acc[7] * alpha + w * vc.w;
        m = m_new;
    }
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    *reinterpret_cast<float4*>(so + warp * DH + lane * 8) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(so + warp * DH + lane * 8 + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    __syncthreads();
    if (tid < DH) {
        float mg = -INFINITY;
        for (int w = 0; w < NW; ++w) mg = fmaxf(mg, sm[w]);
        float lt = 0.0f, ot = 0.0f;
        for (int w = 0; w < NW; ++w) {
            if (sm[w] == -INFINITY) continue;
            const float f = expf(sm[w] - mg);
            lt += sl[w] * f;
            ot += so[w * DH + tid] * f;
        }
        const int c = h * DH + tid;
        out[c] = (ot / lt) * q35_sigmoid(proj[p.gate_off + c]);
    }
}

// =========================================================================
// 8. Decode GEMVs: FP16 / BF12 / zero-I2F Q8_g32, fused input RMSNorm + epilogues
// =========================================================================
// x (normalized when has_norm) is staged once in shared memory; 4 warps x 4 weight rows per block
// (EPI 2: 4 warps x 2 SwiGLU outputs = rows n, n+1 (gate) and N+n, N+n+1 (up)).
// EPI 0 STORE, 1 ADD, 2 SWIGLU, 3 LOGITS (store if write_logits) + per-block argmax partial.
// W0/W1: FP16 (W0 = weights) | BF12 (W0 = hi8 [N, K], W1 = lo4 [N, K/2]) | Q8 (W0 = int8 [N, K],
// W1 = FP16 scales [N, K/32]).
template <int FMT>
__device__ __forceinline__ float q35_dot8_reg(const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
                                              int row, int K, int k, float4 xa, float4 xb)
{
    const size_t e = (size_t)row * K + k;
    if (FMT == 0) {
        const uint4 u = tf_ld_cs_u4(W0 + e * 2);
        return tf_dot4(tf_unpack_half4_u2(make_uint2(u.x, u.y)), xa) + tf_dot4(tf_unpack_half4_u2(make_uint2(u.z, u.w)), xb);
    } else if (FMT == 1) {
        const uint2 hi = tf_ld_cs_u2(W0 + e);
        const uint32_t lo = tf_ld_cs_u32(W1 + (e >> 1));
        return tf_dot4(tf_bf12x4_fixed_to_float4(hi.x, lo & 0xFFFFu), xa) +
               tf_dot4(tf_bf12x4_fixed_to_float4(hi.y, lo >> 16), xb);
    } else {
        const uint2 u = tf_ld_cs_u2(W0 + e);
        const float sc = __half2float(*reinterpret_cast<const __half*>(W1 + ((size_t)row * (K >> 5) + (k >> 5)) * 2));
        return sc * (tf_dot4(tf_q8x4_to_float4(u.x), xa) + tf_dot4(tf_q8x4_to_float4(u.y), xb));
    }
}

__device__ __forceinline__ float q35_dot16_q8(const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
                                              int row, int K, int k, float4 x0, float4 x1, float4 x2, float4 x3)
{
    const size_t e = (size_t)row * K + k;
    const uint4 u = tf_ld_cs_u4(W0 + e);
    const float sc = __half2float(*reinterpret_cast<const __half*>(W1 + ((size_t)row * (K >> 5) + (k >> 5)) * 2));
    return sc * ((tf_dot4(tf_q8x4_to_float4(u.x), x0) + tf_dot4(tf_q8x4_to_float4(u.y), x1)) +
                 (tf_dot4(tf_q8x4_to_float4(u.z), x2) + tf_dot4(tf_q8x4_to_float4(u.w), x3)));
}

__device__ __forceinline__ float q35_escapes(const int32_t* __restrict__ ep, const uint16_t* __restrict__ ec,
                                             const __half* __restrict__ ev, int row, int lane, const float* xs)
{
    float acc = 0.0f;
    for (int e = ep[row] + lane; e < ep[row + 1]; e += 32) acc += __half2float(ev[e]) * xs[ec[e]];
    return acc;
}

// High-occupancy 4-row/block (1 row/warp, 1 pair/warp for GLU) GEMV for layer projections (N <= 4096)!
template <int FMT, int EPI>
__device__ __forceinline__ void q35_gemv4_impl(
    const Q35State* __restrict__ st, const float* __restrict__ x, const float* __restrict__ nw,
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1, const int32_t* __restrict__ ep,
    const uint16_t* __restrict__ ec, const __half* __restrict__ ev, float* __restrict__ y,
    Q35ArgPart* __restrict__ part, Q35GemvParams p)
{
    (void)part;
    __shared__ __align__(16) float xs[Q35_MAX_K];
    __shared__ float red[4];
    if (st->done) return;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, K = p.K;
    float sq = 0.0f;
    for (int k = tid * 4; k < K; k += 512) {
        const float4 v = *reinterpret_cast<const float4*>(x + k);
        *reinterpret_cast<float4*>(xs + k) = v;
        sq += tf_dot4(v, v);
    }
    if (p.has_norm) {
        sq = tf_warp_sum(sq);
        if (lane == 0) red[warp] = sq;
        __syncthreads();
        const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)K + p.eps);
        for (int k = tid * 4; k < K; k += 512) {
            const float4 v = *reinterpret_cast<const float4*>(xs + k);
            const float4 w = *reinterpret_cast<const float4*>(nw + k);
            *reinterpret_cast<float4*>(xs + k) = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
        }
    }
    __syncthreads();
    const int r = (int)blockIdx.x * 4 + warp;
    if (r >= p.N) return;
    float a0 = 0.f, b0 = 0.f;
    if (FMT == 2 || FMT == 3) {
        for (int k = lane * 16; k < K; k += 512) {
            const float4 x0 = *reinterpret_cast<const float4*>(xs + k);
            const float4 x1 = *reinterpret_cast<const float4*>(xs + k + 4);
            const float4 x2 = *reinterpret_cast<const float4*>(xs + k + 8);
            const float4 x3 = *reinterpret_cast<const float4*>(xs + k + 12);
            if (FMT == 2) {
                a0 += q35_dot16_q8(W0, W1, r, K, k, x0, x1, x2, x3);
                if (EPI == 2) b0 += q35_dot16_q8(W0, W1, p.N + r, K, k, x0, x1, x2, x3);
            } else {
                a0 += tf_dot16_q4_g32(W0, W1, r, K, k, x0, x1, x2, x3);
                if (EPI == 2) b0 += tf_dot16_q4_g32(W0, W1, p.N + r, K, k, x0, x1, x2, x3);
            }
        }
    } else {
        for (int k = lane * 8; k < K; k += 256) {
            const float4 xa = *reinterpret_cast<const float4*>(xs + k);
            const float4 xb = *reinterpret_cast<const float4*>(xs + k + 4);
            a0 += q35_dot8_reg<FMT>(W0, W1, r, K, k, xa, xb);
            if (EPI == 2) b0 += q35_dot8_reg<FMT>(W0, W1, p.N + r, K, k, xa, xb);
        }
        if (FMT == 1 && p.n_esc > 0) {
            a0 += q35_escapes(ep, ec, ev, r, lane, xs);
            if (EPI == 2) b0 += q35_escapes(ep, ec, ev, p.N + r, lane, xs);
        }
    }
    a0 = tf_warp_sum(a0);
    if (EPI == 2) b0 = tf_warp_sum(b0);
    if (lane == 0) {
        if (EPI == 0) y[r] = a0;
        else if (EPI == 1) y[r] += a0;
        else if (EPI == 2) y[r] = q35_silu(a0) * b0;
    }
}

// 16-row/block with register-hoisted xs + 16B uint4 Q8 (for huge 248K vocab LM head!)
template <int FMT, int EPI>
__device__ __forceinline__ void q35_gemv_impl(
    const Q35State* __restrict__ st, const float* __restrict__ x, const float* __restrict__ nw,
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1, const int32_t* __restrict__ ep,
    const uint16_t* __restrict__ ec, const __half* __restrict__ ev, float* __restrict__ y,
    Q35ArgPart* __restrict__ part, Q35GemvParams p)
{
    __shared__ __align__(16) float xs[Q35_MAX_K];
    __shared__ float red[4];
    __shared__ float s_best[4];
    __shared__ int s_idx[4];
    if (st->done) return;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, K = p.K;
    float sq = 0.0f;
    for (int k = tid * 4; k < K; k += 512) {
        const float4 v = *reinterpret_cast<const float4*>(x + k);
        *reinterpret_cast<float4*>(xs + k) = v;
        sq += tf_dot4(v, v);
    }
    if (p.has_norm) {
        sq = tf_warp_sum(sq);
        if (lane == 0) red[warp] = sq;
        __syncthreads();
        const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)K + p.eps);
        for (int k = tid * 4; k < K; k += 512) {
            const float4 v = *reinterpret_cast<const float4*>(xs + k);
            const float4 w = *reinterpret_cast<const float4*>(nw + k);
            *reinterpret_cast<float4*>(xs + k) = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
        }
    }
    __syncthreads();
    const bool glu = EPI == 2;
    const int out0 = ((int)blockIdx.x * 4 + warp) * (glu ? 2 : 4);
    const bool live = out0 < p.N;
    int row_a, row_b, row_c, row_d;
    if (glu) {
        const int o1 = min(out0 + 1, p.N - 1);
        row_a = out0; row_b = o1; row_c = p.N + out0; row_d = p.N + o1;
    } else {
        row_a = min(out0, p.N - 1); row_b = min(out0 + 1, p.N - 1); row_c = min(out0 + 2, p.N - 1); row_d = min(out0 + 3, p.N - 1);
    }
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    if (live) {
        if (FMT == 2 || FMT == 3) {
            for (int k = lane * 16; k < K; k += 512) {
                const float4 x0 = *reinterpret_cast<const float4*>(xs + k);
                const float4 x1 = *reinterpret_cast<const float4*>(xs + k + 4);
                const float4 x2 = *reinterpret_cast<const float4*>(xs + k + 8);
                const float4 x3 = *reinterpret_cast<const float4*>(xs + k + 12);
                if (FMT == 2) {
                    a0 += q35_dot16_q8(W0, W1, row_a, K, k, x0, x1, x2, x3);
                    a1 += q35_dot16_q8(W0, W1, row_b, K, k, x0, x1, x2, x3);
                    a2 += q35_dot16_q8(W0, W1, row_c, K, k, x0, x1, x2, x3);
                    a3 += q35_dot16_q8(W0, W1, row_d, K, k, x0, x1, x2, x3);
                } else {
#if __CUDA_ARCH__ >= 610
                    const TfXq16Q4 xq = tf_quant_x16_q4_dp2a(x0, x1, x2, x3);
                    a0 += tf_dot16_q4_g32_dp2a(W0, W1, row_a, K, k, xq);
                    a1 += tf_dot16_q4_g32_dp2a(W0, W1, row_b, K, k, xq);
                    a2 += tf_dot16_q4_g32_dp2a(W0, W1, row_c, K, k, xq);
                    a3 += tf_dot16_q4_g32_dp2a(W0, W1, row_d, K, k, xq);
#else
                    a0 += tf_dot16_q4_g32(W0, W1, row_a, K, k, x0, x1, x2, x3);
                    a1 += tf_dot16_q4_g32(W0, W1, row_b, K, k, x0, x1, x2, x3);
                    a2 += tf_dot16_q4_g32(W0, W1, row_c, K, k, x0, x1, x2, x3);
                    a3 += tf_dot16_q4_g32(W0, W1, row_d, K, k, x0, x1, x2, x3);
#endif
                }
            }
        } else {
            for (int k = lane * 8; k < K; k += 256) {
                const float4 xa = *reinterpret_cast<const float4*>(xs + k);
                const float4 xb = *reinterpret_cast<const float4*>(xs + k + 4);
                a0 += q35_dot8_reg<FMT>(W0, W1, row_a, K, k, xa, xb);
                a1 += q35_dot8_reg<FMT>(W0, W1, row_b, K, k, xa, xb);
                a2 += q35_dot8_reg<FMT>(W0, W1, row_c, K, k, xa, xb);
                a3 += q35_dot8_reg<FMT>(W0, W1, row_d, K, k, xa, xb);
            }
            if (FMT == 1 && p.n_esc > 0) {
                a0 += q35_escapes(ep, ec, ev, row_a, lane, xs);
                a1 += q35_escapes(ep, ec, ev, row_b, lane, xs);
                a2 += q35_escapes(ep, ec, ev, row_c, lane, xs);
                a3 += q35_escapes(ep, ec, ev, row_d, lane, xs);
            }
        }
    }
    a0 = tf_warp_sum(a0); a1 = tf_warp_sum(a1); a2 = tf_warp_sum(a2); a3 = tf_warp_sum(a3);
    if (EPI == 2) {
        if (live && lane < 2 && out0 + lane < p.N) y[out0 + lane] = lane == 0 ? q35_silu(a0) * a2 : q35_silu(a1) * a3;
        return;
    }
    const float va = lane == 0 ? a0 : lane == 1 ? a1 : lane == 2 ? a2 : a3;
    const int n = out0 + lane;
    const bool mine = live && lane < 4 && n < p.N;
    if (EPI == 0) { if (mine) y[n] = va; return; }
    if (EPI == 1) { if (mine) y[n] += va; return; }
    if (mine && p.write_logits) y[n] = va;
    float best = -INFINITY;
    int best_i = 0x7fffffff;
    if (live) {
        best = a0; best_i = out0;
        if (out0 + 1 < p.N && a1 > best) { best = a1; best_i = out0 + 1; }
        if (out0 + 2 < p.N && a2 > best) { best = a2; best_i = out0 + 2; }
        if (out0 + 3 < p.N && a3 > best) { best = a3; best_i = out0 + 3; }
    }
    if (lane == 0) { s_best[warp] = best; s_idx[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float b = s_best[0];
        int bi = s_idx[0];
        for (int w = 1; w < 4; ++w) {
            if (s_best[w] > b || (s_best[w] == b && s_idx[w] < bi)) { b = s_best[w]; bi = s_idx[w]; }
        }
        part[blockIdx.x].v = b;
        part[blockIdx.x].i = bi;
    }
}

#define Q35_GEMV_ARGS const Q35State* st, const float* x, const float* nw, const uint8_t* W0, const uint8_t* W1, \
                      const int32_t* ep, const uint16_t* ec, const __half* ev, float* y, Q35ArgPart* part, Q35GemvParams p
#define Q35_GEMV_PASS st, x, nw, W0, W1, ep, ec, ev, y, part, p
extern "C" __global__ void __launch_bounds__(128) q35_gemv_f16_st  (Q35_GEMV_ARGS) { q35_gemv_impl<0, 0>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv_f16_add (Q35_GEMV_ARGS) { q35_gemv_impl<0, 1>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv_f16_glu (Q35_GEMV_ARGS) { q35_gemv_impl<0, 2>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv_f16_lgt (Q35_GEMV_ARGS) { q35_gemv_impl<0, 3>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv_bf12_st (Q35_GEMV_ARGS) { q35_gemv_impl<1, 0>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv_bf12_add(Q35_GEMV_ARGS) { q35_gemv_impl<1, 1>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv_bf12_glu(Q35_GEMV_ARGS) { q35_gemv_impl<1, 2>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv_bf12_lgt(Q35_GEMV_ARGS) { q35_gemv_impl<1, 3>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv_q8_st   (Q35_GEMV_ARGS) { q35_gemv_impl<2, 0>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv_q8_add  (Q35_GEMV_ARGS) { q35_gemv_impl<2, 1>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv_q8_glu  (Q35_GEMV_ARGS) { q35_gemv_impl<2, 2>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv_q8_lgt  (Q35_GEMV_ARGS) { q35_gemv_impl<2, 3>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv_q4_st   (Q35_GEMV_ARGS) { q35_gemv_impl<3, 0>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv_q4_add  (Q35_GEMV_ARGS) { q35_gemv_impl<3, 1>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv_q4_glu  (Q35_GEMV_ARGS) { q35_gemv_impl<3, 2>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv_q4_lgt  (Q35_GEMV_ARGS) { q35_gemv_impl<3, 3>(Q35_GEMV_PASS); }

extern "C" __global__ void __launch_bounds__(128) q35_gemv4_f16_st  (Q35_GEMV_ARGS) { q35_gemv4_impl<0, 0>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv4_f16_add (Q35_GEMV_ARGS) { q35_gemv4_impl<0, 1>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv4_f16_glu (Q35_GEMV_ARGS) { q35_gemv4_impl<0, 2>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv4_bf12_st (Q35_GEMV_ARGS) { q35_gemv4_impl<1, 0>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv4_bf12_add(Q35_GEMV_ARGS) { q35_gemv4_impl<1, 1>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv4_bf12_glu(Q35_GEMV_ARGS) { q35_gemv4_impl<1, 2>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv4_q8_st   (Q35_GEMV_ARGS) { q35_gemv4_impl<2, 0>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv4_q8_add  (Q35_GEMV_ARGS) { q35_gemv4_impl<2, 1>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv4_q8_glu  (Q35_GEMV_ARGS) { q35_gemv4_impl<2, 2>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv4_q4_st   (Q35_GEMV_ARGS) { q35_gemv4_impl<3, 0>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv4_q4_add  (Q35_GEMV_ARGS) { q35_gemv4_impl<3, 1>(Q35_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) q35_gemv4_q4_glu  (Q35_GEMV_ARGS) { q35_gemv4_impl<3, 2>(Q35_GEMV_PASS); }

extern "C" __global__ void __launch_bounds__(256) q35_pack_q8_to_q4_g32(
    const int8_t* __restrict__ src_q8, const __half* __restrict__ src_s8,
    uint8_t* __restrict__ dst_q4, __half* __restrict__ dst_s4, int num_groups)
{
    tf_pack_q8_to_q4_g32_body(src_q8, src_s8, dst_q4, dst_s4, num_groups);
}

// Reduce argmax partials; append the token, advance positions, set done on EOS / limits.
// first = 1 after prefill (positions were set by the host), 0 after a decode step.
// grid 1, block 1024
extern "C" __global__ void __launch_bounds__(1024) q35_argmax_commit(
    const Q35ArgPart* __restrict__ part, Q35State* __restrict__ st, int* __restrict__ out_tokens, ArgFinParams p)
{
    __shared__ float sb[1024];
    __shared__ int si[1024];
    if (st->done) return;
    const int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    float b = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = tid; i < p.n_part; i += tpg) {
        const Q35ArgPart q = part[i];
        if (q.v > b || (q.v == b && q.i < bi)) { b = q.v; bi = q.i; }
    }
    sb[tid] = b;
    si[tid] = bi;
    __syncthreads();
    for (int s = tpg / 2; s > 0; s >>= 1) {
        if (tid < s && (sb[tid + s] > sb[tid] || (sb[tid + s] == sb[tid] && si[tid + s] < si[tid]))) {
            sb[tid] = sb[tid + s];
            si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid != 0) return;
    const int tok = si[0];
    if (!p.first) { st->n_ctx += 1; st->rope_pos += 1; }
    st->cur_tok = tok;
    if (st->n_gen < st->max_new) out_tokens[st->n_gen] = tok;
    st->n_gen += 1;
    bool eos = false;
    for (int e = 0; e < st->n_eos && e < Q35_MAX_EOS; ++e) eos = eos || (tok == st->eos[e]);
    if (eos || st->n_gen >= st->max_new || st->n_ctx + 1 >= st->max_ctx) st->done = 1;
}

// =========================================================================
// 9. BF12 2-plane packer (layout shared with tfcuda::Bf12Pool and q35_dot8<1>: hi8 = sign | exp4 |
//    mant3, lo4 = mant[3..6]; |w| >= 2 escapes to the FP16 CSR list built by Bf12Pool::build).
//    Launched by Bf12Pool::build: grid ceil(N*K/2 / 256), block 256.
// =========================================================================
__device__ __forceinline__ void q35_bf12_encode(uint16_t hbits, int row, int col, uint32_t* esc_cnt,
                                                Bf12RawEsc* esc_raw, int esc_cap, uint8_t& hi, uint8_t& lo)
{
    const uint32_t h32 = hbits, ex = (h32 >> 10) & 0x1Fu;
    const uint32_t hr = (h32 + 3u + ((h32 >> 3) & 1u)) & ~7u;  // round mantissa to 7 bits (ties to even)
    if (ex >= 16u || ((hr >> 10) & 0x1Fu) >= 16u) {
        const uint32_t slot = atomicAdd(esc_cnt, 1u);
        if ((int)slot < esc_cap) {
            Bf12RawEsc e;
            e.row = row; e.col = (uint16_t)col; e.val_bits = hbits;
            esc_raw[slot] = e;
        }
        hi = 0u; lo = 0u;
    } else {
        hi = (uint8_t)(((hr >> 8) & 0x80u) | ((hr >> 7) & 0x7Fu));
        lo = (uint8_t)((hr >> 3) & 0xFu);
    }
}

extern "C" __global__ void q35_pack_bf12(const uint16_t* __restrict__ src, uint8_t* __restrict__ W_hi8,
                                         uint8_t* __restrict__ W_lo4, uint32_t* __restrict__ esc_cnt,
                                         Bf12RawEsc* __restrict__ esc_raw, Bf12PackParams p)
{
    const uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int K2 = p.K >> 1;
    if (gid >= (uint64_t)p.N * (uint64_t)K2) return;
    const int row = (int)(gid / (uint64_t)K2), col0 = (int)(gid - (uint64_t)row * K2) << 1;
    uint8_t hi_a, lo_a, hi_b, lo_b;
    q35_bf12_encode(src[gid * 2], row, col0, esc_cnt, esc_raw, p.esc_cap, hi_a, lo_a);
    q35_bf12_encode(src[gid * 2 + 1], row, col0 + 1, esc_cnt, esc_raw, p.esc_cap, hi_b, lo_b);
    W_hi8[gid * 2] = hi_a;
    W_hi8[gid * 2 + 1] = hi_b;
    W_lo4[gid] = (uint8_t)(lo_a | (lo_b << 4));
}
