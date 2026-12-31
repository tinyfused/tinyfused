// SPDX-License-Identifier: MIT
// tinyfused bare-Metal qwen35_vlm kernels: Qwen3.5 hybrid OCR VLMs
// (ATH-MaaS/OvisOCR3, datalab-to/surya-ocr-2.5, openbmb/MiniCPM-OCR-1.0).
//
// Compiled together with tf_metal_common.metal (simdgroup GEMMs). The BF12 pack kernel lives in
// tf_transformer_dec.metal, built as a second library (its function-constant indices collide
// with tf_metal_common.metal); the matching 4-weight unpack is mirrored below.
//
//   Vision : patch cast, learned position grid (bilinear / nearest), two-pass
//            LayerNorm, axial 2-D RoPE, compact (<16 KB) simdgroup FlashAttention-2
//            for Dh = 64 / 72 over packed segments, GELU, row gathers, the 4-token
//            window attention of the MiniCPM layer-6 merger.
//   LM     : embedding/image-row gather, RMSNorm, Gated DeltaNet (causal conv +
//            SiLU + L2 norm + decay/beta prep, register-resident recurrent scan that
//            serves prefill and 1-token decode, gated RMSNorm), gated full attention
//            (q/k norm + interleaved MRoPE prep, causal GQA FlashAttention-2 Dh = 256
//            with fused sigmoid output gate, split-SG decode attention).
//   Decode : FP16 / BF12 / Q8_g32 GEMVs with fused input RMSNorm and STORE / ADD /
//            SwiGLU / logits+argmax epilogues, GPU-side argmax + EOS bookkeeping.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// -------------------------------------------------------------------------
// Shared decode state (must match Q35State in tf_qwen35_vlm_engine.mm)
// -------------------------------------------------------------------------
struct Q35State {
    int n_ctx;     // tokens already in the KV cache / recurrent state
    int rope_pos;  // rotary position of the next decoded token (all axes)
    int cur_tok;   // token fed to the next decode step
    int done;      // 1 once EOS / max_new / max_ctx is reached
    int n_gen;     // tokens written to out_tokens
    int max_new;
    int max_ctx;
    int n_eos;
    int eos[8];
};

// BF12 hi8 = sign | exp4 | mant[9:7], lo4 = mant[6:3] (layout of tf_dec_pack_bf12).
inline float4 q35_unpack_bf12_x4(uchar4 hi, ushort lo16) {
    ushort4 h = ushort4(hi);
    ushort4 nib = ushort4(lo16 & 0xFu, (lo16 >> 4) & 0xFu, (lo16 >> 8) & 0xFu, (lo16 >> 12) & 0xFu);
    ushort4 bits = ((h & 0x80u) << 8) | ((h & 0x7Fu) << 7) | (nib << 3);
    return float4(as_type<half4>(bits));
}

inline float q35_silu(float x) { return x / (1.0f + exp(-x)); }
inline float q35_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float q35_softplus(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }
inline float q35_gelu_tanh(float x) {
    const float k0 = 0.7978845608028654f;
    float u = k0 * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + precise::tanh(u));
}
inline float q35_gelu_erf(float x) {
    // erf via Abramowitz-Stegun 7.1.26 is too coarse; use the exact identity with erfc-free
    // rational approximation of max abs error 1.2e-7 (W. J. Cody).
    float z = fabs(x) * 0.7071067811865476f;
    float t = 1.0f / (1.0f + 0.5f * z);
    float y = t * exp(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f +
              t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f +
              t * (-0.82215223f + t * 0.17087277f)))))))));
    float erf_abs = 1.0f - y;
    float erf_v = x >= 0.0f ? erf_abs : -erf_abs;
    return 0.5f * x * (1.0f + erf_v);
}

// =========================================================================
// 1. Vision input prep
// =========================================================================
struct PatchCastParams { int N, K, Kpad; };

kernel void q35_patch_cast(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant PatchCastParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int k = int(gid.x), n = int(gid.y);
    if (n >= p.N || k >= p.Kpad) return;
    dst[(size_t)n * p.Kpad + k] = k < p.K ? half(src[(size_t)n * p.K + k]) : half(0.0h);
}

struct PosParams { int N, D, side; };

// Qwen3.5 ViT: bilinear (align_corners=True) resample of the learned side x side grid.
// rc[t] = (row, col, grid_h, grid_w) of token t in its image.
kernel void q35_vis_pos_bilinear(
    device float* x [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const int4* rc [[buffer(2)]],
    constant PosParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), t = int(gid.y);
    if (t >= p.N || d >= p.D) return;
    int4 q = rc[t];
    float side1 = float(p.side - 1);
    float sh = float(q.x) * side1 / float(max(q.z - 1, 1));
    float sw = float(q.y) * side1 / float(max(q.w - 1, 1));
    float fh = floor(sh), fw = floor(sw);
    int h0 = clamp(int(fh), 0, p.side - 1), h1 = clamp(int(fh) + 1, 0, p.side - 1);
    int w0 = clamp(int(fw), 0, p.side - 1), w1 = clamp(int(fw) + 1, 0, p.side - 1);
    float wh0 = max(1.0f - fabs(sh - fh), 0.0f), wh1 = max(1.0f - fabs(sh - fh - 1.0f), 0.0f);
    float ww0 = max(1.0f - fabs(sw - fw), 0.0f), ww1 = max(1.0f - fabs(sw - fw - 1.0f), 0.0f);
    float acc = pos[(size_t)(h0 * p.side + w0) * p.D + d] * (wh0 * ww0);
    acc += pos[(size_t)(h0 * p.side + w1) * p.D + d] * (wh0 * ww1);
    acc += pos[(size_t)(h1 * p.side + w0) * p.D + d] * (wh1 * ww0);
    acc += pos[(size_t)(h1 * p.side + w1) * p.D + d] * (wh1 * ww1);
    x[(size_t)t * p.D + d] += acc;
}

// MiniCPM SigLIP: nearest-bucket learned position (aux[t].x = precomputed table row).
kernel void q35_vis_pos_gather(
    device float* x [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const int4* aux [[buffer(2)]],
    constant PosParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), t = int(gid.y);
    if (t >= p.N || d >= p.D) return;
    x[(size_t)t * p.D + d] += pos[(size_t)aux[t].x * p.D + d];
}

// =========================================================================
// 2. Norms (two-pass, FP32 statistics)
// =========================================================================
struct LnParams { int M, D; float eps; int out_f16; };

inline float q35_tg_sum(float v, threadgroup float* scratch, uint tid, uint tpg) {
    v = simd_sum(v);
    if ((tid & 31u) == 0u) scratch[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    uint nsg = (tpg + 31u) >> 5;
    for (uint j = 0; j < nsg; ++j) tot += scratch[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tot;
}

// LayerNorm (with bias) over D; output f16 (GEMM input) or f32.
kernel void q35_layernorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device void* y [[buffer(3)]],
    constant LnParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M) return;
    threadgroup float scratch[32];
    device const float* xr = x + (size_t)row * p.D;
    float s = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) s += xr[i];
    float mean = q35_tg_sum(s, scratch, tid, tpg) / float(p.D);
    float s2 = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) { float d = xr[i] - mean; s2 += d * d; }
    float inv = rsqrt(q35_tg_sum(s2, scratch, tid, tpg) / float(p.D) + p.eps);
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = (xr[i] - mean) * inv * w[i] + b[i];
        if (p.out_f16) ((device half*)y)[(size_t)row * p.D + i] = half(v);
        else ((device float*)y)[(size_t)row * p.D + i] = v;
    }
}

// RMSNorm (weight already 1 + w) over D; output f16 (GEMM input) or f32.
kernel void q35_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device void* y [[buffer(2)]],
    constant LnParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M) return;
    threadgroup float scratch[32];
    device const float* xr = x + (size_t)row * p.D;
    float s2 = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) s2 += xr[i] * xr[i];
    float inv = rsqrt(q35_tg_sum(s2, scratch, tid, tpg) / float(p.D) + p.eps);
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = xr[i] * inv * w[i];
        if (p.out_f16) ((device half*)y)[(size_t)row * p.D + i] = half(v);
        else ((device float*)y)[(size_t)row * p.D + i] = v;
    }
}

// =========================================================================
// 3. Vision attention helpers
// =========================================================================
struct VisRopeParams { int N, H, Dh; };

// Qwen3.5 ViT axial 2-D RoPE on f32 qkv [N, 3D] -> f16 qkv [N, 3D].
// Head dims [0, Dh/4) rotate with row*inv[j], [Dh/4, Dh/2) with col*inv[j], mirrored
// into the upper half (rotate_half layout). inv[j] = theta^(-2j / (Dh/2)).
kernel void q35_vis_rope_qkv(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    device const int4* rc [[buffer(2)]],
    device const float* inv_freq [[buffer(3)]],
    constant VisRopeParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), t = int(gid.y);
    int D = p.H * p.Dh;
    if (t >= p.N || c >= 3 * D) return;
    size_t base = (size_t)t * 3 * D;
    float v = src[base + c];
    if (c < 2 * D) {
        int d = (c % D) % p.Dh;
        int head0 = c - d;
        int half_dim = p.Dh / 2;
        int quarter = p.Dh / 4;
        int j = d % half_dim;
        int4 q = rc[t];
        float ang = (j < quarter ? float(q.x) : float(q.y)) * inv_freq[j % quarter];
        float cs = cos(ang), sn = sin(ang);
        float other = d < half_dim ? -src[base + head0 + d + half_dim] : src[base + head0 + d - half_dim];
        v = v * cs + other * sn;
    }
    dst[base + c] = half(v);
}

struct VisAttnParams { int H, Dh, stride, n_seg; float scale_log2; };

// Compact simdgroup FlashAttention-2 over packed non-causal segments (cu_seqlens).
// QKV f16 [N, 3D] (q | k | v), Out f16 [N, D]. 4 SGs x 8 query rows, 32-key K/V tiles.
// Threadgroup memory: Dh=64 -> 14.3 KB, Dh=72 -> 15.4 KB (< 16 KB, 2 TGs/core).
template <int DH>
kernel void q35_fa2_vis(
    device const half* QKV [[buffer(0)]],
    device half* Out [[buffer(1)]],
    device const int* cu [[buffer(2)]],
    constant VisAttnParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int NT = DH / 8;
    constexpr int KS = DH + 8;
    constexpr int V4 = DH / 4;
    int seg = int(tgid.z), h = int(tgid.y);
    if (seg >= p.n_seg) return;
    int s0 = cu[seg], S = cu[seg + 1] - s0;
    int q0 = int(tgid.x) * 32;
    if (q0 >= S) return;
    int D = p.H * DH;
    int h_off = h * DH;

    threadgroup half sK[32 * KS];
    threadgroup half sV[32 * KS];
    threadgroup float sS[4 * 8 * 32];
    threadgroup float sDiag[4 * 64];
    sDiag[tid] = 0.0f;
    sDiag[tid + 128] = 0.0f;

    for (int idx = int(tid); idx < 32 * V4; idx += 128) {
        int r = idx / V4, c4 = (idx % V4) * 4;
        int gq = q0 + r;
        half4 qv = half4(0.0h);
        if (gq < S) qv = half4(float4(*(device const half4*)(QKV + (size_t)(s0 + gq) * p.stride + h_off + c4)) * p.scale_log2);
        *(threadgroup half4*)(sK + r * KS + c4) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 q_reg[NT];
    int sg_q = int(sgid) * 8;
    for (int kk = 0; kk < NT; ++kk) simdgroup_load(q_reg[kk], sK + sg_q * KS + kk * 8, KS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* myS = sS + sgid * 256;
    threadgroup half* myP = (threadgroup half*)myS;
    threadgroup float* myDiag = sDiag + sgid * 64;
    simdgroup_float8x8 o_acc[NT];
    for (int j = 0; j < NT; ++j) o_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_i[8], l_i[8];
    for (int r = 0; r < 8; ++r) { m_i[r] = -INFINITY; l_i[r] = 0.0f; }

    for (int k0 = 0; k0 < S; k0 += 32) {
        for (int idx = int(tid); idx < 32 * V4; idx += 128) {
            int r = idx / V4, c4 = (idx % V4) * 4;
            int gk = k0 + r;
            half4 kv = half4(0.0h), vv = half4(0.0h);
            if (gk < S) {
                size_t off = (size_t)(s0 + gk) * p.stride + h_off + c4;
                kv = *(device const half4*)(QKV + off + D);
                vv = *(device const half4*)(QKV + off + 2 * D);
            }
            *(threadgroup half4*)(sK + r * KS + c4) = kv;
            *(threadgroup half4*)(sV + r * KS + c4) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc[4];
        for (int n = 0; n < 4; ++n) s_acc[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int kk = 0; kk < NT; ++kk) {
            for (int n = 0; n < 4; ++n) {
                simdgroup_half8x8 kb;
                simdgroup_load(kb, sK + (n * 8) * KS + kk * 8, KS, 0, true);
                simdgroup_multiply_accumulate(s_acc[n], q_reg[kk], kb, s_acc[n]);
            }
        }
        for (int n = 0; n < 4; ++n) simdgroup_store(s_acc[n], myS + n * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool valid_k = (k0 + int(lane)) < S;
        bool any_rescale = false;
        float alpha_r[8];
        for (int r = 0; r < 8; ++r) {
            float val = valid_k ? myS[r * 32 + lane] : -INFINITY;
            float m_new = max(m_i[r], simd_max(val));
            float alpha = (m_i[r] == -INFINITY) ? 0.0f : fast::exp2(m_i[r] - m_new);
            any_rescale |= (alpha != 1.0f);
            float prob = valid_k ? fast::exp2(val - m_new) : 0.0f;
            l_i[r] = l_i[r] * alpha + simd_sum(prob);
            m_i[r] = m_new;
            alpha_r[r] = alpha;
            myP[r * 32 + lane] = half(prob);
        }
        // SIMD groups differ in whether they rescale, so only the products depend on it, not the barrier.
        if (lane == 0) for (int r = 0; r < 8; ++r) myDiag[r * 9] = alpha_r[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (any_rescale) {
            simdgroup_float8x8 dm;
            simdgroup_load(dm, myDiag, 8);
            for (int j = 0; j < NT; ++j) simdgroup_multiply(o_acc[j], dm, o_acc[j]);
        }
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 pr;
            simdgroup_load(pr, myP + kk * 8, 32);
            for (int j = 0; j < NT; ++j) {
                simdgroup_half8x8 vb;
                simdgroup_load(vb, sV + (kk * 8) * KS + j * 8, KS);
                simdgroup_multiply_accumulate(o_acc[j], pr, vb, o_acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0) for (int r = 0; r < 8; ++r) myDiag[r * 9] = 1.0f / max(l_i[r], 1e-30f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv_d;
    simdgroup_load(inv_d, myDiag, 8);
    for (int j = 0; j < NT; ++j) simdgroup_multiply(o_acc[j], inv_d, o_acc[j]);
    for (int j0 = 0; j0 < NT; j0 += 4) {
        int nj = min(4, NT - j0);
        for (int j = 0; j < nj; ++j) simdgroup_store(o_acc[j0 + j], myS + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int cols = nj * 8;
        for (int r = 0; r < 8; ++r) {
            int q_row = q0 + sg_q + r;
            if (q_row < S && int(lane) < cols)
                Out[(size_t)(s0 + q_row) * D + h_off + j0 * 8 + lane] = half(myS[r * 32 + lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("q35_fa2_vis_d64")]] kernel void q35_fa2_vis<64>(device const half*, device half*, device const int*, constant VisAttnParams&, uint3, uint, uint, uint);
template [[host_name("q35_fa2_vis_d72")]] kernel void q35_fa2_vis<72>(device const half*, device half*, device const int*, constant VisAttnParams&, uint3, uint, uint, uint);

// MiniCPM layer-6 window merger: attention inside each 2x2 window (4 consecutive rows).
struct WinAttnParams { int n_win, H, Dh; float scale; };

kernel void q35_window_attn4(
    device const half* QKV [[buffer(0)]],
    device half* Out [[buffer(1)]],
    constant WinAttnParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int win = int(tgid.x), h = int(tgid.y);
    if (win >= p.n_win) return;
    int D = p.H * p.Dh;
    int stride = 3 * D;
    size_t base = (size_t)win * 4 * stride + (size_t)h * p.Dh;
    for (int qi = 0; qi < 4; ++qi) {
        float sc[4];
        for (int kj = 0; kj < 4; ++kj) {
            float part = 0.0f;
            for (int d = int(lane); d < p.Dh; d += 32)
                part += float(QKV[base + qi * stride + d]) * float(QKV[base + kj * stride + D + d]);
            sc[kj] = simd_sum(part) * p.scale;
        }
        float m = max(max(sc[0], sc[1]), max(sc[2], sc[3]));
        float e[4], tot = 0.0f;
        for (int kj = 0; kj < 4; ++kj) { e[kj] = exp(sc[kj] - m); tot += e[kj]; }
        for (int d = int(lane); d < p.Dh; d += 32) {
            float acc = 0.0f;
            for (int kj = 0; kj < 4; ++kj) acc += e[kj] * float(QKV[base + kj * stride + 2 * D + d]);
            Out[((size_t)win * 4 + qi) * D + (size_t)h * p.Dh + d] = half(acc / tot);
        }
    }
}

// =========================================================================
// 4. Elementwise / gathers
// =========================================================================
struct ActParams { uint n; int kind; };  // kind 0 = GELU tanh, 1 = GELU erf

kernel void q35_act_f16(
    device half* x [[buffer(0)]],
    constant ActParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    float v = float(x[gid]);
    x[gid] = half(p.kind == 0 ? q35_gelu_tanh(v) : q35_gelu_erf(v));
}

struct GatherParams { int N, D; };

// SwiGLU over a fused [gate | up] row: src f32 [T, 2I] -> dst f16 [T, I] (GEMM input).
kernel void q35_swiglu_rows(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant GatherParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int j = int(gid.x), t = int(gid.y);
    if (t >= p.N || j >= p.D) return;
    size_t b = (size_t)t * 2 * p.D + j;
    dst[(size_t)t * p.D + j] = half(q35_silu(src[b]) * src[b + p.D]);
}

kernel void q35_gather_rows(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const int* perm [[buffer(2)]],
    constant GatherParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), r = int(gid.y);
    if (r >= p.N || d >= p.D) return;
    dst[(size_t)r * p.D + d] = src[(size_t)perm[r] * p.D + d];
}

// Mean of 4 consecutive rows: src [N4 * 4, D] -> dst [N4, D].
kernel void q35_mean4(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant GatherParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), r = int(gid.y);
    if (r >= p.N || d >= p.D) return;
    size_t b = (size_t)r * 4 * p.D + d;
    dst[(size_t)r * p.D + d] = (src[b] + src[b + p.D] + src[b + 2 * p.D] + src[b + 3 * p.D]) * 0.25f;
}

// =========================================================================
// 5. LM embedding
// =========================================================================
struct EmbedParams { int T, D; };

kernel void q35_embed_rows(
    device const int* ids [[buffer(0)]],
    device const int* img_row [[buffer(1)]],
    device const half* embed [[buffer(2)]],
    device const float* img [[buffer(3)]],
    device float* h [[buffer(4)]],
    constant EmbedParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), t = int(gid.y);
    if (t >= p.T || d >= p.D) return;
    int r = img_row[t];
    h[(size_t)t * p.D + d] = r >= 0 ? img[(size_t)r * p.D + d] : float(embed[(size_t)ids[t] * p.D + d]);
}

kernel void q35_embed_state(
    device const Q35State* st [[buffer(0)]],
    device const half* embed [[buffer(1)]],
    device float* h [[buffer(2)]],
    constant EmbedParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (st->done || int(gid) >= p.D) return;
    h[gid] = float(embed[(size_t)st->cur_tok * p.D + gid]);
}

// =========================================================================
// 6. Gated DeltaNet
// =========================================================================
struct GdnPrepParams {
    int T, P;          // tokens, row stride of proj (= 2*KD + 2*VD + 2*Hv)
    int Hk, Hv, dk, dv;
    int conv_k;        // 4
    int use_state;     // decode: skip when st->done
};

// proj f32 [T, P] = [q KD | k KD | v VD | z VD | b Hv | a Hv]. One threadgroup per (t, k-head);
// thread i handles q/k channel i of the head (dk == threads) and the matching v channels.
// conv_hist f32 [C, conv_k-1] holds the previous inputs (oldest first).
kernel void q35_gdn_prep(
    device const float* proj [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device const float* conv_hist [[buffer(2)]],
    device const float* neg_a [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* qo [[buffer(5)]],
    device float* ko [[buffer(6)]],
    device float* vo [[buffer(7)]],
    device float* go [[buffer(8)]],
    device float* bo [[buffer(9)]],
    device const Q35State* st [[buffer(10)]],
    constant GdnPrepParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tpg2 [[threads_per_threadgroup]])
{
    uint tid = tid2.x, tpg = tpg2.x;
    if (p.use_state && st->done) return;
    int t = int(tgid.x), hk = int(tgid.y);
    if (t >= p.T || hk >= p.Hk) return;
    threadgroup float scratch[32];
    int KD = p.Hk * p.dk, VD = p.Hv * p.dv;
    int KM1 = p.conv_k - 1;
    auto conv = [&](int c) -> float {
        float acc = 0.0f;
        for (int j = 0; j < p.conv_k; ++j) {
            int ts = t - KM1 + j;
            float xv = ts >= 0 ? proj[(size_t)ts * p.P + c] : conv_hist[(size_t)c * KM1 + (KM1 + ts)];
            acc += conv_w[(size_t)c * p.conv_k + j] * xv;
        }
        return q35_silu(acc);
    };
    int i = int(tid);
    float qv = 0.0f, kv = 0.0f;
    if (i < p.dk) {
        qv = conv(hk * p.dk + i);
        kv = conv(KD + hk * p.dk + i);
    }
    float qss = q35_tg_sum(qv * qv, scratch, tid, tpg);
    float kss = q35_tg_sum(kv * kv, scratch, tid, tpg);
    if (i < p.dk) {
        qo[((size_t)t * p.Hk + hk) * p.dk + i] = qv * rsqrt(qss + 1e-6f) * rsqrt(float(p.dk));
        ko[((size_t)t * p.Hk + hk) * p.dk + i] = kv * rsqrt(kss + 1e-6f);
    }
    int rep = p.Hv / p.Hk;
    for (int r = 0; r < rep; ++r) {
        int hv = hk * rep + r;
        for (int j = i; j < p.dv; j += int(tpg)) vo[((size_t)t * p.Hv + hv) * p.dv + j] = conv(2 * KD + hv * p.dv + j);
        if (i == 0) {
            float b = proj[(size_t)t * p.P + 2 * KD + 2 * VD + hv];
            float a = proj[(size_t)t * p.P + 2 * KD + 2 * VD + p.Hv + hv];
            go[(size_t)t * p.Hv + hv] = neg_a[hv] * q35_softplus(a + dt_bias[hv]);
            bo[(size_t)t * p.Hv + hv] = q35_sigmoid(b);
        }
    }
}

struct ConvHistParams { int T, P, C, km1, use_state; };

// After prep: conv_hist <- last (conv_k - 1) inputs of [old history | T new rows].
kernel void q35_gdn_conv_hist(
    device const float* proj [[buffer(0)]],
    device float* conv_hist [[buffer(1)]],
    device const Q35State* st [[buffer(2)]],
    constant ConvHistParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (p.use_state && st->done) return;
    int c = int(gid);
    if (c >= p.C) return;
    float hist[8];
    for (int j = 0; j < p.km1; ++j) hist[j] = conv_hist[(size_t)c * p.km1 + j];
    for (int j = 0; j < p.km1; ++j) {
        int ts = p.T - p.km1 + j;  // index into the concatenated [old | new] sequence (offset km1)
        conv_hist[(size_t)c * p.km1 + j] = ts >= 0 ? proj[(size_t)ts * p.P + c] : hist[p.km1 + ts];
    }
}

struct GdnScanParams { int T, Hk, Hv, use_state; };

// Register-resident gated delta rule. state f32 [Hv][dv=128 cols][dk=128 rows] (column-major
// per head). One simdgroup owns CPS value columns; lane l holds rows [4l, 4l+4) of each column.
// Per token: S *= exp(g); m = S^T k; d = (v - m) * beta; S += k d^T; y = S^T q.
// Serves prefill (T tokens, sequential in-kernel) and decode (T = 1) with identical math.
constant constexpr int kGdnCps = 4;
constant constexpr int kGdnSgs = 4;

kernel void q35_gdn_scan(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* g [[buffer(3)]],
    device const float* beta [[buffer(4)]],
    device float* state [[buffer(5)]],
    device float* y [[buffer(6)]],
    device const Q35State* st [[buffer(7)]],
    constant GdnScanParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (p.use_state && st->done) return;
    int hv = int(tgid.x);
    int col0 = (int(tgid.y) * kGdnSgs + int(sgid)) * kGdnCps;
    if (hv >= p.Hv || col0 >= 128) return;
    int hk = hv / (p.Hv / p.Hk);
    device float* sbase = state + ((size_t)hv * 128 + col0) * 128 + lane * 4;
    float4 s[kGdnCps];
    for (int c = 0; c < kGdnCps; ++c) s[c] = *(device const float4*)(sbase + c * 128);
    for (int t = 0; t < p.T; ++t) {
        float4 kt = *(device const float4*)(k + ((size_t)t * p.Hk + hk) * 128 + lane * 4);
        float4 qt = *(device const float4*)(q + ((size_t)t * p.Hk + hk) * 128 + lane * 4);
        float decay = exp(g[(size_t)t * p.Hv + hv]);
        float bt = beta[(size_t)t * p.Hv + hv];
        device const float* vt = v + ((size_t)t * p.Hv + hv) * 128 + col0;
        // Single-pass identity: (S_d + k dlt^T)^T q = S_d^T q + (q.k) dlt.
        float qk = simd_sum(dot(qt, kt));
        float out[kGdnCps];
        for (int c = 0; c < kGdnCps; ++c) {
            s[c] *= decay;
            float m_part = dot(s[c], kt);
            float sq_part = dot(s[c], qt);
            float m = simd_sum(m_part);
            float sq = simd_sum(sq_part);
            float dlt = (vt[c] - m) * bt;
            out[c] = sq + qk * dlt;
            s[c] += kt * dlt;
        }
        if (lane < uint(kGdnCps)) y[((size_t)t * p.Hv + hv) * 128 + col0 + lane] = out[lane];
    }
    for (int c = 0; c < kGdnCps; ++c) *(device float4*)(sbase + c * 128) = s[c];
}

struct GatedNormParams { int T, Hv, dv, P, z_off, out_f16, use_state; float eps; };

// out[t, h*dv + j] = y * rsqrt(mean(y^2) + eps) * w[j] * silu(z); one simdgroup per (t, h).
kernel void q35_gdn_gated_norm(
    device const float* y [[buffer(0)]],
    device const float* proj [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device void* out [[buffer(3)]],
    device const Q35State* st [[buffer(4)]],
    constant GatedNormParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (p.use_state && st->done) return;
    int t = int(tgid.x), h = int(tgid.y);
    if (t >= p.T || h >= p.Hv) return;
    device const float* yr = y + ((size_t)t * p.Hv + h) * p.dv;
    float s2 = 0.0f;
    for (int j = int(lane); j < p.dv; j += 32) s2 += yr[j] * yr[j];
    float inv = rsqrt(simd_sum(s2) / float(p.dv) + p.eps);
    for (int j = int(lane); j < p.dv; j += 32) {
        float z = proj[(size_t)t * p.P + p.z_off + h * p.dv + j];
        float v = yr[j] * inv * w[j] * q35_silu(z);
        size_t o = (size_t)t * p.Hv * p.dv + h * p.dv + j;
        if (p.out_f16) ((device half*)out)[o] = half(v);
        else ((device float*)out)[o] = v;
    }
}

// =========================================================================
// 7. Gated full attention
// =========================================================================
struct FaPrepParams {
    int T, P, H, KVH, Dh, rot;     // rot = rotary dims (64)
    int sec_h, sec_w;              // interleaved MRoPE: j%3==1 && j<3*sec_h -> H axis, j%3==2 && j<3*sec_w -> W
    int max_ctx, cache_off, use_state, q_f16;
    float eps;
};

// proj f32 [T, P] = [Q H*Dh | K KVH*Dh | V KVH*Dh | gate H*Dh]. Threadgroup per (t, head slot):
// slots [0, H) = q heads, [H, H+KVH) = k heads, [H+KVH, H+2*KVH) = v heads. Dh threads.
// pos3 int [3, T] (T/H/W axis positions); with use_state all axes use st->rope_pos.
kernel void q35_fa_prep(
    device const float* proj [[buffer(0)]],
    device const float* qn_w [[buffer(1)]],
    device const float* kn_w [[buffer(2)]],
    device const int* pos3 [[buffer(3)]],
    device const float* inv_freq [[buffer(4)]],
    device void* qout [[buffer(5)]],
    device half* kcache [[buffer(6)]],
    device half* vcache [[buffer(7)]],
    device const Q35State* st [[buffer(8)]],
    constant FaPrepParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tpg2 [[threads_per_threadgroup]])
{
    uint tid = tid2.x, tpg = tpg2.x;
    if (p.use_state && st->done) return;
    int t = int(tgid.x), slot = int(tgid.y);
    if (t >= p.T || slot >= p.H + 2 * p.KVH) return;
    threadgroup float scratch[32];
    threadgroup float xs[512];
    int d = int(tid);
    int cache_t = p.use_state ? st->n_ctx : p.cache_off + t;
    if (slot >= p.H + p.KVH) {
        int kh = slot - p.H - p.KVH;
        if (d < p.Dh)
            vcache[((size_t)kh * p.max_ctx + cache_t) * p.Dh + d] =
                half(proj[(size_t)t * p.P + p.H * p.Dh + p.KVH * p.Dh + kh * p.Dh + d]);
        return;
    }
    bool is_q = slot < p.H;
    int col = is_q ? slot * p.Dh : p.H * p.Dh + (slot - p.H) * p.Dh;
    float x = d < p.Dh ? proj[(size_t)t * p.P + col + d] : 0.0f;
    float inv = rsqrt(q35_tg_sum(x * x, scratch, tid, tpg) / float(p.Dh) + p.eps);
    if (d < p.Dh) x = x * inv * (is_q ? qn_w[d] : kn_w[d]);
    xs[d] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int half_rot = p.rot / 2;
    if (d < p.rot) {
        int j = d % half_rot;
        int axis = 0;
        if (j % 3 == 1 && j < 3 * p.sec_h) axis = 1;
        else if (j % 3 == 2 && j < 3 * p.sec_w) axis = 2;
        float pos = p.use_state ? float(st->rope_pos) : float(pos3[axis * p.T + t]);
        float ang = pos * inv_freq[j];
        float cs = cos(ang), sn = sin(ang);
        float other = d < half_rot ? -xs[d + half_rot] : xs[d - half_rot];
        x = x * cs + other * sn;
    }
    if (d >= p.Dh) return;
    if (is_q) {
        size_t o = ((size_t)t * p.H + slot) * p.Dh + d;
        if (p.q_f16) ((device half*)qout)[o] = half(x);
        else ((device float*)qout)[o] = x;
    } else {
        kcache[((size_t)(slot - p.H) * p.max_ctx + cache_t) * p.Dh + d] = half(x);
    }
}

struct LmAttnParams {
    int T, H, KVH, max_ctx, cache_off, P, gate_off;
    float scale_log2;
};

// Causal GQA FlashAttention-2, Dh = 256: 2 SGs x 8 query rows, Q staged once in threadgroup
// memory, 16-key K/V tiles (27 KB). Output O * sigmoid(gate) as f16 [T, H*256].
kernel void q35_fa2_lm(
    device const half* Q [[buffer(0)]],
    device const half* Kc [[buffer(1)]],
    device const half* Vc [[buffer(2)]],
    device const float* proj [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant LmAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int DH = 256, NT = 32, KS = DH + 8, KB = 16, QR = 16;
    int h = int(tgid.y), q0 = int(tgid.x) * QR;
    if (q0 >= p.T) return;
    int kvh = h / (p.H / p.KVH);
    threadgroup half sQ[QR * KS];
    threadgroup half sK[KB * KS];
    threadgroup half sV[KB * KS];
    threadgroup float sS[2 * 8 * KB];
    threadgroup float sDiag[2 * 64];
    sDiag[tid] = 0.0f;
    sDiag[tid + 64] = 0.0f;
    for (int idx = int(tid); idx < QR * DH / 4; idx += 64) {
        int r = idx / (DH / 4), c4 = (idx % (DH / 4)) * 4;
        half4 qv = half4(0.0h);
        if (q0 + r < p.T) qv = half4(float4(*(device const half4*)(Q + ((size_t)(q0 + r) * p.H + h) * DH + c4)) * p.scale_log2);
        *(threadgroup half4*)(sQ + r * KS + c4) = qv;
    }
    threadgroup float* myS = sS + sgid * (8 * KB);
    threadgroup half* myP = (threadgroup half*)myS;
    threadgroup float* myDiag = sDiag + sgid * 64;
    threadgroup half* myQ = sQ + int(sgid) * 8 * KS;
    simdgroup_float8x8 o_acc[NT];
    for (int j = 0; j < NT; ++j) o_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_i[8], l_i[8];
    for (int r = 0; r < 8; ++r) { m_i[r] = -INFINITY; l_i[r] = 0.0f; }

    int row_base = p.cache_off + q0 + int(sgid) * 8;  // absolute position of this SG's row 0
    int k_end = min(p.cache_off + q0 + QR, p.cache_off + p.T);
    size_t kv_base = (size_t)kvh * p.max_ctx * DH;
    for (int k0 = 0; k0 < k_end; k0 += KB) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = int(tid); idx < KB * DH / 4; idx += 64) {
            int r = idx / (DH / 4), c4 = (idx % (DH / 4)) * 4;
            int gk = k0 + r;
            half4 kv = half4(0.0h), vv = half4(0.0h);
            if (gk < k_end) {
                kv = *(device const half4*)(Kc + kv_base + (size_t)gk * DH + c4);
                vv = *(device const half4*)(Vc + kv_base + (size_t)gk * DH + c4);
            }
            *(threadgroup half4*)(sK + r * KS + c4) = kv;
            *(threadgroup half4*)(sV + r * KS + c4) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s_acc[2];
        s_acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        s_acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int kk = 0; kk < NT; ++kk) {
            simdgroup_half8x8 qa;
            simdgroup_load(qa, myQ + kk * 8, KS);
            for (int n = 0; n < 2; ++n) {
                simdgroup_half8x8 kb;
                simdgroup_load(kb, sK + (n * 8) * KS + kk * 8, KS, 0, true);
                simdgroup_multiply_accumulate(s_acc[n], qa, kb, s_acc[n]);
            }
        }
        simdgroup_store(s_acc[0], myS, KB);
        simdgroup_store(s_acc[1], myS + 8, KB);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool any_rescale = false;
        float alpha_r[8];
        int kc = k0 + int(lane);
        for (int r = 0; r < 8; ++r) {
            bool ok = lane < uint(KB) && kc < k_end && kc <= row_base + r;
            float val = ok ? myS[r * KB + lane] : -INFINITY;
            float m_new = max(m_i[r], simd_max(val));
            float alpha = (m_i[r] == -INFINITY) ? (m_new == -INFINITY ? 1.0f : 0.0f) : fast::exp2(m_i[r] - m_new);
            any_rescale |= (alpha != 1.0f);
            float prob = ok ? fast::exp2(val - m_new) : 0.0f;
            l_i[r] = l_i[r] * alpha + simd_sum(prob);
            m_i[r] = m_new;
            alpha_r[r] = alpha;
            // Row r of myP covers scores of rows up to r / 2. simd_max has already read them in every lane.
            if (lane < uint(KB)) myP[r * KB + lane] = half(prob);
        }
        // SIMD groups differ in whether they rescale, so only the products depend on it, not the barrier.
        if (lane == 0) for (int r = 0; r < 8; ++r) myDiag[r * 9] = alpha_r[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (any_rescale) {
            simdgroup_float8x8 dm;
            simdgroup_load(dm, myDiag, 8);
            for (int j = 0; j < NT; ++j) simdgroup_multiply(o_acc[j], dm, o_acc[j]);
        }
        for (int kk = 0; kk < 2; ++kk) {
            simdgroup_half8x8 pr;
            simdgroup_load(pr, myP + kk * 8, KB);
            for (int j = 0; j < NT; ++j) {
                simdgroup_half8x8 vb;
                simdgroup_load(vb, sV + (kk * 8) * KS + j * 8, KS);
                simdgroup_multiply_accumulate(o_acc[j], pr, vb, o_acc[j]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) for (int r = 0; r < 8; ++r) myDiag[r * 9] = 1.0f / max(l_i[r], 1e-30f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv_d;
    simdgroup_load(inv_d, myDiag, 8);
    // Reuse this SG's Q rows (8 x 264 halfs) as an 8 x 32 f32 staging tile per 4 output tiles.
    threadgroup float* stage = (threadgroup float*)myQ;
    for (int j0 = 0; j0 < NT; j0 += 4) {
        for (int j = 0; j < 4; ++j) {
            simdgroup_float8x8 o;
            simdgroup_multiply(o, inv_d, o_acc[j0 + j]);
            simdgroup_store(o, stage + j * 8, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            int t = q0 + int(sgid) * 8 + r;
            if (t < p.T) {
                int c = h * DH + j0 * 8 + int(lane);
                float gt = proj[(size_t)t * p.P + p.gate_off + c];
                Out[(size_t)t * p.H * DH + c] = half(stage[r * 32 + lane] * q35_sigmoid(gt));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct DecAttnParams { int H, KVH, max_ctx, P, gate_off; float scale; };

// Decode attention for one token: TG per q head, 16 SGs split the cached keys; lane owns 8 dims.
kernel void q35_fa_decode(
    device const float* qv [[buffer(0)]],
    device const half* Kc [[buffer(1)]],
    device const half* Vc [[buffer(2)]],
    device const float* proj [[buffer(3)]],
    device float* out [[buffer(4)]],
    device const Q35State* st [[buffer(5)]],
    constant DecAttnParams& p [[buffer(6)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int DH = 256, NSG = 16;
    if (st->done) return;
    threadgroup float sm[NSG], sl[NSG];
    threadgroup float so[NSG * DH];
    int n_keys = st->n_ctx + 1;
    int kvh = int(h) / (p.H / p.KVH);
    float qr[8];
    for (int e = 0; e < 8; ++e) qr[e] = qv[h * DH + lane * 8 + e] * p.scale;
    float m = -INFINITY, l = 0.0f, acc[8];
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
    size_t base = (size_t)kvh * p.max_ctx * DH + lane * 8;
    for (int j = int(sgid); j < n_keys; j += NSG) {
        device const half* kr = Kc + base + (size_t)j * DH;
        half4 k0 = *(device const half4*)kr, k1 = *(device const half4*)(kr + 4);
        float part = qr[0] * float(k0.x) + qr[1] * float(k0.y) + qr[2] * float(k0.z) + qr[3] * float(k0.w) +
                     qr[4] * float(k1.x) + qr[5] * float(k1.y) + qr[6] * float(k1.z) + qr[7] * float(k1.w);
        float s = simd_sum(part);
        float m_new = max(m, s);
        float alpha = exp(m - m_new);
        float w = exp(s - m_new);
        l = l * alpha + w;
        device const half* vr = Vc + base + (size_t)j * DH;
        half4 va = *(device const half4*)vr, vb = *(device const half4*)(vr + 4);
        acc[0] = acc[0] * alpha + w * float(va.x); acc[1] = acc[1] * alpha + w * float(va.y);
        acc[2] = acc[2] * alpha + w * float(va.z); acc[3] = acc[3] * alpha + w * float(va.w);
        acc[4] = acc[4] * alpha + w * float(vb.x); acc[5] = acc[5] * alpha + w * float(vb.y);
        acc[6] = acc[6] * alpha + w * float(vb.z); acc[7] = acc[7] * alpha + w * float(vb.w);
        m = m_new;
    }
    if (lane == 0) { sm[sgid] = m; sl[sgid] = l; }
    for (int e = 0; e < 8; ++e) so[sgid * DH + lane * 8 + e] = acc[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(DH)) {
        float mg = -INFINITY;
        for (int s = 0; s < NSG; ++s) mg = max(mg, sm[s]);
        float lt = 0.0f, ot = 0.0f;
        for (int s = 0; s < NSG; ++s) {
            if (sm[s] == -INFINITY) continue;
            float f = exp(sm[s] - mg);
            lt += sl[s] * f;
            ot += so[s * DH + tid] * f;
        }
        int c = int(h) * DH + int(tid);
        out[c] = (ot / lt) * q35_sigmoid(proj[p.gate_off + c]);
    }
}

// =========================================================================
// 8. Decode GEMVs: FP16 / BF12 / Q8_g32, fused input RMSNorm + epilogues
// =========================================================================
// One simdgroup computes 4 weight rows at once (4 independent loads in flight per lane, X loaded
// once per K step and shared). 4 simdgroups per threadgroup.
// epi: 0 STORE y[n] = v, 1 ADD y[n] += v, 2 SWIGLU y[n] = silu(row n) * row (n + N) (2 outputs per
//      simdgroup), 3 LOGITS (store if write_logits) + per-threadgroup argmax partial (16 rows).
// tg0: threadgroup offset, so one GEMV can be issued as several dispatches (60 Hz UI split).
struct Q35GemvParams {
    int N, K, epi, has_norm, write_logits, n_esc;
    float eps;
    int tg0;
};

struct Q35ArgPart { float v; int i; };

constant constexpr int kGemvRows = 4;
constant constexpr int kGemvSgs = 4;

template <int FMT>
inline float q35_w8_dot(
    int n, int K, int k, float4 xa, float4 xb,
    device const half* Wf, device const uchar* Whi, device const uchar* Wlo,
    device const char* Wq, device const half* Ws)
{
    if (FMT == 0) {
        device const half* w = Wf + (size_t)n * K + k;
        return dot(float4(*(device const half4*)w), xa) + dot(float4(*(device const half4*)(w + 4)), xb);
    } else if (FMT == 1) {
        uint2 hv = *(device const uint2*)(Whi + (size_t)n * K + k);
        uint lv = *(device const uint*)(Wlo + (size_t)n * (K / 2) + k / 2);
        return dot(q35_unpack_bf12_x4(as_type<uchar4>(hv.x), ushort(lv & 0xFFFFu)), xa) +
               dot(q35_unpack_bf12_x4(as_type<uchar4>(hv.y), ushort(lv >> 16)), xb);
    } else {
        device const char* qp = Wq + (size_t)n * K + k;
        float sc = float(Ws[(size_t)n * (K / 32) + k / 32]);
        char4 qa = *(device const char4*)qp, qb = *(device const char4*)(qp + 4);
        return (dot(float4(qa), xa) + dot(float4(qb), xb)) * sc;
    }
}

template <int FMT>
kernel void q35_gemv(
    device const float* X [[buffer(0)]],
    device const float* nw [[buffer(1)]],
    device const half* Wf [[buffer(2)]],
    device const uchar* Whi [[buffer(3)]],
    device const uchar* Wlo [[buffer(4)]],
    device const int* esc_ptr [[buffer(5)]],
    device const ushort* esc_col [[buffer(6)]],
    device const half* esc_val [[buffer(7)]],
    device const char* Wq [[buffer(8)]],
    device const half* Ws [[buffer(9)]],
    device float* Y [[buffer(10)]],
    device Q35ArgPart* part [[buffer(11)]],
    device const Q35State* st [[buffer(12)]],
    constant Q35GemvParams& p [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    threadgroup float s_best[kGemvSgs];
    threadgroup int s_idx[kGemvSgs];
    const int tg = int(tgid) + p.tg0;
    const bool swiglu = p.epi == 2;
    const int W_rows = swiglu ? 2 * p.N : p.N;
    int rows[kGemvRows];
    int out0;
    if (swiglu) {
        out0 = (tg * kGemvSgs + int(sgid)) * 2;
        rows[0] = out0; rows[1] = out0 + 1; rows[2] = out0 + p.N; rows[3] = out0 + 1 + p.N;
        if (out0 + 1 >= p.N) { rows[1] = rows[0]; rows[3] = rows[2]; }
    } else {
        out0 = (tg * kGemvSgs + int(sgid)) * kGemvRows;
        for (int r = 0; r < kGemvRows; ++r) rows[r] = min(out0 + r, W_rows - 1);
    }
    bool live = out0 < p.N;
    float acc[kGemvRows] = {0.0f, 0.0f, 0.0f, 0.0f};
    float inv = 1.0f;
    if (live) {
        if (p.has_norm) {
            float s2 = 0.0f;
            for (int k = int(lane) * 4; k < p.K; k += 128) { float4 xv = *(device const float4*)(X + k); s2 += dot(xv, xv); }
            inv = rsqrt(simd_sum(s2) / float(p.K) + p.eps);
        }
        for (int k = int(lane) * 8; k < p.K; k += 256) {
            float4 xa = *(device const float4*)(X + k), xb = *(device const float4*)(X + k + 4);
            if (p.has_norm) { xa *= *(device const float4*)(nw + k); xb *= *(device const float4*)(nw + k + 4); }
            for (int r = 0; r < kGemvRows; ++r) acc[r] += q35_w8_dot<FMT>(rows[r], p.K, k, xa, xb, Wf, Whi, Wlo, Wq, Ws);
        }
        if (FMT == 1 && p.n_esc != 0) {
            // CSR escapes (|w| >= 2, zero in the planes): lane r adds row r's exact FP16 outliers.
            for (int r = 0; r < kGemvRows; ++r) {
                if (int(lane) != r) continue;
                float e = 0.0f;
                for (int i = esc_ptr[rows[r]], ie = esc_ptr[rows[r] + 1]; i < ie; ++i) {
                    int col = int(esc_col[i]);
                    e += float(esc_val[i]) * X[col] * (p.has_norm ? nw[col] : 1.0f);
                }
                acc[r] += e;
            }
        }
    }
    for (int r = 0; r < kGemvRows; ++r) acc[r] = simd_sum(acc[r]) * inv;
    float best = -INFINITY;
    int best_i = 0;
    if (live && lane == 0) {
        if (swiglu) {
            Y[out0] = q35_silu(acc[0]) * acc[2];
            if (out0 + 1 < p.N) Y[out0 + 1] = q35_silu(acc[1]) * acc[3];
        } else {
            for (int r = 0; r < kGemvRows; ++r) {
                int n = out0 + r;
                if (n >= p.N) break;
                if (p.epi == 0) Y[n] = acc[r];
                else if (p.epi == 1) Y[n] += acc[r];
                else {
                    if (p.write_logits) Y[n] = acc[r];
                    if (acc[r] > best) { best = acc[r]; best_i = n; }
                }
            }
        }
    }
    if (p.epi == 3) {
        if (lane == 0) { s_best[sgid] = best; s_idx[sgid] = best_i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0 && lane == 0) {
            float b = s_best[0];
            int bi = s_idx[0];
            for (int s2 = 1; s2 < kGemvSgs; ++s2) if (s_best[s2] > b) { b = s_best[s2]; bi = s_idx[s2]; }
            part[tg] = Q35ArgPart{b, bi};
        }
    }
}

template [[host_name("q35_gemv_f16")]] kernel void q35_gemv<0>(device const float*, device const float*, device const half*, device const uchar*, device const uchar*, device const int*, device const ushort*, device const half*, device const char*, device const half*, device float*, device Q35ArgPart*, device const Q35State*, constant Q35GemvParams&, uint, uint, uint);
template [[host_name("q35_gemv_bf12")]] kernel void q35_gemv<1>(device const float*, device const float*, device const half*, device const uchar*, device const uchar*, device const int*, device const ushort*, device const half*, device const char*, device const half*, device float*, device Q35ArgPart*, device const Q35State*, constant Q35GemvParams&, uint, uint, uint);
template [[host_name("q35_gemv_q8")]] kernel void q35_gemv<2>(device const float*, device const float*, device const half*, device const uchar*, device const uchar*, device const int*, device const ushort*, device const half*, device const char*, device const half*, device float*, device Q35ArgPart*, device const Q35State*, constant Q35GemvParams&, uint, uint, uint);

struct ArgFinParams { int n_part, first; };

// Reduce argmax partials; append token, advance positions, set done on EOS / limits.
// first = 1 after prefill (positions were set by the host), 0 after a decode step.
kernel void q35_argmax_commit(
    device const Q35ArgPart* part [[buffer(0)]],
    device Q35State* st [[buffer(1)]],
    device int* out_tokens [[buffer(2)]],
    constant ArgFinParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (st->done) return;
    threadgroup float sb[1024];
    threadgroup int si[1024];
    float b = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = int(tid); i < p.n_part; i += int(tpg)) {
        Q35ArgPart q = part[i];
        if (q.v > b || (q.v == b && q.i < bi)) { b = q.v; bi = q.i; }
    }
    sb[tid] = b; si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (sb[tid + s] > sb[tid] || (sb[tid + s] == sb[tid] && si[tid + s] < si[tid])) { sb[tid] = sb[tid + s]; si[tid] = si[tid + s]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid != 0) return;
    int tok = si[0];
    if (!p.first) { st->n_ctx += 1; st->rope_pos += 1; }
    st->cur_tok = tok;
    if (st->n_gen < st->max_new) out_tokens[st->n_gen] = tok;
    st->n_gen += 1;
    bool eos = false;
    for (int e = 0; e < st->n_eos; ++e) eos = eos || (tok == st->eos[e]);
    if (eos || st->n_gen >= st->max_new || st->n_ctx + 1 >= st->max_ctx) st->done = 1;
}
