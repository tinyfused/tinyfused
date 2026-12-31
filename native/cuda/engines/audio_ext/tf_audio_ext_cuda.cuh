// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Extended Audio Kernels (tf_audio_ext_cuda.cuh)
// Covers Package 13:
//   - ECAPA-TDNN: TDNN Conv1d + Res2Net hierarchical blocks + SE-1D + Attentive Statistics Pooling (ASP)
//   - AST: Audio Spectrogram Transformer (2D patch stem + CLS/DIST dual tokens + ViT encoder + AudioSet head)
//   - MusicGen: Multi-codebook causal Transformer with text cross-attention & zero-sync GPU decode

#include "tf_cnn_core.cuh"

// General 1D Conv (dilated/grouped) on NTC [B, T, C_in] -> [B, T, C_out] + optional ReLU
extern "C" __global__ void aud_conv1d_f32(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ out,
    int B, int T, int C_in, int C_out, int K, int pad, int dil, int act)
{
    int co = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int bt = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (co >= C_out || bt >= B * T) return;
    int bn = bt / T, t = bt - bn * T;
    float acc = b ? b[co] : 0.0f;
    const float* wr = w + (size_t)co * C_in * K;
    for (int k = 0; k < K; ++k) {
        int ti = t - pad + k * dil;
        if (ti < 0 || ti >= T) continue;
        const float* xr = x + ((size_t)bn * T + ti) * C_in;
        for (int ci = 0; ci < C_in; ++ci) acc = fmaf(xr[ci], wr[(size_t)ci * K + k], acc);
    }
    out[(size_t)bt * C_out + co] = cnn_act(acc, act);
}

// ECAPA-TDNN Attentive Statistics Pooling:
// h [B, T, C], alpha [B, T, C] (raw attention logits over T) -> out [B, 2*C] (weighted mean || weighted std)
extern "C" __global__ void aud_asp_pool_f32(
    const float* __restrict__ h,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    int B, int T, int C)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int bn = (int)blockIdx.y;
    if (c >= C || bn >= B) return;
    const float* hb = h + (size_t)bn * T * C + c;
    const float* ab = alpha + (size_t)bn * T * C + c;

    float amax = -INFINITY;
    for (int t = 0; t < T; ++t) amax = fmaxf(amax, ab[(size_t)t * C]);
    float wsum = 0.0f;
    for (int t = 0; t < T; ++t) wsum += expf(ab[(size_t)t * C] - amax);
    float inv_w = 1.0f / fmaxf(wsum, 1e-20f);

    float mean = 0.0f, sq = 0.0f;
    for (int t = 0; t < T; ++t) {
        float w = expf(ab[(size_t)t * C] - amax) * inv_w;
        float v = hb[(size_t)t * C];
        mean = fmaf(w, v, mean);
        sq = fmaf(w, v * v, sq);
    }
    float std_v = sqrtf(fmaxf(sq - mean * mean, 1e-12f));
    out[(size_t)bn * (2 * C) + c] = mean;
    out[(size_t)bn * (2 * C) + C + c] = std_v;
}

// Channel-slice copy for Res2Net & MFA concat: copy C_sub channels from src[M, C_src]@off_src -> dst[M, C_dst]@off_dst
extern "C" __global__ void aud_copy_slice_f32(
    const float* __restrict__ src, float* __restrict__ dst,
    int M, int C_src, int off_src, int C_dst, int off_dst, int C_sub, int add_to_dst)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int m = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= C_sub || m >= M) return;
    float v = src[(size_t)m * C_src + off_src + c];
    size_t di = (size_t)m * C_dst + off_dst + c;
    dst[di] = add_to_dst ? (dst[di] + v) : v;
}

// The filter bank of ASTFeatureExtractor (Kaldi's: frames of 25 ms every 10 ms at 16 kHz, without their mean, with
// pre-emphasis and a Hann window, power spectrum of 512 points, log of the bands), normalised as the extractor does it.
// A block takes one frame. Frames past the end of a clip are zeros before the normalisation.
struct AudBankParams { int pitch, bands, frames, width; float mean, divisor; };

__device__ __forceinline__ float2 aud_turned(float2 v, float half_turns) {  // v * exp(-i * pi * half_turns)
    float s, c;
    sincospif(half_turns, &s, &c);
    return make_float2(v.x * c + v.y * s, v.y * c - v.x * s);
}

__device__ __forceinline__ void aud_fft4(float2& a, float2& b, float2& c, float2& d) {
    const float2 s0 = make_float2(a.x + c.x, a.y + c.y), d0 = make_float2(a.x - c.x, a.y - c.y);
    const float2 s1 = make_float2(b.x + d.x, b.y + d.y), d1 = make_float2(b.y - d.y, d.x - b.x);
    a = make_float2(s0.x + s1.x, s0.y + s1.y);
    b = make_float2(d0.x + d1.x, d0.y + d1.y);
    c = make_float2(s0.x - s1.x, s0.y - s1.y);
    d = make_float2(d0.x - d1.x, d0.y - d1.y);
}

__device__ __forceinline__ void aud_fft8(float2 (&v)[8]) {
    constexpr float h = 0.70710678118654752f;
    float2 a[4], b[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] = make_float2(v[i].x + v[i + 4].x, v[i].y + v[i + 4].y);
        b[i] = make_float2(v[i].x - v[i + 4].x, v[i].y - v[i + 4].y);
    }
    b[1] = make_float2(h * (b[1].x + b[1].y), h * (b[1].y - b[1].x));
    b[2] = make_float2(b[2].y, -b[2].x);
    b[3] = make_float2(h * (b[3].y - b[3].x), -h * (b[3].x + b[3].y));
    aud_fft4(a[0], a[1], a[2], a[3]);
    aud_fft4(b[0], b[1], b[2], b[3]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) { v[2 * i] = a[i]; v[2 * i + 1] = b[i]; }
}

// Grid: (frames, B, 1), Block: (64, 1, 1)
extern "C" __global__ void aud_bank_f32(
    const float* __restrict__ waves,   // [B, pitch]
    const int* __restrict__ counts,    // [B] frames of each clip
    const float* __restrict__ window,  // [400]
    const int* __restrict__ first,     // [bands] first bin of a band
    const float* __restrict__ weights, // [bands, width]
    float* __restrict__ out,           // [B, frames, bands]
    int* __restrict__ odd,             // gets 1 if a value is not finite
    AudBankParams p)
{
    constexpr int SIZE = 400, HOP = 160;
    const int tid = (int)threadIdx.x, t = (int)blockIdx.x, b = (int)blockIdx.y;
    float* to = out + ((size_t)b * p.frames + t) * p.bands;
    if (t >= counts[b]) {
        const float v = (0.0f - p.mean) / p.divisor;
        for (int f = tid; f < p.bands; f += 64) to[f] = v;
        return;
    }
    const float* x = waves + (size_t)b * p.pitch + t * HOP;
    __shared__ float2 z[512];
    float raw[8], sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int n = tid + 64 * j;
        raw[j] = n < SIZE ? x[n] : 0.0f;
        sum += raw[j];
    }
    sum = tf_warp_sum(sum);
    if ((tid & 31) == 0) z[tid >> 5].x = sum;
    __syncthreads();
    const float mean = (z[0].x + z[1].x) / (float)SIZE;
    __syncthreads();
    float2 v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int n = tid + 64 * j;
        v[j] = make_float2(0.0f, 0.0f);
        if (n < SIZE) {
            const float before = n > 0 ? x[n - 1] : raw[0];
            v[j].x = ((raw[j] - mean) - 0.97f * (before - mean)) * window[n];
        }
    }
    aud_fft8(v);
    #pragma unroll
    for (int r = 0; r < 8; ++r) z[tid * 8 + r] = v[r];
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = aud_turned(z[tid + 64 * r], (float)((tid & 7) * r) * (1.0f / 32.0f));
    aud_fft8(v);
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 8; ++r) z[(tid >> 3) * 64 + (tid & 7) + 8 * r] = v[r];
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = aud_turned(z[tid + 64 * r], (float)(tid * r) * (1.0f / 256.0f));
    aud_fft8(v);
    __syncthreads();
    float* power = reinterpret_cast<float*>(z);
    #pragma unroll
    for (int r = 0; r < 4; ++r) power[tid + 64 * r] = v[r].x * v[r].x + v[r].y * v[r].y;
    if (tid == 0) power[256] = v[4].x * v[4].x + v[4].y * v[4].y;
    __syncthreads();
    for (int f = tid; f < p.bands; f += 64) {
        float e = 0.0f;
        for (int k = 0; k < p.width; ++k) e += weights[f * p.width + k] * power[first[f] + k];
        const float l = (logf(e < 1.1920928955078125e-07f ? 1.1920928955078125e-07f : e) - p.mean) / p.divisor;
        if (!isfinite(l)) atomicExch(odd, 1);
        to[f] = l;
    }
}

// A caller rounds the extractor's values to the type of its model. A clip counts as the extractor's only if every value
// rounds to the caller's: `other` gets the number of this call for a clip with another value.
// Grid: ((B * L + 2047) / 2048, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void aud_input_compare(const void* __restrict__ x, const float* __restrict__ full, int* __restrict__ other,
                                             int B, int L, int call, int is_f16) {
    const int64_t total = (int64_t)B * L;
    const int64_t first = ((int64_t)blockIdx.x * 256 + threadIdx.x) * 8, end = min(first + 8, total);
    for (int64_t i = first; i < end; ++i) {
        const bool same = is_f16
            ? __half_as_ushort(__float2half_rn(full[i])) == reinterpret_cast<const uint16_t*>(x)[i]
            : __float_as_uint(full[i]) == reinterpret_cast<const uint32_t*>(x)[i];
        if (!same) atomicExch(&other[i / L], call);
    }
}

// The extractor's FP32 values for the clips that passed, the caller's FP16 values for the others. Grid and block as above.
extern "C" __global__ void aud_input_widen(const __half* __restrict__ x, const float* __restrict__ full, const int* __restrict__ other,
                                           float* __restrict__ to, int B, int L, int call) {
    const int64_t total = (int64_t)B * L;
    const int64_t first = ((int64_t)blockIdx.x * 256 + threadIdx.x) * 8, end = min(first + 8, total);
    for (int64_t i = first; i < end; ++i) to[i] = other[i / L] != call ? full[i] : __half2float(x[i]);
}

// AST: Fused C_in=1 2D im2col supporting FP16/FP32 input and optional [B, W, H] -> [B, H, W] transpose.
// For 16x16 patches with transpose_tf=1, each block stages a 16x16 patch via coalesced kh-contiguous loads.
extern "C" __global__ void aud_ast_im2col_tf(
    const void* __restrict__ src,
    __half* __restrict__ col,
    int B, int H, int W, int Ho, int Wo, int Kh, int Kw, int sh, int sw,
    int in_is_f16, int transpose_tf)
{
    int K = Kh * Kw;
    int k = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= K) return;
    int kh = k / Kw, kw = k - kh * Kw;
    int Np = Ho * Wo;
    int Mp = B * Np;
    const __half* src16 = reinterpret_cast<const __half*>(src);
    const float* src32 = reinterpret_cast<const float*>(src);
    for (int mp = (int)(blockIdx.y * blockDim.y + threadIdx.y); mp < Mp; mp += (int)(gridDim.y * blockDim.y)) {
        int b = mp / Np;
        int p = mp - b * Np;
        int ho = p / Wo;
        int wo = p - ho * Wo;
        int hi = ho * sh + kh;
        int wi = wo * sw + kw;
        size_t s_idx = transpose_tf
            ? (((size_t)b * W + wi) * H + hi)
            : (((size_t)b * H + hi) * W + wi);
        __half v = in_is_f16 ? src16[s_idx] : __float2half(src32[s_idx]);
        col[(size_t)mp * K + k] = v;
    }
}

// Fast coalesced 16x16 AST im2col for transposed HF [B, W_time, H_freq] input:
// 1 block (256 threads) per patch: loads 16x16 with contiguous kh (stride-1 in src!) into SMEM, writes coalesced [kh, kw] to col.
extern "C" __global__ void aud_ast_im2col_16x16_tf(
    const void* __restrict__ src,
    __half* __restrict__ col,
    int B, int H, int W, int Ho, int Wo, int sh, int sw, int in_is_f16)
{
    int tid = (int)threadIdx.x; // 0..255
    int Np = Ho * Wo, Mp = B * Np;
    __shared__ __half tile[16][17]; // [kw][kh], padded to avoid bank conflicts on transpose
    const __half* src16 = reinterpret_cast<const __half*>(src);
    const float* src32 = reinterpret_cast<const float*>(src);
    int kw_ld = tid >> 4, kh_ld = tid & 15;
    int kh_st = tid >> 4, kw_st = tid & 15;
    for (int mp = (int)blockIdx.x; mp < Mp; mp += (int)gridDim.x) {
        int b = mp / Np;
        int p = mp - b * Np;
        int ho = p / Wo, wo = p - ho * Wo;
        int hi = ho * sh + kh_ld;
        int wi = wo * sw + kw_ld;
        size_t s_idx = ((size_t)b * W + wi) * H + hi;
        tile[kw_ld][kh_ld] = in_is_f16 ? src16[s_idx] : __float2half(src32[s_idx]);
        __syncthreads();
        col[(size_t)mp * 256 + tid] = tile[kw_st][kh_st];
        __syncthreads();
    }
}

// AST: Prepend CLS & DIST tokens + optional patch_b + add pos_embed [S_tot, D] (grid-stride safe)
extern "C" __global__ void aud_ast_prep_f32(
    const float* __restrict__ patches, // [B, N_p, D]
    const float* __restrict__ patch_b, // [D] or nullptr
    const float* __restrict__ cls_tok, // [D]
    const float* __restrict__ dst_tok, // [D]
    const float* __restrict__ pos_emb, // [N_p + 2, D]
    float* __restrict__ out,           // [B, N_p + 2, D]
    int B, int N_p, int D)
{
    int S = N_p + 2;
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    float pb = patch_b ? patch_b[d] : 0.0f;
    float ct = cls_tok[d];
    float dt = dst_tok[d];
    int M = B * S;
    for (int bs = (int)(blockIdx.y * blockDim.y + threadIdx.y); bs < M; bs += (int)(gridDim.y * blockDim.y)) {
        int bn = bs / S, s = bs - bn * S;
        float v;
        if (s == 0) v = ct;
        else if (s == 1) v = dt;
        else v = patches[((size_t)bn * N_p + (s - 2)) * D + d] + pb;
        out[(size_t)bs * D + d] = v + pos_emb[(size_t)s * D + d];
    }
}

// AST: Fused prep (CLS/DIST + patches + patch_b + pos_emb -> d_a FP32) + Layer 0 two-pass LN1 -> d_col FP16
// Specialized for D == 768 (1 warp/row, 4 warps/block, ZERO __syncthreads(), ZERO SMEM!). Eliminates 1 full d_a read + 1 launch.
extern "C" __global__ void aud_ast_prep_ln_w1_768_f16(
    const float* __restrict__ patches, // [B, N_p, 768]
    const float* __restrict__ patch_b, // [768]
    const float* __restrict__ cls_tok, // [768]
    const float* __restrict__ dst_tok, // [768]
    const float* __restrict__ pos_emb, // [S, 768]
    const float* __restrict__ ln_w,    // [768]
    const float* __restrict__ ln_b,    // [768]
    float* __restrict__ out_f32,       // [B * S, 768]
    __half* __restrict__ out_f16,      // [B * S, 768]
    int B, int N_p, float eps)
{
    const int S = N_p + 2;
    const int M = B * S;
    const int tid = (int)threadIdx.x;
    const int row = (int)blockIdx.x * 4 + (tid >> 5);
    if (row >= M) return;
    const int lane = tid & 31;
    const int bn = row / S, s = row - bn * S;

    const float4* pb4 = reinterpret_cast<const float4*>(patch_b);
    const float4* ct4 = reinterpret_cast<const float4*>(cls_tok);
    const float4* dt4 = reinterpret_cast<const float4*>(dst_tok);
    const float4* pe4 = reinterpret_cast<const float4*>(pos_emb) + (size_t)s * 192;
    const float4* pr4 = (s >= 2) ? (reinterpret_cast<const float4*>(patches) + ((size_t)bn * N_p + (s - 2)) * 192) : nullptr;
    const float4* w4 = reinterpret_cast<const float4*>(ln_w);
    const float4* b4 = reinterpret_cast<const float4*>(ln_b);
    float4* xr = reinterpret_cast<float4*>(out_f32) + (size_t)row * 192;
    uint2* yr = reinterpret_cast<uint2*>(out_f16) + (size_t)row * 192;

    float4 v[6];
    float s1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int i = lane + j * 32;
        float4 a;
        if (s == 0) {
            a = ct4[i];
        } else if (s == 1) {
            a = dt4[i];
        } else {
            const float4 p = pr4[i], pb = pb4[i];
            a = make_float4(p.x + pb.x, p.y + pb.y, p.z + pb.z, p.w + pb.w);
        }
        const float4 pe = pe4[i];
        a.x += pe.x; a.y += pe.y; a.z += pe.z; a.w += pe.w;
        xr[i] = a;
        v[j] = a;
        s1 += a.x + a.y + a.z + a.w;
    }
    const float mean = tf_warp_sum(s1) * (1.0f / 768.0f);
    float s2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const float dx = v[j].x - mean, dy = v[j].y - mean, dz = v[j].z - mean, dw = v[j].w - mean;
        s2 += dx * dx + dy * dy + dz * dz + dw * dw;
    }
    const float inv = rsqrtf(tf_warp_sum(s2) * (1.0f / 768.0f) + eps);
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int i = lane + j * 32;
        const float4 g = w4[i], c = b4[i];
        const float4 o = make_float4((v[j].x - mean) * inv * g.x + c.x, (v[j].y - mean) * inv * g.y + c.y,
                                     (v[j].z - mean) * inv * g.z + c.z, (v[j].w - mean) * inv * g.w + c.w);
        yr[i] = tf_pack_float4_u2(o);
    }
}

// AST: Gather CLS (s=0) & DIST (s=1) FP32 rows from [B, S, D] -> compact [2*B, D] FP32 (float4 vectorized)
extern "C" __global__ void aud_ast_gather_cls2_f32(
    const float* __restrict__ src, float* __restrict__ dst, int B, int S, int D)
{
    const int D4 = D >> 2;
    const size_t total4 = (size_t)(2 * B) * (size_t)D4;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total4; idx += stride) {
        const int row2 = (int)(idx / (size_t)D4);
        const int c4 = (int)(idx - (size_t)row2 * (size_t)D4);
        const int b = row2 >> 1, r = row2 & 1;
        d4[idx] = s4[((size_t)b * S + r) * D4 + c4];
    }
}

// AST: Exact FP32-accumulated Attention for ONLY CLS (q=0) & DIST (q=1) rows against all T keys/values in QKV[B, T, 3*D].
// Grid: (H, B, 1), Block: (128, 1, 1) — 4 warps split T (each lane owns 2 elems of Dh=64), exact LSE merge across 4 warps.
extern "C" __global__ void aud_qkv_attn_cls2_hd64_f16(
    const __half* __restrict__ QKV, const float* __restrict__ bias, __half* __restrict__ Out2, int T, int H, float scale_e)
{
    if (T <= 0) return;
    const int h = (int)blockIdx.x, b = (int)blockIdx.y;
    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int D = H * 64, pitch = 3 * D;
    const int h_off = h * 64 + lane * 2;
    const __half* base = QKV + (size_t)b * T * pitch + h_off;
    const __half* k_base = base + D;
    const __half* v_base = base + 2 * D;

    const float qb0 = bias[h_off], qb1 = bias[h_off + 1];
    const float vb0 = bias[2 * D + h_off], vb1 = bias[2 * D + h_off + 1];

    const float2 q0_raw = __half22float2(*reinterpret_cast<const __half2*>(base));
    const float2 q1_raw = (T > 1) ? __half22float2(*reinterpret_cast<const __half2*>(base + pitch)) : make_float2(0.0f, 0.0f);
    const float q0a = (q0_raw.x + qb0) * scale_e, q0b = (q0_raw.y + qb1) * scale_e;
    const float q1a = (q1_raw.x + qb0) * scale_e, q1b = (q1_raw.y + qb1) * scale_e;

    float m0 = -INFINITY, l0 = 0.0f, a0x = 0.0f, a0y = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f, a1x = 0.0f, a1y = 0.0f;
    for (int t = wid; t < T; t += 4) {
        const size_t off = (size_t)t * pitch;
        const float2 kv = __half22float2(*reinterpret_cast<const __half2*>(k_base + off));
        const float2 vv = __half22float2(*reinterpret_cast<const __half2*>(v_base + off));
        const float s0 = tf_warp_sum(q0a * kv.x + q0b * kv.y);
        const float s1 = tf_warp_sum(q1a * kv.x + q1b * kv.y);
        if (s0 > m0) {
            const float sh = (m0 > -INFINITY) ? __expf(m0 - s0) : 0.0f;
            a0x = a0x * sh + vv.x; a0y = a0y * sh + vv.y;
            l0 = l0 * sh + 1.0f; m0 = s0;
        } else {
            const float p = __expf(s0 - m0);
            a0x = fmaf(p, vv.x, a0x); a0y = fmaf(p, vv.y, a0y);
            l0 += p;
        }
        if (s1 > m1) {
            const float sh = (m1 > -INFINITY) ? __expf(m1 - s1) : 0.0f;
            a1x = a1x * sh + vv.x; a1y = a1y * sh + vv.y;
            l1 = l1 * sh + 1.0f; m1 = s1;
        } else {
            const float p = __expf(s1 - m1);
            a1x = fmaf(p, vv.x, a1x); a1y = fmaf(p, vv.y, a1y);
            l1 += p;
        }
    }

    __shared__ float sm[4][2], sl[4][2], sa[4][2][64];
    if (lane == 0) { sm[wid][0] = m0; sl[wid][0] = l0; sm[wid][1] = m1; sl[wid][1] = l1; }
    sa[wid][0][lane * 2] = a0x; sa[wid][0][lane * 2 + 1] = a0y;
    sa[wid][1][lane * 2] = a1x; sa[wid][1][lane * 2 + 1] = a1y;
    __syncthreads();

    if (wid < 2) {
        const int r = wid;
        float gm = fmaxf(fmaxf(sm[0][r], sm[1][r]), fmaxf(sm[2][r], sm[3][r]));
        float gl = 0.0f, gx = 0.0f, gy = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sl[w][r] > 0.0f) {
                const float c = __expf(sm[w][r] - gm);
                gl += sl[w][r] * c;
                gx = fmaf(c, sa[w][r][lane * 2], gx);
                gy = fmaf(c, sa[w][r][lane * 2 + 1], gy);
            }
        }
        const float inv = 1.0f / fmaxf(gl, 1e-20f);
        __half* dst = Out2 + ((size_t)b * 2 + r) * D + h_off;
        *reinterpret_cast<uint32_t*>(dst) = tf_pack_f32x2_to_f16x2(gx * inv + vb0, gy * inv + vb1);
    }
}

// The same two rows for up to 2048 keys, with the scores first and the values after them, so that a block reads 64 keys at
// once instead of 4: four threads take 16 values of a key each.
// Grid: (H, B, 1), Block: (256, 1, 1)
extern "C" __global__ void aud_qkv_attn_cls2_wide_hd64_f16(
    const __half* __restrict__ QKV, const float* __restrict__ bias, __half* __restrict__ Out2, int T, int H, float scale_e)
{
    const int h = (int)blockIdx.x, b = (int)blockIdx.y;
    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31, group = tid >> 2, part = (tid & 3) * 16;
    const int D = H * 64, pitch = 3 * D;
    const __half* base = QKV + (size_t)b * T * pitch + h * 64 + part;
    const auto read16 = [](const __half* from, float4 (&v)[4]) {
        const uint4 u = reinterpret_cast<const uint4*>(from)[0], w = reinterpret_cast<const uint4*>(from)[1];
        v[0] = tf_unpack_half4_u2(make_uint2(u.x, u.y)); v[1] = tf_unpack_half4_u2(make_uint2(u.z, u.w));
        v[2] = tf_unpack_half4_u2(make_uint2(w.x, w.y)); v[3] = tf_unpack_half4_u2(make_uint2(w.z, w.w));
    };
    __shared__ float2 score[2048];
    __shared__ float top[8][2], part_sum[8][2], part_acc[8][2][64];

    float4 q[2][4], v[4];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        read16(base + r * pitch, q[r]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 qb = reinterpret_cast<const float4*>(bias + h * 64 + part)[i];
            q[r][i] = make_float4((q[r][i].x + qb.x) * scale_e, (q[r][i].y + qb.y) * scale_e, (q[r][i].z + qb.z) * scale_e, (q[r][i].w + qb.w) * scale_e);
        }
    }
    // The bias of the keys adds the same to every score of a row, which the softmax takes away again.
    float m0 = -INFINITY, m1 = -INFINITY;
    for (int first = 0; first < T; first += 64) {  // the whole warp takes every turn, because it adds up in shuffles
        const int t = first + group;
        const bool in = t < T;
        read16(base + D + (size_t)(in ? t : 0) * pitch, v);
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s0 += q[0][i].x * v[i].x + q[0][i].y * v[i].y + q[0][i].z * v[i].z + q[0][i].w * v[i].w;
            s1 += q[1][i].x * v[i].x + q[1][i].y * v[i].y + q[1][i].z * v[i].z + q[1][i].w * v[i].w;
        }
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 2); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        if (in) {
            if (part == 0) score[t] = make_float2(s0, s1);
            m0 = fmaxf(m0, s0); m1 = fmaxf(m1, s1);
        }
    }
    #pragma unroll
    for (int d = 4; d < 32; d *= 2) { m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, d)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, d)); }
    if (lane == 0) { top[wid][0] = m0; top[wid][1] = m1; }
    __syncthreads();
    #pragma unroll
    for (int w = 0; w < 8; ++w) { m0 = fmaxf(m0, top[w][0]); m1 = fmaxf(m1, top[w][1]); }

    float acc[2][16] = {}, sum[2] = {};
    #pragma unroll 4
    for (int t = group; t < T; t += 64) {
        const float2 s = score[t];
        const float p0 = __expf(s.x - m0), p1 = __expf(s.y - m1);
        read16(base + 2 * D + (size_t)t * pitch, v);
        sum[0] += p0; sum[1] += p1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[0][4 * i] += p0 * v[i].x; acc[0][4 * i + 1] += p0 * v[i].y; acc[0][4 * i + 2] += p0 * v[i].z; acc[0][4 * i + 3] += p0 * v[i].w;
            acc[1][4 * i] += p1 * v[i].x; acc[1][4 * i + 1] += p1 * v[i].y; acc[1][4 * i + 2] += p1 * v[i].z; acc[1][4 * i + 3] += p1 * v[i].w;
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int d = 4; d < 32; d *= 2) {
            sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], d);
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[r][i] += __shfl_xor_sync(0xffffffffu, acc[r][i], d);
        }
        if (lane == 0) part_sum[wid][r] = sum[r];
        if (lane < 4) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) part_acc[wid][r][part + i] = acc[r][i];
        }
    }
    __syncthreads();
    if (tid < 64) {
        const int r = tid >> 5, c = lane * 2;
        const float2 vb = *reinterpret_cast<const float2*>(bias + 2 * D + h * 64 + c);
        float l = 0.0f, x = 0.0f, y = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { l += part_sum[w][r]; x += part_acc[w][r][c]; y += part_acc[w][r][c + 1]; }
        *reinterpret_cast<uint32_t*>(Out2 + ((size_t)b * 2 + r) * D + h * 64 + c) = tf_pack_f32x2_to_f16x2(x / l + vb.x, y / l + vb.y);
    }
}

// AST: Pool mean(tok[0], tok[1]) -> [B, D] FP16 (legacy RefAst without head_ln)
extern "C" __global__ void aud_ast_pool_f32_to_f16(
    const float* __restrict__ x, __half* __restrict__ out, int B, int S, int D)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int bn = (int)blockIdx.y;
    if (d >= D || bn >= B) return;
    const float* b0 = x + (size_t)bn * S * D;
    out[(size_t)bn * D + d] = __float2half(0.5f * (b0[d] + b0[D + d]));
}

// AST: Pool mean(tok[0], tok[1]) -> [B, D] FP32 or FP16 (for ASTModel pooler_output)
extern "C" __global__ void aud_ast_pool_out_f32(
    const float* __restrict__ x, float* __restrict__ out_f32, __half* __restrict__ out_f16,
    int B, int S, int D)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int bn = (int)blockIdx.y;
    if (d >= D || bn >= B) return;
    const float* b0 = x + (size_t)bn * S * D;
    float v = 0.5f * (b0[d] + b0[D + d]);
    size_t idx = (size_t)bn * D + d;
    if (out_f32) out_f32[idx] = v;
    if (out_f16) out_f16[idx] = __float2half(v);
}

// AST: Fused mean(tok[0], tok[1]) + classifier.layernorm (two-pass FP32 variance, eps=1e-12 safe) -> [B, D] FP16
extern "C" __global__ void aud_ast_pool_ln_f32_to_f16(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    __half* __restrict__ out, int B, int S, int D, float eps)
{
    int bn = (int)blockIdx.x;
    if (bn >= B) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    int D4 = D >> 2;
    const float4* r0 = reinterpret_cast<const float4*>(x + (size_t)bn * S * D);
    const float4* r1 = reinterpret_cast<const float4*>(x + ((size_t)bn * S + 1) * D);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    uint2* y4 = reinterpret_cast<uint2*>(out + (size_t)bn * D);

    float4 v[4];
    float s1 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 a = r0[i], c = r1[i];
        float4 p = make_float4(0.5f * (a.x + c.x), 0.5f * (a.y + c.y), 0.5f * (a.z + c.z), 0.5f * (a.w + c.w));
        if (cnt < 4) v[cnt] = p;
        cnt++;
        s1 += p.x + p.y + p.z + p.w;
    }
    __shared__ float sbuf[8], s_mean, s_inv;
    s1 = tf_warp_sum(s1);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) sbuf[wid] = s1;
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f;
        for (int j = 0; j < nw; ++j) ts += sbuf[j];
        s_mean = ts / (float)D;
    }
    __syncthreads();
    float mean = s_mean;
    float s2 = 0.0f;
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 p;
        if (idx < 4) p = v[idx];
        else {
            float4 a = r0[i], c = r1[i];
            p = make_float4(0.5f * (a.x + c.x), 0.5f * (a.y + c.y), 0.5f * (a.z + c.z), 0.5f * (a.w + c.w));
        }
        idx++;
        float dx = p.x - mean, dy = p.y - mean, dz = p.z - mean, dw = p.w - mean;
        s2 += dx * dx + dy * dy + dz * dz + dw * dw;
    }
    s2 = tf_warp_sum(s2);
    if ((tid & 31) == 0) sbuf[wid] = s2;
    __syncthreads();
    if (tid == 0) {
        float tv = 0.0f;
        for (int j = 0; j < nw; ++j) tv += sbuf[j];
        s_inv = rsqrtf(tv / (float)D + eps);
    }
    __syncthreads();
    float inv = s_inv;
    idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 p;
        if (idx < 4) p = v[idx];
        else {
            float4 a = r0[i], c = r1[i];
            p = make_float4(0.5f * (a.x + c.x), 0.5f * (a.y + c.y), 0.5f * (a.z + c.z), 0.5f * (a.w + c.w));
        }
        idx++;
        float4 g = w4[i], bb = b4[i];
        float4 o = make_float4(
            (p.x - mean) * inv * g.x + bb.x,
            (p.y - mean) * inv * g.y + bb.y,
            (p.z - mean) * inv * g.z + bb.z,
            (p.w - mean) * inv * g.w + bb.w);
        y4[i] = tf_pack_float4_u2(o);
    }
}

// Fast 1D vectorized (8 halfs = 16B per thread) in-place exact erf-GELU on FP16 [M, N] (N % 8 == 0).
extern "C" __global__ void aud_gelu_inplace_f16(__half* __restrict__ x, int M, int N) {
    const size_t total8 = ((size_t)M * (size_t)N) >> 3;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    uint4* x8 = reinterpret_cast<uint4*>(x);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total8; i += stride) {
        const uint4 u = x8[i];
        const float4 p = tf_unpack_half4_u2(make_uint2(u.x, u.y));
        const float4 q = tf_unpack_half4_u2(make_uint2(u.z, u.w));
        const uint2 lo = tf_pack_float4_u2(make_float4(tf_geluf(p.x), tf_geluf(p.y), tf_geluf(p.z), tf_geluf(p.w)));
        const uint2 hi = tf_pack_float4_u2(make_float4(tf_geluf(q.x), tf_geluf(q.y), tf_geluf(q.z), tf_geluf(q.w)));
        x8[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
}

// In-place FP32 residual update (x += half(delta) + pre_b) + two-pass cancellation-free LayerNorm -> FP16 y
// (and overwrites x with normalized FP32 when write_f32 == 1). Allows out_w & fc2_w to run fast FP16 beta=0 GEMMs.
extern "C" __global__ void aud_res_delta_ln_f16(
    float* __restrict__ x, const __half* __restrict__ delta, const float* __restrict__ pre_b,
    const float* __restrict__ w, const float* __restrict__ b,
    __half* __restrict__ y, int write_f32, int M, int D, float eps)
{
    const int row = (int)blockIdx.x, tid = (int)threadIdx.x, tpg = (int)blockDim.x, D4 = D >> 2;
    if (row >= M) return;
    float4* xr = reinterpret_cast<float4*>(x) + (size_t)row * D4;
    const uint2* dr = delta ? (reinterpret_cast<const uint2*>(delta) + (size_t)row * D4) : nullptr;
    const float4* pb4 = pre_b ? reinterpret_cast<const float4*>(pre_b) : nullptr;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    uint2* yr = reinterpret_cast<uint2*>(y) + (size_t)row * D4;

    float4 v[4];
    float s1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = tid + j * tpg;
        if (i >= D4) break;
        float4 a = xr[i];
        if (dr) {
            const float4 dv = tf_unpack_half4_u2(dr[i]);
            a.x += dv.x; a.y += dv.y; a.z += dv.z; a.w += dv.w;
        }
        if (pb4) {
            const float4 pb = pb4[i];
            a.x += pb.x; a.y += pb.y; a.z += pb.z; a.w += pb.w;
        }
        if (!write_f32 && (dr || pb4)) xr[i] = a;
        v[j] = a;
        s1 += a.x + a.y + a.z + a.w;
    }
    __shared__ float sums[2][8];
    s1 = tf_warp_sum(s1);
    if ((tid & 31) == 0) sums[0][tid >> 5] = s1;
    __syncthreads();
    float ts = 0.0f;
    for (int j = 0; j < tpg >> 5; ++j) ts += sums[0][j];
    const float mean = ts / (float)D;
    float s2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = tid + j * tpg;
        if (i >= D4) break;
        const float dx = v[j].x - mean, dy = v[j].y - mean, dz = v[j].z - mean, dw = v[j].w - mean;
        s2 += dx * dx + dy * dy + dz * dz + dw * dw;
    }
    s2 = tf_warp_sum(s2);
    if ((tid & 31) == 0) sums[1][tid >> 5] = s2;
    __syncthreads();
    float tv = 0.0f;
    for (int j = 0; j < tpg >> 5; ++j) tv += sums[1][j];
    const float inv = rsqrtf(tv / (float)D + eps);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = tid + j * tpg;
        if (i >= D4) break;
        const float4 g = w4[i], c = b4[i];
        const float4 o = make_float4((v[j].x - mean) * inv * g.x + c.x, (v[j].y - mean) * inv * g.y + c.y,
                                     (v[j].z - mean) * inv * g.z + c.z, (v[j].w - mean) * inv * g.w + c.w);
        if (write_f32) xr[i] = o;
        yr[i] = tf_pack_float4_u2(o);
    }
}

// 1-warp-per-row, 4-warps-per-block (ZERO __syncthreads(), ZERO SMEM!) fused FP32 residual + pre_b + two-pass LN
// specialized for D == 768 (D4 == 192 == 6 * 32 -> 6 float4s/lane). Grid: ((M + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void aud_res_delta_ln_w1_768_f16(
    float* __restrict__ x, const __half* __restrict__ delta, const float* __restrict__ pre_b,
    const float* __restrict__ w, const float* __restrict__ b,
    __half* __restrict__ y, int write_f32, int M, int D, float eps)
{
    (void)D;
    const int tid = (int)threadIdx.x;
    const int row = (int)blockIdx.x * 4 + (tid >> 5);
    if (row >= M) return;
    const int lane = tid & 31;
    float4* xr = reinterpret_cast<float4*>(x) + (size_t)row * 192;
    const uint2* dr = delta ? (reinterpret_cast<const uint2*>(delta) + (size_t)row * 192) : nullptr;
    const float4* pb4 = pre_b ? reinterpret_cast<const float4*>(pre_b) : nullptr;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    uint2* yr = reinterpret_cast<uint2*>(y) + (size_t)row * 192;

    float4 v[6];
    float s1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int i = lane + j * 32;
        float4 a = xr[i];
        if (dr) {
            const float4 dv = tf_unpack_half4_u2(dr[i]);
            a.x += dv.x; a.y += dv.y; a.z += dv.z; a.w += dv.w;
        }
        if (pb4) {
            const float4 pb = pb4[i];
            a.x += pb.x; a.y += pb.y; a.z += pb.z; a.w += pb.w;
        }
        if (!write_f32 && (dr || pb4)) xr[i] = a;
        v[j] = a;
        s1 += a.x + a.y + a.z + a.w;
    }
    const float mean = tf_warp_sum(s1) * (1.0f / 768.0f);
    float s2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const float dx = v[j].x - mean, dy = v[j].y - mean, dz = v[j].z - mean, dw = v[j].w - mean;
        s2 += dx * dx + dy * dy + dz * dz + dw * dw;
    }
    const float inv = rsqrtf(tf_warp_sum(s2) * (1.0f / 768.0f) + eps);
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int i = lane + j * 32;
        const float4 g = w4[i], c = b4[i];
        const float4 o = make_float4((v[j].x - mean) * inv * g.x + c.x, (v[j].y - mean) * inv * g.y + c.y,
                                     (v[j].z - mean) * inv * g.z + c.z, (v[j].w - mean) * inv * g.w + c.w);
        if (write_f32) xr[i] = o;
        yr[i] = tf_pack_float4_u2(o);
    }
}

// x = gelu(x + b), exact erf form, in place on an [M, N] matrix (N % 8 == 0), 8 values per thread.
// Grid: ((N/8 + 31)/32, min((M + 7)/8, 65535), 1), Block: (32, 8, 1) — loads bias ONCE in registers, zero modulo!
extern "C" __global__ void aud_bias_gelu_f16(__half* __restrict__ x, const float* __restrict__ b, int M, int N) {
    const int row8 = N >> 3;
    const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= row8) return;
    const float4* b4 = reinterpret_cast<const float4*>(b);
    const float4 e = b4[2 * c], f = b4[2 * c + 1];
    uint4* x8 = reinterpret_cast<uint4*>(x);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        const size_t i = (size_t)m * row8 + c;
        const uint4 u = x8[i];
        const float4 p = tf_unpack_half4_u2(make_uint2(u.x, u.y)), q = tf_unpack_half4_u2(make_uint2(u.z, u.w));
        const uint2 lo = tf_pack_float4_u2(make_float4(tf_geluf(p.x + e.x), tf_geluf(p.y + e.y), tf_geluf(p.z + e.z), tf_geluf(p.w + e.w)));
        const uint2 hi = tf_pack_float4_u2(make_float4(tf_geluf(q.x + f.x), tf_geluf(q.y + f.y), tf_geluf(q.z + f.z), tf_geluf(q.w + f.w)));
        x8[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
}

// LayerNorm of x + shift (two-pass cancellation-free variance for eps=1e-12), one row per block, D % 4 == 0 and <= 16 values per thread.
// Writes FP16 to y, and FP32 back to x if asked.
extern "C" __global__ void aud_shifted_norm_f16(
    float* __restrict__ x, const float* __restrict__ shift, const float* __restrict__ w, const float* __restrict__ b,
    __half* __restrict__ y, int write_f32, int M, int D, float eps)
{
    const int row = (int)blockIdx.x, tid = (int)threadIdx.x, tpg = (int)blockDim.x, D4 = D >> 2;
    if (row >= M) return;
    float4* xr = reinterpret_cast<float4*>(x) + (size_t)row * D4;
    uint2* yr = reinterpret_cast<uint2*>(y) + (size_t)row * D4;
    const float4 *s4 = reinterpret_cast<const float4*>(shift), *w4 = reinterpret_cast<const float4*>(w), *b4 = reinterpret_cast<const float4*>(b);
    float4 v[4];
    float s1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = tid + j * tpg;
        if (i >= D4) break;
        const float4 a = xr[i], s = s4[i];
        v[j] = make_float4(a.x + s.x, a.y + s.y, a.z + s.z, a.w + s.w);
        s1 += v[j].x + v[j].y + v[j].z + v[j].w;
    }
    __shared__ float sums[2][8];
    s1 = tf_warp_sum(s1);
    if ((tid & 31) == 0) sums[0][tid >> 5] = s1;
    __syncthreads();
    float ts = 0.0f;
    for (int j = 0; j < tpg >> 5; ++j) ts += sums[0][j];
    const float mean = ts / (float)D;
    float s2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = tid + j * tpg;
        if (i >= D4) break;
        const float dx = v[j].x - mean, dy = v[j].y - mean, dz = v[j].z - mean, dw = v[j].w - mean;
        s2 += dx * dx + dy * dy + dz * dz + dw * dw;
    }
    s2 = tf_warp_sum(s2);
    if ((tid & 31) == 0) sums[1][tid >> 5] = s2;
    __syncthreads();
    float tv = 0.0f;
    for (int j = 0; j < tpg >> 5; ++j) tv += sums[1][j];
    const float inv = rsqrtf(tv / (float)D + eps);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = tid + j * tpg;
        if (i >= D4) break;
        const float4 g = w4[i], c = b4[i];
        const float4 o = make_float4((v[j].x - mean) * inv * g.x + c.x, (v[j].y - mean) * inv * g.y + c.y,
                                     (v[j].z - mean) * inv * g.z + c.z, (v[j].w - mean) * inv * g.w + c.w);
        if (write_f32) xr[i] = o;
        yr[i] = tf_pack_float4_u2(o);
    }
}

#if TF_HAS_MMA_SM75
// Bidirectional FlashAttention for 64-wide heads straight from [B, T, 3 * H * 64] (Q | K | V per row, without bias).
// BK=64 double-buffered XOR-swizzled SMEM (32 KB, zero bank conflicts): halves loop iters, barriers & softmax reductions!
// ldmatrix.x4 / ldmatrix.x4.trans, scale-FMA, interior/tail split, supports blockDim.x=128 (BQ=64) & 256 (BQ=128).
__device__ __forceinline__ int aud_swz64(int r, int c8) {
    return (r << 6) | ((c8 ^ (r & 7)) << 3);
}

extern "C" __global__ void aud_qkv_attn_hd64_f16(
    const __half* __restrict__ QKV, const float* __restrict__ bias, __half* __restrict__ Out, int T, int H, float scale_e)
{
    if (T <= 0) return;
    constexpr int DH = 64, KC = 4, VC = 8, BK = 64, STRIDE = 64;
    const int tid = (int)threadIdx.x, lane = tid & 31, tpb = (int)blockDim.x;
    const int bq = tpb >> 1; // 128 -> 64 Q rows; 256 -> 128 Q rows (each warp owns 16 Q rows)
    const int D = H * DH, pitch = 3 * D;
    const int row = (int)blockIdx.x * bq + (tid >> 5) * 16;
    const __half* q = QKV + (size_t)blockIdx.z * T * pitch + blockIdx.y * DH;
    const __half* k = q + D;
    const __half* v = k + D;
    const int rows[2] = { row + (lane >> 2), row + (lane >> 2) + 8 };
    const int pair = (lane & 3) * 2;
    const float* qb = bias + blockIdx.y * DH + pair;
    const float* vb = qb + 2 * D;

    uint32_t qf[KC][4];
    #pragma unroll
    for (int d = 0; d < KC; ++d) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = rows[i & 1], c = d * 16 + (i >> 1) * 8;
            if (r >= T) { qf[d][i] = 0u; continue; }
            const float2 pr = __half22float2(*reinterpret_cast<const __half2*>(q + (size_t)r * pitch + c + pair));
            qf[d][i] = tf_pack_f32x2_to_f16x2(pr.x + qb[c], pr.y + qb[c + 1]);
        }
    }

    __shared__ __align__(16) __half tiles[2][2][BK * STRIDE];
    const auto fetch_full = [&](int k0) {
        const int slot = (k0 >> 6) & 1;
        for (int i = tid; i < BK * VC; i += tpb) {
            const int r = i >> 3, c8 = i & 7;
            const int dst_off = aud_swz64(r, c8);
            const size_t src = (size_t)(k0 + r) * pitch + (c8 << 3);
            tf_cp_async_cg_16(tiles[slot][0] + dst_off, k + src);
            tf_cp_async_cg_16(tiles[slot][1] + dst_off, v + src);
        }
        tf_cp_async_commit();
    };
    const auto fetch_tail = [&](int k0) {
        const int slot = (k0 >> 6) & 1;
        for (int i = tid; i < BK * VC; i += tpb) {
            const int r = i >> 3, c8 = i & 7;
            const bool ok = k0 + r < T;
            const int dst_off = aud_swz64(r, c8);
            const size_t src = (size_t)(ok ? k0 + r : 0) * pitch + (c8 << 3);
            tf_cp_async_16_zero(tiles[slot][0] + dst_off, k + src, ok);
            tf_cp_async_16_zero(tiles[slot][1] + dst_off, v + src, ok);
        }
        tf_cp_async_commit();
    };

    const int k_full_end = T & ~(BK - 1);
    if (k_full_end > 0) fetch_full(0);
    else fetch_tail(0);

    const int k_rsub = ((lane >> 4) << 3) | (lane & 7);
    const int k_csub = (lane >> 3) & 1;
    const int v_rsub = lane & 15;
    const int v_csub = lane >> 4;
    const int swz_r = lane & 7;
    const float scale = scale_e * 1.4426950408889634f;
    float acc[VC][4] = {};
    float top[2] = { -INFINITY, -INFINITY }, denom[2] = { 0.0f, 0.0f };

    // Interior full tiles (BK=64, zero bounds check, zero mask branches)
    for (int k0 = 0; k0 < k_full_end; k0 += BK) {
        const __half *sK = tiles[(k0 >> 6) & 1][0], *sV = tiles[(k0 >> 6) & 1][1];
        if (k0 + BK < k_full_end) {
            fetch_full(k0 + BK);
            tf_cp_async_wait_group<1>();
        } else if (k0 + BK < T) {
            fetch_tail(k0 + BK);
            tf_cp_async_wait_group<1>();
        } else {
            tf_cp_async_wait_all();
        }
        __syncthreads();

        float s[8][4] = {};
        #pragma unroll
        for (int d = 0; d < KC; ++d) {
            const int c8_k = (d << 1) + k_csub;
            const int col_off = (c8_k ^ swz_r) << 3;
            #pragma unroll
            for (int n2 = 0; n2 < 4; ++n2) {
                uint32_t b0, b1, b2, b3;
                tf_ldmatrix_x4(b0, b1, b2, b3, sK + (((n2 << 4) + k_rsub) << 6) + col_off);
                tf_mma_m16n8k16_f16_f32_compat(
                    s[2 * n2][0], s[2 * n2][1], s[2 * n2][2], s[2 * n2][3],
                    qf[d][0], qf[d][1], qf[d][2], qf[d][3], b0, b1,
                    s[2 * n2][0], s[2 * n2][1], s[2 * n2][2], s[2 * n2][3]);
                tf_mma_m16n8k16_f16_f32_compat(
                    s[2 * n2 + 1][0], s[2 * n2 + 1][1], s[2 * n2 + 1][2], s[2 * n2 + 1][3],
                    qf[d][0], qf[d][1], qf[d][2], qf[d][3], b2, b3,
                    s[2 * n2 + 1][0], s[2 * n2 + 1][1], s[2 * n2 + 1][2], s[2 * n2 + 1][3]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = -INFINITY;
            #pragma unroll
            for (int n = 0; n < 8; ++n) m = fmaxf(m, fmaxf(s[n][2 * r], s[n][2 * r + 1]));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            if (m > top[r]) {
                const float shrink = (top[r] > -INFINITY) ? tf_ex2_ftz((top[r] - m) * scale) : 0.0f;
                #pragma unroll
                for (int j = 0; j < VC; ++j) { acc[j][2 * r] *= shrink; acc[j][2 * r + 1] *= shrink; }
                denom[r] *= shrink;
                top[r] = m;
            }
        }
        const float neg_top_s0 = -top[0] * scale, neg_top_s1 = -top[1] * scale;
        float sum0 = 0.0f, sum1 = 0.0f;
        uint32_t prob[4][4];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            const float p0 = tf_ex2_ftz(fmaf(s[n][0], scale, neg_top_s0));
            const float p1 = tf_ex2_ftz(fmaf(s[n][1], scale, neg_top_s0));
            const float p2 = tf_ex2_ftz(fmaf(s[n][2], scale, neg_top_s1));
            const float p3 = tf_ex2_ftz(fmaf(s[n][3], scale, neg_top_s1));
            sum0 += p0 + p1;
            sum1 += p2 + p3;
            prob[n >> 1][(n & 1) * 2 + 0] = tf_pack_f32x2_to_f16x2(p0, p1);
            prob[n >> 1][(n & 1) * 2 + 1] = tf_pack_f32x2_to_f16x2(p2, p3);
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        denom[0] += sum0;
        denom[1] += sum1;

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int row_off = ((t << 4) + v_rsub) << 6;
            #pragma unroll
            for (int j2 = 0; j2 < 4; ++j2) {
                const int c8_v = (j2 << 1) + v_csub;
                uint32_t b0, b1, b2, b3;
                tf_ldmatrix_x4_trans(b0, b1, b2, b3, sV + row_off + ((c8_v ^ swz_r) << 3));
                tf_mma_m16n8k16_f16_f32_compat(
                    acc[2 * j2][0], acc[2 * j2][1], acc[2 * j2][2], acc[2 * j2][3],
                    prob[t][0], prob[t][1], prob[t][2], prob[t][3], b0, b1,
                    acc[2 * j2][0], acc[2 * j2][1], acc[2 * j2][2], acc[2 * j2][3]);
                tf_mma_m16n8k16_f16_f32_compat(
                    acc[2 * j2 + 1][0], acc[2 * j2 + 1][1], acc[2 * j2 + 1][2], acc[2 * j2 + 1][3],
                    prob[t][0], prob[t][1], prob[t][2], prob[t][3], b2, b3,
                    acc[2 * j2 + 1][0], acc[2 * j2 + 1][1], acc[2 * j2 + 1][2], acc[2 * j2 + 1][3]);
            }
        }
        __syncthreads();
    }

    // Boundary tail tile (at most once per block)
    if (k_full_end < T) {
        const int count = T - k_full_end;
        const __half *sK = tiles[(k_full_end >> 6) & 1][0], *sV = tiles[(k_full_end >> 6) & 1][1];
        tf_cp_async_wait_all();
        __syncthreads();

        float s[8][4] = {};
        #pragma unroll
        for (int d = 0; d < KC; ++d) {
            const int c8_k = (d << 1) + k_csub;
            const int col_off = (c8_k ^ swz_r) << 3;
            #pragma unroll
            for (int n2 = 0; n2 < 4; ++n2) {
                uint32_t b0, b1, b2, b3;
                tf_ldmatrix_x4(b0, b1, b2, b3, sK + (((n2 << 4) + k_rsub) << 6) + col_off);
                tf_mma_m16n8k16_f16_f32_compat(
                    s[2 * n2][0], s[2 * n2][1], s[2 * n2][2], s[2 * n2][3],
                    qf[d][0], qf[d][1], qf[d][2], qf[d][3], b0, b1,
                    s[2 * n2][0], s[2 * n2][1], s[2 * n2][2], s[2 * n2][3]);
                tf_mma_m16n8k16_f16_f32_compat(
                    s[2 * n2 + 1][0], s[2 * n2 + 1][1], s[2 * n2 + 1][2], s[2 * n2 + 1][3],
                    qf[d][0], qf[d][1], qf[d][2], qf[d][3], b2, b3,
                    s[2 * n2 + 1][0], s[2 * n2 + 1][1], s[2 * n2 + 1][2], s[2 * n2 + 1][3]);
            }
        }
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                if (n * 8 + pair + (i & 1) >= count) s[n][i] = -INFINITY;
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = -INFINITY;
            #pragma unroll
            for (int n = 0; n < 8; ++n) m = fmaxf(m, fmaxf(s[n][2 * r], s[n][2 * r + 1]));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            if (m > top[r]) {
                const float shrink = (top[r] > -INFINITY) ? tf_ex2_ftz((top[r] - m) * scale) : 0.0f;
                #pragma unroll
                for (int j = 0; j < VC; ++j) { acc[j][2 * r] *= shrink; acc[j][2 * r + 1] *= shrink; }
                denom[r] *= shrink;
                top[r] = m;
            }
        }
        const float neg_top_s0 = -top[0] * scale, neg_top_s1 = -top[1] * scale;
        float sum0 = 0.0f, sum1 = 0.0f;
        uint32_t prob[4][4];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            const float s0 = s[n][0], s1 = s[n][1], s2 = s[n][2], s3 = s[n][3];
            const float p0 = (s0 > -INFINITY) ? tf_ex2_ftz(fmaf(s0, scale, neg_top_s0)) : 0.0f;
            const float p1 = (s1 > -INFINITY) ? tf_ex2_ftz(fmaf(s1, scale, neg_top_s0)) : 0.0f;
            const float p2 = (s2 > -INFINITY) ? tf_ex2_ftz(fmaf(s2, scale, neg_top_s1)) : 0.0f;
            const float p3 = (s3 > -INFINITY) ? tf_ex2_ftz(fmaf(s3, scale, neg_top_s1)) : 0.0f;
            sum0 += p0 + p1;
            sum1 += p2 + p3;
            prob[n >> 1][(n & 1) * 2 + 0] = tf_pack_f32x2_to_f16x2(p0, p1);
            prob[n >> 1][(n & 1) * 2 + 1] = tf_pack_f32x2_to_f16x2(p2, p3);
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        denom[0] += sum0;
        denom[1] += sum1;

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int row_off = ((t << 4) + v_rsub) << 6;
            #pragma unroll
            for (int j2 = 0; j2 < 4; ++j2) {
                const int c8_v = (j2 << 1) + v_csub;
                uint32_t b0, b1, b2, b3;
                tf_ldmatrix_x4_trans(b0, b1, b2, b3, sV + row_off + ((c8_v ^ swz_r) << 3));
                tf_mma_m16n8k16_f16_f32_compat(
                    acc[2 * j2][0], acc[2 * j2][1], acc[2 * j2][2], acc[2 * j2][3],
                    prob[t][0], prob[t][1], prob[t][2], prob[t][3], b0, b1,
                    acc[2 * j2][0], acc[2 * j2][1], acc[2 * j2][2], acc[2 * j2][3]);
                tf_mma_m16n8k16_f16_f32_compat(
                    acc[2 * j2 + 1][0], acc[2 * j2 + 1][1], acc[2 * j2 + 1][2], acc[2 * j2 + 1][3],
                    prob[t][0], prob[t][1], prob[t][2], prob[t][3], b2, b3,
                    acc[2 * j2 + 1][0], acc[2 * j2 + 1][1], acc[2 * j2 + 1][2], acc[2 * j2 + 1][3]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (rows[r] >= T) continue;
        __half* dst = Out + ((size_t)blockIdx.z * T + rows[r]) * D + blockIdx.y * DH + pair;
        const float inv = 1.0f / fmaxf(denom[r], 1e-20f);
        #pragma unroll
        for (int j = 0; j < VC; ++j)
            *reinterpret_cast<uint32_t*>(dst + j * 8) =
                tf_pack_f32x2_to_f16x2(acc[j][2 * r] * inv + vb[j * 8], acc[j][2 * r + 1] * inv + vb[j * 8 + 1]);
    }
}
#endif

// MusicGen: Sum K codebook embeddings + learned pos_embed[step] -> [B, D] FP32
extern "C" __global__ void aud_mg_embed_step_f32(
    const int* __restrict__ codes,     // [B, K]
    const __half* __restrict__ tbl,    // [K, V, D]
    const float* __restrict__ pos_emb, // [max_S, D]
    float* __restrict__ out,           // [B, D]
    int B, int K, int V, int D, int step)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int b = (int)blockIdx.y;
    if (d >= D || b >= B) return;
    float sum = pos_emb ? pos_emb[(size_t)step * D + d] : 0.0f;
    for (int k = 0; k < K; ++k) {
        int id = codes[b * K + k];
        if (id < 0) id = 0;
        if (id >= V) id = V - 1;
        sum += __half2float(tbl[((size_t)k * V + id) * D + d]);
    }
    out[(size_t)b * D + d] = sum;
}

// Split QKV + bias + optional KV-cache scatter for MusicGen & AST (grid-stride safe for clamped gridDim.y)
extern "C" __global__ void aud_split_qkv_cache_f16(
    const __half* __restrict__ qkv, const float* __restrict__ bias,
    __half* __restrict__ Q, __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    int B, int S, int H, int Dh, int max_S, int step_off, int has_bias)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int D = H * Dh;
    if (d >= D) return;
    float qb = (has_bias && bias) ? bias[d] : 0.0f;
    float kb = (has_bias && bias) ? bias[D + d] : 0.0f;
    float vb = (has_bias && bias) ? bias[2 * D + d] : 0.0f;
    int M = B * S;
    for (int bs = (int)(blockIdx.y * blockDim.y + threadIdx.y); bs < M; bs += (int)(gridDim.y * blockDim.y)) {
        int b = bs / S, s = bs - b * S;
        int pos = step_off + s;
        size_t sb = (size_t)bs * (3 * D);
        Q[(size_t)bs * D + d] = __float2half(__half2float(qkv[sb + d]) + qb);
        size_t kd = ((size_t)b * max_S + pos) * D + d;
        k_cache[kd] = __float2half(__half2float(qkv[sb + D + d]) + kb);
        v_cache[kd] = __float2half(__half2float(qkv[sb + 2 * D + d]) + vb);
    }
}

// Multi-Head Attention (causal or bidirectional, KV-cached!)
extern "C" __global__ void aud_mha_f16(
    const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V,
    __half* __restrict__ Out,
    int B, int Sq, int Sk, int max_Sk, int step_off, int H, int Dh, int is_causal, float scale)
{
    int qi = (int)blockIdx.x, h = (int)blockIdx.y, b = (int)blockIdx.z;
    if (qi >= Sq || h >= H || b >= B) return;
    int lane = (int)threadIdx.x, D = H * Dh;
    const __half* qr = Q + ((size_t)b * Sq + qi) * D + h * Dh;
    const __half* kb = K + (size_t)b * max_Sk * D + h * Dh;
    const __half* vb = V + (size_t)b * max_Sk * D + h * Dh;
    __shared__ float s_q[256], s_acc[256];
    for (int d = lane; d < Dh; d += 32) { s_q[d] = __half2float(qr[d]) * scale; s_acc[d] = 0.0f; }
    int k_end = is_causal ? min(Sk, step_off + qi + 1) : Sk;
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k = 0; k < k_end; ++k) {
        const __half* kr = kb + (size_t)k * D;
        float dp = 0.0f;
        for (int d = lane; d < Dh; d += 32) dp = fmaf(s_q[d], __half2float(kr[d]), dp);
        float sc = tf_warp_sum(dp);
        float m_new = fmaxf(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : __expf(fmaxf(m_i - m_new, -80.0f));
        float w = __expf(fmaxf(sc - m_new, -80.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        const __half* vr = vb + (size_t)k * D;
        for (int d = lane; d < Dh; d += 32) s_acc[d] = fmaf(w, __half2float(vr[d]), s_acc[d] * alpha);
    }
    float inv = 1.0f / fmaxf(l_i, 1e-20f);
    __half* dst = Out + ((size_t)b * Sq + qi) * D + h * Dh;
    for (int d = lane; d < Dh; d += 32) dst[d] = __float2half(s_acc[d] * inv);
}

extern "C" __global__ void aud_mg_argmax_f32(
    const float* __restrict__ logits, int* __restrict__ cur_codes, int* __restrict__ hist,
    int B, int K, int V, int V_pad, int step, int max_steps)
{
    int bk = (int)blockIdx.x;
    if (bk >= B * K) return;
    int b = bk / K, k = bk - b * K;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const float* row = logits + ((size_t)b * K + k) * V_pad;
    float bv = -INFINITY; int bi = 0;
    for (int i = tid; i < V; i += tpg) if (row[i] > bv) { bv = row[i]; bi = i; }
    __shared__ float sv[32]; __shared__ int si[32];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        float m = sv[0]; int mi = si[0];
        for (int j = 1; j < nw; ++j) if (sv[j] > m || (sv[j] == m && si[j] < mi)) { m = sv[j]; mi = si[j]; }
        cur_codes[bk] = mi;
        hist[((size_t)b * max_steps + step) * K + k] = mi;
    }
}

extern "C" __global__ void aud_set_step_i32(int* __restrict__ d_step, int val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_step = val;
}

extern "C" __global__ void aud_inc_step_i32(int* __restrict__ d_step) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_step += 1;
}

// GPU-step-indexed MusicGen embed, QKV split, 4-warp register-resident decode MHA, and argmax (CUDA Graph capturable!)
extern "C" __global__ void aud_mg_embed_step_ptr_f32(
    const int* __restrict__ codes,
    const __half* __restrict__ tbl,
    const float* __restrict__ pos_emb,
    float* __restrict__ out,
    int B, int K, int V, int D, const int* __restrict__ d_step)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int b = (int)blockIdx.y;
    if (d >= D || b >= B) return;
    int step = *d_step;
    float sum = pos_emb ? pos_emb[(size_t)step * D + d] : 0.0f;
    for (int k = 0; k < K; ++k) {
        int id = codes[b * K + k];
        if (id < 0) id = 0;
        if (id >= V) id = V - 1;
        sum += __half2float(tbl[((size_t)k * V + id) * D + d]);
    }
    out[(size_t)b * D + d] = sum;
}

extern "C" __global__ void aud_split_qkv_cache_step_f16(
    const __half* __restrict__ qkv, const float* __restrict__ bias,
    __half* __restrict__ Q, __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    int B, int S, int H, int Dh, int max_S, const int* __restrict__ d_step, int has_bias)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int bs = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int D = H * Dh;
    if (d >= D || bs >= B * S) return;
    int b = bs / S, s = bs - b * S;
    int pos = (*d_step) + s;
    size_t sb = (size_t)bs * (3 * D);
    float qv = __half2float(qkv[sb + d]) + (has_bias && bias ? bias[d] : 0.0f);
    float kv = __half2float(qkv[sb + D + d]) + (has_bias && bias ? bias[D + d] : 0.0f);
    float vv = __half2float(qkv[sb + 2 * D + d]) + (has_bias && bias ? bias[2 * D + d] : 0.0f);
    Q[(size_t)bs * D + d] = __float2half(qv);
    size_t kd = ((size_t)b * max_S + pos) * D + d;
    k_cache[kd] = __float2half(kv);
    v_cache[kd] = __float2half(vv);
}

// 4-Warp Split-KV Register-Resident Decode Attention for MusicGen (causal self-attn & text cross-attn!)
// Grid: (Sq, H, B), Block: (128, 1, 1). Token-major K/V: [B, max_Sk, H*Dh].
extern "C" __global__ void aud_mha_decode_f16(
    const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V,
    __half* __restrict__ Out,
    int B, int Sq, int Sk, int max_Sk, const int* __restrict__ d_step, int H, int Dh, int is_causal, float scale)
{
    int qi = (int)blockIdx.x, h = (int)blockIdx.y, b = (int)blockIdx.z;
    if (qi >= Sq || h >= H || b >= B) return;
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int D = H * Dh;
    const __half* qr = Q + ((size_t)b * Sq + qi) * D + h * Dh;
    const __half* kb = K + (size_t)b * max_Sk * D + h * Dh;
    const __half* vb = V + (size_t)b * max_Sk * D + h * Dh;
    __half* dst      = Out + ((size_t)b * Sq + qi) * D + h * Dh;

    int k_end = is_causal ? ((d_step ? *d_step : 0) + qi + 1) : Sk;
    constexpr float LOG2E = 1.4426950408889634f;
    float sc_log2 = scale * LOG2E;

    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_o[4 * 256];

    if (Dh == 64) {
        uint32_t qu = *reinterpret_cast<const uint32_t*>(qr + lane * 2);
        float2 qf = __half22float2(*reinterpret_cast<const __half2*>(&qu));
        float q0 = qf.x * sc_log2, q1 = qf.y * sc_log2;
        float a0 = 0.0f, a1 = 0.0f;
        float m_i = -INFINITY, l_i = 0.0f;
        for (int k = warp; k < k_end; k += 4) {
            uint32_t ku = tf_ld_cs_u32(kb + (size_t)k * D + lane * 2);
            float2 kf = __half22float2(*reinterpret_cast<const __half2*>(&ku));
            float dp = tf_warp_sum(fmaf(q0, kf.x, q1 * kf.y));
            float m_new = fmaxf(m_i, dp);
            float alpha = (m_i == -INFINITY) ? 0.0f : tf_ex2_ftz(fmaxf(m_i - m_new, -115.0f));
            float w = tf_ex2_ftz(fmaxf(dp - m_new, -115.0f));
            l_i = l_i * alpha + w;
            m_i = m_new;
            uint32_t vu = tf_ld_cs_u32(vb + (size_t)k * D + lane * 2);
            float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vu));
            a0 = fmaf(w, vf.x, a0 * alpha);
            a1 = fmaf(w, vf.y, a1 * alpha);
        }
        if (lane == 0) { sm_m[warp] = m_i; sm_l[warp] = l_i; }
        sm_o[warp * 64 + lane * 2 + 0] = a0;
        sm_o[warp * 64 + lane * 2 + 1] = a1;
        __syncthreads();
        if (warp == 0) {
            float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            float l_all = 0.0f, o0 = 0.0f, o1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (sm_l[w] > 0.0f) {
                    float f = tf_ex2_ftz(fmaxf(sm_m[w] - m_all, -115.0f));
                    l_all += sm_l[w] * f;
                    o0 = fmaf(sm_o[w * 64 + lane * 2 + 0], f, o0);
                    o1 = fmaf(sm_o[w * 64 + lane * 2 + 1], f, o1);
                }
            }
            float inv = 1.0f / fmaxf(l_all, 1e-20f);
            *reinterpret_cast<uint32_t*>(dst + lane * 2) = tf_pack_f32x2_to_f16x2(o0 * inv, o1 * inv);
        }
        return;
    }

    float rq[8], acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d = lane + j * 32;
        rq[j] = (d < Dh) ? (__half2float(qr[d]) * sc_log2) : 0.0f;
        acc[j] = 0.0f;
    }
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k = warp; k < k_end; k += 4) {
        const __half* kr = kb + (size_t)k * D;
        float dp = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d = lane + j * 32;
            if (d < Dh) dp = fmaf(rq[j], __half2float(kr[d]), dp);
        }
        dp = tf_warp_sum(dp);
        float m_new = fmaxf(m_i, dp);
        float alpha = (m_i == -INFINITY) ? 0.0f : tf_ex2_ftz(fmaxf(m_i - m_new, -115.0f));
        float w = tf_ex2_ftz(fmaxf(dp - m_new, -115.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        const __half* vr = vb + (size_t)k * D;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d = lane + j * 32;
            if (d < Dh) acc[j] = fmaf(w, __half2float(vr[d]), acc[j] * alpha);
        }
    }
    if (lane == 0) { sm_m[warp] = m_i; sm_l[warp] = l_i; }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d = lane + j * 32;
        if (d < Dh) sm_o[warp * 256 + d] = acc[j];
    }
    __syncthreads();
    if (warp == 0) {
        float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float l_all = 0.0f, fw[4];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            fw[w] = (sm_l[w] > 0.0f) ? tf_ex2_ftz(fmaxf(sm_m[w] - m_all, -115.0f)) : 0.0f;
            l_all += sm_l[w] * fw[w];
        }
        float inv = 1.0f / fmaxf(l_all, 1e-20f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d = lane + j * 32;
            if (d < Dh) {
                float o = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) o = fmaf(sm_o[w * 256 + d], fw[w], o);
                dst[d] = __float2half(o * inv);
            }
        }
    }
}

extern "C" __global__ void aud_mg_argmax_step_f32(
    const float* __restrict__ logits, int* __restrict__ cur_codes, int* __restrict__ hist,
    int B, int K, int V, int V_pad, const int* __restrict__ d_step, int max_steps)
{
    int bk = (int)blockIdx.x;
    if (bk >= B * K) return;
    int b = bk / K, k = bk - b * K;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const float* row = logits + ((size_t)b * K + k) * V_pad;
    float bv = -INFINITY; int bi = 0;
    for (int i = tid; i < V; i += tpg) if (row[i] > bv) { bv = row[i]; bi = i; }
    __shared__ float sv[32]; __shared__ int si[32];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        float m = sv[0]; int mi = si[0];
        for (int j = 1; j < nw; ++j) if (sv[j] > m || (sv[j] == m && si[j] < mi)) { m = sv[j]; mi = si[j]; }
        int step = *d_step;
        cur_codes[bk] = mi;
        hist[((size_t)b * max_steps + step) * K + k] = mi;
    }
}
