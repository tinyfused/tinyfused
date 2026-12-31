// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA Extended ASR Kernels (tf_asr_ext_cuda.cuh)
// Covers Package (8):
//   - mode 0 (CONFORMER_CTC): FastConformer (Parakeet CTC / Cohere 2.0 arbitrary dims)
//   - mode 1 (VOXTRAL): Whisper audio encoder + frame-stacking GELU projector + Mistral GQA RoPE decoder
//   - mode 2 (HF_WHISPER): Real Hugging Face WhisperEncoder / WhisperModel / WhisperForConditionalGeneration /
//       WhisperForAudioClassification with W4 decoder_attention_mask, cached cross-KV, and CUDA-graphed GPU greedy decode!
// Reuses shared tf_causal_lm_core.cuh for FA2, LayerNorm, QKV scatter, GEMV, and GQA decode.

#include "tf_causal_lm_core.cuh"

struct AsrConv1dParams { int B, T_in, T_out, C_in, C_out, K, stride, pad, groups, has_bias, act_type; };
struct AsrGluParams    { int M, D; };
struct AsrStackParams  { int B, T_in, T_out, D_in, k; };
struct AsrResAddParams { int M, D; float scale; int has_bias; };
struct AsrCtcParams    { int B, T, V; };
struct AsrCrossAttnParams { int B, S_q, T_enc, H, Dh; float scale; };
struct AsrCrossAttnSplitParams { int B, S_q, T_enc, H, splits; float scale; };
struct AsrWhisperGreedyParams { int B, V, prompt_len, max_total, eos_id, pad_id; };
// Beam search. A step has the rows of beam 0 of all windows, then those of beam 1 and so on: the prompt, which runs once per
// window, then fills the rows of beam 0.
constexpr int ASR_BEAMS = 5, ASR_BEAM_KEEP = 2 * ASR_BEAMS, ASR_BEAM_POSITIONS = 448;
struct AsrBeamParams { int B, beams, V, prompt_len, max_total, eos_id; };
// What the search knows of one window: the scores of the beams that go on, and the best finished texts with their score. A
// finished text ends at position `last` with `token`, and `from` is the beam it had at the position before.
struct AsrBeamState { float score[ASR_BEAMS], kept[ASR_BEAMS]; int last[ASR_BEAMS], token[ASR_BEAMS], from[ASR_BEAMS]; };

// =========================================================================
// 1. Existing Conformer / Voxtral Kernels (hardened with N4 grid-stride loops)
// =========================================================================

extern "C" __global__ void asr_conv1d_f32(
    const float* __restrict__ x,
    const float* __restrict__ w, // [C_out, C_in/groups, K]
    const float* __restrict__ b,
    float* __restrict__ out,
    AsrConv1dParams p)
{
    int c_out = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c_out >= p.C_out) return;
    int total_bt = p.B * p.T_out;
    int cin_g = p.C_in / p.groups;
    int g = c_out / (p.C_out / p.groups);
    int c_in_base = g * cin_g;
    const float* w_row = w + (size_t)c_out * cin_g * p.K;
    int gy_stride = (int)(gridDim.y * blockDim.y);

    for (int bt = (int)(blockIdx.y * blockDim.y + threadIdx.y); bt < total_bt; bt += gy_stride) {
        int bn = bt / p.T_out;
        int t = bt - bn * p.T_out;
        float acc = (p.has_bias && b) ? b[c_out] : 0.0f;
        for (int k = 0; k < p.K; ++k) {
            int ti = t * p.stride - p.pad + k;
            if (ti < 0 || ti >= p.T_in) continue;
            const float* xr = x + ((size_t)bn * p.T_in + ti) * p.C_in + c_in_base;
            for (int ci = 0; ci < cin_g; ++ci) {
                acc = fmaf(xr[ci], w_row[(size_t)ci * p.K + k], acc);
            }
        }
        if (p.act_type == 0) acc = acc * tf_sigmoidf(acc);      // SiLU
        else if (p.act_type == 1) acc = tf_geluf(acc);          // GELU
        else if (p.act_type == 3) acc = fmaxf(acc, 0.0f);       // ReLU
        out[(size_t)bt * p.C_out + c_out] = acc;
    }
}

extern "C" __global__ void asr_glu_f16_to_f32(
    const __half* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int has_bias,
    AsrGluParams p)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= p.D) return;
    int gy_stride = (int)(gridDim.y * blockDim.y);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < p.M; m += gy_stride) {
        size_t base = (size_t)m * (2 * p.D);
        float a = __half2float(x[base + d]) + (has_bias ? bias[d] : 0.0f);
        float g = __half2float(x[base + p.D + d]) + (has_bias ? bias[p.D + d] : 0.0f);
        out[(size_t)m * p.D + d] = a * tf_sigmoidf(g);
    }
}

extern "C" __global__ void asr_scaled_res_f32(
    float* __restrict__ res,
    const float* __restrict__ delta,
    const float* __restrict__ bias,
    AsrResAddParams p)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= p.D) return;
    float bv = (p.has_bias && bias) ? bias[d] : 0.0f;
    int gy_stride = (int)(gridDim.y * blockDim.y);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < p.M; m += gy_stride) {
        size_t idx = (size_t)m * p.D + d;
        res[idx] += p.scale * (delta[idx] + bv);
    }
}

extern "C" __global__ void asr_stack_frames_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    AsrStackParams p)
{
    int out_d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int D_out = p.k * p.D_in;
    if (out_d >= D_out) return;
    int total_bt = p.B * p.T_out;
    int j = out_d / p.D_in;
    int d = out_d - j * p.D_in;
    int gy_stride = (int)(gridDim.y * blockDim.y);
    for (int bt = (int)(blockIdx.y * blockDim.y + threadIdx.y); bt < total_bt; bt += gy_stride) {
        int b = bt / p.T_out;
        int t = bt - b * p.T_out;
        int ti = t * p.k + j;
        float v = (ti < p.T_in) ? src[((size_t)b * p.T_in + ti) * p.D_in + d] : 0.0f;
        dst[(size_t)bt * D_out + out_d] = __float2half(v);
    }
}

extern "C" __global__ void asr_add_pos_f32(
    float* __restrict__ x,
    const float* __restrict__ pos,
    int B, int T, int D, int max_pos)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    int total_bt = B * T;
    int gy_stride = (int)(gridDim.y * blockDim.y);
    for (int bt = (int)(blockIdx.y * blockDim.y + threadIdx.y); bt < total_bt; bt += gy_stride) {
        int t = bt % T;
        int tp = (t < max_pos) ? t : (max_pos - 1);
        x[(size_t)bt * D + d] += pos[(size_t)tp * D + d];
    }
}

extern "C" __global__ void asr_ctc_argmax_f32(
    const float* __restrict__ logits,
    int* __restrict__ out_ids,
    AsrCtcParams p)
{
    int bt = (int)blockIdx.x;
    if (bt >= p.B * p.T) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const float* row = logits + (size_t)bt * p.V;
    float bv = -INFINITY;
    int bi = 0;
    for (int i = tid; i < p.V; i += tpg) {
        if (row[i] > bv) { bv = row[i]; bi = i; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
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
        out_ids[bt] = mi;
    }
}

extern "C" __global__ void asr_pack_conv1d_w_f32_to_f16(
    const float* __restrict__ w_src, __half* __restrict__ w_dst, int C_out, int C_in, int K)
{
    size_t total = (size_t)C_out * C_in * K;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int k  = (int)(idx % (size_t)K);
    size_t t = idx / (size_t)K;
    int ci = (int)(t % (size_t)C_in);
    int co = (int)(t / (size_t)C_in);
    w_dst[(size_t)co * (K * C_in) + (size_t)k * C_in + ci] = __float2half(w_src[idx]);
}

extern "C" __global__ void asr_im2col1d_vec4_f32_to_f16(
    const float* __restrict__ x, __half* __restrict__ col,
    int B, int T_in, int T_out, int C_in, int K, int stride, int pad)
{
    int C4 = C_in >> 2;
    int K4 = K * C4;
    int k4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (k4 >= K4) return;
    int k  = k4 / C4;
    int c4 = k4 - k * C4;
    int M = B * T_out;
    int gy_stride = (int)(gridDim.y * blockDim.y);
    for (int bt = (int)(blockIdx.y * blockDim.y + threadIdx.y); bt < M; bt += gy_stride) {
        int bn = bt / T_out;
        int t  = bt - bn * T_out;
        int ti = t * stride - pad + k;
        uint2 out_v = make_uint2(0u, 0u);
        if (ti >= 0 && ti < T_in) {
            float4 v = reinterpret_cast<const float4*>(x + ((size_t)bn * T_in + ti) * C_in)[c4];
            out_v = tf_pack_float4_u2(v);
        }
        reinterpret_cast<uint2*>(col + (size_t)bt * (K * C_in))[k4] = out_v;
    }
}

extern "C" __global__ void asr_dwconv1d_vec4_f32(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ out, int B, int T, int D, int K, int pad, int has_bias, int act_type)
{
    int D4 = D >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= D4) return;
    int c = c4 << 2;
    int M = B * T;
    int gy_stride = (int)(gridDim.y * blockDim.y);
    const float* w0 = w + (size_t)(c + 0) * K;
    const float* w1 = w + (size_t)(c + 1) * K;
    const float* w2 = w + (size_t)(c + 2) * K;
    const float* w3 = w + (size_t)(c + 3) * K;
    float4 b_init = (has_bias && b) ? reinterpret_cast<const float4*>(b)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int bt = (int)(blockIdx.y * blockDim.y + threadIdx.y); bt < M; bt += gy_stride) {
        int bn = bt / T, t = bt - bn * T;
        float4 acc = b_init;
        for (int k = 0; k < K; ++k) {
            int ti = t - pad + k;
            if (ti < 0 || ti >= T) continue;
            float4 xv = reinterpret_cast<const float4*>(x + ((size_t)bn * T + ti) * D)[c4];
            acc.x = fmaf(xv.x, w0[k], acc.x);
            acc.y = fmaf(xv.y, w1[k], acc.y);
            acc.z = fmaf(xv.z, w2[k], acc.z);
            acc.w = fmaf(xv.w, w3[k], acc.w);
        }
        if (act_type == 0) {
            acc.x *= tf_sigmoidf(acc.x); acc.y *= tf_sigmoidf(acc.y);
            acc.z *= tf_sigmoidf(acc.z); acc.w *= tf_sigmoidf(acc.w);
        } else if (act_type == 1) {
            acc.x = tf_geluf(acc.x); acc.y = tf_geluf(acc.y);
            acc.z = tf_geluf(acc.z); acc.w = tf_geluf(acc.w);
        } else if (act_type == 3) {
            acc.x = fmaxf(acc.x, 0.0f); acc.y = fmaxf(acc.y, 0.0f);
            acc.z = fmaxf(acc.z, 0.0f); acc.w = fmaxf(acc.w, 0.0f);
        }
        reinterpret_cast<float4*>(out + (size_t)bt * D)[c4] = acc;
    }
}

extern "C" __global__ void asr_bias_act_vec4_f32(
    const float* __restrict__ in_x, const float* __restrict__ bias, float* __restrict__ out_x,
    int M, int D, int has_bias, int act_type)
{
    int D4 = D >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= D4) return;
    float4 bv = (has_bias && bias) ? reinterpret_cast<const float4*>(bias)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int gy_stride = (int)(gridDim.y * blockDim.y);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += gy_stride) {
        float4 v = reinterpret_cast<const float4*>(in_x + (size_t)m * D)[c4];
        v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
        if (act_type == 0) {
            v.x *= tf_sigmoidf(v.x); v.y *= tf_sigmoidf(v.y);
            v.z *= tf_sigmoidf(v.z); v.w *= tf_sigmoidf(v.w);
        } else if (act_type == 1) {
            v.x = tf_geluf(v.x); v.y = tf_geluf(v.y);
            v.z = tf_geluf(v.z); v.w = tf_geluf(v.w);
        } else if (act_type == 3) {
            v.x = fmaxf(v.x, 0.0f); v.y = fmaxf(v.y, 0.0f);
            v.z = fmaxf(v.z, 0.0f); v.w = fmaxf(v.w, 0.0f);
        }
        reinterpret_cast<float4*>(out_x + (size_t)m * D)[c4] = v;
    }
}

extern "C" __global__ void asr_scale_f32(const float* __restrict__ s, float* __restrict__ d, float sc, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) d[i] = s[i] * sc;
}

extern "C" __global__ void asr_f32_to_f16(const float* __restrict__ s, __half* __restrict__ d, int n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    if ((n & 3) == 0) {
        size_t n4 = (size_t)n >> 2;
        for (; i < n4; i += stride) {
            float4 v = reinterpret_cast<const float4*>(s)[i];
            reinterpret_cast<uint2*>(d)[i] = tf_pack_float4_u2(v);
        }
        return;
    }
    for (; i < (size_t)n; i += stride) d[i] = __float2half(s[i]);
}

extern "C" __global__ void asr_f16_to_f32(const __half* __restrict__ s, float* __restrict__ d, int n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    if ((n & 3) == 0) {
        size_t n4 = (size_t)n >> 2;
        for (; i < n4; i += stride) {
            uint2 u = reinterpret_cast<const uint2*>(s)[i];
            reinterpret_cast<float4*>(d)[i] = tf_unpack_half4_u2(u);
        }
        return;
    }
    for (; i < (size_t)n; i += stride) d[i] = __half2float(s[i]);
}

extern "C" __global__ void asr_slice_bias_f32(
    const float* __restrict__ src, const float* __restrict__ bias, float* __restrict__ dst,
    int M, int N, int N_pad, int has_bias)
{
    int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= N) return;
    float bv = (has_bias && bias) ? bias[n] : 0.0f;
    int gy_stride = (int)(gridDim.y * blockDim.y);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += gy_stride) {
        dst[(size_t)m * N + n] = src[(size_t)m * N_pad + n] + bv;
    }
}

extern "C" __global__ void asr_slice_bias_f32_to_f16(
    const float* __restrict__ src, const float* __restrict__ bias, __half* __restrict__ dst,
    int M, int N, int N_pad, int has_bias)
{
    int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= N) return;
    float bv = (has_bias && bias) ? bias[n] : 0.0f;
    int gy_stride = (int)(gridDim.y * blockDim.y);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += gy_stride) {
        dst[(size_t)m * N + n] = __float2half(src[(size_t)m * N_pad + n] + bv);
    }
}

extern "C" __global__ void asr_tok_embed_f32(
    const int* __restrict__ ids, const __half* __restrict__ tbl, float* __restrict__ out, int M, int D, int V)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    int gy_stride = (int)(gridDim.y * blockDim.y);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += gy_stride) {
        int t = ids[m];
        if (t < 0) t = 0;
        if (t >= V) t = V - 1;
        out[(size_t)m * D + d] = __half2float(tbl[(size_t)t * D + d]);
    }
}

// =========================================================================
// 2. Mode 2 (HF_WHISPER) Kernels: NCL->NTC, Exact erf-GELU, Decoder, Cross-Attn, Greedy
// =========================================================================

// Transpose HF Whisper input_features [B, C_mel, T_in] (FP16 or FP32) -> [B, T_in, C_mel] FP32
extern "C" __global__ void asr_ncl_to_ntc_f32(
    const float* __restrict__ src, float* __restrict__ dst, int B, int C, int T)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    int total_bt = B * T;
    int gy_stride = (int)(gridDim.y * blockDim.y);
    for (int bt = (int)(blockIdx.y * blockDim.y + threadIdx.y); bt < total_bt; bt += gy_stride) {
        int b = bt / T;
        int t = bt - b * T;
        dst[(size_t)bt * C + c] = src[((size_t)b * C + c) * T + t];
    }
}

extern "C" __global__ void asr_ncl_to_ntc_f16_to_f32(
    const __half* __restrict__ src, float* __restrict__ dst, int B, int C, int T)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    int total_bt = B * T;
    int gy_stride = (int)(gridDim.y * blockDim.y);
    for (int bt = (int)(blockIdx.y * blockDim.y + threadIdx.y); bt < total_bt; bt += gy_stride) {
        int b = bt / T;
        int t = bt - b * T;
        dst[(size_t)bt * C + c] = __half2float(src[((size_t)b * C + c) * T + t]);
    }
}

// GELU through the same erf approximation as tf_geluf, without its division and its branch, which keep the compiler from
// interleaving neighbouring values. The hardware reciprocal is exact to one unit in the last place, and for large |x| the
// exponential reaches zero by itself.
__device__ __forceinline__ float asr_geluf(float x) {
    const float u = x * 0.7071067811865475244f, a = fabsf(u);
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(fmaf(a, 0.3275911f, 1.0f)));
    const float p = r * fmaf(r, fmaf(r, fmaf(r, fmaf(r, 1.061405429f, -1.453152027f), 1.421413741f), -0.284496736f), 0.254829592f);
    // 1 + erf(u) is 2 - q for u >= 0 and q below, with q = p * exp(-u * u).
    const float q = p * tf_ex2_ftz(-1.4426950408889634f * a * a);
    return 0.5f * x * (x < 0.0f ? q : 2.0f - q);
}

// Fast 1D vectorized (8 halfs = 16B) in-place exact erf-GELU on FP16 tensor (N % 8 == 0)
extern "C" __global__ void asr_gelu_inplace_f16(__half* __restrict__ x, int M, int N) {
    size_t total8 = ((size_t)M * (size_t)N) >> 3;
    uint4* x8 = reinterpret_cast<uint4*>(x);
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total8; idx += stride) {
        uint4 u = x8[idx];
        float4 a = tf_unpack_half4_u2(make_uint2(u.x, u.y));
        float4 b = tf_unpack_half4_u2(make_uint2(u.z, u.w));
        uint2 oa = tf_pack_float4_u2(make_float4(asr_geluf(a.x), asr_geluf(a.y), asr_geluf(a.z), asr_geluf(a.w)));
        uint2 ob = tf_pack_float4_u2(make_float4(asr_geluf(b.x), asr_geluf(b.y), asr_geluf(b.z), asr_geluf(b.w)));
        x8[idx] = make_uint4(oa.x, oa.y, ob.x, ob.y);
    }
}

// x = gelu(x + b), exact erf form, in place on an [M, N] matrix (N % 8 == 0), 8 values per thread.
extern "C" __global__ void asr_bias_gelu_f16(__half* __restrict__ x, const float* __restrict__ b, int M, int N) {
    const size_t row8 = N >> 3, total8 = (size_t)M * row8, stride = (size_t)gridDim.x * blockDim.x;
    uint4* x8 = reinterpret_cast<uint4*>(x);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total8; i += stride) {
        const uint32_t c = (i >> 32) ? (uint32_t)(i % row8) : (uint32_t)i % (uint32_t)row8;
        const uint4 u = x8[i];
        const float4 p = tf_unpack_half4_u2(make_uint2(u.x, u.y)), q = tf_unpack_half4_u2(make_uint2(u.z, u.w));
        const float4 e = b4[2 * c], f = b4[2 * c + 1];
        const uint2 lo = tf_pack_float4_u2(make_float4(asr_geluf(p.x + e.x), asr_geluf(p.y + e.y), asr_geluf(p.z + e.z), asr_geluf(p.w + e.w)));
        const uint2 hi = tf_pack_float4_u2(make_float4(asr_geluf(q.x + f.x), asr_geluf(q.y + f.y), asr_geluf(q.z + f.z), asr_geluf(q.w + f.w)));
        x8[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
}

// LayerNorm of x + shift, one row per block, D % 4 == 0 and at most 16 values per thread. Writes FP16, and FP32 back to x if asked.
// blocked: y is in the blocked layout of tf_cuda_lean_gemm.cuh, for D % 128 == 0.
extern "C" __global__ void asr_shifted_norm_f16(
    float* __restrict__ x, const float* __restrict__ shift, const float* __restrict__ w, const float* __restrict__ b,
    __half* __restrict__ y, int write_f32, int M, int D, float eps, int blocked)
{
    const int row = (int)blockIdx.x, tid = (int)threadIdx.x, tpg = (int)blockDim.x, D4 = D >> 2;
    if (row >= M) return;
    float4* xr = reinterpret_cast<float4*>(x) + (size_t)row * D4;
    uint2* yr = reinterpret_cast<uint2*>(y) + (blocked ? (size_t)(row >> 6) * 16 * D + (row & 63) * 8 : (size_t)row * D4);
    const float4 *s4 = reinterpret_cast<const float4*>(shift), *w4 = reinterpret_cast<const float4*>(w), *b4 = reinterpret_cast<const float4*>(b);
    float4 v[4];
    float s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = tid + j * tpg;
        if (i >= D4) break;
        const float4 a = xr[i], s = s4[i];
        v[j] = make_float4(a.x + s.x, a.y + s.y, a.z + s.z, a.w + s.w);
        s1 += v[j].x + v[j].y + v[j].z + v[j].w;
        s2 += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
    }
    __shared__ float sums[2][8];
    s1 = tf_warp_sum(s1); s2 = tf_warp_sum(s2);
    if ((tid & 31) == 0) { sums[0][tid >> 5] = s1; sums[1][tid >> 5] = s2; }
    __syncthreads();
    s1 = s2 = 0.0f;
    for (int j = 0; j < tpg >> 5; ++j) { s1 += sums[0][j]; s2 += sums[1][j]; }
    const float mean = s1 / (float)D, inv = rsqrtf(fmaxf(s2 / (float)D - mean * mean, 0.0f) + eps);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = tid + j * tpg;
        if (i >= D4) break;
        const float4 g = w4[i], c = b4[i];
        const float4 o = make_float4((v[j].x - mean) * inv * g.x + c.x, (v[j].y - mean) * inv * g.y + c.y,
                                     (v[j].z - mean) * inv * g.z + c.z, (v[j].w - mean) * inv * g.w + c.w);
        if (write_f32) xr[i] = o;
        yr[blocked ? (i >> 5) * 2048 + ((i >> 3) & 3) * 512 + (i & 7) : i] = tf_pack_float4_u2(o);
    }
}

// x += delta + bias on the FP32 residual, then LayerNorm of it into FP16 y (and back into x if asked). One warp per row and four
// rows per block, so no barriers and no shared memory. The variance is taken in a second pass, which loses nothing to cancellation.
// D is a multiple of 128 and at most 1536. Grid: (ceil(M / 4), 1, 1), Block: (128, 1, 1).
// blocked & 1: delta, blocked & 2: y is in the blocked layout of tf_cuda_lean_gemm.cuh (a lane has columns 128 j + 4 lane + 0..3).
extern "C" __global__ void asr_res_norm_w1_f16(
    float* __restrict__ x, const __half* __restrict__ delta, const float* __restrict__ bias, const float* __restrict__ w,
    const float* __restrict__ b, __half* __restrict__ y, int write_f32, int M, int D, float eps, int blocked)
{
    constexpr int CH = 12;
    const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5), lane = (int)threadIdx.x & 31, n = D >> 7;
    if (row >= M) return;
    float4* xr = reinterpret_cast<float4*>(x) + (size_t)row * (D >> 2) + lane;
    const size_t in_rows = (size_t)row * (D >> 2) + lane, in_tiles = (size_t)(row >> 6) * 16 * D + (lane >> 3) * 512 + (row & 63) * 8 + (lane & 7);
    const int next_d = (blocked & 1) ? 2048 : 32, next_y = (blocked & 2) ? 2048 : 32;
    const uint2* dr = reinterpret_cast<const uint2*>(delta) + (delta ? ((blocked & 1) ? in_tiles : in_rows) : 0);
    uint2* yr = reinterpret_cast<uint2*>(y) + ((blocked & 2) ? in_tiles : in_rows);
    const float4 *a4 = reinterpret_cast<const float4*>(bias), *w4 = reinterpret_cast<const float4*>(w) + lane, *b4 = reinterpret_cast<const float4*>(b) + lane;
    float4 v[CH];
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < CH; ++j) {
        if (j >= n) break;
        v[j] = xr[j * 32];
        if (delta) {
            const float4 d = tf_unpack_half4_u2(dr[j * next_d]), e = a4[j * 32 + lane];
            v[j] = make_float4(v[j].x + (d.x + e.x), v[j].y + (d.y + e.y), v[j].z + (d.z + e.z), v[j].w + (d.w + e.w));
            if (!write_f32) xr[j * 32] = v[j];
        }
        s += v[j].x + v[j].y + v[j].z + v[j].w;
    }
    const float mean = tf_warp_sum(s) / (float)D;
    s = 0.0f;
    #pragma unroll
    for (int j = 0; j < CH; ++j) {
        if (j >= n) break;
        const float p = v[j].x - mean, q = v[j].y - mean, r = v[j].z - mean, t = v[j].w - mean;
        s += p * p + q * q + r * r + t * t;
    }
    const float inv = rsqrtf(tf_warp_sum(s) / (float)D + eps);
    #pragma unroll
    for (int j = 0; j < CH; ++j) {
        if (j >= n) break;
        const float4 g = w4[j * 32], c = b4[j * 32];
        const float4 o = make_float4((v[j].x - mean) * inv * g.x + c.x, (v[j].y - mean) * inv * g.y + c.y,
                                     (v[j].z - mean) * inv * g.z + c.z, (v[j].w - mean) * inv * g.w + c.w);
        if (write_f32) xr[j * 32] = o;
        yr[j * next_y] = tf_pack_float4_u2(o);
    }
}

#if TF_HAS_MMA_SM75
// Bidirectional FlashAttention for 64-wide heads straight from the [B, T, 3 * H * 64] product (Q | K | V per row,
// without bias), so no pass has to copy keys and values out first. Same scheme as aud_qkv_attn_hd64_f16.
// Bias: Q gets it when it is loaded. For K it adds the same number to all scores of a query, which the softmax ignores.
// For V it moves the weighted mean by itself, so it is added to the output.
// blocked: Out is in the blocked layout of tf_cuda_lean_gemm.cuh.
// Grid: (ceil(T / Q rows of a block), H, B), Block: (128 or 256, 1, 1).
// Tiles of 64 keys, two of them in shared memory (32 KB): one loads while the other is used. Its columns are swapped by row (XOR), so
// the threads of a warp never read the same bank twice. A block of 128 threads owns 64 query rows, one of 256 threads 128 rows.
__device__ __forceinline__ int asr_swz64(int r, int c8) {
    return (r << 6) | ((c8 ^ (r & 7)) << 3);
}

extern "C" __global__ void asr_qkv_attn_hd64_f16(
    const __half* __restrict__ QKV, const float* __restrict__ bias, __half* __restrict__ Out, int T, int H, float scale_e, int blocked)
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
            const int dst_off = asr_swz64(r, c8);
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
            const int dst_off = asr_swz64(r, c8);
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
        const size_t at = (size_t)blockIdx.z * T + rows[r];
        __half* dst = Out + pair + (blocked ? (at >> 6) * 64 * D + blockIdx.y * 4096 + (at & 63) * 32 : at * D + blockIdx.y * DH);
        const int next32 = blocked ? 2048 : 32;
        const float inv = 1.0f / fmaxf(denom[r], 1e-20f);
        #pragma unroll
        for (int j = 0; j < VC; ++j)
            *reinterpret_cast<uint32_t*>(dst + (j >> 2) * next32 + (j & 3) * 8) =
                tf_pack_f32x2_to_f16x2(acc[j][2 * r] * inv + vb[j * 8], acc[j][2 * r + 1] * inv + vb[j * 8 + 1]);
    }
}
#endif

// Whisper Decoder Embedding: out[b, s, d] = tok_emb[id, d] * emb_scale + pos_emb[step_off + s, d]
// Supports static step_offset OR GPU-side const int* d_step (CUDA Graph capturable!).
extern "C" __global__ void asr_whisper_dec_embed_f32(
    const int* __restrict__ ids,
    const __half* __restrict__ tok_emb,
    const float* __restrict__ pos_emb,
    const int* __restrict__ d_step,
    float* __restrict__ out,
    int B, int S, int D, int V, int max_pos, int step_offset, float emb_scale)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    int total_bs = B * S;
    int off = d_step ? *d_step : step_offset;
    int gy_stride = (int)(gridDim.y * blockDim.y);
    for (int bs = (int)(blockIdx.y * blockDim.y + threadIdx.y); bs < total_bs; bs += gy_stride) {
        int s = bs % S;
        int tok = ids[bs];
        if (tok < 0) tok = 0;
        if (tok >= V) tok = V - 1;
        int pos = off + s;
        if (pos >= max_pos) pos = max_pos - 1;
        out[(size_t)bs * D + d] = __half2float(tok_emb[(size_t)tok * D + d]) * emb_scale + pos_emb[(size_t)pos * D + d];
    }
}

// W4 Masked Causal Self-Attention for Decoder Prefill with decoder_attention_mask[B, S] (1 warp per (b, h, q))
// Grid: (S, H, B), Block: (32, 1, 1)
extern "C" __global__ void asr_causal_mask_attn_f16(
    const __half* __restrict__ QKV,     // [B*S, 3*D] FP16 (Q already biased)
    const __half* __restrict__ k_cache, // [B, H, kv_max, Dh] FP16
    const __half* __restrict__ v_cache, // [B, H, kv_max, Dh] FP16
    const int* __restrict__ dec_mask,   // [B, S] int32 (1=keep, 0=pad)
    __half* __restrict__ Out,           // [B*S, D] FP16
    ClmAttnParams p)
{
    int q_idx = (int)blockIdx.x;
    int h     = (int)blockIdx.y;
    int b     = (int)blockIdx.z;
    if (q_idx >= p.S_q || h >= p.H || b >= p.B) return;

    int lane = (int)threadIdx.x;
    int D = p.H * p.Dh;
    int qkv_stride = 3 * D;
    const __half* q_ptr = QKV + ((size_t)b * p.S_q + q_idx) * qkv_stride + h * p.Dh;
    const __half* kb = k_cache + ((size_t)b * p.H + h) * p.kv_max_steps * p.Dh;
    const __half* vb = v_cache + ((size_t)b * p.H + h) * p.kv_max_steps * p.Dh;
    const int* m_row = dec_mask ? (dec_mask + (size_t)b * p.S_k) : nullptr;

    float q_reg[8] = {};
    float acc[8] = {};
    int nd = (p.Dh + 31) >> 5;
    if (nd > 8) nd = 8;
    for (int i = 0; i < nd; ++i) {
        int d = lane + i * 32;
        if (d < p.Dh) q_reg[i] = __half2float(q_ptr[d]) * p.scale;
    }

    int k_end = min(p.S_k, p.step_offset + q_idx + 1);
    float m_i = -INFINITY, l_i = 0.0f;
    for (int j = 0; j < k_end; ++j) {
        if (m_row && m_row[j] == 0) continue;
        const __half* kp = kb + (size_t)j * p.Dh;
        float dp = 0.0f;
        for (int i = 0; i < nd; ++i) {
            int d = lane + i * 32;
            if (d < p.Dh) dp = fmaf(q_reg[i], __half2float(kp[d]), dp);
        }
        float sc = tf_warp_sum(dp);
        float m_new = fmaxf(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : __expf(fmaxf(m_i - m_new, -80.0f));
        float w = __expf(fmaxf(sc - m_new, -80.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        const __half* vp = vb + (size_t)j * p.Dh;
        for (int i = 0; i < nd; ++i) {
            int d = lane + i * 32;
            if (d < p.Dh) acc[i] = fmaf(w, __half2float(vp[d]), acc[i] * alpha);
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    __half* dst = Out + ((size_t)b * p.S_q + q_idx) * D + h * p.Dh;
    for (int i = 0; i < nd; ++i) {
        int d = lane + i * 32;
        if (d < p.Dh) dst[d] = __float2half(acc[i] * inv_l);
    }
}

// Scatter Cross-Attention KV [B*T_enc, 2*D] FP16 + FP32 bias -> k_cache, v_cache [B, H, T_enc, Dh] FP16
// Grid: (B * T_enc, 2 * H, 1), Block: (32, 1, 1)
extern "C" __global__ void asr_cross_kv_scatter_f16(
    const __half* __restrict__ KV,      // [B*T_enc, 2*D]
    const float* __restrict__ kv_bias,  // [2*D] (K slice zeros, V slice bias)
    __half* __restrict__ k_cache,       // [B, H, T_enc, Dh]
    __half* __restrict__ v_cache,       // [B, H, T_enc, Dh]
    int B, int T_enc, int H, int Dh)
{
    int bt = (int)blockIdx.x;
    int slot = (int)blockIdx.y;
    if (bt >= B * T_enc || slot >= 2 * H) return;
    int b = bt / T_enc;
    int t = bt - b * T_enc;
    int lane = (int)threadIdx.x;
    int D = H * Dh;
    const __half* src = KV + (size_t)bt * (2 * D) + slot * Dh;
    const float* bp = kv_bias ? (kv_bias + slot * Dh) : nullptr;
    bool is_k = (slot < H);
    int h = is_k ? slot : (slot - H);
    __half* dst = (is_k ? k_cache : v_cache) + (((size_t)b * H + h) * T_enc + t) * Dh;
    for (int d = lane; d < Dh; d += 32) {
        float v = __half2float(src[d]) + (bp ? bp[d] : 0.0f);
        dst[d] = __float2half(v);
    }
}

// 4-Warp Split-KV Register-Resident Cross-Attention (contiguous Q [B, S_q, D] + bias, cached K/V [B, H, T_enc, Dh])
// Grid: (S_q, H, B), Block: (128, 1, 1) — ideal for Whisper T_enc=1500 both at S_q=1 decode and S_q>1 prefill!
extern "C" __global__ void asr_cross_attn_f16(
    const __half* __restrict__ Q,        // [B*S_q, D]
    const float* __restrict__ q_bias,    // [D] or nullptr
    const __half* __restrict__ k_cache,  // [B, H, T_enc, Dh]
    const __half* __restrict__ v_cache,  // [B, H, T_enc, Dh]
    __half* __restrict__ Out,            // [B*S_q, D]
    AsrCrossAttnParams p)
{
    int q_idx = (int)blockIdx.x;
    int h     = (int)blockIdx.y;
    int b     = (int)blockIdx.z;
    if (q_idx >= p.S_q || h >= p.H || b >= p.B) return;

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int D = p.H * p.Dh;
    const __half* q_ptr = Q + ((size_t)b * p.S_q + q_idx) * D + h * p.Dh;
    const float* qb = q_bias ? (q_bias + h * p.Dh) : nullptr;
    const __half* kb = k_cache + ((size_t)b * p.H + h) * p.T_enc * p.Dh;
    const __half* vb = v_cache + ((size_t)b * p.H + h) * p.T_enc * p.Dh;

    float q_reg[8] = {};
    float acc[8] = {};
    int nd = (p.Dh + 31) >> 5;
    if (nd > 8) nd = 8;
    for (int i = 0; i < nd; ++i) {
        int d = lane + i * 32;
        if (d < p.Dh) q_reg[i] = (__half2float(q_ptr[d]) + (qb ? qb[d] : 0.0f)) * p.scale;
    }

    float m_w = -INFINITY, l_w = 0.0f;
    for (int j = warp; j < p.T_enc; j += 4) {
        const __half* kp = kb + (size_t)j * p.Dh;
        float dp = 0.0f;
        for (int i = 0; i < nd; ++i) {
            int d = lane + i * 32;
            if (d < p.Dh) dp = fmaf(q_reg[i], __half2float(kp[d]), dp);
        }
        float sc = tf_warp_sum(dp);
        float m_new = fmaxf(m_w, sc);
        float alpha = (m_w == -INFINITY) ? 0.0f : __expf(fmaxf(m_w - m_new, -80.0f));
        float w = __expf(fmaxf(sc - m_new, -80.0f));
        l_w = l_w * alpha + w;
        m_w = m_new;
        const __half* vp = vb + (size_t)j * p.Dh;
        for (int i = 0; i < nd; ++i) {
            int d = lane + i * 32;
            if (d < p.Dh) acc[i] = fmaf(w, __half2float(vp[d]), acc[i] * alpha);
        }
    }

    __shared__ float s_m[4], s_l[4];
    __shared__ float s_acc[4][256];
    if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
    for (int i = 0; i < nd; ++i) {
        int d = lane + i * 32;
        if (d < p.Dh) s_acc[warp][d] = acc[i];
    }
    __syncthreads();

    if (warp == 0) {
        float mg = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float w0 = (s_m[0] > -INFINITY) ? __expf(fmaxf(s_m[0] - mg, -80.0f)) : 0.0f;
        float w1 = (s_m[1] > -INFINITY) ? __expf(fmaxf(s_m[1] - mg, -80.0f)) : 0.0f;
        float w2 = (s_m[2] > -INFINITY) ? __expf(fmaxf(s_m[2] - mg, -80.0f)) : 0.0f;
        float w3 = (s_m[3] > -INFINITY) ? __expf(fmaxf(s_m[3] - mg, -80.0f)) : 0.0f;
        float lg = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
        float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        __half* dst = Out + ((size_t)b * p.S_q + q_idx) * D + h * p.Dh;
        for (int i = 0; i < nd; ++i) {
            int d = lane + i * 32;
            if (d < p.Dh) {
                float v = (w0 * s_acc[0][d] + w1 * s_acc[1][d] + w2 * s_acc[2][d] + w3 * s_acc[3][d]) * inv_l;
                dst[d] = __float2half(v);
            }
        }
    }
}

// FlashDecoding Split-KV Cross-Attention (Dh == 64): saturates all SMs at B=1 S_q=1 decode!
// Stage 1: Grid = (B * S_q, H, splits), Block = (128, 1, 1) (4 warps; 32 lanes x half2 = 64 dims in 1 coalesced 128B load).
// Writes FP32 partial [acc[64], m_split, l_split] (66 floats, 8-byte aligned) into caller scratch (reuses idle d_mlp_in).
extern "C" __global__ void asr_cross_attn_splitk_dh64_f16(
    const __half* __restrict__ Q,        // [B*S_q, H*64]
    const float* __restrict__ q_bias,    // [H*64] or nullptr
    const __half* __restrict__ k_cache,  // [B, H, T_enc, 64]
    const __half* __restrict__ v_cache,  // [B, H, T_enc, 64]
    float* __restrict__ partial,         // [B*S_q, H, splits, 66]
    const int* __restrict__ finished,    // [B] or nullptr: windows whose text has ended, their keys and values stay unread
    AsrCrossAttnSplitParams p)
{
    int bq = (int)blockIdx.x;
    int h  = (int)blockIdx.y;
    int sp = (int)blockIdx.z;
    if (bq >= p.B * p.S_q || h >= p.H || sp >= p.splits) return;

    int b    = bq / p.S_q;
    int tid  = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int D    = p.H * 64;

    const __half* q_ptr = Q + (size_t)bq * D + h * 64;
    const float* qb = q_bias ? (q_bias + h * 64) : nullptr;
    const __half* kb = k_cache + ((size_t)b * p.H + h) * p.T_enc * 64;
    const __half* vb = v_cache + ((size_t)b * p.H + h) * p.T_enc * 64;

    float2 qf = __half22float2(reinterpret_cast<const __half2*>(q_ptr)[lane]);
    if (qb) {
        float2 bf = reinterpret_cast<const float2*>(qb)[lane];
        qf.x += bf.x;
        qf.y += bf.y;
    }
    qf.x *= p.scale;
    qf.y *= p.scale;

    int j_start = (int)(((int64_t)sp * p.T_enc) / p.splits);
    int j_end   = (int)(((int64_t)(sp + 1) * p.T_enc) / p.splits);
    if (finished && finished[b]) j_end = j_start;  // the sum of nothing is zero, and the row's token is the pad anyway

    float m_w = -INFINITY, l_w = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j = j_start + warp; j < j_end; j += 4) {
        float2 kf = __half22float2(reinterpret_cast<const __half2*>(kb + (size_t)j * 64)[lane]);
        float dp = fmaf(qf.x, kf.x, qf.y * kf.y);
        float sc = tf_warp_sum(dp);
        float m_new = fmaxf(m_w, sc);
        float alpha = (m_w == -INFINITY) ? 0.0f : __expf(fmaxf(m_w - m_new, -80.0f));
        float w = __expf(fmaxf(sc - m_new, -80.0f));
        l_w = l_w * alpha + w;
        m_w = m_new;
        float2 vf = __half22float2(reinterpret_cast<const __half2*>(vb + (size_t)j * 64)[lane]);
        acc0 = fmaf(w, vf.x, acc0 * alpha);
        acc1 = fmaf(w, vf.y, acc1 * alpha);
    }

    __shared__ float s_m[4], s_l[4];
    __shared__ float2 s_acc[4][32];
    if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
    s_acc[warp][lane] = make_float2(acc0, acc1);
    __syncthreads();

    if (warp == 0) {
        float mg = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float w0 = (s_m[0] > -INFINITY) ? __expf(fmaxf(s_m[0] - mg, -80.0f)) : 0.0f;
        float w1 = (s_m[1] > -INFINITY) ? __expf(fmaxf(s_m[1] - mg, -80.0f)) : 0.0f;
        float w2 = (s_m[2] > -INFINITY) ? __expf(fmaxf(s_m[2] - mg, -80.0f)) : 0.0f;
        float w3 = (s_m[3] > -INFINITY) ? __expf(fmaxf(s_m[3] - mg, -80.0f)) : 0.0f;
        float lg = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
        float2 a0 = s_acc[0][lane], a1 = s_acc[1][lane], a2 = s_acc[2][lane], a3 = s_acc[3][lane];
        float o0 = w0 * a0.x + w1 * a1.x + w2 * a2.x + w3 * a3.x;
        float o1 = w0 * a0.y + w1 * a1.y + w2 * a2.y + w3 * a3.y;
        float* dst = partial + (((size_t)bq * p.H + h) * p.splits + sp) * 66;
        reinterpret_cast<float2*>(dst)[lane] = make_float2(o0, o1);
        if (lane == 0) { dst[64] = mg; dst[65] = lg; }
    }
}

// Stage 2: Exact FP32 online-softmax reduction across splits <= 32 (zero SMEM, 1 warp per (b, q, h)).
// Grid = (B * S_q, H, 1), Block = (32, 1, 1).
extern "C" __global__ void asr_cross_attn_reduce_dh64_f16(
    const float* __restrict__ partial, // [B*S_q, H, splits, 66]
    __half* __restrict__ Out,          // [B*S_q, H*64]
    AsrCrossAttnSplitParams p)
{
    int bq = (int)blockIdx.x;
    int h  = (int)blockIdx.y;
    if (bq >= p.B * p.S_q || h >= p.H) return;

    int lane = (int)threadIdx.x;
    const float* base = partial + ((size_t)bq * p.H + h) * p.splits * 66;

    float ms = (lane < p.splits) ? base[(size_t)lane * 66 + 64] : -INFINITY;
    float ls = (lane < p.splits) ? base[(size_t)lane * 66 + 65] : 0.0f;
    float mg = ms;
    for (int off = 16; off > 0; off >>= 1) mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, off));
    float ws = (lane < p.splits && ms > -INFINITY) ? __expf(fmaxf(ms - mg, -80.0f)) : 0.0f;
    float lg = tf_warp_sum(ws * ls);
    float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;

    float o0 = 0.0f, o1 = 0.0f;
    for (int s = 0; s < p.splits; ++s) {
        float w = __shfl_sync(0xffffffffu, ws, s);
        float2 v = reinterpret_cast<const float2*>(base + (size_t)s * 66)[lane];
        o0 = fmaf(w, v.x, o0);
        o1 = fmaf(w, v.y, o1);
    }

    __half* dst = Out + (size_t)bq * (p.H * 64) + h * 64;
    reinterpret_cast<__half2*>(dst)[lane] = __floats2half2_rn(o0 * inv_l, o1 * inv_l);
}

// WhisperForAudioClassification mean pool: [B, T, D] FP32 -> [B, D] FP16
extern "C" __global__ void asr_mean_pool_f32_to_f16(
    const float* __restrict__ src, __half* __restrict__ dst, int B, int T, int D)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int b = (int)blockIdx.y;
    if (d >= D || b >= B) return;
    const float* base = src + (size_t)b * T * D + d;
    float sum = 0.0f;
    for (int t = 0; t < T; ++t) sum += base[(size_t)t * D];
    dst[(size_t)b * D + d] = __float2half(sum / (float)T);
}

// The same mean with the classifier behind it, in two kernels that keep the pooled vector in FP32. First every block adds up its
// share of the rows [B, T, D] into sums [B, parts, D]. Grid: (parts, B, 1), Block: (64, 1, 1), D % 4 == 0.
extern "C" __global__ void asr_pool_rows_f32(const float* __restrict__ src, float* __restrict__ sums, int T, int D, int parts)
{
    const int part = (int)blockIdx.x, b = (int)blockIdx.y, D4 = D >> 2;
    const int from = (int)((int64_t)part * T / parts), to = (int)((int64_t)(part + 1) * T / parts);
    const float4* x = reinterpret_cast<const float4*>(src) + (size_t)b * T * D4;
    for (int i = (int)threadIdx.x; i < D4; i += 64) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int t = from; t < to; ++t) {
            const float4 v = x[(size_t)t * D4 + i];
            s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
        }
        reinterpret_cast<float4*>(sums)[((size_t)b * parts + part) * D4 + i] = s;
    }
}

// Then logits [B, N] = mean @ W^T + bias, one label per warp. W is [N, D] in FP16 and D % 8 == 0.
// Grid: (ceil(N / 4), B, 1), Block: (128, 1, 1), shared memory: D floats.
extern "C" __global__ void asr_pool_head(
    const float* __restrict__ sums, const __half* __restrict__ W, const float* __restrict__ bias, void* __restrict__ logits,
    int T, int D, int parts, int N, int out_is_f16)
{
    extern __shared__ __align__(16) float4 mean[];
    const int b = (int)blockIdx.y, n = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5), lane = (int)threadIdx.x & 31, D4 = D >> 2;
    const float inv = 1.0f / (float)T;
    for (int i = (int)threadIdx.x; i < D4; i += 128) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int p = 0; p < parts; ++p) {
            const float4 v = reinterpret_cast<const float4*>(sums)[((size_t)b * parts + p) * D4 + i];
            s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
        }
        mean[i] = make_float4(s.x * inv, s.y * inv, s.z * inv, s.w * inv);
    }
    __syncthreads();
    if (n >= N) return;
    float v = 0.0f;
    for (int i = lane; i < (D >> 3); i += 32) {
        const uint4 w = reinterpret_cast<const uint4*>(W + (size_t)n * D)[i];
        v += tf_dot4(tf_unpack_half4_u2(make_uint2(w.x, w.y)), mean[2 * i]) + tf_dot4(tf_unpack_half4_u2(make_uint2(w.z, w.w)), mean[2 * i + 1]);
    }
    v = tf_warp_sum(v) + bias[n];
    if (lane != 0) return;
    if (out_is_f16) static_cast<__half*>(logits)[(size_t)b * N + n] = __float2half(v);
    else static_cast<float*>(logits)[(size_t)b * N + n] = v;
}

// =========================================================================
// 3. GPU-Side Whisper Greedy Decode (Exact suppress_tokens & begin_suppress_tokens)
// =========================================================================

extern "C" __global__ void asr_whisper_greedy_init(
    const int* __restrict__ prompt_ids, // [B, prompt_len]
    int* __restrict__ out_ids,          // [B, max_total]
    int* __restrict__ cur_tok,          // [B]
    int* __restrict__ finished,         // [B]
    int* __restrict__ d_step,           // [1] = prompt_len - 1 (last prefilled pos)
    int* __restrict__ d_all_done,       // [1] = 0
    int* __restrict__ d_done_len,       // [1] = 0
    AsrWhisperGreedyParams p)
{
    int b = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= p.B) return;
    for (int i = 0; i < p.prompt_len; ++i) {
        out_ids[(size_t)b * p.max_total + i] = prompt_ids[(size_t)b * p.prompt_len + i];
    }
    cur_tok[b] = prompt_ids[(size_t)b * p.prompt_len + (p.prompt_len - 1)];
    finished[b] = 0;
    if (b == 0) {
        *d_step = p.prompt_len - 1;
        *d_all_done = 0;
        *d_done_len = p.prompt_len;
    }
}

// Gather last prompt token per batch row: [B, S, D] FP16 -> [B, D] FP16
extern "C" __global__ void asr_gather_last_tok_f16(
    const __half* __restrict__ src, __half* __restrict__ dst, int B, int S, int D)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int b = (int)blockIdx.y;
    if (d >= D || b >= B) return;
    dst[(size_t)b * D + d] = src[((size_t)b * S + (S - 1)) * D + d];
}

// =========================================================================
// 4. Fused kernels of one Whisper decoder step (at most 4 rows, 64-wide heads)
// =========================================================================
// A step reads all decoder weights once, so it is bound by DRAM. Every separate small kernel (LayerNorm, scatter into the
// cache, activation, reduction over splits, argmax) is time in which no weights move. These kernels do that work beside the reads.

// LayerNorm of one row X (FP32), then X @ W^T + bias. MODE 0: FP16 result. MODE 1: Q | K | V, where K and V go straight into
// the cache at position *d_step. MODE 2: exact GELU of the result.
// Every block normalizes its own copy of the row into shared memory while its weights are on their way. That is worth it for
// one row only: with more rows the repeated LayerNorm costs more than a separate kernel.
// Grid: (ceil(N / 4), 1, 1), Block: (128, 1, 1), shared memory: K floats. K is a multiple of 8 and at most 1536.
template <int MODE>
__device__ __forceinline__ void asr_dec_ln_gemv_impl(
    const float* __restrict__ X, const float* __restrict__ ln_w, const float* __restrict__ ln_b,
    const __half* __restrict__ W, const float* __restrict__ bias, __half* __restrict__ Y,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache, const int* __restrict__ d_step,
    int N, int K, int max_steps, float eps)
{
    constexpr int CH = 6; // 6 loads of 8 weights per lane reach 1536 columns
    extern __shared__ __align__(16) float4 xs[];
    __shared__ float sums[4], squares[4];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, K4 = K >> 2, K8 = K >> 3;
    const int n = (int)blockIdx.x * 4 + warp;
    uint4 w[CH];
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)n * K) + lane;
    #pragma unroll
    for (int c = 0; c < CH; ++c)
        if (n < N && c * 32 + lane < K8) w[c] = tf_ld_cs_u4(wr + c * 32);

    float s = 0.0f;
    for (int i = tid; i < K4; i += 128) {
        const float4 a = reinterpret_cast<const float4*>(X)[i];
        xs[i] = a;
        s += a.x + a.y + a.z + a.w;
    }
    s = tf_warp_sum(s);
    if (lane == 0) sums[warp] = s;
    __syncthreads();
    const float mean = (sums[0] + sums[1] + sums[2] + sums[3]) / (float)K;
    s = 0.0f;
    for (int i = tid; i < K4; i += 128) {
        const float4 a = xs[i];
        const float p = a.x - mean, q = a.y - mean, r = a.z - mean, t = a.w - mean;
        s += p * p + q * q + r * r + t * t;
    }
    s = tf_warp_sum(s);
    if (lane == 0) squares[warp] = s;
    __syncthreads();
    const float inv = rsqrtf((squares[0] + squares[1] + squares[2] + squares[3]) / (float)K + eps);
    for (int i = tid; i < K4; i += 128) {
        const float4 a = xs[i], g = reinterpret_cast<const float4*>(ln_w)[i], c = reinterpret_cast<const float4*>(ln_b)[i];
        xs[i] = make_float4((a.x - mean) * inv * g.x + c.x, (a.y - mean) * inv * g.y + c.y,
                            (a.z - mean) * inv * g.z + c.z, (a.w - mean) * inv * g.w + c.w);
    }
    __syncthreads();
    if (n >= N) return;

    float v = 0.0f;
    #pragma unroll
    for (int c = 0; c < CH; ++c) {
        const int at = c * 32 + lane;
        if (at < K8) v += tf_dot4(tf_unpack_half4_u2(make_uint2(w[c].x, w[c].y)), xs[2 * at])
                        + tf_dot4(tf_unpack_half4_u2(make_uint2(w[c].z, w[c].w)), xs[2 * at + 1]);
    }
    v = tf_warp_sum(v);
    if (lane != 0) return;
    v += bias[n];
    if (MODE == 2) v = tf_geluf(v);
    const int D = N / 3;
    if (MODE == 1 && n >= D) {
        const int d = (n - D) % D;
        (n < 2 * D ? k_cache : v_cache)[((size_t)(d >> 6) * max_steps + *d_step) * 64 + (d & 63)] = __float2half(v);
    } else {
        Y[n] = __float2half(v);
    }
}

extern "C" __global__ void asr_dec_ln_q_f16(
    const float* X, const float* ln_w, const float* ln_b, const __half* W, const float* bias, __half* Y,
    __half* k_cache, __half* v_cache, const int* d_step, int N, int K, int max_steps, float eps)
{
    asr_dec_ln_gemv_impl<0>(X, ln_w, ln_b, W, bias, Y, k_cache, v_cache, d_step, N, K, max_steps, eps);
}
extern "C" __global__ void asr_dec_ln_qkv_f16(
    const float* X, const float* ln_w, const float* ln_b, const __half* W, const float* bias, __half* Y,
    __half* k_cache, __half* v_cache, const int* d_step, int N, int K, int max_steps, float eps)
{
    asr_dec_ln_gemv_impl<1>(X, ln_w, ln_b, W, bias, Y, k_cache, v_cache, d_step, N, K, max_steps, eps);
}
extern "C" __global__ void asr_dec_ln_fc1_f16(
    const float* X, const float* ln_w, const float* ln_b, const __half* W, const float* bias, __half* Y,
    __half* k_cache, __half* v_cache, const int* d_step, int N, int K, int max_steps, float eps)
{
    asr_dec_ln_gemv_impl<2>(X, ln_w, ln_b, W, bias, Y, k_cache, v_cache, d_step, N, K, max_steps, eps);
}

// Attention of one query per row over cached keys and values [M, H, T, 64], split over blocks. The last block of a head to
// finish adds up the splits, so no second kernel is needed. `arrived` holds one zero per head before and after the kernel.
// `len` keys are read, or *d_step + 1 when d_step is given. Four keys per warp are in flight, because one at a time waits for L2.
// stream = 1 marks the cache lines evict-first, for keys and values that do not fit in L2. Those that fit stay there from step to step.
// `partial` keeps 96 floats per split: a head must not share a cache line with another head, which a core may already hold.
// In a beam search `beam_of` [windows, beams, positions] names the beam whose row holds the keys of an earlier position, so that
// no cache is copied when beams change places.
// Grid: (M * H, splits <= 32, 1), Block: (128, 1, 1).
template <bool BEAMS>
__device__ __forceinline__ void asr_dec_attn_impl(
    const __half* __restrict__ Q, const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    float* __restrict__ partial, int* __restrict__ arrived, __half* __restrict__ Out,
    const int* __restrict__ d_step, const int* __restrict__ finished, int q_stride, int H, int T, int len, int splits, int stream,
    float scale, const uint8_t* __restrict__ beam_of, int windows, int beams)
{
    constexpr int U = 4;
    const int mh = (int)blockIdx.x, sp = (int)blockIdx.y, m = mh / H, h = mh - m * H;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (d_step) len = *d_step + 1;
    if (finished[m]) len = 0;  // the text of this window has ended: its token is the pad whatever comes out here
    float2 q = __half22float2(reinterpret_cast<const __half2*>(Q + (size_t)m * q_stride + h * 64)[lane]);
    q.x *= scale; q.y *= scale;
    const int own = BEAMS ? (m % windows) * H + h : mh;
    const uint32_t* kb = reinterpret_cast<const uint32_t*>(k_cache + (size_t)own * T * 64) + lane;
    const uint32_t* vb = reinterpret_cast<const uint32_t*>(v_cache + (size_t)own * T * 64) + lane;
    if (BEAMS) beam_of += (size_t)((m % windows) * beams + m / windows) * ASR_BEAM_POSITIONS;
    const size_t next_beam = (size_t)windows * H * T; // positions from the row of one beam to that of the next
    const int from = (int)((int64_t)sp * len / splits), to = (int)((int64_t)(sp + 1) * len / splits);

    float top = -INFINITY, sum = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (int j = from + warp; j < to; j += 4 * U) {
        uint32_t ku[U], vu[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const int key = min(j + 4 * u, to - 1);
            const size_t t = BEAMS ? key + beam_of[key] * next_beam : key;
            ku[u] = stream ? tf_ld_cs_u32(kb + t * 32) : kb[t * 32];
            vu[u] = stream ? tf_ld_cs_u32(vb + t * 32) : vb[t * 32];
        }
        float s[U], now = top;
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const float2 k = __half22float2(*reinterpret_cast<const __half2*>(&ku[u]));
            s[u] = tf_warp_sum(fmaf(q.x, k.x, q.y * k.y));
            if (j + 4 * u >= to) s[u] = -INFINITY;
            now = fmaxf(now, s[u]);
        }
        const float shrink = (top == -INFINITY) ? 0.0f : __expf(fmaxf(top - now, -80.0f));
        sum *= shrink; a0 *= shrink; a1 *= shrink;
        top = now;
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (j + 4 * u >= to) break;
            const float p = __expf(fmaxf(s[u] - now, -80.0f));
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&vu[u]));
            sum += p;
            a0 = fmaf(p, v.x, a0);
            a1 = fmaf(p, v.y, a1);
        }
    }

    __shared__ float s_top[4], s_sum[4];
    __shared__ float2 s_acc[4][32];
    if (lane == 0) { s_top[warp] = top; s_sum[warp] = sum; }
    s_acc[warp][lane] = make_float2(a0, a1);
    __syncthreads();
    if (warp != 0) return;

    float* part = partial + (size_t)mh * splits * 96;
    {
        const float g = fmaxf(fmaxf(s_top[0], s_top[1]), fmaxf(s_top[2], s_top[3]));
        float l = 0.0f, o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float c = (s_top[i] > -INFINITY) ? __expf(fmaxf(s_top[i] - g, -80.0f)) : 0.0f;
            l = fmaf(c, s_sum[i], l);
            o0 = fmaf(c, s_acc[i][lane].x, o0);
            o1 = fmaf(c, s_acc[i][lane].y, o1);
        }
        reinterpret_cast<float2*>(part + sp * 96)[lane] = make_float2(o0, o1);
        if (lane == 0) *reinterpret_cast<float2*>(part + sp * 96 + 64) = make_float2(g, l);
    }
    __threadfence();
    int before = 0;
    __syncwarp();
    if (lane == 0) before = atomicAdd(arrived + mh, 1);
    if (__shfl_sync(0xffffffffu, before, 0) != splits - 1) return;
    __threadfence();
    if (lane == 0) arrived[mh] = 0;

    const float2 tl = (lane < splits) ? *reinterpret_cast<const float2*>(part + lane * 96 + 64) : make_float2(-INFINITY, 0.0f);
    float g = tl.x;
    for (int o = 16; o > 0; o >>= 1) g = fmaxf(g, __shfl_xor_sync(0xffffffffu, g, o));
    const float c = (tl.x > -INFINITY) ? __expf(fmaxf(tl.x - g, -80.0f)) : 0.0f;
    const float l = tf_warp_sum(c * tl.y), inv = (l > 0.0f) ? 1.0f / l : 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    for (int i = 0; i < splits; ++i) {
        const float ci = __shfl_sync(0xffffffffu, c, i);
        const float2 v = reinterpret_cast<const float2*>(part + i * 96)[lane];
        o0 = fmaf(ci, v.x, o0);
        o1 = fmaf(ci, v.y, o1);
    }
    reinterpret_cast<__half2*>(Out + (size_t)mh * 64)[lane] = __floats2half2_rn(o0 * inv, o1 * inv);
}

extern "C" __global__ void asr_dec_attn_f16(
    const __half* Q, const __half* k_cache, const __half* v_cache, float* partial, int* arrived, __half* Out,
    const int* d_step, const int* finished, int q_stride, int H, int T, int len, int splits, int stream, float scale)
{
    asr_dec_attn_impl<false>(Q, k_cache, v_cache, partial, arrived, Out, d_step, finished, q_stride, H, T, len, splits, stream, scale, nullptr, 1, 1);
}

extern "C" __global__ void asr_beam_self_attn_f16(
    const __half* Q, const __half* k_cache, const __half* v_cache, float* partial, int* arrived, __half* Out,
    const int* d_step, const int* finished, int q_stride, int H, int T, int len, int splits, int stream, float scale,
    const uint8_t* beam_of, int windows, int beams)
{
    asr_dec_attn_impl<true>(Q, k_cache, v_cache, partial, arrived, Out, d_step, finished, q_stride, H, T, len, splits, stream, scale, beam_of, windows, beams);
}

// Attention of all beams of a window over the keys and values of its encoding [windows, H, T, 64]. One read serves all beams.
// `q_bias` is null if Q has its bias. Splits, `partial` and `arrived` as above, with 96 floats per split and beam. Q and Out are [beams, windows, H, 64].
// Grid: (windows * H, splits <= 32, 1), Block: (128, 1, 1).
extern "C" __global__ void asr_beam_cross_attn_f16(
    const __half* __restrict__ Q, const float* __restrict__ q_bias, const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    float* __restrict__ partial, int* __restrict__ arrived, __half* __restrict__ Out,
    const int* __restrict__ finished, int H, int T, int splits, int stream, float scale, int windows, int beams)
{
    constexpr int U = 4, N = ASR_BEAMS;
    const int wh = (int)blockIdx.x, sp = (int)blockIdx.y, w = wh / H, h = wh - w * H;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t next_beam = (size_t)windows * H * 64;
    const int len = finished[w] ? 0 : T;
    float2 q[N];
    float top[N], sum[N], a0[N], a1[N];
    #pragma unroll
    for (int b = 0; b < N; ++b) {
        q[b] = make_float2(0.0f, 0.0f);
        if (b < beams) q[b] = __half22float2(reinterpret_cast<const __half2*>(Q + b * next_beam + (size_t)wh * 64)[lane]);
        if (q_bias) { q[b].x += q_bias[h * 64 + 2 * lane]; q[b].y += q_bias[h * 64 + 2 * lane + 1]; }
        q[b].x *= scale; q[b].y *= scale;
        top[b] = -INFINITY; sum[b] = a0[b] = a1[b] = 0.0f;
    }
    const uint32_t* kb = reinterpret_cast<const uint32_t*>(k_cache + (size_t)wh * T * 64) + lane;
    const uint32_t* vb = reinterpret_cast<const uint32_t*>(v_cache + (size_t)wh * T * 64) + lane;
    const int from = (int)((int64_t)sp * len / splits), to = (int)((int64_t)(sp + 1) * len / splits);
    for (int j = from + warp; j < to; j += 4 * U) {
        uint32_t ku[U], vu[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const size_t t = min(j + 4 * u, to - 1);
            ku[u] = stream ? tf_ld_cs_u32(kb + t * 32) : kb[t * 32];
            vu[u] = stream ? tf_ld_cs_u32(vb + t * 32) : vb[t * 32];
        }
        // All sums over the warp go through the shuffles side by side: one after the other, each would wait for the one before.
        float s[N][U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const float2 k = __half22float2(*reinterpret_cast<const __half2*>(&ku[u]));
            #pragma unroll
            for (int b = 0; b < N; ++b) s[b][u] = fmaf(q[b].x, k.x, q[b].y * k.y);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            #pragma unroll
            for (int b = 0; b < N; ++b)
                #pragma unroll
                for (int u = 0; u < U; ++u) s[b][u] += __shfl_xor_sync(0xffffffffu, s[b][u], o);
        #pragma unroll
        for (int b = 0; b < N; ++b) {
            float now = top[b];
            #pragma unroll
            for (int u = 0; u < U; ++u) {
                if (j + 4 * u >= to) s[b][u] = -INFINITY;
                now = fmaxf(now, s[b][u]);
            }
            const float shrink = (top[b] == -INFINITY) ? 0.0f : __expf(fmaxf(top[b] - now, -80.0f));
            sum[b] *= shrink; a0[b] *= shrink; a1[b] *= shrink;
            top[b] = now;
            #pragma unroll
            for (int u = 0; u < U; ++u) {
                const float p = (s[b][u] == -INFINITY) ? 0.0f : __expf(fmaxf(s[b][u] - now, -80.0f));
                const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&vu[u]));
                sum[b] += p;
                a0[b] = fmaf(p, v.x, a0[b]);
                a1[b] = fmaf(p, v.y, a1[b]);
            }
        }
    }

    __shared__ float s_top[N][4], s_sum[N][4];
    __shared__ float2 s_acc[N][4][32];
    #pragma unroll
    for (int b = 0; b < N; ++b) {
        if (lane == 0) { s_top[b][warp] = top[b]; s_sum[b][warp] = sum[b]; }
        s_acc[b][warp][lane] = make_float2(a0[b], a1[b]);
    }
    __syncthreads();
    if (warp != 0) return;
    float* part = partial + (size_t)wh * splits * beams * 96;
    for (int b = 0; b < beams; ++b) {
        const float g = fmaxf(fmaxf(s_top[b][0], s_top[b][1]), fmaxf(s_top[b][2], s_top[b][3]));
        float l = 0.0f, o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float c = (s_top[b][i] > -INFINITY) ? __expf(fmaxf(s_top[b][i] - g, -80.0f)) : 0.0f;
            l = fmaf(c, s_sum[b][i], l);
            o0 = fmaf(c, s_acc[b][i][lane].x, o0);
            o1 = fmaf(c, s_acc[b][i][lane].y, o1);
        }
        float* mine = part + (size_t)(b * splits + sp) * 96;
        reinterpret_cast<float2*>(mine)[lane] = make_float2(o0, o1);
        if (lane == 0) *reinterpret_cast<float2*>(mine + 64) = make_float2(g, l);
    }
    __threadfence();
    int before = 0;
    __syncwarp();
    if (lane == 0) before = atomicAdd(arrived + wh, 1);
    if (__shfl_sync(0xffffffffu, before, 0) != splits - 1) return;
    __threadfence();
    if (lane == 0) arrived[wh] = 0;
    for (int b = 0; b < beams; ++b, part += splits * 96) {
        const float2 tl = (lane < splits) ? *reinterpret_cast<const float2*>(part + lane * 96 + 64) : make_float2(-INFINITY, 0.0f);
        float g = tl.x;
        for (int o = 16; o > 0; o >>= 1) g = fmaxf(g, __shfl_xor_sync(0xffffffffu, g, o));
        const float c = (tl.x > -INFINITY) ? __expf(fmaxf(tl.x - g, -80.0f)) : 0.0f;
        const float l = tf_warp_sum(c * tl.y), inv = (l > 0.0f) ? 1.0f / l : 0.0f;
        float o0 = 0.0f, o1 = 0.0f;
        for (int i = 0; i < splits; ++i) {
            const float ci = __shfl_sync(0xffffffffu, c, i);
            const float2 v = reinterpret_cast<const float2*>(part + i * 96)[lane];
            o0 = fmaf(ci, v.x, o0);
            o1 = fmaf(ci, v.y, o1);
        }
        reinterpret_cast<__half2*>(Out + b * next_beam + (size_t)wh * 64)[lane] = __floats2half2_rn(o0 * inv, o1 * inv);
    }
}

// The best token of a row as one number for atomicMax: the score in an order-preserving form, then the lower index on a tie.
// 0 means that no token was allowed or all scores were NaN.
__device__ __forceinline__ unsigned long long asr_token_key(float score, int token) {
    if (!(score > -INFINITY)) return 0ull;
    const uint32_t u = __float_as_uint(score + 0.0f); // -0 and 0 are equal
    return ((unsigned long long)((u >> 31) ? ~u : (u | 0x80000000u)) << 32) | (0xffffffffu - (uint32_t)token);
}

__device__ __forceinline__ bool asr_token_allowed(const uint8_t* suppress, const uint8_t* begin, bool at_begin, int v) {
    return !(suppress && suppress[v]) && !(at_begin && begin && begin[v]);
}

// Timestamps: the tokens of the moment 0.00 and of the last moment at which a text may start. What a row knows of its text: the
// last token, and the last timestamp or -1. What it may write next: the tokens [words, none) and the timestamps [from, to).
struct AsrWhisperTimes { int first, latest; };
struct AsrTimeState { int token, time; };
struct AsrTimeRule { int words, none, from, to; };

__device__ __forceinline__ bool asr_time_allowed(const AsrTimeRule& r, int v) { return v < r.none ? v >= r.words : (v >= r.from && v < r.to); }
__device__ __forceinline__ AsrTimeRule asr_time_rule(const AsrTimeRule* rules, int row, int V) {
    return rules ? rules[row] : AsrTimeRule { 0, V, V, V };
}

// Output head of at most 4 rows, X @ W^T with W [V, K], and the best allowed token of each row into best[M].
// Grid: (ceil(V / 4), 1, 1), Block: (128, 1, 1).
extern "C" __global__ void asr_greedy_head_f16(
    const __half* __restrict__ X, const __half* __restrict__ W, const uint8_t* __restrict__ suppress,
    const uint8_t* __restrict__ begin, const int* __restrict__ d_step, unsigned long long* __restrict__ best,
    int M, int V, int K, int is_first, int prompt_len)
{
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const bool at_begin = is_first || *d_step + 1 == prompt_len;
    const int n = (int)blockIdx.x * 4 + warp;
    if (n >= V) return;
    const __half* w = W + (size_t)n * K;
    float a[4] = {};
    for (int c = lane * 8; c < K; c += 512) {
        const bool two = c + 256 < K;
        const uint4 w0 = tf_ld_cs_u4(w + c), w1 = two ? tf_ld_cs_u4(w + c + 256) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= M) break;
            const uint4 x0 = *reinterpret_cast<const uint4*>(X + (size_t)m * K + c);
            a[m] += tf_dot4(tf_unpack_half4_u2(make_uint2(w0.x, w0.y)), tf_unpack_half4_u2(make_uint2(x0.x, x0.y)))
                  + tf_dot4(tf_unpack_half4_u2(make_uint2(w0.z, w0.w)), tf_unpack_half4_u2(make_uint2(x0.z, x0.w)));
            if (!two) continue;
            const uint4 x1 = *reinterpret_cast<const uint4*>(X + (size_t)m * K + c + 256);
            a[m] += tf_dot4(tf_unpack_half4_u2(make_uint2(w1.x, w1.y)), tf_unpack_half4_u2(make_uint2(x1.x, x1.y)))
                  + tf_dot4(tf_unpack_half4_u2(make_uint2(w1.z, w1.w)), tf_unpack_half4_u2(make_uint2(x1.z, x1.w)));
        }
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m)
        if (m < M) a[m] = tf_warp_sum(a[m]);
    if (lane != 0 || !asr_token_allowed(suppress, begin, at_begin, n)) return;
    // Most tokens lose against a score that is already there: a plain read first keeps the atomics rare.
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m >= M) break;
        const unsigned long long key = asr_token_key(a[m], n);
        if (key > *const_cast<const volatile unsigned long long*>(best + m)) atomicMax(best + m, key);
    }
}

// The same choice from finished logits [B, stride]. Grid: (parts, B, 1), Block: (256, 1, 1).
extern "C" __global__ void asr_greedy_scan_f32(
    const float* __restrict__ logits, const uint8_t* __restrict__ suppress, const uint8_t* __restrict__ begin,
    const int* __restrict__ d_step, unsigned long long* __restrict__ best, int V, int stride, int is_first, int prompt_len,
    const AsrTimeRule* __restrict__ rules)
{
    const bool at_begin = is_first || *d_step + 1 == prompt_len;
    const float* row = logits + (size_t)blockIdx.y * stride;
    const AsrTimeRule rule = asr_time_rule(rules, (int)blockIdx.y, V);
    unsigned long long top = 0;
    for (int v = (int)(blockIdx.x * blockDim.x + threadIdx.x); v < V; v += (int)(gridDim.x * blockDim.x)) {
        if (!asr_token_allowed(suppress, begin, at_begin, v) || !asr_time_allowed(rule, v)) continue;
        const unsigned long long key = asr_token_key(row[v], v);
        if (key > top) top = key;
    }
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long other = __shfl_xor_sync(0xffffffffu, top, o);
        if (other > top) top = other;
    }
    if ((threadIdx.x & 31) == 0 && top) atomicMax(best + blockIdx.y, top);
}

// Writes the chosen tokens, clears best[] for the next step and moves the step on. One thread per row, one block.
// notes is a ring of four in host memory: the entry of this position gets the final length once all rows are finished, else 0.
extern "C" __global__ void asr_greedy_commit(
    unsigned long long* __restrict__ best, int* __restrict__ d_step, int* __restrict__ out_ids, int* __restrict__ cur_tok,
    int* __restrict__ finished, int* __restrict__ d_all_done, int* __restrict__ d_done_len, int* __restrict__ notes, AsrWhisperGreedyParams p)
{
    const int pos = *d_step + 1;
    for (int b = (int)threadIdx.x; b < p.B; b += (int)blockDim.x) {
        const unsigned long long key = best[b];
        best[b] = 0ull;
        if (pos >= p.max_total) continue;
        const int token = finished[b] ? p.pad_id : (key ? (int)(0xffffffffu - (uint32_t)key) : 0);
        out_ids[(size_t)b * p.max_total + pos] = token;
        cur_tok[b] = token;
        if (!finished[b] && token == p.eos_id) finished[b] = 1;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    *d_step = pos;
    if (*d_all_done == 0) {
        int done = 1;
        for (int b = 0; b < p.B && done; ++b) done = finished[b] != 0;
        *d_all_done = done;
        *d_done_len = pos + 1;
    }
    notes[pos & 3] = *d_all_done ? *d_done_len : 0;
}

__device__ __forceinline__ float asr_key_score(unsigned long long key) {
    const uint32_t u = (uint32_t)(key >> 32);
    return __uint_as_float((u >> 31) ? (u & 0x7fffffffu) : ~u);
}

// What each row may write next in a text with timestamps, from its logits [rows, stride], by the rules of
// WhisperTimeStampLogitsProcessor in Transformers: a text starts with a timestamp, they come in pairs except before the end, and none goes
// back. Only timestamps are left once all of them together are likelier than the best other token.
// `states` holds two steps, because the beams of this step come from other rows of the one before.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void asr_time_rules_f32(
    const float* __restrict__ logits, const uint8_t* __restrict__ suppress, const uint8_t* __restrict__ begin,
    const int* __restrict__ d_step, const int* __restrict__ cur_tok, const int* __restrict__ finished, const int* __restrict__ history,
    AsrTimeState* __restrict__ states, AsrTimeRule* __restrict__ rules, int stride, AsrBeamParams p, AsrWhisperTimes t)
{
    const int row = (int)blockIdx.x, tid = (int)threadIdx.x, warp = tid >> 5, w = row % p.B, b = row / p.B, rows = p.B * p.beams;
    if (finished[row]) return;
    const int n = *d_step + 1 - p.prompt_len; // so many tokens has the text
    AsrTimeRule r { 0, t.first - 1, t.first, p.V }; // the token t.first - 1 says that there are no timestamps
    AsrTimeState now { -1, -1 };
    if (n == 0) {
        r.words = r.none;
        r.to = min(p.V, t.latest + 1);
    } else {
        bool paired = true;
        now.token = cur_tok[row];
        if (n > 1) {
            const int before = p.beams > 1 ? (history[(size_t)((n - 1) * p.B + w) * p.beams + b] >> 24) * p.B + w : row;
            const AsrTimeState old = states[(size_t)((n - 1) & 1) * rows + before];
            paired = old.token >= t.first;
            now.time = old.time;
        }
        const bool stamp = now.token >= t.first;
        if (stamp) now.time = now.token;
        if (now.time >= 0) r.from = now.time + (stamp && !paired ? 0 : 1);
        if (stamp && paired) r.to = r.from;
        if (stamp && !paired) r.words = p.eos_id;
        if (tid == 0) states[(size_t)(n & 1) * rows + row] = now;
    }
    const float* x = logits + (size_t)row * stride;
    unsigned long long word = 0, time = 0;
    float top = -INFINITY, sum = 0.0f;
    for (int v = tid; v < p.V; v += 256) {
        if (!asr_time_allowed(r, v) || !asr_token_allowed(suppress, begin, n == 0, v)) continue;
        const unsigned long long key = asr_token_key(x[v], v);
        if (v < t.first) { word = max(word, key); continue; }
        if (!key) continue;
        const float high = fmaxf(top, x[v]);
        sum = sum * __expf(top - high) + __expf(x[v] - high);
        top = high;
        time = max(time, key);
    }
    __shared__ unsigned long long s_word[8], s_time[8];
    __shared__ float s_sum[8];
    for (int o = 16; o > 0; o >>= 1) {
        word = max(word, __shfl_xor_sync(0xffffffffu, word, o));
        time = max(time, __shfl_xor_sync(0xffffffffu, time, o));
    }
    sum = tf_warp_sum(top > -INFINITY ? sum * __expf(top - asr_key_score(time)) : 0.0f);
    if ((tid & 31) == 0) { s_word[warp] = word; s_time[warp] = time; s_sum[warp] = sum; }
    __syncthreads();
    if (tid) return;
    for (int i = 1; i < 8; ++i) { word = max(word, s_word[i]); time = max(time, s_time[i]); }
    if (time && word) {
        const float high = asr_key_score(time);
        float total = 0.0f;
        for (int i = 0; i < 8; ++i)
            if (s_time[i]) total += s_sum[i] * __expf(asr_key_score(s_time[i]) - high);
        if (logf(total) + high > asr_key_score(word)) r.words = r.none;
    }
    rules[row] = r;
}

// The best allowed tokens of each row, best first, with the logarithm of their probability among all tokens. As in Transformers,
// the softmax comes before the tokens that the search forbids are taken out.
// Every thread keeps its best token. The tenth best of those 512 bounds the tenth best of the row from below, and at most ten
// threads have tokens at or above it: only they read their part again. Ten times ceil(V / 512) tokens fit the list.
// Near the end of a window the rules for timestamps may leave fewer than ten tokens: the token of the places left over is -1.
// Grid: (rows, 1, 1), Block: (512, 1, 1).
constexpr int ASR_TOPK_LIST = 1024, ASR_TOPK_MAX_V = (ASR_TOPK_LIST / ASR_BEAM_KEEP) * 512;
extern "C" __global__ void asr_beam_topk_f32(
    const float* __restrict__ logits, const uint8_t* __restrict__ suppress, const uint8_t* __restrict__ begin,
    const int* __restrict__ d_step, const int* __restrict__ finished, float* __restrict__ cand_score, int* __restrict__ cand_token,
    int V, int stride, int is_first, int prompt_len, const AsrTimeRule* __restrict__ rules)
{
    constexpr int U = 8;
    const int row = (int)blockIdx.x, tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (finished[row]) return;
    const AsrTimeRule rule = asr_time_rule(rules, row, V);
    const bool at_begin = is_first || *d_step + 1 == prompt_len;
    const float* x = logits + (size_t)row * stride;
    float top = -INFINITY, sum = 0.0f;
    unsigned long long mine = 0;
    for (int v0 = tid; v0 < V; v0 += 512 * U) {
        float a[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) a[u] = (v0 + 512 * u < V) ? x[v0 + 512 * u] : -INFINITY;
        float now = top;
        #pragma unroll
        for (int u = 0; u < U; ++u) now = fmaxf(now, a[u]);
        if (now == -INFINITY) continue;
        sum *= __expf(top - now);
        top = now;
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const int v = v0 + 512 * u;
            if (v >= V) break;
            sum += __expf(a[u] - now);
            const unsigned long long key = asr_token_key(a[u], v);
            if (key > mine && asr_token_allowed(suppress, begin, at_begin, v) && asr_time_allowed(rule, v)) mine = key;
        }
    }
    __shared__ float s_top[16], s_sum[16];
    __shared__ unsigned long long s_key[512], s_list[ASR_TOPK_LIST];
    __shared__ unsigned long long s_least;
    __shared__ int s_n;
    float g = top;
    for (int o = 16; o > 0; o >>= 1) g = fmaxf(g, __shfl_xor_sync(0xffffffffu, g, o));
    sum = tf_warp_sum((top > -INFINITY) ? sum * __expf(top - g) : 0.0f);
    if (lane == 0) { s_top[warp] = g; s_sum[warp] = sum; }
    s_key[tid] = mine;
    if (tid == 0) { s_least = 1ull; s_n = 0; }
    __syncthreads();
    g = -INFINITY;
    for (int i = 0; i < 16; ++i) g = fmaxf(g, s_top[i]);
    float total = 0.0f;
    for (int i = 0; i < 16; ++i)
        if (s_top[i] > -INFINITY) total += s_sum[i] * __expf(s_top[i] - g);
    const float log_total = logf(total);
    int above = 0;
    if (mine)
        for (int i = 0; i < 512 && above < ASR_BEAM_KEEP; ++i) above += s_key[i] > mine;
    if (mine && above == ASR_BEAM_KEEP - 1) s_least = mine;
    __syncthreads();
    if (mine >= s_least) {
        for (int v = tid; v < V; v += 512) {
            const unsigned long long key = asr_token_key(x[v], v);
            if (key < s_least || !asr_token_allowed(suppress, begin, at_begin, v) || !asr_time_allowed(rule, v)) continue;
            const int at = atomicAdd(&s_n, 1);
            if (at < ASR_TOPK_LIST) s_list[at] = key;
        }
    }
    __syncthreads();
    const int n = min(s_n, ASR_TOPK_LIST);
    float* score = cand_score + (size_t)row * ASR_BEAM_KEEP;
    int* token = cand_token + (size_t)row * ASR_BEAM_KEEP;
    for (int i = tid; i < n; i += 512) {
        const unsigned long long key = s_list[i];
        int rank = 0;
        for (int j = 0; j < n && rank < ASR_BEAM_KEEP; ++j) rank += s_list[j] > key;
        if (rank >= ASR_BEAM_KEEP) continue;
        score[rank] = (asr_key_score(key) - g) - log_total;
        token[rank] = (int)(0xffffffffu - (uint32_t)key);
    }
    if (tid >= n && tid < ASR_BEAM_KEEP) token[tid] = -1;
}

// One step of the beam search of Transformers with early_stopping=False, a block per window. Of the best 2 * beams continuations
// of all beams, those that end (end of text, or no more room) finish if they are among the first `beams`, with their score
// divided by length^length_penalty (`divisor` by number of new tokens), and the best `beams` finished texts stay. The best
// `beams` that do not end go on. The window is done once all places for finished texts are taken and the best beam, divided for
// its present length, is not better than the worst of them.
// `history` keeps token | (beam before) << 24 for each position, window and beam: the host reads the texts from the back.
// The last block of the grid moves the step on and leaves a note for the host: the length once all windows are done, else 0.
// Grid: (windows, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void asr_beam_commit(
    const float* __restrict__ cand_score, const int* __restrict__ cand_token, const float* __restrict__ divisor,
    AsrBeamState* __restrict__ states, uint8_t* __restrict__ beam_of, int* __restrict__ history, int* __restrict__ d_step,
    int* __restrict__ cur_tok, int* __restrict__ finished, int* __restrict__ arrived, int* __restrict__ notes, AsrBeamParams p)
{
    const int w = (int)blockIdx.x, tid = (int)threadIdx.x, pos = *d_step + 1, n = pos + 1 - p.prompt_len;
    __shared__ float s_score[ASR_BEAMS * ASR_BEAM_KEEP];
    __shared__ int s_token[ASR_BEAMS * ASR_BEAM_KEEP];
    __shared__ int s_from[ASR_BEAMS];
    __shared__ uint8_t s_beam_of[ASR_BEAMS][ASR_BEAM_POSITIONS];
    const bool open = !finished[w] && pos < p.max_total;
    if (open) {
        const int alive = (pos == p.prompt_len) ? 1 : p.beams; // the prompt has one row per window
        AsrBeamState& st = states[w];
        for (int i = tid; i < alive * ASR_BEAM_KEEP; i += 128) {
            const size_t at = (size_t)((i / ASR_BEAM_KEEP) * p.B + w) * ASR_BEAM_KEEP + i % ASR_BEAM_KEEP;
            s_score[i] = cand_score[at];
            s_token[i] = cand_token[at];
        }
        __syncthreads();
        if (tid == 0) {
            const bool full = pos + 1 >= p.max_total;
            int next[ASR_BEAMS] = {};
            float score[ASR_BEAMS];
            for (int b = 0; b < p.beams; ++b) { score[b] = (alive == 1) ? 0.0f : st.score[b]; s_from[b] = 0; }
            int going = 0;
            for (int rank = 0; rank < 2 * p.beams; ++rank) {
                int best = -1;
                float s = -INFINITY;
                for (int b = 0; b < alive; ++b) {
                    const int i = b * ASR_BEAM_KEEP + next[b];
                    if (next[b] >= 2 * p.beams || s_token[i] < 0) continue;
                    const float c = s_score[i] + score[b];
                    if (best < 0 || c > s) { best = b; s = c; }
                }
                if (best < 0) break;
                const int token = s_token[best * ASR_BEAM_KEEP + next[best]++];
                if (token == p.eos_id || full) {
                    if (rank >= p.beams) continue;
                    s /= divisor[n];
                    int at = p.beams;
                    for (; at > 0 && s > st.kept[at - 1]; --at) {
                        if (at == p.beams) continue;
                        st.kept[at] = st.kept[at - 1]; st.last[at] = st.last[at - 1];
                        st.token[at] = st.token[at - 1]; st.from[at] = st.from[at - 1];
                    }
                    if (at < p.beams) { st.kept[at] = s; st.last[at] = pos; st.token[at] = token; st.from[at] = best; }
                } else if (going < p.beams) {
                    st.score[going] = s;
                    s_from[going] = best;
                    cur_tok[going * p.B + w] = token;
                    history[(size_t)((pos - p.prompt_len) * p.B + w) * p.beams + going] = token | (best << 24);
                    ++going;
                }
            }
            for (; going < p.beams; ++going) { // fewer tokens are allowed than there are places: a beam without a chance takes this one
                st.score[going] = -INFINITY;
                s_from[going] = 0;
                cur_tok[going * p.B + w] = history[(size_t)((pos - p.prompt_len) * p.B + w) * p.beams + going] = p.eos_id;
            }
            const bool done = full || !(st.score[0] > -INFINITY) ||
                              (st.last[p.beams - 1] >= 0 && !(st.score[0] / divisor[n] > st.kept[p.beams - 1]));
            if (done)
                for (int b = 0; b < p.beams; ++b) finished[b * p.B + w] = 1;
        }
        __syncthreads();
        uint8_t* map = beam_of + (size_t)w * p.beams * ASR_BEAM_POSITIONS;
        for (int i = tid; i < p.beams * pos; i += 128)
            s_beam_of[i / pos][i % pos] = map[(size_t)s_from[i / pos] * ASR_BEAM_POSITIONS + i % pos];
        __syncthreads();
        for (int i = tid; i < p.beams * pos; i += 128) map[(size_t)(i / pos) * ASR_BEAM_POSITIONS + i % pos] = s_beam_of[i / pos][i % pos];
        if (tid < p.beams) map[(size_t)tid * ASR_BEAM_POSITIONS + pos] = (uint8_t)tid;
    }
    __syncthreads();
    if (tid != 0) return;
    __threadfence();
    const int add = finished[w] ? 0x10001 : 1, total = atomicAdd(arrived, add) + add;
    if ((total & 0xffff) != p.B) return;
    *arrived = 0;
    *d_step = pos;
    notes[pos & 3] = ((total >> 16) == p.B) ? pos + 1 : 0;
}

// =========================================================================
// 5. Several tokens per pass of the Whisper decoder, and a 4-bit copy of the decoder that drafts them
// =========================================================================
// A decoder step is bound by its bytes: it reads all weights and the whole cross-attention cache for one token per window. The
// copy has a quarter of these bytes. It drafts up to ASR_DRAFTS tokens one after the other, then a single pass of the decoder over the
// drafted tokens gives the token that the decoder itself puts behind each of them. The drafts hold up to the first one that
// differs, and the decoder's own token takes its place. So every token of the text is the choice of the decoder, whatever the
// copy drafts: the copy only decides how many tokens a pass yields.
// The pass takes ASR_CHECKS rows per window and keeps everything between its kernels in FP32. With FP16 there, as in the
// other paths, the few rows of the decoder add more error to the logits than the whole encoder.
constexpr int ASR_DRAFTS = 7, ASR_CHECKS = ASR_DRAFTS + 1;

__device__ __forceinline__ uint32_t asr_h2_bits(__half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }
__device__ __forceinline__ __half2 asr_bits_h2(uint32_t v) { return *reinterpret_cast<const __half2*>(&v); }

// Rows in FP16 or FP32: pair i, or four numbers from 4 i on
__device__ __forceinline__ float2 asr_two(const __half* p, size_t i) { return __half22float2(reinterpret_cast<const __half2*>(p)[i]); }
__device__ __forceinline__ float2 asr_two(const float* p, size_t i) { return reinterpret_cast<const float2*>(p)[i]; }
__device__ __forceinline__ void asr_put_two(__half* p, size_t i, float a, float b) { reinterpret_cast<__half2*>(p)[i] = __floats2half2_rn(a, b); }
__device__ __forceinline__ void asr_put_two(float* p, size_t i, float a, float b) { reinterpret_cast<float2*>(p)[i] = make_float2(a, b); }
__device__ __forceinline__ void asr_put_four(__half* p, size_t i, float4 v) { reinterpret_cast<uint2*>(p)[i] = tf_pack_float4_u2(v); }
__device__ __forceinline__ void asr_put_four(float* p, size_t i, float4 v) { reinterpret_cast<float4*>(p)[i] = v; }

// Eight numbers of 4 bits in a word: 0, 2, 4, 6 are the nibbles of its low half, 1, 3, 5, 7 those of the high half, so one shift
// and one mask give pair i in FP16. A nibble u stands for u - 8, and the bits of the pair read as 16 + u.
__device__ __forceinline__ __half2 asr_pair4(uint32_t bits, int i) {
    const uint32_t r = i == 0 ? bits << 6 : i == 1 ? bits << 2 : i == 2 ? bits >> 2 : bits >> 6;
    return asr_bits_h2((r & 0x03C003C0u) | 0x4C004C00u);
}
__device__ __forceinline__ float asr_round4(float v, float step) { return fminf(fmaxf(rintf(v / step), -8.0f), 7.0f); }
__device__ __forceinline__ uint32_t asr_word4(const float* v, float step) {
    uint32_t w = 0;
    for (int i = 0; i < 8; ++i) w |= (uint32_t)((int)asr_round4(v[i], step) + 8) << ((i >> 1) * 4 + (i & 1) * 16);
    return w;
}
// Five steps to choose from for numbers up to `big`, all exact in FP16. The one with the least square error wins.
constexpr int ASR_STEPS = 5;
__device__ __forceinline__ float asr_step4(float big, int c) { return __half2float(__float2half(big * (1.0f - 0.08f * c) / 7.5f)); }

// W [there, K] in FP16 -> tiles of 16 rows and 64 columns, [ceil(rows / 16), K / 64, 32 lanes] uint4. Lane 4 g + t holds the columns
// 16 t .. 16 t + 15 of row g in x, y and of row g + 8 in z, w. Steps: [.., 8] pairs of FP16 for the rows g and g + 8.
// One thread per row of a tile. Grid: any, Block: (256, 1, 1).
extern "C" __global__ void asr_pack4(const __half* __restrict__ W, uint2* __restrict__ out, __half* __restrict__ steps, int there, int rows, int K) {
    const int across = K >> 6;
    const long long all = (long long)((rows + 15) >> 4) * across * 16;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < all; i += (long long)gridDim.x * blockDim.x) {
        const long long tile = i >> 4;
        const int r = (int)(i & 15), g = r & 7, half = r >> 3, n = (int)(tile / across) * 16 + r, k0 = (int)(tile % across) * 64;
        float v[64], big = 0.0f, best = INFINITY, step = 1e-5f;
        for (int c = 0; c < 64; ++c) { v[c] = n < there ? __half2float(W[(size_t)n * K + k0 + c]) : 0.0f; big = fmaxf(big, fabsf(v[c])); }
        for (int s = 0; s < ASR_STEPS && big >= 1e-5f; ++s) {
            const float now = asr_step4(big, s);
            float err = 0.0f;
            for (int c = 0; c < 64; ++c) { const float d = asr_round4(v[c], now) * now - v[c]; err += d * d; }
            if (err < best) { best = err; step = now; }
        }
        for (int t = 0; t < 4; ++t)
            out[(tile * 32 + 4 * g + t) * 2 + half] = make_uint2(asr_word4(v + 16 * t, step), asr_word4(v + 16 * t + 8, step));
        steps[(tile * 8 + g) * 2 + half] = __float2half(step);
    }
}

// asr_cross_kv_scatter_f16 for 64-wide heads, with a second cache in 4 bits: groups of 16 keys, [window, head, ceil(T / 16), 32 lanes]
// uint4, where lane 8 c + p has the numbers 8 p .. 8 p + 7 of the keys 4 c .. 4 c + 3. One step per key.
// Grid: (B * T_enc, 2 * H, 1), Block: (32, 1, 1).
extern "C" __global__ void asr_cross_kv_scatter4_f16(
    const __half* __restrict__ KV, const float* __restrict__ kv_bias, __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    uint32_t* __restrict__ k4, uint32_t* __restrict__ v4, __half* __restrict__ k_step, __half* __restrict__ v_step, int B, int T, int H)
{
    const int bt = (int)blockIdx.x, slot = (int)blockIdx.y, lane = (int)threadIdx.x, b = bt / T, t = bt - b * T;
    const bool is_k = slot < H;
    const int bh = b * H + (is_k ? slot : slot - H);
    const __half* src = KV + (size_t)bt * (2 * H * 64) + slot * 64;
    __shared__ float all[64];
    float v[2], big = 0.0f, best = INFINITY, step = 1e-5f;
    for (int i = 0; i < 2; ++i) {
        const int d = lane + 32 * i;
        v[i] = __half2float(src[d]) + (kv_bias ? kv_bias[slot * 64 + d] : 0.0f);
        ((is_k ? k_cache : v_cache) + ((size_t)bh * T + t) * 64)[d] = __float2half(v[i]);
        all[d] = v[i];
        big = fmaxf(big, fabsf(v[i]));
    }
    for (int o = 16; o > 0; o >>= 1) big = fmaxf(big, __shfl_xor_sync(0xffffffffu, big, o));
    for (int s = 0; s < ASR_STEPS && big >= 1e-5f; ++s) {
        const float now = asr_step4(big, s), d0 = asr_round4(v[0], now) * now - v[0], d1 = asr_round4(v[1], now) * now - v[1];
        const float err = tf_warp_sum(d0 * d0 + d1 * d1);
        if (err < best) { best = err; step = now; }
    }
    __syncthreads();
    const size_t group = (size_t)bh * ((T + 15) >> 4) + (t >> 4);
    const int c = (t & 15) >> 2, r = t & 3;
    if (lane < 8) (is_k ? k4 : v4)[group * 128 + (c * 8 + lane) * 4 + r] = asr_word4(all + 8 * lane, step);
    if (lane == 0) (is_k ? k_step : v_step)[group * 16 + (t & 15)] = __float2half(step);
}

// LayerNorm of up to eight rows of the residual by a block of 128 threads. All loads are on their way at once: a thread holds twelve
// numbers of each row, so D <= 1536.
template <typename T>
__device__ __forceinline__ void asr_norm_rows(
    const float* res, const float* ln_w, const float* ln_b, T* normed, int first, int rows, int D, float eps)
{
    __shared__ float sums[8][4], squares[8][4];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, D4 = D >> 2;
    const float4* x = reinterpret_cast<const float4*>(res + (size_t)first * D);
    float4 a[8][3], g[3], c[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = min(tid + 128 * j, D4 - 1);
        g[j] = reinterpret_cast<const float4*>(ln_w)[i]; c[j] = reinterpret_cast<const float4*>(ln_b)[i];
        #pragma unroll
        for (int r = 0; r < 8; ++r) a[r][j] = x[min(r, rows - 1) * D4 + i];
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r >= rows) break;
        float s = 0.0f, q = 0.0f;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (tid + 128 * j >= D4) break;
            s += a[r][j].x + a[r][j].y + a[r][j].z + a[r][j].w;
            q += tf_dot4(a[r][j], a[r][j]);
        }
        s = tf_warp_sum(s); q = tf_warp_sum(q);
        if (lane == 0) { sums[r][warp] = s; squares[r][warp] = q; }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r >= rows) break;
        const float mean = (sums[r][0] + sums[r][1] + sums[r][2] + sums[r][3]) / (float)D;
        const float inv = rsqrtf(fmaxf((squares[r][0] + squares[r][1] + squares[r][2] + squares[r][3]) / (float)D - mean * mean, 0.0f) + eps);
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (tid + 128 * j >= D4) break;
            const float4 v = a[r][j];
            asr_put_four(normed + (size_t)(first + r) * D, tid + 128 * j, make_float4((v.x - mean) * inv * g[j].x + c[j].x, (v.y - mean) * inv * g[j].y + c[j].y,
                                                                                     (v.z - mean) * inv * g[j].z + c[j].z, (v.w - mean) * inv * g[j].w + c[j].w));
        }
    }
}

// True in the last of `blocks` blocks that get here. All of them have written their results by then.
__device__ __forceinline__ bool asr_last_block(int* arrived, int blocks) {
    __shared__ int before;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) before = atomicAdd(arrived, 1);
    __syncthreads();
    if (before != blocks - 1) return false;
    __threadfence();
    if (threadIdx.x == 0) *arrived = 0;
    return true;
}

// The rows of a draft or of a pass: row b * S + s is token s of window b at position at[b] + s, or s without `at`. Writes the residual
// and the normalized row. Grid: (B * S, 1, 1), Block: (128, 1, 1).
template <typename T>
__device__ __forceinline__ void asr_embed_rows(
    const int* ids, const int* at, const __half* tok_emb, const float* pos_emb, const float* ln_w, const float* ln_b, float* res, T* normed,
    int S, int D, int V, int max_pos, float emb_scale, float eps, int row)
{
    const int b = row / S, s = row - b * S, D4 = D >> 2;
    const int token = min(max(ids[row], 0), V - 1), pos = min((at ? at[b] : 0) + s, max_pos - 1);
    for (int i = (int)threadIdx.x; i < D4; i += 128) {
        const float4 e = tf_unpack_half4_u2(reinterpret_cast<const uint2*>(tok_emb + (size_t)token * D)[i]);
        const float4 p = reinterpret_cast<const float4*>(pos_emb + (size_t)pos * D)[i];
        reinterpret_cast<float4*>(res + (size_t)row * D)[i] = make_float4(e.x * emb_scale + p.x, e.y * emb_scale + p.y, e.z * emb_scale + p.z, e.w * emb_scale + p.w);
    }
    __syncthreads();
    asr_norm_rows(res, ln_w, ln_b, normed, row, 1, D, eps);
}
extern "C" __global__ void asr_draft_embed(
    const int* ids, const int* at, const __half* tok_emb, const float* pos_emb, const float* ln_w, const float* ln_b, float* res, __half* normed,
    int S, int D, int V, int max_pos, float emb_scale, float eps)
{
    asr_embed_rows(ids, at, tok_emb, pos_emb, ln_w, ln_b, res, normed, S, D, V, max_pos, emb_scale, eps, (int)blockIdx.x);
}
extern "C" __global__ void asr_pass_embed(
    const int* ids, const int* at, const __half* tok_emb, const float* pos_emb, const float* ln_w, const float* ln_b, float* res, float* normed,
    int S, int D, int V, int max_pos, float emb_scale, float eps)
{
    asr_embed_rows(ids, at, tok_emb, pos_emb, ln_w, ln_b, res, normed, S, D, V, max_pos, emb_scale, eps, (int)blockIdx.x);
}

// Causal self-attention of N new rows per window over the cache and themselves. Their keys and values go into the cache at at[b] + s.
// QKV is [B * N, 3 * D]. Grid: (B * H, 1, 1), Block: (128, 1, 1).
template <int N, typename T>
__device__ __forceinline__ void asr_rows_self_attn(
    const T* __restrict__ QKV, __half* __restrict__ k_cache, __half* __restrict__ v_cache, T* __restrict__ Out,
    const int* __restrict__ at, const int* __restrict__ finished, int H, int steps, float scale, int bh)
{
    constexpr int U = N == 1 ? 16 : 4;  // so many keys of a warp are on their way at once
    const int b = bh / H, h = bh - b * H, D = H * 64;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int from = at ? at[b] : 0, len = finished && finished[b] ? 0 : min(from + N, steps);
    const T* fresh = QKV + (size_t)b * N * 3 * D + h * 64;
    __half *kb = k_cache + (size_t)bh * steps * 64, *vb = v_cache + (size_t)bh * steps * 64;
    for (int s = warp; s < N && from + s < len; s += 4) {
        const float2 k = asr_two(fresh + (size_t)s * 3 * D + D, lane), v = asr_two(fresh + (size_t)s * 3 * D + 2 * D, lane);
        asr_put_two(kb + (size_t)(from + s) * 64, lane, k.x, k.y);
        asr_put_two(vb + (size_t)(from + s) * 64, lane, v.x, v.y);
    }
    float2 q[N];
    float top[N], sum[N], a0[N], a1[N];
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        q[i] = asr_two(fresh + (size_t)i * 3 * D, lane);
        q[i].x *= scale; q[i].y *= scale;
        top[i] = -INFINITY; sum[i] = a0[i] = a1[i] = 0.0f;
    }
    for (int j = warp; j < len; j += 4 * U) {
        float2 k[U], v[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const int key = min(j + 4 * u, len - 1);
            if constexpr (sizeof(T) == sizeof(__half)) {
                // A choice between two addresses and not between two loads: a branch would let one load wait for the other.
                const __half* own = fresh + (size_t)max(key - from, 0) * 3 * D;
                k[u] = asr_two(key < from ? kb + (size_t)key * 64 : own + D, lane);
                v[u] = asr_two(key < from ? vb + (size_t)key * 64 : own + 2 * D, lane);
            } else if (key < from) {
                k[u] = asr_two(kb + (size_t)key * 64, lane);
                v[u] = asr_two(vb + (size_t)key * 64, lane);
            } else {
                k[u] = asr_two(fresh + (size_t)(key - from) * 3 * D + D, lane);
                v[u] = asr_two(fresh + (size_t)(key - from) * 3 * D + 2 * D, lane);
            }
        }
        float s[N][U];
        #pragma unroll
        for (int i = 0; i < N; ++i)
            #pragma unroll
            for (int u = 0; u < U; ++u) s[i][u] = fmaf(q[i].x, k[u].x, q[i].y * k[u].y);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            #pragma unroll
            for (int i = 0; i < N; ++i)
                #pragma unroll
                for (int u = 0; u < U; ++u) s[i][u] += __shfl_xor_sync(0xffffffffu, s[i][u], o);
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            float now = top[i];
            #pragma unroll
            for (int u = 0; u < U; ++u) {
                if (j + 4 * u >= len || j + 4 * u > from + i) s[i][u] = -INFINITY;
                now = fmaxf(now, s[i][u]);
            }
            const float shrink = (top[i] == -INFINITY) ? 0.0f : __expf(fmaxf(top[i] - now, -80.0f));
            sum[i] *= shrink; a0[i] *= shrink; a1[i] *= shrink;
            top[i] = now;
            #pragma unroll
            for (int u = 0; u < U; ++u) {
                const float p = (s[i][u] == -INFINITY) ? 0.0f : __expf(fmaxf(s[i][u] - now, -80.0f));
                sum[i] += p;
                a0[i] = fmaf(p, v[u].x, a0[i]);
                a1[i] = fmaf(p, v[u].y, a1[i]);
            }
        }
    }
    __shared__ float s_top[N][4], s_sum[N][4];
    __shared__ float2 s_acc[N][4][32];
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        if (lane == 0) { s_top[i][warp] = top[i]; s_sum[i][warp] = sum[i]; }
        s_acc[i][warp][lane] = make_float2(a0[i], a1[i]);
    }
    __syncthreads();
    for (int i = warp; i < N; i += 4) {
        const float g = fmaxf(fmaxf(s_top[i][0], s_top[i][1]), fmaxf(s_top[i][2], s_top[i][3]));
        float l = 0.0f, o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float c = (s_top[i][w] > -INFINITY) ? __expf(fmaxf(s_top[i][w] - g, -80.0f)) : 0.0f;
            l = fmaf(c, s_sum[i][w], l);
            o0 = fmaf(c, s_acc[i][w][lane].x, o0);
            o1 = fmaf(c, s_acc[i][w][lane].y, o1);
        }
        const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
        asr_put_two(Out + ((size_t)(b * N + i) * H + h) * 64, lane, o0 * inv, o1 * inv);
    }
}
extern "C" __global__ void asr_draft_self_attn(
    const __half* QKV, __half* k_cache, __half* v_cache, __half* Out, const int* at, const int* finished, int H, int steps, float scale)
{
    asr_rows_self_attn<1>(QKV, k_cache, v_cache, Out, at, finished, H, steps, scale, (int)blockIdx.x);
}
extern "C" __global__ void asr_pass_self_attn_f32(
    const float* QKV, __half* k_cache, __half* v_cache, float* Out, const int* at, const int* finished, int H, int steps, float scale)
{
    asr_rows_self_attn<ASR_CHECKS>(QKV, k_cache, v_cache, Out, at, finished, H, steps, scale, (int)blockIdx.x);
}
extern "C" __global__ void asr_pass_self_attn_f16(
    const __half* QKV, __half* k_cache, __half* v_cache, __half* Out, const int* at, const int* finished, int H, int steps, float scale)
{
    asr_rows_self_attn<ASR_CHECKS>(QKV, k_cache, v_cache, Out, at, finished, H, steps, scale, (int)blockIdx.x);
}

// Online softmax over N queries whose sums lie in eight lanes per key: lane 8 c + p has the numbers 8 p .. 8 p + 7 of the values.
template <int N>
struct AsrOctets {
    float top[N], sum[N], acc[N][8];
    __device__ __forceinline__ void clear() {
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            top[i] = -INFINITY; sum[i] = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) acc[i][d] = 0.0f;
        }
    }
    __device__ __forceinline__ void raise(int i, float now) {
        if (now <= top[i]) return;
        const float shrink = (top[i] == -INFINITY) ? 0.0f : __expf(fmaxf(top[i] - now, -80.0f));
        sum[i] *= shrink;
        #pragma unroll
        for (int d = 0; d < 8; ++d) acc[i][d] *= shrink;
        top[i] = now;
    }
    // Adds up the four groups of lanes, then the four warps, then the splits of a head: the last block of a head to finish does it.
    // `partial` keeps 96 floats per query and split. Row i of the head goes to Out + i * rows_apart.
    template <typename T>
    __device__ __forceinline__ void finish(float* partial, int* arrived, T* Out, int head, int sp, int splits, int rows_apart) {
        const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
        #pragma unroll
        for (int o = 8; o <= 16; o <<= 1)
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                const float t = __shfl_xor_sync(0xffffffffu, top[i], o), s = __shfl_xor_sync(0xffffffffu, sum[i], o);
                float a[8];
                #pragma unroll
                for (int d = 0; d < 8; ++d) a[d] = __shfl_xor_sync(0xffffffffu, acc[i][d], o);
                raise(i, t);
                const float c = (t == -INFINITY) ? 0.0f : __expf(fmaxf(t - top[i], -80.0f));
                sum[i] = fmaf(c, s, sum[i]);
                #pragma unroll
                for (int d = 0; d < 8; ++d) acc[i][d] = fmaf(c, a[d], acc[i][d]);
            }
        __shared__ float s_top[N][4], s_sum[N][4], s_acc[N][4][64];
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            if (lane == 0) { s_top[i][warp] = top[i]; s_sum[i][warp] = sum[i]; }
            #pragma unroll
            for (int d = 0; d < 8; ++d) if (lane < 8) s_acc[i][warp][8 * lane + d] = acc[i][d];
        }
        __syncthreads();
        if (warp != 0) return;
        float* part = partial + (size_t)head * splits * N * 96;
        for (int i = 0; i < N; ++i) {
            const float g = fmaxf(fmaxf(s_top[i][0], s_top[i][1]), fmaxf(s_top[i][2], s_top[i][3]));
            float l = 0.0f, o0 = 0.0f, o1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float c = (s_top[i][w] > -INFINITY) ? __expf(fmaxf(s_top[i][w] - g, -80.0f)) : 0.0f;
                l = fmaf(c, s_sum[i][w], l);
                o0 = fmaf(c, s_acc[i][w][2 * lane], o0);
                o1 = fmaf(c, s_acc[i][w][2 * lane + 1], o1);
            }
            float* mine = part + (size_t)(i * splits + sp) * 96;
            reinterpret_cast<float2*>(mine)[lane] = make_float2(o0, o1);
            if (lane == 0) *reinterpret_cast<float2*>(mine + 64) = make_float2(g, l);
        }
        __threadfence();
        int before = 0;
        __syncwarp();
        if (lane == 0) before = atomicAdd(arrived + head, 1);
        if (__shfl_sync(0xffffffffu, before, 0) != splits - 1) return;
        __threadfence();
        if (lane == 0) arrived[head] = 0;
        for (int i = 0; i < N; ++i, part += splits * 96) {
            const float2 tl = (lane < splits) ? *reinterpret_cast<const float2*>(part + lane * 96 + 64) : make_float2(-INFINITY, 0.0f);
            float g = tl.x;
            for (int o = 16; o > 0; o >>= 1) g = fmaxf(g, __shfl_xor_sync(0xffffffffu, g, o));
            const float c = (tl.x > -INFINITY) ? __expf(fmaxf(tl.x - g, -80.0f)) : 0.0f;
            const float l = tf_warp_sum(c * tl.y), inv = (l > 0.0f) ? 1.0f / l : 0.0f;
            float o0 = 0.0f, o1 = 0.0f;
            for (int k = 0; k < splits; ++k) {
                const float ck = __shfl_sync(0xffffffffu, c, k);
                const float2 v = reinterpret_cast<const float2*>(part + k * 96)[lane];
                o0 = fmaf(ck, v.x, o0);
                o1 = fmaf(ck, v.y, o1);
            }
            asr_put_two(Out + (size_t)i * rows_apart, lane, o0 * inv, o1 * inv);
        }
    }
};

// Cross attention of the ASR_CHECKS rows of a window, which share one read of its keys and values [B, H, T, 64]. Q and Out are
// [B * ASR_CHECKS, H, 64]. T is a multiple of 4. Grid: (B * H, splits <= 32, 1), Block: (128, 1, 1).
template <typename Row>
__device__ __forceinline__ void asr_rows_cross_attn(
    const Row* __restrict__ Q, const __half* __restrict__ k_cache, const __half* __restrict__ v_cache, float* __restrict__ partial,
    int* __restrict__ arrived, Row* __restrict__ Out, const int* __restrict__ finished, int H, int T, int splits, int stream, float scale)
{
    constexpr int U = 2, N = ASR_CHECKS;
    const int bh = (int)blockIdx.x, sp = (int)blockIdx.y, b = bh / H, h = bh - b * H, tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int fours = finished && finished[b] ? 0 : T >> 2, from = (int)((int64_t)sp * fours / splits), to = (int)((int64_t)(sp + 1) * fours / splits);
    const size_t first = ((size_t)b * N * H + h) * 64;
    float4 q[N][2];
    #pragma unroll
    for (int i = 0; i < N; ++i)
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            const Row* row = Q + first + (size_t)i * H * 64;
            const float2 a = asr_two(row, (lane & 7) * 4 + 2 * f), c = asr_two(row, (lane & 7) * 4 + 2 * f + 1);
            q[i][f] = make_float4(a.x * scale, a.y * scale, c.x * scale, c.y * scale);
        }
    const uint4* kb = reinterpret_cast<const uint4*>(k_cache + (size_t)bh * T * 64) + lane;
    const uint4* vb = reinterpret_cast<const uint4*>(v_cache + (size_t)bh * T * 64) + lane;
    AsrOctets<N> all;
    all.clear();
    for (int j = from + warp; j < to; j += 4 * U) {
        uint4 ku[U], vu[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const size_t t = (size_t)min(j + 4 * u, to - 1) * 32;
            ku[u] = stream ? tf_ld_cs_u4(kb + t) : kb[t];
            vu[u] = stream ? tf_ld_cs_u4(vb + t) : vb[t];
        }
        float s[N][U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const float4 x = tf_unpack_half4_u2(make_uint2(ku[u].x, ku[u].y)), y = tf_unpack_half4_u2(make_uint2(ku[u].z, ku[u].w));
            #pragma unroll
            for (int i = 0; i < N; ++i) s[i][u] = tf_dot4(q[i][0], x) + tf_dot4(q[i][1], y);
        }
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1)
            #pragma unroll
            for (int i = 0; i < N; ++i)
                #pragma unroll
                for (int u = 0; u < U; ++u) s[i][u] += __shfl_xor_sync(0xffffffffu, s[i][u], o);
        const bool two = j + 4 < to;
        float v[U][8];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const float4 x = tf_unpack_half4_u2(make_uint2(vu[u].x, vu[u].y)), y = tf_unpack_half4_u2(make_uint2(vu[u].z, vu[u].w));
            v[u][0] = x.x; v[u][1] = x.y; v[u][2] = x.z; v[u][3] = x.w; v[u][4] = y.x; v[u][5] = y.y; v[u][6] = y.z; v[u][7] = y.w;
        }
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            all.raise(i, two ? fmaxf(s[i][0], s[i][1]) : s[i][0]);
            const float p0 = __expf(fmaxf(s[i][0] - all.top[i], -80.0f)), p1 = two ? __expf(fmaxf(s[i][1] - all.top[i], -80.0f)) : 0.0f;
            all.sum[i] += p0 + p1;
            #pragma unroll
            for (int d = 0; d < 8; ++d) all.acc[i][d] = fmaf(p0, v[0][d], fmaf(p1, v[1][d], all.acc[i][d]));
        }
    }
    all.finish(partial, arrived, Out + first, bh, sp, splits, H * 64);
}

extern "C" __global__ void asr_pass_cross_attn_f32(
    const float* Q, const __half* k_cache, const __half* v_cache, float* partial, int* arrived, float* Out, const int* finished, int H, int T, int splits,
    int stream, float scale)
{
    asr_rows_cross_attn(Q, k_cache, v_cache, partial, arrived, Out, finished, H, T, splits, stream, scale);
}
extern "C" __global__ void asr_pass_cross_attn_f16(
    const __half* Q, const __half* k_cache, const __half* v_cache, float* partial, int* arrived, __half* Out, const int* finished, int H, int T, int splits,
    int stream, float scale)
{
    asr_rows_cross_attn(Q, k_cache, v_cache, partial, arrived, Out, finished, H, T, splits, stream, scale);
}

// Cross attention of one row per window over the 4-bit cache of asr_cross_kv_scatter4_f16.
// Grid: (B * H, splits <= 32, 1), Block: (128, 1, 1).
extern "C" __global__ void asr_draft_cross_attn(
    const __half* __restrict__ Q, const uint4* __restrict__ k4, const uint4* __restrict__ v4, const __half* __restrict__ k_step,
    const __half* __restrict__ v_step, float* __restrict__ partial, int* __restrict__ arrived, __half* __restrict__ Out,
    const int* __restrict__ finished, int H, int T, int splits, int stream, float scale)
{
    constexpr int U = 2;
    const int bh = (int)blockIdx.x, sp = (int)blockIdx.y, b = bh / H, tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, c = lane >> 3;
    const int groups = (T + 15) >> 4, here = finished[b] ? 0 : groups;
    const int from = (int)((int64_t)sp * here / splits), to = (int)((int64_t)(sp + 1) * here / splits);
    const uint4 qw = reinterpret_cast<const uint4*>(Q + (size_t)bh * 64)[lane & 7];
    const __half2 by = __float2half2_rn(scale), middle = __float2half2_rn(24.0f);
    const __half2 q[4] = { __hmul2(asr_bits_h2(qw.x), by), __hmul2(asr_bits_h2(qw.y), by), __hmul2(asr_bits_h2(qw.z), by), __hmul2(asr_bits_h2(qw.w), by) };
    const size_t base = (size_t)bh * groups;
    AsrOctets<1> all;
    all.clear();
    float stepped = 0.0f;  // the sum of weight times step: the bits of a value read as 24 steps more than it is
    for (int j = from + warp; j < to; j += 4 * U) {
        uint4 ku[U], vu[U];
        uint2 ks[U], vs[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const size_t g = base + min(j + 4 * u, to - 1);
            ku[u] = stream ? tf_ld_cs_u4(k4 + g * 32 + lane) : k4[g * 32 + lane];
            vu[u] = stream ? tf_ld_cs_u4(v4 + g * 32 + lane) : v4[g * 32 + lane];
            ks[u] = *reinterpret_cast<const uint2*>(k_step + g * 16 + 4 * c);
            vs[u] = *reinterpret_cast<const uint2*>(v_step + g * 16 + 4 * c);
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (j + 4 * u >= to) break;
            const uint32_t kw[4] = { ku[u].x, ku[u].y, ku[u].z, ku[u].w }, vw[4] = { vu[u].x, vu[u].y, vu[u].z, vu[u].w };
            const float4 kf = tf_unpack_half4_u2(ks[u]), vf = tf_unpack_half4_u2(vs[u]);
            const float kst[4] = { kf.x, kf.y, kf.z, kf.w }, vst[4] = { vf.x, vf.y, vf.z, vf.w };
            float s[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                __half2 d = __hmul2(__hsub2(asr_pair4(kw[r], 0), middle), q[0]);
                #pragma unroll
                for (int i = 1; i < 4; ++i) d = __hfma2(__hsub2(asr_pair4(kw[r], i), middle), q[i], d);
                const float2 f = __half22float2(d);
                s[r] = f.x + f.y;
            }
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1)
                #pragma unroll
                for (int r = 0; r < 4; ++r) s[r] += __shfl_xor_sync(0xffffffffu, s[r], o);
            float now = -INFINITY;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                s[r] = (j + 4 * u) * 16 + 4 * c + r < T ? s[r] * kst[r] : -INFINITY;
                now = fmaxf(now, s[r]);
            }
            if (now > all.top[0]) stepped *= (all.top[0] == -INFINITY) ? 0.0f : __expf(fmaxf(all.top[0] - now, -80.0f));
            all.raise(0, now);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float p = (s[r] == -INFINITY) ? 0.0f : __expf(fmaxf(s[r] - all.top[0], -80.0f)), pv = p * vst[r];
                all.sum[0] += p;
                stepped += pv;
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    const int at = (d >> 1) * 4 + (d & 1) * 16;
                    const uint32_t bits = at <= 19 ? vw[r] << (19 - at) : vw[r] >> (at - 19);
                    all.acc[0][d] = fmaf(pv, __uint_as_float((bits & 0x00780000u) | 0x41800000u), all.acc[0][d]);
                }
            }
        }
    }
    #pragma unroll
    for (int d = 0; d < 8; ++d) all.acc[0][d] -= 24.0f * stepped;
    all.finish(partial, arrived, Out + (size_t)bh * 64, bh, sp, splits, 0);
}

#if __CUDA_ARCH__ >= 750
// 16 rows of A times 8 columns of B over 16 numbers. Lane 4 g + t has the numbers 2 t, 2 t + 1 of row g (a0) and of row g + 8 (a1), the
// same eight further on (a2, a3), and those of column g (b0, b1). c: rows g, g + 8 against the columns 2 t, 2 t + 1.
__device__ __forceinline__ void asr_mma16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a2), "r"(a3), "r"(b1));
#endif
}

// The tiles of a warp in block `part` of a product with a matrix of asr_pack4: sixteen rows of its own, or with `cut` a quarter of the
// columns of sixteen rows that the block shares. A matrix with few rows would leave most cores idle otherwise.
struct AsrShare {
    int row, from, across, K;
    __device__ __forceinline__ AsrShare(int part, int K_, bool cut) : K(K_) {
        const int warp = (int)threadIdx.x >> 5, all = K_ >> 6;
        row = cut ? part : part * 4 + warp;
        from = cut ? (warp * all) >> 2 : 0;
        across = cut ? (((warp + 1) * all) >> 2) - from : all;
    }
    __device__ __forceinline__ size_t first() const { return (size_t)row * (K >> 6) + from; }
};

// The tiles of a warp times eight rows x [8, K] in FP16. Lane 4 g + t ends with row g (sums[0], sums[1]) and row g + 8 (sums[2], sums[3])
// against the rows 2 t and 2 t + 1 of x. K is a multiple of 64. The loads of many tiles are on their way at once.
__device__ __forceinline__ void asr_walk4(float (&sums)[4], const AsrShare& mine, const uint4* w, const uint32_t* step, const __half* x) {
    constexpr int U = 12;
    const int lane = (int)threadIdx.x & 31, g = lane >> 2, t = lane & 3, across = mine.across;
    const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)g * mine.K + 16 * t) + mine.from * 8;
    sums[0] = sums[1] = sums[2] = sums[3] = 0.0f;
    w += mine.first() * 32 + lane; step += mine.first() * 8 + g;
    for (int c = 0; c < across; c += U) {
        uint4 tile[U], xv[U][2];
        uint32_t steps[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (c + u >= across) break;
            tile[u] = tf_ld_cs_u4(w + (size_t)(c + u) * 32);
            steps[u] = step[(c + u) * 8];
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (c + u >= across) break;
            xv[u][0] = xr[(c + u) * 8]; xv[u][1] = xr[(c + u) * 8 + 1];
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (c + u >= across) break;
            const uint4 a = tile[u], xa = xv[u][0], xb = xv[u][1];
            const uint32_t sv = steps[u];
            const __half2 m24 = __float2half2_rn(-24.0f), s0 = asr_bits_h2((sv & 0xffffu) * 0x10001u), s1 = asr_bits_h2((sv >> 16) * 0x10001u);
            const __half2 c0 = __hmul2(s0, m24), c1 = __hmul2(s1, m24);
            const uint32_t xw[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t up = k < 2 ? a.x : a.y, down = k < 2 ? a.z : a.w;
                const int i = (k & 1) * 2;
                asr_mma16(sums, asr_h2_bits(__hfma2(asr_pair4(up, i), s0, c0)), asr_h2_bits(__hfma2(asr_pair4(down, i), s1, c1)),
                          asr_h2_bits(__hfma2(asr_pair4(up, i + 1), s0, c0)), asr_h2_bits(__hfma2(asr_pair4(down, i + 1), s1, c1)), xw[2 * k], xw[2 * k + 1]);
            }
        }
    }
}

struct AsrDraftProduct {
    const __half* X; const uint4* W; const uint32_t* step; const float* bias; void* Y;
    const float *ln_w, *ln_b; __half* normed; int* arrived;
    int M, N, K; float eps;
};

// X [M, K] times a matrix of asr_pack4 [N, K], plus bias. OUT 0: FP16. 1: its exact GELU. 2: added to the FP32 residual Y, which the last
// block then normalizes for the next product. A block writes 64 columns, so no two blocks share a cache line of the residual.
// X has room for a multiple of 8 rows. Grid: (ceil(M / 8), N / 64, 1), or with a cut in K (ceil(M / 8), N / 16, 1). Block: (128, 1, 1).
__device__ __forceinline__ void asr_draft_product(const AsrDraftProduct& p, int OUT) {
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int group = (int)blockIdx.x, first = group * 8, parts = (int)gridDim.y;
    const bool cut = parts * 64 > p.N;
    const AsrShare mine((int)blockIdx.y, p.K, cut);
    float sums[4];
    asr_walk4(sums, mine, p.W, p.step, p.X + (size_t)first * p.K);
    if (cut) {
        __shared__ float quarter[4][4][32];
        #pragma unroll
        for (int i = 0; i < 4; ++i) quarter[warp][i][lane] = sums[i];
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) sums[i] = quarter[0][i][lane] + quarter[1][i][lane] + quarter[2][i][lane] + quarter[3][i][lane];
    }
    if (!cut || warp == 0) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = mine.row * 16 + g + 8 * h;
            const float bias = p.bias[n];
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int m = first + 2 * t + e;
                if (m >= p.M) continue;
                float v = sums[2 * h + e] + bias;
                if (OUT == 1) v = tf_geluf(v);
                if (OUT == 2) static_cast<float*>(p.Y)[(size_t)m * p.N + n] += v;
                else static_cast<__half*>(p.Y)[(size_t)m * p.N + n] = __float2half(v);
            }
        }
    }
    if (OUT == 2 && asr_last_block(p.arrived + group, parts))
        asr_norm_rows(static_cast<const float*>(p.Y), p.ln_w, p.ln_b, p.normed, first, min(8, p.M - first), p.N, p.eps);
}
extern "C" __global__ void asr_draft_product_f16(AsrDraftProduct p) { asr_draft_product(p, 0); }
extern "C" __global__ void asr_draft_product_gelu(AsrDraftProduct p) { asr_draft_product(p, 1); }
extern "C" __global__ void asr_draft_product_add(AsrDraftProduct p) { asr_draft_product(p, 2); }

// The output head of the copy and the best allowed token of each row. The last block notes the tokens as drafts and moves every row on.
// draft is [M, ASR_CHECKS]: the token that a round starts with, then the drafts. Grid: (ceil(M / 8), ceil(V / 64), 1), Block: (128, 1, 1).
extern "C" __global__ void asr_draft_head(
    const __half* __restrict__ X, const uint4* __restrict__ W, const uint32_t* __restrict__ step, const uint8_t* __restrict__ suppress,
    unsigned long long* __restrict__ best, int* __restrict__ arrived, const int* __restrict__ pos, int* __restrict__ at,
    int* __restrict__ cur_tok, int* __restrict__ draft, int M, int V, int K)
{
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int first = (int)blockIdx.x * 8, part = (int)blockIdx.y, tile = part * 4 + warp;
    float sums[4];
    asr_walk4(sums, AsrShare(part, K, false), W, step, X + (size_t)first * K);
    unsigned long long key[2] = { 0ull, 0ull };
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = tile * 16 + g + 8 * h;
        if (n >= V || (suppress && suppress[n])) continue;
        #pragma unroll
        for (int e = 0; e < 2; ++e) key[e] = max(key[e], asr_token_key(sums[2 * h + e], n));
    }
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        #pragma unroll
        for (int o = 4; o <= 16; o <<= 1) key[e] = max(key[e], __shfl_xor_sync(0xffffffffu, key[e], o));
        const int m = first + 2 * t + e;
        if (g == 0 && m < M && key[e] > *const_cast<const volatile unsigned long long*>(best + m)) atomicMax(best + m, key[e]);
    }
    if (!asr_last_block(arrived, (int)(gridDim.x * gridDim.y))) return;
    for (int b = tid; b < M; b += 128) {
        const unsigned long long k = atomicExch(best + b, 0ull);
        const int token = k ? (int)(0xffffffffu - (uint32_t)k) : 0, i = at[b] - pos[b] + 1;
        if (i < ASR_CHECKS) draft[b * ASR_CHECKS + i] = token;
        cur_tok[b] = token;
        at[b] += 1;
    }
}

// Sixteen rows of a matrix in FP16 times eight rows x [8, K] in FP32. For the matrix instructions each number of x becomes the sum of two
// in FP16. Lane 4 g + t ends with row g (sums[0], sums[1]) and row g + 8 (sums[2], sums[3]) against the rows 2 t and 2 t + 1 of x.
// K is a multiple of 64. `up` and `down` are the rows g and g + 8.
__device__ __forceinline__ void asr_walk16(float (&sums)[4], const __half* up, const __half* down, const float* x, int K) {
    constexpr int U = 6;
    const int lane = (int)threadIdx.x & 31, g = lane >> 2, t = lane & 3, across = K >> 6;
    sums[0] = sums[1] = sums[2] = sums[3] = 0.0f;
    const uint4 *ur = reinterpret_cast<const uint4*>(up + 16 * t), *dr = reinterpret_cast<const uint4*>(down + 16 * t);
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t)g * K + 16 * t);
    for (int c = 0; c < across; c += U) {
        uint4 a[U][2], b[U][2];
        float4 v[U][4];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (c + u >= across) break;
            #pragma unroll
            for (int i = 0; i < 2; ++i) { a[u][i] = tf_ld_cs_u4(ur + (c + u) * 8 + i); b[u][i] = tf_ld_cs_u4(dr + (c + u) * 8 + i); }
            #pragma unroll
            for (int k = 0; k < 4; ++k) v[u][k] = xr[(c + u) * 16 + k];
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (c + u >= across) break;
            const uint32_t aw[8] = { a[u][0].x, a[u][0].y, a[u][0].z, a[u][0].w, a[u][1].x, a[u][1].y, a[u][1].z, a[u][1].w };
            const uint32_t bw[8] = { b[u][0].x, b[u][0].y, b[u][0].z, b[u][0].w, b[u][1].x, b[u][1].y, b[u][1].z, b[u][1].w };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 n = v[u][k];
                const __half2 h0 = __floats2half2_rn(n.x, n.y), h1 = __floats2half2_rn(n.z, n.w);
                const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                const __half2 l0 = __floats2half2_rn(n.x - f0.x, n.y - f0.y), l1 = __floats2half2_rn(n.z - f1.x, n.w - f1.y);
                asr_mma16(sums, aw[2 * k], bw[2 * k], aw[2 * k + 1], bw[2 * k + 1], asr_h2_bits(h0), asr_h2_bits(h1));
                asr_mma16(sums, aw[2 * k], bw[2 * k], aw[2 * k + 1], bw[2 * k + 1], asr_h2_bits(l0), asr_h2_bits(l1));
            }
        }
    }
}

// What a product of a pass does with its sums
enum { ASR_TO_F32, ASR_TO_GELU, ASR_ADD_NORM, ASR_BEST, ASR_LOGITS_F16, ASR_LOGITS_F32 };
struct AsrPassProduct {
    const float* X; const __half* W; const float* bias; void* Y;
    const float *ln_w, *ln_b; float* normed; int* arrived; const uint8_t* suppress;
    int N, K, out, keep; float eps;
};

// X [8 B, K] in FP32 times W [N, K] in FP16, plus bias, for passes of ASR_CHECKS rows per window. ADD_NORM: to the residual Y, which the
// last block then normalizes for the next product. BEST: the best allowed token of each row into Y, see asr_token_key. LOGITS: only the
// first `keep` rows of each window, [B * keep, N]. Grid: (B, ceil(N / 64), 1), Block: (128, 1, 1).
extern "C" __global__ void asr_pass_product(AsrPassProduct p) {
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int b = (int)blockIdx.x, n0 = ((int)blockIdx.y * 4 + warp) * 16 + g;
    float sums[4];
    asr_walk16(sums, p.W + (size_t)min(n0, p.N - 1) * p.K, p.W + (size_t)min(n0 + 8, p.N - 1) * p.K, p.X + (size_t)b * 8 * p.K, p.K);
    unsigned long long key[2] = { 0ull, 0ull };
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = n0 + 8 * h;
        if (n >= p.N) continue;
        const float bias = p.bias ? p.bias[n] : 0.0f;
        const bool allowed = !(p.suppress && p.suppress[n]);
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int s = 2 * t + e;
            const float v = sums[2 * h + e] + bias;
            if (p.out == ASR_BEST) {
                if (allowed) key[e] = max(key[e], asr_token_key(v, n));
            } else if (p.out == ASR_LOGITS_F16 || p.out == ASR_LOGITS_F32) {
                if (s >= p.keep) continue;
                const size_t at = ((size_t)b * p.keep + s) * p.N + n;
                if (p.out == ASR_LOGITS_F16) static_cast<__half*>(p.Y)[at] = __float2half(v);
                else static_cast<float*>(p.Y)[at] = v;
            } else {
                float* y = static_cast<float*>(p.Y) + ((size_t)b * 8 + s) * p.N + n;
                *y = p.out == ASR_ADD_NORM ? *y + v : p.out == ASR_TO_GELU ? tf_geluf(v) : v;
            }
        }
    }
    if (p.out == ASR_BEST) {
        unsigned long long* best = static_cast<unsigned long long*>(p.Y) + (size_t)b * 8;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            #pragma unroll
            for (int o = 4; o <= 16; o <<= 1) key[e] = max(key[e], __shfl_xor_sync(0xffffffffu, key[e], o));
            const int s = 2 * t + e;
            if (g == 0 && key[e] > *const_cast<const volatile unsigned long long*>(best + s)) atomicMax(best + s, key[e]);
        }
    }
    if (p.out == ASR_ADD_NORM && asr_last_block(p.arrived + b, (int)gridDim.y))
        asr_norm_rows(static_cast<const float*>(p.Y), p.ln_w, p.ln_b, p.normed, b * 8, 8, p.N, p.eps);
}
#endif

// The rows from .. from + keep - 1 of each window of a pass, [B, ASR_CHECKS, D] in FP32 -> [B, keep, D] in FP16 or FP32.
// Grid: (ceil(D / 64), B * keep, 1), Block: (64, 1, 1).
extern "C" __global__ void asr_pass_rows(const float* __restrict__ rows, void* __restrict__ out, int from, int keep, int D, int to_f16) {
    const int d = (int)(blockIdx.x * blockDim.x + threadIdx.x), i = (int)blockIdx.y;
    if (d >= D) return;
    const float v = rows[((size_t)(i / keep) * ASR_CHECKS + from + i % keep) * D + d];
    if (to_f16) static_cast<__half*>(out)[(size_t)i * D + d] = __float2half(v);
    else static_cast<float*>(out)[(size_t)i * D + d] = v;
}

// The first token behind the prompt is there: every window starts its rounds from it. Grid: (ceil(B / 64), 1, 1), Block: (64, 1, 1).
extern "C" __global__ void asr_draft_begin(
    const int* __restrict__ d_step, const int* __restrict__ cur_tok, int* __restrict__ pos, int* __restrict__ at, int* __restrict__ draft,
    int* __restrict__ out_ids, int* __restrict__ rounds, AsrWhisperGreedyParams p)
{
    const int b = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (b == 0) *rounds = 0;
    if (b >= p.B) return;
    pos[b] = at[b] = *d_step;
    draft[b * ASR_CHECKS] = cur_tok[b];
    for (int i = *d_step + 1; i < p.max_total; ++i) out_ids[(size_t)b * p.max_total + i] = p.pad_id;
}

// best [B, ASR_CHECKS] is what the decoder puts behind the token that the round started with and behind each draft. A window takes these
// tokens up to the first one that its draft did not foresee. notes is a ring of four in host memory, one entry per round: the length of
// the longest text once all windows have ended, else minus the number of drafts that held in the windows that go on, on average and
// rounded up. One block of 128 threads.
extern "C" __global__ void asr_draft_commit(
    unsigned long long* __restrict__ best, int* __restrict__ pos, int* __restrict__ at, int* __restrict__ cur_tok, int* __restrict__ draft,
    int* __restrict__ out_ids, int* __restrict__ finished, int* __restrict__ rounds, int* __restrict__ notes, AsrWhisperGreedyParams p)
{
    __shared__ int held[128], open[128];
    const int tid = (int)threadIdx.x;
    held[tid] = open[tid] = 0;
    for (int b = tid; b < p.B; b += (int)blockDim.x) {
        const int before = pos[b];
        bool going = !finished[b];
        for (int s = 0; s < ASR_CHECKS; ++s) {
            const unsigned long long key = best[b * ASR_CHECKS + s];
            best[b * ASR_CHECKS + s] = 0ull;
            if (!going) continue;
            const int token = key ? (int)(0xffffffffu - (uint32_t)key) : 0;
            pos[b] += 1;
            out_ids[(size_t)b * p.max_total + pos[b]] = token;
            cur_tok[b] = token;
            if (token == p.eos_id || pos[b] + 1 >= p.max_total) finished[b] = 1;
            going = !finished[b] && s + 1 < ASR_CHECKS && draft[b * ASR_CHECKS + s + 1] == token;
        }
        at[b] = pos[b];
        draft[b * ASR_CHECKS] = cur_tok[b];
        if (!finished[b]) { held[tid] += pos[b] - before - 1; open[tid] += 1; }
    }
    __syncthreads();
    if (tid != 0) return;
    int sum = 0, left = 0, longest = 0;
    for (int t = 0; t < (int)blockDim.x; ++t) { sum += held[t]; left += open[t]; }
    for (int b = 0; b < p.B; ++b) longest = max(longest, pos[b] + 1);
    notes[*rounds & 3] = left ? -((sum + left - 1) / left) : longest;
    *rounds += 1;
}
