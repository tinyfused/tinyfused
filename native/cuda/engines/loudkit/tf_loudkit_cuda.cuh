// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA LoudKit & Chatterbox Unified Kernel Suite (NVRTC-compiled)
// Covers:
//   - loudreader/loudr-1 (16L Llama GQA4, single decode, K=2 single_path CFM, HiFT FP32)
//   - loudreader/loudr-1-turbo (16L + fusion_mtp2 head2/fuse, K=1 CFM, HiFT FP32)
//   - ResembleAI/chatterbox English & Multilingual (30L MHA16, B=2 CFG, K=10 CFG CFM, HiFT FP32)
//
// Zero PyTorch / ONNX / cuDNN / cuFFT dependencies. Designed for 0 B stack / 0 B spills on sm_86.
#pragma once
#include "tf_cuda_common.cuh"
#include "tf_cuda_conv1d.cuh"

// =========================================================================
// 0. SHARED PARAMETER STRUCTS & ZERO-STACK MATH / PHILOX PRIMITIVES
// =========================================================================

struct LkBf12PackParams {
    int N, K, esc_cap, pad0;
};

struct LkBf12RawEsc {
    int32_t row;
    uint16_t col;
    uint16_t val_bits;
};

// Matches C++ LkT3State byte-for-byte!
struct LkT3State {
    int step;            // token counter (Philox counter & EOS floor check)
    int pair_idx;        // KV slot counter (advances once per pair in fusion_mtp2, once per tok in single)
    int kv_pos;          // RoPE & KV write position = prefill_len + pair_idx
    int speech_pos;      // speech_pos_emb index = prefix_slots + pair_idx + 1
    int max_new_tokens;  // cap
    int eos_floor;       // stop_token masked while step < eos_floor
    int stop_token;      // 6562
    int done;            // 1 once stopped or capped
    int valid_second;    // 1 if fusion_mtp2 second token is active & recorded
    int cur_tok_a;       // most recent first token
    int cur_tok_b;       // most recent second token (fusion_mtp2)
    int n_out;           // number of emitted tokens in out_tokens
    int peak_at;         // step of max EOS probability (-1 if none)
    int use_min_p;       // 1 if min_p > 0
    int observe_eos;     // 1 if stop_token EOS peak tracking enabled
    int greedy;          // 1 to skip Gumbel noise (argmax of filtered logits)
    int cfg_batch;       // 1 (loudr-1/turbo) or 2 (Chatterbox CFG)
    float cfg_weight;    // 0.0 (loudr-1/turbo) or 0.5 (Chatterbox CFG)
    int reading;         // pair_idx * 256 + number of the weight matrix that the decoder reads now, for lk_t3_read_ahead
    uint64_t seed;       // stage seed for Philox-4x32-10
    double peak_prob;    // max EOS probability observed for step > eos_floor
    double temperature;  // default 0.8
    double rep_penalty;  // default 1.2
    double min_p_log;    // log(min_p)
    const float* draws;  // [draw_rows, V] exponential numbers of the caller, or null for Philox
    int draw_rows;       // the numbers of token i are in row i % draw_rows
};

// Zero-stack Cody-Waite 2-part range-reduced FP32 sin/cos (eliminates libdevice local stack!)
__device__ __forceinline__ float lk_sinf_cw(float x) {
    float k = rintf(x * 0.15915494309189535f);
    float r = fmaf(k, -6.2831854820251465f, x);
    r = fmaf(k, 1.7484555314695172e-7f, r);
    return __sinf(r);
}

__device__ __forceinline__ void lk_sincosf_cw(float x, float* s, float* c) {
    float k = rintf(x * 0.15915494309189535f);
    float r = fmaf(k, -6.2831854820251465f, x);
    r = fmaf(k, 1.7484555314695172e-7f, r);
    __sincosf(r, s, c);
}

// Numerically stable exact FP32 Mish: x * tanh(softplus(x))
__device__ __forceinline__ float lk_mishf(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return x * __expf(x);
    float sp = log1pf(__expf(x));
    return x * tanhf(sp);
}

// Numerically stable exact FP32 ELU(alpha=1.0)
__device__ __forceinline__ float lk_eluf(float x) {
    return (x >= 0.0f) ? x : expm1f(fmaxf(x, -80.0f));
}

// Zero-stack exact FP64 cos(2*pi*u) for u in (0, 1) — accurate to < 1e-15 (IEEE FP64!)
__device__ __forceinline__ double lk_cos_2pi_f64(double u) {
    // Reduce u in (0, 1) to quadrant q in {0,1,2,3}, t in [-pi/4, pi/4]
    double qf = floor(u * 4.0 + 0.5);
    int q = ((int)qf) & 3;
    double x = (u - qf * 0.25) * 6.283185307179586476925286766559;
    double x2 = x * x;
    double c = 1.0 + x2 * (-0.5 + x2 * (4.16666666666666643537e-2
             + x2 * (-1.38888888888888730737e-3 + x2 * (2.48015873015705523050e-5
             + x2 * (-2.75573192101527561193e-7 + x2 * 2.08767542870815217583e-9)))));
    double s = x * (1.0 + x2 * (-1.66666666666666657415e-1
             + x2 * (8.33333333333333321769e-3 + x2 * (-1.98412698412696162807e-4
             + x2 * (2.75573192239332256421e-6 + x2 * (-2.50521083763502045811e-8
             + x2 * 1.60590438368216145994e-10))))));
    if (q == 0) return c;
    if (q == 1) return -s;
    if (q == 2) return -c;
    return s;
}

// Exact Random123 Philox-4x32-10 (verified against KAT_VECTORS!)
__device__ __forceinline__ uint4 lk_philox_4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint32_t k0, uint32_t k1)
{
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(c0, M0);
        uint32_t lo0 = c0 * M0;
        uint32_t hi1 = __umulhi(c2, M1);
        uint32_t lo1 = c2 * M1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    return make_uint4(c0, c1, c2, c3);
}

// Philox KAT verification kernel (runs on GPU to prove 3/3 bit-exactness)
extern "C" __global__ void lk_philox_kat(
    const uint32_t* __restrict__ ctrs, // [N, 4]
    const uint32_t* __restrict__ keys, // [N, 2]
    uint32_t* __restrict__ out,        // [N, 4]
    int N)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= N) return;
    uint4 r = lk_philox_4x32_10(
        ctrs[i * 4 + 0], ctrs[i * 4 + 1], ctrs[i * 4 + 2], ctrs[i * 4 + 3],
        keys[i * 2 + 0], keys[i * 2 + 1]);
    out[i * 4 + 0] = r.x;
    out[i * 4 + 1] = r.y;
    out[i * 4 + 2] = r.z;
    out[i * 4 + 3] = r.w;
}

// Native GPU Philox-4x32-10 Box-Muller Gaussian Field [rows, cols] FP32
// Reads seed from device pointer so Flow CUDA Graph replays cleanly for any seed!
extern "C" __global__ void lk_philox_gaussian_field_f32(
    const uint64_t* __restrict__ seed_ptr,
    uint32_t stream,
    int rows,
    int cols,
    float* __restrict__ out)
{
    int quads = (cols + 3) >> 2;
    int q = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (q >= quads || row >= rows) return;

    uint64_t seed = seed_ptr[0];
    uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFULL);
    uint32_t k1 = (uint32_t)(seed >> 32);
    uint4 r1 = lk_philox_4x32_10((uint32_t)q, (uint32_t)row, stream, 0u, k0, k1);
    uint4 r2 = lk_philox_4x32_10((uint32_t)q, (uint32_t)row, stream + 1u, 0u, k0, k1);

    constexpr double INV_2P32 = 1.0 / 4294967296.0;
    uint32_t a1[4] = { r1.x, r1.y, r1.z, r1.w };
    uint32_t a2[4] = { r2.x, r2.y, r2.z, r2.w };
    int base_c = q << 2;
    float* dst = out + (size_t)row * cols + base_c;

    #pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        if (base_c + lane < cols) {
            double u1 = ((double)a1[lane] + 0.5) * INV_2P32;
            double u2 = ((double)a2[lane] + 0.5) * INV_2P32;
            double z = sqrt(-2.0 * log(u1)) * lk_cos_2pi_f64(u2);
            dst[lane] = (float)z;
        }
    }
}

// =========================================================================
// 0b. GPU BF12 2-PLANE PACKER (for tfcuda::Bf12Pool::build) & GPU Q8_g32 QUANTIZER
// =========================================================================

extern "C" __global__ void lk_pack_bf12(
    const uint16_t* __restrict__ src,
    uint8_t* __restrict__ W_hi8,
    uint8_t* __restrict__ W_lo4,
    uint32_t* __restrict__ esc_cnt,
    LkBf12RawEsc* __restrict__ esc_raw,
    LkBf12PackParams p)
{
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int K2 = p.K >> 1;
    uint64_t total = (uint64_t)p.N * (uint64_t)K2;
    if (gid >= total) return;

    int row  = (int)(gid / (uint64_t)K2);
    int col0 = (int)(gid - (uint64_t)row * (uint64_t)K2) << 1;
    uint16_t wx = src[gid * 2 + 0];
    uint16_t wy = src[gid * 2 + 1];

    uint8_t hi0, lo0, hi1, lo1;
    {
        uint32_t h32 = (uint32_t)wx;
        uint32_t exp = (h32 >> 10) & 0x1Fu;
        uint32_t rb  = 3u + ((h32 >> 3) & 1u);
        uint32_t hr  = (h32 + rb) & ~7u;
        uint32_t hre = (hr >> 10) & 0x1Fu;
        if (exp >= 16u || hre >= 16u) {
            uint32_t slot = atomicAdd(esc_cnt, 1u);
            if ((int)slot < p.esc_cap) esc_raw[slot] = { row, (uint16_t)col0, wx };
            hi0 = 0u; lo0 = 0u;
        } else {
            hi0 = (uint8_t)(((hr >> 8) & 0x80u) | ((hr >> 7) & 0x7Fu));
            lo0 = (uint8_t)((hr >> 3) & 0xFu);
        }
    }
    {
        uint32_t h32 = (uint32_t)wy;
        uint32_t exp = (h32 >> 10) & 0x1Fu;
        uint32_t rb  = 3u + ((h32 >> 3) & 1u);
        uint32_t hr  = (h32 + rb) & ~7u;
        uint32_t hre = (hr >> 10) & 0x1Fu;
        if (exp >= 16u || hre >= 16u) {
            uint32_t slot = atomicAdd(esc_cnt, 1u);
            if ((int)slot < p.esc_cap) esc_raw[slot] = { row, (uint16_t)(col0 + 1), wy };
            hi1 = 0u; lo1 = 0u;
        } else {
            hi1 = (uint8_t)(((hr >> 8) & 0x80u) | ((hr >> 7) & 0x7Fu));
            lo1 = (uint8_t)((hr >> 3) & 0xFu);
        }
    }
    W_hi8[gid * 2 + 0] = hi0;
    W_hi8[gid * 2 + 1] = hi1;
    W_lo4[gid] = (uint8_t)(lo0 | (lo1 << 4));
}

// 1 warp = 1 group of 32 weights -> Zero-I2F Q8_g32 (int8 + fp16 scale)
extern "C" __global__ void lk_quant_f16_to_q8_g32(
    const __half* __restrict__ src,
    int8_t* __restrict__ out_q,
    __half* __restrict__ out_s,
    int total_groups)
{
    int wid = (int)blockIdx.x * ((int)blockDim.x >> 5) + ((int)threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    if (wid >= total_groups) return;

    float v = __half2float(src[(size_t)wid * 32 + lane]);
    float amax = tf_warp_max(fabsf(v));
    float scale = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
    float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    int q = (int)rintf(tf_clampf(v * inv_s, -127.0f, 127.0f));
    out_q[(size_t)wid * 32 + lane] = (int8_t)q;
    if (lane == 0) out_s[wid] = __float2half_rn(scale);
}

// =========================================================================
// 1. STAGE 1 (T3): COND ENCODER, PREFILL, ZERO-SYNC DECODE & FP64 SAMPLER
// =========================================================================

extern "C" __global__ void lk_t3_prompt_embed_f16(
    const int* __restrict__ tokens,
    const __half* __restrict__ speech_emb,
    const __half* __restrict__ speech_pos,
    __half* __restrict__ out,
    int P, int D)
{
    int d4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d4 >= D || t >= P) return;
    int tok = tokens[t];
    float4 e = tf_load_half4_as_float4(speech_emb + (size_t)tok * D + d4);
    float4 p = tf_load_half4_as_float4(speech_pos + (size_t)t * D + d4);
    tf_store_float4_as_half4(out + (size_t)t * D + d4,
        make_float4(e.x + p.x, e.y + p.y, e.z + p.z, e.w + p.w));
}

// Register-resident LayerNorm(1024, eps=1e-5) for Perceiver (FP16 -> FP16, 128 threads)
extern "C" __global__ void __launch_bounds__(128) lk_t3_ln1024_f16(
    const __half* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ y,
    int M, float eps)
{
    int row = (int)blockIdx.x;
    if (row >= M) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const __half* xr = x + (size_t)row * 1024;
    float4 v0 = tf_load_half4_as_float4(xr + tid * 4);
    float4 v1 = tf_load_half4_as_float4(xr + (tid + 128) * 4);

    float s1 = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w);
    float s2 = (v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w)
             + (v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w);
    __shared__ float sm1[4], sm2[4];
    s1 = tf_warp_sum(s1);
    s2 = tf_warp_sum(s2);
    if (lane == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    __syncthreads();

    float mean = (sm1[0] + sm1[1] + sm1[2] + sm1[3]) * (1.0f / 1024.0f);
    float var  = fmaxf((sm2[0] + sm2[1] + sm2[2] + sm2[3]) * (1.0f / 1024.0f) - mean * mean, 0.0f);
    float inv  = rsqrtf(var + eps);

    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    float4 w0 = w4[tid], b0 = b4[tid];
    float4 w1 = w4[tid + 128], b1 = b4[tid + 128];

    __half* yr = y + (size_t)row * 1024;
    tf_store_float4_as_half4(yr + tid * 4, make_float4(
        fmaf((v0.x - mean) * inv, w0.x, b0.x), fmaf((v0.y - mean) * inv, w0.y, b0.y),
        fmaf((v0.z - mean) * inv, w0.z, b0.z), fmaf((v0.w - mean) * inv, w0.w, b0.w)));
    tf_store_float4_as_half4(yr + (tid + 128) * 4, make_float4(
        fmaf((v1.x - mean) * inv, w1.x, b1.x), fmaf((v1.y - mean) * inv, w1.y, b1.y),
        fmaf((v1.z - mean) * inv, w1.z, b1.z), fmaf((v1.w - mean) * inv, w1.w, b1.w)));
}

extern "C" __global__ void lk_add_bias_f16(
    __half* __restrict__ Y,
    const float* __restrict__ bias,
    int M, int N)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int r  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= N || r >= M) return;
    __half* p = Y + (size_t)r * N + c4;
    float4 v = tf_load_half4_as_float4(p);
    float4 b = *reinterpret_cast<const float4*>(bias + c4);
    tf_store_float4_as_half4(p, make_float4(v.x + b.x, v.y + b.y, v.z + b.z, v.w + b.w));
}

extern "C" __global__ void lk_res_add_bias_f16(
    __half* __restrict__ dst,
    const __half* __restrict__ src,
    const float* __restrict__ bias,
    int M, int N)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int r  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= N || r >= M) return;
    __half* dp = dst + (size_t)r * N + c4;
    float4 d = tf_load_half4_as_float4(dp);
    float4 s = tf_load_half4_as_float4(src + (size_t)r * N + c4);
    float4 b = bias ? *reinterpret_cast<const float4*>(bias + c4) : make_float4(0, 0, 0, 0);
    tf_store_float4_as_half4(dp, make_float4(d.x + s.x + b.x, d.y + s.y + b.y, d.z + s.z + b.z, d.w + s.w + b.w));
}

// Perceiver attention: 4 heads x Dh=256, Q[Tq, 1024], K[Tk, 1024], V[Tk, 1024], scale = 1/16
// Grid: (Tq, 4, 1), Block: (64, 1, 1) -> each thread owns 1 float4 of Dh=256 (0 spills!)
extern "C" __global__ void __launch_bounds__(64) lk_t3_perceiver_attn_f16(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half* __restrict__ Out,
    int Tq, int Tk)
{
    int qt = (int)blockIdx.x;
    int h  = (int)blockIdx.y;
    if (qt >= Tq || h >= 4) return;
    int tid = (int)threadIdx.x; // 0..63
    int wid = tid >> 5;
    int lane = tid & 31;
    int d4 = h * 256 + tid * 4;

    float4 qv = tf_load_half4_as_float4(Q + (size_t)qt * 1024 + d4);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m_val = -1e30f;
    float l_val = 0.0f;
    __shared__ float s_dot[2];

    for (int kt = 0; kt < Tk; ++kt) {
        float4 kv = tf_load_half4_as_float4(K + (size_t)kt * 1024 + d4);
        float p = tf_warp_sum(tf_dot4(qv, kv));
        if (lane == 0) s_dot[wid] = p;
        __syncthreads();
        float score = (s_dot[0] + s_dot[1]) * 0.0625f; // 1/sqrt(256)
        float nm = fmaxf(m_val, score);
        float alpha = (m_val <= -1e29f) ? 0.0f : expf(fmaxf(m_val - nm, -80.0f));
        float w = expf(fmaxf(score - nm, -80.0f));
        l_val = fmaf(l_val, alpha, w);
        float4 vv = tf_load_half4_as_float4(V + (size_t)kt * 1024 + d4);
        acc = make_float4(
            fmaf(acc.x, alpha, w * vv.x), fmaf(acc.y, alpha, w * vv.y),
            fmaf(acc.z, alpha, w * vv.z), fmaf(acc.w, alpha, w * vv.w));
        m_val = nm;
        __syncthreads();
    }
    float inv = 1.0f / fmaxf(l_val, 1e-30f);
    tf_store_float4_as_half4(Out + (size_t)qt * 1024 + d4,
        make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv));
}

// Assemble cond[34, 1024] = [spkr[1], perc[32], 0.5 * emo_w[1]]
extern "C" __global__ void lk_t3_assemble_cond_f16(
    const __half* __restrict__ spkr,   // [1, 1024]
    const __half* __restrict__ perc,   // [32, 1024]
    const __half* __restrict__ emo_w,  // [1024]
    __half* __restrict__ cond,         // [34, 1024]
    float emo_val)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int r = (int)blockIdx.y;
    if (d >= 1024 || r >= 34) return;
    __half v;
    if (r == 0) v = spkr[d];
    else if (r < 33) v = perc[(size_t)(r - 1) * 1024 + d];
    else v = __float2half_rn(__half2float(emo_w[d]) * emo_val);
    cond[(size_t)r * 1024 + d] = v;
}

// Assemble T3 prefill embeddings [B, S_prefill, 1024] FP16
// Layout per batch: [cond(34) | framed_text(T_txt) | speech_start(1) | prefix_slots(P_slots)]
// For B=2 CFG (Chatterbox): batch 1 zeroes framed_text (keeping cond & speech)!
extern "C" __global__ void lk_t3_assemble_prefill_f16(
    const __half* __restrict__ cond,          // [34, 1024]
    const int* __restrict__ text_tokens,      // [T_txt] (already framed with START=255, STOP=0)
    const __half* __restrict__ text_emb,      // [text_vocab, 1024]
    const __half* __restrict__ text_pos,      // [2050, 1024]
    const __half* __restrict__ speech_emb,    // [8194, 1024]
    const __half* __restrict__ speech_pos,    // [4100, 1024]
    const int* __restrict__ prefix_tokens,    // [P_tok] (single mode)
    const __half* __restrict__ prefix_fused,  // [P_slots, 1024] (fusion_mtp2 mode, optional)
    __half* __restrict__ out,                 // [B, S_prefill, 1024]
    int B, int T_txt, int P_slots, int start_speech_tok, int use_fused_prefix,
    int n_start)                              // start tokens, all at speech position 0
{
    int d4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int s  = (int)blockIdx.y;
    int b  = (int)blockIdx.z;
    int S = 34 + T_txt + n_start + P_slots;
    if (d4 >= 1024 || s >= S || b >= B) return;

    float4 v;
    if (s < 34) {
        v = tf_load_half4_as_float4(cond + (size_t)s * 1024 + d4);
    } else if (s < 34 + T_txt) {
        int ti = s - 34;
        v = tf_load_half4_as_float4(text_pos + (size_t)ti * 1024 + d4);
        // The row without the text keeps the positions of its tokens, as in chatterbox.
        if (b == 0) {
            int tok = text_tokens[ti];
            float4 te = tf_load_half4_as_float4(text_emb + (size_t)tok * 1024 + d4);
            v = make_float4(te.x + v.x, te.y + v.y, te.z + v.z, te.w + v.w);
        }
    } else if (s < 34 + T_txt + n_start) {
        float4 se = tf_load_half4_as_float4(speech_emb + (size_t)start_speech_tok * 1024 + d4);
        float4 sp = tf_load_half4_as_float4(speech_pos + d4);
        v = make_float4(se.x + sp.x, se.y + sp.y, se.z + sp.z, se.w + sp.w);
    } else {
        int pi = s - (34 + T_txt + n_start);
        float4 sp = tf_load_half4_as_float4(speech_pos + (size_t)(pi + 1) * 1024 + d4);
        float4 se = use_fused_prefix
            ? tf_load_half4_as_float4(prefix_fused + (size_t)pi * 1024 + d4)
            : tf_load_half4_as_float4(speech_emb + (size_t)prefix_tokens[pi] * 1024 + d4);
        v = make_float4(se.x + sp.x, se.y + sp.y, se.z + sp.z, se.w + sp.w);
    }
    tf_store_float4_as_half4(out + ((size_t)b * S + s) * 1024 + d4, v);
}

// Build [e_a ; e_b] [P_pairs, 2048] FP16 for fusion_mtp2 prefix or teacher-forcing
extern "C" __global__ void lk_t3_concat_pairs_f16(
    const int* __restrict__ tok_pairs, // [2 * n_pairs]
    const __half* __restrict__ speech_emb,
    __half* __restrict__ cat_out,      // [n_pairs, 2048]
    __half* __restrict__ mean_out,     // [n_pairs, 1024]
    int n_pairs)
{
    int d4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int p  = (int)blockIdx.y;
    if (d4 >= 1024 || p >= n_pairs) return;
    int ta = tok_pairs[2 * p + 0];
    int tb = tok_pairs[2 * p + 1];
    float4 ea = tf_load_half4_as_float4(speech_emb + (size_t)ta * 1024 + d4);
    float4 eb = tf_load_half4_as_float4(speech_emb + (size_t)tb * 1024 + d4);
    tf_store_float4_as_half4(cat_out + (size_t)p * 2048 + d4, ea);
    tf_store_float4_as_half4(cat_out + (size_t)p * 2048 + 1024 + d4, eb);
    tf_store_float4_as_half4(mean_out + (size_t)p * 1024 + d4,
        make_float4(0.5f * (ea.x + eb.x), 0.5f * (ea.y + eb.y),
                    0.5f * (ea.z + eb.z), 0.5f * (ea.w + eb.w)));
}

extern "C" __global__ void lk_t3_bias_gelu_exact_f16(
    __half* __restrict__ Y,
    const float* __restrict__ bias,
    int M, int N)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int r  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= N || r >= M) return;
    __half* p = Y + (size_t)r * N + c4;
    float4 v = tf_load_half4_as_float4(p);
    float4 b = *reinterpret_cast<const float4*>(bias + c4);
    tf_store_float4_as_half4(p, make_float4(
        tf_geluf(v.x + b.x), tf_geluf(v.y + b.y),
        tf_geluf(v.z + b.z), tf_geluf(v.w + b.w)));
}

// Register-resident Llama RMSNorm(1024, eps=1e-5) for prefill (FP16 -> FP16)
// Matches PyTorch _RMSNorm: FP32 variance/rsqrt -> round to FP16 -> scale by weight!
extern "C" __global__ void __launch_bounds__(128) lk_t3_rmsnorm1024_f16(
    const __half* __restrict__ x,
    const float* __restrict__ w,
    __half* __restrict__ y,
    int M, float eps)
{
    int row = (int)blockIdx.x;
    if (row >= M) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const __half* xr = x + (size_t)row * 1024;
    float4 v0 = tf_load_half4_as_float4(xr + tid * 4);
    float4 v1 = tf_load_half4_as_float4(xr + (tid + 128) * 4);

    float s2 = (v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w)
             + (v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w);
    __shared__ float sm[4];
    s2 = tf_warp_sum(s2);
    if (lane == 0) sm[wid] = s2;
    __syncthreads();
    float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 1024.0f) + eps);

    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4 w0 = w4[tid], w1 = w4[tid + 128];
    __half* yr = y + (size_t)row * 1024;
    auto scale4 = [&](float4 v, float4 ww) -> float4 {
        float h0 = __half2float(__float2half_rn(v.x * inv)) * ww.x;
        float h1 = __half2float(__float2half_rn(v.y * inv)) * ww.y;
        float h2 = __half2float(__float2half_rn(v.z * inv)) * ww.z;
        float h3 = __half2float(__float2half_rn(v.w * inv)) * ww.w;
        return make_float4(h0, h1, h2, h3);
    };
    tf_store_float4_as_half4(yr + tid * 4, scale4(v0, w0));
    tf_store_float4_as_half4(yr + (tid + 128) * 4, scale4(v1, w1));
}

// Prefill Llama-3 RoPE + scatter K,V into static KV cache [B, n_kv, max_ctx, 64] FP16
// QKV layout: [B * S, (16 + 2*n_kv) * 64] FP16 -> Q_rot [B, 16, S, 64] FP16
extern "C" __global__ void lk_t3_prefill_rope_kv_f16(
    const __half* __restrict__ qkv,
    const float* __restrict__ inv_freq, // [32]
    __half* __restrict__ q_rot,         // [B, 16, S, 64]
    __half* __restrict__ k_cache,       // [B, n_kv, max_ctx, 64]
    __half* __restrict__ v_cache,       // [B, n_kv, max_ctx, 64]
    int B, int S, int n_kv, int max_ctx)
{
    int d = (int)threadIdx.x; // 0..31 (half head_dim)
    int h = (int)blockIdx.x;  // 0..(16 + 2*n_kv - 1)
    int bs = (int)blockIdx.y; // 0..(B * S - 1)
    int n_tot = 16 + 2 * n_kv;
    if (d >= 32 || h >= n_tot || bs >= B * S) return;

    int b = bs / S;
    int pos = bs - b * S;
    int qkv_stride = n_tot * 64;
    const __half* src = qkv + (size_t)bs * qkv_stride + h * 64;

    if (h < 16 + n_kv) {
        float ang = (float)pos * inv_freq[d];
        float sv, cv;
        lk_sincosf_cw(ang, &sv, &cv);
        float c16 = __half2float(__float2half_rn(cv));
        float s16 = __half2float(__float2half_rn(sv));
        float x0 = __half2float(src[d]);
        float x1 = __half2float(src[d + 32]);
        __half y0 = __float2half_rn(x0 * c16 - x1 * s16);
        __half y1 = __float2half_rn(x1 * c16 + x0 * s16);
        if (h < 16) {
            __half* dst = q_rot + (((size_t)b * 16 + h) * S + pos) * 64;
            dst[d] = y0;
            dst[d + 32] = y1;
        } else {
            int kvh = h - 16;
            __half* dst = k_cache + (((size_t)b * n_kv + kvh) * max_ctx + pos) * 64;
            dst[d] = y0;
            dst[d + 32] = y1;
        }
    } else {
        int kvh = h - (16 + n_kv);
        __half* dst = v_cache + (((size_t)b * n_kv + kvh) * max_ctx + pos) * 64;
        dst[d] = src[d];
        dst[d + 32] = src[d + 32];
    }
}

// Prefill Causal GQA Attention (1 warp per (b, h, qt), Dh=64, FP32 softmax -> FP16 Out[B, S, 1024])
extern "C" __global__ void __launch_bounds__(32) lk_t3_prefill_gqa_f16(
    const __half* __restrict__ q_rot,   // [B, 16, S, 64]
    const __half* __restrict__ k_cache, // [B, n_kv, max_ctx, 64]
    const __half* __restrict__ v_cache, // [B, n_kv, max_ctx, 64]
    __half* __restrict__ out,           // [B, S, 1024]
    int B, int S, int n_kv, int max_ctx)
{
    int qt = (int)blockIdx.x;
    int h  = (int)blockIdx.y;
    int b  = (int)blockIdx.z;
    if (qt >= S || h >= 16 || b >= B) return;
    int lane = (int)threadIdx.x; // 0..31

    int kvh = h / (16 / n_kv);
    const __half* qp = q_rot + (((size_t)b * 16 + h) * S + qt) * 64;
    float q0 = __half2float(qp[lane]);
    float q1 = __half2float(qp[lane + 32]);

    const __half* kb = k_cache + ((size_t)b * n_kv + kvh) * max_ctx * 64;
    const __half* vb = v_cache + ((size_t)b * n_kv + kvh) * max_ctx * 64;

    float m_val = -1e30f;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;

    for (int kt = 0; kt <= qt; ++kt) {
        const __half* kp = kb + (size_t)kt * 64;
        float k0 = __half2float(kp[lane]);
        float k1 = __half2float(kp[lane + 32]);
        float score = tf_warp_sum(fmaf(q0, k0, q1 * k1)) * 0.125f;
        float nm = fmaxf(m_val, score);
        float alpha = (m_val <= -1e29f) ? 0.0f : expf(fmaxf(m_val - nm, -80.0f));
        float w = expf(fmaxf(score - nm, -80.0f));
        l_val = fmaf(l_val, alpha, w);
        const __half* vp = vb + (size_t)kt * 64;
        a0 = fmaf(a0, alpha, w * __half2float(vp[lane]));
        a1 = fmaf(a1, alpha, w * __half2float(vp[lane + 32]));
        m_val = nm;
    }
    float inv = 1.0f / fmaxf(l_val, 1e-30f);
    __half* op = out + ((size_t)b * S + qt) * 1024 + h * 64;
    op[lane]      = __float2half_rn(a0 * inv);
    op[lane + 32] = __float2half_rn(a1 * inv);
}

// Prefill SwiGLU: gate_up [M, 2 * I_pad] -> act [M, I_pad] FP16
extern "C" __global__ void lk_t3_swiglu_f16(
    const __half* __restrict__ gate_up,
    __half* __restrict__ act,
    int M, int I_pad)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int r  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= I_pad || r >= M) return;
    const __half* row = gate_up + (size_t)r * (2 * I_pad);
    float4 g = tf_load_half4_as_float4(row + c4);
    float4 u = tf_load_half4_as_float4(row + I_pad + c4);
    tf_store_float4_as_half4(act + (size_t)r * I_pad + c4, make_float4(
        tf_siluf(g.x) * u.x, tf_siluf(g.y) * u.y,
        tf_siluf(g.z) * u.z, tf_siluf(g.w) * u.w));
}

// Teacher-forcing fusion_mtp2: concat [states[i] ; speech_emb[first_ids[i]]] -> [n_first, 2048] FP16
extern "C" __global__ void lk_t3_tf_concat_head2_f16(
    const __half* __restrict__ states,     // [n_states, 1024]
    const int* __restrict__ first_ids,     // [n_first]
    const __half* __restrict__ speech_emb, // [8194, 1024]
    __half* __restrict__ out,              // [n_first, 2048]
    int n_first)
{
    int d4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int i  = (int)blockIdx.y;
    if (d4 >= 1024 || i >= n_first) return;
    int tok = first_ids[i];
    *reinterpret_cast<uint2*>(out + (size_t)i * 2048 + d4) =
        *reinterpret_cast<const uint2*>(states + (size_t)i * 1024 + d4);
    *reinterpret_cast<uint2*>(out + (size_t)i * 2048 + 1024 + d4) =
        *reinterpret_cast<const uint2*>(speech_emb + (size_t)tok * 1024 + d4);
}

// Copy last prefill hidden state [B, S, 1024] FP16 -> d_dec_x [B, 1024] FP32
extern "C" __global__ void lk_t3_extract_last_f16_to_f32(
    const __half* __restrict__ h,
    float* __restrict__ out,
    int B, int S)
{
    int d4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int b  = (int)blockIdx.y;
    if (d4 >= 1024 || b >= B) return;
    float4 v = tf_load_half4_as_float4(h + ((size_t)b * S + (S - 1)) * 1024 + d4);
    *reinterpret_cast<float4*>(out + (size_t)b * 1024 + d4) = v;
}

// Combine CFG B=2 logits: out[i] = (1 + w) * logits[0, i] - w * logits[1, i]
extern "C" __global__ void lk_t3_cfg_combine_logits_f32(
    float* __restrict__ logits, // [2, V] in -> [0, V] combined in-place
    int V, float cfg_weight)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= V) return;
    float lc = logits[i];
    float lu = logits[V + i];
    logits[i] = (1.0f + cfg_weight) * lc - cfg_weight * lu;
}

// --- Zero-Sync Decode Step Kernels (all check `st->done` for CUDA Graph capture!) ---

extern "C" __global__ void lk_t3_dec_embed_single(
    const LkT3State* __restrict__ st,
    const __half* __restrict__ speech_emb,
    const __half* __restrict__ speech_pos,
    float* __restrict__ x_out) // [B, 1024]
{
    if (st->done) return;
    int d4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int b  = (int)blockIdx.y;
    if (d4 >= 1024 || b >= st->cfg_batch) return;
    int tok = st->cur_tok_a;
    int spos = st->speech_pos;
    float4 e = tf_load_half4_as_float4(speech_emb + (size_t)tok * 1024 + d4);
    float4 p = tf_load_half4_as_float4(speech_pos + (size_t)spos * 1024 + d4);
    // Round sum to FP16 matching PyTorch _speech_token_embed
    float4 sum = make_float4(
        __half2float(__float2half_rn(e.x + p.x)),
        __half2float(__float2half_rn(e.y + p.y)),
        __half2float(__float2half_rn(e.z + p.z)),
        __half2float(__float2half_rn(e.w + p.w)));
    *reinterpret_cast<float4*>(x_out + (size_t)b * 1024 + d4) = sum;
}

// fusion_mtp2: prepare [e_a ; e_b] -> cat_buf[2048] and 0.5*(e_a+e_b) + pos -> x_out[1024]
extern "C" __global__ void lk_t3_dec_embed_pair_prep(
    const LkT3State* __restrict__ st,
    const __half* __restrict__ speech_emb,
    const __half* __restrict__ speech_pos,
    float* __restrict__ cat_buf, // [2048]
    float* __restrict__ x_out)   // [1024]
{
    if (st->done) return;
    int d4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (d4 >= 1024) return;
    float4 ea = tf_load_half4_as_float4(speech_emb + (size_t)st->cur_tok_a * 1024 + d4);
    float4 eb = tf_load_half4_as_float4(speech_emb + (size_t)st->cur_tok_b * 1024 + d4);
    float4 sp = tf_load_half4_as_float4(speech_pos + (size_t)st->speech_pos * 1024 + d4);
    *reinterpret_cast<float4*>(cat_buf + d4) = ea;
    *reinterpret_cast<float4*>(cat_buf + 1024 + d4) = eb;
    *reinterpret_cast<float4*>(x_out + d4) = make_float4(
        0.5f * (ea.x + eb.x) + sp.x, 0.5f * (ea.y + eb.y) + sp.y,
        0.5f * (ea.z + eb.z) + sp.z, 0.5f * (ea.w + eb.w) + sp.w);
}

// fusion_mtp2: concat [h_norm [1024] ; speech_emb[cur_tok_a] [1024]] -> head2_in [2048]
extern "C" __global__ void lk_t3_dec_concat_head2(
    const LkT3State* __restrict__ st,
    const float* __restrict__ h_norm,
    const __half* __restrict__ speech_emb,
    float* __restrict__ head2_in)
{
    if (st->done || !st->valid_second) return;
    int d4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (d4 >= 1024) return;
    *reinterpret_cast<float4*>(head2_in + d4) = *reinterpret_cast<const float4*>(h_norm + d4);
    *reinterpret_cast<float4*>(head2_in + 1024 + d4) =
        tf_load_half4_as_float4(speech_emb + (size_t)st->cur_tok_a * 1024 + d4);
}

// Decode RMSNorm(1024, eps=1e-5) -> d_xn [B, 1024] FP32 (exact FP16 round-trip match!)
extern "C" __global__ void __launch_bounds__(128) lk_t3_dec_rmsnorm1024(
    const LkT3State* __restrict__ st,
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    float eps)
{
    if (st->done) return;
    int b = (int)blockIdx.x;
    if (b >= st->cfg_batch) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)b * 1024);
    float4 v0 = x4[tid];
    float4 v1 = x4[tid + 128];

    float s2 = (v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w)
             + (v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w);
    __shared__ float sm[4];
    s2 = tf_warp_sum(s2);
    if (lane == 0) sm[wid] = s2;
    __syncthreads();
    float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 1024.0f) + eps);

    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4 w0 = w4[tid], w1 = w4[tid + 128];
    float4* y4 = reinterpret_cast<float4*>(y + (size_t)b * 1024);
    auto sc = [&](float4 v, float4 ww) -> float4 {
        return make_float4(
            __half2float(__float2half_rn(v.x * inv)) * ww.x,
            __half2float(__float2half_rn(v.y * inv)) * ww.y,
            __half2float(__float2half_rn(v.z * inv)) * ww.z,
            __half2float(__float2half_rn(v.w * inv)) * ww.w);
    };
    y4[tid]       = sc(v0, w0);
    y4[tid + 128] = sc(v1, w1);
}

// Device helper: load X[B, 1024] into SMEM sX[B, 1024] with exact FP16-roundtrip RMSNorm!
// 128 threads = 4 warps; 2 float4s/thread per batch row (8 KB SMEM max for B<=2, 0 B stack!)
__device__ __forceinline__ void lk_smem_rmsnorm1024(
    const float* __restrict__ X,
    const float* __restrict__ rms_w,
    float* sX,     // no __restrict__ on shared memory: the compiler would move the reads in front of the barrier
    float* sm_red, // [4]
    int B, float eps, int tid, int wid, int lane)
{
    const float4* w4 = reinterpret_cast<const float4*>(rms_w);
    float4 w0 = w4[tid];
    float4 w1 = w4[tid + 128];
    for (int b = 0; b < B; ++b) {
        const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)b * 1024);
        float4 v0 = x4[tid];
        float4 v1 = x4[tid + 128];
        float s2 = (v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w)
                 + (v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w);
        s2 = tf_warp_sum(s2);
        if (lane == 0) sm_red[wid] = s2;
        __syncthreads();
        float inv = rsqrtf((sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]) * (1.0f / 1024.0f) + eps);
        float4* y4 = reinterpret_cast<float4*>(sX + (size_t)b * 1024);
        y4[tid] = make_float4(
            __half2float(__float2half_rn(v0.x * inv)) * w0.x,
            __half2float(__float2half_rn(v0.y * inv)) * w0.y,
            __half2float(__float2half_rn(v0.z * inv)) * w0.z,
            __half2float(__float2half_rn(v0.w * inv)) * w0.w);
        y4[tid + 128] = make_float4(
            __half2float(__float2half_rn(v1.x * inv)) * w1.x,
            __half2float(__float2half_rn(v1.y * inv)) * w1.y,
            __half2float(__float2half_rn(v1.z * inv)) * w1.z,
            __half2float(__float2half_rn(v1.w * inv)) * w1.w);
        __syncthreads();
    }
}

// Tells lk_t3_read_ahead which matrix of the decode step comes now. Other calls pass -1.
__device__ __forceinline__ void lk_t3_reading(LkT3State* st, int matrix)
{
    if (matrix >= 0 && blockIdx.x == 0 && threadIdx.x == 0) st->reading = st->pair_idx * 256 + matrix;
}

struct LkSpan {
    const unsigned* at;
    long long before; // bytes of the matrices in front of it in the decode step
};

// Runs next to the decode steps and reads the coming weight matrices, so that the L2 cache already holds them when their
// kernel starts. The memory then also works while the decoder launches kernels, attends and samples. It computes nothing:
// if it comes too late or not at all, the decoder reads the weights itself.
extern "C" __global__ void __launch_bounds__(256) lk_t3_read_ahead(
    const volatile LkT3State* st,
    const LkSpan* __restrict__ spans, // [count + 1]
    int count, int first, int last,   // matrices of the whole run, `count` per decode step
    long long window,                 // stay ahead by fewer bytes than this
    int step,                         // bytes that one load brings into the cache
    unsigned* sink)                   // keeps the compiler from dropping the loads
{
    const int threads = (int)gridDim.x * 256, me = (int)blockIdx.x * 256 + (int)threadIdx.x;
    auto offset = [&](int i) { return i / count * spans[count].before + spans[i % count].before; };
    unsigned sum = 0;
    // The decoder starts a new matrix every few microseconds. After a thousand looks in vain it has stopped.
    for (int next = first, looks = 0; looks < 1000; ++looks) {
        int now = -1;
        if ((threadIdx.x & 31) == 0) {
            now = st->reading;
            now = st->done ? last : now < 0 ? now : now / 256 * count + now % 256;
        }
        now = __shfl_sync(0xffffffffu, now, 0);
        next = max(next, now + 1);
        if (next >= last) break;
        if (offset(next) - offset(max(now, first)) >= window) {
            __nanosleep(3000); // takes less of the power limit than looking again at once
            continue;
        }
        const LkSpan* span = spans + next % count;
        const int loads = (int)((span[1].before - span->before) / step);
        for (int i = me; i < loads; i += threads) sum += span->at[(size_t)i * (step / 4)];
        ++next;
        looks = 0;
    }
    if (sum == 0x9e3779b9u) *sink = sum;
}

// High-BW T3 Decode FP16 GEMV (1 row/warp = 4 rows/block, streaming ld.global.cs uint4,
// optional fused RMSNorm(1024) into SMEM sX[2048] + dedicated B==1 branchless fast loop!)
// epi: 0=store, 1=residual_add, 2=bias+exact_gelu, 3=bias+residual_add
extern "C" __global__ void __launch_bounds__(128) lk_t3_gemv_f16(
    LkT3State* __restrict__ st,
    const float* __restrict__ X,
    const float* __restrict__ rms_w, // optional [1024]: when non-null, fuses RMSNorm into SMEM!
    const __half* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int N, int K, int epi, float rms_eps, int matrix)
{
    if (st->done) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int B = st->cfg_batch;
    lk_t3_reading(st, matrix);

    __shared__ float sX[2048];
    __shared__ float sm_red[4];
    const float* xp = X;
    if (rms_w != nullptr) {
        lk_smem_rmsnorm1024(X, rms_w, sX, sm_red, B, rms_eps, tid, wid, lane);
        xp = sX;
    }

    int n = (int)blockIdx.x * 4 + wid;
    if (n >= N) return;

    const __half* w_row = W + (size_t)n * K;
    float a0 = 0.0f, a1 = 0.0f;
    int k_full = K & ~255;
    int lane8 = lane << 3;

    if (B == 1) {
        for (int base = 0; base < k_full; base += 256) {
            int gk = base + lane8;
            uint4 u = tf_ld_cs_u4(w_row + gk);
            float4 wf0 = tf_unpack_half4_u2(make_uint2(u.x, u.y));
            float4 wf1 = tf_unpack_half4_u2(make_uint2(u.z, u.w));
            a0 += tf_dot4(wf0, *reinterpret_cast<const float4*>(xp + gk))
                + tf_dot4(wf1, *reinterpret_cast<const float4*>(xp + gk + 4));
        }
        for (int gk = k_full + (lane << 2); gk < K; gk += 128) {
            float4 wf = tf_unpack_half4_u2(tf_ld_cs_u2(w_row + gk));
            a0 += tf_dot4(wf, *reinterpret_cast<const float4*>(xp + gk));
        }
    } else {
        for (int base = 0; base < k_full; base += 256) {
            int gk = base + lane8;
            uint4 u = tf_ld_cs_u4(w_row + gk);
            float4 wf0 = tf_unpack_half4_u2(make_uint2(u.x, u.y));
            float4 wf1 = tf_unpack_half4_u2(make_uint2(u.z, u.w));
            a0 += tf_dot4(wf0, *reinterpret_cast<const float4*>(xp + gk))
                + tf_dot4(wf1, *reinterpret_cast<const float4*>(xp + gk + 4));
            a1 += tf_dot4(wf0, *reinterpret_cast<const float4*>(xp + K + gk))
                + tf_dot4(wf1, *reinterpret_cast<const float4*>(xp + K + gk + 4));
        }
        for (int gk = k_full + (lane << 2); gk < K; gk += 128) {
            float4 wf = tf_unpack_half4_u2(tf_ld_cs_u2(w_row + gk));
            a0 += tf_dot4(wf, *reinterpret_cast<const float4*>(xp + gk));
            a1 += tf_dot4(wf, *reinterpret_cast<const float4*>(xp + K + gk));
        }
    }

    float r0 = tf_warp_sum(a0);
    float r1 = (B > 1) ? tf_warp_sum(a1) : 0.0f;
    if (lane == 0) {
        float bv = (bias != nullptr) ? bias[n] : 0.0f;
        if (epi == 0) {
            Y[n] = r0;
            if (B > 1) Y[N + n] = r1;
        } else if (epi == 1) {
            Y[n] += r0;
            if (B > 1) Y[N + n] += r1;
        } else if (epi == 2) {
            Y[n] = tf_geluf(r0 + bv);
            if (B > 1) Y[N + n] = tf_geluf(r1 + bv);
        } else {
            Y[n] += r0 + bv;
            if (B > 1) Y[N + n] += r1 + bv;
        }
    }
}

// Fused RMSNorm(1024) + Gate+Up+SwiGLU FP16 GEMV (reads X ONCE into SMEM!)
extern "C" __global__ void __launch_bounds__(128) lk_t3_gemv_f16_swiglu(
    LkT3State* __restrict__ st,
    const float* __restrict__ X,
    const float* __restrict__ rms_w,
    const __half* __restrict__ W_gu, // [2 * I_pad, K]
    float* __restrict__ Y,           // [B, I_pad]
    int I_pad, int K, float rms_eps, int matrix)
{
    if (st->done) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int B = st->cfg_batch;
    lk_t3_reading(st, matrix);

    __shared__ float sX[2048];
    __shared__ float sm_red[4];
    const float* xp = X;
    if (rms_w != nullptr) {
        lk_smem_rmsnorm1024(X, rms_w, sX, sm_red, B, rms_eps, tid, wid, lane);
        xp = sX;
    }

    int n = (int)blockIdx.x * 4 + wid;
    if (n >= I_pad) return;

    const __half* wg = W_gu + (size_t)n * K;
    const __half* wu = W_gu + (size_t)(I_pad + n) * K;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    int lane8 = lane << 3;

    if (B == 1) {
        for (int base = 0; base < K; base += 256) {
            int gk = base + lane8;
            uint4 ug = tf_ld_cs_u4(wg + gk);
            uint4 uu = tf_ld_cs_u4(wu + gk);
            float4 gfa = tf_unpack_half4_u2(make_uint2(ug.x, ug.y));
            float4 gfb = tf_unpack_half4_u2(make_uint2(ug.z, ug.w));
            float4 ufa = tf_unpack_half4_u2(make_uint2(uu.x, uu.y));
            float4 ufb = tf_unpack_half4_u2(make_uint2(uu.z, uu.w));
            float4 xv0 = *reinterpret_cast<const float4*>(xp + gk);
            float4 xv1 = *reinterpret_cast<const float4*>(xp + gk + 4);
            g0 += tf_dot4(gfa, xv0) + tf_dot4(gfb, xv1);
            u0 += tf_dot4(ufa, xv0) + tf_dot4(ufb, xv1);
        }
    } else {
        for (int base = 0; base < K; base += 256) {
            int gk = base + lane8;
            uint4 ug = tf_ld_cs_u4(wg + gk);
            uint4 uu = tf_ld_cs_u4(wu + gk);
            float4 gfa = tf_unpack_half4_u2(make_uint2(ug.x, ug.y));
            float4 gfb = tf_unpack_half4_u2(make_uint2(ug.z, ug.w));
            float4 ufa = tf_unpack_half4_u2(make_uint2(uu.x, uu.y));
            float4 ufb = tf_unpack_half4_u2(make_uint2(uu.z, uu.w));
            float4 xv0 = *reinterpret_cast<const float4*>(xp + gk);
            float4 xv1 = *reinterpret_cast<const float4*>(xp + gk + 4);
            g0 += tf_dot4(gfa, xv0) + tf_dot4(gfb, xv1);
            u0 += tf_dot4(ufa, xv0) + tf_dot4(ufb, xv1);
            float4 yv0 = *reinterpret_cast<const float4*>(xp + K + gk);
            float4 yv1 = *reinterpret_cast<const float4*>(xp + K + gk + 4);
            g1 += tf_dot4(gfa, yv0) + tf_dot4(gfb, yv1);
            u1 += tf_dot4(ufa, yv0) + tf_dot4(ufb, yv1);
        }
    }
    float rg0 = tf_warp_sum(g0), ru0 = tf_warp_sum(u0);
    float rg1 = (B > 1) ? tf_warp_sum(g1) : 0.0f;
    float ru1 = (B > 1) ? tf_warp_sum(u1) : 0.0f;
    if (lane == 0) {
        Y[n] = tf_siluf(rg0) * ru0;
        if (B > 1) Y[I_pad + n] = tf_siluf(rg1) * ru1;
    }
}

// High-BW LM-Head / Head2 FP16 GEMV (2 rows/warp = 8 rows/block, optional fused final RMSNorm, fused CFG!)
extern "C" __global__ void __launch_bounds__(128) lk_t3_gemv_f16_lm(
    LkT3State* __restrict__ st,
    const float* __restrict__ X,
    const float* __restrict__ rms_w,
    const __half* __restrict__ W,
    float* __restrict__ Y,
    int N, int K, int check_valid_second, float rms_eps, int matrix)
{
    if (st->done) return;
    if (check_valid_second && !st->valid_second) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int B = st->cfg_batch;
    lk_t3_reading(st, matrix);

    __shared__ float sX[2048];
    __shared__ float sm_red[4];
    const float* xp = X;
    if (rms_w != nullptr) {
        lk_smem_rmsnorm1024(X, rms_w, sX, sm_red, B, rms_eps, tid, wid, lane);
        xp = sX;
    }

    int n0 = (int)blockIdx.x * 8 + wid * 2;
    if (n0 >= N) return;
    bool has1 = (n0 + 1 < N);

    const __half* w0 = W + (size_t)n0 * K;
    const __half* w1 = has1 ? (w0 + K) : w0;
    float a0_b0 = 0.0f, a1_b0 = 0.0f, a0_b1 = 0.0f, a1_b1 = 0.0f;
    int lane8 = lane << 3;

    if (B == 1) {
        for (int base = 0; base < K; base += 256) {
            int gk = base + lane8;
            float4 xv0 = *reinterpret_cast<const float4*>(xp + gk);
            float4 xv1 = *reinterpret_cast<const float4*>(xp + gk + 4);
            uint4 u0 = tf_ld_cs_u4(w0 + gk);
            a0_b0 += tf_dot4(tf_unpack_half4_u2(make_uint2(u0.x, u0.y)), xv0)
                   + tf_dot4(tf_unpack_half4_u2(make_uint2(u0.z, u0.w)), xv1);
            if (has1) {
                uint4 u1 = tf_ld_cs_u4(w1 + gk);
                a1_b0 += tf_dot4(tf_unpack_half4_u2(make_uint2(u1.x, u1.y)), xv0)
                       + tf_dot4(tf_unpack_half4_u2(make_uint2(u1.z, u1.w)), xv1);
            }
        }
    } else {
        for (int base = 0; base < K; base += 256) {
            int gk = base + lane8;
            float4 xv0 = *reinterpret_cast<const float4*>(xp + gk);
            float4 yv0 = *reinterpret_cast<const float4*>(xp + K + gk);
            uint4 u0 = tf_ld_cs_u4(w0 + gk);
            {
                float4 w0a = tf_unpack_half4_u2(make_uint2(u0.x, u0.y));
                a0_b0 += tf_dot4(w0a, xv0);
                a0_b1 += tf_dot4(w0a, yv0);
            }
            uint4 u1 = has1 ? tf_ld_cs_u4(w1 + gk) : make_uint4(0u, 0u, 0u, 0u);
            if (has1) {
                float4 w1a = tf_unpack_half4_u2(make_uint2(u1.x, u1.y));
                a1_b0 += tf_dot4(w1a, xv0);
                a1_b1 += tf_dot4(w1a, yv0);
            }
            float4 xv1 = *reinterpret_cast<const float4*>(xp + gk + 4);
            float4 yv1 = *reinterpret_cast<const float4*>(xp + K + gk + 4);
            {
                float4 w0b = tf_unpack_half4_u2(make_uint2(u0.z, u0.w));
                a0_b0 += tf_dot4(w0b, xv1);
                a0_b1 += tf_dot4(w0b, yv1);
            }
            if (has1) {
                float4 w1b = tf_unpack_half4_u2(make_uint2(u1.z, u1.w));
                a1_b0 += tf_dot4(w1b, xv1);
                a1_b1 += tf_dot4(w1b, yv1);
            }
        }
    }
    float r0 = tf_warp_sum(a0_b0);
    float r1 = has1 ? tf_warp_sum(a1_b0) : 0.0f;
    if (B > 1) {
        float c0 = tf_warp_sum(a0_b1);
        float c1 = has1 ? tf_warp_sum(a1_b1) : 0.0f;
        float cw = st->cfg_weight;
        r0 = (1.0f + cw) * r0 - cw * c0;
        r1 = (1.0f + cw) * r1 - cw * c1;
    }
    if (lane == 0) {
        Y[n0] = r0;
        if (has1) Y[n0 + 1] = r1;
    }
}

// High-BW BF12 2-Plane + CSR Escape GEMV (-25% DRAM BW vs FP16, optional fused RMSNorm(1024)!)
extern "C" __global__ void __launch_bounds__(128) lk_t3_gemv_bf12(
    const LkT3State* __restrict__ st,
    const float* __restrict__ X,
    const float* __restrict__ rms_w,
    const uint8_t* __restrict__ W_hi8,
    const uint8_t* __restrict__ W_lo4,
    const int32_t* __restrict__ esc_ptr,
    const uint16_t* __restrict__ esc_col,
    const uint16_t* __restrict__ esc_val,
    float* __restrict__ Y,
    int N, int K, int n_esc, int epi, int check_valid_second, float rms_eps)
{
    if (st->done) return;
    if (check_valid_second && !st->valid_second) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int B = st->cfg_batch;

    __shared__ float sX[2048];
    __shared__ float sm_red[4];
    const float* xp = X;
    if (rms_w != nullptr) {
        lk_smem_rmsnorm1024(X, rms_w, sX, sm_red, B, rms_eps, tid, wid, lane);
        xp = sX;
    }

    int n = (int)blockIdx.x * 4 + wid;
    if (n >= N) return;

    const uint8_t* hi_row = W_hi8 + (size_t)n * K;
    const uint8_t* lo_row = W_lo4 + (size_t)n * (K >> 1);
    float a0 = 0.0f, a1 = 0.0f;
    int k_full = K & ~255;
    int lane8 = lane << 3;

    if (B == 1) {
        for (int base = 0; base < k_full; base += 256) {
            int gk = base + lane8;
            uint2 hi8 = tf_ld_cs_u2(hi_row + gk);
            uint32_t lo32 = tf_ld_cs_u32(lo_row + (gk >> 1));
            float4 wf0 = tf_bf12x4_fixed_to_float4(hi8.x, lo32 & 0xFFFFu);
            float4 wf1 = tf_bf12x4_fixed_to_float4(hi8.y, lo32 >> 16);
            a0 += tf_dot4(wf0, *reinterpret_cast<const float4*>(xp + gk))
                + tf_dot4(wf1, *reinterpret_cast<const float4*>(xp + gk + 4));
        }
        for (int gk = k_full + (lane << 2); gk < K; gk += 128) {
            uint32_t hi32 = tf_ld_cs_u32(hi_row + gk);
            uint16_t lo16 = tf_ld_cs_u16(lo_row + (gk >> 1));
            float4 wf = tf_bf12x4_fixed_to_float4(hi32, (uint32_t)lo16);
            a0 += tf_dot4(wf, *reinterpret_cast<const float4*>(xp + gk));
        }
    } else {
        for (int base = 0; base < k_full; base += 256) {
            int gk = base + lane8;
            uint2 hi8 = tf_ld_cs_u2(hi_row + gk);
            uint32_t lo32 = tf_ld_cs_u32(lo_row + (gk >> 1));
            {
                float4 wf0 = tf_bf12x4_fixed_to_float4(hi8.x, lo32 & 0xFFFFu);
                a0 += tf_dot4(wf0, *reinterpret_cast<const float4*>(xp + gk));
                a1 += tf_dot4(wf0, *reinterpret_cast<const float4*>(xp + K + gk));
            }
            {
                float4 wf1 = tf_bf12x4_fixed_to_float4(hi8.y, lo32 >> 16);
                a0 += tf_dot4(wf1, *reinterpret_cast<const float4*>(xp + gk + 4));
                a1 += tf_dot4(wf1, *reinterpret_cast<const float4*>(xp + K + gk + 4));
            }
        }
        for (int gk = k_full + (lane << 2); gk < K; gk += 128) {
            uint32_t hi32 = tf_ld_cs_u32(hi_row + gk);
            uint16_t lo16 = tf_ld_cs_u16(lo_row + (gk >> 1));
            float4 wf = tf_bf12x4_fixed_to_float4(hi32, (uint32_t)lo16);
            a0 += tf_dot4(wf, *reinterpret_cast<const float4*>(xp + gk));
            a1 += tf_dot4(wf, *reinterpret_cast<const float4*>(xp + K + gk));
        }
    }
    if (n_esc > 0) {
        int s = esc_ptr[n];
        int e = esc_ptr[n + 1];
        const __half* esc_val_h = reinterpret_cast<const __half*>(esc_val);
        for (int idx = s + lane; idx < e; idx += 32) {
            int col = (int)esc_col[idx];
            float w = __half2float(esc_val_h[idx]);
            a0 = fmaf(w, xp[col], a0);
            if (B > 1) a1 = fmaf(w, xp[K + col], a1);
        }
    }

    float r0 = tf_warp_sum(a0);
    float r1 = (B > 1) ? tf_warp_sum(a1) : 0.0f;
    if (lane == 0) {
        if (epi == 4 && B > 1) {
            float cw = st->cfg_weight;
            Y[n] = (1.0f + cw) * r0 - cw * r1;
        } else if (epi == 1) {
            Y[n] += r0;
            if (B > 1) Y[N + n] += r1;
        } else {
            Y[n] = r0;
            if (B > 1) Y[N + n] = r1;
        }
    }
}

// Fused RMSNorm(1024) + Gate+Up+SwiGLU BF12 GEMV
extern "C" __global__ void __launch_bounds__(128) lk_t3_gemv_bf12_swiglu(
    const LkT3State* __restrict__ st,
    const float* __restrict__ X,
    const float* __restrict__ rms_w,
    const uint8_t* __restrict__ W_hi8,
    const uint8_t* __restrict__ W_lo4,
    const int32_t* __restrict__ esc_ptr,
    const uint16_t* __restrict__ esc_col,
    const uint16_t* __restrict__ esc_val,
    float* __restrict__ Y,
    int I_pad, int K, int n_esc, float rms_eps)
{
    if (st->done) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int B = st->cfg_batch;

    __shared__ float sX[2048];
    __shared__ float sm_red[4];
    const float* xp = X;
    if (rms_w != nullptr) {
        lk_smem_rmsnorm1024(X, rms_w, sX, sm_red, B, rms_eps, tid, wid, lane);
        xp = sX;
    }

    int n = (int)blockIdx.x * 4 + wid;
    if (n >= I_pad) return;

    const uint8_t* hig = W_hi8 + (size_t)n * K;
    const uint8_t* log_p = W_lo4 + (size_t)n * (K >> 1);
    const uint8_t* hiu = W_hi8 + (size_t)(I_pad + n) * K;
    const uint8_t* lou_p = W_lo4 + (size_t)(I_pad + n) * (K >> 1);
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    int lane8 = lane << 3;

    if (B == 1) {
        for (int base = 0; base < K; base += 256) {
            int gk = base + lane8;
            uint2 hg = tf_ld_cs_u2(hig + gk);
            uint32_t lg = tf_ld_cs_u32(log_p + (gk >> 1));
            uint2 hu = tf_ld_cs_u2(hiu + gk);
            uint32_t lu = tf_ld_cs_u32(lou_p + (gk >> 1));
            float4 gfa = tf_bf12x4_fixed_to_float4(hg.x, lg & 0xFFFFu);
            float4 gfb = tf_bf12x4_fixed_to_float4(hg.y, lg >> 16);
            float4 ufa = tf_bf12x4_fixed_to_float4(hu.x, lu & 0xFFFFu);
            float4 ufb = tf_bf12x4_fixed_to_float4(hu.y, lu >> 16);
            float4 xv0 = *reinterpret_cast<const float4*>(xp + gk);
            float4 xv1 = *reinterpret_cast<const float4*>(xp + gk + 4);
            g0 += tf_dot4(gfa, xv0) + tf_dot4(gfb, xv1);
            u0 += tf_dot4(ufa, xv0) + tf_dot4(ufb, xv1);
        }
    } else {
        for (int base = 0; base < K; base += 256) {
            int gk = base + lane8;
            uint2 hg = tf_ld_cs_u2(hig + gk);
            uint32_t lg = tf_ld_cs_u32(log_p + (gk >> 1));
            uint2 hu = tf_ld_cs_u2(hiu + gk);
            uint32_t lu = tf_ld_cs_u32(lou_p + (gk >> 1));
            float4 gfa = tf_bf12x4_fixed_to_float4(hg.x, lg & 0xFFFFu);
            float4 gfb = tf_bf12x4_fixed_to_float4(hg.y, lg >> 16);
            float4 ufa = tf_bf12x4_fixed_to_float4(hu.x, lu & 0xFFFFu);
            float4 ufb = tf_bf12x4_fixed_to_float4(hu.y, lu >> 16);
            float4 xv0 = *reinterpret_cast<const float4*>(xp + gk);
            float4 xv1 = *reinterpret_cast<const float4*>(xp + gk + 4);
            g0 += tf_dot4(gfa, xv0) + tf_dot4(gfb, xv1);
            u0 += tf_dot4(ufa, xv0) + tf_dot4(ufb, xv1);
            float4 yv0 = *reinterpret_cast<const float4*>(xp + K + gk);
            float4 yv1 = *reinterpret_cast<const float4*>(xp + K + gk + 4);
            g1 += tf_dot4(gfa, yv0) + tf_dot4(gfb, yv1);
            u1 += tf_dot4(ufa, yv0) + tf_dot4(ufb, yv1);
        }
    }
    if (n_esc > 0) {
        const __half* esc_val_h = reinterpret_cast<const __half*>(esc_val);
        for (int idx = esc_ptr[n] + lane; idx < esc_ptr[n + 1]; idx += 32) {
            int col = (int)esc_col[idx];
            float w = __half2float(esc_val_h[idx]);
            g0 = fmaf(w, xp[col], g0);
            if (B > 1) g1 = fmaf(w, xp[K + col], g1);
        }
        int un = I_pad + n;
        for (int idx = esc_ptr[un] + lane; idx < esc_ptr[un + 1]; idx += 32) {
            int col = (int)esc_col[idx];
            float w = __half2float(esc_val_h[idx]);
            u0 = fmaf(w, xp[col], u0);
            if (B > 1) u1 = fmaf(w, xp[K + col], u1);
        }
    }
    float rg0 = tf_warp_sum(g0), ru0 = tf_warp_sum(u0);
    float rg1 = (B > 1) ? tf_warp_sum(g1) : 0.0f;
    float ru1 = (B > 1) ? tf_warp_sum(u1) : 0.0f;
    if (lane == 0) {
        Y[n] = tf_siluf(rg0) * ru0;
        if (B > 1) Y[I_pad + n] = tf_siluf(rg1) * ru1;
    }
}

// High-BW Zero-I2F Vectorized __half2 Q8_g32 GEMV (-50% DRAM BW vs FP16, optional fused RMSNorm!)
extern "C" __global__ void __launch_bounds__(128) lk_t3_gemv_q8(
    const LkT3State* __restrict__ st,
    const float* __restrict__ X,
    const float* __restrict__ rms_w,
    const int8_t* __restrict__ Wq,
    const __half* __restrict__ Ws,
    float* __restrict__ Y,
    int N, int K, int epi, int check_valid_second, float rms_eps)
{
    if (st->done) return;
    if (check_valid_second && !st->valid_second) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int B = st->cfg_batch;

    __shared__ float sX[2048];
    __shared__ float sm_red[4];
    const float* xp = X;
    if (rms_w != nullptr) {
        lk_smem_rmsnorm1024(X, rms_w, sX, sm_red, B, rms_eps, tid, wid, lane);
        xp = sX;
    }

    int n = (int)blockIdx.x * 4 + wid;
    if (n >= N) return;

    int nG = K >> 5;
    const int8_t* w_row = Wq + (size_t)n * K;
    const __half* s_row = Ws + (size_t)n * nG;
    float a0 = 0.0f, a1 = 0.0f;
    int k_full = K & ~255;
    int lane8 = lane << 3;

    if (B == 1) {
        for (int base = 0; base < k_full; base += 256) {
            int gk = base + lane8;
            float sc = __half2float(s_row[gk >> 5]);
            uint2 w8 = tf_ld_cs_u2(w_row + gk);
            float4 wf0 = tf_q8x4_to_float4(w8.x);
            float4 wf1 = tf_q8x4_to_float4(w8.y);
            a0 = fmaf(sc, tf_dot4(wf0, *reinterpret_cast<const float4*>(xp + gk))
                        + tf_dot4(wf1, *reinterpret_cast<const float4*>(xp + gk + 4)), a0);
        }
        for (int gk = k_full + (lane << 2); gk < K; gk += 128) {
            float sc = __half2float(s_row[gk >> 5]);
            float4 wf = tf_q8x4_to_float4(tf_ld_cs_u32(w_row + gk));
            a0 = fmaf(sc, tf_dot4(wf, *reinterpret_cast<const float4*>(xp + gk)), a0);
        }
    } else {
        for (int base = 0; base < k_full; base += 256) {
            int gk = base + lane8;
            float sc = __half2float(s_row[gk >> 5]);
            uint2 w8 = tf_ld_cs_u2(w_row + gk);
            float4 wf0 = tf_q8x4_to_float4(w8.x);
            float4 wf1 = tf_q8x4_to_float4(w8.y);
            a0 = fmaf(sc, tf_dot4(wf0, *reinterpret_cast<const float4*>(xp + gk))
                        + tf_dot4(wf1, *reinterpret_cast<const float4*>(xp + gk + 4)), a0);
            a1 = fmaf(sc, tf_dot4(wf0, *reinterpret_cast<const float4*>(xp + K + gk))
                        + tf_dot4(wf1, *reinterpret_cast<const float4*>(xp + K + gk + 4)), a1);
        }
        for (int gk = k_full + (lane << 2); gk < K; gk += 128) {
            float sc = __half2float(s_row[gk >> 5]);
            float4 wf = tf_q8x4_to_float4(tf_ld_cs_u32(w_row + gk));
            a0 = fmaf(sc, tf_dot4(wf, *reinterpret_cast<const float4*>(xp + gk)), a0);
            a1 = fmaf(sc, tf_dot4(wf, *reinterpret_cast<const float4*>(xp + K + gk)), a1);
        }
    }

    float r0 = tf_warp_sum(a0);
    float r1 = (B > 1) ? tf_warp_sum(a1) : 0.0f;
    if (lane == 0) {
        if (epi == 4 && B > 1) {
            float cw = st->cfg_weight;
            Y[n] = (1.0f + cw) * r0 - cw * r1;
        } else if (epi == 1) {
            Y[n] += r0;
            if (B > 1) Y[N + n] += r1;
        } else {
            Y[n] = r0;
            if (B > 1) Y[N + n] = r1;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) lk_t3_gemv_q8_swiglu(
    const LkT3State* __restrict__ st,
    const float* __restrict__ X,
    const float* __restrict__ rms_w,
    const int8_t* __restrict__ Wq,
    const __half* __restrict__ Ws,
    float* __restrict__ Y,
    int I_pad, int K, float rms_eps)
{
    if (st->done) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int B = st->cfg_batch;

    __shared__ float sX[2048];
    __shared__ float sm_red[4];
    const float* xp = X;
    if (rms_w != nullptr) {
        lk_smem_rmsnorm1024(X, rms_w, sX, sm_red, B, rms_eps, tid, wid, lane);
        xp = sX;
    }

    int n = (int)blockIdx.x * 4 + wid;
    if (n >= I_pad) return;

    int nG = K >> 5;
    const int8_t* wg = Wq + (size_t)n * K;
    const __half* sg = Ws + (size_t)n * nG;
    const int8_t* wu = Wq + (size_t)(I_pad + n) * K;
    const __half* su = Ws + (size_t)(I_pad + n) * nG;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    int k_full = K & ~511;
    int lane16 = lane << 4;

    if (B == 1) {
        const uint8_t* wq_u8 = reinterpret_cast<const uint8_t*>(Wq);
        const uint8_t* ws_u8 = reinterpret_cast<const uint8_t*>(Ws);
        for (int base = 0; base < k_full; base += 512) {
            int gk = base + lane16;
            float4 x0 = *reinterpret_cast<const float4*>(xp + gk);
            float4 x1 = *reinterpret_cast<const float4*>(xp + gk + 4);
            float4 x2 = *reinterpret_cast<const float4*>(xp + gk + 8);
            float4 x3 = *reinterpret_cast<const float4*>(xp + gk + 12);
            g0 += tf_dot16_q8_g32(wq_u8, ws_u8, n, K, gk, x0, x1, x2, x3);
            u0 += tf_dot16_q8_g32(wq_u8, ws_u8, I_pad + n, K, gk, x0, x1, x2, x3);
        }
        for (int gk = k_full + (lane << 3); gk < K; gk += 256) {
            int grp = gk >> 5;
            float scg = __half2float(sg[grp]), scu = __half2float(su[grp]);
            uint2 qw_g = tf_ld_cs_u2(wg + gk), qw_u = tf_ld_cs_u2(wu + gk);
            float4 xv0 = *reinterpret_cast<const float4*>(xp + gk);
            float4 xv1 = *reinterpret_cast<const float4*>(xp + gk + 4);
            g0 = fmaf(scg, tf_dot4(tf_q8x4_to_float4(qw_g.x), xv0) + tf_dot4(tf_q8x4_to_float4(qw_g.y), xv1), g0);
            u0 = fmaf(scu, tf_dot4(tf_q8x4_to_float4(qw_u.x), xv0) + tf_dot4(tf_q8x4_to_float4(qw_u.y), xv1), u0);
        }
    } else {
        for (int base = 0; base < k_full; base += 512) {
            int gk = base + lane16;
            float4 x0 = *reinterpret_cast<const float4*>(xp + gk);
            float4 x1 = *reinterpret_cast<const float4*>(xp + gk + 4);
            float4 x2 = *reinterpret_cast<const float4*>(xp + gk + 8);
            float4 x3 = *reinterpret_cast<const float4*>(xp + gk + 12);
            float4 y0 = *reinterpret_cast<const float4*>(xp + K + gk);
            float4 y1 = *reinterpret_cast<const float4*>(xp + K + gk + 4);
            float4 y2 = *reinterpret_cast<const float4*>(xp + K + gk + 8);
            float4 y3 = *reinterpret_cast<const float4*>(xp + K + gk + 12);
            int grp = gk >> 5;
            float scg = __half2float(sg[grp]), scu = __half2float(su[grp]);
            uint4 w16g = tf_ld_cs_u4(wg + gk), w16u = tf_ld_cs_u4(wu + gk);
            float4 gfa = tf_q8x4_to_float4(w16g.x), gfb = tf_q8x4_to_float4(w16g.y);
            float4 gfc = tf_q8x4_to_float4(w16g.z), gfd = tf_q8x4_to_float4(w16g.w);
            float4 ufa = tf_q8x4_to_float4(w16u.x), ufb = tf_q8x4_to_float4(w16u.y);
            float4 ufc = tf_q8x4_to_float4(w16u.z), ufd = tf_q8x4_to_float4(w16u.w);
            g0 = fmaf(scg, tf_dot4(gfa, x0) + tf_dot4(gfb, x1) + tf_dot4(gfc, x2) + tf_dot4(gfd, x3), g0);
            u0 = fmaf(scu, tf_dot4(ufa, x0) + tf_dot4(ufb, x1) + tf_dot4(ufc, x2) + tf_dot4(ufd, x3), u0);
            g1 = fmaf(scg, tf_dot4(gfa, y0) + tf_dot4(gfb, y1) + tf_dot4(gfc, y2) + tf_dot4(gfd, y3), g1);
            u1 = fmaf(scu, tf_dot4(ufa, y0) + tf_dot4(ufb, y1) + tf_dot4(ufc, y2) + tf_dot4(ufd, y3), u1);
        }
        for (int gk = k_full + (lane << 3); gk < K; gk += 256) {
            int grp = gk >> 5;
            float scg = __half2float(sg[grp]), scu = __half2float(su[grp]);
            uint2 qw_g = tf_ld_cs_u2(wg + gk), qw_u = tf_ld_cs_u2(wu + gk);
            float4 gfa = tf_q8x4_to_float4(qw_g.x), gfb = tf_q8x4_to_float4(qw_g.y);
            float4 ufa = tf_q8x4_to_float4(qw_u.x), ufb = tf_q8x4_to_float4(qw_u.y);
            float4 xv0 = *reinterpret_cast<const float4*>(xp + gk);
            float4 xv1 = *reinterpret_cast<const float4*>(xp + gk + 4);
            float4 yv0 = *reinterpret_cast<const float4*>(xp + K + gk);
            float4 yv1 = *reinterpret_cast<const float4*>(xp + K + gk + 4);
            g0 = fmaf(scg, tf_dot4(gfa, xv0) + tf_dot4(gfb, xv1), g0);
            u0 = fmaf(scu, tf_dot4(ufa, xv0) + tf_dot4(ufb, xv1), u0);
            g1 = fmaf(scg, tf_dot4(gfa, yv0) + tf_dot4(gfb, yv1), g1);
            u1 = fmaf(scu, tf_dot4(ufa, yv0) + tf_dot4(ufb, yv1), u1);
        }
    }
    float rg0 = tf_warp_sum(g0), ru0 = tf_warp_sum(u0);
    float rg1 = (B > 1) ? tf_warp_sum(g1) : 0.0f;
    float ru1 = (B > 1) ? tf_warp_sum(u1) : 0.0f;
    if (lane == 0) {
        Y[n] = tf_siluf(rg0) * ru0;
        if (B > 1) Y[I_pad + n] = tf_siluf(rg1) * ru1;
    }
}

// Online-softmax step helper (1 head, single-cycle hardware SFU ex2)
__device__ __forceinline__ void lk_gqa_step_head(
    float q0, float q1, float k0, float k1, float v0, float v1,
    float& m_val, float& l_val, float& a0, float& a1)
{
    float score = tf_warp_sum(fmaf(q0, k0, q1 * k1));
    float w;
    if (score > m_val) {
        float alpha = (l_val > 0.0f) ? tf_ex2_ftz(fmaxf(m_val - score, -115.0f)) : 0.0f;
        a0 *= alpha;
        a1 *= alpha;
        l_val *= alpha;
        m_val = score;
        w = 1.0f;
    } else {
        w = tf_ex2_ftz(fmaxf(score - m_val, -115.0f));
    }
    l_val += w;
    a0 = fmaf(w, v0, a0);
    a1 = fmaf(w, v1, a1);
}

// 8-warp block reduction into Split-KV partial slot [66] (o[0..63], m, l)
__device__ __forceinline__ void lk_gqa_block_reduce_write(
    float m_val, float l_val, float a0, float a1,
    float* s_m, float* s_l, float s_o[8][64],
    float* part_dst, int wid, int lane)
{
    if (lane == 0) { s_m[wid] = m_val; s_l[wid] = l_val; }
    s_o[wid][lane]      = a0;
    s_o[wid][lane + 32] = a1;
    __syncthreads();
    if (wid == 0) {
        float gm = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (s_l[j] > 0.0f) gm = fmaxf(gm, s_m[j]);
        }
        float gl = 0.0f, o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (s_l[j] > 0.0f) {
                float wj = tf_ex2_ftz(fmaxf(s_m[j] - gm, -115.0f));
                gl = fmaf(wj, s_l[j], gl);
                o0 = fmaf(wj, s_o[j][lane], o0);
                o1 = fmaf(wj, s_o[j][lane + 32], o1);
            }
        }
        if (gl > 0.0f) {
            part_dst[lane]      = o0;
            part_dst[lane + 32] = o1;
        }
        if (lane == 0) {
            part_dst[64] = gm;
            part_dst[65] = gl;
        }
    }
    __syncthreads();
}

// Fused Decode RoPE + KV Cache Write + Split-KV GQA-Group-Shared Attention!
// Grid: (n_kv * s_split, B, 1) -> 64 CTAs on RTX 3090 (82 SMs), 8 warps/CTA = 512 warps in flight!
// Shares each K/V load across all gqa_ratio=4 Q-heads AND overlaps K + V DRAM loads!
extern "C" __global__ void __launch_bounds__(256) lk_t3_dec_gqa_split(
    const LkT3State* __restrict__ st,
    const float* __restrict__ qkv,      // [B, (16 + 2*n_kv) * 64]
    const float* __restrict__ inv_freq, // [32]
    __half* __restrict__ k_cache,       // [B, n_kv, max_ctx, 64]
    __half* __restrict__ v_cache,       // [B, n_kv, max_ctx, 64]
    float* __restrict__ part_buf,       // [B, 16, s_split, 66]
    int n_kv, int max_ctx, int s_split)
{
    if (st->done) return;
    int b = (int)blockIdx.y;
    if (b >= st->cfg_batch) return;
    int kvh = (int)blockIdx.x / s_split;
    int sp  = (int)blockIdx.x - kvh * s_split;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int pos = st->kv_pos;
    int n_tot = 16 + 2 * n_kv;
    int gqa_ratio = 16 / n_kv;
    int h0 = kvh * gqa_ratio;
    const float* qkv_b = qkv + (size_t)b * (n_tot * 64);

    float ang = (float)pos * inv_freq[lane];
    float sv, cv;
    lk_sincosf_cw(ang, &sv, &cv);
    float c16 = __half2float(__float2half_rn(cv));
    float s16 = __half2float(__float2half_rn(sv));
    constexpr float Q_LOG2E = 0.125f * 1.4426950408889634f;

    __half* kb = k_cache + ((size_t)b * n_kv + kvh) * max_ctx * 64;
    __half* vb = v_cache + ((size_t)b * n_kv + kvh) * max_ctx * 64;

    // Leader block (sp == 0), warp 0 rotates K_new & writes KV cache at `pos` (zero races!)
    float rk_new0 = 0.0f, rk_new1 = 0.0f, rv_new0 = 0.0f, rv_new1 = 0.0f;
    if (sp == 0 && wid == 0) {
        const float* kp_new = qkv_b + (16 + kvh) * 64;
        const float* vp_new = qkv_b + (16 + n_kv + kvh) * 64;
        float kx0 = kp_new[lane];
        float kx1 = kp_new[lane + 32];
        __half hk0 = __float2half_rn(kx0 * c16 - kx1 * s16);
        __half hk1 = __float2half_rn(kx1 * c16 + kx0 * s16);
        __half hv0 = __float2half_rn(vp_new[lane]);
        __half hv1 = __float2half_rn(vp_new[lane + 32]);
        __half* kdst = kb + (size_t)pos * 64;
        __half* vdst = vb + (size_t)pos * 64;
        kdst[lane]      = hk0;
        kdst[lane + 32] = hk1;
        vdst[lane]      = hv0;
        vdst[lane + 32] = hv1;
        rk_new0 = __half2float(hk0);
        rk_new1 = __half2float(hk1);
        rv_new0 = __half2float(hv0);
        rv_new1 = __half2float(hv1);
    }

    __shared__ float s_m[8], s_l[8];
    __shared__ float s_o[8][64];
    int step_stride = s_split * 8;

    if (gqa_ratio == 4) {
        // Unrolled 4-head GQA fast path (loudr-1 / loudr-1-turbo): 4x less KV DRAM traffic, 0 spills!
        const float* qp0 = qkv_b + (h0 + 0) * 64;
        const float* qp1 = qkv_b + (h0 + 1) * 64;
        const float* qp2 = qkv_b + (h0 + 2) * 64;
        const float* qp3 = qkv_b + (h0 + 3) * 64;
        float x0a = qp0[lane], x0b = qp0[lane + 32];
        float x1a = qp1[lane], x1b = qp1[lane + 32];
        float x2a = qp2[lane], x2b = qp2[lane + 32];
        float x3a = qp3[lane], x3b = qp3[lane + 32];
        float q0_0 = (x0a * c16 - x0b * s16) * Q_LOG2E, q1_0 = (x0b * c16 + x0a * s16) * Q_LOG2E;
        float q0_1 = (x1a * c16 - x1b * s16) * Q_LOG2E, q1_1 = (x1b * c16 + x1a * s16) * Q_LOG2E;
        float q0_2 = (x2a * c16 - x2b * s16) * Q_LOG2E, q1_2 = (x2b * c16 + x2a * s16) * Q_LOG2E;
        float q0_3 = (x3a * c16 - x3b * s16) * Q_LOG2E, q1_3 = (x3b * c16 + x3a * s16) * Q_LOG2E;

        float m0 = -1e30f, l0 = 0.0f, a0_0 = 0.0f, a1_0 = 0.0f;
        float m1 = -1e30f, l1 = 0.0f, a0_1 = 0.0f, a1_1 = 0.0f;
        float m2 = -1e30f, l2 = 0.0f, a0_2 = 0.0f, a1_2 = 0.0f;
        float m3 = -1e30f, l3 = 0.0f, a0_3 = 0.0f, a1_3 = 0.0f;

        if (sp == 0 && wid == 0) {
            m0 = tf_warp_sum(fmaf(q0_0, rk_new0, q1_0 * rk_new1)); l0 = 1.0f; a0_0 = rv_new0; a1_0 = rv_new1;
            m1 = tf_warp_sum(fmaf(q0_1, rk_new0, q1_1 * rk_new1)); l1 = 1.0f; a0_1 = rv_new0; a1_1 = rv_new1;
            m2 = tf_warp_sum(fmaf(q0_2, rk_new0, q1_2 * rk_new1)); l2 = 1.0f; a0_2 = rv_new0; a1_2 = rv_new1;
            m3 = tf_warp_sum(fmaf(q0_3, rk_new0, q1_3 * rk_new1)); l3 = 1.0f; a0_3 = rv_new0; a1_3 = rv_new1;
        }

        for (int kt = sp * 8 + wid; kt < pos; kt += step_stride) {
            const __half* kp = kb + (size_t)kt * 64;
            const __half* vp = vb + (size_t)kt * 64;
            // Overlap K and V global loads before warp shuffles!
            float k0 = __half2float(kp[lane]);
            float k1 = __half2float(kp[lane + 32]);
            float v0 = __half2float(vp[lane]);
            float v1 = __half2float(vp[lane + 32]);
            lk_gqa_step_head(q0_0, q1_0, k0, k1, v0, v1, m0, l0, a0_0, a1_0);
            lk_gqa_step_head(q0_1, q1_1, k0, k1, v0, v1, m1, l1, a0_1, a1_1);
            lk_gqa_step_head(q0_2, q1_2, k0, k1, v0, v1, m2, l2, a0_2, a1_2);
            lk_gqa_step_head(q0_3, q1_3, k0, k1, v0, v1, m3, l3, a0_3, a1_3);
        }

        lk_gqa_block_reduce_write(m0, l0, a0_0, a1_0, s_m, s_l, s_o,
            part_buf + ((((size_t)b * 16 + (h0 + 0)) * s_split + sp) * 66), wid, lane);
        lk_gqa_block_reduce_write(m1, l1, a0_1, a1_1, s_m, s_l, s_o,
            part_buf + ((((size_t)b * 16 + (h0 + 1)) * s_split + sp) * 66), wid, lane);
        lk_gqa_block_reduce_write(m2, l2, a0_2, a1_2, s_m, s_l, s_o,
            part_buf + ((((size_t)b * 16 + (h0 + 2)) * s_split + sp) * 66), wid, lane);
        lk_gqa_block_reduce_write(m3, l3, a0_3, a1_3, s_m, s_l, s_o,
            part_buf + ((((size_t)b * 16 + (h0 + 3)) * s_split + sp) * 66), wid, lane);
    } else {
        // MHA (Chatterbox n_kv=16, gqa_ratio=1) or arbitrary n_kv dividing 16
        for (int gh = 0; gh < gqa_ratio; ++gh) {
            int h = h0 + gh;
            const float* qp = qkv_b + h * 64;
            float qx0 = qp[lane];
            float qx1 = qp[lane + 32];
            float q0 = (qx0 * c16 - qx1 * s16) * Q_LOG2E;
            float q1 = (qx1 * c16 + qx0 * s16) * Q_LOG2E;
            float m_val = -1e30f, l_val = 0.0f, a0 = 0.0f, a1 = 0.0f;
            if (sp == 0 && wid == 0) {
                m_val = tf_warp_sum(fmaf(q0, rk_new0, q1 * rk_new1));
                l_val = 1.0f;
                a0 = rv_new0;
                a1 = rv_new1;
            }
            for (int kt = sp * 8 + wid; kt < pos; kt += step_stride) {
                const __half* kp = kb + (size_t)kt * 64;
                const __half* vp = vb + (size_t)kt * 64;
                float k0 = __half2float(kp[lane]);
                float k1 = __half2float(kp[lane + 32]);
                float v0 = __half2float(vp[lane]);
                float v1 = __half2float(vp[lane + 32]);
                lk_gqa_step_head(q0, q1, k0, k1, v0, v1, m_val, l_val, a0, a1);
            }
            lk_gqa_block_reduce_write(m_val, l_val, a0, a1, s_m, s_l, s_o,
                part_buf + ((((size_t)b * 16 + h) * s_split + sp) * 66), wid, lane);
        }
    }
}

// Fast L2-resident Split-KV Combine (1 warp per Q-head, 16*B blocks, ~1 us!)
extern "C" __global__ void __launch_bounds__(32) lk_t3_dec_gqa_reduce(
    const LkT3State* __restrict__ st,
    const float* __restrict__ part_buf, // [B, 16, s_split, 66]
    float* __restrict__ attn_out,       // [B, 1024]
    int s_split)
{
    if (st->done) return;
    int b = (int)blockIdx.y;
    if (b >= st->cfg_batch) return;
    int h = (int)blockIdx.x;
    int lane = (int)threadIdx.x;

    const float* base = part_buf + (((size_t)b * 16 + h) * s_split) * 66;
    float gm = -1e30f;
    for (int sp = 0; sp < s_split; ++sp) {
        const float* p = base + (size_t)sp * 66;
        if (p[65] > 0.0f) gm = fmaxf(gm, p[64]);
    }
    float gl = 0.0f, o0 = 0.0f, o1 = 0.0f;
    for (int sp = 0; sp < s_split; ++sp) {
        const float* p = base + (size_t)sp * 66;
        float lp = p[65];
        if (lp > 0.0f) {
            float w = tf_ex2_ftz(fmaxf(p[64] - gm, -115.0f));
            gl = fmaf(w, lp, gl);
            o0 = fmaf(w, p[lane], o0);
            o1 = fmaf(w, p[lane + 32], o1);
        }
    }
    float inv = 1.0f / fmaxf(gl, 1e-30f);
    float* op = attn_out + (size_t)b * 1024 + h * 64;
    op[lane]      = o0 * inv;
    op[lane + 32] = o1 * inv;
}

// Native On-GPU FP64 Philox-4x32-10 + LR-SAMPLER-v1 + eos_peak + state advance!
// 1 block of 256 threads — ZERO D2H logit syncs, 100% CUDA-Graph capturable!
// slot_role: 0 = single token, 1 = fusion_mtp2 first token (a), 2 = fusion_mtp2 second token (b)
extern "C" __global__ void __launch_bounds__(256) lk_t3_sample_f64(
    LkT3State* __restrict__ st,
    const float* __restrict__ logits,     // [V]
    uint8_t* __restrict__ seen,           // [V]
    const uint8_t* __restrict__ silence,  // [V]
    double* __restrict__ s_buf,           // [V] L2-resident scratch (65 KB)
    int* __restrict__ out_tokens,         // [cap]
    int V, int slot_role)
{
    if (st->done) return;
    if (slot_role == 2 && !st->valid_second) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int cur_step = st->step;
    int stop_tok = st->stop_token;
    bool mask_eos = (cur_step < st->eos_floor);
    double temp = st->temperature;
    double rep = st->rep_penalty;
    bool use_rep = (rep != 1.0);

    // Pass 1: exact IEEE FP64 logit prep (EOS floor + rep penalty + temperature) + s_max
    double local_max = -1e300;
    for (int i = tid; i < V; i += 256) {
        double z = (double)logits[i];
        if (mask_eos && i == stop_tok) z = -__longlong_as_double(0x7ff0000000000000LL);
        if (use_rep && seen[i]) {
            z = (z > 0.0) ? (z / rep) : (z * rep);
        }
        double s = z / temp;
        s_buf[i] = s;
        if (s > local_max) local_max = s;
    }

    __shared__ double sh_d[8];
    __shared__ int sh_i[8];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        double other = __shfl_xor_sync(0xffffffffu, local_max, off);
        if (other > local_max) local_max = other;
    }
    if (lane == 0) sh_d[wid] = local_max;
    __syncthreads();
    if (tid == 0) {
        double mx = sh_d[0];
        for (int j = 1; j < 8; ++j) if (sh_d[j] > mx) mx = sh_d[j];
        sh_d[0] = mx;
    }
    __syncthreads();
    double s_max = sh_d[0];
    double thresh = s_max + st->min_p_log;
    bool use_minp = (st->use_min_p != 0);
    bool do_eos_obs = (st->observe_eos != 0) && (cur_step > st->eos_floor);
    bool is_greedy = (st->greedy != 0);

    // Pass 2: Fused min_p filter + EOS peak weight sum + on-the-fly FP64 Philox Gumbel argmax!
    // Skip Philox & transcendentals on quads where zero tokens pass min_p/silence (~98% skip!).
    double local_wsum = 0.0;
    double best_g = -__longlong_as_double(0x7ff0000000000000LL);
    int best_idx = V;

    // torch.multinomial takes the largest p / e with exponential numbers e, and so does this with the same e.
    const float* draws = st->draws ? st->draws + (size_t)(cur_step % st->draw_rows) * V : nullptr;
    uint32_t k0 = (uint32_t)(st->seed & 0xFFFFFFFFULL);
    uint32_t k1 = (uint32_t)(st->seed >> 32);
    int quads = (V + 3) >> 2;
    constexpr double INV_2P32 = 1.0 / 4294967296.0;

    for (int q = tid; q < quads; q += 256) {
        int base_c = q << 2;
        double sv0 = (base_c + 0 < V) ? s_buf[base_c + 0] : -1e300;
        double sv1 = (base_c + 1 < V) ? s_buf[base_c + 1] : -1e300;
        double sv2 = (base_c + 2 < V) ? s_buf[base_c + 2] : -1e300;
        double sv3 = (base_c + 3 < V) ? s_buf[base_c + 3] : -1e300;
        bool kp0 = (base_c + 0 < V) && ((!use_minp) || (sv0 >= thresh) || (silence[base_c + 0] != 0));
        bool kp1 = (base_c + 1 < V) && ((!use_minp) || (sv1 >= thresh) || (silence[base_c + 1] != 0));
        bool kp2 = (base_c + 2 < V) && ((!use_minp) || (sv2 >= thresh) || (silence[base_c + 2] != 0));
        bool kp3 = (base_c + 3 < V) && ((!use_minp) || (sv3 >= thresh) || (silence[base_c + 3] != 0));
        if (!(kp0 || kp1 || kp2 || kp3)) continue;

        uint4 rnd = (is_greedy || draws)
            ? make_uint4(0u, 0u, 0u, 0u)
            : lk_philox_4x32_10((uint32_t)q, (uint32_t)cur_step, 0u, 0u, k0, k1);

        auto eval_lane = [&](int col, double s, bool keep, uint32_t rv) {
            if (!keep) return;
            if (do_eos_obs) local_wsum += exp(s - s_max);
            double g = is_greedy ? s : (s - log(draws ? (double)draws[col] : -log(((double)rv + 0.5) * INV_2P32)));
            if (g > best_g || (g == best_g && col < best_idx)) {
                best_g = g;
                best_idx = col;
            }
        };
        eval_lane(base_c + 0, sv0, kp0, rnd.x);
        eval_lane(base_c + 1, sv1, kp1, rnd.y);
        eval_lane(base_c + 2, sv2, kp2, rnd.z);
        eval_lane(base_c + 3, sv3, kp3, rnd.w);
    }

    // Reduce EOS weight sum if observing
    if (do_eos_obs) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_wsum += __shfl_xor_sync(0xffffffffu, local_wsum, off);
        }
        if (lane == 0) sh_d[wid] = local_wsum;
        __syncthreads();
        if (tid == 0) {
            double total = 0.0;
            for (int j = 0; j < 8; ++j) total += sh_d[j];
            if (total > 0.0) {
                double prob = exp(s_buf[stop_tok] - s_max) / total;
                if (prob > st->peak_prob) {
                    st->peak_prob = prob;
                    st->peak_at = cur_step;
                }
            }
        }
        __syncthreads();
    }

    // Reduce (best_g, best_idx) with strict lowest-index tie-breaking
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        double og = __shfl_xor_sync(0xffffffffu, best_g, off);
        int oi = __shfl_xor_sync(0xffffffffu, best_idx, off);
        if (og > best_g || (og == best_g && oi < best_idx)) {
            best_g = og;
            best_idx = oi;
        }
    }
    if (lane == 0) { sh_d[wid] = best_g; sh_i[wid] = best_idx; }
    __syncthreads();

    if (tid == 0) {
        double bg = sh_d[0];
        int bi = sh_i[0];
        for (int j = 1; j < 8; ++j) {
            if (sh_d[j] > bg || (sh_d[j] == bg && sh_i[j] < bi)) {
                bg = sh_d[j];
                bi = sh_i[j];
            }
        }
        if (bi >= V) bi = 0;

        int out_pos = st->n_out;
        out_tokens[out_pos] = bi;
        st->n_out = out_pos + 1;
        if (bi != stop_tok) {
            seen[bi] = 1u;
        }
        st->step = cur_step + 1;

        if (slot_role == 0) {
            st->cur_tok_a = bi;
            if (bi == stop_tok || st->n_out >= st->max_new_tokens) {
                st->done = 1;
            } else {
                st->pair_idx += 1;
                st->kv_pos += 1;
                st->speech_pos += 1;
            }
        } else if (slot_role == 1) {
            st->cur_tok_a = bi;
            if (bi == stop_tok || st->n_out >= st->max_new_tokens) {
                st->valid_second = 0;
                st->done = 1;
            } else {
                st->valid_second = 1;
            }
        } else {
            st->cur_tok_b = bi;
            if (bi == stop_tok || st->n_out >= st->max_new_tokens) {
                st->done = 1;
            } else {
                st->pair_idx += 1;
                st->kv_pos += 1;
                st->speech_pos += 1;
            }
        }
    }
}

// =========================================================================
// 2. STAGE 2a (FLOW CONFORMER ENCODER — STRICT FP32!)
// =========================================================================

extern "C" __global__ void __launch_bounds__(192) lk_flow_spk_norm_f32(
    const float* __restrict__ raw, // [192]
    float* __restrict__ normed)    // [192]
{
    int tid = (int)threadIdx.x;
    float v = (tid < 192) ? raw[tid] : 0.0f;
    float s2 = tf_warp_sum(v * v);
    __shared__ float sm[6];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) sm[wid] = s2;
    __syncthreads();
    float total = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5];
    float inv = 1.0f / fmaxf(sqrtf(total), 1e-12f);
    if (tid < 192) normed[tid] = v * inv;
}

extern "C" __global__ void lk_flow_input_embed_f32(
    const int* __restrict__ tokens,
    const float* __restrict__ emb, // [6561, 512]
    float* __restrict__ out,       // [T, 512]
    int T)
{
    int d4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int t  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d4 >= 512 || t >= T) return;
    int tok = tokens[t];
    *reinterpret_cast<float4*>(out + (size_t)t * 512 + d4) =
        *reinterpret_cast<const float4*>(emb + (size_t)tok * 512 + d4);
}

// Register-resident FP32 LayerNorm(512, eps) with optional post-scale (sqrt(512)) & optional pre-bias
extern "C" __global__ void __launch_bounds__(128) lk_flow_ln512_f32(
    const float* __restrict__ x,
    const float* __restrict__ pre_bias, // optional
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int T, float eps, float post_scale)
{
    int row = (int)blockIdx.x;
    if (row >= T) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    float4 v = reinterpret_cast<const float4*>(x + (size_t)row * 512)[tid];
    if (pre_bias) {
        float4 pb = reinterpret_cast<const float4*>(pre_bias)[tid];
        v.x += pb.x; v.y += pb.y; v.z += pb.z; v.w += pb.w;
    }
    float s1 = v.x + v.y + v.z + v.w;
    float s2 = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    __shared__ float sm1[4], sm2[4];
    s1 = tf_warp_sum(s1);
    s2 = tf_warp_sum(s2);
    if (lane == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    __syncthreads();
    float mean = (sm1[0] + sm1[1] + sm1[2] + sm1[3]) * (1.0f / 512.0f);
    float var  = fmaxf((sm2[0] + sm2[1] + sm2[2] + sm2[3]) * (1.0f / 512.0f) - mean * mean, 0.0f);
    float inv  = rsqrtf(var + eps);

    float4 ww = reinterpret_cast<const float4*>(w)[tid];
    float4 bb = reinterpret_cast<const float4*>(b)[tid];
    reinterpret_cast<float4*>(y + (size_t)row * 512)[tid] = make_float4(
        fmaf((v.x - mean) * inv, ww.x, bb.x) * post_scale,
        fmaf((v.y - mean) * inv, ww.y, bb.y) * post_scale,
        fmaf((v.z - mean) * inv, ww.z, bb.z) * post_scale,
        fmaf((v.w - mean) * inv, ww.w, bb.w) * post_scale);
}

// EspnetRelPositionalEncoding [2*T - 1, 512] FP32 (0 stack via Cody-Waite sincos!)
extern "C" __global__ void lk_flow_rel_pos_emb_f32(
    float* __restrict__ pos_emb,
    int T, int D)
{
    int pair = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int L = 2 * T - 1;
    if (pair >= (D >> 1) || row >= L) return;
    float pos = (float)((T - 1) - row);
    float div = expf((float)(2 * pair) * (-9.210340371976184f / (float)D));
    float s, c;
    lk_sincosf_cw(pos * div, &s, &c);
    pos_emb[(size_t)row * D + 2 * pair]     = s;
    pos_emb[(size_t)row * D + 2 * pair + 1] = c;
}

// General FP32 im2col for Conformer pre_lookahead (k=4 right-pad 3, k=3 left-pad 2) & 2x upsample + k=5 left-pad 4
extern "C" __global__ void lk_flow_im2col_1d_f32(
    const float* __restrict__ x, // [T_in, C]
    float* __restrict__ col,     // [T_out, K * C]
    int T_in, int T_out, int C, int K, int pad_left, int upsample2)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int t  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int k  = (int)blockIdx.z;
    if (c4 >= C || t >= T_out || k >= K) return;
    int ti = t - pad_left + k;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (upsample2) {
        if (ti >= 0 && ti < T_out) {
            int si = ti >> 1;
            if (si < T_in) v = *reinterpret_cast<const float4*>(x + (size_t)si * C + c4);
        }
    } else {
        if (ti >= 0 && ti < T_in) {
            v = *reinterpret_cast<const float4*>(x + (size_t)ti * C + c4);
        }
    }
    *reinterpret_cast<float4*>(col + (size_t)t * (K * C) + (size_t)k * C + c4) = v;
}

// Vectorized FP32 bias + activation (0=none, 1=LeakyReLU(0.01), 2=SiLU) + optional residual
extern "C" __global__ void lk_flow_bias_act_res_f32(
    float* __restrict__ y,
    const float* __restrict__ bias,
    const float* __restrict__ res, // optional
    int M, int N, int act_type)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int r  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= N || r >= M) return;
    float4* yp = reinterpret_cast<float4*>(y + (size_t)r * N + c4);
    float4 v = *yp;
    if (bias) {
        float4 b = *reinterpret_cast<const float4*>(bias + c4);
        v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
    }
    if (act_type == 1) {
        v.x = (v.x >= 0.0f) ? v.x : (v.x * 0.01f);
        v.y = (v.y >= 0.0f) ? v.y : (v.y * 0.01f);
        v.z = (v.z >= 0.0f) ? v.z : (v.z * 0.01f);
        v.w = (v.w >= 0.0f) ? v.w : (v.w * 0.01f);
    } else if (act_type == 2) {
        v.x = tf_siluf(v.x); v.y = tf_siluf(v.y);
        v.z = tf_siluf(v.z); v.w = tf_siluf(v.w);
    }
    if (res) {
        float4 rv = *reinterpret_cast<const float4*>(res + (size_t)r * N + c4);
        v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w;
    }
    *yp = v;
}

// Strict FP32 O(T)-memory Flash-RelPosAttention (H=8, Dh=64, BM=32, BN=32, 0 B spills!)
// Direct gp = (T - 1) - i + j indexing (zero _rel_shift materialization!)
// Grid: (ceil(T / 32), 8, 1), Block: (128, 1, 1) -> 4 threads per query row (16 dims/thread)
extern "C" __global__ void __launch_bounds__(128) lk_flow_relpos_flash_attn_f32(
    const float* __restrict__ QKV,    // [T, 1536]
    const float* __restrict__ qkv_b,  // [1536]
    const float* __restrict__ P_proj, // [2*T - 1, 512]
    const float* __restrict__ pos_u,  // [512]
    const float* __restrict__ pos_v,  // [512]
    float* __restrict__ Out,          // [T, 512]
    int T)
{
    int i0 = (int)blockIdx.x * 32;
    int h  = (int)blockIdx.y;
    if (i0 >= T || h >= 8) return;

    int tid = (int)threadIdx.x; // 0..127
    int q_local = tid >> 2;     // 0..31 (which query row in block)
    int sub = tid & 3;          // 0..3  (which 16-dim slice of Dh=64)
    int d_off = sub * 16;
    int h_off = h * 64;
    int gi = i0 + q_local;
    int Lpos = 2 * T - 1;

    // 45.5 KB static SMEM (fits 48 KB default SMEM with 0 opt-in and ~36 regs/thread -> 0 spills!)
    __shared__ float sQu[32][65];
    __shared__ float sQv[32][65];
    __shared__ float sKV[32][65];
    __shared__ float sP[63][65];
    __shared__ float sScore[32][33];

    // Load Q[i0..i0+31] + q_bias + pos_u/v into sQu & sQv
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int d = d_off + k;
        float qval = 0.0f;
        if (gi < T) {
            qval = QKV[(size_t)gi * 1536 + h_off + d] + qkv_b[h_off + d];
        }
        sQu[q_local][d] = qval + pos_u[h_off + d];
        sQv[q_local][d] = qval + pos_v[h_off + d];
    }
    __syncthreads();

    float O[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) O[k] = 0.0f;
    float m_val = -1e30f;
    float l_val = 0.0f;

    for (int j0 = 0; j0 < T; j0 += 32) {
        // 1. Load K[j0..j0+31] into sKV
        {
            int gj = j0 + q_local;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                int d = d_off + k;
                sKV[q_local][d] = (gj < T)
                    ? (QKV[(size_t)gj * 1536 + 512 + h_off + d] + qkv_b[512 + h_off + d])
                    : 0.0f;
            }
        }
        // 2. Load P[p_lo..p_lo+62] into sP (for i in [i0..i0+31], j in [j0..j0+31]: gp = (T-1) - i + j)
        int p_lo = (T - 1) - (i0 + 31) + j0;
        for (int pr = q_local; pr < 63; pr += 32) {
            int gp = p_lo + pr;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                int d = d_off + k;
                sP[pr][d] = (gp >= 0 && gp < Lpos)
                    ? P_proj[(size_t)gp * 512 + h_off + d]
                    : 0.0f;
            }
        }
        __syncthreads();

        // 3. Compute 32 scores for row q_local (4 threads cooperate via 2 XOR shuffles!)
        float tile_max = -1e30f;
        int p_row_base = 31 - q_local;
        #pragma unroll
        for (int jl = 0; jl < 32; ++jl) {
            float dot = 0.0f;
            int pr = p_row_base + jl;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                int d = d_off + k;
                dot = fmaf(sQu[q_local][d], sKV[jl][d], dot);
                dot = fmaf(sQv[q_local][d], sP[pr][d], dot);
            }
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            float sc = (j0 + jl < T) ? (dot * 0.125f) : -1e30f;
            if (sub == 0) sScore[q_local][jl] = sc;
            tile_max = fmaxf(tile_max, sc);
        }
        __syncthreads();

        // 4. Load V[j0..j0+31] into sKV
        {
            int gj = j0 + q_local;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                int d = d_off + k;
                sKV[q_local][d] = (gj < T)
                    ? (QKV[(size_t)gj * 1536 + 1024 + h_off + d] + qkv_b[1024 + h_off + d])
                    : 0.0f;
            }
        }
        __syncthreads();

        // 5. Online softmax rescale + O += P @ V
        float nm = fmaxf(m_val, tile_max);
        float alpha = (m_val <= -1e29f) ? 0.0f : expf(fmaxf(m_val - nm, -80.0f));
        #pragma unroll
        for (int k = 0; k < 16; ++k) O[k] *= alpha;
        float tl = 0.0f;
        #pragma unroll
        for (int jl = 0; jl < 32; ++jl) {
            float w = (j0 + jl < T) ? expf(fmaxf(sScore[q_local][jl] - nm, -80.0f)) : 0.0f;
            tl += w;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                O[k] = fmaf(w, sKV[jl][d_off + k], O[k]);
            }
        }
        l_val = fmaf(l_val, alpha, tl);
        m_val = nm;
        __syncthreads();
    }

    if (gi < T) {
        float inv = 1.0f / fmaxf(l_val, 1e-30f);
        float* dst = Out + (size_t)gi * 512 + h_off + d_off;
        #pragma unroll
        for (int k = 0; k < 16; ++k) dst[k] = O[k] * inv;
    }
}

// =========================================================================
// 3. STAGE 2b (FLOW 1D U-NET ESTIMATOR — FP16 TENSOR CORES + FP32 NORMS)
// =========================================================================

// Sinusoidal time embedding [B, 320] (scale=1000.0, freqs[j] = exp(-log(10000)*j/159.0))
extern "C" __global__ void lk_est_sinusoidal_time_f16(
    float t_val, __half* __restrict__ out, int B)
{
    int j = (int)threadIdx.x; // 0..159
    int b = (int)blockIdx.x;
    if (j >= 160 || b >= B) return;
    float freq = expf((float)j * (-9.210340371976184f / 159.0f));
    // Match PyTorch flow.py:380: freqs.to(t.dtype) * scale * t
    float f16 = __half2float(__float2half_rn(freq));
    float arg = 1000.0f * __half2float(__float2half_rn(t_val)) * f16;
    float s, c;
    lk_sincosf_cw(arg, &s, &c);
    out[(size_t)b * 320 + j]       = __float2half_rn(s);
    out[(size_t)b * 320 + 160 + j] = __float2half_rn(c);
}

extern "C" __global__ void lk_est_sinusoidal_time_f32(
    float t_val, float* __restrict__ out, int B)
{
    int j = (int)threadIdx.x;
    int b = (int)blockIdx.x;
    if (j >= 160 || b >= B) return;
    float freq = expf((float)j * (-9.210340371976184f / 159.0f));
    float arg = 1000.0f * t_val * freq;
    float s, c;
    lk_sincosf_cw(arg, &s, &c);
    out[(size_t)b * 320 + j]       = s;
    out[(size_t)b * 320 + 160 + j] = c;
}

extern "C" __global__ void lk_est_bias_silu_f16(
    __half* __restrict__ x, const float* __restrict__ bias, int M, int N)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int r  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= N || r >= M) return;
    __half* p = x + (size_t)r * N + c4;
    float4 v = tf_load_half4_as_float4(p);
    float4 b = *reinterpret_cast<const float4*>(bias + c4);
    tf_store_float4_as_half4(p, make_float4(
        tf_siluf(v.x + b.x), tf_siluf(v.y + b.y),
        tf_siluf(v.z + b.z), tf_siluf(v.w + b.w)));
}

extern "C" __global__ void lk_est_bias_mish_f16(
    const __half* __restrict__ x, const float* __restrict__ bias,
    __half* __restrict__ y, int M, int N)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int r  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= N || r >= M) return;
    float4 v = tf_load_half4_as_float4(x + (size_t)r * N + c4);
    float4 b = bias ? *reinterpret_cast<const float4*>(bias + c4) : make_float4(0, 0, 0, 0);
    tf_store_float4_as_half4(y + (size_t)r * N + c4, make_float4(
        lk_mishf(v.x + b.x), lk_mishf(v.y + b.y),
        lk_mishf(v.z + b.z), lk_mishf(v.w + b.w)));
}

// Causal convolution of bias + sum over taps of x[t - TAPS + 1 + tap] W[tap]^T with x [texts, length, in] and W [TAPS, out, in],
// both FP16 with `in` a multiple of 32, and sums in FP32. One tap is a matrix product. Grid (out / 64, length / 64, texts).
// A second of speech has only 100 rows, so all texts go in one launch, which still leaves some of the GPU idle. The next 32
// channels of the rows and of the weights of all taps arrive while the products of the last 32 run, and a tile is so small
// that an SM has room for another block that computes while this one waits. The launch gives a block 160 bytes for each row
// and for each column of each tap.
extern __shared__ __align__(16) __half lk_est_shared[];
template <int TAPS, class Write>
__device__ __forceinline__ void lk_est_products(
    const __half* __restrict__ x, const __half* __restrict__ w, const float* __restrict__ bias,
    int length, int in, int out, const Write& write)
{
    constexpr int TILE = 64, WARPS = 2, STRIDE = 40;
    const int t0 = (int)blockIdx.y * TILE, n0 = (int)blockIdx.x * TILE;
    const size_t text = (size_t)blockIdx.z * length;
    const int tid = (int)threadIdx.x;
    if (t0 >= length || n0 >= out) return;
    x += text * in;
#if TF_HAS_MMA_SM75
    constexpr int THREADS = WARPS * WARPS * 32, TM = TILE / 16 / WARPS, TN = TILE / 8 / WARPS;
    constexpr int A = (TILE + TAPS - 1) * STRIDE, B = TAPS * TILE * STRIDE;
    const int lane = tid & 31, warp_m = (tid >> 5) / WARPS, warp_n = (tid >> 5) % WARPS;
    float d[TM][TN][4] = {};
    const auto rows = [&](int k) { return lk_est_shared + (k >> 5 & 1) * A; };
    const auto weights = [&](int k) { return lk_est_shared + 2 * A + (k >> 5 & 1) * B; };
    const auto load = [&](int k) {
        for (int i = tid; i < (TILE + TAPS - 1) * 4; i += THREADS) {
            const int row = i >> 2, at = (i & 3) * 8, t = t0 - (TAPS - 1) + row;
            const bool there = t >= 0 && t < length;
            tf_cp_async_16_zero(rows(k) + row * STRIDE + at, x + (size_t)(there ? t : 0) * in + k + at, there);
        }
        for (int i = tid; i < TAPS * TILE * 4; i += THREADS) {
            const int row = i >> 2, at = (i & 3) * 8, n = n0 + row % TILE;
            const bool there = n < out;
            tf_cp_async_16_zero(weights(k) + row * STRIDE + at, w + ((size_t)(row / TILE) * out + (there ? n : 0)) * in + k + at, there);
        }
        tf_cp_async_commit();
    };
    load(0);
    for (int k = 0; k < in; k += 32) {
        if (k + 32 < in) {
            load(k + 32);
            tf_cp_async_wait_group<1>();
        } else tf_cp_async_wait_all();
        __syncthreads();
        const __half *a = rows(k), *b = weights(k);
        for (int tap = 0; tap < TAPS; ++tap) {
            #pragma unroll
            for (int half = 0; half < 32; half += 16) {
                unsigned av[TM][4];
                #pragma unroll
                for (int m = 0; m < TM; ++m)
                    tf_ldmatrix_x4(av[m][0], av[m][1], av[m][2], av[m][3],
                                   a + (tap + (warp_m * TM + m) * 16 + (lane & 15)) * STRIDE + half + (lane >> 4) * 8);
                #pragma unroll
                for (int n = 0; n < TN; n += 2) {
                    unsigned bv[4];
                    tf_ldmatrix_x4(bv[0], bv[1], bv[2], bv[3],
                                   b + (tap * TILE + (warp_n * TN + n + (lane >> 4)) * 8 + (lane & 7)) * STRIDE + half + ((lane >> 3) & 1) * 8);
                    #pragma unroll
                    for (int m = 0; m < TM; ++m)
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            float* c = d[m][n + j];
                            tf_mma_m16n8k16_f16_f32_compat(c[0], c[1], c[2], c[3], av[m][0], av[m][1], av[m][2], av[m][3],
                                                           bv[2 * j], bv[2 * j + 1], c[0], c[1], c[2], c[3]);
                        }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int n = 0; n < TN; ++n) {
        const int col = n0 + (warp_n * TN + n) * 8 + (lane & 3) * 2;
        if (col >= out) continue;
        const float2 add = bias ? *reinterpret_cast<const float2*>(bias + col) : make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int m = 0; m < 2 * TM; ++m) {
            const int t = t0 + warp_m * TM * 16 + m * 8 + (lane >> 2);
            if (t < length) write((text + t) * out + col, d[m >> 1][n][(m & 1) * 2] + add.x, d[m >> 1][n][(m & 1) * 2 + 1] + add.y);
        }
    }
#else
    for (int i = tid; i < TILE * TILE / 2; i += (int)blockDim.x) {
        const int t = t0 + i / (TILE / 2), col = n0 + i % (TILE / 2) * 2;
        if (t >= length || col >= out) continue;
        float sum[2] = {bias ? bias[col] : 0.0f, bias ? bias[col + 1] : 0.0f};
        for (int tap = max(0, TAPS - 1 - t); tap < TAPS; ++tap)
            for (int k = 0; k < in; ++k)
                for (int j = 0; j < 2; ++j)
                    sum[j] += __half2float(x[(size_t)(t - (TAPS - 1) + tap) * in + k]) * __half2float(w[((size_t)tap * out + col + j) * in + k]);
        write((text + t) * out + col, sum[0], sum[1]);
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128) lk_est_conv3_f16(
    const __half* __restrict__ x, const __half* __restrict__ w, const float* __restrict__ bias, float* __restrict__ y,
    int length, int in, int out)
{
    lk_est_products<3>(x, w, bias, length, in, out,
        [&](size_t at, float u, float v) { *reinterpret_cast<float2*>(y + at) = make_float2(u, v); });
}

// The first product of a feed-forward layer with its bias and exact GELU.
extern "C" __global__ void __launch_bounds__(128) lk_est_ff1_gelu_f16(
    const __half* __restrict__ x, const __half* __restrict__ w, const float* __restrict__ bias, __half* __restrict__ y,
    int length, int in, int out)
{
    lk_est_products<1>(x, w, bias, length, in, out,
        [&](size_t at, float u, float v) { *reinterpret_cast<__half2*>(y + at) = __floats2half2_rn(tf_geluf(u), tf_geluf(v)); });
}

// Queries, keys and values.
extern "C" __global__ void __launch_bounds__(128) lk_est_qkv_f16(
    const __half* __restrict__ x, const __half* __restrict__ w, __half* __restrict__ y, int length, int in, int out)
{
    lk_est_products<1>(x, w, nullptr, length, in, out,
        [&](size_t at, float u, float v) { *reinterpret_cast<__half2*>(y + at) = __floats2half2_rn(u, v); });
}

// Assemble estimator input [B, T, 320] FP16 from x[80, T], mu[T, 80], spks[80], cond[80, T]
// When B == 2 (CFG): batch 0 = [x, mu, spks, cond], batch 1 = [x, 0, 0, 0]!
extern "C" __global__ void lk_est_concat_in_f16(
    const float* __restrict__ x_ct,    // [80, T]
    const float* __restrict__ mu_tc,   // [T, 80]
    const float* __restrict__ spks,    // [80]
    const float* __restrict__ cond_ct, // [80, T]
    __half* __restrict__ out,          // [B, T, 320]
    int B, int T)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int b = (int)blockIdx.z;
    if (c >= 320 || t >= T || b >= B) return;
    float v = 0.0f;
    if (c < 80) {
        v = x_ct[(size_t)c * T + t];
    } else if (b == 0) {
        if (c < 160)      v = mu_tc[(size_t)t * 80 + (c - 80)];
        else if (c < 240) v = spks[c - 160];
        else              v = cond_ct[(size_t)(c - 240) * T + t];
    }
    out[((size_t)b * T + t) * 320 + c] = __float2half_rn(v);
}

// Fused CausalBlock LN(256, eps=1e-5) + Mish + optional time_proj add + optional residual add!
// Grid: (B * T, 1, 1), Block: (64, 1, 1) -> 1 float4/thread, 2 warps, 0 B spills!
extern "C" __global__ void __launch_bounds__(64) lk_est_ln256_mish_add_f16(
    const float* __restrict__ conv_f32,  // [B * T, 256] (from tf_conv1d_mma_f16)
    const float* __restrict__ ln_w,      // [256]
    const float* __restrict__ ln_b,      // [256]
    const __half* __restrict__ t_proj,   // optional [B, 256] (already has t_b added!)
    const float* __restrict__ res_f32,   // optional [B * T, 256] (from res_conv)
    __half* __restrict__ out_f16,        // optional [B * T, 256]
    float* __restrict__ out_f32,         // optional [B * T, 256]
    int T, int B)
{
    int row = (int)blockIdx.x;
    if (row >= B * T) return;
    int tid = (int)threadIdx.x; // 0..63
    int wid = tid >> 5;
    int lane = tid & 31;

    float4 v = reinterpret_cast<const float4*>(conv_f32 + (size_t)row * 256)[tid];
    float s1 = v.x + v.y + v.z + v.w;
    float s2 = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    __shared__ float sm1[2], sm2[2];
    s1 = tf_warp_sum(s1);
    s2 = tf_warp_sum(s2);
    if (lane == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    __syncthreads();
    float mean = (sm1[0] + sm1[1]) * (1.0f / 256.0f);
    float var  = fmaxf((sm2[0] + sm2[1]) * (1.0f / 256.0f) - mean * mean, 0.0f);
    float inv  = rsqrtf(var + 1e-5f);

    float4 ww = reinterpret_cast<const float4*>(ln_w)[tid];
    float4 bb = reinterpret_cast<const float4*>(ln_b)[tid];
    float4 m = make_float4(
        lk_mishf(fmaf((v.x - mean) * inv, ww.x, bb.x)),
        lk_mishf(fmaf((v.y - mean) * inv, ww.y, bb.y)),
        lk_mishf(fmaf((v.z - mean) * inv, ww.z, bb.z)),
        lk_mishf(fmaf((v.w - mean) * inv, ww.w, bb.w)));
    if (t_proj) {
        int b = row / T;
        float4 tp = tf_load_half4_as_float4(t_proj + (size_t)b * 256 + tid * 4);
        m.x += tp.x; m.y += tp.y; m.z += tp.z; m.w += tp.w;
    }
    if (res_f32) {
        float4 rv = reinterpret_cast<const float4*>(res_f32 + (size_t)row * 256)[tid];
        m.x += rv.x; m.y += rv.y; m.z += rv.z; m.w += rv.w;
    }
    if (out_f32) reinterpret_cast<float4*>(out_f32 + (size_t)row * 256)[tid] = m;
    if (out_f16) tf_store_float4_as_half4(out_f16 + (size_t)row * 256 + tid * 4, m);
}

// The end of a CausalBlock pair and the first norm of the next TransformerBlock, both of one row:
//   h = Mish(LN(conv)) + res + res_b,  act = LN'(h). Grid B * T, block 64.
extern "C" __global__ void __launch_bounds__(64) lk_est_ln256_mish_res_ln_f16(
    const float4* __restrict__ conv, const float4* __restrict__ ln_w, const float4* __restrict__ ln_b,
    const float4* __restrict__ res, const float4* __restrict__ res_b,
    const float4* __restrict__ next_w, const float4* __restrict__ next_b,
    float4* __restrict__ h, __half* __restrict__ act)
{
    const int tid = (int)threadIdx.x;
    const size_t at = (size_t)blockIdx.x * 64 + tid;
    __shared__ float sums[4];
    float mean, inv;
    const auto moments = [&](const float4& v, bool again) {
        const float s1 = tf_warp_sum(v.x + v.y + v.z + v.w);
        const float s2 = tf_warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        if ((tid & 31) == 0) { sums[(tid >> 5) * 2] = s1; sums[(tid >> 5) * 2 + 1] = s2; }
        __syncthreads();
        mean = (sums[0] + sums[2]) * (1.0f / 256.0f);
        inv = rsqrtf(fmaxf((sums[1] + sums[3]) * (1.0f / 256.0f) - mean * mean, 0.0f) + 1e-5f);
        if (again) __syncthreads();  // the sums are written once more
    };
    float4 v = conv[at];
    moments(v, true);
    const float4 w = ln_w[tid], b = ln_b[tid], r = res[at], rb = res_b[tid];
    v = make_float4(
        lk_mishf(fmaf((v.x - mean) * inv, w.x, b.x)) + (r.x + rb.x),
        lk_mishf(fmaf((v.y - mean) * inv, w.y, b.y)) + (r.y + rb.y),
        lk_mishf(fmaf((v.z - mean) * inv, w.z, b.z)) + (r.z + rb.z),
        lk_mishf(fmaf((v.w - mean) * inv, w.w, b.w)) + (r.w + rb.w));
    h[at] = v;
    moments(v, false);
    const float4 nw = next_w[tid], nb = next_b[tid];
    tf_store_float4_as_half4(act + at * 4, make_float4(
        fmaf((v.x - mean) * inv, nw.x, nb.x), fmaf((v.y - mean) * inv, nw.y, nb.y),
        fmaf((v.z - mean) * inv, nw.z, nb.z), fmaf((v.w - mean) * inv, nw.w, nb.w)));
}

// Fused residual + bias + next LN(256) in 1 pass (cuts DRAM traffic in half across 56 TransformerBlocks!)
extern "C" __global__ void __launch_bounds__(64) lk_est_res_bias_ln256_f16(
    float* __restrict__ x_res,        // [M, 256] updated in-place!
    const __half* __restrict__ proj,  // [M, 256]
    const float* __restrict__ p_bias, // [256]
    const float* __restrict__ ln_w,   // optional [256] (if null, just write x_res -> y_f16!)
    const float* __restrict__ ln_b,   // optional [256]
    __half* __restrict__ y_f16,       // optional [M, 256]
    int M)
{
    int row = (int)blockIdx.x;
    if (row >= M) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    float4* xr4 = reinterpret_cast<float4*>(x_res + (size_t)row * 256);
    float4 r = xr4[tid];
    float4 p = tf_load_half4_as_float4(proj + (size_t)row * 256 + tid * 4);
    float4 pb = reinterpret_cast<const float4*>(p_bias)[tid];
    float4 v = make_float4(r.x + p.x + pb.x, r.y + p.y + pb.y, r.z + p.z + pb.z, r.w + p.w + pb.w);
    xr4[tid] = v;

    if (!y_f16) return;
    if (!ln_w) {
        tf_store_float4_as_half4(y_f16 + (size_t)row * 256 + tid * 4, v);
        return;
    }
    float s1 = tf_warp_sum(v.x + v.y + v.z + v.w);
    float s2 = tf_warp_sum(v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w);
    __shared__ float sm1[2], sm2[2];
    if (lane == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    __syncthreads();
    float mean = (sm1[0] + sm1[1]) * (1.0f / 256.0f);
    float inv  = rsqrtf(fmaxf((sm2[0] + sm2[1]) * (1.0f / 256.0f) - mean * mean, 0.0f) + 1e-5f);
    float4 ww = reinterpret_cast<const float4*>(ln_w)[tid];
    float4 bb = reinterpret_cast<const float4*>(ln_b)[tid];
    tf_store_float4_as_half4(y_f16 + (size_t)row * 256 + tid * 4, make_float4(
        fmaf((v.x - mean) * inv, ww.x, bb.x), fmaf((v.y - mean) * inv, ww.y, bb.y),
        fmaf((v.z - mean) * inv, ww.z, bb.z), fmaf((v.w - mean) * inv, ww.w, bb.w)));
}

// Concat [h[B, T, 256], skip[B, T, 256]] -> [B, T, 512] FP16
extern "C" __global__ void lk_est_concat_skip_f16(
    const float* __restrict__ h_f32,
    const float* __restrict__ skip_f32,
    __half* __restrict__ out_f16,
    int M)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int r  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= 256 || r >= M) return;
    float4 hv = *reinterpret_cast<const float4*>(h_f32 + (size_t)r * 256 + c4);
    float4 sv = *reinterpret_cast<const float4*>(skip_f32 + (size_t)r * 256 + c4);
    tf_store_float4_as_half4(out_f16 + (size_t)r * 512 + c4, hv);
    tf_store_float4_as_half4(out_f16 + (size_t)r * 512 + 256 + c4, sv);
}

// Register-resident MMA FlashAttention-2 for Estimator (H=8, Dh=64, inner=512, bias=False!)
// Grid: (ceil(T / 64), 8, B), Block: (128, 1, 1) -> 9.2 KB SMEM, 0 T*T DRAM, 0 B spills!
extern "C" __global__ void __launch_bounds__(128, 4) lk_est_flash_attn2_hd64(
    const __half* __restrict__ QKV, // [B, T, 1536]
    __half* __restrict__ Out,       // [B, T, 512]
    int B, int T)
{
    int b  = (int)blockIdx.z;
    int h  = (int)blockIdx.y;
    int q0 = (int)blockIdx.x * 64;
    if (b >= B || h >= 8 || q0 >= T) return;

    int tid   = (int)threadIdx.x;
    int warp  = tid >> 5;
    int lane  = tid & 31;
    int h_off = h * 64;
    size_t b_qkv_base = (size_t)b * (size_t)T * 1536ULL;
    size_t b_out_base = (size_t)b * (size_t)T * 512ULL;

#if TF_HAS_MMA_SM75
    int grp   = lane >> 2;
    int t_grp = lane & 3;
    constexpr float Q_SCALE = 0.125f * 1.4426950408889634f; // (1/sqrt(64)) * log2(e)

    int gq0 = q0 + warp * 16 + grp;
    int gq1 = gq0 + 8;
    uint32_t q_reg[4][4];
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        int c_lo = kk * 16 + t_grp * 2;
        int c_hi = c_lo + 8;
        if (gq0 < T) {
            size_t ro = b_qkv_base + (size_t)gq0 * 1536 + h_off;
            float2 q0_lo = __half22float2(*reinterpret_cast<const __half2*>(QKV + ro + c_lo));
            float2 q0_hi = __half22float2(*reinterpret_cast<const __half2*>(QKV + ro + c_hi));
            q_reg[kk][0] = tf_pack_f32x2_to_f16x2(q0_lo.x * Q_SCALE, q0_lo.y * Q_SCALE);
            q_reg[kk][2] = tf_pack_f32x2_to_f16x2(q0_hi.x * Q_SCALE, q0_hi.y * Q_SCALE);
        } else {
            q_reg[kk][0] = 0u; q_reg[kk][2] = 0u;
        }
        if (gq1 < T) {
            size_t ro = b_qkv_base + (size_t)gq1 * 1536 + h_off;
            float2 q1_lo = __half22float2(*reinterpret_cast<const __half2*>(QKV + ro + c_lo));
            float2 q1_hi = __half22float2(*reinterpret_cast<const __half2*>(QKV + ro + c_hi));
            q_reg[kk][1] = tf_pack_f32x2_to_f16x2(q1_lo.x * Q_SCALE, q1_lo.y * Q_SCALE);
            q_reg[kk][3] = tf_pack_f32x2_to_f16x2(q1_hi.x * Q_SCALE, q1_hi.y * Q_SCALE);
        } else {
            q_reg[kk][1] = 0u; q_reg[kk][3] = 0u;
        }
    }

    int my_c4 = (tid & 15) << 2;
    int my_r0 = tid >> 4;
    constexpr int K_STRIDE = 72;
    __shared__ __align__(16) __half sK[32 * K_STRIDE];
    __shared__ __align__(16) __half sV[32 * K_STRIDE];

    float o_acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;
    int k_full_end = T & ~31;

    for (int k0 = 0; k0 < k_full_end; k0 += 32) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int r = my_r0 + step * 8;
            size_t ro = b_qkv_base + (size_t)(k0 + r) * 1536 + h_off + my_c4;
            *reinterpret_cast<uint2*>(sK + r * K_STRIDE + my_c4) = tf_ld_cs_u2(QKV + ro + 512);
            *reinterpret_cast<uint2*>(sV + r * K_STRIDE + my_c4) = tf_ld_cs_u2(QKV + ro + 1024);
        }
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
                tf_ldmatrix_x2(b0, b1, sK + (nt * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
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
            p_reg[nt >> 1][(nt & 1) * 2 + 0] = tf_pack_f32x2_to_f16x2(p0, p1);
            p_reg[nt >> 1][(nt & 1) * 2 + 1] = tf_pack_f32x2_to_f16x2(p2, p3);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int row_ld = kk * 16 + v_ld_row;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t vb0, vb1;
                tf_ldmatrix_x2_trans(vb0, vb1, sV + row_ld * K_STRIDE + j * 8);
                tf_mma_m16n8k16_f16_f32_compat(
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
            }
        }
        __syncthreads();
    }

    if (k_full_end < T) {
        int k0 = k_full_end;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int r = my_r0 + step * 8;
            int gk = k0 + r;
            uint2 ku = make_uint2(0u, 0u), vu = make_uint2(0u, 0u);
            if (gk < T) {
                size_t ro = b_qkv_base + (size_t)gk * 1536 + h_off + my_c4;
                ku = tf_ld_cs_u2(QKV + ro + 512);
                vu = tf_ld_cs_u2(QKV + ro + 1024);
            }
            *reinterpret_cast<uint2*>(sK + r * K_STRIDE + my_c4) = ku;
            *reinterpret_cast<uint2*>(sV + r * K_STRIDE + my_c4) = vu;
        }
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
                tf_ldmatrix_x2(b0, b1, sK + (nt * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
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
            int c0 = k0 + nt * 8 + t_grp * 2;
            int c1 = c0 + 1;
            if (c0 >= T) { s_acc[nt][0] = -INFINITY; s_acc[nt][2] = -INFINITY; }
            if (c1 >= T) { s_acc[nt][1] = -INFINITY; s_acc[nt][3] = -INFINITY; }
            mb0 = fmaxf(mb0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            mb1 = fmaxf(mb1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        if (k_full_end == 0) {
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
            int c0 = k0 + nt * 8 + t_grp * 2;
            int c1 = c0 + 1;
            float p0 = (c0 < T) ? tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f)) : 0.0f;
            float p1 = (c1 < T) ? tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f)) : 0.0f;
            float p2 = (c0 < T) ? tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f)) : 0.0f;
            float p3 = (c1 < T) ? tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f)) : 0.0f;
            lb0 += p0 + p1; lb1 += p2 + p3;
            p_reg[nt >> 1][(nt & 1) * 2 + 0] = tf_pack_f32x2_to_f16x2(p0, p1);
            p_reg[nt >> 1][(nt & 1) * 2 + 1] = tf_pack_f32x2_to_f16x2(p2, p3);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int row_ld = kk * 16 + v_ld_row;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t vb0, vb1;
                tf_ldmatrix_x2_trans(vb0, vb1, sV + row_ld * K_STRIDE + j * 8);
                tf_mma_m16n8k16_f16_f32_compat(
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
            }
        }
    }

    float inv0 = 1.0f / fmaxf(l0, 1e-30f);
    float inv1 = 1.0f / fmaxf(l1, 1e-30f);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c = h_off + j * 8 + t_grp * 2;
        if (gq0 < T) {
            *reinterpret_cast<__half2*>(Out + b_out_base + (size_t)gq0 * 512 + c) =
                __floats2half2_rn(o_acc[j][0] * inv0, o_acc[j][1] * inv0);
        }
        if (gq1 < T) {
            *reinterpret_cast<__half2*>(Out + b_out_base + (size_t)gq1 * 512 + c) =
                __floats2half2_rn(o_acc[j][2] * inv1, o_acc[j][3] * inv1);
        }
    }
#else
    // Without tensor cores
    for (int qi = 0; qi < 16; ++qi) {
        int r = q0 + warp * 16 + qi;
        if (r >= T) continue;
        const __half* qp = QKV + b_qkv_base + (size_t)r * 1536 + h_off;
        float q_a = __half2float(qp[lane]);
        float q_b = __half2float(qp[lane + 32]);
        float m = -1e30f, l = 0.0f, o_a = 0.0f, o_b = 0.0f;
        for (int kt = 0; kt < T; ++kt) {
            const __half* kp = QKV + b_qkv_base + (size_t)kt * 1536 + 512 + h_off;
            float sc = tf_warp_sum(fmaf(q_a, __half2float(kp[lane]), q_b * __half2float(kp[lane + 32]))) * 0.125f;
            float nm = fmaxf(m, sc);
            float al = (m <= -1e29f) ? 0.0f : expf(fmaxf(m - nm, -80.0f));
            float w  = expf(fmaxf(sc - nm, -80.0f));
            l = fmaf(l, al, w);
            const __half* vp = QKV + b_qkv_base + (size_t)kt * 1536 + 1024 + h_off;
            o_a = fmaf(o_a, al, w * __half2float(vp[lane]));
            o_b = fmaf(o_b, al, w * __half2float(vp[lane + 32]));
            m = nm;
        }
        float inv = 1.0f / fmaxf(l, 1e-30f);
        __half* op = Out + b_out_base + (size_t)r * 512 + h_off;
        op[lane]      = __float2half_rn(o_a * inv);
        op[lane + 32] = __float2half_rn(o_b * inv);
    }
#endif
}

// Optional FP32 estimator helpers (used when .tfw packed with estimator_fp32=1)
extern "C" __global__ void lk_est_concat_in_f32(
    const float* __restrict__ x_ct,
    const float* __restrict__ mu_tc,
    const float* __restrict__ spks,
    const float* __restrict__ cond_ct,
    float* __restrict__ out,
    int B, int T)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int b = (int)blockIdx.z;
    if (c >= 320 || t >= T || b >= B) return;
    float v = 0.0f;
    if (c < 80) {
        v = x_ct[(size_t)c * T + t];
    } else if (b == 0) {
        if (c < 160)      v = mu_tc[(size_t)t * 80 + (c - 80)];
        else if (c < 240) v = spks[c - 160];
        else              v = cond_ct[(size_t)(c - 240) * T + t];
    }
    out[((size_t)b * T + t) * 320 + c] = v;
}

extern "C" __global__ void lk_est_bias_mish_f32(
    const float* __restrict__ x, const float* __restrict__ bias,
    float* __restrict__ y, int M, int N)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int r  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= N || r >= M) return;
    float4 v = *reinterpret_cast<const float4*>(x + (size_t)r * N + c4);
    float4 b = bias ? *reinterpret_cast<const float4*>(bias + c4) : make_float4(0, 0, 0, 0);
    *reinterpret_cast<float4*>(y + (size_t)r * N + c4) = make_float4(
        lk_mishf(v.x + b.x), lk_mishf(v.y + b.y),
        lk_mishf(v.z + b.z), lk_mishf(v.w + b.w));
}

extern "C" __global__ void __launch_bounds__(64) lk_est_ln256_mish_add_f32(
    const float* __restrict__ conv_f32,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    const float* __restrict__ t_proj,
    const float* __restrict__ res_f32,
    float* __restrict__ out_f32,
    int T, int B)
{
    int row = (int)blockIdx.x;
    if (row >= B * T) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    float4 v = reinterpret_cast<const float4*>(conv_f32 + (size_t)row * 256)[tid];
    float s1 = tf_warp_sum(v.x + v.y + v.z + v.w);
    float s2 = tf_warp_sum(v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w);
    __shared__ float sm1[2], sm2[2];
    if (lane == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    __syncthreads();
    float mean = (sm1[0] + sm1[1]) * (1.0f / 256.0f);
    float inv  = rsqrtf(fmaxf((sm2[0] + sm2[1]) * (1.0f / 256.0f) - mean * mean, 0.0f) + 1e-5f);
    float4 ww = reinterpret_cast<const float4*>(ln_w)[tid];
    float4 bb = reinterpret_cast<const float4*>(ln_b)[tid];
    float4 m = make_float4(
        lk_mishf(fmaf((v.x - mean) * inv, ww.x, bb.x)),
        lk_mishf(fmaf((v.y - mean) * inv, ww.y, bb.y)),
        lk_mishf(fmaf((v.z - mean) * inv, ww.z, bb.z)),
        lk_mishf(fmaf((v.w - mean) * inv, ww.w, bb.w)));
    if (t_proj) {
        int b = row / T;
        float4 tp = reinterpret_cast<const float4*>(t_proj + (size_t)b * 256)[tid];
        m.x += tp.x; m.y += tp.y; m.z += tp.z; m.w += tp.w;
    }
    if (res_f32) {
        float4 rv = reinterpret_cast<const float4*>(res_f32 + (size_t)row * 256)[tid];
        m.x += rv.x; m.y += rv.y; m.z += rv.z; m.w += rv.w;
    }
    reinterpret_cast<float4*>(out_f32 + (size_t)row * 256)[tid] = m;
}

extern "C" __global__ void __launch_bounds__(64) lk_est_ln256_f32(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ y, int M)
{
    int row = (int)blockIdx.x;
    if (row >= M) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    float4 v = reinterpret_cast<const float4*>(x + (size_t)row * 256)[tid];
    float s1 = tf_warp_sum(v.x + v.y + v.z + v.w);
    float s2 = tf_warp_sum(v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w);
    __shared__ float sm1[2], sm2[2];
    if (lane == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    __syncthreads();
    float mean = (sm1[0] + sm1[1]) * (1.0f / 256.0f);
    float inv  = rsqrtf(fmaxf((sm2[0] + sm2[1]) * (1.0f / 256.0f) - mean * mean, 0.0f) + 1e-5f);
    float4 ww = reinterpret_cast<const float4*>(w)[tid];
    float4 bb = reinterpret_cast<const float4*>(b)[tid];
    reinterpret_cast<float4*>(y + (size_t)row * 256)[tid] = make_float4(
        fmaf((v.x - mean) * inv, ww.x, bb.x), fmaf((v.y - mean) * inv, ww.y, bb.y),
        fmaf((v.z - mean) * inv, ww.z, bb.z), fmaf((v.w - mean) * inv, ww.w, bb.w));
}

extern "C" __global__ void lk_est_bias_gelu_exact_f32(
    float* __restrict__ y, const float* __restrict__ bias, int M, int N)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int r  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= N || r >= M) return;
    float4* yp = reinterpret_cast<float4*>(y + (size_t)r * N + c4);
    float4 v = *yp;
    float4 b = *reinterpret_cast<const float4*>(bias + c4);
    *yp = make_float4(
        tf_geluf(v.x + b.x), tf_geluf(v.y + b.y),
        tf_geluf(v.z + b.z), tf_geluf(v.w + b.w));
}

extern "C" __global__ void lk_est_concat_skip_f32(
    const float* __restrict__ h_f32, const float* __restrict__ skip_f32,
    float* __restrict__ out_f32, int M)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int r  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= 256 || r >= M) return;
    *reinterpret_cast<float4*>(out_f32 + (size_t)r * 512 + c4) =
        *reinterpret_cast<const float4*>(h_f32 + (size_t)r * 256 + c4);
    *reinterpret_cast<float4*>(out_f32 + (size_t)r * 512 + 256 + c4) =
        *reinterpret_cast<const float4*>(skip_f32 + (size_t)r * 256 + c4);
}

extern "C" __global__ void __launch_bounds__(32) lk_est_attn_f32(
    const float* __restrict__ QKV, float* __restrict__ Out, int B, int T)
{
    int qt = (int)blockIdx.x;
    int h  = (int)blockIdx.y;
    int b  = (int)blockIdx.z;
    if (qt >= T || h >= 8 || b >= B) return;
    int lane = (int)threadIdx.x;
    int h_off = h * 64;
    size_t b_qkv = (size_t)b * (size_t)T * 1536ULL;
    const float* qp = QKV + b_qkv + (size_t)qt * 1536 + h_off;
    float q0 = qp[lane], q1 = qp[lane + 32];
    float m = -1e30f, l = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (int kt = 0; kt < T; ++kt) {
        const float* kp = QKV + b_qkv + (size_t)kt * 1536 + 512 + h_off;
        float sc = tf_warp_sum(fmaf(q0, kp[lane], q1 * kp[lane + 32])) * 0.125f;
        float nm = fmaxf(m, sc);
        float al = (m <= -1e29f) ? 0.0f : expf(fmaxf(m - nm, -80.0f));
        float w  = expf(fmaxf(sc - nm, -80.0f));
        l = fmaf(l, al, w);
        const float* vp = QKV + b_qkv + (size_t)kt * 1536 + 1024 + h_off;
        a0 = fmaf(a0, al, w * vp[lane]);
        a1 = fmaf(a1, al, w * vp[lane + 32]);
        m = nm;
    }
    float inv = 1.0f / fmaxf(l, 1e-30f);
    float* op = Out + ((size_t)b * T + qt) * 512 + h_off;
    op[lane] = a0 * inv;
    op[lane + 32] = a1 * inv;
}

// Euler step update: x_ct[80, T] += dt * (v_tc[0, t, c] + b[c]) (with optional CFG B=2!)
extern "C" __global__ void lk_est_euler_update_f32(
    float* __restrict__ x_ct,          // [80, T]
    const float* __restrict__ v_tc,    // [B, T, 80] (from final_proj GEMM -> FP32)
    const float* __restrict__ bias,    // [80]
    int T, int B, float dt, float cfg_rate)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= 80 || t >= T) return;
    float b = bias[c];
    float vc = v_tc[(size_t)t * 80 + c] + b;
    float vel = vc;
    if (B == 2) {
        float vu = v_tc[(size_t)(T + t) * 80 + c] + b;
        vel = (1.0f + cfg_rate) * vc - cfg_rate * vu;
    }
    x_ct[(size_t)c * T + t] += dt * vel;
}

// Extract sliced mel [80, n_out] from x_ct [80, T_mel] at offset prompt_frames
extern "C" __global__ void lk_flow_slice_mel_f32(
    const float* __restrict__ x_ct,
    float* __restrict__ mel_out,
    int T_mel, int prompt_frames, int n_out)
{
    int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int c = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (t >= n_out || c >= 80) return;
    mel_out[(size_t)c * n_out + t] = x_ct[(size_t)c * T_mel + (prompt_frames + t)];
}

// =========================================================================
// 4. STAGE 3 (HiFT VOCODER — 100% STRICT IEEE FP32!)
// =========================================================================

// Transpose + zero-pad mel [80, n_in] -> [T_pad, 80] FP32
extern "C" __global__ void lk_voc_pad_mel_f32(
    const float* __restrict__ mel_ct,
    float* __restrict__ out_tc,
    int n_in, int T_pad)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= 80 || t >= T_pad) return;
    out_tc[(size_t)t * 80 + c] = (t < n_in) ? mel_ct[(size_t)c * n_in + t] : 0.0f;
}

// Zero-im2col Tiled FP32 Dilated Conv1d with Fused On-the-Fly Snake/LeakyReLU Input & Residual/MRF Epilogue!
// Layout: X[T, C_in] FP32, W[K_sz, C_out, C_in] FP32, bias[C_out] FP32.
// Requires C_in % 16 == 0, C_out % 16 == 0.
// Grid: (ceil(C_out / 64), ceil(T / 64), 1), Block: (16, 16, 1) = 256 threads (4x4 outputs/thread, 0 spills!)
// Dynamic SMEM: (span * 17 + 64 * 17) * sizeof(float), where span = 64 + (K_sz - 1) * dilation.
// in_act:  0=identity, 1=Snake(alpha), 2=LeakyReLU(act_param)
// out_epi: 0=store, 1=ELU, 2=residual_add(out+=y), 3=res+MRF_acc(r=skip+y; out=r; acc+=r*epi_scale), 4=store_add_skip(out=skip+y)
extern "C" __global__ void __launch_bounds__(256) lk_voc_conv1d_f32_tile(
    const float* __restrict__ X,
    const float* __restrict__ alpha, // optional [C_in] when in_act == 1
    const float* __restrict__ W,     // [K_sz, C_out, C_in]
    const float* __restrict__ bias,  // [C_out]
    float* __restrict__ out,         // [T, C_out]
    const float* __restrict__ skip,  // optional [T, C_out]
    float* __restrict__ mrf_acc,     // optional [T, C_out]
    int T, int C_in, int C_out,
    int K_sz, int dilation, int pad,
    int in_act, float act_param,
    int out_epi, float epi_scale)
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 16;
    constexpr int SA_STRIDE = 17;
    constexpr int SB_STRIDE = 17;

    extern __shared__ float smem[];
    int span = BM + (K_sz - 1) * dilation;
    float* sA = smem;                   // [span, 17]
    float* sB = smem + span * SA_STRIDE;// [BN, 17]

    int n0 = (int)blockIdx.x * BN;
    int t0 = (int)blockIdx.y * BM;
    if (n0 >= C_out || t0 >= T) return;

    int tx = (int)threadIdx.x; // 0..15 (cols: 4 cols/thread -> 64)
    int ty = (int)threadIdx.y; // 0..15 (rows: 4 rows/thread -> 64)

    float acc[4][4];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (int in = 0; in < 4; ++in) acc[im][in] = 0.0f;
    }

    int t_base = t0 - pad;
    size_t w_tap_stride = (size_t)C_out * (size_t)C_in;

    for (int c0 = 0; c0 < C_in; c0 += BK) {
        // Load sA[span, 16] with fused on-the-fly Snake / LeakyReLU!
        float a_loc = (in_act == 1) ? alpha[c0 + tx] : 0.0f;
        float inv_a = (in_act == 1) ? (1.0f / (a_loc + 1e-9f)) : 0.0f;
        for (int r = ty; r < span; r += 16) {
            int gt = t_base + r;
            float v = 0.0f;
            if (gt >= 0 && gt < T) {
                v = X[(size_t)gt * C_in + c0 + tx];
                if (in_act == 1) {
                    float s = lk_sinf_cw(v * a_loc);
                    v = fmaf(s * s, inv_a, v);
                } else if (in_act == 2) {
                    v = (v >= 0.0f) ? v : (v * act_param);
                }
            }
            sA[r * SA_STRIDE + tx] = v;
        }
        __syncthreads();

        for (int ki = 0; ki < K_sz; ++ki) {
            // Load sB[64, 16] for tap ki (4 rows per ty)
            const float* Wk = W + (size_t)ki * w_tap_stride;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int nr = ty + r * 16;
                int gn = n0 + nr;
                sB[nr * SB_STRIDE + tx] = (gn < C_out) ? Wk[(size_t)gn * C_in + c0 + tx] : 0.0f;
            }
            __syncthreads();

            int a_off = ki * dilation;
            #pragma unroll
            for (int kk = 0; kk < BK; ++kk) {
                float a0 = sA[(a_off + ty * 4 + 0) * SA_STRIDE + kk];
                float a1 = sA[(a_off + ty * 4 + 1) * SA_STRIDE + kk];
                float a2 = sA[(a_off + ty * 4 + 2) * SA_STRIDE + kk];
                float a3 = sA[(a_off + ty * 4 + 3) * SA_STRIDE + kk];
                float b0 = sB[(tx * 4 + 0) * SB_STRIDE + kk];
                float b1 = sB[(tx * 4 + 1) * SB_STRIDE + kk];
                float b2 = sB[(tx * 4 + 2) * SB_STRIDE + kk];
                float b3 = sB[(tx * 4 + 3) * SB_STRIDE + kk];

                acc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a0, b1, acc[0][1]);
                acc[0][2] = fmaf(a0, b2, acc[0][2]); acc[0][3] = fmaf(a0, b3, acc[0][3]);
                acc[1][0] = fmaf(a1, b0, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]);
                acc[1][2] = fmaf(a1, b2, acc[1][2]); acc[1][3] = fmaf(a1, b3, acc[1][3]);
                acc[2][0] = fmaf(a2, b0, acc[2][0]); acc[2][1] = fmaf(a2, b1, acc[2][1]);
                acc[2][2] = fmaf(a2, b2, acc[2][2]); acc[2][3] = fmaf(a2, b3, acc[2][3]);
                acc[3][0] = fmaf(a3, b0, acc[3][0]); acc[3][1] = fmaf(a3, b1, acc[3][1]);
                acc[3][2] = fmaf(a3, b2, acc[3][2]); acc[3][3] = fmaf(a3, b3, acc[3][3]);
            }
            __syncthreads();
        }
    }

    float bv[4];
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        int gn = n0 + tx * 4 + in;
        bv[in] = (gn < C_out) ? bias[gn] : 0.0f;
    }

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        int gt = t0 + ty * 4 + im;
        if (gt >= T) continue;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int gn = n0 + tx * 4 + in;
            if (gn >= C_out) continue;
            size_t oi = (size_t)gt * C_out + gn;
            float y = acc[im][in] + bv[in];
            if (out_epi == 0) {
                out[oi] = y;
            } else if (out_epi == 1) {
                out[oi] = lk_eluf(y);
            } else if (out_epi == 2) {
                out[oi] += y;
            } else if (out_epi == 3) {
                float r = skip[oi] + y;
                out[oi] = r;
                mrf_acc[oi] += r * epi_scale;
            } else if (out_epi == 4) {
                out[oi] = skip[oi] + y;
            } else if (out_epi == 5) {
                float r = skip[oi] + y;
                out[oi] = r;
                mrf_acc[oi] = r * epi_scale;
            }
        }
    }
}

// General FP32 strided / non-mod16 Conv1d (source_downs.0/1/2 + conv_post with optional LeakyReLU(0.01) on input!)
extern "C" __global__ void lk_voc_conv1d_general_f32(
    const float* __restrict__ X,    // [T_in, C_in]
    const float* __restrict__ W,    // [K_sz, C_out, C_in]
    const float* __restrict__ bias, // [C_out]
    float* __restrict__ out,        // [T_out, C_out]
    int T_in, int T_out, int C_in, int C_out,
    int K_sz, int stride, int pad, int in_lrelu, float lrelu_slope)
{
    int co = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int to = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (co >= C_out || to >= T_out) return;
    float acc = bias[co];
    int t_start = to * stride - pad;
    size_t w_k_stride = (size_t)C_out * (size_t)C_in;
    for (int ki = 0; ki < K_sz; ++ki) {
        int ti = t_start + ki;
        if (ti < 0 || ti >= T_in) continue;
        const float* xp = X + (size_t)ti * C_in;
        const float* wp = W + (size_t)ki * w_k_stride + (size_t)co * C_in;
        for (int ci = 0; ci < C_in; ++ci) {
            float xv = xp[ci];
            if (in_lrelu && xv < 0.0f) xv *= lrelu_slope;
            acc = fmaf(xv, wp[ci], acc);
        }
    }
    out[(size_t)to * C_out + co] = acc;
}

extern "C" __global__ void lk_voc_lrelu_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int N, float slope)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= N) return;
    float v = src[i];
    dst[i] = (v >= 0.0f) ? v : (v * slope);
}

// F0 classifier head: [T, 512] -> f0[T] = abs(dot(h, w) + b) (1 warp per frame)
extern "C" __global__ void __launch_bounds__(32) lk_voc_f0_head_f32(
    const float* __restrict__ h,   // [T, 512]
    const float* __restrict__ w,   // [512]
    const float* __restrict__ b,   // [1]
    float* __restrict__ f0,        // [T]
    int T)
{
    int t = (int)blockIdx.x;
    if (t >= T) return;
    int lane = (int)threadIdx.x;
    const float4* h4 = reinterpret_cast<const float4*>(h + (size_t)t * 512);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = k * 32 + lane;
        acc += tf_dot4(h4[idx], w4[idx]);
    }
    acc = tf_warp_sum(acc);
    if (lane == 0) f0[t] = fabsf(acc + b[0]);
}

// NSF Harmonic Source Step 1: exact per-frame FP32 phase prefix sum & Philox harmonic phase offsets
// Grid: (1, 1, 1), Block: (32, 1, 1) (9 active lanes = 9 harmonics)
extern "C" __global__ void __launch_bounds__(32) lk_voc_nsf_prep_f32(
    const float* __restrict__ f0,         // [T_frames]
    float* __restrict__ frame_cum,        // [9, T_frames] (exclusive prefix of 480-sample frame sums)
    float* __restrict__ phase_off,        // [9]
    const uint64_t* __restrict__ seed_ptr,// [1] device scalar for CUDA Graph replay!
    const float* __restrict__ given,      // [9] phases of the caller, or null for Philox
    int T_frames)
{
    int h = (int)threadIdx.x;
    if (h >= 9) return;
    uint64_t seed = seed_ptr[0];

    // Phase offsets: row 0 = 0.0, rows 1..8 = (2 * u - 1) * pi from Philox stream=0, step=0, cols=0..7
    if (h == 0) {
        phase_off[0] = 0.0f;
    } else if (given) {
        phase_off[h] = given[h];
    } else {
        uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFULL);
        uint32_t k1 = (uint32_t)(seed >> 32);
        int col = h - 1;
        int ln = col & 3;
        uint4 rnd = lk_philox_4x32_10((uint32_t)(col >> 2), 0u, 0u, 0u, k0, k1);
        uint32_t rv = (ln == 0) ? rnd.x : ((ln == 1) ? rnd.y : ((ln == 2) ? rnd.z : rnd.w));
        double u = ((double)rv + 0.5) * (1.0 / 4294967296.0);
        phase_off[h] = (float)((u * 2.0 - 1.0) * 3.14159265358979323846);
    }

    // Exact cumulative sum matching 480 samples/frame (zero-stack floor instead of fmod!)
    float mult = (float)(h + 1) * (1.0f / 24000.0f);
    double acc = 0.0;
    float* dst = frame_cum + (size_t)h * T_frames;
    for (int f = 0; f < T_frames; ++f) {
        dst[f] = (float)(acc - floor(acc));
        acc += (double)(f0[f] * mult) * 480.0;
    }
}

// Before sm_80 the compiler holds this kernel to 64 registers under a plain bound and spills one of them.
// Asking for one block per SM lifts that. Newer cards do not spill and keep their code.
#if __CUDA_ARCH__ < 800
#define LK_NSF_SYNTH_BOUNDS 256, 1
#else
#define LK_NSF_SYNTH_BOUNDS 256
#endif

// NSF Harmonic Source Step 2: Fused Philox-4x32-10 Box-Muller + 9-harmonic sine + voiced mask + linear + tanh!
// Zero [9, 244800] DRAM allocation! 1 thread = 4 consecutive samples (exact Philox quad alignment!)
extern "C" __global__ void __launch_bounds__(LK_NSF_SYNTH_BOUNDS) lk_voc_nsf_synth_f32(
    const float* __restrict__ f0,         // [T_frames]
    const float* __restrict__ frame_cum,  // [9, T_frames]
    const float* __restrict__ phase_off,  // [9]
    const float* __restrict__ l_w,        // [9]
    const float* __restrict__ l_b,        // [1]
    float* __restrict__ source,           // [N_wav]
    const uint64_t* __restrict__ seed_ptr,// [1] device scalar for CUDA Graph replay!
    const float* __restrict__ given,      // [9, N_wav] normal numbers of the caller, or null for Philox
    int T_frames, int N_wav)
{
    int q = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int base_t = q << 2;
    if (base_t >= N_wav) return;

    // 480 is divisible by 4, so all 4 samples in quad `q` ALWAYS lie in the SAME mel frame `f`!
    int f = base_t / 480;
    int r0 = base_t - f * 480;
    float f0_val = f0[f];
    float voiced = (f0_val > 10.0f) ? 1.0f : 0.0f;
    float noise_amp = (voiced > 0.5f) ? 0.003f : (0.1f / 3.0f);

    uint64_t seed = seed_ptr[0];
    uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFULL);
    uint32_t k1 = (uint32_t)(seed >> 32);
    constexpr double INV_2P32 = 1.0 / 4294967296.0;
    constexpr float TWO_PI = 6.28318530717958647692f;

    float b0 = l_b[0];
    float acc0 = b0, acc1 = b0, acc2 = b0, acc3 = b0;

    #pragma unroll
    for (int h = 0; h < 9; ++h) {
        float rate = f0_val * (float)(h + 1) * (1.0f / 24000.0f);
        float c_base = frame_cum[(size_t)h * T_frames + f];
        float ph = phase_off[h];
        float w = l_w[h];

        if (given) {
            const float4 z = *reinterpret_cast<const float4*>(given + (size_t)h * N_wav + base_t);
            auto one = [&](int sub, float n) -> float {
                float cyc = c_base + (float)(r0 + sub + 1) * rate;
                float sine = 0.1f * lk_sinf_cw(TWO_PI * (cyc - floorf(cyc)) + ph);
                return fmaf(sine, voiced, noise_amp * n);
            };
            acc0 = fmaf(one(0, z.x), w, acc0);
            acc1 = fmaf(one(1, z.y), w, acc1);
            acc2 = fmaf(one(2, z.z), w, acc2);
            acc3 = fmaf(one(3, z.w), w, acc3);
            continue;
        }
        // Philox noise streams 1 & 2, row = h, quad = q
        uint4 rnd1 = lk_philox_4x32_10((uint32_t)q, (uint32_t)h, 1u, 0u, k0, k1);
        uint4 rnd2 = lk_philox_4x32_10((uint32_t)q, (uint32_t)h, 2u, 0u, k0, k1);

        auto one_sample = [&](int sub, uint32_t b1, uint32_t b2) -> float {
            double u1 = ((double)b1 + 0.5) * INV_2P32;
            double u2 = ((double)b2 + 0.5) * INV_2P32;
            float z = (float)(sqrt(-2.0 * log(u1)) * lk_cos_2pi_f64(u2));
            float cyc = c_base + (float)(r0 + sub + 1) * rate;
            float frac = cyc - floorf(cyc);
            float sine = 0.1f * lk_sinf_cw(TWO_PI * frac + ph);
            return fmaf(sine, voiced, noise_amp * z);
        };

        acc0 = fmaf(one_sample(0, rnd1.x, rnd2.x), w, acc0);
        acc1 = fmaf(one_sample(1, rnd1.y, rnd2.y), w, acc1);
        acc2 = fmaf(one_sample(2, rnd1.z, rnd2.z), w, acc2);
        acc3 = fmaf(one_sample(3, rnd1.w, rnd2.w), w, acc3);
    }

    source[base_t + 0] = tanhf(acc0);
    if (base_t + 1 < N_wav) source[base_t + 1] = tanhf(acc1);
    if (base_t + 2 < N_wav) source[base_t + 2] = tanhf(acc2);
    if (base_t + 3 < N_wav) source[base_t + 3] = tanhf(acc3);
}

// =========================================================================
// 5. EXACT 16-PT PERIODIC HANN STFT / iSTFT (n_fft=16, hop=4, center=True)
//    0 trig calls in loops, 0 B stack, exact match to torch.stft / torch.istft!
// =========================================================================

__constant__ float LK_COS16[16] = {
     1.00000000f,  0.92387953f,  0.70710678f,  0.38268343f,
     0.00000000f, -0.38268343f, -0.70710678f, -0.92387953f,
    -1.00000000f, -0.92387953f, -0.70710678f, -0.38268343f,
     0.00000000f,  0.38268343f,  0.70710678f,  0.92387953f
};
__constant__ float LK_SIN16[16] = {
     0.00000000f,  0.38268343f,  0.70710678f,  0.92387953f,
     1.00000000f,  0.92387953f,  0.70710678f,  0.38268343f,
     0.00000000f, -0.38268343f, -0.70710678f, -0.92387953f,
    -1.00000000f, -0.92387953f, -0.70710678f, -0.38268343f
};
__constant__ float LK_HANN16[16] = {
    0.00000000f, 0.03806023f, 0.14644661f, 0.30865828f,
    0.50000000f, 0.69134172f, 0.85355339f, 0.96193977f,
    1.00000000f, 0.96193977f, 0.85355339f, 0.69134172f,
    0.50000000f, 0.30865828f, 0.14644661f, 0.03806023f
};

// Source STFT: source[N_wav] -> stft_out[n_frames, 18] ([re_0..8, im_0..8])
extern "C" __global__ void lk_voc_stft16_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    int N_wav, int n_frames)
{
    int f = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (f >= n_frames) return;

    float s[16];
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        int idx = f * 4 + n - 8;
        if (idx < 0) idx = -idx;
        else if (idx >= N_wav) idx = 2 * N_wav - 2 - idx;
        s[n] = x[idx] * LK_HANN16[n];
    }

    float* dst = out + (size_t)f * 18;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        float re = 0.0f, im = 0.0f;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            int m = (k * n) & 15;
            re = fmaf(s[n], LK_COS16[m], re);
            im = fmaf(-s[n], LK_SIN16[m], im);
        }
        dst[k]     = re;
        dst[9 + k] = im;
    }
}

// iSTFT Step 1: post[n_frames, 18] -> windowed IDFT frames[n_frames, 16]
extern "C" __global__ void lk_voc_istft16_frames_f32(
    const float* __restrict__ post,
    float* __restrict__ frames,
    int n_frames)
{
    int f = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (f >= n_frames) return;

    const float* pf = post + (size_t)f * 18;
    float zr[9], zi[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        float mag = fminf(expf(tf_clampf(pf[k], -80.0f, 30.0f)), 100.0f);
        float ph = lk_sinf_cw(pf[9 + k]);
        float s_ph, c_ph;
        lk_sincosf_cw(ph, &s_ph, &c_ph);
        zr[k] = mag * c_ph;
        zi[k] = mag * s_ph;
    }

    float* out_f = frames + (size_t)f * 16;
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        float val = zr[0] + ((n & 1) ? -zr[8] : zr[8]);
        #pragma unroll
        for (int k = 1; k < 8; ++k) {
            int m = (k * n) & 15;
            val += 2.0f * (zr[k] * LK_COS16[m] - zi[k] * LK_SIN16[m]);
        }
        out_f[n] = (val * 0.0625f) * LK_HANN16[n];
    }
}

// iSTFT Step 2: OLA + Hann^2 normalization + clamp(-0.99, 0.99) -> audio[N_wav]
extern "C" __global__ void lk_voc_istft16_ola_f32(
    const float* __restrict__ frames,
    float* __restrict__ audio,
    int N_wav, int n_frames)
{
    int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= N_wav) return;

    int tp = t + 8;
    int num = tp - 15;
    int f_min = (num <= 0) ? 0 : ((num + 3) >> 2);
    int f_max = min(n_frames - 1, tp >> 2);

    float acc = 0.0f;
    float w_acc = 0.0f;
    for (int f = f_min; f <= f_max; ++f) {
        int n = tp - (f << 2);
        float w = LK_HANN16[n];
        acc += frames[(size_t)f * 16 + n];
        w_acc = fmaf(w, w, w_acc);
    }
    float y = (w_acc > 1e-8f) ? (acc / w_acc) : 0.0f;
    audio[t] = tf_clampf(y, -0.99f, 0.99f);
}
