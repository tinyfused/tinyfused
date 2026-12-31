// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Moonshine (UsefulSensors/moonshine-base & tiny) NVRTC Kernel Suite
// Zero PyTorch / Transformers / ONNX / cuDNN / nvcc-CLI!
//
// Features:
//   1. Raw-Waveform Conv1d (k=127, s=64) + tanh + numerically-stable GroupNorm(1, D) + strided im2col
//   2. Register-resident float4 bias-free LayerNorm (0 spills!)
//   3. Interleaved partial RoPE + Ampere/Ada Tensor Core `mma.sync.m16n8k16` FlashAttention-2
//      on zero-padded Dh=64 (supports base Dh=52 & tiny Dh=36 at full Tensor Core speed!)
//   4. Zero-Sync Autoregressive Decoder (CUDA-Graph captured!):
//      - Fused in-SRAM bias-free LayerNorm + 1 row/warp (4 rows/blk) layer GEMVs (saturates all 58 SMs on L4!)
//      - 2 rows/warp (8 rows/blk) tied LM-head GEMV (32768 x D)
//      - ALL THREE weight formats:
//          * Zero-I2F vectorized __half2 Q8_g32 (PRMT + HSUB2 + half22float2, 1 scale/8 weights)
//          * BF12 2-plane (W_hi8 + W_lo4) + CSR escape list (-25% DRAM BW vs FP16!)
//          * Raw 128-bit uint4 FP16 (ablation)
//      - Fused LN3 + SwiGLU (silu(gate) * up) in Q8_g32, BF12, and FP16
//      - Zero-barrier 1-warp RoPE Causal Self-Attention (supports rotary_dim up to 64!)
//      - Split-K=8 High-Occupancy __half2 Cross-Attention (64 blocks -> saturates L4!)
//      - Single-block Argmax + GPU state commit (zero CPU sync!)
//   5. Beam rows, and greedy decoding of up to 32 clips together: a block reads its weights once for 2, 4, 8 or 16 clips,
//      and the card itself moves the clips that go on to the front

#include "tf_cuda_common.cuh"
#include "tf_cuda_wmma.cuh"

#define MS_XATTN_SPLIT 8
#define MS_PICK_ROWS 64

// =========================================================================
// Local Compatibility Aliases Delegating to Unified tf_cuda_common.cuh
// =========================================================================
__device__ __forceinline__ float warp_sum(float v) { return tf_warp_sum(v); }
__device__ __forceinline__ float clampf(float x, float lo, float hi) { return tf_clampf(x, lo, hi); }
__device__ __forceinline__ float ms_tanhf(float x) { return tf_tanhf(x); }
__device__ __forceinline__ float ms_siluf(float x) { return tf_siluf(x); }
__device__ __forceinline__ float ms_erff(float x) { return tf_erff(x); }
__device__ __forceinline__ float ms_gelu_exact(float x) { return tf_geluf(x); }
__device__ __forceinline__ float dot4(float4 a, float4 b) { return tf_dot4(a, b); }
__device__ __forceinline__ uint32_t pack_f2_h2(float a, float b) { return tf_pack_f32x2_to_f16x2(a, b); }
__device__ __forceinline__ uint32_t pack_h_h(__half a, __half b) { return tf_pack_h2_u32(a, b); }
__device__ __forceinline__ uint2 float4_to_half4_u2(float4 v) { return tf_pack_float4_u2(v); }
__device__ __forceinline__ float4 half4_u2_to_float4(uint2 u) { return tf_unpack_half4_u2(u); }
__device__ __forceinline__ float4 q8x4_to_float4(uint32_t packed) { return tf_q8x4_to_float4(packed); }
__device__ __forceinline__ float4 bf12x4_to_float4(uint32_t hi32, uint32_t lo16) { return tf_bf12x4_fixed_to_float4(hi32, lo16); }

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
// Parameter Structs (match host C++ structs byte-for-byte!)
// =========================================================================
struct Bf12PackParams { int N, K, esc_cap, pad0; };
struct Bf12RawEsc     { int32_t row; uint16_t col; uint16_t val_bits; };

struct Conv1Params    { int N_samples, L1, D; };
struct Gn1Params      { int N, L1, D, n_blocks; float eps; };
struct Im2ColParams   { int L_out, C, K, stride, L_in; };
struct BiasActParams  { int M, N, out_f16; };
struct AddBiasParams  { int M, D; };
struct LnNoBiasParams { int T, D, write_f32; float eps; };
struct EncAttnParams  { int T, D, n_heads, head_dim, rotary_dim; float inv_sqrt_hd; };

struct MsDecState {
    int pos;
    int cur_token;
    int max_tokens;
    int eos_id;
    int T_enc;
    int D, I, n_heads, head_dim, rotary_dim, vocab_size;
    int quant_mode; // 0=bf12, 1=q8_g32, 2=fp16_raw
    int done;
    int n_out;
    int max_cache_len;
    float inv_sqrt_hd;
};

struct MsDecGemvParams { int N, K, flags, n_esc; };

// =========================================================================
// 0. GPU BF12 2-PLANE PACKER KERNEL
// =========================================================================
extern "C" __global__ void tf_dec_pack_bf12(
    const uint16_t* __restrict__ src,
    uint8_t* __restrict__ W_hi8,
    uint8_t* __restrict__ W_lo4,
    uint32_t* __restrict__ esc_cnt,
    Bf12RawEsc* __restrict__ esc_raw,
    Bf12PackParams p)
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
    W_lo4[gid]         = (uint8_t)(lo0 | (lo1 << 4));
}

// =========================================================================
// 1. RAW WAVEFORM CONV FRONT-END (NO MEL STFT!)
// The z axis of the grids (x for ms_gn1_finalize_f32, y for ms_gn1_partial_f32) counts clips of one length, stored one after another.
// =========================================================================
// The windows of the first convolution, one per row: 127 samples and a zero. Its weights follow as a matrix product in FP32,
// and ms_gn1_* take the tanh of what that gives. Grid (ceil(L1 / 8), clips), block (128, 8).
extern "C" __global__ void ms_conv1_frames_f32(
    const float* __restrict__ audio, // [clips, N_samples]
    float* __restrict__ out,         // [clips, L1, 128]
    Conv1Params p)
{
    const int t = (int)(blockIdx.x * 8 + threadIdx.y), k = (int)threadIdx.x, at = t * 64 + k;
    if (t >= p.L1) return;
    out[((size_t)blockIdx.y * p.L1 + t) * 128 + k] = k < 127 && at < p.N_samples ? audio[(size_t)blockIdx.y * p.N_samples + at] : 0.0f;
}

extern "C" __global__ void ms_gn1_partial_f32(
    const float* __restrict__ X,
    float* __restrict__ part_d,
    float* __restrict__ part_d2,
    Gn1Params p)
{
    int b = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int chunk = (p.N + p.n_blocks - 1) / p.n_blocks;
    int start = b * chunk;
    int end = min(p.N, start + chunk);
    X       += (size_t)blockIdx.y * p.N;
    part_d  += (size_t)blockIdx.y * p.n_blocks;
    part_d2 += (size_t)blockIdx.y * p.n_blocks;
    float ref = ms_tanhf(X[0]);

    float sd = 0.0f, sd2 = 0.0f;
    for (int i = start + tid; i < end; i += 256) {
        float d = ms_tanhf(X[i]) - ref;
        sd += d;
        sd2 = fmaf(d, d, sd2);
    }
    __shared__ float s_d[8], s_d2[8];
    sd = warp_sum(sd); sd2 = warp_sum(sd2);
    if ((tid & 31) == 0) { s_d[tid >> 5] = sd; s_d2[tid >> 5] = sd2; }
    __syncthreads();
    if (tid == 0) {
        float td = 0.0f, td2 = 0.0f;
        for (int j = 0; j < 8; ++j) { td += s_d[j]; td2 += s_d2[j]; }
        part_d[b] = td;
        part_d2[b] = td2;
    }
}

extern "C" __global__ void ms_gn1_finalize_f32(
    const float* __restrict__ X,
    const float* __restrict__ part_d,
    const float* __restrict__ part_d2,
    float* __restrict__ stats,
    Gn1Params p)
{
    int tid = (int)threadIdx.x;
    X       += (size_t)blockIdx.x * p.N;
    part_d  += (size_t)blockIdx.x * p.n_blocks;
    part_d2 += (size_t)blockIdx.x * p.n_blocks;
    stats   += (size_t)blockIdx.x * 2;
    float sd = 0.0f, sd2 = 0.0f;
    for (int b = tid; b < p.n_blocks; b += 256) {
        sd += part_d[b];
        sd2 += part_d2[b];
    }
    __shared__ float s_d[8], s_d2[8];
    sd = warp_sum(sd); sd2 = warp_sum(sd2);
    if ((tid & 31) == 0) { s_d[tid >> 5] = sd; s_d2[tid >> 5] = sd2; }
    __syncthreads();
    if (tid == 0) {
        float td = 0.0f, td2 = 0.0f;
        for (int j = 0; j < 8; ++j) { td += s_d[j]; td2 += s_d2[j]; }
        float invN = 1.0f / (float)p.N;
        float mean_d = td * invN;
        float var = fmaxf(td2 * invN - mean_d * mean_d, 0.0f);
        stats[0] = ms_tanhf(X[0]) + mean_d;
        stats[1] = rsqrtf(var + p.eps);
    }
}

extern "C" __global__ void ms_gn1_apply_f32_to_f16(
    const float* __restrict__ X,
    const float* __restrict__ stats,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    __half* __restrict__ out_f16,
    Gn1Params p)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int t  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= p.D || t >= p.L1) return;
    float mean = stats[blockIdx.z * 2], inv = stats[blockIdx.z * 2 + 1];
    size_t idx = (size_t)blockIdx.z * p.N + (size_t)t * p.D + c4;
    float4 xv = *reinterpret_cast<const float4*>(X + idx);
    float4 gv = *reinterpret_cast<const float4*>(gamma + c4);
    float4 bv = *reinterpret_cast<const float4*>(beta + c4);
    *reinterpret_cast<uint2*>(out_f16 + idx) = float4_to_half4_u2(make_float4(
        fmaf((ms_tanhf(xv.x) - mean) * inv, gv.x, bv.x),
        fmaf((ms_tanhf(xv.y) - mean) * inv, gv.y, bv.y),
        fmaf((ms_tanhf(xv.z) - mean) * inv, gv.z, bv.z),
        fmaf((ms_tanhf(xv.w) - mean) * inv, gv.w, bv.w)));
}

extern "C" __global__ void ms_im2col_strided_f16(
    const __half* __restrict__ X,
    __half* __restrict__ out,
    Im2ColParams p)
{
    int col4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int to   = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int KC = p.K * p.C;
    if (col4 >= KC || to >= p.L_out) return;
    int ki = col4 / p.C;
    int c  = col4 - ki * p.C;
    int ti = to * p.stride + ki;
    X   += (size_t)blockIdx.z * p.L_in * p.C;
    out += (size_t)blockIdx.z * p.L_out * KC;
    *reinterpret_cast<uint2*>(out + (size_t)to * KC + col4) = *reinterpret_cast<const uint2*>(X + (size_t)ti * p.C + c);
}

extern "C" __global__ void ms_bias_gelu(
    const float* __restrict__ X,
    const float* __restrict__ bias,
    void* __restrict__ out,
    BiasActParams p)
{
    int n4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int m  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (n4 >= p.N || m >= p.M) return;
    size_t idx = (size_t)m * p.N + n4;
    float4 xv = *reinterpret_cast<const float4*>(X + idx);
    float4 bv = *reinterpret_cast<const float4*>(bias + n4);
    float4 y = make_float4(
        ms_gelu_exact(xv.x + bv.x), ms_gelu_exact(xv.y + bv.y),
        ms_gelu_exact(xv.z + bv.z), ms_gelu_exact(xv.w + bv.w));
    if (p.out_f16) *reinterpret_cast<uint2*>(static_cast<__half*>(out) + idx) = float4_to_half4_u2(y);
    else           *reinterpret_cast<float4*>(static_cast<float*>(out) + idx) = y;
}

extern "C" __global__ void ms_add_bias_f32_inplace(
    float* __restrict__ x,
    const float* __restrict__ bias,
    AddBiasParams p)
{
    int d4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int m  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d4 >= p.D || m >= p.M) return;
    size_t off = (size_t)m * p.D + d4;
    float4 xv = *reinterpret_cast<const float4*>(x + off);
    float4 bv = *reinterpret_cast<const float4*>(bias + d4);
    *reinterpret_cast<float4*>(x + off) = make_float4(xv.x + bv.x, xv.y + bv.y, xv.z + bv.z, xv.w + bv.w);
}

// =========================================================================
// 2. REGISTER-RESIDENT BIAS-FREE LAYERNORM (nn.LayerNorm(D, bias=False))
//    128 threads/block: covers D <= 512 in 1 float4/thread (single read, 0 spills!)
// =========================================================================
extern "C" __global__ void ms_layernorm_nobias(
    const float* __restrict__ X,
    const float* __restrict__ w,
    __half* __restrict__ out_f16,
    float* __restrict__ out_f32,
    LnNoBiasParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.T) return;
    int tid = (int)threadIdx.x; // 128 threads
    int D4 = p.D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)row * p.D);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    uint2* h4 = reinterpret_cast<uint2*>(out_f16 + (size_t)row * p.D);
    float4* f4 = reinterpret_cast<float4*>(out_f32 + (size_t)row * p.D);

    float4 v0 = make_float4(0,0,0,0), v1 = make_float4(0,0,0,0);
    float sum = 0.0f, sum2 = 0.0f;
    if (tid < D4)       { v0 = x4[tid];       sum += v0.x+v0.y+v0.z+v0.w; sum2 += v0.x*v0.x+v0.y*v0.y+v0.z*v0.z+v0.w*v0.w; }
    if (tid + 128 < D4) { v1 = x4[tid + 128]; sum += v1.x+v1.y+v1.z+v1.w; sum2 += v1.x*v1.x+v1.y*v1.y+v1.z*v1.z+v1.w*v1.w; }

    __shared__ float s_sum[4], s_sum2[4], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    if ((tid & 31) == 0) { s_sum[tid >> 5] = sum; s_sum2[tid >> 5] = sum2; }
    __syncthreads();
    if (tid == 0) {
        float ts = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        float ts2 = s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3];
        float mean = ts / (float)p.D;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)p.D - mean * mean, 0.0f) + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;

    if (tid < D4) {
        float4 ww = w4[tid];
        float4 y = make_float4((v0.x-mean)*inv*ww.x, (v0.y-mean)*inv*ww.y, (v0.z-mean)*inv*ww.z, (v0.w-mean)*inv*ww.w);
        h4[tid] = float4_to_half4_u2(y);
        if (p.write_f32) f4[tid] = y;
    }
    if (tid + 128 < D4) {
        float4 ww = w4[tid + 128];
        float4 y = make_float4((v1.x-mean)*inv*ww.x, (v1.y-mean)*inv*ww.y, (v1.z-mean)*inv*ww.z, (v1.w-mean)*inv*ww.w);
        h4[tid + 128] = float4_to_half4_u2(y);
        if (p.write_f32) f4[tid + 128] = y;
    }
}

// =========================================================================
// 3. ENCODER INTERLEAVED PARTIAL RoPE + TENSOR CORE FLASHATTENTION-2 (Dh<=64)
// =========================================================================
// Grid: (n_heads, T, clips), Block: (64, 1, 1) -> Q, K, V [clips, H, T, 64] half (zero-padded head_dim..63!)
extern "C" __global__ void ms_enc_qkv_rope_split(
    const float* __restrict__ qkv,      // [T, 3*D]
    const float* __restrict__ inv_freq, // [rotary_dim/2]
    __half* __restrict__ Q,             // [H, T, 64] (pre-scaled by inv_sqrt_hd * LOG2E!)
    __half* __restrict__ K,             // [H, T, 64]
    __half* __restrict__ V,             // [H, T, 64]
    EncAttnParams p)
{
    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int d = (int)threadIdx.x;
    if (h >= p.n_heads || t >= p.T) return;

    size_t dst_idx = (((size_t)blockIdx.z * p.n_heads + h) * p.T + t) * 64 + d;
    if (d >= p.head_dim) {
        __half z = __float2half(0.0f);
        Q[dst_idx] = z; K[dst_idx] = z; V[dst_idx] = z;
        return;
    }

    int D = p.D, hd = p.head_dim, h_off = h * hd;
    const float* row = qkv + ((size_t)blockIdx.z * p.T + t) * (3 * D);
    float qv = row[h_off + d];
    float kv = row[D + h_off + d];
    float vv = row[2 * D + h_off + d];

    if (d < p.rotary_dim) {
        int pair = d >> 1;
        int d_even = pair << 1;
        float theta = (float)t * inv_freq[pair];
        float c = cosf(theta), s = sinf(theta);
        float q0 = row[h_off + d_even],     q1 = row[h_off + d_even + 1];
        float k0 = row[D + h_off + d_even], k1 = row[D + h_off + d_even + 1];
        if ((d & 1) == 0) {
            qv = q0 * c - q1 * s;
            kv = k0 * c - k1 * s;
        } else {
            qv = q1 * c + q0 * s;
            kv = k1 * c + k0 * s;
        }
    }

    constexpr float LOG2E = 1.4426950408889634f;
    Q[dst_idx] = __float2half(qv * (p.inv_sqrt_hd * LOG2E));
    K[dst_idx] = __float2half(kv);
    V[dst_idx] = __float2half(vv);
}

// Ampere/Ada Tensor Core FlashAttention-2 on zero-padded [H, T, 64] Q, K, V -> Out [T, D] half
// Grid: (ceil(T/64), n_heads, clips), Block: (128, 1, 1) -> 9.2 KB SRAM, 0 spills!
// own: the frames of each clip that its sound begins, which are the keys; null: all T of them.
extern "C" __global__ void ms_enc_flash_attn_d64(
    const __half* __restrict__ Q, // [H, T, 64] (already scaled by inv_sqrt_hd * LOG2E)
    const __half* __restrict__ K, // [H, T, 64]
    const __half* __restrict__ V, // [H, T, 64]
    __half* __restrict__ Out,     // [T, D]
    const int* __restrict__ own,
    EncAttnParams p)
{
    const int keys = own ? own[blockIdx.z] : p.T;
    Q   += (size_t)blockIdx.z * p.n_heads * p.T * 64;
    K   += (size_t)blockIdx.z * p.n_heads * p.T * 64;
    V   += (size_t)blockIdx.z * p.n_heads * p.T * 64;
    Out += (size_t)blockIdx.z * p.T * p.D;
#if TF_HAS_MMA_SM75
    int q0 = (int)blockIdx.x * 64;
    int h  = (int)blockIdx.y;
    int T  = p.T;
    if (q0 >= T || h >= p.n_heads) return;

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int t_grp = lane & 3;

    const __half* Qh = Q + (size_t)h * T * 64;
    const __half* Kh = K + (size_t)h * T * 64;
    const __half* Vh = V + (size_t)h * T * 64;

    int gq0 = q0 + warp * 16 + grp;
    int gq1 = gq0 + 8;
    uint32_t q_reg[4][4];
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        int c_lo = kk * 16 + t_grp * 2;
        int c_hi = c_lo + 8;
        if (gq0 < T) {
            q_reg[kk][0] = *reinterpret_cast<const uint32_t*>(Qh + (size_t)gq0 * 64 + c_lo);
            q_reg[kk][2] = *reinterpret_cast<const uint32_t*>(Qh + (size_t)gq0 * 64 + c_hi);
        } else { q_reg[kk][0] = 0u; q_reg[kk][2] = 0u; }
        if (gq1 < T) {
            q_reg[kk][1] = *reinterpret_cast<const uint32_t*>(Qh + (size_t)gq1 * 64 + c_lo);
            q_reg[kk][3] = *reinterpret_cast<const uint32_t*>(Qh + (size_t)gq1 * 64 + c_hi);
        } else { q_reg[kk][1] = 0u; q_reg[kk][3] = 0u; }
    }

    int my_c4 = (tid & 15) << 2;
    int my_r0 = tid >> 4;
    constexpr int K_STRIDE = 72;
    __shared__ __half sK[32 * K_STRIDE];
    __shared__ __half sV[32 * K_STRIDE];

    float o_acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { o_acc[j][0]=0.0f; o_acc[j][1]=0.0f; o_acc[j][2]=0.0f; o_acc[j][3]=0.0f; }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    for (int k0 = 0; k0 < keys; k0 += 32) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int r = my_r0 + step * 8;
            int gk = k0 + r;
            uint2 ku = (gk < keys) ? *reinterpret_cast<const uint2*>(Kh + (size_t)gk * 64 + my_c4) : make_uint2(0u, 0u);
            uint2 vu = (gk < keys) ? *reinterpret_cast<const uint2*>(Vh + (size_t)gk * 64 + my_c4) : make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(sK + r * K_STRIDE + my_c4) = ku;
            *reinterpret_cast<uint2*>(sV + r * K_STRIDE + my_c4) = vu;
        }
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { s_acc[nt][0]=0.0f; s_acc[nt][1]=0.0f; s_acc[nt][2]=0.0f; s_acc[nt][3]=0.0f; }
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            int kb = kk * 16;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int kn = nt * 8 + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(sK + kn * K_STRIDE + kb + t_grp * 2);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(sK + kn * K_STRIDE + kb + t_grp * 2 + 8);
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
            if (gk0 >= keys)     { s_acc[nt][0] = -INFINITY; s_acc[nt][2] = -INFINITY; }
            if (gk0 + 1 >= keys) { s_acc[nt][1] = -INFINITY; s_acc[nt][3] = -INFINITY; }
            mb0 = fmaxf(mb0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            mb1 = fmaxf(mb1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1)); mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1)); mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        float mn0 = fmaxf(m0, mb0), mn1 = fmaxf(m1, mb1);
        float a0 = (m0 == -INFINITY) ? 0.0f : ((mn0 > m0) ? exp2f(fmaxf(m0 - mn0, -115.0f)) : 1.0f);
        float a1 = (m1 == -INFINITY) ? 0.0f : ((mn1 > m1) ? exp2f(fmaxf(m1 - mn1, -115.0f)) : 1.0f);
        if (a0 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
        }
        if (a1 != 1.0f) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
        }

        float lb0 = 0.0f, lb1 = 0.0f, pv[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int gk0 = k0 + nt * 8 + t_grp * 2;
            bool ok0 = (gk0 < keys), ok1 = (gk0 + 1 < keys);
            pv[nt][0] = (ok0 && mn0 > -INFINITY) ? exp2f(fmaxf(s_acc[nt][0] - mn0, -115.0f)) : 0.0f;
            pv[nt][1] = (ok1 && mn0 > -INFINITY) ? exp2f(fmaxf(s_acc[nt][1] - mn0, -115.0f)) : 0.0f;
            pv[nt][2] = (ok0 && mn1 > -INFINITY) ? exp2f(fmaxf(s_acc[nt][2] - mn1, -115.0f)) : 0.0f;
            pv[nt][3] = (ok1 && mn1 > -INFINITY) ? exp2f(fmaxf(s_acc[nt][3] - mn1, -115.0f)) : 0.0f;
            lb0 += pv[nt][0] + pv[nt][1];
            lb1 += pv[nt][2] + pv[nt][3];
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 = fmaf(l0, a0, lb0); l1 = fmaf(l1, a1, lb1);
        m0 = mn0; m1 = mn1;

        uint32_t p_reg[2][4];
        p_reg[0][0] = pack_f2_h2(pv[0][0], pv[0][1]); p_reg[0][1] = pack_f2_h2(pv[0][2], pv[0][3]);
        p_reg[0][2] = pack_f2_h2(pv[1][0], pv[1][1]); p_reg[0][3] = pack_f2_h2(pv[1][2], pv[1][3]);
        p_reg[1][0] = pack_f2_h2(pv[2][0], pv[2][1]); p_reg[1][1] = pack_f2_h2(pv[2][2], pv[2][3]);
        p_reg[1][2] = pack_f2_h2(pv[3][0], pv[3][1]); p_reg[1][3] = pack_f2_h2(pv[3][2], pv[3][3]);

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int r_lo = kk * 16 + t_grp * 2;
            int r_hi = r_lo + 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int d = j * 8 + grp;
                uint32_t vb0 = pack_h_h(sV[r_lo * K_STRIDE + d], sV[(r_lo + 1) * K_STRIDE + d]);
                uint32_t vb1 = pack_h_h(sV[r_hi * K_STRIDE + d], sV[(r_hi + 1) * K_STRIDE + d]);
                mma_m16n8k16_f32_f16(
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
            }
        }
        __syncthreads();
    }

    int hd = p.head_dim;
    int h_off = h * hd;
    float inv0 = 1.0f / fmaxf(l0, 1e-20f);
    float inv1 = 1.0f / fmaxf(l1, 1e-20f);
    if (gq0 < T) {
        size_t oo = (size_t)gq0 * p.D + h_off;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int col = j * 8 + t_grp * 2;
            if (col + 1 < hd) *reinterpret_cast<uint32_t*>(Out + oo + col) = pack_f2_h2(o_acc[j][0] * inv0, o_acc[j][1] * inv0);
        }
    }
    if (gq1 < T) {
        size_t oo = (size_t)gq1 * p.D + h_off;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int col = j * 8 + t_grp * 2;
            if (col + 1 < hd) *reinterpret_cast<uint32_t*>(Out + oo + col) = pack_f2_h2(o_acc[j][2] * inv1, o_acc[j][3] * inv1);
        }
    }
#else
    int q0 = (int)blockIdx.x * 64, h = (int)blockIdx.y, T = p.T;
    if (q0 >= T || h >= p.n_heads) return;
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const __half2* Qh2 = reinterpret_cast<const __half2*>(Q) + (size_t)h * T * 32;
    const __half2* Kh2 = reinterpret_cast<const __half2*>(K) + (size_t)h * T * 32;
    const __half2* Vh2 = reinterpret_cast<const __half2*>(V) + (size_t)h * T * 32;
    int hd = p.head_dim, h_off = h * hd;
    for (int r = 0; r < 16; ++r) {
        int gq = q0 + warp * 16 + r;
        if (gq >= T) break;
        float2 qv = __half22float2(Qh2[(size_t)gq * 32 + lane]);
        float m = -INFINITY, l = 0.0f, o0 = 0.0f, o1 = 0.0f;
        for (int k = 0; k < keys; ++k) {
            float2 kv = __half22float2(Kh2[(size_t)k * 32 + lane]);
            float2 vv = __half22float2(Vh2[(size_t)k * 32 + lane]);
            float sc = warp_sum(fmaf(qv.x, kv.x, qv.y * kv.y));
            float mn = fmaxf(m, sc);
            float a = (m == -INFINITY) ? 0.0f : exp2f(fmaxf(m - mn, -115.0f));
            float w = exp2f(fmaxf(sc - mn, -115.0f));
            l = fmaf(l, a, w); m = mn;
            o0 = fmaf(o0, a, w * vv.x); o1 = fmaf(o1, a, w * vv.y);
        }
        float inv = 1.0f / fmaxf(l, 1e-20f);
        int d0 = lane * 2;
        if (d0 + 1 < hd) *reinterpret_cast<uint32_t*>(Out + (size_t)gq * p.D + h_off + d0) = pack_f2_h2(o0 * inv, o1 * inv);
    }
#endif
}

// Scatter projected cross_kv[clips, T_enc, 2*D] -> K_cross, V_cross [clips, H, T_enc, head_dim] half. Every step of the decoder reads all
// of them, so there is no padding between the frames.
// Grid: (n_heads, T_enc, clips)
extern "C" __global__ void ms_scatter_cross_kv(
    const float* __restrict__ kv,
    __half* __restrict__ Kc,
    __half* __restrict__ Vc,
    EncAttnParams p)
{
    int h = (int)blockIdx.x, t = (int)blockIdx.y, d = (int)threadIdx.x;
    if (h >= p.n_heads || t >= p.T || d >= p.head_dim) return;
    size_t dst = (((size_t)blockIdx.z * p.n_heads + h) * p.T + t) * p.head_dim + d;
    int c = h * p.head_dim + d;
    const float* row = kv + ((size_t)blockIdx.z * p.T + t) * (2 * p.D);
    Kc[dst] = __float2half(row[c]);
    Vc[dst] = __float2half(row[p.D + c]);
}

// =========================================================================
// 4. ZERO-SYNC GPU AUTOREGRESSIVE DECODER KERNELS
//    - 1 row/warp (4 rows/blk, 128 threads) for layer GEMVs -> 100% L4 SM saturation!
//    - 2 rows/warp (8 rows/blk, 128 threads) for tied LM head (32768 x D)!
//    - Fused in-SRAM bias-free LayerNorm when flags & 4!
//    - Zero-I2F Q8_g32, BF12 2-plane + CSR escape list, and raw FP16!
// =========================================================================
extern "C" __global__ void ms_dec_embed(
    const MsDecState* __restrict__ st,
    const float* __restrict__ emb,
    float* __restrict__ x)
{
    if (st->done) return;
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= st->D) return;
    x[d] = emb[(size_t)st->cur_token * st->D + d];
}

// The end of a greedy step
__device__ __forceinline__ void ms_commit(MsDecState* st, int token, int* out_tokens) {
    const int n = st->n_out;
    if (n < st->max_cache_len) out_tokens[n] = token;
    st->n_out = n + 1;
    st->cur_token = token;
    st->pos += 1;
    if (token == st->eos_id || st->n_out >= st->max_tokens || st->pos >= st->max_cache_len) st->done = 1;
}

__device__ __forceinline__ void ms_sram_ln_nobias_128(
    float* xs, const float* __restrict__ w, int K, int tid)
{
    float sum = 0.0f, sum2 = 0.0f;
    for (int k = tid; k < K; k += 128) {
        float v = xs[k];
        sum += v;
        sum2 = fmaf(v, v, sum2);
    }
    __shared__ float s_sum[4], s_sum2[4], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    if ((tid & 31) == 0) { s_sum[tid >> 5] = sum; s_sum2[tid >> 5] = sum2; }
    __syncthreads();
    if (tid == 0) {
        float ts = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        float ts2 = s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3];
        float mean = ts / (float)K;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)K - mean * mean, 0.0f) + 1e-5f);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    for (int k = tid; k < K; k += 128) {
        xs[k] = (xs[k] - mean) * inv * w[k];
    }
    __syncthreads();
}

// --- 4a. Q8_g32 Zero-I2F Layer GEMV (1 row/warp, 4 rows/blk, optional fused LN) ---
extern "C" __global__ void ms_dec_gemv_q8(
    const MsDecState* __restrict__ st,
    const float* __restrict__ x_in,
    const int8_t* __restrict__ Wq,
    const __half* __restrict__ Ws,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    float* __restrict__ out,
    MsDecGemvParams p)
{
    if (st->done) return;
    int tid = (int)threadIdx.x;
    int K = p.K;
    x_in += (size_t)blockIdx.y * K;
    out  += (size_t)blockIdx.y * p.N;

    __shared__ __align__(16) float xs[512];
    const float* xp = x_in;
    if (p.flags & 4) {
        for (int k = tid; k < K; k += 128) xs[k] = x_in[k];
        __syncthreads();
        ms_sram_ln_nobias_128(xs, ln_w, K, tid);
        xp = xs;
    }

    int sgid = tid >> 5, lane = tid & 31;
    int r = (int)blockIdx.x * 4 + sgid;
    if (r >= p.N) return;

    int nGroups = K >> 5;
    const int8_t* w_row = Wq + (size_t)r * K;
    const __half* s_row = Ws + (size_t)r * nGroups;
    float acc = 0.0f;
    int lane16 = lane << 4;
    for (int base = 0; base < K; base += 512) {
        int gk = base + lane16;
        if (gk < K) {
            float sc = __half2float(s_row[gk >> 5]);
            uint4 w16 = tf_ld_cs_u4(w_row + gk);
            float4 xv0 = *reinterpret_cast<const float4*>(xp + gk);
            float4 xv1 = *reinterpret_cast<const float4*>(xp + gk + 4);
            float4 xv2 = *reinterpret_cast<const float4*>(xp + gk + 8);
            float4 xv3 = *reinterpret_cast<const float4*>(xp + gk + 12);
            acc = fmaf(sc, (dot4(q8x4_to_float4(w16.x), xv0) + dot4(q8x4_to_float4(w16.y), xv1)) +
                           (dot4(q8x4_to_float4(w16.z), xv2) + dot4(q8x4_to_float4(w16.w), xv3)), acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (p.flags & 1) acc += bias[r];
        if (p.flags & 2) out[r] += acc;
        else             out[r] = acc;
    }
}

// --- 4b. Q8_g32 Tied LM-Head GEMV (2 rows/warp, 8 rows/blk, fused final LN!) ---
extern "C" __global__ void ms_dec_gemv_q8_lm(
    const MsDecState* __restrict__ st,
    const float* __restrict__ x_in,
    const int8_t* __restrict__ Wq,
    const __half* __restrict__ Ws,
    const float* __restrict__ ln_w,
    float* __restrict__ out,
    MsDecGemvParams p)
{
    if (st->done) return;
    int tid = (int)threadIdx.x;
    int K = p.K;
    x_in += (size_t)blockIdx.y * K;
    out  += (size_t)blockIdx.y * p.N;

    __shared__ __align__(16) float xs[512];
    for (int k = tid; k < K; k += 128) xs[k] = x_in[k];
    __syncthreads();
    ms_sram_ln_nobias_128(xs, ln_w, K, tid);

    int sgid = tid >> 5, lane = tid & 31;
    int r0 = (int)blockIdx.x * 8 + sgid * 2;
    if (r0 >= p.N) return;
    bool has1 = (r0 + 1 < p.N);

    int nGroups = K >> 5;
    const int8_t* w0 = Wq + (size_t)r0 * K;
    const __half* s0 = Ws + (size_t)r0 * nGroups;
    const int8_t* w1 = has1 ? (w0 + K) : w0;
    const __half* s1 = has1 ? (s0 + nGroups) : s0;

    float a0 = 0.0f, a1 = 0.0f;
    int lane16 = lane << 4;
    for (int base = 0; base < K; base += 512) {
        int gk = base + lane16;
        if (gk < K) {
            int g = gk >> 5;
            float4 xv0 = *reinterpret_cast<const float4*>(xs + gk);
            float4 xv1 = *reinterpret_cast<const float4*>(xs + gk + 4);
            float4 xv2 = *reinterpret_cast<const float4*>(xs + gk + 8);
            float4 xv3 = *reinterpret_cast<const float4*>(xs + gk + 12);
            float sc0 = __half2float(s0[g]);
            uint4 u0 = tf_ld_cs_u4(w0 + gk);
            a0 = fmaf(sc0, (dot4(q8x4_to_float4(u0.x), xv0) + dot4(q8x4_to_float4(u0.y), xv1)) +
                           (dot4(q8x4_to_float4(u0.z), xv2) + dot4(q8x4_to_float4(u0.w), xv3)), a0);
            if (has1) {
                float sc1 = __half2float(s1[g]);
                uint4 u1 = tf_ld_cs_u4(w1 + gk);
                a1 = fmaf(sc1, (dot4(q8x4_to_float4(u1.x), xv0) + dot4(q8x4_to_float4(u1.y), xv1)) +
                               (dot4(q8x4_to_float4(u1.z), xv2) + dot4(q8x4_to_float4(u1.w), xv3)), a1);
            }
        }
    }
    a0 = warp_sum(a0);
    if (has1) a1 = warp_sum(a1);
    if (lane == 0) {
        out[r0] = a0;
        if (has1) out[r0 + 1] = a1;
    }
}

// --- 4c. BF12 2-Plane + CSR Escape Layer GEMV (1 row/warp, 4 rows/blk) ---
extern "C" __global__ void ms_dec_gemv_bf12(
    const MsDecState* __restrict__ st,
    const float* __restrict__ x_in,
    const uint8_t* __restrict__ W_hi8,
    const uint8_t* __restrict__ W_lo4,
    const int32_t* __restrict__ esc_ptr,
    const uint16_t* __restrict__ esc_col,
    const __half* __restrict__ esc_val,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    float* __restrict__ out,
    MsDecGemvParams p)
{
    if (st->done) return;
    int tid = (int)threadIdx.x;
    int K = p.K;
    x_in += (size_t)blockIdx.y * K;
    out  += (size_t)blockIdx.y * p.N;

    __shared__ __align__(16) float xs[512];
    const float* xp = x_in;
    if (p.flags & 4) {
        for (int k = tid; k < K; k += 128) xs[k] = x_in[k];
        __syncthreads();
        ms_sram_ln_nobias_128(xs, ln_w, K, tid);
        xp = xs;
    }

    int sgid = tid >> 5, lane = tid & 31;
    int r = (int)blockIdx.x * 4 + sgid;
    if (r >= p.N) return;

    int K2 = K >> 1;
    const uint8_t* wh = W_hi8 + (size_t)r * K;
    const uint8_t* wl = W_lo4 + (size_t)r * K2;
    float acc = 0.0f;
    int lane8 = lane << 3;
    for (int base = 0; base < K; base += 256) {
        int gk = base + lane8;
        if (gk < K) {
            uint2 h8 = *reinterpret_cast<const uint2*>(wh + gk);
            uint32_t l = *reinterpret_cast<const uint32_t*>(wl + (gk >> 1));
            float4 wf0 = bf12x4_to_float4(h8.x, l & 0xFFFFu);
            float4 wf1 = bf12x4_to_float4(h8.y, l >> 16);
            float4 xv0 = *reinterpret_cast<const float4*>(xp + gk);
            float4 xv1 = *reinterpret_cast<const float4*>(xp + gk + 4);
            acc += dot4(wf0, xv0) + dot4(wf1, xv1);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (p.n_esc != 0) {
            for (int e = esc_ptr[r], ee = esc_ptr[r + 1]; e < ee; ++e) {
                acc = fmaf(__half2float(esc_val[e]), xp[esc_col[e]], acc);
            }
        }
        if (p.flags & 1) acc += bias[r];
        if (p.flags & 2) out[r] += acc;
        else             out[r] = acc;
    }
}

// --- 4d. BF12 Tied LM-Head GEMV (2 rows/warp, 8 rows/blk, fused final LN!) ---
extern "C" __global__ void ms_dec_gemv_bf12_lm(
    const MsDecState* __restrict__ st,
    const float* __restrict__ x_in,
    const uint8_t* __restrict__ W_hi8,
    const uint8_t* __restrict__ W_lo4,
    const int32_t* __restrict__ esc_ptr,
    const uint16_t* __restrict__ esc_col,
    const __half* __restrict__ esc_val,
    const float* __restrict__ ln_w,
    float* __restrict__ out,
    MsDecGemvParams p)
{
    if (st->done) return;
    int tid = (int)threadIdx.x;
    int K = p.K;
    x_in += (size_t)blockIdx.y * K;
    out  += (size_t)blockIdx.y * p.N;

    __shared__ __align__(16) float xs[512];
    for (int k = tid; k < K; k += 128) xs[k] = x_in[k];
    __syncthreads();
    ms_sram_ln_nobias_128(xs, ln_w, K, tid);

    int sgid = tid >> 5, lane = tid & 31;
    int r0 = (int)blockIdx.x * 8 + sgid * 2;
    if (r0 >= p.N) return;
    bool has1 = (r0 + 1 < p.N);

    int K2 = K >> 1;
    const uint8_t* wh0 = W_hi8 + (size_t)r0 * K;
    const uint8_t* wl0 = W_lo4 + (size_t)r0 * K2;
    const uint8_t* wh1 = has1 ? (wh0 + K)  : wh0;
    const uint8_t* wl1 = has1 ? (wl0 + K2) : wl0;

    float a0 = 0.0f, a1 = 0.0f;
    int lane8 = lane << 3;
    for (int base = 0; base < K; base += 256) {
        int gk = base + lane8;
        if (gk < K) {
            float4 xv0 = *reinterpret_cast<const float4*>(xs + gk);
            float4 xv1 = *reinterpret_cast<const float4*>(xs + gk + 4);
            uint2 h0 = *reinterpret_cast<const uint2*>(wh0 + gk);
            uint32_t l0 = *reinterpret_cast<const uint32_t*>(wl0 + (gk >> 1));
            a0 += dot4(bf12x4_to_float4(h0.x, l0 & 0xFFFFu), xv0) + dot4(bf12x4_to_float4(h0.y, l0 >> 16), xv1);
            if (has1) {
                uint2 h1 = *reinterpret_cast<const uint2*>(wh1 + gk);
                uint32_t l1 = *reinterpret_cast<const uint32_t*>(wl1 + (gk >> 1));
                a1 += dot4(bf12x4_to_float4(h1.x, l1 & 0xFFFFu), xv0) + dot4(bf12x4_to_float4(h1.y, l1 >> 16), xv1);
            }
        }
    }
    a0 = warp_sum(a0);
    if (has1) a1 = warp_sum(a1);
    if (lane == 0) {
        if (p.n_esc != 0) {
            for (int e = esc_ptr[r0], ee = esc_ptr[r0 + 1]; e < ee; ++e)
                a0 = fmaf(__half2float(esc_val[e]), xs[esc_col[e]], a0);
            if (has1) {
                for (int e = esc_ptr[r0 + 1], ee = esc_ptr[r0 + 2]; e < ee; ++e)
                    a1 = fmaf(__half2float(esc_val[e]), xs[esc_col[e]], a1);
            }
        }
        out[r0] = a0;
        if (has1) out[r0 + 1] = a1;
    }
}

// --- 4e. Raw FP16 GEMVs ---
// These kernels ask for all their memory before they look at any of it, so they wait for one round trip and not for one
// per operand: that wait, not the arithmetic, is most of their time.

// One warp's part of a row of up to 256 * L weights, eight per lane and load.
template <int L>
struct MsRow {
    uint4 bits[L];
    __device__ __forceinline__ void load(const __half* w, int K) {
        const int first = (int)(threadIdx.x & 31) * 8;
        #pragma unroll
        for (int i = 0; i < L; ++i)
            if (first + 256 * i < K) bits[i] = *reinterpret_cast<const uint4*>(w + first + 256 * i);
    }
    __device__ __forceinline__ float dot(int i, float4 x0, float4 x1) const {
        return dot4(half4_u2_to_float4(make_uint2(bits[i].x, bits[i].y)), x0) + dot4(half4_u2_to_float4(make_uint2(bits[i].z, bits[i].w)), x1);
    }
    __device__ __forceinline__ float dot(const float* xs, int K) const {
        const int first = (int)(threadIdx.x & 31) * 8;
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < L; ++i) {
            const float4* x = reinterpret_cast<const float4*>(xs + first + 256 * i);
            if (first + 256 * i < K) sum += dot(i, x[0], x[1]);
        }
        return tf_warp_sum(sum);
    }
};

// The bias-free LayerNorm of ms_sram_ln_nobias_128 for an input of up to 512 values, which a block of 128 threads loads itself.
struct MsNorm {
    float x[4], gain[4];
    __device__ __forceinline__ void load(const float* in, const float* w, int K) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = (int)threadIdx.x + 128 * i;
            x[i] = k < K ? in[k] : 0.0f;
            gain[i] = k < K ? w[k] : 0.0f;
        }
    }
    __device__ __forceinline__ void apply(float* xs, int K) const {
        __shared__ float2 parts[4];
        const int tid = (int)threadIdx.x;
        const float sum = warp_sum(x[0] + x[1] + x[2] + x[3]);
        const float square = warp_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
        if ((tid & 31) == 0) parts[tid >> 5] = make_float2(sum, square);
        __syncthreads();
        const float mean = (parts[0].x + parts[1].x + parts[2].x + parts[3].x) / (float)K;
        const float inv = rsqrtf(fmaxf((parts[0].y + parts[1].y + parts[2].y + parts[3].y) / (float)K - mean * mean, 0.0f) + 1e-5f);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            if (tid + 128 * i < K) xs[tid + 128 * i] = (x[i] - mean) * inv * gain[i];
        __syncthreads();
    }
};

// 1 row per warp. K <= 512 with a norm, else K <= 2048.
extern "C" __global__ void ms_dec_gemv_f16(
    const MsDecState* __restrict__ st,
    const float* __restrict__ x_in,
    const __half* __restrict__ W,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    float* __restrict__ out,
    MsDecGemvParams p)
{
    const int K = p.K, tid = (int)threadIdx.x, lane = tid & 31, r = (int)blockIdx.x * 4 + (tid >> 5);
    const bool norm = p.flags & 4, inside = r < p.N;
    x_in += (size_t)blockIdx.y * K;
    out  += (size_t)blockIdx.y * p.N + r;

    __shared__ __align__(16) float xs[512];
    MsRow<8> row;
    MsNorm input;
    float4 x[8][2];
    float acc = 0.0f;
    const int done = st->done;
    if (inside) row.load(W + (size_t)r * K, K);
    if (norm) input.load(x_in, ln_w, K);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int k = lane * 8 + 256 * i;
        if (norm || k >= K) continue;
        x[i][0] = *reinterpret_cast<const float4*>(x_in + k);
        x[i][1] = *reinterpret_cast<const float4*>(x_in + k + 4);
    }
    if (inside && lane == 0) acc = (p.flags & 1 ? bias[r] : 0.0f) + (p.flags & 2 ? *out : 0.0f);
    if (done) return;
    if (norm) input.apply(xs, K);
    if (!inside) return;
    if (norm) {
        acc += row.dot(xs, K);
    } else {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            if (lane * 8 + 256 * i < K) sum += row.dot(i, x[i][0], x[i][1]);
        acc += warp_sum(sum);
    }
    if (lane == 0) *out = acc;
}

// Tied LM head for beam search, 2 rows per warp.
extern "C" __global__ void ms_dec_gemv_f16_lm(
    const MsDecState* __restrict__ st,
    const float* __restrict__ x_in,
    const __half* __restrict__ W,
    const float* __restrict__ ln_w,
    float* __restrict__ out,
    MsDecGemvParams p)
{
    const int K = p.K, tid = (int)threadIdx.x, r = (int)blockIdx.x * 8 + (tid >> 5) * 2;
    __shared__ __align__(16) float xs[512];
    MsRow<2> row[2];
    MsNorm input;
    const int done = st->done;
    #pragma unroll
    for (int i = 0; i < 2; ++i) if (r + i < p.N) row[i].load(W + (size_t)(r + i) * K, K);
    input.load(x_in + (size_t)blockIdx.y * K, ln_w, K);
    if (done) return;
    input.apply(xs, K);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (r + i >= p.N) continue;
        const float y = row[i].dot(xs, K);
        if ((tid & 31) == 0) out[(size_t)blockIdx.y * p.N + r + i] = y;
    }
}

struct MsPick { float value; int token; };
__device__ __forceinline__ MsPick ms_better(MsPick a, MsPick b) {
    return b.value > a.value || (b.value == a.value && b.token < a.token) ? b : a;
}

// Greedy LM head: a block scores MS_PICK_ROWS tokens, the last one to finish picks the best of all and commits the step.
extern "C" __global__ void ms_dec_pick_f16(
    MsDecState* __restrict__ st,
    const float* __restrict__ x_in,
    const __half* __restrict__ W,
    const float* __restrict__ ln_w,
    float* __restrict__ logits,
    MsPick* picks,
    unsigned* arrivals,
    int* __restrict__ out_tokens,
    MsDecGemvParams p)
{
    const int K = p.K, tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int first = (int)blockIdx.x * MS_PICK_ROWS + warp * 2, blocks = (p.N + MS_PICK_ROWS - 1) / MS_PICK_ROWS;
    __shared__ __align__(16) float xs[512];
    __shared__ MsPick of_warp[4];
    __shared__ unsigned arrival;
    MsRow<2> next[2];
    MsNorm input;
    const int done = st->done;
    #pragma unroll
    for (int i = 0; i < 2; ++i) if (first + i < p.N) next[i].load(W + (size_t)(first + i) * K, K);
    input.load(x_in, ln_w, K);
    if (done) return;
    input.apply(xs, K);

    MsPick best = { -INFINITY, 0 };
    for (int at = 0; at < MS_PICK_ROWS; at += 8) {
        const int r = first + at;
        MsRow<2> row[2] = { next[0], next[1] };
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            if (at + 8 < MS_PICK_ROWS && r + 8 + i < p.N) next[i].load(W + (size_t)(r + 8 + i) * K, K);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (r + i >= p.N) continue;
            const MsPick y = { row[i].dot(xs, K), r + i };
            if (lane == 0) logits[r + i] = y.value;
            best = ms_better(best, y);
        }
    }
    if (lane == 0) of_warp[warp] = best;
    __syncthreads();
    if (tid == 0) {
        picks[blockIdx.x] = ms_better(ms_better(of_warp[0], of_warp[1]), ms_better(of_warp[2], of_warp[3]));
        __threadfence();
        arrival = atomicInc(arrivals, blocks - 1);
    }
    __syncthreads();
    if (arrival != (unsigned)(blocks - 1)) return;
    __threadfence();

    best = { -INFINITY, 0 };
    for (int i = tid; i < blocks; i += 128) {
        const volatile MsPick& other = picks[i];
        best = ms_better(best, { other.value, other.token });
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        best = ms_better(best, { __shfl_xor_sync(0xffffffffu, best.value, off), __shfl_xor_sync(0xffffffffu, best.token, off) });
    if (lane == 0) of_warp[warp] = best;
    __syncthreads();
    if (tid == 0) ms_commit(st, ms_better(ms_better(of_warp[0], of_warp[1]), ms_better(of_warp[2], of_warp[3])).token, out_tokens);
}

// --- 4f. Fused LN3 + SwiGLU MLP fc1 (1 pair/warp = 4 outputs/blk, 128 threads!) ---
// Moonshine order: [0..I) = up, [I..2*I) = gate -> silu(gate) * up
extern "C" __global__ void ms_dec_ln_swiglu_q8(
    const MsDecState* __restrict__ st,
    const float* __restrict__ x_in,
    const float* __restrict__ ln_w,
    const int8_t* __restrict__ Wq,
    const __half* __restrict__ Ws,
    const float* __restrict__ bias,
    float* __restrict__ out)
{
    if (st->done) return;
    int tid = (int)threadIdx.x;
    int D = st->D, I = st->I;
    x_in += (size_t)blockIdx.y * D;
    out  += (size_t)blockIdx.y * I;

    __shared__ __align__(16) float xs[512];
    for (int k = tid; k < D; k += 128) xs[k] = x_in[k];
    __syncthreads();
    ms_sram_ln_nobias_128(xs, ln_w, D, tid);

    int sgid = tid >> 5, lane = tid & 31;
    int u = (int)blockIdx.x * 4 + sgid;
    if (u >= I) return;
    int g_row = u + I;

    int nGroups = D >> 5;
    const int8_t* wu = Wq + (size_t)u * D;
    const __half* su = Ws + (size_t)u * nGroups;
    const int8_t* wg = Wq + (size_t)g_row * D;
    const __half* sg = Ws + (size_t)g_row * nGroups;

    float up = 0.0f, gt = 0.0f;
    int lane8 = lane << 3;
    for (int base = 0; base < D; base += 256) {
        int gk = base + lane8;
        if (gk < D) {
            int gr = gk >> 5;
            float4 xv0 = *reinterpret_cast<const float4*>(xs + gk);
            float4 xv1 = *reinterpret_cast<const float4*>(xs + gk + 4);
            uint2 uu = *reinterpret_cast<const uint2*>(wu + gk);
            uint2 ug = *reinterpret_cast<const uint2*>(wg + gk);
            up = fmaf(__half2float(su[gr]), dot4(q8x4_to_float4(uu.x), xv0) + dot4(q8x4_to_float4(uu.y), xv1), up);
            gt = fmaf(__half2float(sg[gr]), dot4(q8x4_to_float4(ug.x), xv0) + dot4(q8x4_to_float4(ug.y), xv1), gt);
        }
    }
    up = warp_sum(up);
    gt = warp_sum(gt);
    if (lane == 0) out[u] = ms_siluf(gt + bias[g_row]) * (up + bias[u]);
}

extern "C" __global__ void ms_dec_ln_swiglu_bf12(
    const MsDecState* __restrict__ st,
    const float* __restrict__ x_in,
    const float* __restrict__ ln_w,
    const uint8_t* __restrict__ W_hi8,
    const uint8_t* __restrict__ W_lo4,
    const int32_t* __restrict__ esc_ptr,
    const uint16_t* __restrict__ esc_col,
    const __half* __restrict__ esc_val,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int n_esc)
{
    if (st->done) return;
    int tid = (int)threadIdx.x;
    int D = st->D, I = st->I;
    x_in += (size_t)blockIdx.y * D;
    out  += (size_t)blockIdx.y * I;

    __shared__ __align__(16) float xs[512];
    for (int k = tid; k < D; k += 128) xs[k] = x_in[k];
    __syncthreads();
    ms_sram_ln_nobias_128(xs, ln_w, D, tid);

    int sgid = tid >> 5, lane = tid & 31;
    int u = (int)blockIdx.x * 4 + sgid;
    if (u >= I) return;
    int g_row = u + I;
    int D2 = D >> 1;

    const uint8_t* whu = W_hi8 + (size_t)u * D;
    const uint8_t* wlu = W_lo4 + (size_t)u * D2;
    const uint8_t* whg = W_hi8 + (size_t)g_row * D;
    const uint8_t* wlg = W_lo4 + (size_t)g_row * D2;

    float up = 0.0f, gt = 0.0f;
    int lane8 = lane << 3;
    for (int base = 0; base < D; base += 256) {
        int gk = base + lane8;
        if (gk < D) {
            float4 xv0 = *reinterpret_cast<const float4*>(xs + gk);
            float4 xv1 = *reinterpret_cast<const float4*>(xs + gk + 4);
            uint2 hu = *reinterpret_cast<const uint2*>(whu + gk);
            uint32_t lu = *reinterpret_cast<const uint32_t*>(wlu + (gk >> 1));
            uint2 hg = *reinterpret_cast<const uint2*>(whg + gk);
            uint32_t lg = *reinterpret_cast<const uint32_t*>(wlg + (gk >> 1));
            up += dot4(bf12x4_to_float4(hu.x, lu & 0xFFFFu), xv0) + dot4(bf12x4_to_float4(hu.y, lu >> 16), xv1);
            gt += dot4(bf12x4_to_float4(hg.x, lg & 0xFFFFu), xv0) + dot4(bf12x4_to_float4(hg.y, lg >> 16), xv1);
        }
    }
    up = warp_sum(up);
    gt = warp_sum(gt);
    if (lane == 0) {
        if (n_esc != 0) {
            for (int e = esc_ptr[u], ee = esc_ptr[u + 1]; e < ee; ++e)
                up = fmaf(__half2float(esc_val[e]), xs[esc_col[e]], up);
            for (int e = esc_ptr[g_row], ee = esc_ptr[g_row + 1]; e < ee; ++e)
                gt = fmaf(__half2float(esc_val[e]), xs[esc_col[e]], gt);
        }
        out[u] = ms_siluf(gt + bias[g_row]) * (up + bias[u]);
    }
}

extern "C" __global__ void ms_dec_ln_swiglu_f16(
    const MsDecState* __restrict__ st,
    const float* __restrict__ x_in,
    const float* __restrict__ ln_w,
    const __half* __restrict__ W,             // [2][N][K]: the values, then their gates
    const float* __restrict__ bias,
    float* __restrict__ out,
    MsDecGemvParams p)
{
    const int K = p.K, tid = (int)threadIdx.x, lane = tid & 31, r = (int)blockIdx.x * 4 + (tid >> 5);
    const bool inside = r < p.N;
    __shared__ __align__(16) float xs[512];
    MsRow<2> row[2];
    MsNorm input;
    float b[2] = {};
    const int done = st->done;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (inside) row[i].load(W + (size_t)(r + i * p.N) * K, K);
        if (inside && lane == 0) b[i] = bias[r + i * p.N];
    }
    input.load(x_in + (size_t)blockIdx.y * K, ln_w, K);
    if (done) return;
    input.apply(xs, K);
    if (!inside) return;
    const float up = row[0].dot(xs, K), gate = row[1].dot(xs, K);
    if (lane == 0) out[(size_t)blockIdx.y * p.N + r] = ms_siluf(gate + b[1]) * (up + b[0]);
}

// --- 4g. Decoder Causal Self-Attention with Interleaved Partial RoPE (rotary_dim <= 64) ---
// Grid: (n_heads, rows, 1), Block: (256, 1, 1). Row r writes position pos into its own
// physical cache row; its history position t < pos lives in physical row slots[r][t]
// (greedy: one row, no slots). The 8 warps split the history and merge their
// online-softmax partials.
// `place` finds the query and the output, `row` the cache.
__device__ __forceinline__ void ms_self_attn(
    const MsDecState* __restrict__ st, int place, int row,
    const float* __restrict__ qkv,
    const float* __restrict__ inv_freq,
    float* __restrict__ K_cache,
    float* __restrict__ V_cache,
    const int* __restrict__ slots,
    float* __restrict__ ctx)
{
    int h = (int)blockIdx.x;
    if (h >= st->n_heads) return;
    int tid = (int)threadIdx.x;
    int sg = tid >> 5, lane = tid & 31;

    int D = st->D, hd = st->head_dim, pos = st->pos, max_len = st->max_cache_len;
    qkv   += (size_t)place * 3 * D;
    ctx   += (size_t)place * D;
    if (slots) slots += (size_t)row * max_len;
    int h_off = h * hd;
    int d0 = lane, d1 = lane + 32;
    bool v0 = (d0 < hd), v1 = (d1 < hd);

    float q0  = v0 ? qkv[h_off + d0]         : 0.0f;
    float q1  = v1 ? qkv[h_off + d1]         : 0.0f;
    float k0  = v0 ? qkv[D + h_off + d0]     : 0.0f;
    float k1  = v1 ? qkv[D + h_off + d1]     : 0.0f;
    float vv0 = v0 ? qkv[2 * D + h_off + d0] : 0.0f;
    float vv1 = v1 ? qkv[2 * D + h_off + d1] : 0.0f;

    float q0_p = __shfl_xor_sync(0xffffffffu, q0, 1);
    float k0_p = __shfl_xor_sync(0xffffffffu, k0, 1);
    if (d0 < st->rotary_dim) {
        float th = (float)pos * inv_freq[d0 >> 1];
        float c = cosf(th), s = sinf(th);
        if ((d0 & 1) == 0) { q0 = q0 * c - q0_p * s; k0 = k0 * c - k0_p * s; }
        else               { q0 = q0 * c + q0_p * s; k0 = k0 * c + k0_p * s; }
    }
    float q1_p = __shfl_xor_sync(0xffffffffu, q1, 1);
    float k1_p = __shfl_xor_sync(0xffffffffu, k1, 1);
    if (d1 < st->rotary_dim) {
        float th = (float)pos * inv_freq[d1 >> 1];
        float c = cosf(th), s = sinf(th);
        if ((d1 & 1) == 0) { q1 = q1 * c - q1_p * s; k1 = k1 * c - k1_p * s; }
        else               { q1 = q1 * c + q1_p * s; k1 = k1 * c + k1_p * s; }
    }

    const size_t plane = (size_t)st->n_heads * max_len * hd;  // one physical row
    const size_t h_base = (size_t)h * max_len * hd;
    if (sg == 0) {
        float* kh = K_cache + (size_t)row * plane + h_base + (size_t)pos * hd;
        float* vh = V_cache + (size_t)row * plane + h_base + (size_t)pos * hd;
        if (v0) { kh[d0] = k0; vh[d0] = vv0; }
        if (v1) { kh[d1] = k1; vh[d1] = vv1; }
    }

    q0 *= st->inv_sqrt_hd;
    q1 *= st->inv_sqrt_hd;

    float a0 = 0.0f, a1 = 0.0f, m_val = -INFINITY, l_val = 0.0f;
    constexpr int AHEAD = 8; // keys of a warp that travel together
    for (int first = sg; first <= pos; first += 8 * AHEAD) {
        int slot[AHEAD];
        float kx[AHEAD][2], vx[AHEAD][2];
        #pragma unroll
        for (int i = 0; i < AHEAD; ++i) slot[i] = slots && first + 8 * i < pos ? slots[first + 8 * i] : row;
        #pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            const int t = first + 8 * i;
            const bool past = t < pos;
            const size_t off = (size_t)slot[i] * plane + h_base + (size_t)t * hd;
            kx[i][0] = past && v0 ? K_cache[off + d0] : 0.0f;
            kx[i][1] = past && v1 ? K_cache[off + d1] : 0.0f;
            vx[i][0] = past && v0 ? V_cache[off + d0] : 0.0f;
            vx[i][1] = past && v1 ? V_cache[off + d1] : 0.0f;
            if (t == pos) { kx[i][0] = k0; kx[i][1] = k1; vx[i][0] = vv0; vx[i][1] = vv1; } // this step's own
        }
        #pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            if (first + 8 * i > pos) break;
            float score = warp_sum(q0 * kx[i][0] + q1 * kx[i][1]);
            float m_new = fmaxf(m_val, score);
            float alpha = (m_val == -INFINITY) ? 0.0f : __expf(clampf(m_val - m_new, -80.0f, 0.0f));
            float beta  = __expf(clampf(score - m_new, -80.0f, 0.0f));
            l_val = fmaf(l_val, alpha, beta);
            m_val = m_new;
            a0 = fmaf(a0, alpha, beta * vx[i][0]);
            a1 = fmaf(a1, alpha, beta * vx[i][1]);
        }
    }

    __shared__ float s_m[8], s_l[8], s_o[8 * 64];
    if (lane == 0) { s_m[sg] = m_val; s_l[sg] = l_val; }
    s_o[sg * 64 + d0] = a0;
    s_o[sg * 64 + d1] = a1;
    __syncthreads();
    if (sg == 0) {
        float mg = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (s_l[j] > 0.0f) mg = fmaxf(mg, s_m[j]);
        float lg = 0.0f, o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (s_l[j] > 0.0f) {
                float w = __expf(clampf(s_m[j] - mg, -80.0f, 0.0f));
                lg = fmaf(s_l[j], w, lg);
                o0 = fmaf(s_o[j * 64 + d0], w, o0);
                o1 = fmaf(s_o[j * 64 + d1], w, o1);
            }
        }
        float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        if (v0) ctx[h_off + d0] = o0 * inv_l;
        if (v1) ctx[h_off + d1] = o1 * inv_l;
    }
}

extern "C" __global__ void ms_dec_rope_self_attn(
    const MsDecState* __restrict__ st,
    const float* __restrict__ qkv,
    const float* __restrict__ inv_freq,
    float* __restrict__ K_cache,
    float* __restrict__ V_cache,
    const int* __restrict__ slots,
    float* __restrict__ ctx)
{
    if (st->done) return;
    ms_self_attn(st, (int)blockIdx.y, (int)blockIdx.y, qkv, inv_freq, K_cache, V_cache, slots, ctx);
}

// Sums each of N values over the warp, N a power of two: lane l returns the sum of value l * N / 32. These are the
// additions of tf_warp_sum, but the lanes share the values out while they add, so a warp sends about N of them and not 5 N.
template <int N, int OFF>
struct MsSums {
    __device__ __forceinline__ static float of(float* v) {
        const bool upper = threadIdx.x & OFF;
        #pragma unroll
        for (int i = 0; i < N / 2; ++i) {
            const float keep = upper ? v[N / 2 + i] : v[i], give = upper ? v[i] : v[N / 2 + i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, give, OFF);
        }
        return MsSums<N / 2, OFF / 2>::of(v);
    }
};
template <int OFF>
struct MsSums<1, OFF> {
    __device__ __forceinline__ static float of(float* v) {
        v[0] += __shfl_xor_sync(0xffffffffu, v[0], OFF);
        return MsSums<1, OFF / 2>::of(v);
    }
};
template <int N>
struct MsSums<N, 0> { // N > 32: lane l returns the sum of value l * N / 32, and leaves those of the next ones in v
    __device__ __forceinline__ static float of(float* v) { return v[0]; }
};
template <>
struct MsSums<1, 0> {
    __device__ __forceinline__ static float of(float* v) { return v[0]; }
};

// --- 4h. Split-K=8 __half2 Cross-Attention (64 blocks -> saturates L4!) ---
// Grid: (MS_XATTN_SPLIT, n_heads, rows), Block: (128, 1, 1) -> 4 warps/block. The last block of a head merges all of them.
// SPLIT: the blocks of a head.
template <int SPLIT>
__device__ __forceinline__ void ms_cross_attn(
    const MsDecState* __restrict__ st,
    const float* __restrict__ q_in,
    const __half2* __restrict__ Kc2, // [H, T_enc, head_dim / 2] half2
    const __half2* __restrict__ Vc2, // [H, T_enc, head_dim / 2] half2
    float* partials,                 // [rows, H, MS_XATTN_SPLIT, 66]
    unsigned* arrivals,              // [rows, H]
    float* __restrict__ ctx,
    int keys)                        // the first so many of the T_enc
{
    int split = (int)blockIdx.x;
    int h     = (int)blockIdx.y;
    if (h >= st->n_heads) return;
    q_in     += (size_t)blockIdx.z * st->D;
    ctx      += (size_t)blockIdx.z * st->D;
    partials += ((size_t)blockIdx.z * st->n_heads + h) * MS_XATTN_SPLIT * 66;
    arrivals += (size_t)blockIdx.z * st->n_heads + h;

    int tid = (int)threadIdx.x;
    int sg = tid >> 5, lane = tid & 31;
    int hd = st->head_dim, T_enc = st->T_enc, h_off = h * hd;
    int d0 = lane * 2;

    float2 q = make_float2(
        (d0     < hd) ? (q_in[h_off + d0]     * st->inv_sqrt_hd) : 0.0f,
        (d0 + 1 < hd) ? (q_in[h_off + d0 + 1] * st->inv_sqrt_hd) : 0.0f);

    int chunk = (keys + SPLIT - 1) / SPLIT;
    int t_start = split * chunk;
    int t_end   = min(t_start + chunk, keys);

    float o0 = 0.0f, o1 = 0.0f, m_val = -INFINITY, l_val = 0.0f;
    size_t h_base = (size_t)h * T_enc * (hd / 2);
    constexpr int AHEAD = 8; // keys of a warp that travel together
    const __half2 none = __floats2half2_rn(0.0f, 0.0f);
    for (int first = t_start + sg; first < t_end; first += 4 * AHEAD) {
        float2 vv[AHEAD];
        float score[AHEAD];
        __half2 kx[AHEAD], vx[AHEAD];
        #pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            const size_t off = h_base + (size_t)(first + 4 * i) * (hd / 2) + lane;
            kx[i] = vx[i] = none;
            if (first + 4 * i < t_end && d0 < hd) { kx[i] = Kc2[off]; vx[i] = Vc2[off]; }
        }
        #pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            const float2 kv = __half22float2(kx[i]);
            vv[i] = __half22float2(vx[i]);
            score[i] = fmaf(q.x, kv.x, q.y * kv.y);
        }
        const float sum = MsSums<AHEAD, 16>::of(score);
        float m_new = m_val;
        #pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            score[i] = __shfl_sync(0xffffffffu, sum, i * (32 / AHEAD));
            if (first + 4 * i < t_end) m_new = fmaxf(m_new, score[i]);
        }
        const float alpha = (m_val == -INFINITY) ? 0.0f : __expf(clampf(m_val - m_new, -80.0f, 0.0f));
        m_val = m_new;
        l_val *= alpha;
        o0 *= alpha;
        o1 *= alpha;
        #pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            const float beta = first + 4 * i < t_end ? __expf(clampf(score[i] - m_new, -80.0f, 0.0f)) : 0.0f;
            l_val += beta;
            o0 = fmaf(beta, vv[i].x, o0);
            o1 = fmaf(beta, vv[i].y, o1);
        }
    }

    __shared__ float s_m[4], s_l[4], s_o[4 * 64];
    if (lane == 0) { s_m[sg] = m_val; s_l[sg] = l_val; }
    s_o[sg * 64 + d0 + 0] = o0;
    s_o[sg * 64 + d0 + 1] = o1;
    __syncthreads();

    if (sg == 0) {
        float mg = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float lg = 0.0f, og0 = 0.0f, og1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (s_l[j] > 0.0f) {
                float w = __expf(clampf(s_m[j] - mg, -80.0f, 0.0f));
                lg  = fmaf(s_l[j], w, lg);
                og0 = fmaf(s_o[j * 64 + d0 + 0], w, og0);
                og1 = fmaf(s_o[j * 64 + d0 + 1], w, og1);
            }
        }
        volatile float* shared = partials;
        volatile float* mine = shared + split * 66;
        mine[d0] = og0;
        mine[d0 + 1] = og1;
        if (lane == 0) { mine[64] = mg; mine[65] = lg; }
        __threadfence();
        __syncwarp();
        unsigned arrival = 0;
        if (lane == 0) arrival = atomicInc(arrivals, SPLIT - 1);
        if (__shfl_sync(0xffffffffu, arrival, 0) != SPLIT - 1) return;
        __threadfence();
        float m[SPLIT], l[SPLIT], v0[SPLIT], v1[SPLIT];
        #pragma unroll
        for (int s = 0; s < SPLIT; ++s) {
            m[s] = shared[s * 66 + 64];
            l[s] = shared[s * 66 + 65];
            v0[s] = shared[s * 66 + d0];
            v1[s] = shared[s * 66 + d0 + 1];
        }
        mg = -INFINITY;
        #pragma unroll
        for (int s = 0; s < SPLIT; ++s) if (l[s] > 0.0f) mg = fmaxf(mg, m[s]);
        lg = og0 = og1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < SPLIT; ++s) {
            if (l[s] <= 0.0f) continue;
            const float w = __expf(clampf(m[s] - mg, -80.0f, 0.0f));
            lg = fmaf(l[s], w, lg);
            og0 = fmaf(v0[s], w, og0);
            og1 = fmaf(v1[s], w, og1);
        }
        const float inv = lg > 0.0f ? 1.0f / lg : 0.0f;
        if (d0 < hd) ctx[h_off + d0] = og0 * inv;
        if (d0 + 1 < hd) ctx[h_off + d0 + 1] = og1 * inv;
    }
}

extern "C" __global__ void ms_dec_cross_attn(
    const MsDecState* __restrict__ st,
    const float* __restrict__ q_in,
    const __half2* __restrict__ Kc2,
    const __half2* __restrict__ Vc2,
    float* partials,
    unsigned* arrivals,
    float* __restrict__ ctx)
{
    if (st->done) return;
    ms_cross_attn<MS_XATTN_SPLIT>(st, q_in, Kc2, Vc2, partials, arrivals, ctx, st->T_enc);
}

// --- 4i. Single-Block Argmax over vocab_size=32768 + GPU State Commit (ZERO CPU sync!) ---
extern "C" __global__ void ms_dec_argmax_step(
    MsDecState* __restrict__ st,
    const float* __restrict__ logits,
    int* __restrict__ out_tokens)
{
    if (st->done) return;
    int tid = (int)threadIdx.x; // 512 threads (16 warps)
    int sg = tid >> 5, lane = tid & 31;
    int V = st->vocab_size;

    float best_v = -INFINITY;
    int best_i = 0;
    for (int i = tid; i < V; i += 512) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        int   oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }

    __shared__ float s_v[16];
    __shared__ int   s_i[16];
    if (lane == 0) { s_v[sg] = best_v; s_i[sg] = best_i; }
    __syncthreads();

    if (tid == 0) {
        float gv = -INFINITY; int gi = 0;
        for (int j = 0; j < 16; ++j) {
            if (s_v[j] > gv || (s_v[j] == gv && s_i[j] < gi)) { gv = s_v[j]; gi = s_i[j]; }
        }
        ms_commit(st, gi, out_tokens);
    }
}

// =========================================================================
// 5. BEAM SEARCH ROWS (rows = beams; the host controller picks parents and tokens)
// =========================================================================
// Row r's next decoder input: the embedding of tokens[r]. Grid ((D+255)/256, rows).
extern "C" __global__ void ms_beam_embed(
    const MsDecState* __restrict__ st,
    const float* __restrict__ emb,
    const int* __restrict__ tokens,
    float* __restrict__ x)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= st->D) return;
    const int row = (int)blockIdx.y;
    x[(size_t)row * st->D + d] = emb[(size_t)tokens[row] * st->D + d];
}

// Per row: fp32 log_softmax of the logits and its top K (descending, the lower
// token id first on equal values). One 1024-thread block per row.
__device__ __forceinline__ bool ms_beam_before(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

extern "C" __global__ void ms_beam_logprob_topk(
    const float* __restrict__ logits,
    float* __restrict__ out_lp,
    int* __restrict__ out_tok,
    int V, int K)
{
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    const float* x = logits + (size_t)row * V;
    __shared__ float s_v[32];
    __shared__ int s_i[32];
    __shared__ float s_best_v;
    __shared__ int s_best_i;

    float m = -INFINITY;
    for (int i = tid; i < V; i += 1024) m = fmaxf(m, x[i]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    if (lane == 0) s_v[sg] = m;
    __syncthreads();
    m = s_v[0];
    for (int j = 1; j < 32; ++j) m = fmaxf(m, s_v[j]);
    __syncthreads();

    float sum = 0.0f;
    for (int i = tid; i < V; i += 1024) sum += expf(x[i] - m);
    sum = warp_sum(sum);
    if (lane == 0) s_v[sg] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int j = 0; j < 32; ++j) sum += s_v[j];
    const float log_sum = logf(sum);
    __syncthreads();

    // K rounds: each picks the best entry ordered after the previous pick.
    float prev_v = INFINITY;
    int prev_i = -1;
    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int i = tid; i < V; i += 1024) {
            const float v = x[i];
            if (ms_beam_before(prev_v, prev_i, v, i) && ms_beam_before(v, i, bv, bi)) { bv = v; bi = i; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ms_beam_before(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_v[sg] = bv; s_i[sg] = bi; }
        __syncthreads();
        if (tid == 0) {
            for (int j = 1; j < 32; ++j) {
                if (ms_beam_before(s_v[j], s_i[j], bv, bi)) { bv = s_v[j]; bi = s_i[j]; }
            }
            s_best_v = bv;
            s_best_i = bi;
            out_lp[(size_t)row * K + k] = (bv - m) - log_sum;
            out_tok[(size_t)row * K + k] = bi;
        }
        __syncthreads();
        prev_v = s_best_v;
        prev_i = s_best_i;
    }
}

// =========================================================================
// 6. GREEDY DECODING OF SEVERAL CLIPS TOGETHER (FP16 weights)
// =========================================================================
// All clips start at once, so they share the position. The clips that still run fill the first `count` places of the step's
// buffers; the commit closes the gaps, and a clip that has ended costs nothing more. Every sum is taken in the order of the
// kernels for one clip, so a clip gets the same bits here and there.
#define MS_MAX_CLIPS 32

struct MsClips {
    MsDecState s;              // s.done: all clips have ended
    int count;
    int row[MS_MAX_CLIPS];     // the clip in each place
    int token[MS_MAX_CLIPS];   // the next token of each place
    int length[MS_MAX_CLIPS];  // the tokens of each clip
    int own[MS_MAX_CLIPS];     // the frames of each clip that its sound begins; the others are no keys
};

// Grid (ceil(D/256), places), block 256.
extern "C" __global__ void ms_clips_embed(
    const MsClips* __restrict__ st,
    const float* __restrict__ emb,
    float* __restrict__ x)
{
    const int d = (int)(blockIdx.x * blockDim.x + threadIdx.x), place = (int)blockIdx.y, D = st->s.D;
    if (place >= st->count || d >= D) return;
    x[(size_t)place * D + d] = emb[(size_t)st->token[place] * D + d];
}

// MsNorm for the inputs of G places, G a power of two up to 16.
template <int G>
struct MsNorms {
    float x[G][4], gain[4];
    __device__ __forceinline__ void load(const float* in, const float* w, int K) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = (int)threadIdx.x + 128 * i;
            gain[i] = k < K ? w[k] : 0.0f;
            #pragma unroll
            for (int g = 0; g < G; ++g) x[g][i] = k < K ? in[(size_t)g * K + k] : 0.0f;
        }
    }
    __device__ __forceinline__ void apply(float* xs, int K) const {
        __shared__ float parts[4][2 * G];
        __shared__ float2 scale[G];
        constexpr int EACH = 16 / G; // lanes per sum
        const int tid = (int)threadIdx.x, lane = tid & 31;
        float v[2 * G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            v[2 * g] = x[g][0] + x[g][1] + x[g][2] + x[g][3];
            v[2 * g + 1] = x[g][0] * x[g][0] + x[g][1] * x[g][1] + x[g][2] * x[g][2] + x[g][3] * x[g][3];
        }
        const float sum = MsSums<2 * G, 16>::of(v);
        if (lane % EACH == 0) parts[tid >> 5][lane / EACH] = sum;
        __syncthreads();
        if (tid < G) {
            const int a = 2 * tid, b = a + 1;
            const float mean = (parts[0][a] + parts[1][a] + parts[2][a] + parts[3][a]) / (float)K;
            scale[tid] = make_float2(mean, rsqrtf(fmaxf((parts[0][b] + parts[1][b] + parts[2][b] + parts[3][b]) / (float)K - mean * mean, 0.0f) + 1e-5f));
        }
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const float2 by = scale[g];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                if (tid + 128 * i < K) xs[g * K + tid + 128 * i] = (x[g][i] - by.x) * by.y * gain[i];
        }
        __syncthreads();
    }
};

// Adds the products of two rows of weights with the inputs of G places: v[2 g + n] for row n. Column `at` is the lane's first.
template <int G>
__device__ __forceinline__ void ms_two_rows(float* v, uint4 w0, uint4 w1, const float* xs, int stride, int at) {
    const float4 a0 = half4_u2_to_float4(make_uint2(w0.x, w0.y)), a1 = half4_u2_to_float4(make_uint2(w0.z, w0.w));
    const float4 b0 = half4_u2_to_float4(make_uint2(w1.x, w1.y)), b1 = half4_u2_to_float4(make_uint2(w1.z, w1.w));
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const float4* x = reinterpret_cast<const float4*>(xs + g * stride + at);
        const float4 x0 = x[0], x1 = x[1];
        v[2 * g] += dot4(a0, x0) + dot4(a1, x1);
        v[2 * g + 1] += dot4(b0, x0) + dot4(b1, x1);
    }
}

// The same for four rows at segment i of each: v[4 g + n] for row n. The inputs come from shared memory once for all four.
template <int G>
__device__ __forceinline__ void ms_four_rows(float* v, const MsRow<2>* row, int i, const float* xs, int stride, int at) {
    float4 w[4][2];
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        w[n][0] = half4_u2_to_float4(make_uint2(row[n].bits[i].x, row[n].bits[i].y));
        w[n][1] = half4_u2_to_float4(make_uint2(row[n].bits[i].z, row[n].bits[i].w));
    }
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const float4* x = reinterpret_cast<const float4*>(xs + g * stride + at);
        const float4 x0 = x[0], x1 = x[1];
        #pragma unroll
        for (int n = 0; n < 4; ++n) v[4 * g + n] += dot4(w[n][0], x0) + dot4(w[n][1], x1);
    }
}

// LayerNorm and product for K <= 512, or with flag 8 the SwiGLU of ms_dec_ln_swiglu_f16. Four rows of weights per warp.
// Grid (places / G, ceil(N / 16), or ceil(N / 8) for the SwiGLU), block 128, 4 G K bytes of shared memory.
template <int G>
__device__ __forceinline__ void ms_clips_normed(
    const MsClips* __restrict__ st, const float* __restrict__ x_in, const __half* __restrict__ W, const float* __restrict__ ln_w,
    const float* __restrict__ bias, float* __restrict__ out, MsDecGemvParams p, float* xs)
{
    constexpr int OWN = G / 8 ? G / 8 : 1, EACH = G / 8 ? 1 : 8 / G; // sums per lane, lanes per sum
    const int K = p.K, lane = (int)(threadIdx.x & 31), first = (int)blockIdx.x * G, place = first + lane * G / 32;
    const int warp = (int)blockIdx.y * 4 + (int)(threadIdx.x >> 5);
    const bool gated = p.flags & 8;
    const auto row_of = [&](int n) { return gated ? warp * 2 + (n >> 1) : warp * 4 + n; };
    MsRow<2> row[4];
    MsNorms<G> input;
    float b[4] = {};
    const int count = st->count;
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int r = row_of(n);
        if (r >= p.N) continue;
        const int at = r + (gated && n & 1 ? p.N : 0);
        row[n].load(W + (size_t)at * K, K);
        if (gated) b[n] = bias[at];
    }
    input.load(x_in + (size_t)first * K, ln_w, K);
    if (first >= count) return;
    input.apply(xs, K);
    float v[4 * G] = {};
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        if (lane * 8 + 256 * i < K) ms_four_rows<G>(v, row, i, xs, K, lane * 8 + 256 * i);
    MsSums<4 * G, 16>::of(v);
    float gate = v[OWN - 1];
    if (gated && OWN == 1) gate = __shfl_xor_sync(0xffffffffu, gate, EACH);
    if (place >= count || lane % EACH) return;
    out += (size_t)place * p.N;
    const int n = lane * G / 8 % 4; // the row of v[0]
    if (gated) {
        const int r = row_of(n);
        if (n % 2 == 0 && r < p.N) out[r] = ms_siluf(gate + b[n + 1]) * (v[0] + b[n]);
    } else {
        #pragma unroll
        for (int j = 0; j < OWN; ++j)
            if (row_of(n + j) < p.N) out[row_of(n + j)] = v[j];
    }
}

// Product without a norm for any K, 256 columns at a time. Flags 1: add the bias, 2: add to the output.
// Grid (places / G, ceil(N / 8)), block 128.
template <int G>
__device__ __forceinline__ void ms_clips_plain(
    const MsClips* __restrict__ st, const float* __restrict__ x_in, const __half* __restrict__ W,
    const float* __restrict__ bias, float* __restrict__ out, MsDecGemvParams p)
{
    constexpr int EACH = 16 / G;
    __shared__ __align__(16) float xs[G * 256];
    const int K = p.K, tid = (int)threadIdx.x, lane = tid & 31, first = (int)blockIdx.x * G;
    const int place = first + lane / (2 * EACH), odd = lane / EACH & 1;
    const int r = ((int)blockIdx.y * 4 + (tid >> 5)) * 2;
    const bool inside = r < p.N, both = r + 1 < p.N, writes = lane % EACH == 0 && (odd ? both : inside);
    float* to = out + (size_t)place * p.N + r + odd;
    x_in += (size_t)first * K;
    uint4 w_next[2];
    float4 x_next[G / 2];
    const auto ask = [&](int base) {
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            w_next[n] = (n ? both : inside) && base + lane * 8 < K ? *reinterpret_cast<const uint4*>(W + (size_t)(r + n) * K + base + lane * 8) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int i = 0; i < G / 2; ++i) {
            const int at = tid + 128 * i, k = base + (at & 63) * 4;
            x_next[i] = k < K ? *reinterpret_cast<const float4*>(x_in + (size_t)(at >> 6) * K + k) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    const int count = st->count;
    ask(0);
    float acc = 0.0f;
    if (writes) acc = (p.flags & 1 ? bias[r + odd] : 0.0f) + (p.flags & 2 ? *to : 0.0f);
    if (first >= count) return;
    float v[2 * G] = {};
    for (int base = 0; base < K; base += 256) {
        const uint4 w0 = w_next[0], w1 = w_next[1];
        #pragma unroll
        for (int i = 0; i < G / 2; ++i) reinterpret_cast<float4*>(xs)[tid + 128 * i] = x_next[i];
        __syncthreads();
        if (base + 256 < K) ask(base + 256);
        if (base + lane * 8 < K) ms_two_rows<G>(v, w0, w1, xs, 256, lane * 8);
        __syncthreads();
    }
    acc += MsSums<2 * G, 16>::of(v);
    if (writes && place < count) *to = acc;
}

// A score and its token as one number: the higher score is the higher number, and of equal scores the lower token.
__device__ __forceinline__ unsigned long long ms_rank(MsPick p) {
    const unsigned bits = __float_as_uint(p.value + 0.0f);
    return (unsigned long long)(bits >> 31 ? ~bits : bits | 0x80000000u) << 32 | ~(unsigned)p.token;
}

// The last block of a head to get here commits the step for all clips.
__device__ __forceinline__ void ms_clips_commit(MsClips* __restrict__ st, unsigned long long* best, unsigned* arrivals, int* __restrict__ out_tokens) {
    const int tid = (int)threadIdx.x, count = st->count;
    const unsigned last = gridDim.x * gridDim.y - 1;
    __shared__ unsigned arrival;
    if (tid == 0) arrival = atomicInc(arrivals, last);
    __syncthreads();
    if (arrival != last) return;
    __threadfence();

    __shared__ int rows[MS_MAX_CLIPS], tokens[MS_MAX_CLIPS];
    if (tid < count) {
        rows[tid] = st->row[tid];
        tokens[tid] = (int)~(unsigned)atomicExch(best + tid, 0ull);
    }
    __syncthreads();
    if (tid) return;
    const int pos = st->s.pos, eos = st->s.eos_id, stride = st->s.max_cache_len;
    const bool full = pos + 1 >= st->s.max_tokens || pos + 1 >= stride;
    int left = 0;
    for (int i = 0; i < count; ++i) {
        out_tokens[(size_t)rows[i] * stride + pos] = tokens[i];
        st->length[rows[i]] = pos + 1;
        if (full || tokens[i] == eos) continue;
        st->row[left] = rows[i];
        st->token[left++] = tokens[i];
    }
    st->s.pos = pos + 1;
    st->count = left;
    st->s.done = left == 0;
}

// Greedy LM head. A block scores MS_PICK_ROWS tokens for G places; the last one to finish commits the step for all clips.
// Grid (places / G, ceil(N / MS_PICK_ROWS)), block 128, 4 G K bytes of shared memory.
template <int G>
__device__ __forceinline__ void ms_clips_pick(
    MsClips* __restrict__ st, const float* __restrict__ x_in, const __half* __restrict__ W, const float* __restrict__ ln_w,
    unsigned long long* best, unsigned* arrivals, int* __restrict__ out_tokens, MsDecGemvParams p, float* xs)
{
    constexpr int OWN = G / 8 ? G / 8 : 1; // sums per lane
    const int K = p.K, tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, first = (int)blockIdx.x * G;
    const int start = (int)blockIdx.y * MS_PICK_ROWS + warp * 4, mine = lane * G / 8 % 4;
    __shared__ MsPick of_warp[4][G];
    MsRow<2> next[4];
    MsNorms<G> input;
    const int count = st->count;
    #pragma unroll
    for (int n = 0; n < 4; ++n) if (start + n < p.N) next[n].load(W + (size_t)(start + n) * K, K);
    input.load(x_in + (size_t)first * K, ln_w, K);
    if (!count) return;
    if (first < count) {
        input.apply(xs, K);
        MsPick pick = { -INFINITY, 0 };
        for (int at = 0; at < MS_PICK_ROWS; at += 16) {
            const int r = start + at;
            MsRow<2> row[4] = { next[0], next[1], next[2], next[3] };
            #pragma unroll
            for (int n = 0; n < 4; ++n)
                if (at + 16 < MS_PICK_ROWS && r + 16 + n < p.N) next[n].load(W + (size_t)(r + 16 + n) * K, K);
            float v[4 * G] = {};
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                if (lane * 8 + 256 * i < K) ms_four_rows<G>(v, row, i, xs, K, lane * 8 + 256 * i);
            MsSums<4 * G, 16>::of(v);
            #pragma unroll
            for (int j = 0; j < OWN; ++j)
                if (r + mine + j < p.N) pick = ms_better(pick, { v[j], r + mine + j });
        }
        #pragma unroll
        for (int off = 16 / G; off > 0; off >>= 1)
            pick = ms_better(pick, { __shfl_xor_sync(0xffffffffu, pick.value, off), __shfl_xor_sync(0xffffffffu, pick.token, off) });
        if (lane % (32 / G) == 0) of_warp[warp][lane * G / 32] = pick;
        __syncthreads();
        if (tid < G && first + tid < count)
            atomicMax(best + first + tid, ms_rank(ms_better(ms_better(of_warp[0][tid], of_warp[1][tid]), ms_better(of_warp[2][tid], of_warp[3][tid]))));
        __threadfence();
        __syncthreads();
    }
    ms_clips_commit(st, best, arrivals, out_tokens);
}

#define MS_CLIPS_KERNELS(G)                                                                                                       \
extern "C" __global__ void ms_clips_normed_##G(const MsClips* __restrict__ st, const float* __restrict__ x, const __half* __restrict__ W, \
    const float* __restrict__ ln_w, const float* __restrict__ bias, float* __restrict__ out, MsDecGemvParams p)                   \
{                                                                                                                                 \
    extern __shared__ __align__(16) float xs[];                                                                                   \
    ms_clips_normed<G>(st, x, W, ln_w, bias, out, p, xs);                                                                         \
}                                                                                                                                 \
extern "C" __global__ void ms_clips_plain_##G(const MsClips* __restrict__ st, const float* __restrict__ x, const __half* __restrict__ W, \
    const float* __restrict__ bias, float* __restrict__ out, MsDecGemvParams p)                                                   \
{                                                                                                                                 \
    ms_clips_plain<G>(st, x, W, bias, out, p);                                                                                    \
}                                                                                                                                 \
extern "C" __global__ void ms_clips_pick_##G(MsClips* __restrict__ st, const float* __restrict__ x, const __half* __restrict__ W,  \
    const float* __restrict__ ln_w, unsigned long long* best, unsigned* arrivals, int* __restrict__ tokens, MsDecGemvParams p)    \
{                                                                                                                                 \
    extern __shared__ __align__(16) float xs[];                                                                                   \
    ms_clips_pick<G>(st, x, W, ln_w, best, arrivals, tokens, p, xs);                                                              \
}
MS_CLIPS_KERNELS(2)
MS_CLIPS_KERNELS(4)
MS_CLIPS_KERNELS(8)
MS_CLIPS_KERNELS(16)
#undef MS_CLIPS_KERNELS

// Grid (n_heads, places), block 256.
extern "C" __global__ void ms_clips_self_attn(
    const MsClips* __restrict__ st,
    const float* __restrict__ qkv,
    const float* __restrict__ inv_freq,
    float* __restrict__ K_cache,     // [clips, H, max_cache_len, head_dim]
    float* __restrict__ V_cache,
    float* __restrict__ ctx)
{
    const int place = (int)blockIdx.y;
    if (place < st->count) ms_self_attn(&st->s, place, st->row[place], qkv, inv_freq, K_cache, V_cache, nullptr, ctx);
}

// Grid (SPLIT, n_heads, places), block 128.
template <int SPLIT>
__device__ __forceinline__ void ms_clips_cross(
    const MsClips* __restrict__ st, const float* __restrict__ q, const __half2* __restrict__ Kc2, const __half2* __restrict__ Vc2,
    float* partials, unsigned* arrivals, float* __restrict__ ctx)
{
    const int place = (int)blockIdx.z;
    if (place >= st->count) return;
    const int clip = st->row[place];
    const size_t at = (size_t)clip * st->s.n_heads * st->s.T_enc * (st->s.head_dim / 2);
    ms_cross_attn<SPLIT>(&st->s, q, Kc2 + at, Vc2 + at, partials, arrivals, ctx, st->own[clip]);
}

#define MS_CLIPS_CROSS(SPLIT)                                                                                                     \
extern "C" __global__ void ms_clips_cross_##SPLIT(const MsClips* __restrict__ st, const float* __restrict__ q,                    \
    const __half2* __restrict__ Kc2, const __half2* __restrict__ Vc2, float* partials, unsigned* arrivals, float* __restrict__ ctx) \
{                                                                                                                                 \
    ms_clips_cross<SPLIT>(st, q, Kc2, Vc2, partials, arrivals, ctx);                                                              \
}
MS_CLIPS_CROSS(2)
MS_CLIPS_CROSS(4)
MS_CLIPS_CROSS(8)
#undef MS_CLIPS_CROSS

// =========================================================================
// 7. THE PRODUCTS OF SECTION 6 FOR 16 AND 32 PLACES ON THE TENSOR CORES (the width of Tiny)
// =========================================================================
// FP16 weights and FP32 sums. A warp takes tiles of 16 rows x 16 columns of the weights, which lie in memory as its lanes need them, and
// multiplies them with the inputs of 16 places. The past of a clip carries an error on to all its later steps, so an input comes in two
// FP16 parts, its rounded value and the rest.
#define MS_TILE_D 288

// Weights [n, K] in tiles: lane l finds its registers of matrix_b at [row / 16][k / 16][l]. The rows behind the last are zero.
// Grid ceil(n / 16), block 256.
extern "C" __global__ void ms_clips_pack(const __half* __restrict__ w, int n, int K, uint4* __restrict__ out)
{
    const int tid = (int)threadIdx.x, lane = tid & 31, g = lane >> 2, k0 = (lane & 3) * 2, row = (int)blockIdx.x * 16;
    for (int c = tid >> 5; c < K / 16; c += 8) {
        __half v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = row + g + (j & 4) * 2, k = c * 16 + k0 + (j & 1) + (j & 2) * 4;
            v[j] = r < n ? w[(size_t)r * K + k] : __float2half(0.0f);
        }
        out[((size_t)(row / 16) * (K / 16) + c) * 32 + lane] = *reinterpret_cast<const uint4*>(v);
    }
}

typedef tfwmma::fragment<tfwmma::accumulator, 16, 16, 16, float> MsSum16; // [places, rows]

// T tiles of one row of tiles, asked for before the inputs are known.
template <int T>
struct MsTiles {
    tfwmma::fragment<tfwmma::matrix_b, 16, 16, 16, __half, tfwmma::col_major> b[T];
    __device__ __forceinline__ void load(const __half* tiles, size_t at) {
        const uint4* w = reinterpret_cast<const uint4*>(tiles) + at * 32 + (threadIdx.x & 31);
        #pragma unroll
        for (int i = 0; i < T; ++i) {
            const uint4 v = w[i * 32];
            const unsigned u[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half2 h = *reinterpret_cast<const __half2*>(&u[j]);
                b[i].x[2 * j] = __low2half(h);
                b[i].x[2 * j + 1] = __high2half(h);
            }
        }
    }
    // xs: the inputs of 16 places from the first column of the tiles on, `width` from one place to the next
    __device__ __forceinline__ void add(MsSum16& c, const __half* xs, int width) const {
        #pragma unroll
        for (int i = 0; i < T; ++i) {
            tfwmma::fragment<tfwmma::matrix_a, 16, 16, 16, __half, tfwmma::row_major> a;
            tfwmma::load_matrix_sync(a, xs + 16 * i, width);
            tfwmma::mma_sync(c, a, b[i], c);
        }
    }
};

// The inputs [16, K] of 16 places in FP16, behind the norm of MsNorms if NORM. REST: what the rounding takes away follows as 16 more rows.
// Block 256, 16 lanes per place.
template <int K, bool NORM, bool REST>
__device__ __forceinline__ void ms_clips_inputs(__half* xs, int width, const float* __restrict__ x_in, const float* __restrict__ gain)
{
    constexpr int N = (K + 63) / 64, EACH = 6;
    const int tid = (int)threadIdx.x, g = tid >> 4, k0 = (tid & 15) * 4;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    static_assert(!NORM || N <= EACH, "the norm needs all inputs at once");
    x_in += (size_t)g * K;
    xs += g * width;
    #pragma unroll
    for (int from = 0; from < N; from += EACH) {
        float4 v[EACH], w[EACH];
        #pragma unroll
        for (int n = 0; n < EACH; ++n) {
            const int k = k0 + 64 * (from + n);
            v[n] = k < K ? *reinterpret_cast<const float4*>(x_in + k) : zero;
            if (NORM) w[n] = k < K ? *reinterpret_cast<const float4*>(gain + k) : zero;
        }
        if (NORM) {
            float sum = 0.0f, squares = 0.0f;
            #pragma unroll
            for (int n = 0; n < EACH; ++n) {
                sum += v[n].x + v[n].y + v[n].z + v[n].w;
                squares += dot4(v[n], v[n]);
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
                squares += __shfl_xor_sync(0xffffffffu, squares, off);
            }
            const float mean = sum / (float)K, by = rsqrtf(fmaxf(squares / (float)K - mean * mean, 0.0f) + 1e-5f);
            #pragma unroll
            for (int n = 0; n < EACH; ++n)
                v[n] = make_float4((v[n].x - mean) * by * w[n].x, (v[n].y - mean) * by * w[n].y, (v[n].z - mean) * by * w[n].z, (v[n].w - mean) * by * w[n].w);
        }
        #pragma unroll
        for (int n = 0; n < EACH; ++n) {
            const int k = k0 + 64 * (from + n);
            if (k >= K) continue;
            const uint2 near = make_uint2(tf_pack_f32x2_to_f16x2(v[n].x, v[n].y), tf_pack_f32x2_to_f16x2(v[n].z, v[n].w));
            *reinterpret_cast<uint2*>(xs + k) = near;
            if (REST) {
                const float4 r = tf_half4_u2_to_float4(near);
                tf_store_float4_as_half4(xs + 16 * width + k, make_float4(v[n].x - r.x, v[n].y - r.y, v[n].z - r.z, v[n].w - r.w));
            }
        }
    }
}

// Product with N rows of weights. A block takes 8 / PARTS rows of tiles, each in PARTS pieces along K; GATED: half of them for the gates of
// a SwiGLU, which are the rows from N on, N a multiple of 16. ADD: to what is there. Grid (places / 16, rows of tiles / those of a block), block 256.
template <int K, int PARTS, bool NORM, bool GATED, bool ADD>
__device__ __forceinline__ void ms_clips_product(
    const MsClips* __restrict__ st, const float* __restrict__ x_in, const __half* __restrict__ W, const float* __restrict__ ln_w,
    const float* __restrict__ bias, float* __restrict__ out, int N)
{
    constexpr int T = K / 16 / PARTS, UNITS = 8 / PARTS / (GATED ? 2 : 1), WIDTH = K + 8; // the eight keep the rows of a tile in different banks
    constexpr bool REST = K == MS_TILE_D; // the inputs of K = 4 D would take 74 KB of shared memory in two parts
    static_assert(K == T * 16 * PARTS, "whole tiles");
    static_assert(16 * WIDTH * 2 >= 8 * 256 * 4, "the sums take the place of the inputs");
    __shared__ __align__(16) __half xs[(REST ? 32 : 16) * WIDTH];
    const int tid = (int)threadIdx.x, warp = tid >> 5, part = warp % PARTS, unit = warp / PARTS % UNITS;
    const int first = (int)blockIdx.x * 16, base = (int)blockIdx.y * UNITS, count = st->count;
    if (first >= count) return;
    MsTiles<T> tiles;
    const int row = min(base + unit, (N + 15) / 16 - 1) + (GATED && warp >= 4 ? N / 16 : 0);
    tiles.load(W, (size_t)row * (K / 16) + part * T);
    ms_clips_inputs<K, NORM, REST>(xs, WIDTH, x_in + (size_t)first * K, ln_w);
    MsSum16 c;
    tfwmma::fill_fragment(c, 0.0f);
    __syncthreads();
    tiles.add(c, xs + part * T * 16, WIDTH);
    if (REST) tiles.add(c, xs + 16 * WIDTH + part * T * 16, WIDTH);
    __syncthreads();
    float* sums = reinterpret_cast<float*>(xs);
    tfwmma::store_matrix_sync(sums + warp * 256, c, 16, tfwmma::mem_row_major);
    __syncthreads();
    const int place = first + (tid >> 4);
    if (place >= count) return;
    const auto total = [&](int n) {
        float v = 0.0f;
        #pragma unroll
        for (int i = 0; i < PARTS; ++i) v += sums[(n * PARTS + i) * 256 + tid];
        return v;
    };
    float* to = out + (size_t)place * N;
    #pragma unroll
    for (int n = 0; n < UNITS; ++n) {
        const int r = (base + n) * 16 + (tid & 15);
        if (r >= N) break;
        if (GATED) {
            to[r] = ms_siluf(total(UNITS + n) + bias[N + r]) * (total(n) + bias[r]);
        } else {
            const float v = total(n) + (bias ? bias[r] : 0.0f);
            to[r] = ADD ? to[r] + v : v;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) ms_clips_normed_mma(const MsClips* __restrict__ st, const float* __restrict__ x, const __half* __restrict__ W,
    const float* __restrict__ ln_w, const float* __restrict__ bias, float* __restrict__ out, int N)
{
    ms_clips_product<MS_TILE_D, 2, true, false, false>(st, x, W, ln_w, bias, out, N);
}

extern "C" __global__ void __launch_bounds__(256) ms_clips_gated_mma(const MsClips* __restrict__ st, const float* __restrict__ x, const __half* __restrict__ W,
    const float* __restrict__ ln_w, const float* __restrict__ bias, float* __restrict__ out, int N)
{
    ms_clips_product<MS_TILE_D, 2, true, true, false>(st, x, W, ln_w, bias, out, N);
}

extern "C" __global__ void __launch_bounds__(256) ms_clips_plain_mma(const MsClips* __restrict__ st, const float* __restrict__ x, const __half* __restrict__ W,
    const float* __restrict__ ln_w, const float* __restrict__ bias, float* __restrict__ out, int N)
{
    ms_clips_product<MS_TILE_D, 2, false, false, true>(st, x, W, ln_w, bias, out, N);
}

extern "C" __global__ void __launch_bounds__(256) ms_clips_down_mma(const MsClips* __restrict__ st, const float* __restrict__ x, const __half* __restrict__ W,
    const float* __restrict__ ln_w, const float* __restrict__ bias, float* __restrict__ out, int N)
{
    ms_clips_product<4 * MS_TILE_D, 8, false, false, true>(st, x, W, ln_w, bias, out, N);
}

// Greedy LM head for G places, 16 or 32: a block reads its 256 rows of weights once for all of them. No later step sees an error of the
// scores, so the rounded inputs do.
// Grid (1, ceil(N / 256)), block 256.
template <int G>
__device__ __forceinline__ void ms_clips_pick_tiles(
    MsClips* __restrict__ st, const float* __restrict__ x_in, const __half* __restrict__ W, const float* __restrict__ ln_w,
    unsigned long long* best, unsigned* arrivals, int* __restrict__ out_tokens, int N)
{
    constexpr int K = MS_TILE_D, HALF = K / 32, WIDTH = K + 8, ROUNDS = 2, GROUPS = G / 16;
    __shared__ __align__(16) __half xs[G * WIDTH];
    __shared__ MsPick of_warp[8][G];
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, count = st->count;
    if (!count) return;
    // The last rows may come more than once.
    const auto row = [&](int round) { return min(((int)blockIdx.y * ROUNDS + round) * 8 + warp, (N + 15) / 16 - 1); };
    MsTiles<HALF> tiles[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) tiles[h].load(W, (size_t)row(0) * (K / 16) + h * HALF);
    #pragma unroll
    for (int q = 0; q < GROUPS; ++q) ms_clips_inputs<K, true, false>(xs + q * 16 * WIDTH, WIDTH, x_in + (size_t)q * 16 * K, ln_w);
    MsPick pick[GROUPS][2]; // a lane has sums of two places in each group
    #pragma unroll
    for (int q = 0; q < GROUPS; ++q) pick[q][0] = pick[q][1] = { -INFINITY, 0 };
    __syncthreads();
    #pragma unroll
    for (int round = 0; round < ROUNDS; ++round) {
        MsSum16 c[GROUPS];
        #pragma unroll
        for (int q = 0; q < GROUPS; ++q) tfwmma::fill_fragment(c[q], 0.0f);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int q = 0; q < GROUPS; ++q) tiles[h].add(c[q], xs + q * 16 * WIDTH + h * HALF * 16, WIDTH);
            if (round + 1 < ROUNDS) tiles[h].load(W, (size_t)row(round + 1) * (K / 16) + h * HALF);
        }
        #pragma unroll
        for (int q = 0; q < GROUPS; ++q) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) { // value j: place lane / 4 + 8 (j / 2 % 2), row 2 (lane % 4) + j % 2 + 8 (j / 4)
                const int r = row(round) * 16 + 2 * (lane & 3) + (j & 1) + 8 * (j >> 2);
                if (r < N) pick[q][j >> 1 & 1] = ms_better(pick[q][j >> 1 & 1], { c[q].x[j], r });
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < GROUPS; ++q) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            MsPick p = pick[q][e];
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1)
                p = ms_better(p, { __shfl_xor_sync(0xffffffffu, p.value, off), __shfl_xor_sync(0xffffffffu, p.token, off) });
            if ((lane & 3) == 0) of_warp[warp][16 * q + 8 * e + (lane >> 2)] = p;
        }
    }
    __syncthreads();
    if (tid < G && tid < count) {
        MsPick p = of_warp[0][tid];
        #pragma unroll
        for (int w = 1; w < 8; ++w) p = ms_better(p, of_warp[w][tid]);
        atomicMax(best + tid, ms_rank(p));
    }
    __threadfence();
    __syncthreads();
    ms_clips_commit(st, best, arrivals, out_tokens);
}

extern "C" __global__ void __launch_bounds__(256) ms_clips_pick_mma_16(MsClips* __restrict__ st, const float* __restrict__ x, const __half* __restrict__ W,
    const float* __restrict__ ln_w, unsigned long long* best, unsigned* arrivals, int* __restrict__ tokens, int N)
{
    ms_clips_pick_tiles<16>(st, x, W, ln_w, best, arrivals, tokens, N);
}

extern "C" __global__ void __launch_bounds__(256) ms_clips_pick_mma_32(MsClips* __restrict__ st, const float* __restrict__ x, const __half* __restrict__ W,
    const float* __restrict__ ln_w, unsigned long long* best, unsigned* arrivals, int* __restrict__ tokens, int N)
{
    ms_clips_pick_tiles<32>(st, x, W, ln_w, best, arrivals, tokens, N);
}
