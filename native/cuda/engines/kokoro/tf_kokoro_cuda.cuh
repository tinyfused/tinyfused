// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Kokoro-82M Model-Specific Kernel Suite (NVRTC-compiled)
// Assumes tf_cuda_common.cuh + tf_cuda_conv1d.cuh are available on NVRTC include path or prepended.
#pragma once
#ifndef TF_CUDA_STRICT_IEEE
#define TF_CUDA_STRICT_IEEE 1
#endif
#include "tf_cuda_common.cuh"
#include "tf_cuda_conv1d.cuh"

struct StyleSlotDesc {
    unsigned long long fc_w_off;
    unsigned long long fc_b_off;
    unsigned long long gp1_off;
    unsigned long long beta_off;
    int C;
    int use_pred_style; // 1 = ref_s[128..255], 0 = ref_s[0..127]
};

// =========================================================================
// 0. GPU STYLE PRE-FOLDING & PRED_DUR (100% CUDA-Graph safe, 0 host mmap!)
// =========================================================================
// Grid: (n_slots, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void kk_prefold_styles_f32(
    const unsigned char* __restrict__ w_base,
    const float* __restrict__ ref_s, // [256]
    const StyleSlotDesc* __restrict__ slots,
    unsigned char* __restrict__ style_folded,
    unsigned long long style_pred_off,
    int n_slots)
{
    int sid = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (sid == 0 && tid < 128) {
        reinterpret_cast<float*>(style_folded + style_pred_off)[tid] = ref_s[128 + tid];
    }
    if (sid >= n_slots) return;

    StyleSlotDesc sl = slots[sid];
    const float* s = sl.use_pred_style ? (ref_s + 128) : ref_s;
    const float* W = reinterpret_cast<const float*>(w_base + sl.fc_w_off);
    const float* B = reinterpret_cast<const float*>(w_base + sl.fc_b_off);
    float* gp1  = reinterpret_cast<float*>(style_folded + sl.gp1_off);
    float* beta = reinterpret_cast<float*>(style_folded + sl.beta_off);
    int C = sl.C;

    __shared__ float s_vec[128];
    if (tid < 128) s_vec[tid] = s[tid];
    __syncthreads();

    for (int r = tid; r < C; r += (int)blockDim.x) {
        const float* wr0 = W + (size_t)r * 128;
        const float* wr1 = W + (size_t)(C + r) * 128;
        float a0 = B[r];
        float a1 = B[C + r];
        #pragma unroll 4
        for (int k = 0; k < 128; k += 4) {
            float4 sv = *reinterpret_cast<const float4*>(s_vec + k);
            float4 w0 = *reinterpret_cast<const float4*>(wr0 + k);
            float4 w1 = *reinterpret_cast<const float4*>(wr1 + k);
            a0 += tf_dot4(w0, sv);
            a1 += tf_dot4(w1, sv);
        }
        gp1[r]  = 1.0f + a0;
        beta[r] = a1;
    }
}

// Compute exact pred_dur on GPU using IEEE round-half-to-even (rintf == torch.round!)
extern "C" __global__ void kk_compute_pred_dur_f32(
    const float* __restrict__ dur_logits, // [T_ph, 50]
    const float* __restrict__ dur_bias,   // [50]
    const float* __restrict__ speed_ptr,  // [1] device scalar
    int* __restrict__ out_dur,            // [T_ph]
    int T_ph)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= T_ph) return;
    const float* row = dur_logits + (size_t)i * 50;
    float s = 0.0f;
    for (int k = 0; k < 50; ++k) {
        float v = row[k] + dur_bias[k];
        s += tf_sigmoidf(v);
    }
    float spd = speed_ptr[0];
    int d = (int)rintf(s / spd);
    out_dur[i] = (d < 1) ? 1 : d;
}

// =========================================================================
// 1. ALBERT FRONTEND (Pure FP32 — exact pred_dur integers!)
// =========================================================================
// Grid: (T, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void kk_albert_embed_ln_f32(
    const int* __restrict__ input_ids,
    const float* __restrict__ word_emb, // [178, 128]
    const float* __restrict__ pos_emb,  // [512, 128] (with token_type[0] folded)
    const float* __restrict__ ln_w,     // [128]
    const float* __restrict__ ln_b,     // [128]
    float* __restrict__ out,            // [T, 128]
    int T, float eps)
{
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= T) return;
    int id = input_ids[t];
    float v = word_emb[id * 128 + tid] + pos_emb[t * 128 + tid];

    __shared__ float s_sum[4];
    __shared__ float s_sum2[4];
    float ss = tf_warp_sum(v);
    int wid = tid >> 5;
    if ((tid & 31) == 0) s_sum[wid] = ss;
    __syncthreads();
    float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f);

    float d = v - mean;
    float ss2 = tf_warp_sum(d * d);
    if ((tid & 31) == 0) s_sum2[wid] = ss2;
    __syncthreads();
    float var = (s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3]) * (1.0f / 128.0f);
    float inv = rsqrtf(var + eps);

    out[t * 128 + tid] = d * inv * ln_w[tid] + ln_b[tid];
}

extern "C" __global__ void kk_add_bias_f32(
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int M, int N)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int r = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= N || r >= M) return;
    Y[(size_t)r * N + c] += bias[c];
}

// Albert NewGELUActivation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
extern "C" __global__ void kk_add_bias_gelu_new_f32(
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int M, int N)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int r = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= N || r >= M) return;
    float x = Y[(size_t)r * N + c] + bias[c];
    float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    Y[(size_t)r * N + c] = 0.5f * x * (1.0f + tf_tanhf(inner));
}

// Fused residual + bias + LayerNorm (FP32)
// Grid: (T, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void kk_res_bias_ln_f32(
    const float* __restrict__ res,
    const float* __restrict__ proj,
    const float* __restrict__ proj_b,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float* __restrict__ out,
    int T, int D, float eps)
{
    int row = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    if (row >= T) return;

    int base = row * D;
    float s = 0.0f;
    for (int d = tid; d < D; d += tpg) {
        float v = res[base + d] + proj[base + d] + proj_b[d];
        out[base + d] = v;
        s += v;
    }
    __shared__ float s_m[32];
    __shared__ float s_v[32];
    s = tf_warp_sum(s);
    int wid = tid >> 5;
    if ((tid & 31) == 0) s_m[wid] = s;
    __syncthreads();
    int nsg = tpg >> 5;
    float total = 0.0f;
    for (int j = 0; j < nsg; ++j) total += s_m[j];
    float mean = total / (float)D;

    float s2 = 0.0f;
    for (int d = tid; d < D; d += tpg) {
        float diff = out[base + d] - mean;
        s2 = fmaf(diff, diff, s2);
    }
    s2 = tf_warp_sum(s2);
    if ((tid & 31) == 0) s_v[wid] = s2;
    __syncthreads();
    float total2 = 0.0f;
    for (int j = 0; j < nsg; ++j) total2 += s_v[j];
    float inv = rsqrtf(fmaxf(total2 / (float)D, 0.0f) + eps);

    for (int d = tid; d < D; d += tpg) {
        out[base + d] = (out[base + d] - mean) * inv * ln_w[d] + ln_b[d];
    }
}

// 1-warp-per-(qt, head) zero-barrier online softmax attention for Albert (H=12, Dh=64)
// Grid: (T, 12, 1), Block: (32, 1, 1)
extern "C" __global__ void kk_albert_attn_f32(
    const float* __restrict__ qkv,   // [T, 2304]
    const float* __restrict__ qkv_b, // [2304]
    float* __restrict__ ctx,         // [T, 768]
    int T)
{
    int qt = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    int lane = (int)threadIdx.x;
    if (qt >= T || h >= 12) return;

    int d0 = h * 64 + lane;
    int d1 = d0 + 32;
    float q0 = qkv[(size_t)qt * 2304 + d0] + qkv_b[d0];
    float q1 = qkv[(size_t)qt * 2304 + d1] + qkv_b[d1];
    float kb0 = qkv_b[768 + d0], kb1 = qkv_b[768 + d1];
    float vb0 = qkv_b[1536 + d0], vb1 = qkv_b[1536 + d1];

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (int kt = 0; kt < T; ++kt) {
        const float* row = qkv + (size_t)kt * 2304;
        float k0 = row[768 + d0] + kb0;
        float k1 = row[768 + d1] + kb1;
        float score = tf_warp_sum(fmaf(q0, k0, q1 * k1)) * 0.125f; // 1/sqrt(64)

        float new_m = fmaxf(m_val, score);
        float alpha = expf(tf_clampf(m_val - new_m, -80.0f, 0.0f));
        float w = expf(tf_clampf(score - new_m, -80.0f, 0.0f));
        l_val = fmaf(l_val, alpha, w);
        float v0 = row[1536 + d0] + vb0;
        float v1 = row[1536 + d1] + vb1;
        acc0 = fmaf(acc0, alpha, w * v0);
        acc1 = fmaf(acc1, alpha, w * v1);
        m_val = new_m;
    }

    float inv_l = 1.0f / l_val;
    ctx[(size_t)qt * 768 + d0] = acc0 * inv_l;
    ctx[(size_t)qt * 768 + d1] = acc1 * inv_l;
}

// =========================================================================
// 2. TEXT ENCODER & PROSODY PREDICTOR HELPERS (FP32)
// =========================================================================
extern "C" __global__ void kk_tenc_embed_f32(
    const int* __restrict__ input_ids,
    const float* __restrict__ emb, // [178, 512]
    float* __restrict__ out,       // [T, 512]
    int T)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= 512 || t >= T) return;
    out[(size_t)t * 512 + c] = emb[input_ids[t] * 512 + c];
}

// Fused LayerNorm(512, eps=1e-5) + LeakyReLU(0.2) in-place for TextEncoder CNN
// Grid: (T, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void kk_ln_lrelu_inplace_f32(
    float* __restrict__ X,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    int T, int D, float eps)
{
    int row = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    if (row >= T) return;
    int base = row * D;
    float s = 0.0f;
    for (int d = tid; d < D; d += tpg) s += X[base + d];
    __shared__ float s_m[32];
    __shared__ float s_v[32];
    s = tf_warp_sum(s);
    int wid = tid >> 5;
    if ((tid & 31) == 0) s_m[wid] = s;
    __syncthreads();
    int nsg = tpg >> 5;
    float tot = 0.0f;
    for (int j = 0; j < nsg; ++j) tot += s_m[j];
    float mean = tot / (float)D;

    float s2 = 0.0f;
    for (int d = tid; d < D; d += tpg) {
        float diff = X[base + d] - mean;
        s2 = fmaf(diff, diff, s2);
    }
    s2 = tf_warp_sum(s2);
    if ((tid & 31) == 0) s_v[wid] = s2;
    __syncthreads();
    float tot2 = 0.0f;
    for (int j = 0; j < nsg; ++j) tot2 += s_v[j];
    float inv = rsqrtf(fmaxf(tot2 / (float)D, 0.0f) + eps);

    for (int d = tid; d < D; d += tpg) {
        float y = (X[base + d] - mean) * inv * gamma[d] + beta[d];
        X[base + d] = (y >= 0.0f) ? y : (y * 0.2f);
    }
}

extern "C" __global__ void kk_concat_style_f32(
    const float* __restrict__ X,
    const float* __restrict__ style,
    float* __restrict__ out,
    int T)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= 640 || t >= T) return;
    out[(size_t)t * 640 + c] = (c < 512) ? X[(size_t)t * 512 + c] : style[c - 512];
}

// Fused AdaLayerNorm(512, eps=1e-5) + concat style[128] -> out[T, 640]
// Grid: (T, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void kk_adaln_concat_style_f32(
    const float* __restrict__ X,
    const float* __restrict__ gamma_p1,
    const float* __restrict__ beta,
    const float* __restrict__ style,
    float* __restrict__ out,
    int T, float eps)
{
    int row = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    if (row >= T) return;
    int base_in = row * 512;
    int base_out = row * 640;
    float s = 0.0f;
    for (int d = tid; d < 512; d += tpg) s += X[base_in + d];
    __shared__ float s_m[32];
    __shared__ float s_v[32];
    s = tf_warp_sum(s);
    int wid = tid >> 5;
    if ((tid & 31) == 0) s_m[wid] = s;
    __syncthreads();
    int nsg = tpg >> 5;
    float tot = 0.0f;
    for (int j = 0; j < nsg; ++j) tot += s_m[j];
    float mean = tot * (1.0f / 512.0f);

    float s2 = 0.0f;
    for (int d = tid; d < 512; d += tpg) {
        float diff = X[base_in + d] - mean;
        s2 = fmaf(diff, diff, s2);
    }
    s2 = tf_warp_sum(s2);
    if ((tid & 31) == 0) s_v[wid] = s2;
    __syncthreads();
    float tot2 = 0.0f;
    for (int j = 0; j < nsg; ++j) tot2 += s_v[j];
    float inv = rsqrtf(fmaxf(tot2 * (1.0f / 512.0f), 0.0f) + eps);

    for (int d = tid; d < 512; d += tpg) {
        out[base_out + d] = (X[base_in + d] - mean) * inv * gamma_p1[d] + beta[d];
    }
    if (tid < 128) {
        out[base_out + 512 + tid] = style[tid];
    }
}

extern "C" __global__ void kk_align_gather_f32(
    const float* __restrict__ src,
    const int* __restrict__ aln_idx,
    float* __restrict__ dst,
    int T_aln, int C)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int j = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= C || j >= T_aln) return;
    int i = aln_idx[j];
    dst[(size_t)j * C + c] = src[(size_t)i * C + c];
}

extern "C" __global__ void kk_upsample2_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int T_in, int C)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= C || t >= 2 * T_in) return;
    dst[(size_t)t * C + c] = src[(size_t)(t >> 1) * C + c];
}

extern "C" __global__ void kk_upsample2_pad_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int T_in, int C, int C_pad)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= C_pad || t >= 2 * T_in) return;
    dst[(size_t)t * C_pad + c] = (c < C) ? __float2half_rn(src[(size_t)(t >> 1) * C + c]) : __float2half_rn(0.0f);
}

extern "C" __global__ void kk_pad_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int T_in, int C, int C_pad)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= C_pad || t >= T_in) return;
    dst[(size_t)t * C_pad + c] = (c < C) ? __float2half_rn(src[(size_t)t * C + c]) : __float2half_rn(0.0f);
}

extern "C" __global__ void kk_res_add_rsqrt2_f32(
    float* __restrict__ a,
    const float* __restrict__ b,
    int N)
{
    int gid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (gid < N) a[gid] = (a[gid] + b[gid]) * 0.7071067811865475f;
}

// Both directions of an LSTM layer with 256 units each. Eight blocks take 32 units of one direction each, so the
// recurrent weights stay in registers: sixteen lanes share a unit, and each holds the weights of the four gates
// (i, f, g, o) for 16 of the 256 inputs. The lanes take turns by four inputs, which keeps their loads from shared memory
// free of bank conflicts. A block publishes its new states with the number of the step in the same
// 64-bit word, and the readers wait for that number. This takes one trip through L2 instead of a barrier and a read.
// Two buffers are enough: a block cannot finish step s + 1 before every block has read step s.
// Grid 16, a cooperative launch. `states` holds [2][2][256] words and a count of finished blocks. All are zero between
// launches: the last block to finish clears them, which costs less than a memset in a CUDA graph.
extern "C" __global__ void __launch_bounds__(512, 1) kk_bilstm(
    const float* __restrict__ gates, // [T, 2048] input part of the gates without bias
    const float* __restrict__ bias,  // [2048]
    const float* __restrict__ W_hh,  // [2, 256 inputs, 1024 gates]
    float* __restrict__ out,         // [T, 512]
    unsigned long long* states, int T)
{
    __shared__ __align__(16) float h[2][256];
    const int tid = threadIdx.x, lane = tid & 31, dir = blockIdx.x & 1;
    const int unit = (blockIdx.x >> 1) * 32 + tid / 16, sub = lane & 15, gate = lane & 3;
    float w[4][16];
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        #pragma unroll
        for (int g = 0; g < 4; ++g) w[g][j] = W_hh[(size_t)(dir * 256 + (j / 4 * 16 + sub) * 4 + j % 4) * 1024 + g * 256 + unit];
    const float* gx = gates + dir * 1024 + gate * 256 + unit;
    const float offset = bias[dir * 1024 + gate * 256 + unit];
    volatile unsigned long long* shared = states + dir * 512;
    auto row = [&](int step) { return (size_t)(dir ? T - 1 - step : step); };
    float input = gx[row(0) * 2048], cell = 0.0f;
    for (int step = 0; step < T; ++step) {
        const float next = step + 1 < T ? gx[row(step + 1) * 2048] : 0.0f;  // arrives while this step computes
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (step) {
            const float4* in = reinterpret_cast<const float4*>(h[(step - 1) & 1]) + sub;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 v = in[j * 16];
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    s[g] = fmaf(w[g][4 * j], v.x, s[g]);
                    s[g] = fmaf(w[g][4 * j + 1], v.y, s[g]);
                    s[g] = fmaf(w[g][4 * j + 2], v.z, s[g]);
                    s[g] = fmaf(w[g][4 * j + 3], v.w, s[g]);
                }
            }
            // Halve gates and lanes together: a lane keeps the gate of its two low bits. Then add the groups of four.
            const bool high = lane & 2, odd = lane & 1;
            s[0] = (high ? s[2] : s[0]) + __shfl_xor_sync(0xffffffffu, high ? s[0] : s[2], 2);
            s[1] = (high ? s[3] : s[1]) + __shfl_xor_sync(0xffffffffu, high ? s[1] : s[3], 2);
            s[0] = (odd ? s[1] : s[0]) + __shfl_xor_sync(0xffffffffu, odd ? s[0] : s[1], 1);
            s[0] += __shfl_xor_sync(0xffffffffu, s[0], 4);
            s[0] += __shfl_xor_sync(0xffffffffu, s[0], 8);
        }
        const float a = s[0] + input + offset;
        const float v = gate == 2 ? tf_tanhf(a) : tf_sigmoidf(a);
        const int group = lane & ~3;
        const float gi = __shfl_sync(0xffffffffu, v, group), gf = __shfl_sync(0xffffffffu, v, group + 1);
        const float gg = __shfl_sync(0xffffffffu, v, group + 2), go = __shfl_sync(0xffffffffu, v, group + 3);
        cell = fmaf(gf, cell, gi * gg);
        const float state = go * tf_tanhf(cell);
        if (sub == 0) {
            out[row(step) * 512 + dir * 256 + unit] = state;
            shared[(step & 1) * 256 + unit] = (unsigned long long)(step + 1) << 32 | __float_as_uint(state);
        }
        if (tid < 256 && step + 1 < T) {
            unsigned long long word;
            do word = shared[(step & 1) * 256 + tid]; while ((int)(word >> 32) != step + 1);
            h[step & 1][tid] = __uint_as_float((unsigned)word);
        }
        __syncthreads();
        input = next;
    }
    __shared__ bool last;
    if (tid == 0) last = atomicAdd(reinterpret_cast<unsigned*>(states + 1024), 1u) + 1 == gridDim.x;
    __syncthreads();
    if (last) {
        states[tid] = states[512 + tid] = 0;
        if (tid == 0) states[1024] = 0;
    }
}

// Lays the input rows under the taps of every output row side by side, with zeros outside the input:
// out[rows, taps * C]. C is even.
extern "C" __global__ void kk_windows(
    const float2* __restrict__ x, float2* __restrict__ out, int T, int rows, int C, int taps, int stride, int pad)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x, half = C / 2, row = i / (taps * half), rest = i % (taps * half);
    if (row >= rows) return;
    const int t = row * stride - pad + rest / half;
    out[i] = t >= 0 && t < T ? x[(size_t)t * half + rest % half] : make_float2(0.0f, 0.0f);
}

// =========================================================================
// 3. DECODER CONCATENATION HELPERS
// =========================================================================
extern "C" __global__ void kk_concat_dec_encode_f32(
    const float* __restrict__ asr,
    const float* __restrict__ f0d,
    const float* __restrict__ nd,
    float* __restrict__ out,
    int T)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= 514 || t >= T) return;
    float v;
    if (c < 512) v = asr[(size_t)t * 512 + c];
    else if (c == 512) v = f0d[t];
    else v = nd[t];
    out[(size_t)t * 514 + c] = v;
}

extern "C" __global__ void kk_concat_dec_decode_f32(
    const float* __restrict__ x,
    const float* __restrict__ asr_res,
    const float* __restrict__ f0d,
    const float* __restrict__ nd,
    float* __restrict__ out,
    int T)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= 1090 || t >= T) return;
    float v;
    if (c < 1024) v = x[(size_t)t * 1024 + c];
    else if (c < 1088) v = asr_res[(size_t)t * 64 + (c - 1024)];
    else if (c == 1088) v = f0d[t];
    else v = nd[t];
    out[(size_t)t * 1090 + c] = v;
}

// LayerNorm for the three 512-wide DurationEncoder states on L4.
// Each lane owns four consecutive features, so partials at each merge
// have equal counts. Keep the same FP32 rounding when combining moments.
struct KkMoments { float mean, m2; };

__device__ __forceinline__ KkMoments kk_join(KkMoments a, KkMoments b, float half_count) {
    float diff = __fsub_rn(b.mean, a.mean);
    float term = __fmul_rn(__fmul_rn(diff, diff), half_count);
    return {__fmul_rn(__fadd_rn(a.mean, b.mean), 0.5f),
            __fadd_rn(__fadd_rn(a.m2, b.m2), term)};
}

extern "C" __global__ void kk_pitch_duration_norm(
    const float* x, const float* affine, const float* style, float* out)
{
    const int row = blockIdx.x, tid = threadIdx.x;
    const int lane = tid % 32, warp = tid / 32;
    const float* src = x + row * 512 + tid * 4;
    KkMoments a{src[0], 0.f};
    #pragma unroll
    for (int j = 1; j < 4; ++j) {
        float d = __fsub_rn(src[j], a.mean);
        a.mean = __fmaf_rn(d, 1.f / (j + 1), a.mean);
        a.m2 = __fmaf_rn(d, __fsub_rn(src[j], a.mean), a.m2);
    }
    #pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        KkMoments b{__shfl_down_sync(0xffffffffu, a.mean, step),
                    __shfl_down_sync(0xffffffffu, a.m2, step)};
        a = kk_join(a, b, (float)(32 / step));
    }
    __shared__ KkMoments partial[4];
    __shared__ float mean, inv;
    if (!lane) partial[warp] = a;
    __syncthreads();
    if (!tid) {
        KkMoments v = kk_join(kk_join(partial[0], partial[2], 64.f),
                              kk_join(partial[1], partial[3], 64.f), 128.f);
        mean = v.mean;
        inv = rsqrtf(__fadd_rn(__fmul_rn(v.m2, 1.f/512.f), 1.e-5f));
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = tid*4+j;
        float z = __fmul_rn(__fsub_rn(src[j], mean), inv);
        out[row*640+c] = __fadd_rn(__fmul_rn(z, __fadd_rn(1.f, affine[c])), affine[512+c]);
    }
    out[row*640+512+tid] = style[tid];
}

// Opt-in pitch normalization. Transpose time-major input to the layout
// used by cuDNN. Preserve KModel's explicit identity affine transform.
extern "C" __global__ void kk_pitch_norm_pack(
    const float* x, float* channels_first, float* ones, float* zeros, int T, int C)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < C) { ones[i] = 1.f; zeros[i] = 0.f; }
    if (i < T*C) channels_first[(i % C) * T + i / C] = x[i];
}

extern "C" __global__ void kk_pitch_norm_apply(
    const float* z, const float* style, float* out, int T, int C, unsigned* launches)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i == 0) atomicAdd(launches + 2, 1u);
    if (i >= T*C) return;
    int c = i % C;
    float scaled = __fmul_rn(__fadd_rn(1.f, style[c]), z[c * T + i / C]);
    float v = __fadd_rn(scaled, style[C+c]);
    out[i] = v >= 0.f ? v : 0.2f*v;
}

// The opt-in F0 cuDNN paths transpose time-major activations and
// [tap, output, input] filters to NCHW and KCRS. Bias is applied last.
extern "C" __global__ void kk_pitch_pack_nchw(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ x_nchw, float* __restrict__ w_kcrs,
    int frames, int ci, int co, int taps)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < frames * ci)
        x_nchw[(i % ci) * frames + i / ci] = x[i];
    int plane = ci * co;
    if (i < taps * plane)
        w_kcrs[(i % plane) * taps + i / plane] = w[i];
}

extern "C" __global__ void kk_pitch_unpack_nchw(
    const float* __restrict__ y_nchw, const float* __restrict__ bias,
    float* __restrict__ y, int frames, int co, unsigned* launches, int counter)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i == 0) atomicAdd(launches + counter, 1u);
    if (i < frames * co)
        y[i] = y_nchw[(i % co) * frames + i / co] + (bias ? bias[i % co] : 0.f);
}

// F0[1] depthwise transpose convolution. Round the next-frame term first,
// fuse the current frame with it, then add the bias outside the reduction.
extern "C" __global__ void kk_pitch_pool(
    const float* x, const float* w, const float* bias, float* y, int t, int c)
{
    int ch = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int to = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (ch >= c || to >= 2*t) return;
    int i = (to / 2) * c + ch;
    float next = to + 1 < 2*t && (to & 1) ? __fmul_rn(x[i+c], w[3*ch]) : 0.f;
    float value = __fmaf_rn(x[i], w[3*ch + 1 + (to & 1)], next);
    y[to*c+ch] = __fadd_rn(value, bias[ch]);
}


// =========================================================================
// 4. ISTFTNET HARMONIC SOURCE (m_source / SineGen) — 100% IEEE FP32!
// =========================================================================
extern "C" __global__ void kk_f0_phase_cumsum_f32(
    const float* __restrict__ f0,        // [T_f0]
    const float* __restrict__ rand_ini,  // optional [9]
    float* __restrict__ phase_low,       // [T_f0, 9]
    int T_f0, int use_rand_ini)
{
    int h = (int)threadIdx.x;
    if (h >= 9) return;
#if defined(TF_KK_TORCH_PHASE)
    // SDK adds random phase at sample 0 before downsampling by 300.
    // Linear interpolation starts at sample 149.5, so the draw is discarded.
    (void)rand_ini;
    (void)use_rand_ini;
    // SineGen on CUDA accumulates FP32 turns sequentially for each
    // harmonic, then converts to radians before upsampling. Preserve the
    // rounding of the individual Torch operations, including h * f0.
    float acc = 0.0f;
    for (int j = 0; j < T_f0; ++j) {
        float hz = __fmul_rn(f0[j], (float)(h + 1));
        float x = __fmul_rn(hz, 1.0f / 24000.0f);
        acc = __fadd_rn(acc, x - floorf(x));
        phase_low[j * 9 + h] = __fmul_rn(__fmul_rn(acc, 6.283185307179586f), 300.0f);
    }
#else
    return;
#endif
}

// Phase of the fundamental after every pitch frame of 300 samples, in units of 2^-64 turns. The sum wraps after whole
// turns, so it is exact however long the audio is, and harmonic h has h times this phase. Grid 1, 256 threads.
extern "C" __global__ void kk_f0_phase(const float* __restrict__ f0, unsigned long long* __restrict__ phase, int frames)
{
    __shared__ unsigned long long part[256];
    const int each = (frames + 255) / 256, first = threadIdx.x * each, last = min(first + each, frames);
    unsigned long long sum = 0;
    for (int j = first; j < last; ++j) {
        const double turns = (double)f0[j] / 24000.0;
        sum += (unsigned long long)((turns - floor(turns)) * 18446744073709551616.0);
        phase[j] = sum;
    }
    part[threadIdx.x] = sum;
    __syncthreads();
    unsigned long long before = 0;
    for (int i = 0; i < (int)threadIdx.x; ++i) before += part[i];
    for (int j = first; j < last; ++j) phase[j] = (phase[j] + before) * 300;
}

__device__ __forceinline__ float kk_hash_u01(unsigned int s) {
    s = (s ^ 61u) ^ (s >> 16u);
    s *= 9u;
    s = s ^ (s >> 4u);
    s *= 0x27d4eb2du;
    s = s ^ (s >> 15u);
    return ((float)s + 1.0f) * (1.0f / 4294967297.0f);
}

__device__ __forceinline__ float kk_randn(unsigned int seed, unsigned int idx) {
    float u1 = kk_hash_u01(seed * 747796405u + idx * 2891336453u + 1u);
    float u2 = kk_hash_u01(seed * 1597334677u + idx * 2246822519u + 17u);
    return sqrtf(-2.0f * logf(u1)) * __cosf(6.28318530717958647692f * u2);
}

extern "C" __global__ void kk_m_source_gen_f32(
    const float* __restrict__ f0,        // [T_f0]
    const float* __restrict__ phase_low, // [T_f0, 9] radians with TF_KK_TORCH_PHASE, else [T_f0] from kk_f0_phase
    const float* __restrict__ l_w,       // [9]
    const float* __restrict__ l_b,       // [1]
    const float* __restrict__ ext_noise, // optional [N_wav, 9]
    const unsigned int* __restrict__ seed_ptr, // [1] device scalar for CUDA-Graph replay!
    const float* __restrict__ rand_ini,  // optional [9]: turns added to the first pitch frame
    float* __restrict__ har_source,      // [N_wav]
    int T_f0, int N_wav, int use_ext_noise)
{
    int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= N_wav) return;

    float f0_val = f0[t / 300];
    float uv = (f0_val > 10.0f) ? 1.0f : 0.0f;
    float noise_amp = (uv > 0.5f) ? 0.003f : (0.1f / 3.0f);

#if defined(TF_KK_TORCH_PHASE)
    float src = tf_clampf(fmaf((float)t + 0.5f, 1.0f / 300.0f, -0.5f), 0.0f, (float)(T_f0 - 1));
#else
    float src = tf_clampf(((float)t + 0.5f) * (1.0f / 300.0f) - 0.5f, 0.0f, (float)(T_f0 - 1));
#endif
    int i0 = (int)floorf(src);
    int i1 = min(i0 + 1, T_f0 - 1);
    float w1 = src - (float)i0;
    unsigned int seed = seed_ptr[0];

    float acc = l_b[0];
#if !defined(TF_KK_TORCH_PHASE)
    const unsigned long long phase = reinterpret_cast<const unsigned long long*>(phase_low)[i0];
    const float step = f0[i1];
#endif
    #pragma unroll
    for (int h = 0; h < 9; ++h) {
#if defined(TF_KK_TORCH_PHASE)
        float p0 = phase_low[i0 * 9 + h];
        float p1 = phase_low[i1 * 9 + h];
        // The FMA operand order matters on long sequences. Use sinf
        // with precise argument reduction on these unwrapped radians.
        float ph = fmaf(1.0f - w1, p0, __fmul_rn(w1, p1));
        float sine = sinf(ph);
#else
        const float turns = step * ((float)(h + 1) / 24000.0f);
        float cyc = (float)(unsigned)((phase * (h + 1)) >> 32) * 0x1p-32f + w1 * 300.0f * (i1 > i0 ? turns - floorf(turns) : 0.0f);
        if (rand_ini) cyc += 300.0f * rand_ini[h];
        float ph = (cyc - floorf(cyc)) * 6.28318530717958647692f;
        float sine = __sinf(ph);
#endif
        float z = use_ext_noise
            ? ext_noise[(size_t)t * 9 + h]
            : kk_randn(seed, (unsigned int)t * 9u + (unsigned int)h);
        float sw = fmaf(sine * 0.1f, uv, noise_amp * z);
        acc = fmaf(sw, l_w[h], acc);
    }
    har_source[t] = tf_tanhf(acc);
}

// =========================================================================
// 5. EXACT 20-PT TORCHSTFT (n_fft=20, hop=5, periodic Hann, reflect center)
//    Precomputed 20-point trig tables -> 0 trig calls inside DFT/IDFT loops!
// =========================================================================
__constant__ float KK_COS20[20] = {
     1.00000000f,  0.95105652f,  0.80901699f,  0.58778525f,  0.30901699f,
     0.00000000f, -0.30901699f, -0.58778525f, -0.80901699f, -0.95105652f,
    -1.00000000f, -0.95105652f, -0.80901699f, -0.58778525f, -0.30901699f,
     0.00000000f,  0.30901699f,  0.58778525f,  0.80901699f,  0.95105652f
};
__constant__ float KK_SIN20[20] = {
     0.00000000f,  0.30901699f,  0.58778525f,  0.80901699f,  0.95105652f,
     1.00000000f,  0.95105652f,  0.80901699f,  0.58778525f,  0.30901699f,
     0.00000000f, -0.30901699f, -0.58778525f, -0.80901699f, -0.95105652f,
    -1.00000000f, -0.95105652f, -0.80901699f, -0.58778525f, -0.30901699f
};
__constant__ float KK_HANN20[20] = {
    0.00000000f, 0.02447174f, 0.09549150f, 0.20610737f, 0.34549150f,
    0.50000000f, 0.65450850f, 0.79389263f, 0.90450850f, 0.97552826f,
    1.00000000f, 0.97552826f, 0.90450850f, 0.79389263f, 0.65450850f,
    0.50000000f, 0.34549150f, 0.20610737f, 0.09549150f, 0.02447174f
};

extern "C" __global__ void kk_stft20_forward_f32(
    const float* __restrict__ x,
    float* __restrict__ har,
    int N_wav, int n_frames)
{
    int f = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (f >= n_frames) return;

    float s[20];
    #pragma unroll
    for (int n = 0; n < 20; ++n) {
        int idx = f * 5 + n - 10;
        if (idx < 0) idx = -idx;
        else if (idx >= N_wav) idx = 2 * N_wav - 2 - idx;
        s[n] = x[idx] * KK_HANN20[n];
    }

    float* out_f = har + (size_t)f * 22;
    {
        float re = 0.0f;
        #pragma unroll
        for (int n = 0; n < 20; ++n) re += s[n];
        out_f[0] = fabsf(re);
        out_f[11] = (re < 0.0f) ? 3.14159265358979323846f : 0.0f;
    }
    #pragma unroll
    for (int k = 1; k < 10; ++k) {
        float re = 0.0f, im = 0.0f;
        #pragma unroll
        for (int n = 0; n < 20; ++n) {
            int m = (k * n) % 20;
            re = fmaf(s[n], KK_COS20[m], re);
            im = fmaf(-s[n], KK_SIN20[m], im);
        }
        out_f[k] = sqrtf(re * re + im * im);
        out_f[11 + k] = (im == 0.0f && re < 0.0f) ? 3.14159265358979323846f : atan2f(im, re);
    }
    {
        float re = 0.0f;
        #pragma unroll
        for (int n = 0; n < 20; ++n) re += (n & 1) ? -s[n] : s[n];
        out_f[10] = fabsf(re);
        out_f[21] = (re < 0.0f) ? 3.14159265358979323846f : 0.0f;
    }
}

// Zero-stack Cody-Waite 2-part range-reduced hardware SFU sinf (eliminates 32B libdevice local depot)
__device__ __forceinline__ float kk_sinf_fast_exact(float x) {
    float k = rintf(x * 0.15915494309189535f);
    float r = fmaf(k, -6.2831854820251465f, x);
    r = fmaf(k, 1.7484555314695172e-7f, r);
    return __sinf(r);
}

extern "C" __global__ void kk_istft20_frames_f32(
    const float* __restrict__ post,
    float* __restrict__ frames,
    int n_frames)
{
    int f = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (f >= n_frames) return;

    const float* pf = post + (size_t)f * 22;
    float zr[11], zi[11];
    #pragma unroll
    for (int k = 0; k < 11; ++k) {
        float mag = __expf(tf_clampf(pf[k], -80.0f, 30.0f));
        float ph = kk_sinf_fast_exact(pf[11 + k]);
        float s_ph, c_ph;
        __sincosf(ph, &s_ph, &c_ph);
        zr[k] = mag * c_ph;
        zi[k] = mag * s_ph;
    }

    float* out_f = frames + (size_t)f * 20;
    #pragma unroll
    for (int n = 0; n < 20; ++n) {
        float val = zr[0] + ((n & 1) ? -zr[10] : zr[10]);
        #pragma unroll
        for (int k = 1; k < 10; ++k) {
            int m = (k * n) % 20;
            val += 2.0f * (zr[k] * KK_COS20[m] - zi[k] * KK_SIN20[m]);
        }
        out_f[n] = (val * 0.05f) * KK_HANN20[n];
    }
}

extern "C" __global__ void kk_istft20_ola_f32(
    const float* __restrict__ frames,
    float* __restrict__ audio,
    int N_wav, int n_frames)
{
    int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= N_wav) return;

    int tp = t + 10;
    int num = tp - 19;
    int f_min = (num <= 0) ? 0 : ((num + 4) / 5);
    int f_max = min(n_frames - 1, tp / 5);

    float acc = 0.0f;
    float w_acc = 0.0f;
    for (int f = f_min; f <= f_max; ++f) {
        int n = tp - f * 5;
        float w = KK_HANN20[n];
        acc += frames[(size_t)f * 20 + n];
        w_acc = fmaf(w, w, w_acc);
    }
    audio[t] = (w_acc > 1e-11f) ? (acc / w_acc) : 0.0f;
}

// Kokoro ALBERT, 12 heads of width 64. One warp processes sixteen queries.
// Preserve the three multiplies of the FP32 efficient attention reference.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
struct KkSplit {
    unsigned hi, lo;
    __device__ __forceinline__ explicit KkSplit(float x) {
        hi = __float_as_uint(x) & ~8191u;
        float rem = __fsub_rn(x, __uint_as_float(hi));
        asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(lo) : "f"(rem));
    }
};

struct KkTile {
    float x[4];
    __device__ __forceinline__ void merge(KkTile& partial) {
        #pragma unroll
        for (int i=0;i<4;++i) {
            x[i]=__fadd_rn(x[i],partial.x[i]);
            partial.x[i]=0.f;
        }
    }
    __device__ __forceinline__ void apply(unsigned a, unsigned b, unsigned c, unsigned d,
                                          unsigned e, unsigned f) {
        asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
            : "r"(a), "r"(b), "r"(c), "r"(d), "r"(e), "r"(f));
    }
    __device__ __forceinline__ void step(KkSplit a, KkSplit b, KkSplit c,
                                         KkSplit d, KkSplit e, KkSplit f) {
        apply(a.lo,b.lo,c.lo,d.lo,e.hi,f.hi);
        apply(a.hi,b.hi,c.hi,d.hi,e.lo,f.lo);
        apply(a.hi,b.hi,c.hi,d.hi,e.hi,f.hi);
    }
};
extern "C" __global__ void kk_pitch_sdpa(const float* qkv, float* out, int T) {
    const int row = threadIdx.x >> 2, sub = threadIdx.x & 3, h = blockIdx.y * 64;
    const int a = blockIdx.x * 16 + row, b = a + 8;
    const float* q = qkv + h;
    const float* k = q + T * 768;
    const float* v = k + T * 768;
    __shared__ float p[16*64];
    KkTile acc[8]{};
    float hi[2] = {-1.e30f,-1.e30f};
    float sum[2]{};
    for (int start = 0; start < T; start += 64) {
        KkTile scores[8]{}, tmp[8]{};
        #pragma unroll 1
        for (int d = sub; d < 64; d += 8) {
            KkSplit qa(a < T ? q[a*768+d] : 0.f), qb(b < T ? q[b*768+d] : 0.f);
            KkSplit qc(a < T ? q[a*768+d+4] : 0.f), qd(b < T ? q[b*768+d+4] : 0.f);
            #pragma unroll
            for (int j=0;j<8;++j) {
                int t = start+j*8+row;
                KkSplit ka(t<T ? k[t*768+d] : 0.f), kb(t<T ? k[t*768+d+4] : 0.f);
                tmp[j].step(qa,qb,qc,qd,ka,kb);
                if (d%32<8 || d>=56) scores[j].merge(tmp[j]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = hi[r];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                #pragma unroll
                for (int z=0;z<2;++z) {
                    float& s = scores[j].x[2*r+z];
                    s = (start+j*8+sub*2+z < T) ? __fmul_rn(s,0.18033688011112042f) : -1.e30f;
                    m = fmaxf(m,s);
                }
            }
            m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,1));
            m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,2));
            const float scale=exp2f(__fsub_rn(hi[r],m));
            sum[r] = __fmul_rn(sum[r],scale);
            hi[r] = m;
            #pragma unroll
            for (int group=0;group<2;++group) {
                float partial=0.f;
                #pragma unroll
                for (int j=group*4;j<group*4+4;++j) {
                    #pragma unroll
                    for (int z=0;z<2;++z) {
                        float w = exp2f(__fsub_rn(scores[j].x[2*r+z],m));
                        p[(row+8*r)*64+j*8+2*sub+z]=w;
                        partial=__fadd_rn(partial,w);
                        acc[j].x[2*r+z]=__fmul_rn(acc[j].x[2*r+z],scale);
                    }
                }
                constexpr int delta = 1;
                partial=__fadd_rn(partial,__shfl_xor_sync(0xffffffffu,partial,delta));
                partial=__fadd_rn(partial,__shfl_xor_sync(0xffffffffu,partial,3-delta));
                sum[r]=__fadd_rn(sum[r],partial);
            }
        }
        __syncwarp();
        #pragma unroll 1
        for (int i=sub;i<64;i+=8) {
            int t = start+i;
            const float* prob=p+row*64+i;
            KkSplit pa(prob[0]), pb(prob[512]), pc(prob[4]), pd(prob[516]);
            #pragma unroll
            for(int j=0;j<8;++j) {
                int col=8*j+row;
                KkSplit va(t<T ? v[t*768+col] : 0.f), vb(t+4<T ? v[(t+4)*768+col] : 0.f);
                tmp[j].step(pa,pb,pc,pd,va,vb);
                if (i%32<8 || i>=56) acc[j].merge(tmp[j]);
            }
        }
        __syncwarp();
    }
    #pragma unroll
    for(int r=0;r<2;++r) {
        int t=a+8*r;
        float inv=__frcp_rn(sum[r]);
        if(t<T) {
            #pragma unroll
            for(int j=0;j<8;++j) {
                int index=t*768+h+j*8+2*sub;
                out[index]=__fmul_rn(acc[j].x[r*2],inv);
                out[index+1]=__fmul_rn(acc[j].x[r*2+1],inv);
            }
        }
    }
}
#else
// The same attention before sm_80, where PyTorch multiplies in FP32 with one fused operation per step of K, in order.
// A lane has 4 rows and, in each half of the 64 keys, 4 neighbours. A row is summed over these 4, then over the lanes
// in pairs, and the halves are added one after the other.
extern "C" __global__ void kk_pitch_sdpa(const float* qkv, float* out, int T) {
    const int group = threadIdx.x >> 3, c = threadIdx.x & 7, h = blockIdx.y * 64, first = blockIdx.x * 16 + group * 4;
    const float* q = qkv + h;
    const float* k = q + T * 768;
    const float* v = k + T * 768;
    const auto load = [T](const float* x, int row, int col) {
        return row < T ? *reinterpret_cast<const float4*>(x + row * 768 + col) : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    __shared__ float p[16][64];
    float acc[4][8]{}, sum[4]{}, hi[4] = {-1.e30f, -1.e30f, -1.e30f, -1.e30f};
    for (int start = 0; start < T; start += 64) {
        float s[4][8]{};
        #pragma unroll 1
        for (int d = 0; d < 64; d += 4) {
            float4 a[4], b[8];
            #pragma unroll
            for (int r = 0; r < 4; ++r) a[r] = load(q, first + r, d);
            #pragma unroll
            for (int j = 0; j < 8; ++j) b[j] = load(k, start + (j >> 2) * 32 + c * 4 + (j & 3), d);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    s[r][j] = fmaf(a[r].w, b[j].w, fmaf(a[r].z, b[j].z, fmaf(a[r].y, b[j].y, fmaf(a[r].x, b[j].x, s[r][j]))));
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float m = hi[r];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s[r][j] = start + (j >> 2) * 32 + c * 4 + (j & 3) < T ? __fmul_rn(s[r][j], 0.18033688011112042f) : -1.e30f;
                m = fmaxf(m, s[r][j]);
            }
            #pragma unroll
            for (int bit = 1; bit < 8; bit *= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, bit));
            const float scale = exp2f(__fsub_rn(hi[r], m));
            hi[r] = m;
            sum[r] = __fmul_rn(sum[r], scale);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                float partial = 0.f;
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const float w = exp2f(__fsub_rn(s[r][half * 4 + z], m));
                    p[group * 4 + r][half * 32 + c * 4 + z] = w;
                    partial = __fadd_rn(partial, w);
                }
                #pragma unroll
                for (int bit = 1; bit < 8; bit *= 2) partial = __fadd_rn(partial, __shfl_xor_sync(0xffffffffu, partial, bit));
                sum[r] = __fadd_rn(sum[r], partial);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[r][j] = __fmul_rn(acc[r][j], scale);
        }
        __syncwarp();
        #pragma unroll 4
        for (int i = 0; i < 64; ++i) {
            const float4 x = load(v, start + i, c * 8), y = load(v, start + i, c * 8 + 4);
            const float b[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float w = p[group * 4 + r][i];
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[r][j] = fmaf(w, b[j], acc[r][j]);
            }
        }
        __syncwarp();
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float inv = __frcp_rn(sum[r]);
        if (first + r >= T) continue;
        #pragma unroll
        for (int j = 0; j < 8; ++j) out[(first + r) * 768 + h + c * 8 + j] = __fmul_rn(acc[r][j], inv);
    }
}
#endif
// End Kokoro ALBERT SDPA

// LayerNorm on 128 or 768 channels. For 768 channels threads 0..63
// process another group of four after their first four values.
__device__ __forceinline__ KkMoments kk_join_256_128(KkMoments a, KkMoments b) {
    float diff = __fsub_rn(a.mean, b.mean);
    // Fusing the final add matters for real, non-centered ALBERT states.
    float variance = __fmaf_rn(__fmul_rn(diff,diff), 256.f/3.f, __fadd_rn(a.m2,b.m2));
    return {__fmaf_rn(b.mean, 1.f/3.f, __fmul_rn(a.mean,2.f/3.f)),
            variance};
}

extern "C" __global__ void kk_pitch_albert_norm(
    const float* src, const float* residual, const float* weight, const float* bias, float* dst,
    const int* ids, const float* embeddings)
{
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid / 32;
    const bool embed = ids != nullptr;
    const int width = embed ? 128 : 768;
    const int n = (!embed && tid<64) ? 8 : 4;
    float x[8];
    const int offset = row*width+tid*4;
    KkMoments a{0.f,0.f};
    #pragma unroll
    for (int j=0;j<8;++j) {
        if(j>=n) break;
        const int c=tid*4+(j/4)*512+(j%4);
        const int index=row*width+c;
        if(embed) {
            float e = __fadd_rn(src[ids[row]*128+c],embeddings[c]);
            x[j] = __fadd_rn(e,embeddings[128+index]);
        } else {
            x[j] = __fadd_rn(src[index],residual[index]);
        }
        float d=__fsub_rn(x[j],a.mean);
        a.mean=__fmaf_rn(d,1.f/(j+1),a.mean);
        a.m2=__fmaf_rn(d,__fsub_rn(x[j],a.mean),a.m2);
    }
    #pragma unroll
    for (int step=16;step>0;step>>=1) {
        KkMoments b{__shfl_down_sync(0xffffffffu,a.mean,step),
                    __shfl_down_sync(0xffffffffu,a.m2,step)};
        a=kk_join(a,b,(float)(8*n/step));
    }
    __shared__ KkMoments partial[4];
    __shared__ float mean,inv;
    if(!(tid%32)) partial[warp]=a;
    __syncthreads();
    if(!tid) {
        KkMoments v=partial[0];
        if(!embed) v=kk_join(kk_join_256_128(partial[0],partial[2]),
                             kk_join_256_128(partial[1],partial[3]),192.f);
        mean=v.mean;
        inv=rsqrtf(__fadd_rn(__fdiv_rn(v.m2,(float)width),1.e-12f));
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<8;++j) {
        if(j>=n) break;
        int idx=offset+(j/4)*512+(j%4);
        int c=idx-row*width;
        float z=__fmul_rn(__fsub_rn(x[j],mean),inv);
        dst[idx]=__fmaf_rn(z,weight[c],bias[c]);
    }
}

extern "C" __global__ void kk_pitch_gelu(float* x) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    float y=x[i],cube=__fmul_rn(__fmul_rn(y,y),y);
    float u=__fadd_rn(y,__fmul_rn(0.044715f,cube));
    float a=tanhf(__fmul_rn(0.7978845608028654f,u));
    x[i]=__fmul_rn(__fmul_rn(0.5f,y),__fadd_rn(1.f,a));
}
