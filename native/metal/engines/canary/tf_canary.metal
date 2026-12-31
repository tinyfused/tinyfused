// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Canary (32L RelPos FastConformer + 8L Pre-LN ReLU Decoder) specialized kernels.
// Compiled after tf_metal_common.metal; decoder GEMV/LN/BF12/beam-commit live in tf_transformer_dec.metal.
//
// Kernels provided here:
//   1. Exact ParakeetFeatureExtractor GPU Mel Spectrogram (512-pt FFT, symmetric Hann,
//      constant zero-pad, L2 power |X|^2, Slaney 128-mel, log(x + 2^-24), unbiased per-feature norm)
//   2. 8x DwStridingSubsampling (conv0, dw3x3 s2, channel-major transpose, optional input scale)
//   3. Bias-fused FastConformer encoder helpers (SiLU+bias, GLU+bias, fused res_bias+LN, QKV+bias prep)
//   4. RelPositionalEncoding + Batched simdgroup_matrix RelPos Attention + O(T) FlashAttention-2 (Dh=128)
//   5. Fused Depthwise Conv1d (k=9) + Folded BatchNorm (with dw_b) + SiLU
//   6. Cross-Attention xKV split (FP16 & group-32 Q8 for Dh <= 128)
//   7. Canary Decoder Dh <= 128 Causal Self-Attention, Split-K=8 Cross-Attention (FP16 & Q8), and ReLU

constant float CN_LOG2E          = 1.44269504088896340736f;
constant float CN_NEG_LARGE      = -1.0e30f;
constant float CN_LOG_ZERO_GUARD = 5.960464477539063e-08f; // 2^-24

#define CN_MAX_BEAMS   8
#define CN_MAX_DEC_CTX 1024
#define CN_MAX_FIN_HYP 16
#define CN_XATTN_SPLIT 8

inline float cn_sigmoid(float x) {
    return 1.0f / (1.0f + fast::exp2(clamp(-x * CN_LOG2E, -115.0f, 115.0f)));
}

inline float cn_silu(float x) {
    return x * cn_sigmoid(x);
}

// =========================================================================
// 1. GPU Mel Spectrogram (exact HuggingFace/NeMo ParakeetFeatureExtractor)
// =========================================================================

struct CnMelParams {
    int n_samples;
    int n_frames;
    int win_len;    // 400
    int hop_len;    // 160
    int n_mels;     // 128
    float preemph;  // 0.97
};

inline float cn_sample_preemph_zero(device const float* x, int n_samples, float preemph, int p) {
    if (p < 0 || p >= n_samples) return 0.0f;
    float v = x[p];
    if (p > 0) v -= preemph * x[p - 1];
    return v;
}

// 1 threadgroup (256 threads) per mel frame: centered win_len inside 512-pt FFT,
// constant zero-pad (center=True -> 256 zeros each side), L2 power spectrum, Slaney mel, log(x + 2^-24).
kernel void cn_mel_stft(
    device const float* audio   [[buffer(0)]],
    device const float* hann    [[buffer(1)]], // [win_len] symmetric Hann window
    device const float* mel_fb  [[buffer(2)]], // [n_mels, 257] Slaney filterbank
    device float* mel_raw       [[buffer(3)]], // [n_frames, n_mels]
    constant CnMelParams& p     [[buffer(4)]],
    uint frame [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    if (int(frame) >= p.n_frames) return;
    threadgroup float re[512];
    threadgroup float im[512];

    int win_pad = (512 - p.win_len) >> 1; // 56 for win_len=400
    int base = int(frame) * p.hop_len - 256;
    for (int pass = 0; pass < 2; ++pass) {
        int k = int(tid) + pass * 256;
        float val = 0.0f;
        int j = k - win_pad;
        if (j >= 0 && j < p.win_len) {
            val = cn_sample_preemph_zero(audio, p.n_samples, p.preemph, base + k) * hann[j];
        }
        uint rev = reverse_bits(uint(k)) >> 23; // 9-bit reversal for N=512
        re[rev] = val;
        im[rev] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 9 radix-2 butterfly stages
    for (int stage = 0; stage < 9; ++stage) {
        int half_len = 1 << stage;
        int full_len = half_len << 1;
        int group = int(tid) / half_len;
        int j = int(tid) % half_len;
        int i0 = group * full_len + j;
        int i1 = i0 + half_len;

        float angle = -6.2831853071795864769f * float(j) / float(full_len);
        float wr = cos(angle);
        float wi = sin(angle);

        float re0 = re[i0], m0 = im[i0];
        float re1 = re[i1], m1 = im[i1];
        float tr = wr * re1 - wi * m1;
        float ti = wr * m1 + wi * re1;

        re[i0] = re0 + tr;
        im[i0] = m0 + ti;
        re[i1] = re0 - tr;
        im[i1] = m0 - ti;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Exact L2 power spectrum: re^2 + im^2 into im[0..256]
    {
        float r = re[tid];
        float m = im[tid];
        im[tid] = r * r + m * m;
        if (tid == 0) {
            float re256 = re[256];
            float m256 = im[256];
            im[256] = re256 * re256 + m256 * m256;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(tid) < p.n_mels) {
        device const float* fb = mel_fb + int(tid) * 257;
        float acc = 0.0f;
        for (int k = 0; k < 257; ++k) {
            acc += fb[k] * im[k];
        }
        mel_raw[int(frame) * p.n_mels + int(tid)] = log(acc + CN_LOG_ZERO_GUARD);
    }
}

// Per-feature normalization across valid frames using Bessel's correction (T - 1)
kernel void cn_mel_norm(
    device const float* mel_raw [[buffer(0)]],
    device float* mel_norm      [[buffer(1)]],
    constant CnMelParams& p     [[buffer(2)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(m) >= p.n_mels) return;
    int T = p.n_frames;
    int M = p.n_mels;
    float sum = 0.0f;
    for (int t = int(tid); t < T; t += int(tpg)) {
        sum += mel_raw[t * M + int(m)];
    }
    threadgroup float s_mean[32], s_sq[32];
    sum = simd_sum(sum);
    if ((tid & 31) == 0) s_mean[tid >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < (tpg >> 5); ++i) tot += s_mean[i];
        s_mean[0] = (T > 0) ? (tot / float(T)) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean[0];

    float sq = 0.0f;
    for (int t = int(tid); t < T; t += int(tpg)) {
        float d = mel_raw[t * M + int(m)] - mean;
        sq += d * d;
    }
    sq = simd_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < (tpg >> 5); ++i) tot += s_sq[i];
        float denom = float(max(T - 1, 1));
        s_sq[0] = 1.0f / (sqrt(tot / denom) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = s_sq[0];
    for (int t = int(tid); t < T; t += int(tpg)) {
        mel_norm[t * M + int(m)] = (mel_raw[t * M + int(m)] - mean) * inv_std;
    }
}

// =========================================================================
// 2. GPU DwStridingSubsampling 8x
// =========================================================================

struct CnSubConvParams {
    int T_in, F_in;
    int T_out, F_out;
    int C;
};

kernel void cn_sub_conv0(
    device const float* x       [[buffer(0)]],
    device const float* w       [[buffer(1)]], // [C, 9]
    device const float* b       [[buffer(2)]], // [C]
    device half* y              [[buffer(3)]], // [T_out, F_out, C]
    constant CnSubConvParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])     // x=c, y=f_out, z=t_out
{
    int c = int(gid.x), fo = int(gid.y), to = int(gid.z);
    if (c >= p.C || fo >= p.F_out || to >= p.T_out) return;
    float acc = b[c];
    device const float* wc = w + c * 9;
    int t_base = to * 2 - 1;
    int f_base = fo * 2 - 1;
    for (int kt = 0; kt < 3; ++kt) {
        int ti = t_base + kt;
        if (ti < 0 || ti >= p.T_in) continue;
        device const float* xr = x + ti * p.F_in;
        for (int kf = 0; kf < 3; ++kf) {
            int fi = f_base + kf;
            if (fi >= 0 && fi < p.F_in) {
                acc += xr[fi] * wc[kt * 3 + kf];
            }
        }
    }
    y[(to * p.F_out + fo) * p.C + c] = half(max(acc, 0.0f));
}

kernel void cn_sub_dw(
    device const half* x        [[buffer(0)]],
    device const float* w       [[buffer(1)]], // [C, 9]
    device const float* b       [[buffer(2)]], // [C]
    device half* y              [[buffer(3)]], // [T_out, F_out, C]
    constant CnSubConvParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), fo = int(gid.y), to = int(gid.z);
    if (c >= p.C || fo >= p.F_out || to >= p.T_out) return;
    float acc = b[c];
    device const float* wc = w + c * 9;
    int t_base = to * 2 - 1;
    int f_base = fo * 2 - 1;
    for (int kt = 0; kt < 3; ++kt) {
        int ti = t_base + kt;
        if (ti < 0 || ti >= p.T_in) continue;
        for (int kf = 0; kf < 3; ++kf) {
            int fi = f_base + kf;
            if (fi >= 0 && fi < p.F_in) {
                acc += float(x[(ti * p.F_in + fi) * p.C + c]) * wc[kt * 3 + kf];
            }
        }
    }
    y[(to * p.F_out + fo) * p.C + c] = half(acc);
}

kernel void cn_sub_transpose(
    device const half* src      [[buffer(0)]], // [T, F, C]
    device half* dst            [[buffer(1)]], // [T, C, F]
    constant CnSubConvParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])     // x=c, y=f, z=t
{
    int c = int(gid.x), f = int(gid.y), t = int(gid.z);
    if (c >= p.C || f >= p.F_out || t >= p.T_out) return;
    dst[(t * p.C + c) * p.F_out + f] = src[(t * p.F_out + f) * p.C + c];
}

struct CnScaleParams {
    int n_el;
    float scale;
};

kernel void cn_scale_f32_inplace(
    device float* x           [[buffer(0)]],
    constant CnScaleParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) < p.n_el) x[gid] *= p.scale;
}

// =========================================================================
// 3. Bias-Fused FastConformer Helpers (zero extra DRAM trips!)
// =========================================================================

struct CnBiasActParams {
    int M;
    int N;
};

// x[r, c4..c4+3] = SiLU(x[r, c4..c4+3] + bias[c4..c4+3])
kernel void cn_bias_silu_inplace_f16(
    device half* x              [[buffer(0)]],
    device const float* bias    [[buffer(1)]],
    constant CnBiasActParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) // x = c4 [0..N/4), y = r [0..M)
{
    int c4 = int(gid.x) * 4, r = int(gid.y);
    if (c4 >= p.N || r >= p.M) return;
    device half4* ptr = (device half4*)(x + (size_t)r * p.N + c4);
    float4 v = float4(*ptr) + *(device const float4*)(bias + c4);
    *ptr = half4(v / (1.0f + fast::exp2(clamp(-v * CN_LOG2E, -115.0f, 115.0f))));
}

// x[r, c4..c4+3] += bias[c4..c4+3] in-place (for MPS QKV before O(T) FlashAttention)
kernel void cn_add_bias_f16_inplace(
    device half* x              [[buffer(0)]],
    device const float* bias    [[buffer(1)]],
    constant CnBiasActParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x) * 4, r = int(gid.y);
    if (c4 >= p.N || r >= p.M) return;
    device half4* ptr = (device half4*)(x + (size_t)r * p.N + c4);
    *ptr = half4(float4(*ptr) + *(device const float4*)(bias + c4));
}

struct CnDwConvParams {
    int T;
    int D;
};

// dst[t, c4] = (a + b_a) * sigmoid(b + b_b)
kernel void cn_bias_glu_f16(
    device const half* src     [[buffer(0)]], // [T, 2*D]
    device const float* bias   [[buffer(1)]], // [2*D]
    device half* dst           [[buffer(2)]], // [T, D]
    constant CnDwConvParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])    // x = c4 [0..D/4), y = t [0..T)
{
    int c4 = int(gid.x) * 4, t = int(gid.y);
    if (c4 >= p.D || t >= p.T) return;
    size_t row = (size_t)t * (size_t)(2 * p.D);
    float4 a = float4(*(device const half4*)(src + row + c4)) + *(device const float4*)(bias + c4);
    float4 b = float4(*(device const half4*)(src + row + p.D + c4)) + *(device const float4*)(bias + p.D + c4);
    *(device half4*)(dst + (size_t)t * p.D + c4) = half4(a / (1.0f + fast::exp2(clamp(-b * CN_LOG2E, -115.0f, 115.0f))));
}

struct CnAddBiasLnParams {
    int M;
    int D;
    float eps;
    float bias_scale; // 0.5f after Macaron FFN, 1.0f after Attn/Conv, 0.0f for pure LN
};

// Fused: res[row] += bias_scale * res_bias; xnorm[row] = half(LN(res[row], ln_w, ln_b))
kernel void cn_add_bias_ln_f32_to_f16(
    device float* res            [[buffer(0)]],
    device const float* res_bias [[buffer(1)]],
    device const float* ln_w     [[buffer(2)]],
    device const float* ln_b     [[buffer(3)]],
    device half* xnorm           [[buffer(4)]],
    constant CnAddBiasLnParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M) return;
    device float* xr = res + (size_t)row * p.D;
    device half* yr = xnorm + (size_t)row * p.D;
    float sum = 0.0f, sum2 = 0.0f;
    bool add_b = (p.bias_scale != 0.0f);
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = xr[i];
        if (add_b) {
            v = fma(p.bias_scale, res_bias[i], v);
            xr[i] = v;
        }
        sum += v;
        sum2 += v * v;
    }
    threadgroup float s_sum[32], s_sum2[32];
    sum = simd_sum(sum); sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tpg >> 5;
    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / float(p.D);
        float var = max(ts2 / float(p.D) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sum2[0] = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_sum[0], inv = s_sum2[0];
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        yr[i] = half((xr[i] - mean) * inv * ln_w[i] + ln_b[i]);
    }
}

// Fused: res[row] += bias_scale * res_bias; res[row] = LN(res[row], ln_w, ln_b) in-place
kernel void cn_add_bias_ln_f32_inplace(
    device float* res             [[buffer(0)]],
    device const float* res_bias  [[buffer(1)]],
    device const float* ln_w      [[buffer(2)]],
    device const float* ln_b      [[buffer(3)]],
    constant CnAddBiasLnParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M) return;
    device float* xr = res + (size_t)row * p.D;
    float sum = 0.0f, sum2 = 0.0f;
    bool add_b = (p.bias_scale != 0.0f);
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = xr[i];
        if (add_b) {
            v = fma(p.bias_scale, res_bias[i], v);
            xr[i] = v;
        }
        sum += v;
        sum2 += v * v;
    }
    threadgroup float s_sum[32], s_sum2[32];
    sum = simd_sum(sum); sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tpg >> 5;
    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / float(p.D);
        float var = max(ts2 / float(p.D) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sum2[0] = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_sum[0], inv = s_sum2[0];
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        xr[i] = (xr[i] - mean) * inv * ln_w[i] + ln_b[i];
    }
}

// =========================================================================
// 4. RelPositionalEncoding & Batched / Flash RelPos Attention
// =========================================================================

struct CnRelPosParams {
    int T;
    int D;
};

kernel void cn_rel_pos_emb(
    device half* pos_emb       [[buffer(0)]],
    constant CnRelPosParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]) // x = pair [0..D/2), y = row [0..2T-1)
{
    int pair = int(gid.x);
    int row = int(gid.y);
    int L = 2 * p.T - 1;
    if (pair >= p.D / 2 || row >= L) return;
    float pos = float((p.T - 1) - row);
    float div = exp(float(2 * pair) * (-9.210340371976184f / float(p.D)));
    float ang = pos * div;
    pos_emb[(size_t)row * p.D + 2 * pair]     = half(sin(ang));
    pos_emb[(size_t)row * p.D + 2 * pair + 1] = half(cos(ang));
}

struct CnPosHeadsParams {
    int Lpos;
    int H;
    int Dh;
};

kernel void cn_pos_to_heads(
    device const half* P         [[buffer(0)]],
    device half* Ph              [[buffer(1)]],
    constant CnPosHeadsParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) // x = d4 [0..Dh/4), y = row [0..Lpos), z = h [0..H)
{
    int d4 = int(gid.x) * 4, row = int(gid.y), h = int(gid.z);
    if (d4 >= p.Dh || row >= p.Lpos || h >= p.H) return;
    int D = p.H * p.Dh;
    *(device half4*)(Ph + ((size_t)h * p.Lpos + row) * p.Dh + d4) =
        *(device const half4*)(P + (size_t)row * D + h * p.Dh + d4);
}

struct CnAttnParams {
    int T;
    int H;
    int Dh;
    float scale;
    int ac_stride;
    int bd_stride;
    int add_qkv_bias; // 1 in MPS path (QKV has no bias yet), 0 in Q8 path (bias already fused)
    int pad0;
};

// Split QKV[T, 3*D] (+ optional qkv_b) into [H, T, Dh] buffers Qu(Q+u), Qv(Q+v), Kh, Vh
kernel void cn_qkv_prep_heads(
    device const half* QKV     [[buffer(0)]],
    device const float* qkv_b  [[buffer(1)]],
    device const float* bias_u [[buffer(2)]],
    device const float* bias_v [[buffer(3)]],
    device half* Qu            [[buffer(4)]],
    device half* Qv            [[buffer(5)]],
    device half* Kh            [[buffer(6)]],
    device half* Vh            [[buffer(7)]],
    constant CnAttnParams& p   [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]) // x = d4 [0..Dh/4), y = t [0..T), z = h [0..H)
{
    int d4 = int(gid.x) * 4, t = int(gid.y), h = int(gid.z);
    if (d4 >= p.Dh || t >= p.T || h >= p.H) return;
    int D = p.H * p.Dh;
    int h_off = h * p.Dh + d4;
    size_t src_base = (size_t)t * (size_t)(3 * D) + h_off;
    size_t dst_off  = ((size_t)h * p.T + t) * p.Dh + d4;

    float4 q = float4(*(device const half4*)(QKV + src_base));
    float4 k = float4(*(device const half4*)(QKV + src_base + D));
    float4 v = float4(*(device const half4*)(QKV + src_base + 2 * D));
    if (p.add_qkv_bias != 0) {
        q += *(device const float4*)(qkv_b + h_off);
        k += *(device const float4*)(qkv_b + D + h_off);
        v += *(device const float4*)(qkv_b + 2 * D + h_off);
    }
    float4 bu = *(device const float4*)(bias_u + h_off);
    float4 bv = *(device const float4*)(bias_v + h_off);
    *(device half4*)(Qu + dst_off) = half4(q + bu);
    *(device half4*)(Qv + dst_off) = half4(q + bv);
    *(device half4*)(Kh + dst_off) = half4(k);
    *(device half4*)(Vh + dst_off) = half4(v);
}

struct CnBatchedGemmParams {
    int M, N, K;
    int H;
    int a_stride;
    int b_stride;
    int b_mat_rows;
    int b_row_off;
    int c_stride;
    float alpha;
};

// C[h, M, N] = alpha * A[h, M, K] @ B[h, b_row_off + 0..N, K]^T   (BM=32, BN=32, BK=32, 128t)
kernel void cn_batched_gemm_nt(
    device const half* A            [[buffer(0)]],
    device const half* B            [[buffer(1)]],
    device half* C                  [[buffer(2)]],
    constant CnBatchedGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]])
{
    constexpr int BM = 32, BN = 32, BK = 32, STRIDE = 40;
    int h = int(tgid.z);
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    if (m0 >= p.M || n0 >= p.N || h >= p.H) return;

    device const half* Ah = A + (size_t)h * p.M * p.a_stride;
    device const half* Bh = B + ((size_t)h * p.b_mat_rows + p.b_row_off) * p.b_stride;
    device half* Ch       = C + (size_t)h * p.M * p.c_stride;

    threadgroup half sA[BM * STRIDE];
    threadgroup half sB[BN * STRIDE];

    int sg_m = int(sgid) >> 1, sg_n = int(sgid) & 1;
    uint lane = tid & 31;

    simdgroup_float8x8 acc[2][2];
    for (int im = 0; im < 2; ++im)
        for (int in = 0; in < 2; ++in)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < p.K; k0 += BK) {
        for (int idx = int(tid); idx < 256; idx += 128) {
            int r = idx >> 3, c4 = (idx & 7) << 2;
            int gm = m0 + r, gn = n0 + r;
            *(threadgroup half4*)(sA + r * STRIDE + c4) =
                (gm < p.M && k0 + c4 < p.K) ? *(device const half4*)(Ah + (size_t)gm * p.a_stride + k0 + c4) : half4(0.0h);
            *(threadgroup half4*)(sB + r * STRIDE + c4) =
                (gn < p.N && k0 + c4 < p.K) ? *(device const half4*)(Bh + (size_t)gn * p.b_stride + k0 + c4) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a[2], b[2];
            simdgroup_load(a[0], sA + (sg_m * 16 + 0) * STRIDE + kk, STRIDE);
            simdgroup_load(a[1], sA + (sg_m * 16 + 8) * STRIDE + kk, STRIDE);
            simdgroup_load(b[0], sB + (sg_n * 16 + 0) * STRIDE + kk, STRIDE, 0, true);
            simdgroup_load(b[1], sB + (sg_n * 16 + 8) * STRIDE + kk, STRIDE, 0, true);
            for (int im = 0; im < 2; ++im)
                for (int in = 0; in < 2; ++in)
                    simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[4 * 64];
    threadgroup float* myOut = sOut + sgid * 64;
    for (int im = 0; im < 2; ++im) {
        int rm = m0 + (sg_m * 2 + im) * 8;
        for (int in = 0; in < 2; ++in) {
            int cn = n0 + (sg_n * 2 + in) * 8;
            // Fenced on both sides, so no SIMD group skips a tile. See gemm_sg_core.
            simdgroup_store(acc[im][in], myOut, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = 0; e < 2; ++e) {
                int p64 = int(lane) * 2 + e;
                int gm = rm + (p64 >> 3), gn = cn + (p64 & 7);
                if (gm < p.M && gn < p.N) Ch[(size_t)gm * p.c_stride + gn] = half(myOut[p64] * p.alpha);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Flat-output Batched AV: Out[M, H * Dh] = A[h, M, K] @ B[h, K, Dh]
kernel void cn_batched_gemm_nn_flat(
    device const half* A            [[buffer(0)]],
    device const half* B            [[buffer(1)]],
    device half* Out                [[buffer(2)]],
    constant CnBatchedGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]])
{
    constexpr int BM = 32, BN = 32, BK = 32, STRIDE = 40;
    int h = int(tgid.z);
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    if (m0 >= p.M || n0 >= p.N || h >= p.H) return;

    device const half* Ah = A + (size_t)h * p.M * p.a_stride;
    device const half* Bh = B + (size_t)h * p.K * p.b_stride;

    threadgroup half sA[BM * STRIDE];
    threadgroup half sB[BK * STRIDE];

    int sg_m = int(sgid) >> 1, sg_n = int(sgid) & 1;
    uint lane = tid & 31;

    simdgroup_float8x8 acc[2][2];
    for (int im = 0; im < 2; ++im)
        for (int in = 0; in < 2; ++in)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < p.K; k0 += BK) {
        for (int idx = int(tid); idx < 256; idx += 128) {
            int r = idx >> 3, c4 = (idx & 7) << 2;
            int gm = m0 + r;
            *(threadgroup half4*)(sA + r * STRIDE + c4) =
                (gm < p.M && k0 + c4 < p.a_stride) ? *(device const half4*)(Ah + (size_t)gm * p.a_stride + k0 + c4) : half4(0.0h);
            int gk = k0 + r;
            *(threadgroup half4*)(sB + r * STRIDE + c4) =
                (gk < p.K && n0 + c4 < p.N) ? *(device const half4*)(Bh + (size_t)gk * p.b_stride + n0 + c4) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a[2], b[2];
            simdgroup_load(a[0], sA + (sg_m * 16 + 0) * STRIDE + kk, STRIDE);
            simdgroup_load(a[1], sA + (sg_m * 16 + 8) * STRIDE + kk, STRIDE);
            simdgroup_load(b[0], sB + kk * STRIDE + (sg_n * 16 + 0), STRIDE, 0, false);
            simdgroup_load(b[1], sB + kk * STRIDE + (sg_n * 16 + 8), STRIDE, 0, false);
            for (int im = 0; im < 2; ++im)
                for (int in = 0; in < 2; ++in)
                    simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[4 * 64];
    threadgroup float* myOut = sOut + sgid * 64;
    for (int im = 0; im < 2; ++im) {
        int rm = m0 + (sg_m * 2 + im) * 8;
        for (int in = 0; in < 2; ++in) {
            int cn = n0 + (sg_n * 2 + in) * 8;
            // Fenced on both sides, so no SIMD group skips a tile. See gemm_sg_core.
            simdgroup_store(acc[im][in], myOut, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = 0; e < 2; ++e) {
                int p64 = int(lane) * 2 + e;
                int gm = rm + (p64 >> 3), gn = cn + (p64 & 7);
                if (gm < p.M && gn < p.N) Out[(size_t)gm * p.c_stride + h * p.N + gn] = half(myOut[p64]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void cn_relpos_softmax_inplace(
    device half* AC          [[buffer(0)]],
    device const half* BD    [[buffer(1)]],
    constant CnAttnParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint2 tpg2 [[threads_per_threadgroup]])
{
    int i = int(tgid.x), h = int(tgid.y), T = p.T;
    if (i >= T || h >= p.H) return;
    uint tpg = tpg2.x;
    int p_shift = (T - 1) - i;
    device half* ac_row       = AC + (size_t)(h * T + i) * p.ac_stride;
    device const half* bd_row = BD + (size_t)(h * T + i) * p.bd_stride;

    threadgroup float s_mx[32], s_sum[32];

    if (T <= int(tpg) * 8) {
        float sv[8];
        int cnt = 0;
        float mx = CN_NEG_LARGE;
        for (int j = int(tid); j < T; j += int(tpg)) {
            float s = float(ac_row[j]) + float(bd_row[j + p_shift]);
            sv[cnt++] = s;
            mx = max(mx, s);
        }
        mx = simd_max(mx);
        if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float g = CN_NEG_LARGE;
            for (uint k = 0; k < (tpg >> 5); ++k) g = max(g, s_mx[k]);
            s_mx[0] = g;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmax = s_mx[0];

        float sum = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            float e = fast::exp2(clamp((sv[k] - gmax) * CN_LOG2E, -115.0f, 0.0f));
            sv[k] = e;
            sum += e;
        }
        sum = simd_sum(sum);
        if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float g = 0.0f;
            for (uint k = 0; k < (tpg >> 5); ++k) g += s_sum[k];
            s_sum[0] = 1.0f / g;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_z = s_sum[0];

        int k = 0;
        for (int j = int(tid); j < T; j += int(tpg)) {
            ac_row[j] = half(sv[k++] * inv_z);
        }
    } else {
        float mx = CN_NEG_LARGE;
        for (int j = int(tid); j < T; j += int(tpg)) {
            float s = float(ac_row[j]) + float(bd_row[j + p_shift]);
            mx = max(mx, s);
        }
        mx = simd_max(mx);
        if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float g = CN_NEG_LARGE;
            for (uint k = 0; k < (tpg >> 5); ++k) g = max(g, s_mx[k]);
            s_mx[0] = g;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmax = s_mx[0];

        float sum = 0.0f;
        for (int j = int(tid); j < T; j += int(tpg)) {
            float s = float(ac_row[j]) + float(bd_row[j + p_shift]);
            sum += fast::exp2(clamp((s - gmax) * CN_LOG2E, -115.0f, 0.0f));
        }
        sum = simd_sum(sum);
        if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float g = 0.0f;
            for (uint k = 0; k < (tpg >> 5); ++k) g += s_sum[k];
            s_sum[0] = 1.0f / g;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_z = s_sum[0];

        for (int j = int(tid); j < T; j += int(tpg)) {
            float s = float(ac_row[j]) + float(bd_row[j + p_shift]);
            ac_row[j] = half(fast::exp2(clamp((s - gmax) * CN_LOG2E, -115.0f, 0.0f)) * inv_z);
        }
    }
    if (int(tid) < p.ac_stride - T) {
        ac_row[T + int(tid)] = half(0.0h);
    }
}

kernel void cn_heads_to_flat(
    device const half* Oh    [[buffer(0)]],
    device half* Out         [[buffer(1)]],
    constant CnAttnParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) // x = d4 [0..Dh/4), y = t [0..T), z = h [0..H)
{
    int d4 = int(gid.x) * 4, t = int(gid.y), h = int(gid.z);
    if (d4 >= p.Dh || t >= p.T || h >= p.H) return;
    int D = p.H * p.Dh;
    *(device half4*)(Out + (size_t)t * D + h * p.Dh + d4) =
        *(device const half4*)(Oh + ((size_t)h * p.T + t) * p.Dh + d4);
}

// O(T)-memory RelPos FlashAttention-2 for Dh = 128 (QKV bias already applied before launch)
kernel void cn_relpos_flash_attn(
    device const half* QKV     [[buffer(0)]],
    device const half* P       [[buffer(1)]],
    device const float* bias_u [[buffer(2)]],
    device const float* bias_v [[buffer(3)]],
    device half* Out           [[buffer(4)]],
    constant CnAttnParams& p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    constexpr int BQ = 32;
    constexpr int BK = 32;
    constexpr int BP = 64;
    constexpr int STRIDE_Q  = 136;
    constexpr int STRIDE_DK = 72;

    int h = int(tgid.y);
    int i0 = int(tgid.x) * BQ;
    int T = p.T;
    if (h >= p.H || i0 >= T) return;

    int D = p.H * p.Dh;
    int stride_qkv = 3 * D;
    int h_off = h * p.Dh;
    int Lpos = 2 * T - 1;
    float scale_log2 = p.scale * CN_LOG2E;

    alignas(16) threadgroup half  sQu[BQ * STRIDE_Q];
    alignas(16) threadgroup half  sQv[BQ * STRIDE_Q];
    alignas(16) threadgroup half  sTile[BP * STRIDE_DK];
    alignas(16) threadgroup half  sProb[BQ * BK];
    alignas(16) threadgroup float sAlpha[BQ];

    int d4 = int(lane) * 4;
    float4 bu = *(device const float4*)(bias_u + h_off + d4);
    float4 bv = *(device const float4*)(bias_v + h_off + d4);

    for (int r = int(sgid); r < BQ; r += 4) {
        int gi = i0 + r;
        if (gi < T) {
            float4 qr = float4(*(device const half4*)(QKV + (size_t)gi * stride_qkv + h_off + d4));
            *(threadgroup half4*)(sQu + r * STRIDE_Q + d4) = half4(qr + bu);
            *(threadgroup half4*)(sQv + r * STRIDE_Q + d4) = half4(qr + bv);
        } else {
            *(threadgroup half4*)(sQu + r * STRIDE_Q + d4) = half4(0.0h);
            *(threadgroup half4*)(sQv + r * STRIDE_Q + d4) = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o_acc[16];
    for (int id = 0; id < 16; ++id) o_acc[id] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float m_row[8], l_row[8];
    for (int r = 0; r < 8; ++r) { m_row[r] = CN_NEG_LARGE; l_row[r] = 0.0f; }

    device const half* K_base = QKV + D + h_off;
    device const half* V_base = QKV + 2 * D + h_off;
    device const half* P_base = P + h_off;

    threadgroup float* sAC = (threadgroup float*)sTile;
    threadgroup float* sBD = (threadgroup float*)sTile + 1024;
    int p_sg_row0 = (3 - int(sgid)) * 8;

    for (int j0 = 0; j0 < T; j0 += BK) {
        simdgroup_float8x8 ac[4];
        simdgroup_float8x8 bd[5];
        for (int n = 0; n < 4; ++n) ac[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int n = 0; n < 5; ++n) bd[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (int jj = int(sgid); jj < BK; jj += 4) {
            int gj = j0 + jj;
            *(threadgroup half4*)(sTile + jj * STRIDE_Q + d4) =
                (gj < T) ? *(device const half4*)(K_base + (size_t)gj * stride_qkv + d4) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (int kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 mq;
            simdgroup_load(mq, sQu + int(sgid) * 8 * STRIDE_Q + kk, STRIDE_Q);
            _Pragma("unroll")
            for (int n = 0; n < 4; ++n) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, sTile + n * 8 * STRIDE_Q + kk, STRIDE_Q, 0, true);
                simdgroup_multiply_accumulate(ac[n], mq, mk, ac[n]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int p_lo = j0 + (T - 1) - (i0 + 31);
        for (int d0 = 0; d0 < 128; d0 += 64) {
            for (int idx = int(tid); idx < BP * 16; idx += 128) {
                int pp = idx >> 4;
                int c4 = (idx & 15) << 2;
                int gp = p_lo + pp;
                *(threadgroup half4*)(sTile + pp * STRIDE_DK + c4) =
                    (gp >= 0 && gp < Lpos) ? *(device const half4*)(P_base + (size_t)gp * D + d0 + c4) : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            _Pragma("unroll")
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 mq;
                simdgroup_load(mq, sQv + int(sgid) * 8 * STRIDE_Q + d0 + kk, STRIDE_Q);
                _Pragma("unroll")
                for (int n = 0; n < 5; ++n) {
                    simdgroup_half8x8 mp;
                    simdgroup_load(mp, sTile + (p_sg_row0 + n * 8) * STRIDE_DK + kk, STRIDE_DK, 0, true);
                    simdgroup_multiply_accumulate(bd[n], mq, mp, bd[n]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int n = 0; n < 4; ++n) simdgroup_store(ac[n], sAC + int(sgid) * 256 + n * 8, 32);
        for (int n = 0; n < 5; ++n) simdgroup_store(bd[n], sBD + int(sgid) * 320 + n * 8, 40);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool need_rescale = false;
        float alpha_r[8];
        int c = int(lane);
        bool valid_c = (j0 + c < T);
        for (int r_sg = 0; r_sg < 8; ++r_sg) {
            int row = int(sgid) * 8 + r_sg;
            float s = valid_c ? ((sAC[row * 32 + c] + sBD[row * 40 + c + (7 - r_sg)]) * scale_log2) : CN_NEG_LARGE;
            float rmax = simd_max(s);
            float m_old = m_row[r_sg];
            float m_new = max(m_old, rmax);
            float alpha = (m_old <= -1e29f) ? 0.0f : fast::exp2(clamp(m_old - m_new, -115.0f, 0.0f));
            if (j0 > 0 && m_new > m_old) need_rescale = true;
            float pv = valid_c ? fast::exp2(clamp(s - m_new, -115.0f, 0.0f)) : 0.0f;
            float rsum = simd_sum(pv);
            sProb[row * 32 + c] = half(pv);
            m_row[r_sg] = m_new;
            l_row[r_sg] = fma(l_row[r_sg], alpha, rsum);
            alpha_r[r_sg] = alpha;
        }
        // Rescale O with a diagonal matrix in this SIMD group's own scores, once all lanes have read them. SIMD groups
        // differ in whether they rescale, so only the products depend on it, not the barriers.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* diag = sAC + int(sgid) * 256;
        for (int e = c; e < 64; e += 32) diag[e] = (e >> 3) == (e & 7) ? alpha_r[e & 7] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (need_rescale) {
            simdgroup_float8x8 scale;
            simdgroup_load(scale, diag, 8);
            _Pragma("unroll")
            for (int n = 0; n < 16; ++n) simdgroup_multiply(o_acc[n], scale, o_acc[n]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int jj = int(sgid); jj < BK; jj += 4) {
            int gj = j0 + jj;
            *(threadgroup half4*)(sTile + jj * STRIDE_Q + d4) =
                (gj < T) ? *(device const half4*)(V_base + (size_t)gj * stride_qkv + d4) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 mp;
            simdgroup_load(mp, sProb + int(sgid) * 8 * 32 + kk, 32);
            _Pragma("unroll")
            for (int n = 0; n < 16; ++n) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, sTile + kk * STRIDE_Q + n * 8, STRIDE_Q, 0, false);
                simdgroup_multiply_accumulate(o_acc[n], mp, mv, o_acc[n]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0) {
        for (int r_sg = 0; r_sg < 8; ++r_sg) {
            sAlpha[int(sgid) * 8 + r_sg] = (l_row[r_sg] > 0.0f) ? (1.0f / l_row[r_sg]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* scratch = sAC + int(sgid) * 512;
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        int base_id = half_idx * 8;
        int d_off   = half_idx * 64;
        _Pragma("unroll")
        for (int k = 0; k < 8; ++k) simdgroup_store(o_acc[base_id + k], scratch + k * 8, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int r_lo = int(lane) >> 4;
        int c4   = (int(lane) & 15) * 4;
        for (int r_sg = r_lo; r_sg < 8; r_sg += 2) {
            int gi = i0 + int(sgid) * 8 + r_sg;
            if (gi < T) {
                float inv_l = sAlpha[int(sgid) * 8 + r_sg];
                float4 v = *(threadgroup const float4*)(scratch + r_sg * 64 + c4) * inv_l;
                *(device half4*)(Out + (size_t)gi * D + h_off + d_off + c4) = half4(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =========================================================================
// 5. Fused Depthwise Conv1d (k=9) + Folded BatchNorm (with dw_b) + SiLU
// =========================================================================

kernel void cn_dwconv1d_k9_silu(
    device const half* x       [[buffer(0)]], // [T, D]
    device const float* dw_w   [[buffer(1)]], // [D, 9] (BN-folded)
    device const float* dw_b   [[buffer(2)]], // [D]    (dw_b + BN-folded)
    device half* y             [[buffer(3)]], // [T, D]
    constant CnDwConvParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])    // x = c, y = t
{
    int c = int(gid.x), t = int(gid.y);
    if (c >= p.D || t >= p.T) return;
    device const float* wc = dw_w + (size_t)c * 9;
    float acc = dw_b[c];
    for (int k = 0; k < 9; ++k) {
        int ti = t + k - 4;
        if (ti >= 0 && ti < p.T) {
            acc += float(x[(size_t)ti * p.D + c]) * wc[k];
        }
    }
    y[(size_t)t * p.D + c] = half(cn_silu(acc));
}

// =========================================================================
// 6. Cross-Attention xKV Split (FP16 & Group-32 Q8, supports Dh <= 128)
// =========================================================================

struct CnXkvSplitParams {
    int T;
    int D;
    int H;
    int Dh;
    int add_bias;
};

kernel void cn_xkv_split_f16(
    device const half* xkv       [[buffer(0)]], // [T, 2*D]
    device const float* bias     [[buffer(1)]], // [2*D]
    device half* xK              [[buffer(2)]], // [H, T, Dh]
    device half* xV              [[buffer(3)]], // [H, T, Dh]
    constant CnXkvSplitParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])      // x = d4 [0..Dh/4), y = t [0..T), z = h [0..H)
{
    int d4 = int(gid.x) * 4, t = int(gid.y), h = int(gid.z);
    if (d4 >= p.Dh || t >= p.T || h >= p.H) return;
    int h_off = h * p.Dh + d4;
    size_t src_row = (size_t)t * (size_t)(2 * p.D);
    size_t dst_off = ((size_t)h * p.T + t) * p.Dh + d4;
    float4 kv = float4(*(device const half4*)(xkv + src_row + h_off));
    float4 vv = float4(*(device const half4*)(xkv + src_row + p.D + h_off));
    if (p.add_bias) {
        kv += *(device const float4*)(bias + h_off);
        vv += *(device const float4*)(bias + p.D + h_off);
    }
    *(device half4*)(xK + dst_off) = half4(kv);
    *(device half4*)(xV + dst_off) = half4(vv);
}

// 1 threadgroup (Dh threads = 4 simdgroups for Dh=128) per (t, h)
kernel void cn_xkv_split_q8(
    device const half* xkv       [[buffer(0)]], // [T, 2*D]
    device const float* bias     [[buffer(1)]], // [2*D]
    device char* xK_q8           [[buffer(2)]], // [H, T, Dh]
    device half* xK_s8           [[buffer(3)]], // [H, T, Dh/32]
    device char* xV_q8           [[buffer(4)]], // [H, T, Dh]
    device half* xV_s8           [[buffer(5)]], // [H, T, Dh/32]
    constant CnXkvSplitParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = t, y = h
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    int t = int(tgid.x), h = int(tgid.y), d = int(tid);
    if (t >= p.T || h >= p.H || d >= p.Dh) return;
    int nGroups = p.Dh >> 5;
    size_t src_row = (size_t)t * (size_t)(2 * p.D);
    int h_off = h * p.Dh + d;
    float kv = float(xkv[src_row + h_off]);
    float vv = float(xkv[src_row + p.D + h_off]);

    if (p.add_bias) {
        kv += bias[h_off];
        vv += bias[p.D + h_off];
    }

    float amax_k = simd_max(fabs(kv));
    float amax_v = simd_max(fabs(vv));
    float sk = (amax_k > 0.0f) ? (amax_k / 127.0f) : 1.0f;
    float sv = (amax_v > 0.0f) ? (amax_v / 127.0f) : 1.0f;

    size_t dst_off = ((size_t)h * p.T + t) * p.Dh + d;
    xK_q8[dst_off] = char(clamp(rint(kv / sk), -127.0f, 127.0f));
    xV_q8[dst_off] = char(clamp(rint(vv / sv), -127.0f, 127.0f));
    if (lane == 0) {
        size_t soff = ((size_t)h * p.T + t) * nGroups + int(sgid);
        xK_s8[soff] = half(sk);
        xV_s8[soff] = half(sv);
    }
}

// =========================================================================
// 7. Canary Decoder Dh <= 128 Self-Attn, Split-K Cross-Attn, and ReLU
//    CnDecState matches tfmetal::DecState byte-for-byte!
// =========================================================================

struct CnDecState {
    int pos;
    int step;
    int max_steps;
    int prompt_len;
    int beam_size;
    int active_beams;
    int done;
    int n_finished;
    int target_finished;
    float length_penalty;
    int eot_id;
    int no_ts_id;
    int ts_begin_id;
    int blank_tok_id;
    int use_ts_rules;
    int suppress_blank;
    int max_init_ts;
    int eos_id;
    int no_repeat_ngram;
    int forced_bos_id;
    int ping;
    int best_fin_idx;
    int pad0;
    int pad1;

    int   cur_tok[CN_MAX_BEAMS];
    float beam_score[CN_MAX_BEAMS];
    int   seq_len[CN_MAX_BEAMS];

    float fin_score[CN_MAX_FIN_HYP];
    float fin_cum_lp[CN_MAX_FIN_HYP];
    int   fin_len[CN_MAX_FIN_HYP];

    int    out_tokens[2][CN_MAX_BEAMS][CN_MAX_DEC_CTX];
    int    fin_tokens[CN_MAX_FIN_HYP][CN_MAX_DEC_CTX];
    int8_t kv_map[2][CN_MAX_BEAMS][CN_MAX_DEC_CTX];
};

struct CnDecSelfAttnParams {
    int D, H, Dh, max_ctx, is_prefill, M;
    float scale;
};

// Split prompt projections into FP32 queries and the beam-zero FP16 KV cache.
kernel void cn_prefill_qkv_split(
    device const float4* qkv [[buffer(0)]],
    device float4* q [[buffer(1)]],
    device half4* k [[buffer(2)]],
    device half4* v [[buffer(3)]],
    constant CnDecSelfAttnParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d4 = int(gid.x), row = int(gid.y);
    int D4 = p.D / 4, Dh4 = p.Dh / 4;
    if (d4 >= D4 || row >= p.M) return;
    size_t src = (size_t)row * 3 * D4 + d4;
    size_t kv = ((size_t)(d4 / Dh4) * p.max_ctx + row) * Dh4 + d4 % Dh4;
    q[(size_t)row * D4 + d4] = qkv[src];
    k[kv] = half4(qkv[src + D4]);
    v[kv] = half4(qkv[src + 2 * D4]);
}

// Causal self-attention supporting Dh <= 128 (4 dims/lane, 4 simdgroups = 128 threads/TG)
kernel void cn_dec_self_attn_d128(
    device const CnDecState* st    [[buffer(0)]],
    device const float* Q          [[buffer(1)]],
    device const half* self_K      [[buffer(2)]],
    device const half* self_V      [[buffer(3)]],
    device float* Out              [[buffer(4)]],
    constant CnDecSelfAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (!p.is_prefill && st->done) return;
    int h = int(tgid.x), b = int(tgid.y);
    int M = p.is_prefill ? p.M : st->active_beams;
    if (h >= p.H || b >= M) return;

    int cur_pos = p.is_prefill ? b : st->pos;
    int ping = st->ping;
    int d0 = int(lane), d1 = int(lane) + 32, d2 = int(lane) + 64, d3 = int(lane) + 96;
    bool in0 = (d0 < p.Dh), in1 = (d1 < p.Dh), in2 = (d2 < p.Dh), in3 = (d3 < p.Dh);

    float scale_log2e = p.scale * CN_LOG2E;
    device const float* qb = Q + (size_t)b * p.D + h * p.Dh;
    float q0 = in0 ? (qb[d0] * scale_log2e) : 0.0f;
    float q1 = in1 ? (qb[d1] * scale_log2e) : 0.0f;
    float q2 = in2 ? (qb[d2] * scale_log2e) : 0.0f;
    float q3 = in3 ? (qb[d3] * scale_log2e) : 0.0f;

    float m_sg = -INFINITY, l_sg = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = int(sgid); t <= cur_pos; t += 4) {
        int src_b = p.is_prefill ? 0 : ((t == cur_pos) ? b : int(st->kv_map[ping][b][t]));
        size_t kv_off = (((size_t)src_b * p.H + h) * p.max_ctx + t) * p.Dh;
        float k0 = in0 ? float(self_K[kv_off + d0]) : 0.0f;
        float k1 = in1 ? float(self_K[kv_off + d1]) : 0.0f;
        float k2 = in2 ? float(self_K[kv_off + d2]) : 0.0f;
        float k3 = in3 ? float(self_K[kv_off + d3]) : 0.0f;
        float score = simd_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);

        float val0 = in0 ? float(self_V[kv_off + d0]) : 0.0f;
        float val1 = in1 ? float(self_V[kv_off + d1]) : 0.0f;
        float val2 = in2 ? float(self_V[kv_off + d2]) : 0.0f;
        float val3 = in3 ? float(self_V[kv_off + d3]) : 0.0f;

        if (m_sg == -INFINITY) {
            m_sg = score;
            l_sg = 1.0f;
            o0 = val0; o1 = val1; o2 = val2; o3 = val3;
        } else if (score > m_sg) {
            float alpha = fast::exp2(clamp(m_sg - score, -115.0f, 0.0f));
            l_sg = l_sg * alpha + 1.0f;
            m_sg = score;
            o0 = fma(o0, alpha, val0);
            o1 = fma(o1, alpha, val1);
            o2 = fma(o2, alpha, val2);
            o3 = fma(o3, alpha, val3);
        } else {
            float w = fast::exp2(clamp(score - m_sg, -115.0f, 0.0f));
            l_sg += w;
            o0 = fma(w, val0, o0);
            o1 = fma(w, val1, o1);
            o2 = fma(w, val2, o2);
            o3 = fma(w, val3, o3);
        }
    }

    threadgroup float s_m[4], s_l[4], s_o[4 * 128];
    if (lane == 0) { s_m[sgid] = m_sg; s_l[sgid] = l_sg; }
    if (in0) s_o[sgid * 128 + d0] = o0;
    if (in1) s_o[sgid * 128 + d1] = o1;
    if (in2) s_o[sgid * 128 + d2] = o2;
    if (in3) s_o[sgid * 128 + d3] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0) {
        float mg = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
        float lg = 0.0f, og0 = 0.0f, og1 = 0.0f, og2 = 0.0f, og3 = 0.0f;
        for (int s = 0; s < 4; ++s) {
            if (s_l[s] > 0.0f) {
                float w = fast::exp2(clamp(s_m[s] - mg, -115.0f, 0.0f));
                lg += s_l[s] * w;
                if (in0) og0 = fma(s_o[s * 128 + d0], w, og0);
                if (in1) og1 = fma(s_o[s * 128 + d1], w, og1);
                if (in2) og2 = fma(s_o[s * 128 + d2], w, og2);
                if (in3) og3 = fma(s_o[s * 128 + d3], w, og3);
            }
        }
        float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        device float* ob = Out + (size_t)b * p.D + h * p.Dh;
        if (in0) ob[d0] = og0 * inv_l;
        if (in1) ob[d1] = og1 * inv_l;
        if (in2) ob[d2] = og2 * inv_l;
        if (in3) ob[d3] = og3 * inv_l;
    }
}

struct CnDecCrossAttnParams {
    int D, H, Dh, enc_len, is_prefill, M, xkv_q8;
    float scale;
};

// Split-K=8 multi-beam cross-attention for Dh <= 128 (partials stride = 130 floats: 128 + mg + lg)
template <int CAP>
kernel void cn_dec_cross_attn_split_d128(
    device const CnDecState* st      [[buffer(0)]],
    device const float* Q            [[buffer(1)]],
    device const void* xK            [[buffer(2)]],
    device const half* xK_s          [[buffer(3)]],
    device const void* xV            [[buffer(4)]],
    device const half* xV_s          [[buffer(5)]],
    device float* partials           [[buffer(6)]],
    constant CnDecCrossAttnParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (!p.is_prefill && st->done) return;
    int split = int(tgid.x), h = int(tgid.y), b0 = int(tgid.z) * CAP;
    int M = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, M - b0);
    if (h >= p.H || B <= 0) return;

    int chunk = (p.enc_len + CN_XATTN_SPLIT - 1) / CN_XATTN_SPLIT;
    int t_start = split * chunk;
    int t_end   = min(t_start + chunk, p.enc_len);

    int d0 = int(lane), d1 = int(lane) + 32, d2 = int(lane) + 64, d3 = int(lane) + 96;
    bool in0 = (d0 < p.Dh), in1 = (d1 < p.Dh), in2 = (d2 < p.Dh), in3 = (d3 < p.Dh);

    float scale_log2e = p.scale * CN_LOG2E;
    float q0[CAP], q1[CAP], q2[CAP], q3[CAP];
    float m_sg[CAP], l_sg[CAP], o0[CAP], o1[CAP], o2[CAP], o3[CAP];

    _Pragma("unroll")
    for (int b = 0; b < CAP; ++b) {
        if (b < B) {
            device const float* qb = Q + (size_t)(b0 + b) * p.D + h * p.Dh;
            q0[b] = in0 ? (qb[d0] * scale_log2e) : 0.0f;
            q1[b] = in1 ? (qb[d1] * scale_log2e) : 0.0f;
            q2[b] = in2 ? (qb[d2] * scale_log2e) : 0.0f;
            q3[b] = in3 ? (qb[d3] * scale_log2e) : 0.0f;
        } else {
            q0[b] = 0.0f; q1[b] = 0.0f; q2[b] = 0.0f; q3[b] = 0.0f;
        }
        m_sg[b] = -INFINITY; l_sg[b] = 0.0f;
        o0[b] = 0.0f; o1[b] = 0.0f; o2[b] = 0.0f; o3[b] = 0.0f;
    }

    size_t h_base = (size_t)h * p.enc_len;
    if (p.xkv_q8 == 0) {
        device const half* xKh = ((device const half*)xK) + h_base * p.Dh;
        device const half* xVh = ((device const half*)xV) + h_base * p.Dh;
        for (int t = t_start + int(sgid); t < t_end; t += 4) {
            size_t off = (size_t)t * p.Dh;
            float k0 = in0 ? float(xKh[off + d0]) : 0.0f;
            float k1 = in1 ? float(xKh[off + d1]) : 0.0f;
            float k2 = in2 ? float(xKh[off + d2]) : 0.0f;
            float k3 = in3 ? float(xKh[off + d3]) : 0.0f;
            float val0 = in0 ? float(xVh[off + d0]) : 0.0f;
            float val1 = in1 ? float(xVh[off + d1]) : 0.0f;
            float val2 = in2 ? float(xVh[off + d2]) : 0.0f;
            float val3 = in3 ? float(xVh[off + d3]) : 0.0f;
            _Pragma("unroll")
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    float score = simd_sum(q0[b] * k0 + q1[b] * k1 + q2[b] * k2 + q3[b] * k3);
                    if (m_sg[b] == -INFINITY) {
                        m_sg[b] = score; l_sg[b] = 1.0f;
                        o0[b] = val0; o1[b] = val1; o2[b] = val2; o3[b] = val3;
                    } else if (score > m_sg[b]) {
                        float alpha = fast::exp2(clamp(m_sg[b] - score, -115.0f, 0.0f));
                        l_sg[b] = l_sg[b] * alpha + 1.0f;
                        m_sg[b] = score;
                        o0[b] = fma(o0[b], alpha, val0);
                        o1[b] = fma(o1[b], alpha, val1);
                        o2[b] = fma(o2[b], alpha, val2);
                        o3[b] = fma(o3[b], alpha, val3);
                    } else {
                        float w = fast::exp2(clamp(score - m_sg[b], -115.0f, 0.0f));
                        l_sg[b] += w;
                        o0[b] = fma(w, val0, o0[b]);
                        o1[b] = fma(w, val1, o1[b]);
                        o2[b] = fma(w, val2, o2[b]);
                        o3[b] = fma(w, val3, o3[b]);
                    }
                }
            }
        }
    } else {
        int nGroups = p.Dh >> 5;
        device const char* xKh  = ((device const char*)xK) + h_base * p.Dh;
        device const half* xKsh = xK_s + h_base * nGroups;
        device const char* xVh  = ((device const char*)xV) + h_base * p.Dh;
        device const half* xVsh = xV_s + h_base * nGroups;
        for (int t = t_start + int(sgid); t < t_end; t += 4) {
            size_t off = (size_t)t * p.Dh;
            size_t soff = (size_t)t * nGroups;
            float ks0 = in0 ? float(xKsh[soff + 0]) : 0.0f;
            float ks1 = in1 ? float(xKsh[soff + 1]) : 0.0f;
            float ks2 = in2 ? float(xKsh[soff + 2]) : 0.0f;
            float ks3 = in3 ? float(xKsh[soff + 3]) : 0.0f;
            float vs0 = in0 ? float(xVsh[soff + 0]) : 0.0f;
            float vs1 = in1 ? float(xVsh[soff + 1]) : 0.0f;
            float vs2 = in2 ? float(xVsh[soff + 2]) : 0.0f;
            float vs3 = in3 ? float(xVsh[soff + 3]) : 0.0f;
            float k0 = in0 ? (float(xKh[off + d0]) * ks0) : 0.0f;
            float k1 = in1 ? (float(xKh[off + d1]) * ks1) : 0.0f;
            float k2 = in2 ? (float(xKh[off + d2]) * ks2) : 0.0f;
            float k3 = in3 ? (float(xKh[off + d3]) * ks3) : 0.0f;
            float val0 = in0 ? (float(xVh[off + d0]) * vs0) : 0.0f;
            float val1 = in1 ? (float(xVh[off + d1]) * vs1) : 0.0f;
            float val2 = in2 ? (float(xVh[off + d2]) * vs2) : 0.0f;
            float val3 = in3 ? (float(xVh[off + d3]) * vs3) : 0.0f;
            _Pragma("unroll")
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    float score = simd_sum(q0[b] * k0 + q1[b] * k1 + q2[b] * k2 + q3[b] * k3);
                    if (m_sg[b] == -INFINITY) {
                        m_sg[b] = score; l_sg[b] = 1.0f;
                        o0[b] = val0; o1[b] = val1; o2[b] = val2; o3[b] = val3;
                    } else if (score > m_sg[b]) {
                        float alpha = fast::exp2(clamp(m_sg[b] - score, -115.0f, 0.0f));
                        l_sg[b] = l_sg[b] * alpha + 1.0f;
                        m_sg[b] = score;
                        o0[b] = fma(o0[b], alpha, val0);
                        o1[b] = fma(o1[b], alpha, val1);
                        o2[b] = fma(o2[b], alpha, val2);
                        o3[b] = fma(o3[b], alpha, val3);
                    } else {
                        float w = fast::exp2(clamp(score - m_sg[b], -115.0f, 0.0f));
                        l_sg[b] += w;
                        o0[b] = fma(w, val0, o0[b]);
                        o1[b] = fma(w, val1, o1[b]);
                        o2[b] = fma(w, val2, o2[b]);
                        o3[b] = fma(w, val3, o3[b]);
                    }
                }
            }
        }
    }

    threadgroup float s_m[4], s_l[4], s_o[4 * 128];
    for (int b = 0; b < B; ++b) {
        if (lane == 0) { s_m[sgid] = m_sg[b]; s_l[sgid] = l_sg[b]; }
        if (in0) s_o[sgid * 128 + d0] = o0[b];
        if (in1) s_o[sgid * 128 + d1] = o1[b];
        if (in2) s_o[sgid * 128 + d2] = o2[b];
        if (in3) s_o[sgid * 128 + d3] = o3[b];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0) {
            float mg = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
            float lg = 0.0f, og0 = 0.0f, og1 = 0.0f, og2 = 0.0f, og3 = 0.0f;
            for (int s = 0; s < 4; ++s) {
                if (s_l[s] > 0.0f) {
                    float w = fast::exp2(clamp(s_m[s] - mg, -115.0f, 0.0f));
                    lg += s_l[s] * w;
                    if (in0) og0 = fma(s_o[s * 128 + d0], w, og0);
                    if (in1) og1 = fma(s_o[s * 128 + d1], w, og1);
                    if (in2) og2 = fma(s_o[s * 128 + d2], w, og2);
                    if (in3) og3 = fma(s_o[s * 128 + d3], w, og3);
                }
            }
            size_t po = (((size_t)(b0 + b) * p.H + h) * CN_XATTN_SPLIT + split) * 130;
            if (in0) partials[po + d0] = og0;
            if (in1) partials[po + d1] = og1;
            if (in2) partials[po + d2] = og2;
            if (in3) partials[po + d3] = og3;
            if (lane == 0) { partials[po + 128] = mg; partials[po + 129] = lg; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("cn_dec_cross_attn_split_d128_b1")]] kernel void cn_dec_cross_attn_split_d128<1>(device const CnDecState*, device const float*, device const void*, device const half*, device const void*, device const half*, device float*, constant CnDecCrossAttnParams&, uint3, uint, uint, uint);
template [[host_name("cn_dec_cross_attn_split_d128_b3")]] kernel void cn_dec_cross_attn_split_d128<3>(device const CnDecState*, device const float*, device const void*, device const half*, device const void*, device const half*, device float*, constant CnDecCrossAttnParams&, uint3, uint, uint, uint);
template [[host_name("cn_dec_cross_attn_split_d128_b5")]] kernel void cn_dec_cross_attn_split_d128<5>(device const CnDecState*, device const float*, device const void*, device const half*, device const void*, device const half*, device float*, constant CnDecCrossAttnParams&, uint3, uint, uint, uint);
template [[host_name("cn_dec_cross_attn_split_d128_b8")]] kernel void cn_dec_cross_attn_split_d128<8>(device const CnDecState*, device const float*, device const void*, device const half*, device const void*, device const half*, device float*, constant CnDecCrossAttnParams&, uint3, uint, uint, uint);

kernel void cn_dec_cross_attn_reduce_d128(
    device const CnDecState* st      [[buffer(0)]],
    device const float* partials     [[buffer(1)]],
    device float* Out                [[buffer(2)]],
    constant CnDecCrossAttnParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    if (!p.is_prefill && st->done) return;
    int h = int(tgid.x), b = int(tgid.y), d = int(tid);
    int M = p.is_prefill ? p.M : st->active_beams;
    if (h >= p.H || b >= M || d >= p.Dh) return;

    size_t base = ((size_t)b * p.H + h) * CN_XATTN_SPLIT * 130;
    float mg = -INFINITY;
    for (int s = 0; s < CN_XATTN_SPLIT; ++s) {
        if (partials[base + s * 130 + 129] > 0.0f) mg = max(mg, partials[base + s * 130 + 128]);
    }
    float lg = 0.0f, og = 0.0f;
    for (int s = 0; s < CN_XATTN_SPLIT; ++s) {
        float ls = partials[base + s * 130 + 129];
        if (ls > 0.0f) {
            float w = fast::exp2(clamp(partials[base + s * 130 + 128] - mg, -115.0f, 0.0f));
            lg += ls * w;
            og = fma(partials[base + s * 130 + d], w, og);
        }
    }
    Out[(size_t)b * p.D + h * p.Dh + d] = (lg > 0.0f) ? (og / lg) : 0.0f;
}

struct CnDecActParams {
    int N;
    int M;
    int is_prefill;
    int pad0;
};

kernel void cn_dec_relu_inplace_f32(
    device const CnDecState* st [[buffer(0)]],
    device float4* x            [[buffer(1)]],
    constant CnDecActParams& p  [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (!p.is_prefill && st->done) return;
    int B = p.is_prefill ? p.M : st->active_beams;
    int n4 = (B * p.N) >> 2;
    if (int(gid) >= n4) return;
    x[gid] = max(x[gid], float4(0.0f));
}
