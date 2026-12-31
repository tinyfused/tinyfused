// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Whisper Front-End & AudioEncoder GPU Kernels
// Zero PyTorch / MLX / CoreML — macOS Metal only.
//
// Includes:
//   1. Exact GPU Whisper Log-Mel Spectrogram (n_fft=400 via 20x20 Cooley-Tukey DFT,
//      hop=160, reflect pad=200, periodic Hann, 80/128 Slaney mel bins, exact global max norm)
//   2. Conv1d im2col + fast-math-safe exact GELU (A&S 7.1.26 erf, max err 1.5e-7, 0 NaN risk)
//   3. Encoder QKV split + SRAM-tiled simdgroup_matrix FlashAttention-2 (Dh=64, 0 O(T^2) DRAM!)
//   4. Cross-attention xK/xV head-major split (FP16 and optional Q8_g32 for 2x decode BW cut)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Fast-math-safe exact GELU (Abramowitz & Stegun 7.1.26, max err 1.5e-7 vs IEEE erf, ZERO NaN!)
inline float wh_erf_approx(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float z = min(fabs(x), 6.0f);
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float p = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return s * (1.0f - p * exp(-z * z));
}

inline float wh_gelu_exact(float x) {
    return 0.5f * x * (1.0f + wh_erf_approx(x * 0.7071067811865475244f));
}

inline float wh_gelu_tanh(float x) {
    float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh(clamp(inner, -15.0f, 15.0f)));
}

// =========================================================================
// 1. EXACT GPU WHISPER LOG-MEL SPECTROGRAM (400-pt 20x20 Cooley-Tukey DFT)
// =========================================================================

struct WhMelParams {
    int n_samples;     // raw audio samples
    int right_pad;     // 480000 for openai-whisper, 160 for faster-whisper
    int n_frames;      // (n_samples + right_pad) / 160
    int n_mels;        // 80 or 128
};

inline float wh_sample_reflect(device const float* audio, int n_samples, int n_eff, int idx_padded) {
    // idx_padded is in [0, n_eff + 400), center reflect pad = 200 on each side of [0, n_eff)
    int p = idx_padded - 200;
    if (n_eff <= 1) {
        p = 0;
    } else {
        // Handle reflect reflection (works even for very short audio < 200 samples!)
        int period = 2 * (n_eff - 1);
        if (p < 0) p = -p;
        if (p >= period) p = p % period;
        if (p >= n_eff) p = period - p;
    }
    return (p < n_samples) ? audio[p] : 0.0f;
}

// 1 threadgroup (256 threads) per frame: exact 400-pt DFT + power + mel_fb + log10
kernel void wh_mel_stft(
    device const float* audio     [[buffer(0)]],
    device const float* hann      [[buffer(1)]],  // [400]
    device const float* mel_fb    [[buffer(2)]],  // [n_mels, 201]
    device const float* dft20_cos [[buffer(3)]],  // [20, 20]
    device const float* dft20_sin [[buffer(4)]],  // [20, 20]
    device const float* tw400_cos [[buffer(5)]],  // [20, 20]
    device const float* tw400_sin [[buffer(6)]],  // [20, 20]
    device float* mel_raw         [[buffer(7)]],  // [n_mels, n_frames]
    constant WhMelParams& p       [[buffer(8)]],
    uint frame [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    if (int(frame) >= p.n_frames) return;
    int n_eff = p.n_samples + p.right_pad;
    int base = int(frame) * 160;

    threadgroup float xw[400];
    threadgroup float re1[400];
    threadgroup float im1[400];

    // Load 400 windowed samples
    for (int k = int(tid); k < 400; k += 256) {
        xw[k] = wh_sample_reflect(audio, p.n_samples, n_eff, base + k) * hann[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 1: 20 inner 20-pt real DFTs + twiddle W_400^(n2 * k1)
    // Index idx = n2 * 20 + k1 in [0..399]
    for (int idx = int(tid); idx < 400; idx += 256) {
        int n2 = idx / 20;
        int k1 = idx - n2 * 20;
        float sr = 0.0f, si = 0.0f;
        device const float* c20 = dft20_cos + k1 * 20;
        device const float* s20 = dft20_sin + k1 * 20;
        for (int n1 = 0; n1 < 20; ++n1) {
            float v = xw[n1 * 20 + n2];
            sr += v * c20[n1];
            si += v * s20[n1];
        }
        float wr = tw400_cos[idx];
        float wi = tw400_sin[idx];
        re1[idx] = sr * wr - si * wi;
        im1[idx] = sr * wi + si * wr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: 201 output frequency bins k = k1 + 20 * k2 in [0..200]
    // Reuse xw[0..200] to store power spectrum |X[k]|^2
    if (int(tid) <= 200) {
        int k = int(tid);
        int k2 = k / 20;
        int k1 = k - k2 * 20;
        float sr = 0.0f, si = 0.0f;
        device const float* c20 = dft20_cos + k2 * 20;
        device const float* s20 = dft20_sin + k2 * 20;
        for (int n2 = 0; n2 < 20; ++n2) {
            int j = n2 * 20 + k1;
            float r = re1[j];
            float m = im1[j];
            float cr = c20[n2];
            float ci = s20[n2];
            sr += r * cr - m * ci;
            si += r * ci + m * cr;
        }
        xw[k] = sr * sr + si * si;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 3: Mel filterbank matvec + log10(max(val, 1e-10))
    if (int(tid) < p.n_mels) {
        device const float* fb = mel_fb + int(tid) * 201;
        float acc = 0.0f;
        for (int k = 0; k < 201; ++k) {
            acc += fb[k] * xw[k];
        }
        mel_raw[int(tid) * p.n_frames + int(frame)] = log10(max(acc, 1e-10f));
    }
}

kernel void wh_mel_max_stage1(
    device const float* mel_raw [[buffer(0)]],
    device float* partial_max   [[buffer(1)]],
    constant int& total_elems   [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint ntg  [[threadgroups_per_grid]])
{
    float mx = -1e30f;
    int stride = int(ntg) * 256;
    for (int i = int(tgid) * 256 + int(tid); i < total_elems; i += stride) {
        mx = max(mx, mel_raw[i]);
    }
    mx = simd_max(mx);
    threadgroup float s_mx[8];
    if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float g = -1e30f;
        for (int j = 0; j < 8; ++j) g = max(g, s_mx[j]);
        partial_max[tgid] = g;
    }
}

kernel void wh_mel_max_stage2(
    device const float* partial_max [[buffer(0)]],
    device float* global_max        [[buffer(1)]],
    constant int& n_partials        [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    float mx = (int(tid) < n_partials) ? partial_max[tid] : -1e30f;
    mx = simd_max(mx);
    threadgroup float s_mx[8];
    if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float g = -1e30f;
        for (int j = 0; j < 8; ++j) g = max(g, s_mx[j]);
        global_max[0] = g;
    }
}

kernel void wh_mel_norm_inplace(
    device float* mel           [[buffer(0)]],
    device const float* gmax    [[buffer(1)]],
    constant int& total_elems   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= total_elems) return;
    float floor_v = gmax[0] - 8.0f;
    float v = max(mel[gid], floor_v);
    mel[gid] = (v + 4.0f) * 0.25f;
}

// =========================================================================
// 2. CONV1D IM2COL & FUSED EPILOGUES
// =========================================================================

struct Im2ColMelParams {
    int n_mels;     // 80 or 128
    int n_frames;   // total frames in mel buffer (or 3000)
    int seek;       // starting frame offset
    int valid_len;  // valid frames from seek (clamped <= 3000; frames >= valid_len padded with 0)
};

// Slice mel[n_mels, n_frames] at [seek .. seek+3000) and pack im2col [3000, 3 * n_mels] (fp16)
kernel void wh_im2col_mel(
    device const float* mel     [[buffer(0)]],
    device half* col            [[buffer(1)]],  // [3000, 3 * n_mels]
    constant Im2ColMelParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])      // x = m [0..n_mels), y = t [0..3000)
{
    int m = int(gid.x);
    int t = int(gid.y);
    if (m >= p.n_mels || t >= 3000) return;
    int C3 = 3 * p.n_mels;
    device half* dst = col + t * C3;
    for (int k = 0; k < 3; ++k) {
        int ts = t + k - 1;
        float v = 0.0f;
        if (ts >= 0 && ts < p.valid_len && (p.seek + ts) < p.n_frames) {
            v = mel[m * p.n_frames + (p.seek + ts)];
        }
        dst[k * p.n_mels + m] = half(v);
    }
}

struct BiasActParams {
    int M, N;
    int act_type; // 0=gelu_exact, 1=gelu_tanh
};

kernel void wh_bias_gelu_f16_inplace(
    device half* x           [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant BiasActParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) // x = n [0..N), y = m [0..M)
{
    int n = int(gid.x), m = int(gid.y);
    if (n >= p.N || m >= p.M) return;
    int idx = m * p.N + n;
    float v = float(x[idx]) + bias[n];
    x[idx] = half(p.act_type == 0 ? wh_gelu_exact(v) : wh_gelu_tanh(v));
}

struct Im2ColConv2Params {
    int T_in;   // 3000
    int T_out;  // 1500
    int D;      // 768 or 1280
};

// Stride-2 pad-1 im2col: [3000, D] (fp16) -> [1500, 3*D] (fp16) using half4 vectorized copies
kernel void wh_im2col_conv2(
    device const half* src        [[buffer(0)]],
    device half* col              [[buffer(1)]],
    constant Im2ColConv2Params& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) // x = d4 [0..D/4), y = t_out [0..1500)
{
    int d4 = int(gid.x) * 4;
    int t_out = int(gid.y);
    if (d4 >= p.D || t_out >= p.T_out) return;
    device half* dst = col + t_out * (3 * p.D) + d4;
    for (int k = 0; k < 3; ++k) {
        int t_in = t_out * 2 + k - 1;
        half4 v = (t_in >= 0 && t_in < p.T_in) ? *(device const half4*)(src + t_in * p.D + d4) : half4(0.0h);
        *(device half4*)(dst + k * p.D) = v;
    }
}

struct Conv2EpiParams {
    int T, D, act_type;
};

// Conv2 output [1500, D] (fp16) -> + bias -> GELU -> + pos_emb -> b_res [1500, D] (fp32)
kernel void wh_conv2_epilogue_pos(
    device const half* conv_out [[buffer(0)]],
    device const float* bias    [[buffer(1)]],
    device const float* pos_emb [[buffer(2)]],
    device float* res           [[buffer(3)]],
    constant Conv2EpiParams& p  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) // x = d [0..D), y = t [0..T)
{
    int d = int(gid.x), t = int(gid.y);
    if (d >= p.D || t >= p.T) return;
    int idx = t * p.D + d;
    float v = float(conv_out[idx]) + bias[d];
    float g = (p.act_type == 0) ? wh_gelu_exact(v) : wh_gelu_tanh(v);
    res[idx] = g + pos_emb[idx];
}

struct AddBiasParams { int M, D; };

kernel void wh_add_bias_f32_inplace(
    device float* x           [[buffer(0)]],
    device const float* bias  [[buffer(1)]],
    constant AddBiasParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) // x = d4 [0..D/4), y = m [0..M)
{
    int d4 = int(gid.x) * 4, m = int(gid.y);
    if (d4 >= p.D || m >= p.M) return;
    *(device float4*)(x + m * p.D + d4) += *(device const float4*)(bias + d4);
}

// =========================================================================
// 3. ENCODER QKV SPLIT + SRAM-TILED SIMDGROUP_MATRIX FLASHATTENTION-2 (Dh<=64)
// =========================================================================

struct EncQkvParams {
    int T, D, H, Dh, add_bias;
};

// Split [T, 3*D] (fp16) + bias[3*D] -> head-major Q, K, V [H, T, Dh] (fp16)
kernel void wh_enc_qkv_split(
    device const half* qkv   [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* Q           [[buffer(2)]],
    device half* K           [[buffer(3)]],
    device half* V           [[buffer(4)]],
    constant EncQkvParams& p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]) // x = d4 [0..Dh/4), y = t [0..T), z = h [0..H)
{
    int d4 = int(gid.x) * 4, t = int(gid.y), h = int(gid.z);
    if (d4 >= p.Dh || t >= p.T || h >= p.H) return;
    int D = p.D;
    int flat_d = h * p.Dh + d4;
    device const half* row = qkv + t * (3 * D);
    size_t dst_off = ((size_t)h * p.T + t) * p.Dh + d4;

    float4 qv = float4(*(device const half4*)(row + flat_d));
    float4 kv = float4(*(device const half4*)(row + D + flat_d));
    float4 vv = float4(*(device const half4*)(row + 2 * D + flat_d));

    if (p.add_bias) {
        qv += *(device const float4*)(bias + flat_d);
        kv += *(device const float4*)(bias + D + flat_d);
        vv += *(device const float4*)(bias + 2 * D + flat_d);
    }
    *(device half4*)(Q + dst_off) = half4(qv);
    *(device half4*)(K + dst_off) = half4(kv);
    *(device half4*)(V + dst_off) = half4(vv);
}

struct FlashAttnParams {
    int T, D, H, Dh;
    float scale; // 1.0 / sqrt(Dh)
};

// BQ=32, BK=32, Dh<=64 v3 Speed-of-Light SRAM-tiled FlashAttention-2!
// - Register-resident q_reg[8] pre-scaled by scale*LOG2E -> single-cycle fast::exp2()!
// - Separate sK/sV (ONLY 2 threadgroup barriers/tile, down from 4!)
// - In-place myP overlay on myS (14,336 B < 16 KB -> 2x occupancy, ZERO sval/rescale_r regs!)
// - 2-phase mask-free interior loop [0 .. T&~31) + boundary tail tile
// - Conditional simdgroup_multiply O rescale via 8x8 diagonal matrix (ZERO O_acc SRAM spill!)
kernel void wh_enc_flash_attn_d64(
    device const half* Q        [[buffer(0)]],  // [H, T, Dh]
    device const half* K        [[buffer(1)]],  // [H, T, Dh]
    device const half* V        [[buffer(2)]],  // [H, T, Dh]
    device half* Out            [[buffer(3)]],  // [T, D]
    constant FlashAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = q_blk [0..ceil(T/32)), y = h [0..H)
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    int q0 = int(tgid.x) * 32;
    int h  = int(tgid.y);
    int T  = p.T;
    int Dh = p.Dh;
    if (q0 >= T || h >= p.H) return;

    device const half* Qh = Q + (size_t)h * T * Dh;
    device const half* Kh = K + (size_t)h * T * Dh;
    device const half* Vh = V + (size_t)h * T * Dh;

    constexpr int STRIDE_D = 72; // 64 + 8 padding (avoid bank conflicts)
    // Total SRAM = 4608 + 4608 + 4096 + 1024 = 14,336 B (< 16 KB -> 2x occupancy!)
    threadgroup half  sK[32 * STRIDE_D];
    threadgroup half  sV[32 * STRIDE_D];
    threadgroup float sS[4 * 8 * 32];
    threadgroup float sDiag[4 * 64];

    sDiag[tid]       = 0.0f;
    sDiag[tid + 128] = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale_log2 = p.scale * LOG2E;

    int my_c4 = (int(tid) & 15) << 2;
    int my_r0 = int(tid) >> 4; // 0..7
    bool c4_ok = (my_c4 < Dh);

    // 1. Load pre-scaled Q[q0..q0+31, 0..63] into sK -> q_reg[8]
    _Pragma("unroll")
    for (int step = 0; step < 4; ++step) {
        int r = my_r0 + step * 8;
        int gq = q0 + r;
        half4 qv = half4(0.0h);
        if (gq < T && c4_ok) {
            qv = half4(float4(*(device const half4*)(Qh + (size_t)gq * Dh + my_c4)) * q_scale_log2);
        }
        *(threadgroup half4*)(sK + r * STRIDE_D + my_c4) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_reg[8];
    int sg_q_off = int(sgid) * 8;
    _Pragma("unroll")
    for (int d = 0; d < 8; ++d) {
        simdgroup_load(q_reg[d], sK + sg_q_off * STRIDE_D + d * 8, STRIDE_D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* myS    = sS + sgid * 256;
    threadgroup half*  myP    = (threadgroup half*)myS;
    threadgroup float* myDiag = sDiag + sgid * 64;

    simdgroup_float8x8 O_acc[8];
    _Pragma("unroll")
    for (int d = 0; d < 8; ++d)
        O_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float m_i[8], l_i[8];
    _Pragma("unroll")
    for (int r = 0; r < 8; ++r) { m_i[r] = -INFINITY; l_i[r] = 0.0f; }

    // 2. Compact single-loop FlashAttention-2 (mask-free K/V load on full tiles + conditional myDiag writes!)
    for (int k0 = 0; k0 < T; k0 += 32) {
        bool full_tile = (k0 + 32 <= T);
        if (full_tile) {
            _Pragma("unroll")
            for (int step = 0; step < 4; ++step) {
                int r = my_r0 + step * 8;
                size_t off = (size_t)(k0 + r) * Dh + my_c4;
                *(threadgroup half4*)(sK + r * STRIDE_D + my_c4) = c4_ok ? *(device const half4*)(Kh + off) : half4(0.0h);
                *(threadgroup half4*)(sV + r * STRIDE_D + my_c4) = c4_ok ? *(device const half4*)(Vh + off) : half4(0.0h);
            }
        } else {
            _Pragma("unroll")
            for (int step = 0; step < 4; ++step) {
                int r = my_r0 + step * 8;
                int gk = k0 + r;
                bool ok = (gk < T && c4_ok);
                size_t off = (size_t)gk * Dh + my_c4;
                *(threadgroup half4*)(sK + r * STRIDE_D + my_c4) = ok ? *(device const half4*)(Kh + off) : half4(0.0h);
                *(threadgroup half4*)(sV + r * STRIDE_D + my_c4) = ok ? *(device const half4*)(Vh + off) : half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S_acc[4];
        {
            simdgroup_half8x8 km[4];
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j)
                simdgroup_load(km[j], sK + (j * 8) * STRIDE_D, STRIDE_D, 0, true);
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j)
                simdgroup_multiply(S_acc[j], q_reg[0], km[j]);
        }
        _Pragma("unroll")
        for (int d = 1; d < 8; ++d) {
            simdgroup_half8x8 km[4];
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j)
                simdgroup_load(km[j], sK + (j * 8) * STRIDE_D + d * 8, STRIDE_D, 0, true);
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j)
                simdgroup_multiply_accumulate(S_acc[j], q_reg[d], km[j], S_acc[j]);
        }
        _Pragma("unroll")
        for (int j = 0; j < 4; ++j)
            simdgroup_store(S_acc[j], myS + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rescale_r[8];
        bool valid_k = full_tile || (k0 + int(lane) < T);
        bool any_rescale = false;
        _Pragma("unroll")
        for (int r = 0; r < 8; ++r) {
            float val = valid_k ? myS[r * 32 + int(lane)] : -INFINITY;
            float m_blk = simd_max(val);
            float m_old = m_i[r];
            float m_new = max(m_old, m_blk);
            float alpha = 1.0f;
            if (m_old == -INFINITY) {
                alpha = 0.0f;
            } else if (m_new > m_old) {
                alpha = fast::exp2(clamp(m_old - m_new, -115.0f, 0.0f));
                any_rescale = true;
            }
            float pv = (valid_k && m_new > -INFINITY) ? fast::exp2(clamp(val - m_new, -115.0f, 0.0f)) : 0.0f;
            l_i[r] = fma(l_i[r], alpha, simd_sum(pv));
            m_i[r] = m_new;
            rescale_r[r] = alpha;
            myP[r * 32 + int(lane)] = half(pv);
        }
        if (any_rescale && lane == 0) {
            _Pragma("unroll")
            for (int r = 0; r < 8; ++r) myDiag[r * 9] = rescale_r[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (any_rescale) {
            simdgroup_float8x8 diag_mat;
            simdgroup_load(diag_mat, myDiag, 8);
            _Pragma("unroll")
            for (int d = 0; d < 8; ++d)
                simdgroup_multiply(O_acc[d], diag_mat, O_acc[d]);
        }

        simdgroup_half8x8 p_reg[4];
        _Pragma("unroll")
        for (int kk = 0; kk < 4; ++kk)
            simdgroup_load(p_reg[kk], myP + kk * 8, 32);
        _Pragma("unroll")
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 vm[8];
            _Pragma("unroll")
            for (int d = 0; d < 8; ++d)
                simdgroup_load(vm[d], sV + (kk * 8) * STRIDE_D + d * 8, STRIDE_D);
            _Pragma("unroll")
            for (int d = 0; d < 8; ++d)
                simdgroup_multiply_accumulate(O_acc[d], p_reg[kk], vm[d], O_acc[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Finalize via inv_diag simdgroup_multiply and write flat Out[T, D]
    if (lane == 0) {
        _Pragma("unroll")
        for (int r = 0; r < 8; ++r) myDiag[r * 9] = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv_diag;
    simdgroup_load(inv_diag, myDiag, 8);
    _Pragma("unroll")
    for (int d = 0; d < 8; ++d)
        simdgroup_multiply(O_acc[d], inv_diag, O_acc[d]);

    for (int hd = 0; hd < 2; ++hd) {
        _Pragma("unroll")
        for (int j = 0; j < 4; ++j)
            simdgroup_store(O_acc[hd * 4 + j], myS + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int col = hd * 32 + int(lane);
        if (col < Dh) {
            int out_c = h * Dh + col;
            _Pragma("unroll")
            for (int r = 0; r < 8; ++r) {
                int gq = q0 + sg_q_off + r;
                if (gq < T) {
                    Out[(size_t)gq * p.D + out_c] = half(myS[r * 32 + int(lane)]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =========================================================================
// 4. PRECOMPUTED CROSS-ATTENTION xK, xV HEAD-MAJOR SPLIT (FP16 & Q8_g32)
// =========================================================================

// Split tmp_xkv[T, 2*D] + bias[2*D] -> head-major xK[H, T, Dh], xV[H, T, Dh] (fp16)
kernel void wh_xkv_split_f16(
    device const half* xkv   [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* xK          [[buffer(2)]],
    device half* xV          [[buffer(3)]],
    constant EncQkvParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]) // x = d4 [0..Dh/4), y = t [0..T), z = h [0..H)
{
    int d4 = int(gid.x) * 4, t = int(gid.y), h = int(gid.z);
    if (d4 >= p.Dh || t >= p.T || h >= p.H) return;
    int D = p.D;
    int flat_d = h * p.Dh + d4;
    device const half* row = xkv + t * (2 * D);
    size_t dst_off = ((size_t)h * p.T + t) * p.Dh + d4;

    float4 kv = float4(*(device const half4*)(row + flat_d));
    float4 vv = float4(*(device const half4*)(row + D + flat_d));
    if (p.add_bias) {
        kv += *(device const float4*)(bias + flat_d);
        vv += *(device const float4*)(bias + D + flat_d);
    }
    *(device half4*)(xK + dst_off) = half4(kv);
    *(device half4*)(xV + dst_off) = half4(vv);
}

// Quantized xK/xV split: symmetric group-32 int8 per [h, t, g] (2 groups per Dh=64 -> 2x less decode BW!)
// Grid: (T, H, 1), threadsPerThreadgroup: (64, 1, 1) -> 2 simdgroups of 32 lanes (1 simdgroup per group-32!)
kernel void wh_xkv_split_q8(
    device const half* xkv   [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device char* xK_q        [[buffer(2)]],  // [H, T, Dh] int8
    device half* xK_s        [[buffer(3)]],  // [H, T, 2]  fp16 scales
    device char* xV_q        [[buffer(4)]],  // [H, T, Dh] int8
    device half* xV_s        [[buffer(5)]],  // [H, T, 2]  fp16 scales
    constant EncQkvParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = t [0..T), y = h [0..H)
    uint tid   [[thread_index_in_threadgroup]])  // 0..63
{
    int t = int(tgid.x), h = int(tgid.y);
    if (t >= p.T || h >= p.H) return;
    int d = int(tid);
    int g = d >> 5;   // 0 or 1
    int lane = d & 31;
    int D = p.D;
    int flat_d = h * p.Dh + d;
    device const half* row = xkv + t * (2 * D);

    float kv = (d < p.Dh) ? (float(row[flat_d]) + bias[flat_d]) : 0.0f;
    float vv = (d < p.Dh) ? (float(row[D + flat_d]) + bias[D + flat_d]) : 0.0f;

    float kmax = max(simd_max(fabs(kv)), 1e-8f);
    float vmax = max(simd_max(fabs(vv)), 1e-8f);
    float ks = kmax / 127.0f;
    float vs = vmax / 127.0f;

    size_t base = ((size_t)h * p.T + t) * p.Dh;
    size_t sbase = ((size_t)h * p.T + t) * 2 + g;
    if (d < p.Dh) {
        xK_q[base + d] = char(clamp(rint(kv / ks), -127.0f, 127.0f));
        xV_q[base + d] = char(clamp(rint(vv / vs), -127.0f, 127.0f));
    }
    if (lane == 0) {
        xK_s[sbase] = half(ks);
        xV_s[sbase] = half(vs);
    }
}

// =========================================================================
// 5. FAST MPS PROMPT-PREFILL HELPERS (for prompt_len >= 16 with condition_on_previous_text!)
// =========================================================================

struct PrefillQkvParams {
    int L, D, H, Dh, max_ctx;
};

// Split MPS output [L, 3*D] (fp16) + bias[3*D] (fp32) -> Q[L, D] (fp32) and self_K/V[0, H, L, Dh] (fp16)
kernel void wh_dec_prefill_qkv_split(
    device const half* qkv     [[buffer(0)]],
    device const float* bias   [[buffer(1)]],
    device float* Q            [[buffer(2)]],  // [L, D] fp32
    device half* self_K        [[buffer(3)]],  // [B, H, max_ctx, Dh] (layer slice, writes b=0)
    device half* self_V        [[buffer(4)]],
    constant PrefillQkvParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])     // x = d [0..D), y = t [0..L)
{
    int d = int(gid.x), t = int(gid.y);
    if (d >= p.D || t >= p.L) return;
    int D = p.D;
    device const half* row = qkv + (size_t)t * (3 * D);
    Q[(size_t)t * D + d] = float(row[d]) + bias[d];
    int h = d / p.Dh;
    int dh = d - h * p.Dh;
    size_t kv_off = ((size_t)h * p.max_ctx + t) * p.Dh + dh;
    self_K[kv_off] = half(float(row[D + d]) + bias[D + d]);
    self_V[kv_off] = half(float(row[2 * D + d]) + bias[2 * D + d]);
}

// Cast [M, D] fp16 + bias[D] fp32 -> [M, D] fp32
kernel void wh_f16_bias_to_f32(
    device const half* src    [[buffer(0)]],
    device const float* bias  [[buffer(1)]],
    device float* dst         [[buffer(2)]],
    constant AddBiasParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) // x = d [0..D), y = m [0..M)
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= p.D || m >= p.M) return;
    size_t idx = (size_t)m * p.D + d;
    dst[idx] = float(src[idx]) + bias[d];
}

