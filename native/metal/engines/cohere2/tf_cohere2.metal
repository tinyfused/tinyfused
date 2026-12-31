// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Cohere Transcribe 2.0 Nano specialized Metal kernels.
// Architecture:
//   - Mel Spectrogram (exact CohereAsrFeatureExtractor: preemph 0.97, center-padded Hann(400),
//     512-pt FFT, L2 power spectrum re^2+im^2, Slaney mel, log(x + 2^-24), Bessel-corrected T-1 norm)
//   - 8x DwStridingSubsampling (conv0+SiLU, dw+pw+SiLU x2, transpose, out linear)
//   - 24-layer Macaron Conformer Encoder (D=768, H=8, Dh=96, SwiGLU FFN=2304 w/ bias,
//     fused add-bias+RMSNorm, QK-Norm+RoPE, single-encoder simdgroup_matrix SDPA + O(T) FlashAttn,
//     GLU+bias + BN-folded DWConv1d k=9 + SiLU)
//   - 4-layer Transformer Decoder (D=1024, NH=8, NKV=4 GQA, Dh=128, SwiGLU FFN=3072,
//     folded encoder_bridge cross-KV, batched Q4/Q8 prefill, cached quantized GEMV,
//     fused self-attn with direct KV cache updates, 16-SG cross-attn, GPU argmax)
//
// Fast-math safety rules enforced throughout:
//   1. All exp() inputs clamped to [-80, 80]; all tanh() inputs clamped to [-15, 15].
//   2. Finite sentinel (-1e30f) instead of -INFINITY (safe under MTLMathModeFast).
//   3. Separate threadgroup reduction arrays (zero WAR races under GPU preemption).

constant float C2_NEG_LARGE = -1e30f;
constant float C2_LOG2E     = 1.4426950408889634f;

inline float c2_silu(float x) {
    return x / (1.0f + fast::exp2(clamp(-x * C2_LOG2E, -115.0f, 115.0f)));
}

// =========================================================================
// 1. GPU Mel Spectrogram (exact CohereAsrFeatureExtractor parity)
// =========================================================================

struct C2MelParams {
    int n_samples;
    int n_frames;   // valid frames = n_samples / hop_len
    int win_len;    // 400
    int hop_len;    // 160
    int n_mels;     // 128
    float preemph;  // 0.97
};

inline float c2_windowed_sample(device const float* audio, device const float* hann,
                                 constant C2MelParams& p, int base, int k)
{
    int window = k - (512 - p.win_len) / 2;
    int sample = base + k;
    if (window < 0 || window >= p.win_len || sample < 0 || sample >= p.n_samples) return 0.0f;
    float value = audio[sample];
    if (sample > 0) value -= p.preemph * audio[sample - 1];
    return value * hann[window];
}

inline float2 c2_complex_mul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

inline float2 c2_dif_butterfly(float2 a, float2 b, device const float2* twiddle,
                              uint lane, uint stride)
{
    return (lane & stride) ? c2_complex_mul(b - a, twiddle[(lane & (stride - 1)) * (256 / stride)])
                           : a + b;
}

kernel void c2_mel_stft(
    device const float* audio [[buffer(0)]],
    device const float* hann [[buffer(1)]],
    device const float* mel_fb [[buffer(2)]],
    device float* mel_raw [[buffer(3)]],
    constant C2MelParams& p [[buffer(4)]],
    device const float2* twiddle [[buffer(5)]],
    device const ushort2* mel_range [[buffer(6)]],
    uint frame [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    // Pack even and odd real samples into one complex FFT. Each lane holds z[i] and z[i+128].
    int base = int(frame) * p.hop_len - 256;
    int k = int(tid) * 2;
    float2 z0(c2_windowed_sample(audio, hann, p, base, k),
              c2_windowed_sample(audio, hann, p, base, k + 1));
    float2 z1(c2_windowed_sample(audio, hann, p, base, k + 256),
              c2_windowed_sample(audio, hann, p, base, k + 257));
    float2 a = z0 + z1;
    float2 b = c2_complex_mul(z0 - z1, twiddle[tid * 2]);

    // Only the two cross-SIMD stages need threadgroup exchange.
    threadgroup float2 exchange[2][256];
    #pragma unroll
    for (uint stage = 0; stage < 2; ++stage) {
        uint stride = 64 >> stage;
        exchange[stage][tid] = a;
        exchange[stage][tid + 128] = b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint peer = tid ^ stride;
        a = c2_dif_butterfly(a, exchange[stage][peer], twiddle, tid, stride);
        b = c2_dif_butterfly(b, exchange[stage][peer + 128], twiddle, tid, stride);
    }
    #pragma unroll
    for (uint stride = 16; stride > 0; stride >>= 1) {
        a = c2_dif_butterfly(a, simd_shuffle_xor(a, ushort(stride)), twiddle, tid, stride);
        b = c2_dif_butterfly(b, simd_shuffle_xor(b, ushort(stride)), twiddle, tid, stride);
    }

    threadgroup float2 spectrum[256];
    uint rev = reverse_bits(tid) >> 24;
    spectrum[rev] = a;
    spectrum[rev + 1] = b;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float power[257];
    #pragma unroll
    for (uint bin = tid; bin < 256; bin += 128) {
        float2 even_odd = spectrum[bin];
        float2 mirrored = spectrum[(256 - bin) & 255] * float2(1.0f, -1.0f);
        float2 rotated = c2_complex_mul(even_odd - mirrored, twiddle[bin]);
        float2 value = 0.5f * (even_odd + mirrored + float2(rotated.y, -rotated.x));
        power[bin] = dot(value, value);
    }
    if (tid == 0) {
        float nyquist = spectrum[0].x - spectrum[0].y;
        power[256] = nyquist * nyquist;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ushort2 range = mel_range[tid];
    device const float* filter = mel_fb + tid * 257;
    float sum = 0.0f;
    for (uint bin = range.x; bin < range.y; ++bin) sum += filter[bin] * power[bin];
    mel_raw[frame * p.n_mels + tid] = log(sum + 5.960464477539063e-8f);
}

// Per-mel-bin normalization with Bessel's correction (T - 1) and eps = 1e-5
kernel void c2_mel_norm(
    device const float* mel_raw [[buffer(0)]],
    device float* mel_norm [[buffer(1)]],
    constant C2MelParams& p [[buffer(2)]],
    uint m [[threadgroup_position_in_grid]],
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
        s_mean[0] = tot / float(max(T, 1));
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
        float var = tot / float(max(T - 1, 1));
        s_sq[0] = 1.0f / (sqrt(max(var, 0.0f)) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = s_sq[0];
    for (int t = int(tid); t < T; t += int(tpg)) {
        mel_norm[t * M + int(m)] = (mel_raw[t * M + int(m)] - mean) * inv_std;
    }
}

// =========================================================================
// 2. GPU 8x DwStridingSubsampling (SiLU activation)
// =========================================================================

struct C2SubConvParams {
    int T_in, F_in;
    int T_out, F_out;
    int C;
};

kernel void c2_sub_conv0_silu(
    device const float* x [[buffer(0)]],
    device const float4* w [[buffer(1)]],  // [9, 256]
    device const float4* b [[buffer(2)]],  // [256]
    device half4* y [[buffer(3)]],         // [T_out, F_out, 256]
    constant C2SubConvParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int channels = p.C / 4;
    int c = int(gid.x), fo = int(gid.y), to = int(gid.z);
    if (c >= channels || fo >= p.F_out || to >= p.T_out) return;
    float4 acc = b[c];
    int t_base = to * 2 - 1;
    int f_base = fo * 2 - 1;
    #pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
        int ti = t_base + kt;
        if (ti < 0 || ti >= p.T_in) continue;
        device const float* xr = x + ti * p.F_in;
        #pragma unroll
        for (int kf = 0; kf < 3; ++kf) {
            int fi = f_base + kf;
            if (fi >= 0 && fi < p.F_in) {
                acc += xr[fi] * w[(kt * 3 + kf) * channels + c];
            }
        }
    }
    y[(to * p.F_out + fo) * channels + c] = half4(acc / (1.0f + fast::exp2(clamp(-acc * C2_LOG2E, -115.0f, 115.0f))));
}

kernel void c2_sub_dw(
    device const half4* x [[buffer(0)]],
    device const float4* w [[buffer(1)]],  // [9, 256]
    device const float4* b [[buffer(2)]],  // [256]
    device half4* y [[buffer(3)]],         // [T_out, F_out, 256]
    constant C2SubConvParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int channels = p.C / 4;
    int c = int(gid.x), fo = int(gid.y), to = int(gid.z);
    if (c >= channels || fo >= p.F_out || to >= p.T_out) return;
    float4 acc = b[c];
    int t_base = to * 2 - 1;
    int f_base = fo * 2 - 1;
    #pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
        int ti = t_base + kt;
        if (ti < 0 || ti >= p.T_in) continue;
        #pragma unroll
        for (int kf = 0; kf < 3; ++kf) {
            int fi = f_base + kf;
            if (fi >= 0 && fi < p.F_in) {
                acc += float4(x[(ti * p.F_in + fi) * channels + c]) * w[(kt * 3 + kf) * channels + c];
            }
        }
    }
    y[(to * p.F_out + fo) * channels + c] = half4(acc);
}

kernel void c2_sub_transpose(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant C2SubConvParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), f = int(gid.y), t = int(gid.z);
    if (c >= p.C || f >= p.F_out || t >= p.T_out) return;
    dst[(t * p.C + c) * p.F_out + f] = src[(t * p.F_out + f) * p.C + c];
}

// =========================================================================
// 3. Encoder RMSNorm (standalone & fused add-bias-in-place + RMSNorm)
// =========================================================================

kernel void c2_rmsnorm_f32_to_f16(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M) return;
    device const float* xr = x + int(row) * p.D;
    device half* yr = y + int(row) * p.D;
    float sq = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = xr[i];
        sq += v * v;
    }
    threadgroup float s_sq[32];
    sq = simd_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint j = 0; j < (tpg >> 5); ++j) tot += s_sq[j];
        s_sq[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_sq[0];
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        yr[i] = half(xr[i] * inv * w[i]);
    }
}

struct C2EncNormParams { int rows; float eps; int add_bias, write_f32; };

kernel void c2_enc_norm(
    device float4* residual [[buffer(0)]],
    device const float4* gain [[buffer(1)]],
    device const float4* bias [[buffer(2)]],
    device half4* norm [[buffer(3)]],
    device float4* norm_f32 [[buffer(4)]],
    constant C2EncNormParams& p [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = group * 4 + sg;
    if (row >= uint(p.rows)) return;
    uint start = row * 192;
    float4 values[6];
    float sum = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 6; ++j) {
        uint c = j * 32 + lane;
        float4 v = residual[start + c];
        if (p.add_bias) {
            v += bias[c];
            residual[start + c] = v;
        }
        values[j] = v;
        sum += dot(v, v);
    }
    float inv = rsqrt(simd_sum(sum) / 768.0f + p.eps);
    #pragma unroll
    for (uint j = 0; j < 6; ++j) {
        uint c = j * 32 + lane;
        float4 v = values[j] * inv * gain[c];
        norm[start + c] = half4(v);
        if (p.write_f32) norm_f32[start + c] = v;
    }
}

// Fused: x[row, :] += bias[:] in-place, then y[row, :] = half(RMSNorm(x[row, :], w))!
// Eliminates 96 add_bias kernel launches and 96 full DRAM passes over b_res across 24 layers!
kernel void c2_add_bias_rmsnorm_f32_to_f16(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M) return;
    device float* xr = x + int(row) * p.D;
    device half* yr = y + int(row) * p.D;
    float sq = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = xr[i] + bias[i];
        xr[i] = v;
        sq += v * v;
    }
    threadgroup float s_sq[32];
    sq = simd_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint j = 0; j < (tpg >> 5); ++j) tot += s_sq[j];
        s_sq[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_sq[0];
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        yr[i] = half(xr[i] * inv * w[i]);
    }
}

// Same as above, also writes FP32 normalized output (for final encoder output / debug)
kernel void c2_add_bias_rmsnorm_f32_both(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device half* y_f16 [[buffer(3)]],
    device float* y_f32 [[buffer(4)]],
    constant NormParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M) return;
    device float* xr = x + int(row) * p.D;
    device half* yh = y_f16 + int(row) * p.D;
    device float* yf = y_f32 + int(row) * p.D;
    float sq = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = xr[i] + bias[i];
        xr[i] = v;
        sq += v * v;
    }
    threadgroup float s_sq[32];
    sq = simd_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint j = 0; j < (tpg >> 5); ++j) tot += s_sq[j];
        s_sq[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_sq[0];
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float outv = xr[i] * inv * w[i];
        yh[i] = half(outv);
        yf[i] = outv;
    }
}

// =========================================================================
// 4. Encoder SwiGLU+Bias, Conv GLU+Bias, DWConv1d k=9 + Folded BN + SiLU
// =========================================================================

struct C2ActParams {
    int T;
    int D;  // half-width (2304 for SwiGLU, 768 for Conv GLU & DWConv)
};

kernel void c2_swiglu_bias_f16(
    device const half* src [[buffer(0)]],   // [T, 2*D]
    device const float* bias [[buffer(1)]], // [2*D]
    device half* dst [[buffer(2)]],         // [T, D]
    constant C2ActParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])  // x = c4 [0..D/4), y = t [0..T)
{
    int c4 = int(gid.x) * 4, t = int(gid.y);
    if (c4 >= p.D || t >= p.T) return;
    int row2 = t * (2 * p.D);
    float4 g = float4(*(device const half4*)(src + row2 + c4)) + *(device const float4*)(bias + c4);
    float4 u = float4(*(device const half4*)(src + row2 + p.D + c4)) + *(device const float4*)(bias + p.D + c4);
    float4 sg = g / (1.0f + fast::exp2(clamp(-g * C2_LOG2E, -115.0f, 115.0f)));
    *(device half4*)(dst + t * p.D + c4) = half4(sg * u);
}

kernel void c2_glu_bias_f16(
    device const half* src [[buffer(0)]],   // [T, 2*D]
    device const float* bias [[buffer(1)]], // [2*D]
    device half* dst [[buffer(2)]],         // [T, D]
    constant C2ActParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x) * 4, t = int(gid.y);
    if (c4 >= p.D || t >= p.T) return;
    int row2 = t * (2 * p.D);
    float4 a = float4(*(device const half4*)(src + row2 + c4)) + *(device const float4*)(bias + c4);
    float4 b = float4(*(device const half4*)(src + row2 + p.D + c4)) + *(device const float4*)(bias + p.D + c4);
    *(device half4*)(dst + t * p.D + c4) = half4(a / (1.0f + fast::exp2(clamp(-b * C2_LOG2E, -115.0f, 115.0f))));
}

kernel void c2_dwconv1d_k9_silu(
    device const half4* x [[buffer(0)]],      // [T, D=768]
    device const float4* dw_w [[buffer(1)]],  // [9, 768] (BN-folded)
    device const float4* dw_b [[buffer(2)]],  // [768]    (BN-folded incl. dw_bias)
    device half4* y [[buffer(3)]],            // [T, 768]
    constant C2ActParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])   // x = c, y = t
{
    const int channels = p.D / 4;
    int c = int(gid.x), t = int(gid.y);
    if (c >= channels || t >= p.T) return;
    float4 acc = dw_b[c];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int ti = t + k - 4;
        if (ti >= 0 && ti < p.T) {
            acc += float4(x[ti * channels + c]) * dw_w[k * channels + c];
        }
    }
    y[t * channels + c] = half4(acc / (1.0f + fast::exp2(clamp(-acc * C2_LOG2E, -115.0f, 115.0f))));
}

// =========================================================================
// 5. Encoder Self-Attention (H=8, Dh=96, QK-Norm + RoPE, Batched SG & FlashAttn)
// =========================================================================

struct C2EncAttnParams {
    int T;
    int H;        // 8
    int Dh;       // 96
    float scale;  // 1 / sqrt(96)
    float eps;    // 2.44140625e-10
    int s_stride; // aligned row stride for S[8, T, s_stride]
};

kernel void c2_enc_rope_table(
    device const float* inv_freq [[buffer(0)]],
    device float2* table [[buffer(1)]],
    uint2 pos [[thread_position_in_grid]])
{
    float angle = float(pos.y) * inv_freq[pos.x];
    table[pos.y * 48 + pos.x] = float2(cos(angle), sin(angle));
}

// Each SIMD group normalizes and rotates one head at one position.
kernel void c2_enc_qkv_qknorm_rope(
    device const half* qkv [[buffer(0)]],
    device const float* q_gain [[buffer(1)]],
    device const float* k_gain [[buffer(2)]],
    device const float2* rope [[buffer(3)]],
    device half* q_out [[buffer(4)]],
    device half* k_out [[buffer(5)]],
    device half* v_out [[buffer(6)]],
    constant C2EncAttnParams& p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t = tg.x * 4 + sg;
    if (t >= uint(p.T)) return;
    uint h = tg.y;
    uint src = t * 2304 + h * 96;
    uint dst = (h * p.T + t) * 96;
    float2 q[2], k[2];
    float q_sq = 0.0f, k_sq = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        uint d = lane + j * 32;
        q[j] = 0.0f;
        k[j] = 0.0f;
        if (d < 48) {
            q[j] = float2(qkv[src + d], qkv[src + d + 48]);
            k[j] = float2(qkv[src + 768 + d], qkv[src + 768 + d + 48]);
            v_out[dst + d] = qkv[src + 1536 + d];
            v_out[dst + d + 48] = qkv[src + 1536 + d + 48];
        }
        q_sq += dot(q[j], q[j]);
        k_sq += dot(k[j], k[j]);
    }
    float qi = rsqrt(simd_sum(q_sq) / 96.0f + p.eps);
    float ki = rsqrt(simd_sum(k_sq) / 96.0f + p.eps);
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        uint d = lane + j * 32;
        if (d < 48) {
            float2 cs = rope[t * 48 + d];
            float2 qn = q[j] * qi * float2(q_gain[d], q_gain[d + 48]);
            float2 kn = k[j] * ki * float2(k_gain[d], k_gain[d + 48]);
            q_out[dst + d] = half(qn.x * cs.x - qn.y * cs.y);
            q_out[dst + d + 48] = half(qn.y * cs.x + qn.x * cs.y);
            k_out[dst + d] = half(kn.x * cs.x - kn.y * cs.y);
            k_out[dst + d + 48] = half(kn.y * cs.x + kn.x * cs.y);
        }
    }
}

struct C2BatchedGemmParams {
    int M, N, K;
    int a_stride, b_stride, c_stride;
    float alpha;
};

// C[h, M, N] = alpha * A[h, M, K] @ B[h, N, K]^T (BM=32, BN=32, BK=32, 128t; K=96 is exact 3*32!)
kernel void c2_batched_gemm_nt(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    constant C2BatchedGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]], // x=n_blk, y=m_blk, z=head
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    constexpr int BM = 32, BN = 32, BK = 32, STRIDE = 40;
    int h = int(tgid.z);
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    if (m0 >= p.M || n0 >= p.N || h >= 8) return;

    device const half* Ah = A + (size_t)h * p.M * p.a_stride;
    device const half* Bh = B + (size_t)h * p.N * p.b_stride;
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
                (gm < p.M && k0 + c4 < p.K) ? *(device const half4*)(Ah + gm * p.a_stride + k0 + c4) : half4(0.0h);
            *(threadgroup half4*)(sB + r * STRIDE + c4) =
                (gn < p.N && k0 + c4 < p.K) ? *(device const half4*)(Bh + gn * p.b_stride + k0 + c4) : half4(0.0h);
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
                if (gm < p.M && gn < p.N) Ch[gm * p.c_stride + gn] = half(myOut[p64] * p.alpha);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Row-wise Softmax in-place on S[8, T, s_stride] + zero tail [T..s_stride)
// Register-cached single-DRAM-read fast::exp2 path for T <= 1024 (tpg=256 -> <= 4 elems/thread).
kernel void c2_softmax_inplace(
    device half* S [[buffer(0)]],
    constant C2EncAttnParams& p [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = i [0..T), y = h [0..8)
    uint tid [[thread_index_in_threadgroup]],
    uint2 tpg2 [[threads_per_threadgroup]])
{
    int i = int(tgid.x), h = int(tgid.y), T = p.T;
    if (i >= T || h >= p.H) return;
    uint tpg = tpg2.x;
    device half* row = S + ((size_t)h * T + i) * p.s_stride;
    threadgroup float s_mx[32], s_sum[32];

    if (T <= int(tpg) * 4) {
        float vals[4];
        float mx = C2_NEG_LARGE;
        int n_it = 0;
        for (int j = int(tid); j < T; j += int(tpg)) {
            float v = float(row[j]);
            vals[n_it++] = v;
            mx = max(mx, v);
        }
        mx = simd_max(mx);
        if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float g = C2_NEG_LARGE;
            for (uint k = 0; k < (tpg >> 5); ++k) g = max(g, s_mx[k]);
            s_mx[0] = g;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmax = s_mx[0];

        float sum = 0.0f;
        for (int it = 0; it < n_it; ++it) {
            float e = fast::exp2(clamp((vals[it] - gmax) * C2_LOG2E, -115.0f, 0.0f));
            vals[it] = e;
            sum += e;
        }
        sum = simd_sum(sum);
        if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float g = 0.0f;
            for (uint k = 0; k < (tpg >> 5); ++k) g += s_sum[k];
            s_sum[0] = 1.0f / max(g, 1e-30f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_z = s_sum[0];

        for (int it = 0, j = int(tid); it < n_it; ++it, j += int(tpg)) {
            row[j] = half(vals[it] * inv_z);
        }
    } else {
        float mx = C2_NEG_LARGE;
        for (int j = int(tid); j < T; j += int(tpg)) {
            mx = max(mx, float(row[j]));
        }
        mx = simd_max(mx);
        if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float g = C2_NEG_LARGE;
            for (uint k = 0; k < (tpg >> 5); ++k) g = max(g, s_mx[k]);
            s_mx[0] = g;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmax = s_mx[0];

        float sum = 0.0f;
        for (int j = int(tid); j < T; j += int(tpg)) {
            sum += fast::exp2(clamp((float(row[j]) - gmax) * C2_LOG2E, -115.0f, 0.0f));
        }
        sum = simd_sum(sum);
        if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float g = 0.0f;
            for (uint k = 0; k < (tpg >> 5); ++k) g += s_sum[k];
            s_sum[0] = 1.0f / max(g, 1e-30f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_z = s_sum[0];

        for (int j = int(tid); j < T; j += int(tpg)) {
            row[j] = half(fast::exp2(clamp((float(row[j]) - gmax) * C2_LOG2E, -115.0f, 0.0f)) * inv_z);
        }
    }
    if (int(tid) < p.s_stride - T) {
        row[T + int(tid)] = half(0.0h);
    }
}

// Flat-output Batched AV: Out[T, 768] = S[h, T, s_stride] @ Vh[h, T, 96] (N=96 = 3*32!)
kernel void c2_batched_gemm_nn_flat_96(
    device const half* A [[buffer(0)]],   // [8, T, a_stride]
    device const half* B [[buffer(1)]],   // [8, T, 96]
    device half* Out [[buffer(2)]],       // [T, 768]
    constant C2BatchedGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]], // x=n_blk [0..3), y=m_blk, z=head [0..8)
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    constexpr int BM = 32, BN = 32, BK = 32, STRIDE = 40;
    int h = int(tgid.z);
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    if (m0 >= p.M || n0 >= p.N || h >= 8) return;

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
                (gm < p.M && k0 + c4 < p.a_stride) ? *(device const half4*)(Ah + gm * p.a_stride + k0 + c4) : half4(0.0h);
            int gk = k0 + r;
            *(threadgroup half4*)(sB + r * STRIDE + c4) =
                (gk < p.K && n0 + c4 < p.N) ? *(device const half4*)(Bh + gk * p.b_stride + n0 + c4) : half4(0.0h);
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
                if (gm < p.M && gn < p.N) Out[gm * 768 + h * 96 + gn] = half(myOut[p64]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Compact Zero-Spill simdgroup_matrix FlashAttention-2 for Dh=96 (O(T) memory, <16 KB SRAM -> 2x occupancy!):
//   BQ=16 (2 SGs = 64 threads), BK=32, Dh=96 (12 x 8x8 tiles), STRIDE_D=104 (6656 B each for sK/sV).
//   Total SRAM = 6656 + 6656 + 2048 (sS/myP overlay) + 512 (sDiag) = 15,872 B < 16 KB!
//   ONLY 2 threadgroup barriers per K-tile, register-resident q_reg[12] pre-scaled by scale*LOG2E,
//   single-cycle fast::exp2(), conditional diagonal O rescale (ZERO O_acc SRAM spill!).
kernel void c2_enc_flash_attn_96(
    device const half* Qh [[buffer(0)]],  // [8, T, 96]
    device const half* Kh [[buffer(1)]],  // [8, T, 96]
    device const half* Vh [[buffer(2)]],  // [8, T, 96]
    device half* Out [[buffer(3)]],       // [T, 768]
    constant C2EncAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = q_block (16 rows/TG), y = head
    uint tid [[thread_index_in_threadgroup]],    // 0..63
    uint sgid [[simdgroup_index_in_threadgroup]],// 0..1
    uint lane [[thread_index_in_simdgroup]])
{
    int q0 = int(tgid.x) * 16;
    int h  = int(tgid.y);
    int T  = p.T;
    if (q0 >= T || h >= p.H) return;

    device const half* Q_base = Qh + (size_t)h * T * 96;
    device const half* K_base = Kh + (size_t)h * T * 96;
    device const half* V_base = Vh + (size_t)h * T * 96;

    constexpr int STRIDE_D = 104; // 96 + 8 half padding
    threadgroup half  sK[32 * STRIDE_D];
    threadgroup half  sV[32 * STRIDE_D];
    threadgroup float sS[2 * 8 * 32];
    threadgroup float sDiag[2 * 64];

    sDiag[tid]      = 0.0f;
    sDiag[tid + 64] = 0.0f;

    float q_scale_log2 = p.scale * C2_LOG2E;
    int my_r0 = int(tid) >> 3;         // 0..7
    int my_c0 = (int(tid) & 7) << 2;   // 0, 4, ..., 28

    // 1. Load pre-scaled Q[q0..q0+15, 0..95] into sK -> q_reg[12]
    _Pragma("unroll")
    for (int step = 0; step < 2; ++step) {
        int r = my_r0 + step * 8;
        int gq = q0 + r;
        _Pragma("unroll")
        for (int cb = 0; cb < 3; ++cb) {
            int c4 = cb * 32 + my_c0;
            half4 qv = (gq < T) ? half4(float4(*(device const half4*)(Q_base + (size_t)gq * 96 + c4)) * q_scale_log2) : half4(0.0h);
            *(threadgroup half4*)(sK + r * STRIDE_D + c4) = qv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_reg[12];
    int sg_q_off = int(sgid) * 8;
    _Pragma("unroll")
    for (int d = 0; d < 12; ++d) {
        simdgroup_load(q_reg[d], sK + sg_q_off * STRIDE_D + d * 8, STRIDE_D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* myS    = sS + sgid * 256;
    threadgroup half*  myP    = (threadgroup half*)myS;
    threadgroup float* myDiag = sDiag + sgid * 64;

    simdgroup_float8x8 O_acc[12];
    _Pragma("unroll")
    for (int d = 0; d < 12; ++d)
        O_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float m_i[8], l_i[8];
    _Pragma("unroll")
    for (int r = 0; r < 8; ++r) { m_i[r] = C2_NEG_LARGE; l_i[r] = 0.0f; }

    // 2. Compact single-loop FlashAttention-2 (mask-free full tiles + conditional O rescale)
    for (int k0 = 0; k0 < T; k0 += 32) {
        bool full_tile = (k0 + 32 <= T);
        if (full_tile) {
            _Pragma("unroll")
            for (int step = 0; step < 4; ++step) {
                int r = my_r0 + step * 8;
                size_t row_off = (size_t)(k0 + r) * 96;
                _Pragma("unroll")
                for (int cb = 0; cb < 3; ++cb) {
                    int c4 = cb * 32 + my_c0;
                    *(threadgroup half4*)(sK + r * STRIDE_D + c4) = *(device const half4*)(K_base + row_off + c4);
                    *(threadgroup half4*)(sV + r * STRIDE_D + c4) = *(device const half4*)(V_base + row_off + c4);
                }
            }
        } else {
            _Pragma("unroll")
            for (int step = 0; step < 4; ++step) {
                int r = my_r0 + step * 8;
                int gk = k0 + r;
                bool ok = (gk < T);
                size_t row_off = (size_t)gk * 96;
                _Pragma("unroll")
                for (int cb = 0; cb < 3; ++cb) {
                    int c4 = cb * 32 + my_c0;
                    *(threadgroup half4*)(sK + r * STRIDE_D + c4) = ok ? *(device const half4*)(K_base + row_off + c4) : half4(0.0h);
                    *(threadgroup half4*)(sV + r * STRIDE_D + c4) = ok ? *(device const half4*)(V_base + row_off + c4) : half4(0.0h);
                }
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
        for (int d = 1; d < 12; ++d) {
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
            float val = valid_k ? myS[r * 32 + int(lane)] : C2_NEG_LARGE;
            float m_blk = simd_max(val);
            float m_old = m_i[r];
            float m_new = max(m_old, m_blk);
            float alpha = 1.0f;
            if (m_old <= -1e29f) {
                alpha = 0.0f;
            } else if (m_new > m_old) {
                alpha = fast::exp2(clamp(m_old - m_new, -115.0f, 0.0f));
                any_rescale = true;
            }
            float pv = (valid_k && m_new > -1e29f) ? fast::exp2(clamp(val - m_new, -115.0f, 0.0f)) : 0.0f;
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
            for (int d = 0; d < 12; ++d)
                simdgroup_multiply(O_acc[d], diag_mat, O_acc[d]);
        }

        simdgroup_half8x8 p_reg[4];
        _Pragma("unroll")
        for (int kk = 0; kk < 4; ++kk)
            simdgroup_load(p_reg[kk], myP + kk * 8, 32);
        _Pragma("unroll")
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 vm[12];
            _Pragma("unroll")
            for (int d = 0; d < 12; ++d)
                simdgroup_load(vm[d], sV + (kk * 8) * STRIDE_D + d * 8, STRIDE_D);
            _Pragma("unroll")
            for (int d = 0; d < 12; ++d)
                simdgroup_multiply_accumulate(O_acc[d], p_reg[kk], vm[d], O_acc[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Finalize via inv_diag and write flat Out[T, 768]
    if (lane == 0) {
        _Pragma("unroll")
        for (int r = 0; r < 8; ++r) myDiag[r * 9] = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv_diag;
    simdgroup_load(inv_diag, myDiag, 8);
    _Pragma("unroll")
    for (int d = 0; d < 12; ++d)
        simdgroup_multiply(O_acc[d], inv_diag, O_acc[d]);

    for (int hd = 0; hd < 3; ++hd) {
        _Pragma("unroll")
        for (int j = 0; j < 4; ++j)
            simdgroup_store(O_acc[hd * 4 + j], myS + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int out_c = h * 96 + hd * 32 + int(lane);
        _Pragma("unroll")
        for (int r = 0; r < 8; ++r) {
            int gq = q0 + sg_q_off + r;
            if (gq < T) {
                Out[(size_t)gq * 768 + out_c] = half(myS[r * 32 + int(lane)]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =========================================================================
// 6. Decoder Cross-KV Precomputation (from folded bridge @ enc_out)
// =========================================================================

struct C2CrossKVParams {
    int S;
    int layer_idx;
    float eps;
};

// Splits XKV[S, 2048] -> XK[4, 8, S, 128] (with per-head RMSNorm!) and XV[4, 8, S, 128]
// Dispatched with (S, 8, 1) TGs x 128 threads (4 simdgroups)
kernel void c2_cross_kv_prep(
    device const half* XKV [[buffer(0)]],   // [S, 2048]
    device const float* xkn [[buffer(1)]],  // [128]
    device half* XK [[buffer(2)]],          // [4, 8, S, 128]
    device half* XV [[buffer(3)]],          // [4, 8, S, 128]
    constant C2CrossKVParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = s [0..S), y = h [0..8)
    uint tid [[thread_index_in_threadgroup]],    // d in [0..127]
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int s = int(tgid.x), h = int(tgid.y);
    if (s >= p.S || h >= 8) return;
    int d = int(tid);
    float kv = float(XKV[s * 2048 + h * 128 + d]);
    half vv = XKV[s * 2048 + 1024 + h * 128 + d];

    threadgroup float s_k[4];
    float sk = simd_sum(kv * kv);
    if (lane == 0) s_k[sg] = sk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_k = s_k[0] + s_k[1] + s_k[2] + s_k[3];
    float kn = kv * rsqrt(tot_k / 128.0f + p.eps) * xkn[d];

    size_t out_off = (((size_t)p.layer_idx * 8 + h) * p.S + s) * 128 + d;
    XK[out_off] = half(kn);
    XV[out_off] = vv;
}

// =========================================================================
// 7. Zero-Sync Fused High-Occupancy GPU Autoregressive Decoder
//    (4 layers, D=1024, GQA 8/4, Dh=128, FFN=3072, V=16384)
//    - ALL 13 per-token RMSNorm dispatches fused directly into GEMV prologues!
//    - Next-token embedding lookup fused directly into argmax step!
//    - 2 rows/SG x 4 SGs (128t) -> 128-384 TGs on N=1024..3072 for full GPU saturation!
//    - Zero-SRAM L2-direct GEMV for K=3072 (12 KB fits 100% in L2)!
//    - LM head outputs per-TG (max_val, max_idx) -> 512-element argmax (zero 64 KB DRAM scan)!
// =========================================================================

struct C2DecState {
    int pos;                    // current decode position [0..max_pos)
    int n_prefix;               // forced prefix length
    int max_pos;                // stop limit
    int enc_len;                // S
    int cur_token;              // current autoregressive token ID
    int eos_id;                 // 3
    int n_emitted;              // generated tokens emitted so far
    int done;                   // 0 running, 1 finished, -1 invalid decoder token
    int quant_mode;             // 0=fp16, 1=q8_g32, 2=q4_g32
    int max_cache_len;          // KV cache time stride
    int stop_after_first_logits;// 1 for debug first-step logits capture
    float eps;                  // 2.44140625e-10
};

// Initialize one decoder activation row per prompt token.
kernel void c2_dec_init_embed(
    device const int* prefix_ids [[buffer(0)]],
    device const half* embed [[buffer(1)]],
    device float* dec_x [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int tok = prefix_ids[row];
    dec_x += row * 1024;
    device const half* erow = embed + (size_t)tok * 1024;
    dec_x[tid]       = float(erow[tid]);
    dec_x[tid + 512] = float(erow[tid + 512]);
}

struct C2GemvParams {
    int N;
    int K;
    int add_residual;   // 1: out[r] += acc, 0: out[r] = acc
    int only_last_pref; // 1 for LM head: skip when st->pos < st->n_prefix - 1
};

// High-occupancy 2-rows/SG x 4-SGs (128t = 8 rows/TG) with FUSED RMSNorm prologue (K=1024)!
// Used for sqkv (N=2048 -> 256 TGs) and xq (N=1024 -> 128 TGs).
kernel void c2_dec_gemv_rms_k1024(
    device const C2DecState* st [[buffer(0)]],
    device const float* dec_x [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device const void* W_raw [[buffer(3)]],
    device const half* S_raw [[buffer(4)]],
    device float* y_out [[buffer(5)]],
    constant C2GemvParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;

    // Fused RMSNorm(dec_x, norm_w) -> threadgroup xs[1024] (1 read of dec_x via registers!)
    int b0 = int(tid) * 4;
    int b1 = b0 + 512;
    float4 v0 = *(device const float4*)(dec_x + b0);
    float4 v1 = *(device const float4*)(dec_x + b1);
    float sq = dot(v0, v0) + dot(v1, v1);
    threadgroup float s_sq[4];
    sq = simd_sum(sq);
    if (lane == 0) s_sq[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 1024.0f) + st->eps);

    threadgroup float xs[1024];
    *(threadgroup float4*)(xs + b0) = v0 * inv * (*(device const float4*)(norm_w + b0));
    *(threadgroup float4*)(xs + b1) = v1 * inv * (*(device const float4*)(norm_w + b1));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = int(tgid) * 8 + int(sgid) * 2;
    if (r0 >= p.N) return;

    int qm = st->quant_mode;
    float a0 = 0.0f, a1 = 0.0f;

    if (qm == 0) {
        device const half* W = (device const half*)W_raw;
        for (int k = int(lane) * 8; k < 1024; k += 256) {
            float4 xlo = *(threadgroup const float4*)(xs + k);
            float4 xhi = *(threadgroup const float4*)(xs + k + 4);
            uint4 r0v = *(device const uint4*)(W + (size_t)(r0 + 0) * 1024 + k);
            uint4 r1v = *(device const uint4*)(W + (size_t)(r0 + 1) * 1024 + k);
            a0 += dot(float4(as_type<half4>(r0v.xy)), xlo) + dot(float4(as_type<half4>(r0v.zw)), xhi);
            a1 += dot(float4(as_type<half4>(r1v.xy)), xlo) + dot(float4(as_type<half4>(r1v.zw)), xhi);
        }
    } else if (qm == 1) {
        device const char* W = (device const char*)W_raw;
        for (int k = int(lane) * 8; k < 1024; k += 256) {
            int g = k >> 5;
            float4 xlo = *(threadgroup const float4*)(xs + k);
            float4 xhi = *(threadgroup const float4*)(xs + k + 4);
            uint2 u0 = *(device const uint2*)(W + (size_t)(r0 + 0) * 1024 + k);
            uint2 u1 = *(device const uint2*)(W + (size_t)(r0 + 1) * 1024 + k);
            a0 += float(S_raw[(size_t)(r0 + 0) * 32 + g]) * (dot(float4(as_type<char4>(u0.x)), xlo) + dot(float4(as_type<char4>(u0.y)), xhi));
            a1 += float(S_raw[(size_t)(r0 + 1) * 32 + g]) * (dot(float4(as_type<char4>(u1.x)), xlo) + dot(float4(as_type<char4>(u1.y)), xhi));
        }
    } else {
        device const uchar* W = (device const uchar*)W_raw;
        int g_in_chunk = int(lane >> 3);
        int k4_in_g    = int(lane & 7) << 2;
        for (int ch = 0; ch < 8; ++ch) {
            int g = (ch << 2) + g_in_chunk;
            int k = (g << 5) + k4_in_g;
            int kb = k >> 1;
            float4 xv = *(threadgroup const float4*)(xs + k);
            uchar2 pb0 = *(device const uchar2*)(W + (size_t)(r0 + 0) * 512 + kb);
            uchar2 pb1 = *(device const uchar2*)(W + (size_t)(r0 + 1) * 512 + kb);
            a0 += float(S_raw[(size_t)(r0 + 0) * 32 + g]) * dot(float4(int(pb0.x & 15) - 8, int(pb0.x >> 4) - 8, int(pb0.y & 15) - 8, int(pb0.y >> 4) - 8), xv);
            a1 += float(S_raw[(size_t)(r0 + 1) * 32 + g]) * dot(float4(int(pb1.x & 15) - 8, int(pb1.x >> 4) - 8, int(pb1.y & 15) - 8, int(pb1.y >> 4) - 8), xv);
        }
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        y_out[r0 + 0] = a0;
        y_out[r0 + 1] = a1;
    }
}

// High-occupancy 2-rows/SG x 4-SGs (128t = 8 rows/TG) residual GEMV (K=1024 -> N=1024: 128 TGs!)
// Used for self_o and cross_o (reads dec_attn[1024] directly via L1/L2 — 0 bytes SRAM!).
kernel void c2_dec_gemv_res_k1024(
    device const C2DecState* st [[buffer(0)]],
    device const float* x_in [[buffer(1)]],
    device const void* W_raw [[buffer(2)]],
    device const half* S_raw [[buffer(3)]],
    device float* dec_x [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    int r0 = int(tgid) * 8 + int(sgid) * 2;
    if (r0 >= 1024) return;

    int qm = st->quant_mode;
    float a0 = 0.0f, a1 = 0.0f;

    if (qm == 0) {
        device const half* W = (device const half*)W_raw;
        for (int k = int(lane) * 8; k < 1024; k += 256) {
            float4 xlo = *(device const float4*)(x_in + k);
            float4 xhi = *(device const float4*)(x_in + k + 4);
            uint4 r0v = *(device const uint4*)(W + (size_t)(r0 + 0) * 1024 + k);
            uint4 r1v = *(device const uint4*)(W + (size_t)(r0 + 1) * 1024 + k);
            a0 += dot(float4(as_type<half4>(r0v.xy)), xlo) + dot(float4(as_type<half4>(r0v.zw)), xhi);
            a1 += dot(float4(as_type<half4>(r1v.xy)), xlo) + dot(float4(as_type<half4>(r1v.zw)), xhi);
        }
    } else if (qm == 1) {
        device const char* W = (device const char*)W_raw;
        for (int k = int(lane) * 8; k < 1024; k += 256) {
            int g = k >> 5;
            float4 xlo = *(device const float4*)(x_in + k);
            float4 xhi = *(device const float4*)(x_in + k + 4);
            uint2 u0 = *(device const uint2*)(W + (size_t)(r0 + 0) * 1024 + k);
            uint2 u1 = *(device const uint2*)(W + (size_t)(r0 + 1) * 1024 + k);
            a0 += float(S_raw[(size_t)(r0 + 0) * 32 + g]) * (dot(float4(as_type<char4>(u0.x)), xlo) + dot(float4(as_type<char4>(u0.y)), xhi));
            a1 += float(S_raw[(size_t)(r0 + 1) * 32 + g]) * (dot(float4(as_type<char4>(u1.x)), xlo) + dot(float4(as_type<char4>(u1.y)), xhi));
        }
    } else {
        device const uchar* W = (device const uchar*)W_raw;
        int g_in_chunk = int(lane >> 3);
        int k4_in_g    = int(lane & 7) << 2;
        for (int ch = 0; ch < 8; ++ch) {
            int g = (ch << 2) + g_in_chunk;
            int k = (g << 5) + k4_in_g;
            int kb = k >> 1;
            float4 xv = *(device const float4*)(x_in + k);
            uchar2 pb0 = *(device const uchar2*)(W + (size_t)(r0 + 0) * 512 + kb);
            uchar2 pb1 = *(device const uchar2*)(W + (size_t)(r0 + 1) * 512 + kb);
            a0 += float(S_raw[(size_t)(r0 + 0) * 32 + g]) * dot(float4(int(pb0.x & 15) - 8, int(pb0.x >> 4) - 8, int(pb0.y & 15) - 8, int(pb0.y >> 4) - 8), xv);
            a1 += float(S_raw[(size_t)(r0 + 1) * 32 + g]) * dot(float4(int(pb1.x & 15) - 8, int(pb1.x >> 4) - 8, int(pb1.y & 15) - 8, int(pb1.y >> 4) - 8), xv);
        }
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        dec_x[r0 + 0] += a0;
        dec_x[r0 + 1] += a1;
    }
}

// Zero-SRAM L2-direct residual GEMV for FFN down_proj (K=3072 -> N=1024: 128 TGs x 128t!)
kernel void c2_dec_gemv_res_k3072(
    device const C2DecState* st [[buffer(0)]],
    device const float* x_in [[buffer(1)]],
    device const void* W_raw [[buffer(2)]],
    device const half* S_raw [[buffer(3)]],
    device float* dec_x [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    int r0 = int(tgid) * 8 + int(sgid) * 2;
    if (r0 >= 1024) return;

    int qm = st->quant_mode;
    float a0 = 0.0f, a1 = 0.0f;

    if (qm == 0) {
        device const half* W = (device const half*)W_raw;
        for (int k = int(lane) * 8; k < 3072; k += 256) {
            float4 xlo = *(device const float4*)(x_in + k);
            float4 xhi = *(device const float4*)(x_in + k + 4);
            uint4 r0v = *(device const uint4*)(W + (size_t)(r0 + 0) * 3072 + k);
            uint4 r1v = *(device const uint4*)(W + (size_t)(r0 + 1) * 3072 + k);
            a0 += dot(float4(as_type<half4>(r0v.xy)), xlo) + dot(float4(as_type<half4>(r0v.zw)), xhi);
            a1 += dot(float4(as_type<half4>(r1v.xy)), xlo) + dot(float4(as_type<half4>(r1v.zw)), xhi);
        }
    } else if (qm == 1) {
        device const char* W = (device const char*)W_raw;
        for (int k = int(lane) * 8; k < 3072; k += 256) {
            int g = k >> 5;
            float4 xlo = *(device const float4*)(x_in + k);
            float4 xhi = *(device const float4*)(x_in + k + 4);
            uint2 u0 = *(device const uint2*)(W + (size_t)(r0 + 0) * 3072 + k);
            uint2 u1 = *(device const uint2*)(W + (size_t)(r0 + 1) * 3072 + k);
            a0 += float(S_raw[(size_t)(r0 + 0) * 96 + g]) * (dot(float4(as_type<char4>(u0.x)), xlo) + dot(float4(as_type<char4>(u0.y)), xhi));
            a1 += float(S_raw[(size_t)(r0 + 1) * 96 + g]) * (dot(float4(as_type<char4>(u1.x)), xlo) + dot(float4(as_type<char4>(u1.y)), xhi));
        }
    } else {
        device const uchar* W = (device const uchar*)W_raw;
        int g_in_chunk = int(lane >> 3);
        int k4_in_g    = int(lane & 7) << 2;
        for (int ch = 0; ch < 24; ++ch) {
            int g = (ch << 2) + g_in_chunk;
            int k = (g << 5) + k4_in_g;
            int kb = k >> 1;
            float4 xv = *(device const float4*)(x_in + k);
            uchar2 pb0 = *(device const uchar2*)(W + (size_t)(r0 + 0) * 1536 + kb);
            uchar2 pb1 = *(device const uchar2*)(W + (size_t)(r0 + 1) * 1536 + kb);
            a0 += float(S_raw[(size_t)(r0 + 0) * 96 + g]) * dot(float4(int(pb0.x & 15) - 8, int(pb0.x >> 4) - 8, int(pb0.y & 15) - 8, int(pb0.y >> 4) - 8), xv);
            a1 += float(S_raw[(size_t)(r0 + 1) * 96 + g]) * dot(float4(int(pb1.x & 15) - 8, int(pb1.x >> 4) - 8, int(pb1.y & 15) - 8, int(pb1.y >> 4) - 8), xv);
        }
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        dec_x[r0 + 0] += a0;
        dec_x[r0 + 1] += a1;
    }
}

// Fused RMSNorm + FFN Gate+Up + SwiGLU GEMV: K=1024 -> N=3072 (384 TGs x 128t = 8 out rows/TG!)
kernel void c2_dec_gemv_rms_swiglu(
    device const C2DecState* st [[buffer(0)]],
    device const float* dec_x [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device const void* W_raw [[buffer(3)]],
    device const half* S_raw [[buffer(4)]],
    device float* y_out [[buffer(5)]],      // [3072]
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;

    int b0 = int(tid) * 4;
    int b1 = b0 + 512;
    float4 v0 = *(device const float4*)(dec_x + b0);
    float4 v1 = *(device const float4*)(dec_x + b1);
    float sq = dot(v0, v0) + dot(v1, v1);
    threadgroup float s_sq[4];
    sq = simd_sum(sq);
    if (lane == 0) s_sq[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 1024.0f) + st->eps);

    threadgroup float xs[1024];
    *(threadgroup float4*)(xs + b0) = v0 * inv * (*(device const float4*)(norm_w + b0));
    *(threadgroup float4*)(xs + b1) = v1 * inv * (*(device const float4*)(norm_w + b1));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = int(tgid) * 8 + int(sgid) * 2;
    if (r0 >= 3072) return;

    int qm = st->quant_mode;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;

    if (qm == 0) {
        device const half* W = (device const half*)W_raw;
        for (int k = int(lane) * 8; k < 1024; k += 256) {
            float4 xlo = *(threadgroup const float4*)(xs + k);
            float4 xhi = *(threadgroup const float4*)(xs + k + 4);
            uint4 rg0 = *(device const uint4*)(W + (size_t)(r0 + 0) * 1024 + k);
            uint4 ru0 = *(device const uint4*)(W + (size_t)(r0 + 3072) * 1024 + k);
            uint4 rg1 = *(device const uint4*)(W + (size_t)(r0 + 1) * 1024 + k);
            uint4 ru1 = *(device const uint4*)(W + (size_t)(r0 + 3073) * 1024 + k);
            g0 += dot(float4(as_type<half4>(rg0.xy)), xlo) + dot(float4(as_type<half4>(rg0.zw)), xhi);
            u0 += dot(float4(as_type<half4>(ru0.xy)), xlo) + dot(float4(as_type<half4>(ru0.zw)), xhi);
            g1 += dot(float4(as_type<half4>(rg1.xy)), xlo) + dot(float4(as_type<half4>(rg1.zw)), xhi);
            u1 += dot(float4(as_type<half4>(ru1.xy)), xlo) + dot(float4(as_type<half4>(ru1.zw)), xhi);
        }
    } else if (qm == 1) {
        device const char* W = (device const char*)W_raw;
        for (int k = int(lane) * 8; k < 1024; k += 256) {
            int g = k >> 5;
            float4 xlo = *(threadgroup const float4*)(xs + k);
            float4 xhi = *(threadgroup const float4*)(xs + k + 4);
            uint2 qg0 = *(device const uint2*)(W + (size_t)(r0 + 0) * 1024 + k);
            uint2 qu0 = *(device const uint2*)(W + (size_t)(r0 + 3072) * 1024 + k);
            uint2 qg1 = *(device const uint2*)(W + (size_t)(r0 + 1) * 1024 + k);
            uint2 qu1 = *(device const uint2*)(W + (size_t)(r0 + 3073) * 1024 + k);
            g0 += float(S_raw[(size_t)(r0 + 0) * 32 + g])    * (dot(float4(as_type<char4>(qg0.x)), xlo) + dot(float4(as_type<char4>(qg0.y)), xhi));
            u0 += float(S_raw[(size_t)(r0 + 3072) * 32 + g]) * (dot(float4(as_type<char4>(qu0.x)), xlo) + dot(float4(as_type<char4>(qu0.y)), xhi));
            g1 += float(S_raw[(size_t)(r0 + 1) * 32 + g])    * (dot(float4(as_type<char4>(qg1.x)), xlo) + dot(float4(as_type<char4>(qg1.y)), xhi));
            u1 += float(S_raw[(size_t)(r0 + 3073) * 32 + g]) * (dot(float4(as_type<char4>(qu1.x)), xlo) + dot(float4(as_type<char4>(qu1.y)), xhi));
        }
    } else {
        device const uchar* W = (device const uchar*)W_raw;
        int g_in_chunk = int(lane >> 3);
        int k4_in_g    = int(lane & 7) << 2;
        for (int ch = 0; ch < 8; ++ch) {
            int g = (ch << 2) + g_in_chunk;
            int k = (g << 5) + k4_in_g;
            int kb = k >> 1;
            float4 xv = *(threadgroup const float4*)(xs + k);
            {
                uchar2 pb = *(device const uchar2*)(W + (size_t)(r0 + 0) * 512 + kb);
                g0 += float(S_raw[(size_t)(r0 + 0) * 32 + g]) * dot(float4(int(pb.x & 15) - 8, int(pb.x >> 4) - 8, int(pb.y & 15) - 8, int(pb.y >> 4) - 8), xv);
            }
            {
                uchar2 pb = *(device const uchar2*)(W + (size_t)(r0 + 3072) * 512 + kb);
                u0 += float(S_raw[(size_t)(r0 + 3072) * 32 + g]) * dot(float4(int(pb.x & 15) - 8, int(pb.x >> 4) - 8, int(pb.y & 15) - 8, int(pb.y >> 4) - 8), xv);
            }
            {
                uchar2 pb = *(device const uchar2*)(W + (size_t)(r0 + 1) * 512 + kb);
                g1 += float(S_raw[(size_t)(r0 + 1) * 32 + g]) * dot(float4(int(pb.x & 15) - 8, int(pb.x >> 4) - 8, int(pb.y & 15) - 8, int(pb.y >> 4) - 8), xv);
            }
            {
                uchar2 pb = *(device const uchar2*)(W + (size_t)(r0 + 3073) * 512 + kb);
                u1 += float(S_raw[(size_t)(r0 + 3073) * 32 + g]) * dot(float4(int(pb.x & 15) - 8, int(pb.x >> 4) - 8, int(pb.y & 15) - 8, int(pb.y >> 4) - 8), xv);
            }
        }
    }

    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane == 0) {
        y_out[r0 + 0] = c2_silu(g0) * u0;
        y_out[r0 + 1] = c2_silu(g1) * u1;
    }
}

// Fused Final RMSNorm + Tied LM Head [16384, 1024] + Per-TG Argmax!
// 512 TGs x 256t (8 SGs x 4 rows/SG = 32 rows/TG); writes only 512 (val, idx) pairs on normal steps!
kernel void c2_dec_lm_head_max(
    device const C2DecState* st [[buffer(0)]],
    device const float* dec_x [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device const void* W_raw [[buffer(3)]],
    device const half* S_raw [[buffer(4)]],
    device float* tg_max_val [[buffer(5)]],  // [512]
    device int* tg_max_idx [[buffer(6)]],    // [512]
    device float* logits_opt [[buffer(7)]],  // [16384] written only if st->stop_after_first_logits
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done || st->pos < st->n_prefix - 1) return;

    int b0 = int(tid) * 4;
    float4 v0 = *(device const float4*)(dec_x + b0);
    float inv = 1.0f;
    threadgroup float s_sq[8];
    if (st->quant_mode != 1 || st->stop_after_first_logits) {
        float sq = simd_sum(dot(v0, v0));
        if (lane == 0) s_sq[sgid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3] + s_sq[4] + s_sq[5] + s_sq[6] + s_sq[7];
        inv = rsqrt(tot * (1.0f / 1024.0f) + st->eps);
    }

    threadgroup float xs[1024];
    *(threadgroup float4*)(xs + b0) = v0 * inv * (*(device const float4*)(norm_w + b0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = int(tgid) * 32 + int(sgid) * 4;
    int qm = st->quant_mode;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (qm == 0) {
        device const half* W = (device const half*)W_raw;
        for (int k = int(lane) * 8; k < 1024; k += 256) {
            float4 xlo = *(threadgroup const float4*)(xs + k);
            float4 xhi = *(threadgroup const float4*)(xs + k + 4);
            uint4 r0v = *(device const uint4*)(W + (size_t)(r0 + 0) * 1024 + k);
            uint4 r1v = *(device const uint4*)(W + (size_t)(r0 + 1) * 1024 + k);
            uint4 r2v = *(device const uint4*)(W + (size_t)(r0 + 2) * 1024 + k);
            uint4 r3v = *(device const uint4*)(W + (size_t)(r0 + 3) * 1024 + k);
            a0 += dot(float4(as_type<half4>(r0v.xy)), xlo) + dot(float4(as_type<half4>(r0v.zw)), xhi);
            a1 += dot(float4(as_type<half4>(r1v.xy)), xlo) + dot(float4(as_type<half4>(r1v.zw)), xhi);
            a2 += dot(float4(as_type<half4>(r2v.xy)), xlo) + dot(float4(as_type<half4>(r2v.zw)), xhi);
            a3 += dot(float4(as_type<half4>(r3v.xy)), xlo) + dot(float4(as_type<half4>(r3v.zw)), xhi);
        }
    } else if (qm == 1) {
        device const char* W = (device const char*)W_raw;
        for (int k = int(lane) * 8; k < 1024; k += 256) {
            int g = k >> 5;
            float4 xlo = *(threadgroup const float4*)(xs + k);
            float4 xhi = *(threadgroup const float4*)(xs + k + 4);
            uint2 u0 = *(device const uint2*)(W + (size_t)(r0 + 0) * 1024 + k);
            uint2 u1 = *(device const uint2*)(W + (size_t)(r0 + 1) * 1024 + k);
            uint2 u2 = *(device const uint2*)(W + (size_t)(r0 + 2) * 1024 + k);
            uint2 u3 = *(device const uint2*)(W + (size_t)(r0 + 3) * 1024 + k);
            a0 += float(S_raw[(size_t)(r0 + 0) * 32 + g]) * (dot(float4(as_type<char4>(u0.x)), xlo) + dot(float4(as_type<char4>(u0.y)), xhi));
            a1 += float(S_raw[(size_t)(r0 + 1) * 32 + g]) * (dot(float4(as_type<char4>(u1.x)), xlo) + dot(float4(as_type<char4>(u1.y)), xhi));
            a2 += float(S_raw[(size_t)(r0 + 2) * 32 + g]) * (dot(float4(as_type<char4>(u2.x)), xlo) + dot(float4(as_type<char4>(u2.y)), xhi));
            a3 += float(S_raw[(size_t)(r0 + 3) * 32 + g]) * (dot(float4(as_type<char4>(u3.x)), xlo) + dot(float4(as_type<char4>(u3.y)), xhi));
        }
    } else {
        device const uchar* W = (device const uchar*)W_raw;
        int g_in_chunk = int(lane >> 3);
        int k4_in_g    = int(lane & 7) << 2;
        for (int ch = 0; ch < 8; ++ch) {
            int g = (ch << 2) + g_in_chunk;
            int k = (g << 5) + k4_in_g;
            int kb = k >> 1;
            float4 xv = *(threadgroup const float4*)(xs + k);
            {
                uchar2 pb = *(device const uchar2*)(W + (size_t)(r0 + 0) * 512 + kb);
                a0 += float(S_raw[(size_t)(r0 + 0) * 32 + g]) * dot(float4(int(pb.x & 15) - 8, int(pb.x >> 4) - 8, int(pb.y & 15) - 8, int(pb.y >> 4) - 8), xv);
            }
            {
                uchar2 pb = *(device const uchar2*)(W + (size_t)(r0 + 1) * 512 + kb);
                a1 += float(S_raw[(size_t)(r0 + 1) * 32 + g]) * dot(float4(int(pb.x & 15) - 8, int(pb.x >> 4) - 8, int(pb.y & 15) - 8, int(pb.y >> 4) - 8), xv);
            }
            {
                uchar2 pb = *(device const uchar2*)(W + (size_t)(r0 + 2) * 512 + kb);
                a2 += float(S_raw[(size_t)(r0 + 2) * 32 + g]) * dot(float4(int(pb.x & 15) - 8, int(pb.x >> 4) - 8, int(pb.y & 15) - 8, int(pb.y >> 4) - 8), xv);
            }
            {
                uchar2 pb = *(device const uchar2*)(W + (size_t)(r0 + 3) * 512 + kb);
                a3 += float(S_raw[(size_t)(r0 + 3) * 32 + g]) * dot(float4(int(pb.x & 15) - 8, int(pb.x >> 4) - 8, int(pb.y & 15) - 8, int(pb.y >> 4) - 8), xv);
            }
        }
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);

    threadgroup float s_mval[8];
    threadgroup int s_midx[8];
    if (lane == 0) {
        if (st->stop_after_first_logits) {
            logits_opt[r0 + 0] = a0;
            logits_opt[r0 + 1] = a1;
            logits_opt[r0 + 2] = a2;
            logits_opt[r0 + 3] = a3;
        }
        float bv = a0; int bi = r0 + 0;
        if (a1 > bv) { bv = a1; bi = r0 + 1; }
        if (a2 > bv) { bv = a2; bi = r0 + 2; }
        if (a3 > bv) { bv = a3; bi = r0 + 3; }
        s_mval[sgid] = bv;
        s_midx[sgid] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv = s_mval[0]; int bi = s_midx[0];
        for (int i = 1; i < 8; ++i) {
            if (s_mval[i] > bv || (s_mval[i] == bv && s_midx[i] < bi)) {
                bv = s_mval[i]; bi = s_midx[i];
            }
        }
        tg_max_val[tgid] = bv;
        tg_max_idx[tgid] = bi;
    }
}

// Keep packed G32 weights in registers while applying them to up to eight prompt rows.
constant int C2_QUANT_MODE [[function_constant(2)]];
constant int C2_QUANT_K [[function_constant(3)]];
constant int C2_QUANT_OP [[function_constant(4)]];
constant int C2_QUANT_LANES [[function_constant(5)]];
constant int C2_QUANT_TILE [[function_constant(6)]];

struct C2QuantParams { int out_dim, tokens; };

inline half4 c2_q4_unpack(ushort bits) {
    return half4((ushort4(bits) >> ushort4(0, 4, 8, 12)) & 15) - half(8);
}

inline float c2_q4_dot_half4(thread const half4* w, threadgroup const half4* x) {
    // Two independent half4 FMA chains, with the final sum in float.
    half4 even = w[0] * x[0];
    half4 odd = w[1] * x[1];
    #pragma unroll
    for (int i = 2; i < 8; i += 2) {
        even = fma(w[i], x[i], even);
        odd = fma(w[i + 1], x[i + 1], odd);
    }
    return dot(float4(even) + float4(odd), float4(1.0f));
}

kernel void c2_dec_quant_project(
    device const C2DecState* st [[buffer(0)]],
    device const float4* x [[buffer(1)]],
    device const float4* gain [[buffer(2)]],
    device const uint* packed [[buffer(3)]],
    device const half* scales [[buffer(4)]],
    device float* out [[buffer(5)]],
    device int* max_ids [[buffer(6)]],
    constant C2QuantParams& p [[buffer(7)]],
    threadgroup void* cache [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group_size [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    const uint tpg = group_size.x;
    const bool q4 = C2_QUANT_MODE == 2;
    const bool residual = C2_QUANT_OP == 1;
    const bool paired = C2_QUANT_OP == 2;
    const bool head = C2_QUANT_OP == 3;
    const bool prefill = C2_QUANT_TILE > 1;
    const int row_base = int(tg.y) * C2_QUANT_TILE;
    const int rows = min(p.tokens - row_base, C2_QUANT_TILE);
    const int rows_per_group = int(tpg) / C2_QUANT_LANES;
    const int r = int(tg.x) * rows_per_group + int(tid) / C2_QUANT_LANES;
    const int k4 = C2_QUANT_K / 4;
    // Prefill chunks bound scratch space for the 3072-wide down projection.
    const int slice4 = prefill ? (q4 ? 256 : 128) : k4;
    threadgroup half4* cache4 = (threadgroup half4*)cache;
    threadgroup float4* cache8 = (threadgroup float4*)cache;

    // Greedy LM head can skip the positive inverse RMS factor. The debug path
    // uses the original normalized head when exposing logits.
    const bool normalize = !residual && !head;
    threadgroup float inv[8];
    threadgroup float squares[8];
    if (prefill && normalize) {
        for (int token = int(sg); token < rows; token += int(tpg) / 32) {
            device const float4* row = x + (row_base + token) * k4;
            float sq = 0.0f;
            for (int i = int(lane); i < k4; i += 32) {
                float4 v = row[i];
                sq += dot(v, v);
            }
            float v = simd_sum(sq);
            if (lane == 0) inv[token] = rsqrt(v / C2_QUANT_K + st->eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float sums[8] = {};
    float ups[8] = {};
    float inverse = 1.0f;
    for (int slice = 0; slice < k4; slice += slice4) {
        if (slice > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        float square = 0.0f;
        for (int i = int(tid); i < rows * slice4; i += int(tpg)) {
            int k = slice + i % slice4;
            float4 value = x[(row_base + i / slice4) * k4 + k];
            if (!prefill && normalize) square += dot(value, value);
            if (!residual) value *= gain[k];
            if (q4) cache4[i] = half4(value);
            else cache8[i] = value;
        }
        if (!prefill && normalize) {
            float sum = simd_sum(square);
            if (lane == 0) squares[sg] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!prefill && normalize) {
            inverse = rsqrt((squares[0] + squares[1] + squares[2] + squares[3]) / C2_QUANT_K + st->eps);
        }

        const int row_words = q4 ? C2_QUANT_K / 8 : C2_QUANT_K / 4;
        const int row_scales = C2_QUANT_K / 32;
        device const uint* w0 = packed + r * row_words;
        device const uint* w1 = w0 + p.out_dim * row_words;
        device const half* s0 = scales + r * row_scales;
        device const half* s1 = s0 + p.out_dim * row_scales;
        const int vectors_per_lane = q4 ? 8 : 2;
        for (int i = (int(lane) % C2_QUANT_LANES) * vectors_per_lane; i < slice4;
             i += C2_QUANT_LANES * vectors_per_lane) {
            int k = slice + i;
            float scale0 = float(s0[k / 8]);
            float scale1 = paired ? float(s1[k / 8]) : 0.0f;
            if (q4) {
                uint4 gate = *(device const uint4*)(w0 + k / 2);
                uint4 up = paired ? *(device const uint4*)(w1 + k / 2) : uint4(0);
                half4 gate4[8], up4[8];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    gate4[2 * j] = c2_q4_unpack(ushort(gate[j]));
                    gate4[2 * j + 1] = c2_q4_unpack(ushort(gate[j] >> 16));
                    if (paired) {
                        up4[2 * j] = c2_q4_unpack(ushort(up[j]));
                        up4[2 * j + 1] = c2_q4_unpack(ushort(up[j] >> 16));
                    }
                }
                #pragma unroll
                for (int token = 0; token < C2_QUANT_TILE; ++token) {
                    if (token >= rows) break;
                    threadgroup const half4* activations = cache4 + token * slice4 + i;
                    sums[token] += scale0 * c2_q4_dot_half4(gate4, activations);
                    if (paired) ups[token] += scale1 * c2_q4_dot_half4(up4, activations);
                }
            } else {
                float4 lo0 = float4(as_type<char4>(w0[k])), hi0 = float4(as_type<char4>(w0[k + 1]));
                float4 lo1 = paired ? float4(as_type<char4>(w1[k])) : float4(0.0f);
                float4 hi1 = paired ? float4(as_type<char4>(w1[k + 1])) : float4(0.0f);
                #pragma unroll
                for (int token = 0; token < C2_QUANT_TILE; ++token) {
                    if (token >= rows) break;
                    float4 lo = cache8[token * slice4 + i], hi = cache8[token * slice4 + i + 1];
                    sums[token] += scale0 * (dot(lo0, lo) + dot(hi0, hi));
                    if (paired) ups[token] += scale1 * (dot(lo1, lo) + dot(hi1, hi));
                }
            }
        }
    }

    threadgroup float maxima[32];
    #pragma unroll
    for (int token = 0; token < C2_QUANT_TILE; ++token) {
        if (token >= rows) break;
        float sum = sums[token];
        float up = ups[token];
        if (C2_QUANT_LANES == 32) {
            sum = simd_sum(sum);
            if (paired) up = simd_sum(up);
        } else {
            #pragma unroll
            for (ushort bit = C2_QUANT_LANES / 2; bit > 0; bit >>= 1) {
                sum += simd_shuffle_xor(sum, bit);
                if (paired) up += simd_shuffle_xor(up, bit);
            }
        }
        if (lane % C2_QUANT_LANES == 0) {
            if (normalize) {
                float rms = prefill ? inv[token] : inverse;
                sum *= rms;
                if (paired) up *= rms;
            }
            if (head) maxima[tid / C2_QUANT_LANES] = sum;
            else if (residual) out[(row_base + token) * p.out_dim + r] += sum;
            else out[(row_base + token) * p.out_dim + r] = paired ? c2_silu(sum) * up : sum;
        }
    }
    if (head) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float v = maxima[lane];
            float best = simd_max(v);
            int start = int(tg.x) * rows_per_group;
            int index = simd_min(v == best ? start + int(lane) : 0x7FFFFFFF);
            if (lane == 0) {
                out[tg.x] = best;
                max_ids[tg.x] = index;
            }
        }
    }
}

struct C2DecAttnDispatch { int layer, prefill; };

kernel void c2_dec_prefill_kv(
    device const C2DecState* st [[buffer(0)]],
    device const float* qkv [[buffer(1)]],
    device const float* kn_w [[buffer(2)]],
    device const float* inv_freq [[buffer(3)]],
    device half* keys [[buffer(4)]],
    device half* values [[buffer(5)]],
    constant int& layer [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    qkv += tg.y * 2048;
    float key = qkv[1024 + tg.x * 128 + t];
    float sum = simd_sum(key * key);
    threadgroup float squares[4];
    threadgroup float kn[128];
    if (lane == 0) squares[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((squares[0] + squares[1] + squares[2] + squares[3]) / 128.0f + st->eps);
    float norm = key * inv * kn_w[t];
    kn[t] = norm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float angle = float(tg.y) * inv_freq[t & 63];
    float pair = t < 64 ? -kn[t ^ 64] : kn[t ^ 64];
    size_t index = (((size_t)layer * 4 + tg.x) * st->max_cache_len + tg.y) * 128 + t;
    keys[index] = half(norm * cos(angle) + pair * sin(angle));
    values[index] = half(qkv[1536 + tg.x * 128 + t]);
}

// Fused Decoder Self-Attention (1 token, NH=8, NKV=4 GQA, Dh=128):
//   QK-Norm + RoPE + direct in-place KV cache write + clamped online-softmax GQA SDPA!
// Dispatched with 8 TGs (h = 0..7) x 128 threads (4 simdgroups).
kernel void c2_dec_self_attn(
    device const C2DecState* st [[buffer(0)]],
    device const float* qkv [[buffer(1)]],      // [2048]: Q[1024], K[512], V[512]
    device const float* qn_w [[buffer(2)]],     // [128]
    device const float* kn_w [[buffer(3)]],     // [128]
    device const float* inv_freq [[buffer(4)]], // [64]
    device half* K_cache [[buffer(5)]],         // [4, 4, ML, 128]
    device half* V_cache [[buffer(6)]],         // [4, 4, ML, 128]
    device float* attn_out [[buffer(7)]],       // [1024]
    constant C2DecAttnDispatch& dispatch [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    uint h = tg.x;
    uint g = h >> 1; // GQA 8 Q heads -> 4 KV heads
    int p = dispatch.prefill ? int(tg.y) : st->pos;
    qkv += tg.y * 2048;
    attn_out += tg.y * 1024;
    int ML = st->max_cache_len;

    float qv = qkv[h * 128 + t];
    float kv = qkv[1024 + g * 128 + t];
    float vv = qkv[1536 + g * 128 + t];

    // Separate reduction buffers (zero WAR race!)
    threadgroup float red_q[4], red_k[4];
    float sq = simd_sum(qv * qv);
    float sk = simd_sum(kv * kv);
    if (lane == 0) { red_q[sg] = sq; red_k[sg] = sk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rq = rsqrt((red_q[0] + red_q[1] + red_q[2] + red_q[3]) / 128.0f + st->eps);
    float rk = rsqrt((red_k[0] + red_k[1] + red_k[2] + red_k[3]) / 128.0f + st->eps);
    float qn = qv * rq * qn_w[t];
    float kn = kv * rk * kn_w[t];

    threadgroup float qs[128], ks[128], vs[128];
    qs[t] = qn; ks[t] = kn; vs[t] = vv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int pair = (t < 64) ? int(t) : (int(t) - 64);
    float ang = float(p) * inv_freq[pair];
    float c = cos(ang), s = sin(ang);
    float qrot = (t < 64) ? -qs[t + 64] : qs[t - 64];
    float krot = (t < 64) ? -ks[t + 64] : ks[t - 64];
    float qr = qn * c + qrot * s;
    float kr = kn * c + krot * s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    qs[t] = qr;
    ks[t] = kr;
    // Write new K, V directly to cache (only even Q head per GQA group!)
    size_t kv_head_base = ((size_t)dispatch.layer * 4 + g) * ML;
    if (!dispatch.prefill && (h & 1) == 0) {
        K_cache[(kv_head_base + p) * 128 + t] = half(kr);
        V_cache[(kv_head_base + p) * 128 + t] = half(vv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Online softmax SDPA across j in [0..p] (4 simdgroups, each lane owns 4 dims!)
    constexpr float SCALE_LOG2 = 0.08838834764831845f * 1.4426950408889634f; // (1 / sqrt(128)) * LOG2E
    int d4 = int(lane) * 4;
    float4 q4 = float4(qs[d4], qs[d4 + 1], qs[d4 + 2], qs[d4 + 3]) * SCALE_LOG2;

    float m = C2_NEG_LARGE;
    float l = 0.0f;
    float4 o = float4(0.0f);
    for (int j = int(sg); j <= p; j += 4) {
        float4 kk, v4;
        if (j < p) {
            kk = float4(*(device const half4*)(K_cache + (kv_head_base + j) * 128 + d4));
            v4 = float4(*(device const half4*)(V_cache + (kv_head_base + j) * 128 + d4));
        } else {
            kk = float4(ks[d4], ks[d4 + 1], ks[d4 + 2], ks[d4 + 3]);
            v4 = float4(vs[d4], vs[d4 + 1], vs[d4 + 2], vs[d4 + 3]);
        }
        float score = simd_sum(dot(q4, kk));
        if (score > m) {
            float f = (m <= -1e29f) ? 0.0f : fast::exp2(clamp(m - score, -115.0f, 0.0f));
            l = fma(l, f, 1.0f);
            o = fma(o, f, v4);
            m = score;
        } else {
            float e = fast::exp2(clamp(score - m, -115.0f, 0.0f));
            l += e;
            o = fma(v4, e, o);
        }
    }

    threadgroup float Ms[4], Ls[4], Os[4 * 128];
    if (lane == 0) { Ms[sg] = m; Ls[sg] = l; }
    Os[sg * 128 + d4 + 0] = o.x;
    Os[sg * 128 + d4 + 1] = o.y;
    Os[sg * 128 + d4 + 2] = o.z;
    Os[sg * 128 + d4 + 3] = o.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mx_ = max(max(Ms[0], Ms[1]), max(Ms[2], Ms[3]));
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float w = (Ms[i] <= -1e29f) ? 0.0f : fast::exp2(clamp(Ms[i] - mx_, -115.0f, 0.0f));
        num += w * Os[i * 128 + t];
        den += w * Ls[i];
    }
    attn_out[h * 128 + t] = num / max(den, 1e-30f);
}

// Fused Decoder Cross-Attention (1 token, NH=8, Dh=128, 16 simdgroups/head = 512 threads/TG!)
// Q-Norm + online-softmax SDPA over S encoder frames.
kernel void c2_dec_cross_attn(
    device const C2DecState* st [[buffer(0)]],
    device const float* xq [[buffer(1)]],   // [1024]
    device const float* xqn [[buffer(2)]],  // [128]
    device const half* XK [[buffer(3)]],    // [4, 8, S, 128]
    device const half* XV [[buffer(4)]],    // [4, 8, S, 128]
    device float* attn_out [[buffer(5)]],   // [1024]
    constant int& layer_idx [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    uint h = tg.x;
    xq += tg.y * 1024;
    attn_out += tg.y * 1024;
    int S = st->enc_len;

    threadgroup float red_q[4];
    threadgroup float qs[128];
    if (t < 128) {
        float qv = xq[h * 128 + t];
        float sq = simd_sum(qv * qv);
        if (lane == 0) red_q[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 128) {
        float rq = rsqrt((red_q[0] + red_q[1] + red_q[2] + red_q[3]) / 128.0f + st->eps);
        qs[t] = xq[h * 128 + t] * rq * xqn[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float SCALE_LOG2 = 0.08838834764831845f * 1.4426950408889634f; // (1 / sqrt(128)) * LOG2E
    int d4 = int(lane) * 4;
    float4 q4 = float4(qs[d4], qs[d4 + 1], qs[d4 + 2], qs[d4 + 3]) * SCALE_LOG2;

    size_t head_base = ((size_t)layer_idx * 8 + h) * S;
    float m = C2_NEG_LARGE;
    float l = 0.0f;
    float4 o = float4(0.0f);
    for (int j = int(sg); j < S; j += 16) {
        float4 kk = float4(*(device const half4*)(XK + (head_base + j) * 128 + d4));
        float4 v4 = float4(*(device const half4*)(XV + (head_base + j) * 128 + d4));
        float score = simd_sum(dot(q4, kk));
        if (score > m) {
            float f = (m <= -1e29f) ? 0.0f : fast::exp2(clamp(m - score, -115.0f, 0.0f));
            l = fma(l, f, 1.0f);
            o = fma(o, f, v4);
            m = score;
        } else {
            float e = fast::exp2(clamp(score - m, -115.0f, 0.0f));
            l += e;
            o = fma(v4, e, o);
        }
    }

    threadgroup float Ms[16], Ls[16], Os[16 * 128];
    if (lane == 0) { Ms[sg] = m; Ls[sg] = l; }
    Os[sg * 128 + d4 + 0] = o.x;
    Os[sg * 128 + d4 + 1] = o.y;
    Os[sg * 128 + d4 + 2] = o.z;
    Os[sg * 128 + d4 + 3] = o.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t >= 128) return;
    float mx_ = C2_NEG_LARGE;
    for (int i = 0; i < 16; ++i) mx_ = max(mx_, Ms[i]);
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < 16; ++i) {
        float w = (Ms[i] <= -1e29f) ? 0.0f : fast::exp2(clamp(Ms[i] - mx_, -115.0f, 0.0f));
        num += w * Os[i * 128 + t];
        den += w * Ls[i];
    }
    attn_out[h * 128 + t] = num / max(den, 1e-30f);
}

// Single-TG 512-element Argmax + State Update + FUSED Next-Token Embedding Lookup (1 TG x 512t)!
kernel void c2_dec_argmax_embed_step(
    device C2DecState* st [[buffer(0)]],
    device const float* tg_max_val [[buffer(1)]], // [512]
    device const int* tg_max_idx [[buffer(2)]],   // [512]
    device const int* prefix_ids [[buffer(3)]],
    device const half* embed [[buffer(4)]],       // [16384, 1024]
    device float* dec_x [[buffer(5)]],            // [1024]
    device int* out_tokens [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],     // 0..511
    uint sgid [[simdgroup_index_in_threadgroup]], // 0..15
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;

    if (st->pos < st->n_prefix - 1) {
        device const half* erow = embed + (size_t)prefix_ids[st->pos + 1] * 1024;
        dec_x[tid]       = float(erow[tid]);
        dec_x[tid + 512] = float(erow[tid + 512]);
        threadgroup_barrier(mem_flags::mem_device); // Every thread has read the old position.
        if (tid == 0) st->pos += 1;
        return;
    }

    // Reduce 512 per-TG maxima across 16 simdgroups
    float v = tg_max_val[tid];
    int ix = tg_max_idx[tid];
    threadgroup int s_next_tok;
    threadgroup float s_max[16];
    threadgroup int s_idx[16];
    float sg_max = simd_max(v);
    int sg_idx = simd_min((v == sg_max) ? ix : 0x7FFFFFFF);
    if (lane == 0) { s_max[sgid] = sg_max; s_idx[sgid] = sg_idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float bv = s_max[0]; int bi = s_idx[0];
        for (int i = 1; i < 16; ++i) {
            if (s_max[i] > bv || (s_max[i] == bv && s_idx[i] < bi)) {
                bv = s_max[i]; bi = s_idx[i];
            }
        }
        st->pos += 1;
        // A reduction with no winner can return INT_MAX. Stop the entire
        // queued batch before writing a token or indexing the embedding.
        bool finite_max = (as_type<uint>(bv) & 0x7f800000u) != 0x7f800000u;
        if (bi < 0 || bi >= 16384 || !finite_max) {
            st->done = -1;
            s_next_tok = -1;
        } else if (st->stop_after_first_logits) {
            st->cur_token = bi;
            st->done = 1;
            s_next_tok = -1;
        } else if (bi == st->eos_id) {
            st->done = 1;
            s_next_tok = -1;
        } else {
            out_tokens[st->n_emitted] = bi;
            st->n_emitted += 1;
            st->cur_token = bi;
            if (st->pos >= st->max_pos) {
                st->done = 1;
                s_next_tok = -1;
            } else {
                s_next_tok = bi;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int nt = s_next_tok;
    if (nt >= 0) {
        device const half* erow = embed + (size_t)nt * 1024;
        dec_x[tid]       = float(erow[tid]);
        dec_x[tid + 512] = float(erow[tid + 512]);
    }
}

// =========================================================================
// 8. BF12: 12-BIT BF16-PRECISION WEIGHT COMPRESSION (-25% DRAM BW vs FP16)
//    + EXACT FP16 CSR ESCAPE LIST FOR DECODER GEMVS
// =========================================================================

struct C2Bf12PackParams {
    int N, K, esc_cap, exact;
};

struct C2Bf12RawEsc {
    int row;
    ushort col;
    ushort val_bits;
};

kernel void c2_pack_bf12(
    device const ushort* src      [[buffer(0)]],
    device uchar*        W_hi8    [[buffer(1)]],
    device uchar*        W_lo4    [[buffer(2)]],
    device atomic_uint*  esc_cnt  [[buffer(3)]],
    device C2Bf12RawEsc* esc_raw  [[buffer(4)]],
    constant C2Bf12PackParams& p  [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int K2 = p.K >> 1;
    uint total = uint(p.N) * uint(K2);
    if (gid >= total) return;

    int row = int(gid) / K2;
    int col0 = (int(gid) - row * K2) << 1;
    ushort2 w = *(device const ushort2*)(src + (size_t)gid * 2);

    uchar hi0, lo0, hi1, lo1;
    {
        uint h32 = uint(w.x);
        uint exp = (h32 >> 10) & 0x1Fu;
        uint rb  = 3u + ((h32 >> 3) & 1u);
        uint hr  = (h32 + rb) & ~7u;
        uint hre = (hr >> 10) & 0x1Fu;
        if (exp >= 16u || hre >= 16u || (p.exact != 0 && hr != h32)) {
            uint slot = atomic_fetch_add_explicit(esc_cnt, 1u, memory_order_relaxed);
            if (int(slot) < p.esc_cap) esc_raw[slot] = { row, ushort(col0), w.x };
            hi0 = 0u; lo0 = 0u;
        } else {
            hi0 = uchar(((hr >> 8) & 0x80u) | ((hr >> 7) & 0x7Fu));
            lo0 = uchar((hr >> 3) & 0xFu);
        }
    }
    {
        uint h32 = uint(w.y);
        uint exp = (h32 >> 10) & 0x1Fu;
        uint rb  = 3u + ((h32 >> 3) & 1u);
        uint hr  = (h32 + rb) & ~7u;
        uint hre = (hr >> 10) & 0x1Fu;
        if (exp >= 16u || hre >= 16u || (p.exact != 0 && hr != h32)) {
            uint slot = atomic_fetch_add_explicit(esc_cnt, 1u, memory_order_relaxed);
            if (int(slot) < p.esc_cap) esc_raw[slot] = { row, ushort(col0 + 1), w.y };
            hi1 = 0u; lo1 = 0u;
        } else {
            hi1 = uchar(((hr >> 8) & 0x80u) | ((hr >> 7) & 0x7Fu));
            lo1 = uchar((hr >> 3) & 0xFu);
        }
    }
    W_hi8[(size_t)gid * 2 + 0] = hi0;
    W_hi8[(size_t)gid * 2 + 1] = hi1;
    W_lo4[(size_t)gid]         = uchar(lo0 | (lo1 << 4));
}

inline float4 c2_unpack_bf12_x4(uchar4 hi, ushort lo16) {
    ushort4 h    = ushort4(hi);
    ushort4 nib  = ushort4(lo16 & 0xFu, (lo16 >> 4) & 0xFu, (lo16 >> 8) & 0xFu, (lo16 >> 12) & 0xFu);
    ushort4 bits = ((h & 0x80u) << 8) | ((h & 0x7Fu) << 7) | (nib << 3);
    return float4(as_type<half4>(bits));
}

struct C2Bf12GemvParams {
    int N;
    int n_esc;
};

// BF12 Fused RMSNorm + GEMV (K=1024 -> N=2048 sqkv or N=1024 xq): 16 weights/lane, 2 K-iters!
kernel void c2_dec_gemv_rms_k1024_bf12(
    device const C2DecState* st    [[buffer(0)]],
    device const float* dec_x      [[buffer(1)]],
    device const float* norm_w     [[buffer(2)]],
    device const uchar* W_hi8      [[buffer(3)]],
    device const uchar* W_lo4      [[buffer(4)]],
    device const int* esc_ptr      [[buffer(5)]],
    device const ushort* esc_col   [[buffer(6)]],
    device const half* esc_val     [[buffer(7)]],
    device float* y_out            [[buffer(8)]],
    constant C2Bf12GemvParams& p   [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;

    int b0 = int(tid) * 4;
    int b1 = b0 + 512;
    float4 v0 = *(device const float4*)(dec_x + b0);
    float4 v1 = *(device const float4*)(dec_x + b1);
    float sq = dot(v0, v0) + dot(v1, v1);
    threadgroup float s_sq[4];
    sq = simd_sum(sq);
    if (lane == 0) s_sq[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 1024.0f) + st->eps);

    threadgroup float xs[1024];
    *(threadgroup float4*)(xs + b0) = v0 * inv * (*(device const float4*)(norm_w + b0));
    *(threadgroup float4*)(xs + b1) = v1 * inv * (*(device const float4*)(norm_w + b1));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = int(tgid) * 8 + int(sgid) * 2;
    if (r0 >= p.N) return;

    device const uchar* wh0 = W_hi8 + (size_t)r0 * 1024;
    device const uchar* wl0 = W_lo4 + (size_t)r0 * 512;
    device const uchar* wh1 = wh0 + 1024;
    device const uchar* wl1 = wl0 + 512;

    float a0 = 0.0f, a1 = 0.0f;
    for (int k = int(lane) * 16; k < 1024; k += 512) {
        threadgroup const float* xp = xs + k;
        float4 xq0 = *(threadgroup const float4*)(xp);
        float4 xq1 = *(threadgroup const float4*)(xp + 4);
        float4 xq2 = *(threadgroup const float4*)(xp + 8);
        float4 xq3 = *(threadgroup const float4*)(xp + 12);
        int k2 = k >> 1;
        uint4 h0 = *(device const uint4*)(wh0 + k);
        uint2 l0 = *(device const uint2*)(wl0 + k2);
        a0 += dot(c2_unpack_bf12_x4(as_type<uchar4>(h0.x), ushort(l0.x & 0xFFFFu)), xq0)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h0.y), ushort(l0.x >> 16)),      xq1)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h0.z), ushort(l0.y & 0xFFFFu)), xq2)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h0.w), ushort(l0.y >> 16)),      xq3);
        uint4 h1 = *(device const uint4*)(wh1 + k);
        uint2 l1 = *(device const uint2*)(wl1 + k2);
        a1 += dot(c2_unpack_bf12_x4(as_type<uchar4>(h1.x), ushort(l1.x & 0xFFFFu)), xq0)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h1.y), ushort(l1.x >> 16)),      xq1)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h1.z), ushort(l1.y & 0xFFFFu)), xq2)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h1.w), ushort(l1.y >> 16)),      xq3);
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        if (p.n_esc != 0) {
            for (int e = esc_ptr[r0 + 0], ee = esc_ptr[r0 + 1]; e < ee; ++e) a0 += float(esc_val[e]) * xs[esc_col[e]];
            for (int e = esc_ptr[r0 + 1], ee = esc_ptr[r0 + 2]; e < ee; ++e) a1 += float(esc_val[e]) * xs[esc_col[e]];
        }
        y_out[r0 + 0] = a0;
        y_out[r0 + 1] = a1;
    }
}

// BF12 Zero-SRAM Residual GEMV (K=1024 -> N=1024: self_o, cross_o): 16 weights/lane, 2 K-iters!
kernel void c2_dec_gemv_res_k1024_bf12(
    device const C2DecState* st    [[buffer(0)]],
    device const float* x_in       [[buffer(1)]],
    device const uchar* W_hi8      [[buffer(2)]],
    device const uchar* W_lo4      [[buffer(3)]],
    device const int* esc_ptr      [[buffer(4)]],
    device const ushort* esc_col   [[buffer(5)]],
    device const half* esc_val     [[buffer(6)]],
    device float* dec_x            [[buffer(7)]],
    constant C2Bf12GemvParams& p   [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    int r0 = int(tgid) * 8 + int(sgid) * 2;
    if (r0 >= 1024) return;

    device const uchar* wh0 = W_hi8 + (size_t)r0 * 1024;
    device const uchar* wl0 = W_lo4 + (size_t)r0 * 512;
    device const uchar* wh1 = wh0 + 1024;
    device const uchar* wl1 = wl0 + 512;

    float a0 = 0.0f, a1 = 0.0f;
    for (int k = int(lane) * 16; k < 1024; k += 512) {
        device const float* xp = x_in + k;
        float4 xq0 = *(device const float4*)(xp);
        float4 xq1 = *(device const float4*)(xp + 4);
        float4 xq2 = *(device const float4*)(xp + 8);
        float4 xq3 = *(device const float4*)(xp + 12);
        int k2 = k >> 1;
        uint4 h0 = *(device const uint4*)(wh0 + k);
        uint2 l0 = *(device const uint2*)(wl0 + k2);
        a0 += dot(c2_unpack_bf12_x4(as_type<uchar4>(h0.x), ushort(l0.x & 0xFFFFu)), xq0)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h0.y), ushort(l0.x >> 16)),      xq1)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h0.z), ushort(l0.y & 0xFFFFu)), xq2)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h0.w), ushort(l0.y >> 16)),      xq3);
        uint4 h1 = *(device const uint4*)(wh1 + k);
        uint2 l1 = *(device const uint2*)(wl1 + k2);
        a1 += dot(c2_unpack_bf12_x4(as_type<uchar4>(h1.x), ushort(l1.x & 0xFFFFu)), xq0)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h1.y), ushort(l1.x >> 16)),      xq1)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h1.z), ushort(l1.y & 0xFFFFu)), xq2)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h1.w), ushort(l1.y >> 16)),      xq3);
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        if (p.n_esc != 0) {
            for (int e = esc_ptr[r0 + 0], ee = esc_ptr[r0 + 1]; e < ee; ++e) a0 += float(esc_val[e]) * x_in[esc_col[e]];
            for (int e = esc_ptr[r0 + 1], ee = esc_ptr[r0 + 2]; e < ee; ++e) a1 += float(esc_val[e]) * x_in[esc_col[e]];
        }
        dec_x[r0 + 0] += a0;
        dec_x[r0 + 1] += a1;
    }
}

// BF12 Zero-SRAM L2-direct Residual GEMV for FFN down_proj (K=3072 -> N=1024): 6 K-iters!
kernel void c2_dec_gemv_res_k3072_bf12(
    device const C2DecState* st    [[buffer(0)]],
    device const float* x_in       [[buffer(1)]],
    device const uchar* W_hi8      [[buffer(2)]],
    device const uchar* W_lo4      [[buffer(3)]],
    device const int* esc_ptr      [[buffer(4)]],
    device const ushort* esc_col   [[buffer(5)]],
    device const half* esc_val     [[buffer(6)]],
    device float* dec_x            [[buffer(7)]],
    constant C2Bf12GemvParams& p   [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    int r0 = int(tgid) * 8 + int(sgid) * 2;
    if (r0 >= 1024) return;

    device const uchar* wh0 = W_hi8 + (size_t)r0 * 3072;
    device const uchar* wl0 = W_lo4 + (size_t)r0 * 1536;
    device const uchar* wh1 = wh0 + 3072;
    device const uchar* wl1 = wl0 + 1536;

    float a0 = 0.0f, a1 = 0.0f;
    for (int k = int(lane) * 16; k < 3072; k += 512) {
        device const float* xp = x_in + k;
        float4 xq0 = *(device const float4*)(xp);
        float4 xq1 = *(device const float4*)(xp + 4);
        float4 xq2 = *(device const float4*)(xp + 8);
        float4 xq3 = *(device const float4*)(xp + 12);
        int k2 = k >> 1;
        uint4 h0 = *(device const uint4*)(wh0 + k);
        uint2 l0 = *(device const uint2*)(wl0 + k2);
        a0 += dot(c2_unpack_bf12_x4(as_type<uchar4>(h0.x), ushort(l0.x & 0xFFFFu)), xq0)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h0.y), ushort(l0.x >> 16)),      xq1)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h0.z), ushort(l0.y & 0xFFFFu)), xq2)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h0.w), ushort(l0.y >> 16)),      xq3);
        uint4 h1 = *(device const uint4*)(wh1 + k);
        uint2 l1 = *(device const uint2*)(wl1 + k2);
        a1 += dot(c2_unpack_bf12_x4(as_type<uchar4>(h1.x), ushort(l1.x & 0xFFFFu)), xq0)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h1.y), ushort(l1.x >> 16)),      xq1)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h1.z), ushort(l1.y & 0xFFFFu)), xq2)
            + dot(c2_unpack_bf12_x4(as_type<uchar4>(h1.w), ushort(l1.y >> 16)),      xq3);
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        if (p.n_esc != 0) {
            for (int e = esc_ptr[r0 + 0], ee = esc_ptr[r0 + 1]; e < ee; ++e) a0 += float(esc_val[e]) * x_in[esc_col[e]];
            for (int e = esc_ptr[r0 + 1], ee = esc_ptr[r0 + 2]; e < ee; ++e) a1 += float(esc_val[e]) * x_in[esc_col[e]];
        }
        dec_x[r0 + 0] += a0;
        dec_x[r0 + 1] += a1;
    }
}

// BF12 Fused RMSNorm + FFN Gate+Up + SwiGLU GEMV (K=1024 -> N=3072): 16 weights/lane, 2 K-iters!
kernel void c2_dec_gemv_rms_swiglu_bf12(
    device const C2DecState* st    [[buffer(0)]],
    device const float* dec_x      [[buffer(1)]],
    device const float* norm_w     [[buffer(2)]],
    device const uchar* W_hi8      [[buffer(3)]],
    device const uchar* W_lo4      [[buffer(4)]],
    device const int* esc_ptr      [[buffer(5)]],
    device const ushort* esc_col   [[buffer(6)]],
    device const half* esc_val     [[buffer(7)]],
    device float* y_out            [[buffer(8)]],
    constant C2Bf12GemvParams& p   [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;

    int b0 = int(tid) * 4;
    int b1 = b0 + 512;
    float4 v0 = *(device const float4*)(dec_x + b0);
    float4 v1 = *(device const float4*)(dec_x + b1);
    float sq = dot(v0, v0) + dot(v1, v1);
    threadgroup float s_sq[4];
    sq = simd_sum(sq);
    if (lane == 0) s_sq[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 1024.0f) + st->eps);

    threadgroup float xs[1024];
    *(threadgroup float4*)(xs + b0) = v0 * inv * (*(device const float4*)(norm_w + b0));
    *(threadgroup float4*)(xs + b1) = v1 * inv * (*(device const float4*)(norm_w + b1));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = int(tgid) * 8 + int(sgid) * 2;
    if (r0 >= 3072) return;

    device const uchar* wh_g0 = W_hi8 + (size_t)(r0 + 0) * 1024;
    device const uchar* wl_g0 = W_lo4 + (size_t)(r0 + 0) * 512;
    device const uchar* wh_u0 = W_hi8 + (size_t)(r0 + 3072) * 1024;
    device const uchar* wl_u0 = W_lo4 + (size_t)(r0 + 3072) * 512;
    device const uchar* wh_g1 = wh_g0 + 1024;
    device const uchar* wl_g1 = wl_g0 + 512;
    device const uchar* wh_u1 = wh_u0 + 1024;
    device const uchar* wl_u1 = wl_u0 + 512;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (int k = int(lane) * 16; k < 1024; k += 512) {
        threadgroup const float* xp = xs + k;
        float4 xq0 = *(threadgroup const float4*)(xp);
        float4 xq1 = *(threadgroup const float4*)(xp + 4);
        float4 xq2 = *(threadgroup const float4*)(xp + 8);
        float4 xq3 = *(threadgroup const float4*)(xp + 12);
        int k2 = k >> 1;
        {
            uint4 h = *(device const uint4*)(wh_g0 + k);
            uint2 l = *(device const uint2*)(wl_g0 + k2);
            g0 += dot(c2_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),      xq1)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),      xq3);
        }
        {
            uint4 h = *(device const uint4*)(wh_u0 + k);
            uint2 l = *(device const uint2*)(wl_u0 + k2);
            u0 += dot(c2_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),      xq1)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),      xq3);
        }
        {
            uint4 h = *(device const uint4*)(wh_g1 + k);
            uint2 l = *(device const uint2*)(wl_g1 + k2);
            g1 += dot(c2_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),      xq1)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),      xq3);
        }
        {
            uint4 h = *(device const uint4*)(wh_u1 + k);
            uint2 l = *(device const uint2*)(wl_u1 + k2);
            u1 += dot(c2_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),      xq1)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),      xq3);
        }
    }

    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane == 0) {
        if (p.n_esc != 0) {
            for (int e = esc_ptr[r0 + 0],    ee = esc_ptr[r0 + 1];    e < ee; ++e) g0 += float(esc_val[e]) * xs[esc_col[e]];
            for (int e = esc_ptr[r0 + 3072], ee = esc_ptr[r0 + 3073]; e < ee; ++e) u0 += float(esc_val[e]) * xs[esc_col[e]];
            for (int e = esc_ptr[r0 + 1],    ee = esc_ptr[r0 + 2];    e < ee; ++e) g1 += float(esc_val[e]) * xs[esc_col[e]];
            for (int e = esc_ptr[r0 + 3073], ee = esc_ptr[r0 + 3074]; e < ee; ++e) u1 += float(esc_val[e]) * xs[esc_col[e]];
        }
        y_out[r0 + 0] = c2_silu(g0) * u0;
        y_out[r0 + 1] = c2_silu(g1) * u1;
    }
}

// BF12 Fused Final RMSNorm + Tied LM Head [16384, 1024] + Per-TG Argmax (512 TGs x 256t)!
kernel void c2_dec_lm_head_max_bf12(
    device const C2DecState* st    [[buffer(0)]],
    device const float* dec_x      [[buffer(1)]],
    device const float* norm_w     [[buffer(2)]],
    device const uchar* W_hi8      [[buffer(3)]],
    device const uchar* W_lo4      [[buffer(4)]],
    device const int* esc_ptr      [[buffer(5)]],
    device const ushort* esc_col   [[buffer(6)]],
    device const half* esc_val     [[buffer(7)]],
    device float* tg_max_val       [[buffer(8)]],
    device int* tg_max_idx         [[buffer(9)]],
    device float* logits_opt       [[buffer(10)]],
    constant C2Bf12GemvParams& p   [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done || st->pos < st->n_prefix - 1) return;

    int b0 = int(tid) * 4;
    float4 v0 = *(device const float4*)(dec_x + b0);
    float sq = dot(v0, v0);
    threadgroup float s_sq[8];
    sq = simd_sum(sq);
    if (lane == 0) s_sq[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3] + s_sq[4] + s_sq[5] + s_sq[6] + s_sq[7];
    float inv = rsqrt(tot * (1.0f / 1024.0f) + st->eps);

    threadgroup float xs[1024];
    *(threadgroup float4*)(xs + b0) = v0 * inv * (*(device const float4*)(norm_w + b0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = int(tgid) * 32 + int(sgid) * 4;
    device const uchar* wh0 = W_hi8 + (size_t)r0 * 1024;
    device const uchar* wl0 = W_lo4 + (size_t)r0 * 512;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = int(lane) * 16; k < 1024; k += 512) {
        threadgroup const float* xp = xs + k;
        float4 xq0 = *(threadgroup const float4*)(xp);
        float4 xq1 = *(threadgroup const float4*)(xp + 4);
        float4 xq2 = *(threadgroup const float4*)(xp + 8);
        float4 xq3 = *(threadgroup const float4*)(xp + 12);
        int k2 = k >> 1;
        {
            uint4 h = *(device const uint4*)(wh0 + k);
            uint2 l = *(device const uint2*)(wl0 + k2);
            a0 += dot(c2_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),      xq1)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),      xq3);
        }
        {
            uint4 h = *(device const uint4*)(wh0 + 1024 + k);
            uint2 l = *(device const uint2*)(wl0 + 512 + k2);
            a1 += dot(c2_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),      xq1)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),      xq3);
        }
        {
            uint4 h = *(device const uint4*)(wh0 + 2048 + k);
            uint2 l = *(device const uint2*)(wl0 + 1024 + k2);
            a2 += dot(c2_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),      xq1)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),      xq3);
        }
        {
            uint4 h = *(device const uint4*)(wh0 + 3072 + k);
            uint2 l = *(device const uint2*)(wl0 + 1536 + k2);
            a3 += dot(c2_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),      xq1)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
                + dot(c2_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),      xq3);
        }
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);

    threadgroup float s_mval[8];
    threadgroup int s_midx[8];
    if (lane == 0) {
        if (p.n_esc != 0) {
            for (int e = esc_ptr[r0 + 0], ee = esc_ptr[r0 + 1]; e < ee; ++e) a0 += float(esc_val[e]) * xs[esc_col[e]];
            for (int e = esc_ptr[r0 + 1], ee = esc_ptr[r0 + 2]; e < ee; ++e) a1 += float(esc_val[e]) * xs[esc_col[e]];
            for (int e = esc_ptr[r0 + 2], ee = esc_ptr[r0 + 3]; e < ee; ++e) a2 += float(esc_val[e]) * xs[esc_col[e]];
            for (int e = esc_ptr[r0 + 3], ee = esc_ptr[r0 + 4]; e < ee; ++e) a3 += float(esc_val[e]) * xs[esc_col[e]];
        }
        if (st->stop_after_first_logits) {
            logits_opt[r0 + 0] = a0;
            logits_opt[r0 + 1] = a1;
            logits_opt[r0 + 2] = a2;
            logits_opt[r0 + 3] = a3;
        }
        float bv = a0; int bi = r0 + 0;
        if (a1 > bv) { bv = a1; bi = r0 + 1; }
        if (a2 > bv) { bv = a2; bi = r0 + 2; }
        if (a3 > bv) { bv = a3; bi = r0 + 3; }
        s_mval[sgid] = bv;
        s_midx[sgid] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv = s_mval[0]; int bi = s_midx[0];
        for (int i = 1; i < 8; ++i) {
            if (s_mval[i] > bv || (s_mval[i] == bv && s_midx[i] < bi)) {
                bv = s_mval[i]; bi = s_midx[i];
            }
        }
        tg_max_val[tgid] = bv;
        tg_max_idx[tgid] = bi;
    }
}
