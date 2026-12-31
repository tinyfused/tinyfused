// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Kokoro-82M model-specific kernels
// Assumes tf_metal_common.metal + tf_metal_conv1d.metal are prepended.

constant float KK_LOG2E = 1.4426950408889634f;

// Exact FP64->FP32 20-point periodic Hann window and cos/sin(2*pi*m/20) LUTs (zero trig calls in STFT/iSTFT!)
constant float KK_HANN20[20] = {
    0.000000000f, 0.024471742f, 0.095491503f, 0.206107374f, 0.345491503f,
    0.500000000f, 0.654508497f, 0.793892626f, 0.904508497f, 0.975528258f,
    1.000000000f, 0.975528258f, 0.904508497f, 0.793892626f, 0.654508497f,
    0.500000000f, 0.345491503f, 0.206107374f, 0.095491503f, 0.024471742f
};
constant float KK_HANN20_SQ[20] = {
    0.000000000f, 0.000598866f, 0.009118627f, 0.042480250f, 0.119364379f,
    0.250000000f, 0.428381373f, 0.630265502f, 0.818135621f, 0.951655382f,
    1.000000000f, 0.951655382f, 0.818135621f, 0.630265502f, 0.428381373f,
    0.250000000f, 0.119364379f, 0.042480250f, 0.009118627f, 0.000598866f
};
constant float KK_COS20[20] = {
     1.000000000f,  0.951056516f,  0.809016994f,  0.587785252f,  0.309016994f,
     0.000000000f, -0.309016994f, -0.587785252f, -0.809016994f, -0.951056516f,
    -1.000000000f, -0.951056516f, -0.809016994f, -0.587785252f, -0.309016994f,
     0.000000000f,  0.309016994f,  0.587785252f,  0.809016994f,  0.951056516f
};
constant float KK_SIN20[20] = {
     0.000000000f,  0.309016994f,  0.587785252f,  0.809016994f,  0.951056516f,
     1.000000000f,  0.951056516f,  0.809016994f,  0.587785252f,  0.309016994f,
     0.000000000f, -0.309016994f, -0.587785252f, -0.809016994f, -0.951056516f,
    -1.000000000f, -0.951056516f, -0.809016994f, -0.587785252f, -0.309016994f
};

// =========================================================================
// 1. ALBERT FRONTEND (FP32 — exact pred_dur integers!)
// =========================================================================
struct AlbertEmbParams {
    int T;
    float eps;
};

// Grid: (T, 1, 1), TG: (128, 1, 1) — exact 1 thread per embedding dim (E=128)
// Preserves exact FP32 reduction order feeding 12-layer ALBERT -> F0 phase integration!
kernel void kk_albert_embed_ln_f32(
    device const int* input_ids [[buffer(0)]],
    device const float* word_emb [[buffer(1)]], // [178, 128]
    device const float* pos_emb [[buffer(2)]],  // [512, 128] (with token_type[0] folded)
    device const float* ln_w [[buffer(3)]],     // [128]
    device const float* ln_b [[buffer(4)]],     // [128]
    device float* out [[buffer(5)]],            // [T, 128]
    constant AlbertEmbParams& p [[buffer(6)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (int(t) >= p.T) return;
    int id = input_ids[t];
    float v = word_emb[id * 128 + tid] + pos_emb[t * 128 + tid];

    threadgroup float s_sum[4];
    threadgroup float s_sum2[4];
    float ss = simd_sum(v);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f);

    float d = v - mean;
    float ss2 = simd_sum(d * d);
    if ((tid & 31) == 0) s_sum2[sg] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = (s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3]) * (1.0f / 128.0f);
    float inv = rsqrt(var + p.eps);

    out[t * 128 + tid] = d * inv * ln_w[tid] + ln_b[tid];
}

struct BiasParams {
    int M, N;
};

kernel void kk_add_bias_f32(
    device float* Y [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant BiasParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int r = int(gid.y);
    if (c >= p.N || r >= p.M) return;
    Y[(size_t)r * p.N + c] += bias[c];
}

kernel void kk_add_bias_vec4_f32(
    device float4* Y4 [[buffer(0)]],
    device const float4* bias4 [[buffer(1)]],
    constant BiasParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int N4 = p.N >> 2;
    int c4 = int(gid.x);
    int r  = int(gid.y);
    if (c4 >= N4 || r >= p.M) return;
    Y4[(size_t)r * N4 + c4] += bias4[c4];
}

kernel void kk_fill_bias_f32(
    device float* Y [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant BiasParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int r = int(gid.y);
    if (c >= p.N || r >= p.M) return;
    Y[(size_t)r * p.N + c] = bias[c];
}

kernel void kk_fill_bias_vec4_f32(
    device float4* Y4 [[buffer(0)]],
    device const float4* bias4 [[buffer(1)]],
    constant BiasParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int N4 = p.N >> 2;
    int c4 = int(gid.x);
    int r  = int(gid.y);
    if (c4 >= N4 || r >= p.M) return;
    Y4[(size_t)r * N4 + c4] = bias4[c4];
}

// Albert NewGELUActivation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
kernel void kk_add_bias_gelu_new_f32(
    device float* Y [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant BiasParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int r = int(gid.y);
    if (c >= p.N || r >= p.M) return;
    float x = Y[(size_t)r * p.N + c] + bias[c];
    float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    Y[(size_t)r * p.N + c] = 0.5f * x * (1.0f + tf_tanh(inner));
}

// Fused residual + bias + LayerNorm (FP32): out[t, d] = LN(res[t, d] + proj[t, d] + bias[d])
// Grid: (T, 1, 1), TG: (256, 1, 1) (8 simdgroups — preserves exact FP32 ALBERT reduction order!)
struct ResLnParams {
    int T, D;
    float eps;
};

kernel void kk_res_bias_ln_f32(
    device const float* res [[buffer(0)]],
    device const float* proj [[buffer(1)]],
    device const float* proj_b [[buffer(2)]],
    device const float* ln_w [[buffer(3)]],
    device const float* ln_b [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant ResLnParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.T) return;
    int base = int(row) * p.D;
    float s = 0.0f;
    for (int d = int(tid); d < p.D; d += int(tpg)) {
        float v = res[base + d] + proj[base + d] + proj_b[d];
        out[base + d] = v;
        s += v;
    }
    threadgroup float s_m[32];
    threadgroup float s_v[32];
    s = simd_sum(s);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_m[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tpg >> 5;
    float total = 0.0f;
    for (uint j = 0; j < nsg; ++j) total += s_m[j];
    float mean = total / float(p.D);

    float s2 = 0.0f;
    for (int d = int(tid); d < p.D; d += int(tpg)) {
        float diff = out[base + d] - mean;
        s2 = fma(diff, diff, s2);
    }
    s2 = simd_sum(s2);
    if ((tid & 31) == 0) s_v[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total2 = 0.0f;
    for (uint j = 0; j < nsg; ++j) total2 += s_v[j];
    float inv = rsqrt(max(total2 / float(p.D), 0.0f) + p.eps);

    for (int d = int(tid); d < p.D; d += int(tpg)) {
        out[base + d] = (out[base + d] - mean) * inv * ln_w[d] + ln_b[d];
    }
}

// 1-simdgroup-per-(qt, head) zero-barrier online softmax attention for Albert (H=12, Dh=64)
// Keeps exact exp() because 12-layer ALBERT feeds F0 phase integration (precision-sensitive!).
// Grid: (T, 12, 1), TG: (32, 1, 1)
kernel void kk_albert_attn_f32(
    device const float* qkv [[buffer(0)]],   // [T, 2304] (no bias yet)
    device const float* qkv_b [[buffer(1)]], // [2304]
    device float* ctx [[buffer(2)]],         // [T, 768]
    constant int& T [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    int qt = int(tgid.x);
    int h = int(tgid.y);
    if (qt >= T || h >= 12) return;

    int d0 = h * 64 + int(lane);
    int d1 = d0 + 32;
    float q0 = qkv[qt * 2304 + d0] + qkv_b[d0];
    float q1 = qkv[qt * 2304 + d1] + qkv_b[d1];
    float kb0 = qkv_b[768 + d0], kb1 = qkv_b[768 + d1];
    float vb0 = qkv_b[1536 + d0], vb1 = qkv_b[1536 + d1];

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (int kt = 0; kt < T; ++kt) {
        device const float* row = qkv + kt * 2304;
        float k0 = row[768 + d0] + kb0;
        float k1 = row[768 + d1] + kb1;
        float score = simd_sum(fma(q0, k0, q1 * k1)) * 0.125f; // 1/sqrt(64)

        float new_m = max(m_val, score);
        float alpha = exp(clamp(m_val - new_m, -80.0f, 0.0f));
        float w = exp(clamp(score - new_m, -80.0f, 0.0f));
        l_val = fma(l_val, alpha, w);
        float v0 = row[1536 + d0] + vb0;
        float v1 = row[1536 + d1] + vb1;
        acc0 = fma(acc0, alpha, w * v0);
        acc1 = fma(acc1, alpha, w * v1);
        m_val = new_m;
    }

    float inv_l = 1.0f / l_val;
    ctx[qt * 768 + d0] = acc0 * inv_l;
    ctx[qt * 768 + d1] = acc1 * inv_l;
}

// =========================================================================
// 2. TEXT ENCODER & PROSODY PREDICTOR HELPERS (FP32, float4 vectorized!)
// =========================================================================
kernel void kk_tenc_embed_f32(
    device const int* input_ids [[buffer(0)]],
    device const float4* emb4 [[buffer(1)]], // [178, 128] float4
    device float4* out4 [[buffer(2)]],       // [T, 128] float4
    constant int& T [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x);
    int t  = int(gid.y);
    if (c4 >= 128 || t >= T) return;
    out4[(size_t)t * 128 + c4] = emb4[(size_t)input_ids[t] * 128 + c4];
}

// Fused LayerNorm(512, eps=1e-5) + LeakyReLU(0.2) in-place for TextEncoder CNN
// Grid: (T, 1, 1), TG: (256, 1, 1)
kernel void kk_ln_lrelu_inplace_f32(
    device float* X [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    constant ResLnParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.T) return;
    int base = int(row) * p.D;
    float s = 0.0f;
    for (int d = int(tid); d < p.D; d += int(tpg)) s += X[base + d];
    threadgroup float s_m[32];
    threadgroup float s_v[32];
    s = simd_sum(s);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_m[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tpg >> 5;
    float tot = 0.0f;
    for (uint j = 0; j < nsg; ++j) tot += s_m[j];
    float mean = tot / float(p.D);

    float s2 = 0.0f;
    for (int d = int(tid); d < p.D; d += int(tpg)) {
        float diff = X[base + d] - mean;
        s2 = fma(diff, diff, s2);
    }
    s2 = simd_sum(s2);
    if ((tid & 31) == 0) s_v[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot2 = 0.0f;
    for (uint j = 0; j < nsg; ++j) tot2 += s_v[j];
    float inv = rsqrt(max(tot2 / float(p.D), 0.0f) + p.eps);

    for (int d = int(tid); d < p.D; d += int(tpg)) {
        float y = (X[base + d] - mean) * inv * gamma[d] + beta[d];
        X[base + d] = (y >= 0.0f) ? y : (y * 0.2f);
    }
}

// Concat [X[T, 512], style[128]] -> out[T, 640] (float4 vectorized: 160 float4s/row!)
kernel void kk_concat_style_f32(
    device const float4* X4 [[buffer(0)]],
    device const float4* style4 [[buffer(1)]],
    device float4* out4 [[buffer(2)]],
    constant int& T [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x);
    int t  = int(gid.y);
    if (c4 >= 160 || t >= T) return;
    out4[(size_t)t * 160 + c4] = (c4 < 128) ? X4[(size_t)t * 128 + c4] : style4[c4 - 128];
}

// Fused AdaLayerNorm(512, eps=1e-5) + concat style[128] -> out[T, 640]
// Grid: (T, 1, 1), TG: (256, 1, 1)
kernel void kk_adaln_concat_style_f32(
    device const float* X [[buffer(0)]],        // [T, 512]
    device const float* gamma_p1 [[buffer(1)]], // precomputed (1 + gamma) [512]
    device const float* beta [[buffer(2)]],     // precomputed beta [512]
    device const float* style [[buffer(3)]],    // [128]
    device float* out [[buffer(4)]],            // [T, 640]
    constant ResLnParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.T) return;
    int base_in = int(row) * 512;
    int base_out = int(row) * 640;
    float s = 0.0f;
    for (int d = int(tid); d < 512; d += int(tpg)) s += X[base_in + d];
    threadgroup float s_m[32];
    threadgroup float s_v[32];
    s = simd_sum(s);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_m[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tpg >> 5;
    float tot = 0.0f;
    for (uint j = 0; j < nsg; ++j) tot += s_m[j];
    float mean = tot * (1.0f / 512.0f);

    float s2 = 0.0f;
    for (int d = int(tid); d < 512; d += int(tpg)) {
        float diff = X[base_in + d] - mean;
        s2 = fma(diff, diff, s2);
    }
    s2 = simd_sum(s2);
    if ((tid & 31) == 0) s_v[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot2 = 0.0f;
    for (uint j = 0; j < nsg; ++j) tot2 += s_v[j];
    float inv = rsqrt(max(tot2 * (1.0f / 512.0f), 0.0f) + p.eps);

    for (int d = int(tid); d < 512; d += int(tpg)) {
        out[base_out + d] = (X[base_in + d] - mean) * inv * gamma_p1[d] + beta[d];
    }
    if (tid < 128) {
        out[base_out + 512 + tid] = style[tid];
    }
}

struct AlignParams {
    int T_aln, C;
};

// Vectorized float4 alignment gather (C = 512 or 640, always multiple of 4!)
kernel void kk_align_gather_f32(
    device const float4* src4 [[buffer(0)]],
    device const int* aln_idx [[buffer(1)]],
    device float4* dst4 [[buffer(2)]],
    constant AlignParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int C4 = p.C >> 2;
    int c4 = int(gid.x);
    int j  = int(gid.y);
    if (c4 >= C4 || j >= p.T_aln) return;
    int i = aln_idx[j];
    dst4[(size_t)j * C4 + c4] = src4[(size_t)i * C4 + c4];
}

// Nearest 2x upsample (float4, or padded to C_pad)
struct Up2Params {
    int T_in, C, C_pad;
};

kernel void kk_upsample2_f32(
    device const float4* src4 [[buffer(0)]],
    device float4* dst4 [[buffer(1)]],
    constant Up2Params& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int C4 = p.C >> 2;
    int c4 = int(gid.x);
    int t  = int(gid.y);
    if (c4 >= C4 || t >= 2 * p.T_in) return;
    dst4[(size_t)t * C4 + c4] = src4[(size_t)(t >> 1) * C4 + c4];
}

kernel void kk_upsample2_pad_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant Up2Params& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int t = int(gid.y);
    if (c >= p.C_pad || t >= 2 * p.T_in) return;
    dst[(size_t)t * p.C_pad + c] = (c < p.C) ? src[(size_t)(t >> 1) * p.C + c] : 0.0f;
}

kernel void kk_pad_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant Up2Params& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int t = int(gid.y);
    if (c >= p.C_pad || t >= p.T_in) return;
    dst[(size_t)t * p.C_pad + c] = (c < p.C) ? src[(size_t)t * p.C + c] : 0.0f;
}

// Vectorized float4 (a + b) * rsqrt(2) (N % 4 == 0)
kernel void kk_res_add_rsqrt2_f32(
    device float4* a4 [[buffer(0)]],
    device const float4* b4 [[buffer(1)]],
    constant int& N4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= N4) return;
    a4[gid] = (a4[gid] + b4[gid]) * 0.7071067811865475f;
}

// =========================================================================
// 3. DECODER CONCATENATION HELPERS
// =========================================================================
// Concat [asr[T, 512], F0_down[T, 1], N_down[T, 1]] -> out[T, 514]
kernel void kk_concat_dec_encode_f32(
    device const float* asr [[buffer(0)]],
    device const float* f0d [[buffer(1)]],
    device const float* nd [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& T [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int t = int(gid.y);
    if (c >= 514 || t >= T) return;
    float v;
    if (c < 512) v = asr[(size_t)t * 512 + c];
    else if (c == 512) v = f0d[t];
    else v = nd[t];
    out[(size_t)t * 514 + c] = v;
}

// Concat [x[T, 1024], asr_res[T, 64], F0_down[T, 1], N_down[T, 1]] -> out[T, 1090]
kernel void kk_concat_dec_decode_f32(
    device const float* x [[buffer(0)]],
    device const float* asr_res [[buffer(1)]],
    device const float* f0d [[buffer(2)]],
    device const float* nd [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant int& T [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int t = int(gid.y);
    if (c >= 1090 || t >= T) return;
    float v;
    if (c < 1024) v = x[(size_t)t * 1024 + c];
    else if (c < 1088) v = asr_res[(size_t)t * 64 + (c - 1024)];
    else if (c == 1088) v = f0d[t];
    else v = nd[t];
    out[(size_t)t * 1090 + c] = v;
}

// =========================================================================
// 4. ISTFTNET HARMONIC SOURCE (m_source / SineGen) — 100% FP32!
// =========================================================================
// 1 threadgroup of 9 threads computes exact FP32 phase cumsum across T_f0
kernel void kk_f0_phase_cumsum_f32(
    device const float* f0 [[buffer(0)]],        // [T_f0]
    device float* phase_low [[buffer(1)]],       // [T_f0, 9] (cycles * 300)
    constant int& T_f0 [[buffer(2)]],
    uint h [[thread_index_in_threadgroup]])
{
    if (h >= 9) return;
    float mult = float(h + 1) / 24000.0f;
    float acc = 0.0f;
    for (int j = 0; j < T_f0; ++j) {
        float x = f0[j] * mult;
        float rad = x - floor(x);
        acc += rad;
        phase_low[j * 9 + h] = acc * 300.0f;
    }
}

// Deterministic PCG / SplitMix32 hash -> uniform (0,1] -> Box-Muller N(0,1)
inline float kk_hash_u01(uint s) {
    s = (s ^ 61u) ^ (s >> 16u);
    s *= 9u;
    s = s ^ (s >> 4u);
    s *= 0x27d4eb2du;
    s = s ^ (s >> 15u);
    return (float(s) + 1.0f) * (1.0f / 4294967297.0f);
}

inline float kk_randn(uint seed, uint idx) {
    float u1 = kk_hash_u01(seed * 747796405u + idx * 2891336453u + 1u);
    float u2 = kk_hash_u01(seed * 1597334677u + idx * 2246822519u + 17u);
    return sqrt(-2.0f * log(u1)) * cos(6.28318530717958647692f * u2);
}

struct SourceParams {
    int T_f0;
    int N_wav; // T_f0 * 300
    uint seed;
    int use_ext_noise;
};

kernel void kk_m_source_gen_f32(
    device const float* f0 [[buffer(0)]],        // [T_f0]
    device const float* phase_low [[buffer(1)]], // [T_f0, 9]
    device const float* l_w [[buffer(2)]],       // [9]
    device const float* l_b [[buffer(3)]],       // [1]
    device const float* ext_noise [[buffer(4)]], // optional [N_wav, 9]
    device float* har_source [[buffer(5)]],      // [N_wav]
    constant SourceParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    int t = int(gid);
    if (t >= p.N_wav) return;

    float f0_val = f0[t / 300];
    float uv = (f0_val > 10.0f) ? 1.0f : 0.0f;
    float noise_amp = (uv > 0.5f) ? 0.003f : (0.1f / 3.0f);

    float src = clamp((float(t) + 0.5f) * (1.0f / 300.0f) - 0.5f, 0.0f, float(p.T_f0 - 1));
    int i0 = int(floor(src));
    int i1 = min(i0 + 1, p.T_f0 - 1);
    float w1 = src - float(i0);

    float acc = l_b[0];
    device const float* pl0 = phase_low + (size_t)i0 * 9;
    device const float* pl1 = phase_low + (size_t)i1 * 9;
    _Pragma("unroll")
    for (int h = 0; h < 9; ++h) {
        float cyc = mix(pl0[h], pl1[h], w1);
        float ph = (cyc - floor(cyc)) * 6.28318530717958647692f;
        float z = p.use_ext_noise
            ? ext_noise[(size_t)t * 9 + h]
            : kk_randn(p.seed, (uint)t * 9u + (uint)h);
        float sw = fma(sin(ph) * 0.1f, uv, noise_amp * z);
        acc = fma(sw, l_w[h], acc);
    }
    har_source[t] = tf_tanh(acc);
}

// =========================================================================
// 5. EXACT 20-PT TORCHSTFT (n_fft=20, hop=5, periodic Hann, reflect center)
//    Zero-trig-call LUT implementation (20-entry constant cos/sin/Hann tables!)
// =========================================================================
struct StftParams {
    int N_wav;
    int n_frames; // N_wav / 5 + 1
};

// Forward STFT: har_source[N_wav] -> har[n_frames, 22] (0..10 mag, 11..21 phase)
kernel void kk_stft20_forward_f32(
    device const float* x [[buffer(0)]],
    device float* har [[buffer(1)]],
    constant StftParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int f = int(gid);
    if (f >= p.n_frames) return;

    float s[20];
    int base = f * 5 - 10;
    if (base >= 0 && base + 20 <= p.N_wav) {
        _Pragma("unroll")
        for (int n = 0; n < 20; ++n) s[n] = x[base + n] * KK_HANN20[n];
    } else {
        for (int n = 0; n < 20; ++n) {
            int idx = base + n;
            if (idx < 0) idx = -idx;
            else if (idx >= p.N_wav) idx = 2 * p.N_wav - 2 - idx;
            s[n] = x[idx] * KK_HANN20[n];
        }
    }

    device float* out_f = har + (size_t)f * 22;
    // k = 0 (DC) and k = 10 (Nyquist) — exact im=0 to avoid +/-pi wrap-around!
    float re0 = 0.0f, re10 = 0.0f;
    _Pragma("unroll")
    for (int n = 0; n < 20; ++n) {
        re0 += s[n];
        re10 += (n & 1) ? -s[n] : s[n];
    }
    out_f[0]  = fabs(re0);
    out_f[11] = (re0 < 0.0f) ? 3.14159265358979323846f : 0.0f;
    out_f[10] = fabs(re10);
    out_f[21] = (re10 < 0.0f) ? 3.14159265358979323846f : 0.0f;

    // Exploit real-DFT symmetry: s[n] +/- s[20-n] halves multiply-adds with zero sin/cos calls!
    float ev[10], od[10];
    ev[0] = s[0];
    od[0] = 0.0f;
    _Pragma("unroll")
    for (int n = 1; n < 10; ++n) {
        ev[n] = s[n] + s[20 - n];
        od[n] = s[n] - s[20 - n];
    }
    float s10 = s[10];

    for (int k = 1; k < 10; ++k) {
        float re = ev[0] + ((k & 1) ? -s10 : s10);
        float im = 0.0f;
        int m = k;
        _Pragma("unroll")
        for (int n = 1; n < 10; ++n) {
            re = fma(ev[n], KK_COS20[m], re);
            im = fma(-od[n], KK_SIN20[m], im);
            m += k;
            if (m >= 20) m -= 20;
        }
        out_f[k] = sqrt(fma(re, re, im * im));
        out_f[11 + k] = (im == 0.0f && re < 0.0f) ? 3.14159265358979323846f : atan2(im, re);
    }
}

// tf_toom_input_f32 of snake(X * scale + bias), with zeros outside X. Grid: [C / 4, transformed rows]
kernel void kk_toom_input_adain_snake_f32(
    device const float4* X [[buffer(0)]],     // [T, C]
    device float4* V [[buffer(1)]],           // [7, plane, C]
    constant TfConvParams& p [[buffer(2)]],
    device const float4* scale [[buffer(3)]],
    device const float4* bias [[buffer(4)]],
    device const float4* alpha [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x), u = int(gid.y), C4 = p.C_in / 4, t = tf_toom_row(u, p.dilation) - p.pad;
    float4 a = alpha[c4], inverse = 1.0f / a, sc = scale[c4], bi = bias[c4], x[7];
    _Pragma("unroll")
    for (int i = 0; i < 7; ++i) {
        int row = t + i * p.dilation;
        float4 y = fma(X[clamp(row, 0, p.T - 1) * C4 + c4], sc, bi), s = sin(a * y);
        x[i] = select(float4(0.0f), fma(s * s, inverse, y), row >= 0 && row < p.T);
    }
    _Pragma("unroll")
    for (int f = 0; f < 7; ++f) {
        float4 v = 0.0f;
        _Pragma("unroll")
        for (int i = 0; i < 7; ++i) v = fma(x[i], TF_TOOM_IN[f][i], v);
        V[(f * p.plane + u) * C4 + c4] = v;
    }
}

// Inverse STFT Step A: post[n_frames, 22] -> windowed time frames[n_frames, 20]
// Uses fast::exp2 + constant 20-pt LUT (zero trig calls inside inner IDFT loop!)
kernel void kk_istft20_frames_f32(
    device const float* post [[buffer(0)]],
    device float* frames [[buffer(1)]],
    constant StftParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int f = int(gid);
    if (f >= p.n_frames) return;

    device const float* pf = post + (size_t)f * 22;
    float zr[11], zi[11];
    _Pragma("unroll")
    for (int k = 0; k < 11; ++k) {
        float mag = fast::exp2(clamp(pf[k], -80.0f, 30.0f) * KK_LOG2E);
        float ph = sin(pf[11 + k]);
        zr[k] = mag * cos(ph);
        zi[k] = mag * sin(ph);
    }

    device float* out_f = frames + (size_t)f * 20;
    // n = 0 and n = 10
    float v0 = zr[0] + zr[10];
    float v10 = zr[0] + zr[10];
    _Pragma("unroll")
    for (int k = 1; k < 10; ++k) {
        v0 += 2.0f * zr[k];
        v10 += ((k & 1) ? -2.0f : 2.0f) * zr[k];
    }
    out_f[0] = 0.0f; // KK_HANN20[0] == 0.0f identically!
    out_f[10] = v10 * 0.05f; // KK_HANN20[10] == 1.0f identically!

    // Exploit conjugate symmetry for pairs (n, 20 - n): halves inner-loop work!
    for (int n = 1; n < 10; ++n) {
        float even_part = zr[0] + ((n & 1) ? -zr[10] : zr[10]);
        float odd_part = 0.0f;
        int m = n;
        _Pragma("unroll")
        for (int k = 1; k < 10; ++k) {
            even_part = fma(2.0f * zr[k], KK_COS20[m], even_part);
            odd_part  = fma(2.0f * zi[k], KK_SIN20[m], odd_part);
            m += n;
            if (m >= 20) m -= 20;
        }
        float w = 0.05f * KK_HANN20[n];
        out_f[n]      = (even_part - odd_part) * w;
        out_f[20 - n] = (even_part + odd_part) * w;
    }
}

// Inverse STFT Step B: zero-atomic overlap-add + exact Hann^2 LUT envelope norm -> audio[N_wav]
kernel void kk_istft20_ola_f32(
    device const float* frames [[buffer(0)]],
    device float* audio [[buffer(1)]],
    constant StftParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int t = int(gid);
    if (t >= p.N_wav) return;

    int tp = t + 10;
    int num = tp - 19;
    int f_min = (num <= 0) ? 0 : ((num + 4) / 5);
    int f_max = min(p.n_frames - 1, tp / 5);

    float acc = 0.0f;
    float w_acc = 0.0f;
    for (int f = f_min; f <= f_max; ++f) {
        int n = tp - f * 5;
        acc += frames[(size_t)f * 20 + n];
        w_acc += KK_HANN20_SQ[n];
    }
    audio[t] = (w_acc > 1e-11f) ? (acc / w_acc) : 0.0f;
}

// Utility: vectorized float4 zero-fill & add-scaled FP32 buffers
kernel void kk_zero_f32(
    device float* dst [[buffer(0)]],
    constant int& N [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    int i4 = int(gid) * 4;
    if (i4 + 4 <= N) {
        *(device float4*)(dst + i4) = float4(0.0f);
    } else {
        for (int i = i4; i < N; ++i) dst[i] = 0.0f;
    }
}

kernel void kk_add_scaled_f32(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant int& N [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    int i4 = int(gid) * 4;
    if (i4 + 4 <= N) {
        *(device float4*)(dst + i4) = fma(*(device const float4*)(src + i4), float4(scale), *(device float4*)(dst + i4));
    } else {
        for (int i = i4; i < N; ++i) dst[i] = fma(src[i], scale, dst[i]);
    }
}
