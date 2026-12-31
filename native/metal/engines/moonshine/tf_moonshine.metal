// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Moonshine (UsefulSensors/moonshine-base & tiny) Metal kernel suite.
// Assumes tf_metal_common.metal is prepended (provides gemm_sg_f16, tf_tanh, tf_sigmoid, tf_silu).
// Features:
//   - Fast-math safe ms_erf / ms_gelu_exact / ms_silu via single-cycle fast::exp2
//   - Fused simdgroup_matrix FP16 GEMM + bias + exact GELU (eliminates intermediate FP32 round-trips)
//   - Compact zero-spill <16 KB simdgroup_matrix FlashAttention-2 (specialized DTILES=5/7/8 for tiny/base)
//   - BF12 2-plane (W_hi8 + W_lo4) + CSR escape list decoder GEMVs (-25% DRAM BW vs FP16)
//   - High-occupancy 8-row/TG decoder GEMVs + uint2 Q8 + fused LM-head per-TG argmax
//   - Separate threadgroup reduction arrays (zero WAR races) + 60 Hz interactive chunking support

constant float MS_LOG2E     = 1.4426950408889634f;
constant float MS_NEG_LARGE = -1e30f;

inline float ms_erf(float x) {
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float r = 1.0f - poly * fast::exp2(clamp(-ax * ax * MS_LOG2E, -115.0f, 0.0f));
    return (x >= 0.0f) ? r : -r;
}

inline float ms_gelu_exact(float x) {
    return 0.5f * x * (1.0f + ms_erf(x * 0.7071067811865475f));
}

inline float ms_silu(float x) {
    return x / (1.0f + fast::exp2(clamp(-x * MS_LOG2E, -115.0f, 115.0f)));
}

// =========================================================================
// 1. RAW WAVEFORM CONV FRONT-END (NO MEL STFT!)
// =========================================================================
struct Conv1Params {
    int N_samples, L1, D;
};

kernel void ms_conv1_tanh_f32(
    device const float* audio [[buffer(0)]],   // [N_samples]
    device const float* W [[buffer(1)]],       // [D, 128] (127th elem padded with 0.0f)
    device float* out [[buffer(2)]],           // [L1, D]
    constant Conv1Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int t1 = int(tgid.y);
    if (t1 >= p.L1) return;

    alignas(16) threadgroup float s_aud[128];
    int a_off = t1 * 64 + int(tid);
    s_aud[tid] = (tid < 127 && a_off < p.N_samples) ? audio[a_off] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int c = int(tgid.x) * 128 + int(tid);
    if (c >= p.D) return;

    device const float4* w4 = (device const float4*)(W + (size_t)c * 128);
    threadgroup const float4* a4 = (threadgroup const float4*)s_aud;
    float acc = 0.0f;
    _Pragma("unroll")
    for (int k = 0; k < 32; ++k) {
        acc += dot(a4[k], w4[k]);
    }
    out[(size_t)t1 * p.D + c] = tf_tanh(acc);
}

struct Gn1Params {
    int N, L1, D, n_blocks;
    float eps;
    int behind;  // more values that count, all of them 0: the frames of the silence that fills up a shorter clip
};

kernel void ms_gn1_partial_f32(
    device const float* X [[buffer(0)]],
    device float* part_d [[buffer(1)]],
    device float* part_d2 [[buffer(2)]],
    constant Gn1Params& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int b = int(tgid);
    int chunk = (p.N + p.n_blocks - 1) / p.n_blocks;
    int start = b * chunk;
    int end = min(p.N, start + chunk);
    float ref = X[0];

    float sd = 0.0f, sd2 = 0.0f;
    for (int i = start + int(tid); i < end; i += int(tpg)) {
        float d = X[i] - ref;
        sd += d;
        sd2 = fma(d, d, sd2);
    }
    threadgroup float s_d[32], s_d2[32];
    sd = simd_sum(sd);
    sd2 = simd_sum(sd2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_d[sg] = sd; s_d2[sg] = sd2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint nsg = tpg >> 5;
        float td = 0.0f, td2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { td += s_d[j]; td2 += s_d2[j]; }
        part_d[b] = td;
        part_d2[b] = td2;
    }
}

kernel void ms_gn1_finalize_f32(
    device const float* X [[buffer(0)]],
    device const float* part_d [[buffer(1)]],
    device const float* part_d2 [[buffer(2)]],
    device float* stats [[buffer(3)]],
    constant Gn1Params& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    float sd = 0.0f, sd2 = 0.0f;
    for (int b = int(tid); b < p.n_blocks; b += int(tpg)) {
        sd += part_d[b];
        sd2 += part_d2[b];
    }
    threadgroup float s_d[32], s_d2[32];
    sd = simd_sum(sd);
    sd2 = simd_sum(sd2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_d[sg] = sd; s_d2[sg] = sd2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint nsg = tpg >> 5;
        float td = 0.0f, td2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { td += s_d[j]; td2 += s_d2[j]; }
        td -= float(p.behind) * X[0];
        td2 += float(p.behind) * X[0] * X[0];
        float invN = 1.0f / float(p.N + p.behind);
        float mean_d = td * invN;
        float var = max(td2 * invN - mean_d * mean_d, 0.0f);
        stats[0] = X[0] + mean_d;
        stats[1] = rsqrt(var + p.eps);
    }
}

kernel void ms_gn1_apply_f32_to_f16(
    device const float* X [[buffer(0)]],
    device const float* stats [[buffer(1)]],
    device const float* gamma [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device half* out_f16 [[buffer(4)]],
    constant Gn1Params& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), t = int(gid.y);
    if (c >= p.D || t >= p.L1) return;
    float mean = stats[0], inv = stats[1];
    size_t idx = (size_t)t * p.D + c;
    out_f16[idx] = half((X[idx] - mean) * inv * gamma[c] + beta[c]);
}

struct Im2ColParams {
    int L_out, C, K, stride;
};

kernel void ms_im2col_strided_f16(
    device const half* X [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant Im2ColParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = int(gid.x);
    int to = int(gid.y);
    int KC = p.K * p.C;
    if (col >= KC || to >= p.L_out) return;
    int ki = col / p.C;
    int c = col - ki * p.C;
    int ti = to * p.stride + ki;
    out[(size_t)to * KC + col] = X[(size_t)ti * p.C + c];
}

// Fused simdgroup_matrix FP16 GEMM + bias + exact GELU -> FP16 (out_f16=1) or FP32 (out_f16=0)!
// Eliminates intermediate FP32 buffers & separate ms_gelu_act dispatches for conv2, conv3, and fc1!
struct MsGemmGeluParams {
    int M, N, K, out_f16;
};

template <int BM, int BN, int BK, int SG_M, int SG_N>
kernel void ms_gemm_sg_f16_gelu(
    device const half* X     [[buffer(0)]],
    device const half* W     [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device void* out         [[buffer(3)]],
    constant MsGemmGeluParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]])
{
    constexpr int TPG = SG_M * SG_N * 32;
    constexpr int TM = (BM / SG_M) / 8;
    constexpr int TN = (BN / SG_N) / 8;
    constexpr int STRIDE = BK + 8;

    threadgroup half sA[BM * STRIDE];
    threadgroup half sB[BN * STRIDE];

    int m0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    if (m0 >= p.M || n0 >= p.N) return;

    int sg_m = int(sgid) / SG_N;
    int sg_n = int(sgid) % SG_N;
    uint lane = tid & 31;
    int K = p.K;

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll")
    for (int im = 0; im < TM; ++im)
        _Pragma("unroll")
        for (int in = 0; in < TN; ++in)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    constexpr int A_VECS = BM * (BK / 4);
    constexpr int B_VECS = BN * (BK / 4);

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int idx = int(tid); idx < A_VECS; idx += TPG) {
            int r = idx >> 3;
            int c4 = (idx & 7) << 2;
            int gm = m0 + r;
            *(threadgroup half4*)(sA + r * STRIDE + c4) =
                (gm < p.M && k0 + c4 < K) ? *(device const half4*)(X + (size_t)gm * K + k0 + c4) : half4(0.0h);
        }
        for (int idx = int(tid); idx < B_VECS; idx += TPG) {
            int r = idx >> 3;
            int c4 = (idx & 7) << 2;
            int gn = n0 + r;
            *(threadgroup half4*)(sB + r * STRIDE + c4) =
                (gn < p.N && k0 + c4 < K) ? *(device const half4*)(W + (size_t)gn * K + k0 + c4) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a[TM], b[TN];
            _Pragma("unroll")
            for (int im = 0; im < TM; ++im)
                simdgroup_load(a[im], sA + ((sg_m * TM + im) * 8) * STRIDE + kk, STRIDE);
            _Pragma("unroll")
            for (int in = 0; in < TN; ++in)
                simdgroup_load(b[in], sB + ((sg_n * TN + in) * 8) * STRIDE + kk, STRIDE, 0, true);
            _Pragma("unroll")
            for (int im = 0; im < TM; ++im)
                _Pragma("unroll")
                for (int in = 0; in < TN; ++in)
                    simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[SG_M * SG_N * 64];
    threadgroup float* myOut = sOut + sgid * 64;
    for (int im = 0; im < TM; ++im) {
        int rm = m0 + (sg_m * TM + im) * 8;
        for (int in = 0; in < TN; ++in) {
            int cn = n0 + (sg_n * TN + in) * 8;
            // Fenced on both sides, so no SIMD group skips a tile. See gemm_sg_core.
            simdgroup_store(acc[im][in], myOut, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = 0; e < 2; ++e) {
                int p64 = int(lane) * 2 + e;
                int gm = rm + (p64 >> 3);
                int gn = cn + (p64 & 7);
                if (gm < p.M && gn < p.N) {
                    float y = ms_gelu_exact(myOut[p64] + bias[gn]);
                    if (p.out_f16) ((device half*)out)[(size_t)gm * p.N + gn] = half(y);
                    else           ((device float*)out)[(size_t)gm * p.N + gn] = y;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("ms_gemm_sg_f16_gelu_32x32")]] kernel void ms_gemm_sg_f16_gelu<32, 32, 32, 2, 2>(device const half*, device const half*, device const float*, device void*, constant MsGemmGeluParams&, uint2, uint, uint);
template [[host_name("ms_gemm_sg_f16_gelu_32x64")]] kernel void ms_gemm_sg_f16_gelu<32, 64, 32, 2, 2>(device const half*, device const half*, device const float*, device void*, constant MsGemmGeluParams&, uint2, uint, uint);
template [[host_name("ms_gemm_sg_f16_gelu_64x64")]] kernel void ms_gemm_sg_f16_gelu<64, 64, 32, 2, 2>(device const half*, device const half*, device const float*, device void*, constant MsGemmGeluParams&, uint2, uint, uint);

// =========================================================================
// 2. BIAS-FREE LAYERNORM (nn.LayerNorm(D, bias=False, eps=1e-5))
// =========================================================================
struct LnNoBiasParams {
    int T, D, write_f32;
    float eps;
};

kernel void ms_layernorm_nobias(
    device const float* X [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device half* out_f16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant LnNoBiasParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.T) return;
    device const float* xr = X + (size_t)row * p.D;
    device half* hr = out_f16 + (size_t)row * p.D;
    device float* fr = out_f32 + (size_t)row * p.D;

    float sum = 0.0f, sum2 = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = xr[i];
        sum += v;
        sum2 = fma(v, v, sum2);
    }
    threadgroup float s_sum[32], s_sum2[32];
    sum = simd_sum(sum);
    sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float s_mi[2];
    if (tid == 0) {
        uint nsg = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / float(p.D);
        float var = max(ts2 / float(p.D) - mean * mean, 0.0f);
        s_mi[0] = mean;
        s_mi[1] = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = s_mi[0], inv = s_mi[1];
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = (xr[i] - mean) * inv * w[i];
        hr[i] = half(v);
        if (p.write_f32) fr[i] = v;
    }
}

// =========================================================================
// 3. ENCODER INTERLEAVED PARTIAL RoPE + COMPACT ZERO-SPILL FLASHATTENTION-2
//    Stores Q, K, V as [H, T, 64] half (zero-padded hd..63 -> 128-byte cachelines!)
//    and computes attention via simdgroup_matrix FA-2 (<16 KB SRAM -> 2x occupancy)!
// =========================================================================
struct EncAttnParams {
    int T, D, n_heads, head_dim, rotary_dim;
    float inv_sqrt_hd;
};

// Grid: (n_heads, T, 1), TG: (64, 1, 1)
kernel void ms_enc_qkv_rope_split(
    device const half* qkv [[buffer(0)]],
    device const float* inv_freq [[buffer(1)]],
    device half* Q [[buffer(2)]],              // [H, T, 64]
    device half* K [[buffer(3)]],              // [H, T, 64]
    device half* V [[buffer(4)]],              // [H, T, 64]
    constant EncAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int h = int(tgid.x);
    int t = int(tgid.y);
    int d = int(tid);
    if (h >= p.n_heads || t >= p.T) return;

    size_t dst_idx = ((size_t)h * p.T + t) * 64 + d;
    if (d >= p.head_dim) {
        Q[dst_idx] = 0.0h;
        K[dst_idx] = 0.0h;
        V[dst_idx] = 0.0h;
        return;
    }

    int D = p.D;
    int hd = p.head_dim;
    int h_off = h * hd;
    device const half* row = qkv + (size_t)t * (3 * D);

    float qv = float(row[h_off + d]);
    float kv = float(row[D + h_off + d]);
    float vv = float(row[2 * D + h_off + d]);

    if (d < p.rotary_dim) {
        int pair = d >> 1;
        int d_even = pair << 1;
        float theta = float(t) * inv_freq[pair];
        float c = cos(theta), s = sin(theta);
        float q0 = float(row[h_off + d_even]),     q1 = float(row[h_off + d_even + 1]);
        float k0 = float(row[D + h_off + d_even]), k1 = float(row[D + h_off + d_even + 1]);
        if ((d & 1) == 0) {
            qv = q0 * c - q1 * s;
            kv = k0 * c - k1 * s;
        } else {
            qv = q1 * c + q0 * s;
            kv = k1 * c + k0 * s;
        }
    }

    // Pre-scale Q by inv_sqrt_hd * LOG2E -> single-cycle fast::exp2 inside FA-2!
    Q[dst_idx] = half(qv * p.inv_sqrt_hd * MS_LOG2E);
    K[dst_idx] = half(kv);
    V[dst_idx] = half(vv);
}

// Compact Zero-Spill simdgroup_matrix FlashAttention-2 (BQ=32, BK=32, Dh<=64, 14,336 B < 16 KB -> 2x occupancy!):
//   - Specialized DTILES: 5 for tiny (head_dim=36<=40), 7 for base (head_dim=52<=56), 8 for generic (<=64)!
//   - Separate sK/sV (ONLY 2 threadgroup barriers/tile)
//   - In-place myP overlay on myS + conditional diagonal O rescale (ZERO O_acc SRAM spill!)
//   - Single-cycle fast::exp2() (Q already pre-scaled by inv_sqrt_hd * LOG2E!)
template <int DTILES>
kernel void ms_enc_flash_attn(
    device const half* Q [[buffer(0)]],        // [H, T, 64]
    device const half* K [[buffer(1)]],        // [H, T, 64]
    device const half* V [[buffer(2)]],        // [H, T, 64]
    device half* Out [[buffer(3)]],            // [T, D]
    constant EncAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = q_blk [0..ceil(T/32)), y = h [0..H)
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    int q0 = int(tgid.x) * 32;
    int h  = int(tgid.y);
    int T  = p.T;
    if (q0 >= T || h >= p.n_heads) return;

    device const half* Qh = Q + (size_t)h * T * 64;
    device const half* Kh = K + (size_t)h * T * 64;
    device const half* Vh = V + (size_t)h * T * 64;

    constexpr int STRIDE_D = 72; // 64 + 8 padding (avoid bank conflicts)
    // Total SRAM = 4608 + 4608 + 4096 + 1024 = 14,336 B (< 16 KB -> 2x occupancy!)
    threadgroup half  sK[32 * STRIDE_D];
    threadgroup half  sV[32 * STRIDE_D];
    threadgroup float sS[4 * 8 * 32];
    threadgroup float sDiag[4 * 64];

    sDiag[tid]       = 0.0f;
    sDiag[tid + 128] = 0.0f;

    int my_c4 = (int(tid) & 15) << 2; // 0..60
    int my_r0 = int(tid) >> 4;        // 0..7

    // 1. Load pre-scaled Q[q0..q0+31, 0..63] into sK -> q_reg[DTILES]
    _Pragma("unroll")
    for (int step = 0; step < 4; ++step) {
        int r = my_r0 + step * 8;
        int gq = q0 + r;
        *(threadgroup half4*)(sK + r * STRIDE_D + my_c4) =
            (gq < T) ? *(device const half4*)(Qh + (size_t)gq * 64 + my_c4) : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_reg[DTILES];
    int sg_q_off = int(sgid) * 8;
    _Pragma("unroll")
    for (int d = 0; d < DTILES; ++d) {
        simdgroup_load(q_reg[d], sK + sg_q_off * STRIDE_D + d * 8, STRIDE_D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* myS    = sS + sgid * 256;
    threadgroup half*  myP    = (threadgroup half*)myS;
    threadgroup float* myDiag = sDiag + sgid * 64;

    simdgroup_float8x8 O_acc[DTILES];
    _Pragma("unroll")
    for (int d = 0; d < DTILES; ++d)
        O_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float m_i[8], l_i[8];
    _Pragma("unroll")
    for (int r = 0; r < 8; ++r) { m_i[r] = MS_NEG_LARGE; l_i[r] = 0.0f; }

    // 2. Compact single-loop FlashAttention-2 (mask-free full tiles + conditional diagonal rescale)
    for (int k0 = 0; k0 < T; k0 += 32) {
        bool full_tile = (k0 + 32 <= T);
        if (full_tile) {
            _Pragma("unroll")
            for (int step = 0; step < 4; ++step) {
                int r = my_r0 + step * 8;
                size_t off = (size_t)(k0 + r) * 64 + my_c4;
                *(threadgroup half4*)(sK + r * STRIDE_D + my_c4) = *(device const half4*)(Kh + off);
                *(threadgroup half4*)(sV + r * STRIDE_D + my_c4) = *(device const half4*)(Vh + off);
            }
        } else {
            _Pragma("unroll")
            for (int step = 0; step < 4; ++step) {
                int r = my_r0 + step * 8;
                int gk = k0 + r;
                bool ok = (gk < T);
                size_t off = (size_t)gk * 64 + my_c4;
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
        for (int d = 1; d < DTILES; ++d) {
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
            float val = valid_k ? myS[r * 32 + int(lane)] : MS_NEG_LARGE;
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
            for (int d = 0; d < DTILES; ++d)
                simdgroup_multiply(O_acc[d], diag_mat, O_acc[d]);
        }

        simdgroup_half8x8 p_reg[4];
        _Pragma("unroll")
        for (int kk = 0; kk < 4; ++kk)
            simdgroup_load(p_reg[kk], myP + kk * 8, 32);
        _Pragma("unroll")
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 vm[DTILES];
            _Pragma("unroll")
            for (int d = 0; d < DTILES; ++d)
                simdgroup_load(vm[d], sV + (kk * 8) * STRIDE_D + d * 8, STRIDE_D);
            _Pragma("unroll")
            for (int d = 0; d < DTILES; ++d)
                simdgroup_multiply_accumulate(O_acc[d], p_reg[kk], vm[d], O_acc[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Finalize via inv_diag and write flat Out[T, D] (clamped to head_dim!)
    if (lane == 0) {
        _Pragma("unroll")
        for (int r = 0; r < 8; ++r) myDiag[r * 9] = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv_diag;
    simdgroup_load(inv_diag, myDiag, 8);
    _Pragma("unroll")
    for (int d = 0; d < DTILES; ++d)
        simdgroup_multiply(O_acc[d], inv_diag, O_acc[d]);

    int hd_val = p.head_dim;
    for (int hd_blk = 0; hd_blk < 2; ++hd_blk) {
        int base_tile = hd_blk * 4;
        int n_tiles = min(4, DTILES - base_tile);
        if (n_tiles <= 0) break;
        _Pragma("unroll")
        for (int j = 0; j < 4; ++j) {
            if (j < n_tiles) simdgroup_store(O_acc[base_tile + j], myS + j * 8, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int col = hd_blk * 32 + int(lane);
        if (col < hd_val) {
            int out_c = h * hd_val + col;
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

template [[host_name("ms_enc_flash_attn_d40")]] kernel void ms_enc_flash_attn<5>(device const half*, device const half*, device const half*, device half*, constant EncAttnParams&, uint2, uint, uint, uint);
template [[host_name("ms_enc_flash_attn_d56")]] kernel void ms_enc_flash_attn<7>(device const half*, device const half*, device const half*, device half*, constant EncAttnParams&, uint2, uint, uint, uint);
template [[host_name("ms_enc_flash_attn_d64")]] kernel void ms_enc_flash_attn<8>(device const half*, device const half*, device const half*, device half*, constant EncAttnParams&, uint2, uint, uint, uint);

// Scatter projected cross_kv[T_enc, 2*D] (fp16) -> K_cross[H, T_enc, 64] half, V_cross[H, T_enc, 64] half!
// Grid: (n_heads, T_enc, 1), TG: (64, 1, 1)
kernel void ms_scatter_cross_kv(
    device const half* kv [[buffer(0)]], // [T_enc, 2*D]
    device half* Kc [[buffer(1)]],       // [H, T_enc, 64]
    device half* Vc [[buffer(2)]],       // [H, T_enc, 64]
    constant EncAttnParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int h = int(tgid.x), t = int(tgid.y), d = int(tid);
    if (h >= p.n_heads || t >= p.T) return;
    size_t dst = ((size_t)h * p.T + t) * 64 + d;
    if (d >= p.head_dim) {
        Kc[dst] = 0.0h;
        Vc[dst] = 0.0h;
        return;
    }
    int c = h * p.head_dim + d;
    device const half* row = kv + (size_t)t * (2 * p.D);
    Kc[dst] = row[c];
    Vc[dst] = row[p.D + c];
}

// =========================================================================
// 4. ZERO-SYNC GPU AUTOREGRESSIVE DECODER KERNELS (BF12 + HIGH-OCCUPANCY + FUSED ARGMAX)
// =========================================================================
struct MsDecState {
    int pos;
    int cur_token;
    int max_tokens;
    int eos_id;
    int T_enc;
    int D, I, n_heads, head_dim, rotary_dim, vocab_size;
    int quant_mode; // 0=fp16/bf12, 1=q8_g32, 2=fp32
    int done;
    int n_out;
    int max_cache_len;
    float inv_sqrt_hd;
    int write_logits; // 1 on probe step0, 0 normally (skips 128 KB Shared DRAM write!)
    int pad0;
};

kernel void ms_dec_embed(
    device const MsDecState* st [[buffer(0)]],
    device const float* emb [[buffer(1)]],
    device float* x [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (st->done || int(gid) >= st->D) return;
    x[gid] = emb[(size_t)st->cur_token * st->D + gid];
}

// In-SRAM helper: normalize xs[0..K-1] in-place with bias-free LayerNorm (w[K], eps=1e-5)
inline void sram_layernorm_nobias(
    threadgroup float* xs,
    threadgroup float* s_sum,
    threadgroup float* s_sum2,
    threadgroup float* s_mi,
    device const float* w,
    int K, uint tid, uint tpg)
{
    float sum = 0.0f, sum2 = 0.0f;
    for (int k = int(tid); k < K; k += int(tpg)) {
        float v = xs[k];
        sum += v;
        sum2 = fma(v, v, sum2);
    }
    sum = simd_sum(sum);
    sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint nsg = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / float(K);
        float var = max(ts2 / float(K) - mean * mean, 0.0f);
        s_mi[0] = mean;
        s_mi[1] = rsqrt(var + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = s_mi[0], inv = s_mi[1];
    for (int k = int(tid); k < K; k += int(tpg)) {
        xs[k] = (xs[k] - mean) * inv * w[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// BF12 packer & unpacker (matches tfmetal::pack_bf12_pool ABI)
struct MsBf12PackParams {
    int N, K, esc_cap, pad0;
};

struct MsBf12RawEsc {
    int row;
    ushort col;
    ushort val_bits;
};

kernel void ms_pack_bf12(
    device const ushort* src      [[buffer(0)]],
    device uchar*        W_hi8    [[buffer(1)]],
    device uchar*        W_lo4    [[buffer(2)]],
    device atomic_uint*  esc_cnt  [[buffer(3)]],
    device MsBf12RawEsc* esc_raw  [[buffer(4)]],
    constant MsBf12PackParams& p  [[buffer(5)]],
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
        if (exp >= 16u || hre >= 16u) {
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
        if (exp >= 16u || hre >= 16u) {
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

inline float4 ms_unpack_bf12_x4(uchar4 hi, ushort lo16) {
    ushort4 h    = ushort4(hi);
    ushort4 nib  = ushort4(lo16 & 0xFu, (lo16 >> 4) & 0xFu, (lo16 >> 8) & 0xFu, (lo16 >> 12) & 0xFu);
    ushort4 bits = ((h & 0x80u) << 8) | ((h & 0x7Fu) << 7) | (nib << 3);
    return float4(as_type<half4>(bits));
}

// 4c. High-occupancy 4-rows/SG x 4-SGs (128t = 16 rows/TG) GEMV for FP16/Q8/FP32!
//     Template MAX_K: 512 (2 KB TG mem -> high occupancy) for K<=512, 2048 for fc2!
//     flags: bit0=has_bias, bit1=residual_add, bit2=apply_ln_on_x
struct DecGemvParams {
    int N, K, flags, n_esc;
};

template<int MAX_K>
kernel void ms_dec_gemv_4r_t(
    device const MsDecState* st [[buffer(0)]],
    device const float* x_in [[buffer(1)]],
    device const void* W [[buffer(2)]],
    device const half* Ws [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device const float* ln_w [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant DecGemvParams& p [[buffer(7)]],
    uint2 tg2 [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    const uint row = tg2.y;
    const uint tgid = tg2.x;
    x_in += (size_t)row * p.K;
    out += (size_t)row * p.N;

    int K = p.K;
    alignas(16) threadgroup float xs[MAX_K];
    threadgroup float s_sum[4], s_sum2[4], s_mi[2];
    for (int k = int(tid); k < K; k += 128) xs[k] = x_in[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.flags & 4) {
        sram_layernorm_nobias(xs, s_sum, s_sum2, s_mi, ln_w, K, tid, 128);
    }

    int r0 = int(tgid) * 16 + int(sgid) * 4;
    if (r0 >= p.N) return;

    bool v1 = (r0 + 1 < p.N), v2 = (r0 + 2 < p.N), v3 = (r0 + 3 < p.N);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int qm = st->quant_mode;
    int k_end256 = K & ~255;

    if (qm == 0) {
        device const half* Wh = (device const half*)W;
        device const half* w0 = Wh + (size_t)r0 * K;
        device const half* w1 = v1 ? (w0 + K)     : w0;
        device const half* w2 = v2 ? (w0 + 2 * K) : w0;
        device const half* w3 = v3 ? (w0 + 3 * K) : w0;
        for (int k = int(lane) * 8; k < k_end256; k += 256) {
            float4 xlo = *(threadgroup const float4*)(xs + k);
            float4 xhi = *(threadgroup const float4*)(xs + k + 4);
            uint4 u0 = *(device const uint4*)(w0 + k);
            a0 += dot(float4(as_type<half4>(u0.xy)), xlo) + dot(float4(as_type<half4>(u0.zw)), xhi);
            if (v1) { uint4 u1 = *(device const uint4*)(w1 + k); a1 += dot(float4(as_type<half4>(u1.xy)), xlo) + dot(float4(as_type<half4>(u1.zw)), xhi); }
            if (v2) { uint4 u2 = *(device const uint4*)(w2 + k); a2 += dot(float4(as_type<half4>(u2.xy)), xlo) + dot(float4(as_type<half4>(u2.zw)), xhi); }
            if (v3) { uint4 u3 = *(device const uint4*)(w3 + k); a3 += dot(float4(as_type<half4>(u3.xy)), xlo) + dot(float4(as_type<half4>(u3.zw)), xhi); }
        }
        for (int k = k_end256 + int(lane) * 4; k < K; k += 128) {
            float4 xv = *(threadgroup const float4*)(xs + k);
            a0 += dot(float4(*(device const half4*)(w0 + k)), xv);
            if (v1) a1 += dot(float4(*(device const half4*)(w1 + k)), xv);
            if (v2) a2 += dot(float4(*(device const half4*)(w2 + k)), xv);
            if (v3) a3 += dot(float4(*(device const half4*)(w3 + k)), xv);
        }
    } else if (qm == 1) {
        device const char* Wq = (device const char*)W;
        int nGroups = K >> 5;
        device const char* w0 = Wq + (size_t)r0 * K;
        device const half* s0 = Ws + (size_t)r0 * nGroups;
        device const char* w1 = v1 ? (w0 + K)     : w0;
        device const half* s1 = v1 ? (s0 + nGroups) : s0;
        device const char* w2 = v2 ? (w0 + 2 * K) : w0;
        device const half* s2 = v2 ? (s0 + 2 * nGroups) : s0;
        device const char* w3 = v3 ? (w0 + 3 * K) : w0;
        device const half* s3 = v3 ? (s0 + 3 * nGroups) : s0;
        for (int k = int(lane) * 8; k < k_end256; k += 256) {
            int g = k >> 5;
            float4 xlo = *(threadgroup const float4*)(xs + k);
            float4 xhi = *(threadgroup const float4*)(xs + k + 4);
            uint2 u0 = *(device const uint2*)(w0 + k);
            a0 += float(s0[g]) * (dot(float4(as_type<char4>(u0.x)), xlo) + dot(float4(as_type<char4>(u0.y)), xhi));
            if (v1) { uint2 u1 = *(device const uint2*)(w1 + k); a1 += float(s1[g]) * (dot(float4(as_type<char4>(u1.x)), xlo) + dot(float4(as_type<char4>(u1.y)), xhi)); }
            if (v2) { uint2 u2 = *(device const uint2*)(w2 + k); a2 += float(s2[g]) * (dot(float4(as_type<char4>(u2.x)), xlo) + dot(float4(as_type<char4>(u2.y)), xhi)); }
            if (v3) { uint2 u3 = *(device const uint2*)(w3 + k); a3 += float(s3[g]) * (dot(float4(as_type<char4>(u3.x)), xlo) + dot(float4(as_type<char4>(u3.y)), xhi)); }
        }
        for (int k = k_end256 + int(lane) * 4; k < K; k += 128) {
            int g = k >> 5;
            float4 xv = *(threadgroup const float4*)(xs + k);
            a0 += float(s0[g]) * dot(float4(*(device const char4*)(w0 + k)), xv);
            if (v1) a1 += float(s1[g]) * dot(float4(*(device const char4*)(w1 + k)), xv);
            if (v2) a2 += float(s2[g]) * dot(float4(*(device const char4*)(w2 + k)), xv);
            if (v3) a3 += float(s3[g]) * dot(float4(*(device const char4*)(w3 + k)), xv);
        }
    } else {
        device const float* Wf = (device const float*)W;
        for (int k = int(lane) * 4; k < K; k += 128) {
            float4 xv = *(threadgroup const float4*)(xs + k);
            a0 += dot(*(device const float4*)(Wf + (size_t)(r0 + 0) * K + k), xv);
            if (v1) a1 += dot(*(device const float4*)(Wf + (size_t)(r0 + 1) * K + k), xv);
            if (v2) a2 += dot(*(device const float4*)(Wf + (size_t)(r0 + 2) * K + k), xv);
            if (v3) a3 += dot(*(device const float4*)(Wf + (size_t)(r0 + 3) * K + k), xv);
        }
    }

    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (v2) a2 = simd_sum(a2);
    if (v3) a3 = simd_sum(a3);

    if (lane == 0) {
        if (p.flags & 1) {
            a0 += bias[r0 + 0];
            if (v1) a1 += bias[r0 + 1];
            if (v2) a2 += bias[r0 + 2];
            if (v3) a3 += bias[r0 + 3];
        }
        if (p.flags & 2) {
            out[r0 + 0] += a0;
            if (v1) out[r0 + 1] += a1;
            if (v2) out[r0 + 2] += a2;
            if (v3) out[r0 + 3] += a3;
        } else {
            out[r0 + 0] = a0;
            if (v1) out[r0 + 1] = a1;
            if (v2) out[r0 + 2] = a2;
            if (v3) out[r0 + 3] = a3;
        }
    }
}

template [[host_name("ms_dec_gemv_4r_d")]] kernel void ms_dec_gemv_4r_t<512>(
    device const MsDecState*, device const float*, device const void*, device const half*,
    device const float*, device const float*, device float*, constant DecGemvParams&,
    uint2, uint, uint, uint);
template [[host_name("ms_dec_gemv_4r_i")]] kernel void ms_dec_gemv_4r_t<2048>(
    device const MsDecState*, device const float*, device const void*, device const half*,
    device const float*, device const float*, device float*, constant DecGemvParams&,
    uint2, uint, uint, uint);

// 4c-bf12. High-occupancy BF12 GEMV (2 rows/SG x 4 SGs = 8 rows/TG, 128t) with optional fused LN + CSR escapes!
//          2 rows/SG halves per-SG weight stream & register pressure for 2-plane BF12 + gives 2x more TGs on D=288..416!
template<int MAX_K>
kernel void ms_dec_gemv_2r_bf12_t(
    device const MsDecState* st [[buffer(0)]],
    device const float* x_in [[buffer(1)]],
    device const uchar* W_hi8 [[buffer(2)]],
    device const uchar* W_lo4 [[buffer(3)]],
    device const int* esc_ptr [[buffer(4)]],
    device const ushort* esc_col [[buffer(5)]],
    device const half* esc_val [[buffer(6)]],
    device const float* bias [[buffer(7)]],
    device const float* ln_w [[buffer(8)]],
    device float* out [[buffer(9)]],
    constant DecGemvParams& p [[buffer(10)]],
    uint2 tg2 [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    const uint row = tg2.y;
    const uint tgid = tg2.x;
    x_in += (size_t)row * p.K;
    out += (size_t)row * p.N;

    int K = p.K;
    int K2 = K >> 1;
    alignas(16) threadgroup float xs[MAX_K];
    threadgroup float s_sum[4], s_sum2[4], s_mi[2];
    for (int k = int(tid); k < K; k += 128) xs[k] = x_in[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.flags & 4) {
        sram_layernorm_nobias(xs, s_sum, s_sum2, s_mi, ln_w, K, tid, 128);
    }

    int r0 = int(tgid) * 8 + int(sgid) * 2;
    if (r0 >= p.N) return;
    bool v1 = (r0 + 1 < p.N);

    device const uchar* wh0 = W_hi8 + (size_t)r0 * K;
    device const uchar* wl0 = W_lo4 + (size_t)r0 * K2;
    device const uchar* wh1 = v1 ? (wh0 + K)  : wh0;
    device const uchar* wl1 = v1 ? (wl0 + K2) : wl0;

    int k_end512 = K & ~511;
    int k_end256 = K & ~255;
    float a0 = 0.0f, a1 = 0.0f;

    for (int gk = int(lane) * 16; gk < k_end512; gk += 512) {
        threadgroup const float* xp = xs + gk;
        float4 xq0 = *(threadgroup const float4*)(xp);
        float4 xq1 = *(threadgroup const float4*)(xp + 4);
        float4 xq2 = *(threadgroup const float4*)(xp + 8);
        float4 xq3 = *(threadgroup const float4*)(xp + 12);
        int gk2 = gk >> 1;
        uint4 h0 = *(device const uint4*)(wh0 + gk); uint2 l0 = *(device const uint2*)(wl0 + gk2);
        a0 += dot(ms_unpack_bf12_x4(as_type<uchar4>(h0.x), ushort(l0.x & 0xFFFFu)), xq0)
            + dot(ms_unpack_bf12_x4(as_type<uchar4>(h0.y), ushort(l0.x >> 16)),     xq1)
            + dot(ms_unpack_bf12_x4(as_type<uchar4>(h0.z), ushort(l0.y & 0xFFFFu)), xq2)
            + dot(ms_unpack_bf12_x4(as_type<uchar4>(h0.w), ushort(l0.y >> 16)),     xq3);
        if (v1) {
            uint4 h1 = *(device const uint4*)(wh1 + gk); uint2 l1 = *(device const uint2*)(wl1 + gk2);
            a1 += dot(ms_unpack_bf12_x4(as_type<uchar4>(h1.x), ushort(l1.x & 0xFFFFu)), xq0)
                + dot(ms_unpack_bf12_x4(as_type<uchar4>(h1.y), ushort(l1.x >> 16)),     xq1)
                + dot(ms_unpack_bf12_x4(as_type<uchar4>(h1.z), ushort(l1.y & 0xFFFFu)), xq2)
                + dot(ms_unpack_bf12_x4(as_type<uchar4>(h1.w), ushort(l1.y >> 16)),     xq3);
        }
    }
    for (int gk = k_end512 + int(lane) * 8; gk < k_end256; gk += 256) {
        float4 xlo = *(threadgroup const float4*)(xs + gk);
        float4 xhi = *(threadgroup const float4*)(xs + gk + 4);
        int gk2 = gk >> 1;
        uint2 h0 = *(device const uint2*)(wh0 + gk); uint l0 = *(device const uint*)(wl0 + gk2);
        a0 += dot(ms_unpack_bf12_x4(as_type<uchar4>(h0.x), ushort(l0 & 0xFFFFu)), xlo)
            + dot(ms_unpack_bf12_x4(as_type<uchar4>(h0.y), ushort(l0 >> 16)),     xhi);
        if (v1) {
            uint2 h1 = *(device const uint2*)(wh1 + gk); uint l1 = *(device const uint*)(wl1 + gk2);
            a1 += dot(ms_unpack_bf12_x4(as_type<uchar4>(h1.x), ushort(l1 & 0xFFFFu)), xlo)
                + dot(ms_unpack_bf12_x4(as_type<uchar4>(h1.y), ushort(l1 >> 16)),     xhi);
        }
    }
    for (int gk = k_end256 + int(lane) * 4; gk < K; gk += 128) {
        float4 xv = *(threadgroup const float4*)(xs + gk);
        int gk2 = gk >> 1;
        a0 += dot(ms_unpack_bf12_x4(*(device const uchar4*)(wh0 + gk), *(device const ushort*)(wl0 + gk2)), xv);
        if (v1) a1 += dot(ms_unpack_bf12_x4(*(device const uchar4*)(wh1 + gk), *(device const ushort*)(wl1 + gk2)), xv);
    }

    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0) {
        if (p.n_esc != 0) {
            for (int e = esc_ptr[r0 + 0], ee = esc_ptr[r0 + 1]; e < ee; ++e) a0 += float(esc_val[e]) * xs[esc_col[e]];
            if (v1) for (int e = esc_ptr[r0 + 1], ee = esc_ptr[r0 + 2]; e < ee; ++e) a1 += float(esc_val[e]) * xs[esc_col[e]];
        }
        if (p.flags & 1) {
            a0 += bias[r0 + 0];
            if (v1) a1 += bias[r0 + 1];
        }
        if (p.flags & 2) {
            out[r0 + 0] += a0;
            if (v1) out[r0 + 1] += a1;
        } else {
            out[r0 + 0] = a0;
            if (v1) out[r0 + 1] = a1;
        }
    }
}

template [[host_name("ms_dec_gemv_2r_bf12_d")]] kernel void ms_dec_gemv_2r_bf12_t<512>(
    device const MsDecState*, device const float*, device const uchar*, device const uchar*,
    device const int*, device const ushort*, device const half*, device const float*,
    device const float*, device float*, constant DecGemvParams&,
    uint2, uint, uint, uint);
template [[host_name("ms_dec_gemv_2r_bf12_i")]] kernel void ms_dec_gemv_2r_bf12_t<2048>(
    device const MsDecState*, device const float*, device const uchar*, device const uchar*,
    device const int*, device const ushort*, device const half*, device const float*,
    device const float*, device float*, constant DecGemvParams&,
    uint2, uint, uint, uint);

// 4d. Fused LN3 + SwiGLU MLP fc1 (Moonshine order: [0..I) = up, [I..2*I) = gate -> silu(gate) * up!)
//     256t (8 SGs x 2 pairs = 16 out rows/TG -> 72..104 TGs, half the redundant LN work!)
kernel void ms_dec_ln_gemv_swiglu(
    device const MsDecState* st [[buffer(0)]],
    device const float* x_in [[buffer(1)]],
    device const float* ln_w [[buffer(2)]],
    device const void* W [[buffer(3)]],
    device const half* Ws [[buffer(4)]],
    device const float* bias [[buffer(5)]],
    device float* out [[buffer(6)]],
    uint2 tg2 [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    const uint row = tg2.y;
    const uint tgid = tg2.x;
    x_in += (size_t)row * st->D;
    out += (size_t)row * st->I;
    int D = st->D;
    int I = st->I;

    alignas(16) threadgroup float xs[512];
    threadgroup float s_sum[8], s_sum2[8], s_mi[2];
    for (int k = int(tid); k < D; k += 256) xs[k] = x_in[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sram_layernorm_nobias(xs, s_sum, s_sum2, s_mi, ln_w, D, tid, 256);

    int u0 = int(tgid) * 16 + int(sgid) * 2;
    if (u0 >= I) return;
    bool v1 = (u0 + 1 < I);
    int g0 = u0 + I;

    float up0 = 0.0f, up1 = 0.0f, gt0 = 0.0f, gt1 = 0.0f;
    int qm = st->quant_mode;
    int k_end256 = D & ~255;

    if (qm == 0) {
        device const half* Wh = (device const half*)W;
        for (int k = int(lane) * 8; k < k_end256; k += 256) {
            float4 xlo = *(threadgroup const float4*)(xs + k);
            float4 xhi = *(threadgroup const float4*)(xs + k + 4);
            uint4 uu0 = *(device const uint4*)(Wh + (size_t)(u0 + 0) * D + k);
            uint4 ug0 = *(device const uint4*)(Wh + (size_t)(g0 + 0) * D + k);
            up0 += dot(float4(as_type<half4>(uu0.xy)), xlo) + dot(float4(as_type<half4>(uu0.zw)), xhi);
            gt0 += dot(float4(as_type<half4>(ug0.xy)), xlo) + dot(float4(as_type<half4>(ug0.zw)), xhi);
            if (v1) {
                uint4 uu1 = *(device const uint4*)(Wh + (size_t)(u0 + 1) * D + k);
                uint4 ug1 = *(device const uint4*)(Wh + (size_t)(g0 + 1) * D + k);
                up1 += dot(float4(as_type<half4>(uu1.xy)), xlo) + dot(float4(as_type<half4>(uu1.zw)), xhi);
                gt1 += dot(float4(as_type<half4>(ug1.xy)), xlo) + dot(float4(as_type<half4>(ug1.zw)), xhi);
            }
        }
        for (int k = k_end256 + int(lane) * 4; k < D; k += 128) {
            float4 xv = *(threadgroup const float4*)(xs + k);
            up0 += dot(float4(*(device const half4*)(Wh + (size_t)(u0 + 0) * D + k)), xv);
            gt0 += dot(float4(*(device const half4*)(Wh + (size_t)(g0 + 0) * D + k)), xv);
            if (v1) {
                up1 += dot(float4(*(device const half4*)(Wh + (size_t)(u0 + 1) * D + k)), xv);
                gt1 += dot(float4(*(device const half4*)(Wh + (size_t)(g0 + 1) * D + k)), xv);
            }
        }
    } else if (qm == 1) {
        device const char* Wq = (device const char*)W;
        int nGroups = D >> 5;
        for (int k = int(lane) * 8; k < k_end256; k += 256) {
            int g = k >> 5;
            float4 xlo = *(threadgroup const float4*)(xs + k);
            float4 xhi = *(threadgroup const float4*)(xs + k + 4);
            uint2 qu0 = *(device const uint2*)(Wq + (size_t)(u0 + 0) * D + k);
            uint2 qg0 = *(device const uint2*)(Wq + (size_t)(g0 + 0) * D + k);
            up0 += float(Ws[(size_t)(u0 + 0) * nGroups + g]) * (dot(float4(as_type<char4>(qu0.x)), xlo) + dot(float4(as_type<char4>(qu0.y)), xhi));
            gt0 += float(Ws[(size_t)(g0 + 0) * nGroups + g]) * (dot(float4(as_type<char4>(qg0.x)), xlo) + dot(float4(as_type<char4>(qg0.y)), xhi));
            if (v1) {
                uint2 qu1 = *(device const uint2*)(Wq + (size_t)(u0 + 1) * D + k);
                uint2 qg1 = *(device const uint2*)(Wq + (size_t)(g0 + 1) * D + k);
                up1 += float(Ws[(size_t)(u0 + 1) * nGroups + g]) * (dot(float4(as_type<char4>(qu1.x)), xlo) + dot(float4(as_type<char4>(qu1.y)), xhi));
                gt1 += float(Ws[(size_t)(g0 + 1) * nGroups + g]) * (dot(float4(as_type<char4>(qg1.x)), xlo) + dot(float4(as_type<char4>(qg1.y)), xhi));
            }
        }
        for (int k = k_end256 + int(lane) * 4; k < D; k += 128) {
            int g = k >> 5;
            float4 xv = *(threadgroup const float4*)(xs + k);
            up0 += float(Ws[(size_t)(u0 + 0) * nGroups + g]) * dot(float4(*(device const char4*)(Wq + (size_t)(u0 + 0) * D + k)), xv);
            gt0 += float(Ws[(size_t)(g0 + 0) * nGroups + g]) * dot(float4(*(device const char4*)(Wq + (size_t)(g0 + 0) * D + k)), xv);
            if (v1) {
                up1 += float(Ws[(size_t)(u0 + 1) * nGroups + g]) * dot(float4(*(device const char4*)(Wq + (size_t)(u0 + 1) * D + k)), xv);
                gt1 += float(Ws[(size_t)(g0 + 1) * nGroups + g]) * dot(float4(*(device const char4*)(Wq + (size_t)(g0 + 1) * D + k)), xv);
            }
        }
    } else {
        device const float* Wf = (device const float*)W;
        for (int k = int(lane) * 4; k < D; k += 128) {
            float4 xv = *(threadgroup const float4*)(xs + k);
            up0 += dot(*(device const float4*)(Wf + (size_t)(u0 + 0) * D + k), xv);
            gt0 += dot(*(device const float4*)(Wf + (size_t)(g0 + 0) * D + k), xv);
            if (v1) {
                up1 += dot(*(device const float4*)(Wf + (size_t)(u0 + 1) * D + k), xv);
                gt1 += dot(*(device const float4*)(Wf + (size_t)(g0 + 1) * D + k), xv);
            }
        }
    }

    up0 = simd_sum(up0); gt0 = simd_sum(gt0);
    if (v1) { up1 = simd_sum(up1); gt1 = simd_sum(gt1); }

    if (lane == 0) {
        out[u0] = ms_silu(gt0 + bias[g0]) * (up0 + bias[u0]);
        if (v1) out[u0 + 1] = ms_silu(gt1 + bias[g0 + 1]) * (up1 + bias[u0 + 1]);
    }
}

// 4d-bf12. BF12 Fused LN3 + SwiGLU MLP fc1 (256t, 16 out rows/TG) + CSR escape fixup!
kernel void ms_dec_ln_gemv_swiglu_bf12(
    device const MsDecState* st    [[buffer(0)]],
    device const float* x_in       [[buffer(1)]],
    device const float* ln_w       [[buffer(2)]],
    device const uchar* W_hi8      [[buffer(3)]],
    device const uchar* W_lo4      [[buffer(4)]],
    device const int* esc_ptr      [[buffer(5)]],
    device const ushort* esc_col   [[buffer(6)]],
    device const half* esc_val     [[buffer(7)]],
    device const float* bias       [[buffer(8)]],
    device float* out              [[buffer(9)]],
    constant DecGemvParams& p      [[buffer(10)]],
    uint2 tg2 [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    const uint row = tg2.y;
    const uint tgid = tg2.x;
    x_in += (size_t)row * st->D;
    out += (size_t)row * st->I;
    int D = st->D;
    int D2 = D >> 1;
    int I = st->I;

    alignas(16) threadgroup float xs[512];
    threadgroup float s_sum[8], s_sum2[8], s_mi[2];
    for (int k = int(tid); k < D; k += 256) xs[k] = x_in[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sram_layernorm_nobias(xs, s_sum, s_sum2, s_mi, ln_w, D, tid, 256);

    int u0 = int(tgid) * 16 + int(sgid) * 2;
    if (u0 >= I) return;
    bool v1 = (u0 + 1 < I);
    int g0 = u0 + I;

    device const uchar* wh_u0 = W_hi8 + (size_t)u0 * D;
    device const uchar* wl_u0 = W_lo4 + (size_t)u0 * D2;
    device const uchar* wh_g0 = W_hi8 + (size_t)g0 * D;
    device const uchar* wl_g0 = W_lo4 + (size_t)g0 * D2;
    device const uchar* wh_u1 = v1 ? (wh_u0 + D)  : wh_u0;
    device const uchar* wl_u1 = v1 ? (wl_u0 + D2) : wl_u0;
    device const uchar* wh_g1 = v1 ? (wh_g0 + D)  : wh_g0;
    device const uchar* wl_g1 = v1 ? (wl_g0 + D2) : wl_g0;

    int k_end256 = D & ~255;
    float up0 = 0.0f, up1 = 0.0f, gt0 = 0.0f, gt1 = 0.0f;

    for (int gk = int(lane) * 8; gk < k_end256; gk += 256) {
        float4 xlo = *(threadgroup const float4*)(xs + gk);
        float4 xhi = *(threadgroup const float4*)(xs + gk + 4);
        int gk2 = gk >> 1;
        uint2 hu0 = *(device const uint2*)(wh_u0 + gk); uint lu0 = *(device const uint*)(wl_u0 + gk2);
        uint2 hg0 = *(device const uint2*)(wh_g0 + gk); uint lg0 = *(device const uint*)(wl_g0 + gk2);
        up0 += dot(ms_unpack_bf12_x4(as_type<uchar4>(hu0.x), ushort(lu0 & 0xFFFFu)), xlo)
             + dot(ms_unpack_bf12_x4(as_type<uchar4>(hu0.y), ushort(lu0 >> 16)),     xhi);
        gt0 += dot(ms_unpack_bf12_x4(as_type<uchar4>(hg0.x), ushort(lg0 & 0xFFFFu)), xlo)
             + dot(ms_unpack_bf12_x4(as_type<uchar4>(hg0.y), ushort(lg0 >> 16)),     xhi);
        if (v1) {
            uint2 hu1 = *(device const uint2*)(wh_u1 + gk); uint lu1 = *(device const uint*)(wl_u1 + gk2);
            uint2 hg1 = *(device const uint2*)(wh_g1 + gk); uint lg1 = *(device const uint*)(wl_g1 + gk2);
            up1 += dot(ms_unpack_bf12_x4(as_type<uchar4>(hu1.x), ushort(lu1 & 0xFFFFu)), xlo)
                 + dot(ms_unpack_bf12_x4(as_type<uchar4>(hu1.y), ushort(lu1 >> 16)),     xhi);
            gt1 += dot(ms_unpack_bf12_x4(as_type<uchar4>(hg1.x), ushort(lg1 & 0xFFFFu)), xlo)
                 + dot(ms_unpack_bf12_x4(as_type<uchar4>(hg1.y), ushort(lg1 >> 16)),     xhi);
        }
    }
    for (int gk = k_end256 + int(lane) * 4; gk < D; gk += 128) {
        float4 xv = *(threadgroup const float4*)(xs + gk);
        int gk2 = gk >> 1;
        up0 += dot(ms_unpack_bf12_x4(*(device const uchar4*)(wh_u0 + gk), *(device const ushort*)(wl_u0 + gk2)), xv);
        gt0 += dot(ms_unpack_bf12_x4(*(device const uchar4*)(wh_g0 + gk), *(device const ushort*)(wl_g0 + gk2)), xv);
        if (v1) {
            up1 += dot(ms_unpack_bf12_x4(*(device const uchar4*)(wh_u1 + gk), *(device const ushort*)(wl_u1 + gk2)), xv);
            gt1 += dot(ms_unpack_bf12_x4(*(device const uchar4*)(wh_g1 + gk), *(device const ushort*)(wl_g1 + gk2)), xv);
        }
    }

    up0 = simd_sum(up0); gt0 = simd_sum(gt0);
    if (v1) { up1 = simd_sum(up1); gt1 = simd_sum(gt1); }

    if (lane == 0) {
        if (p.n_esc != 0) {
            for (int e = esc_ptr[u0 + 0], ee = esc_ptr[u0 + 1]; e < ee; ++e) up0 += float(esc_val[e]) * xs[esc_col[e]];
            for (int e = esc_ptr[g0 + 0], ee = esc_ptr[g0 + 1]; e < ee; ++e) gt0 += float(esc_val[e]) * xs[esc_col[e]];
            if (v1) {
                for (int e = esc_ptr[u0 + 1], ee = esc_ptr[u0 + 2]; e < ee; ++e) up1 += float(esc_val[e]) * xs[esc_col[e]];
                for (int e = esc_ptr[g0 + 1], ee = esc_ptr[g0 + 2]; e < ee; ++e) gt1 += float(esc_val[e]) * xs[esc_col[e]];
            }
        }
        out[u0] = ms_silu(gt0 + bias[g0]) * (up0 + bias[u0]);
        if (v1) out[u0 + 1] = ms_silu(gt1 + bias[g0 + 1]) * (up1 + bias[u0 + 1]);
    }
}

// 4e. Fused Final LN + Tied LM Head [32768, D] + Per-TG Argmax (FP16/Q8/FP32)!
//     1024 TGs x 256t (8 SGs x 4 rows = 32 rows/TG); skips 128 KB Shared DRAM write on normal steps!
kernel void ms_dec_lm_head_max(
    device const MsDecState* st [[buffer(0)]],
    device const float* x_in [[buffer(1)]],
    device const float* ln_w [[buffer(2)]],
    device const void* W [[buffer(3)]],
    device const half* Ws [[buffer(4)]],
    device float* tg_max_val [[buffer(5)]],
    device int* tg_max_idx [[buffer(6)]],
    device float* logits_opt [[buffer(7)]],
    uint2 tg2 [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    const uint row = tg2.y;
    const uint tgid = tg2.x;
    x_in += (size_t)row * st->D;
    tg_max_val += (size_t)row * ntg.x;
    tg_max_idx += (size_t)row * ntg.x;
    logits_opt += (size_t)row * st->vocab_size;
    int K = st->D;
    int V = st->vocab_size;

    alignas(16) threadgroup float xs[512];
    threadgroup float s_sum[8], s_sum2[8], s_mi[2];
    for (int k = int(tid); k < K; k += 256) xs[k] = x_in[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sram_layernorm_nobias(xs, s_sum, s_sum2, s_mi, ln_w, K, tid, 256);

    int r0 = int(tgid) * 32 + int(sgid) * 4;
    const bool used = r0 < V;
    if (!used) K = 0; // An idle SIMD group has no rows, but must reach the last barrier with a value that cannot win.
    bool v1 = (r0 + 1 < V), v2 = (r0 + 2 < V), v3 = (r0 + 3 < V);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int qm = st->quant_mode;
    int k_end256 = K & ~255;

    if (qm == 0) {
        device const half* Wh = (device const half*)W;
        for (int k = int(lane) * 8; k < k_end256; k += 256) {
            float4 xlo = *(threadgroup const float4*)(xs + k);
            float4 xhi = *(threadgroup const float4*)(xs + k + 4);
            uint4 u0 = *(device const uint4*)(Wh + (size_t)(r0 + 0) * K + k);
            a0 += dot(float4(as_type<half4>(u0.xy)), xlo) + dot(float4(as_type<half4>(u0.zw)), xhi);
            if (v1) { uint4 u1 = *(device const uint4*)(Wh + (size_t)(r0 + 1) * K + k); a1 += dot(float4(as_type<half4>(u1.xy)), xlo) + dot(float4(as_type<half4>(u1.zw)), xhi); }
            if (v2) { uint4 u2 = *(device const uint4*)(Wh + (size_t)(r0 + 2) * K + k); a2 += dot(float4(as_type<half4>(u2.xy)), xlo) + dot(float4(as_type<half4>(u2.zw)), xhi); }
            if (v3) { uint4 u3 = *(device const uint4*)(Wh + (size_t)(r0 + 3) * K + k); a3 += dot(float4(as_type<half4>(u3.xy)), xlo) + dot(float4(as_type<half4>(u3.zw)), xhi); }
        }
        for (int k = k_end256 + int(lane) * 4; k < K; k += 128) {
            float4 xv = *(threadgroup const float4*)(xs + k);
            a0 += dot(float4(*(device const half4*)(Wh + (size_t)(r0 + 0) * K + k)), xv);
            if (v1) a1 += dot(float4(*(device const half4*)(Wh + (size_t)(r0 + 1) * K + k)), xv);
            if (v2) a2 += dot(float4(*(device const half4*)(Wh + (size_t)(r0 + 2) * K + k)), xv);
            if (v3) a3 += dot(float4(*(device const half4*)(Wh + (size_t)(r0 + 3) * K + k)), xv);
        }
    } else if (qm == 1) {
        device const char* Wq = (device const char*)W;
        int nGroups = K >> 5;
        for (int k = int(lane) * 8; k < k_end256; k += 256) {
            int g = k >> 5;
            float4 xlo = *(threadgroup const float4*)(xs + k);
            float4 xhi = *(threadgroup const float4*)(xs + k + 4);
            uint2 u0 = *(device const uint2*)(Wq + (size_t)(r0 + 0) * K + k);
            a0 += float(Ws[(size_t)(r0 + 0) * nGroups + g]) * (dot(float4(as_type<char4>(u0.x)), xlo) + dot(float4(as_type<char4>(u0.y)), xhi));
            if (v1) { uint2 u1 = *(device const uint2*)(Wq + (size_t)(r0 + 1) * K + k); a1 += float(Ws[(size_t)(r0 + 1) * nGroups + g]) * (dot(float4(as_type<char4>(u1.x)), xlo) + dot(float4(as_type<char4>(u1.y)), xhi)); }
            if (v2) { uint2 u2 = *(device const uint2*)(Wq + (size_t)(r0 + 2) * K + k); a2 += float(Ws[(size_t)(r0 + 2) * nGroups + g]) * (dot(float4(as_type<char4>(u2.x)), xlo) + dot(float4(as_type<char4>(u2.y)), xhi)); }
            if (v3) { uint2 u3 = *(device const uint2*)(Wq + (size_t)(r0 + 3) * K + k); a3 += float(Ws[(size_t)(r0 + 3) * nGroups + g]) * (dot(float4(as_type<char4>(u3.x)), xlo) + dot(float4(as_type<char4>(u3.y)), xhi)); }
        }
        for (int k = k_end256 + int(lane) * 4; k < K; k += 128) {
            int g = k >> 5;
            float4 xv = *(threadgroup const float4*)(xs + k);
            a0 += float(Ws[(size_t)(r0 + 0) * nGroups + g]) * dot(float4(*(device const char4*)(Wq + (size_t)(r0 + 0) * K + k)), xv);
            if (v1) a1 += float(Ws[(size_t)(r0 + 1) * nGroups + g]) * dot(float4(*(device const char4*)(Wq + (size_t)(r0 + 1) * K + k)), xv);
            if (v2) a2 += float(Ws[(size_t)(r0 + 2) * nGroups + g]) * dot(float4(*(device const char4*)(Wq + (size_t)(r0 + 2) * K + k)), xv);
            if (v3) a3 += float(Ws[(size_t)(r0 + 3) * nGroups + g]) * dot(float4(*(device const char4*)(Wq + (size_t)(r0 + 3) * K + k)), xv);
        }
    } else {
        device const float* Wf = (device const float*)W;
        for (int k = int(lane) * 4; k < K; k += 128) {
            float4 xv = *(threadgroup const float4*)(xs + k);
            a0 += dot(*(device const float4*)(Wf + (size_t)(r0 + 0) * K + k), xv);
            if (v1) a1 += dot(*(device const float4*)(Wf + (size_t)(r0 + 1) * K + k), xv);
            if (v2) a2 += dot(*(device const float4*)(Wf + (size_t)(r0 + 2) * K + k), xv);
            if (v3) a3 += dot(*(device const float4*)(Wf + (size_t)(r0 + 3) * K + k), xv);
        }
    }

    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (v2) a2 = simd_sum(a2);
    if (v3) a3 = simd_sum(a3);

    threadgroup float s_mval[8];
    threadgroup int s_midx[8];
    if (lane == 0) {
        if (used && st->write_logits) {
            logits_opt[r0 + 0] = a0;
            if (v1) logits_opt[r0 + 1] = a1;
            if (v2) logits_opt[r0 + 2] = a2;
            if (v3) logits_opt[r0 + 3] = a3;
        }
        float bv = used ? a0 : -FLT_MAX; int bi = r0 + 0;
        if (v1 && a1 > bv) { bv = a1; bi = r0 + 1; }
        if (v2 && a2 > bv) { bv = a2; bi = r0 + 2; }
        if (v3 && a3 > bv) { bv = a3; bi = r0 + 3; }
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

// 4e-bf12. BF12 Fused Final LN + Tied LM Head [32768, D] + Per-TG Argmax (1024 TGs x 256t)!
kernel void ms_dec_lm_head_max_bf12(
    device const MsDecState* st    [[buffer(0)]],
    device const float* x_in       [[buffer(1)]],
    device const float* ln_w       [[buffer(2)]],
    device const uchar* W_hi8      [[buffer(3)]],
    device const uchar* W_lo4      [[buffer(4)]],
    device const int* esc_ptr      [[buffer(5)]],
    device const ushort* esc_col   [[buffer(6)]],
    device const half* esc_val     [[buffer(7)]],
    device float* tg_max_val       [[buffer(8)]],
    device int* tg_max_idx         [[buffer(9)]],
    device float* logits_opt       [[buffer(10)]],
    constant DecGemvParams& p      [[buffer(11)]],
    uint2 tg2 [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    const uint row = tg2.y;
    const uint tgid = tg2.x;
    x_in += (size_t)row * st->D;
    tg_max_val += (size_t)row * ntg.x;
    tg_max_idx += (size_t)row * ntg.x;
    logits_opt += (size_t)row * st->vocab_size;
    int K = st->D;
    int K2 = K >> 1;
    int V = st->vocab_size;

    alignas(16) threadgroup float xs[512];
    threadgroup float s_sum[8], s_sum2[8], s_mi[2];
    for (int k = int(tid); k < K; k += 256) xs[k] = x_in[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sram_layernorm_nobias(xs, s_sum, s_sum2, s_mi, ln_w, K, tid, 256);

    int r0 = int(tgid) * 32 + int(sgid) * 4;
    const bool used = r0 < V;
    if (!used) K = 0; // An idle SIMD group has no rows, but must reach the last barrier with a value that cannot win.
    bool v1 = (r0 + 1 < V), v2 = (r0 + 2 < V), v3 = (r0 + 3 < V);

    device const uchar* wh0 = W_hi8 + (size_t)r0 * K;
    device const uchar* wl0 = W_lo4 + (size_t)r0 * K2;

    int k_end256 = K & ~255;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int gk = int(lane) * 8; gk < k_end256; gk += 256) {
        float4 xlo = *(threadgroup const float4*)(xs + gk);
        float4 xhi = *(threadgroup const float4*)(xs + gk + 4);
        int gk2 = gk >> 1;
        {
            uint2 h = *(device const uint2*)(wh0 + gk); uint l = *(device const uint*)(wl0 + gk2);
            a0 += dot(ms_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l & 0xFFFFu)), xlo)
                + dot(ms_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l >> 16)),     xhi);
        }
        if (v1) {
            uint2 h = *(device const uint2*)(wh0 + K + gk); uint l = *(device const uint*)(wl0 + K2 + gk2);
            a1 += dot(ms_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l & 0xFFFFu)), xlo)
                + dot(ms_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l >> 16)),     xhi);
        }
        if (v2) {
            uint2 h = *(device const uint2*)(wh0 + 2 * K + gk); uint l = *(device const uint*)(wl0 + 2 * K2 + gk2);
            a2 += dot(ms_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l & 0xFFFFu)), xlo)
                + dot(ms_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l >> 16)),     xhi);
        }
        if (v3) {
            uint2 h = *(device const uint2*)(wh0 + 3 * K + gk); uint l = *(device const uint*)(wl0 + 3 * K2 + gk2);
            a3 += dot(ms_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l & 0xFFFFu)), xlo)
                + dot(ms_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l >> 16)),     xhi);
        }
    }
    for (int gk = k_end256 + int(lane) * 4; gk < K; gk += 128) {
        float4 xv = *(threadgroup const float4*)(xs + gk);
        int gk2 = gk >> 1;
        a0 += dot(ms_unpack_bf12_x4(*(device const uchar4*)(wh0 + gk), *(device const ushort*)(wl0 + gk2)), xv);
        if (v1) a1 += dot(ms_unpack_bf12_x4(*(device const uchar4*)(wh0 + K + gk),     *(device const ushort*)(wl0 + K2 + gk2)),     xv);
        if (v2) a2 += dot(ms_unpack_bf12_x4(*(device const uchar4*)(wh0 + 2 * K + gk), *(device const ushort*)(wl0 + 2 * K2 + gk2)), xv);
        if (v3) a3 += dot(ms_unpack_bf12_x4(*(device const uchar4*)(wh0 + 3 * K + gk), *(device const ushort*)(wl0 + 3 * K2 + gk2)), xv);
    }

    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (v2) a2 = simd_sum(a2);
    if (v3) a3 = simd_sum(a3);

    threadgroup float s_mval[8];
    threadgroup int s_midx[8];
    if (lane == 0) {
        if (used && p.n_esc != 0) {
            for (int e = esc_ptr[r0 + 0], ee = esc_ptr[r0 + 1]; e < ee; ++e) a0 += float(esc_val[e]) * xs[esc_col[e]];
            if (v1) for (int e = esc_ptr[r0 + 1], ee = esc_ptr[r0 + 2]; e < ee; ++e) a1 += float(esc_val[e]) * xs[esc_col[e]];
            if (v2) for (int e = esc_ptr[r0 + 2], ee = esc_ptr[r0 + 3]; e < ee; ++e) a2 += float(esc_val[e]) * xs[esc_col[e]];
            if (v3) for (int e = esc_ptr[r0 + 3], ee = esc_ptr[r0 + 4]; e < ee; ++e) a3 += float(esc_val[e]) * xs[esc_col[e]];
        }
        if (used && st->write_logits) {
            logits_opt[r0 + 0] = a0;
            if (v1) logits_opt[r0 + 1] = a1;
            if (v2) logits_opt[r0 + 2] = a2;
            if (v3) logits_opt[r0 + 3] = a3;
        }
        float bv = used ? a0 : -FLT_MAX; int bi = r0 + 0;
        if (v1 && a1 > bv) { bv = a1; bi = r0 + 1; }
        if (v2 && a2 > bv) { bv = a2; bi = r0 + 2; }
        if (v3 && a3 > bv) { bv = a3; bi = r0 + 3; }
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

// 4f. Decoder Causal Self-Attention with Interleaved Partial RoPE + KV Cache Update
//     Grid: (n_heads, rows, 1), TG: (256, 1, 1) — 8 simdgroups split the history,
//     then merge their online-softmax partials. Row r's position t < pos lives in
//     physical cache row slots[r * max_cache_len + t] (beam rows share history
//     without copies; greedy passes zeros); position pos comes from registers and
//     is stored in the row's own physical row.
kernel void ms_dec_rope_self_attn(
    device const MsDecState* st [[buffer(0)]],
    device const float* qkv [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    device float* K_cache [[buffer(3)]],
    device float* V_cache [[buffer(4)]],
    device float* ctx [[buffer(5)]],
    device const int* slots [[buffer(6)]],
    uint2 tg2 [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    const uint row = tg2.y;
    int h = int(tg2.x);
    if (h >= st->n_heads) return;

    int D = st->D;
    int hd = st->head_dim;
    int pos = st->pos;
    int max_len = st->max_cache_len;
    int h_off = h * hd;
    const size_t row_stride = (size_t)st->n_heads * max_len * hd;
    qkv += (size_t)row * 3 * D;
    ctx += (size_t)row * D;
    slots += (size_t)row * max_len;

    int d0 = int(lane);
    int d1 = int(lane) + 32;
    bool v0 = (d0 < hd), v1 = (d1 < hd);

    float q0 = v0 ? qkv[h_off + d0] : 0.0f;
    float q1 = v1 ? qkv[h_off + d1] : 0.0f;
    float k0 = v0 ? qkv[D + h_off + d0] : 0.0f;
    float k1 = v1 ? qkv[D + h_off + d1] : 0.0f;
    float vv0 = v0 ? qkv[2 * D + h_off + d0] : 0.0f;
    float vv1 = v1 ? qkv[2 * D + h_off + d1] : 0.0f;

    float q0_peer = simd_shuffle_xor(q0, 1);
    float k0_peer = simd_shuffle_xor(k0, 1);
    if (d0 < st->rotary_dim) {
        float theta = float(pos) * inv_freq[d0 >> 1];
        float c = cos(theta), s = sin(theta);
        if ((d0 & 1) == 0) {
            q0 = q0 * c - q0_peer * s;
            k0 = k0 * c - k0_peer * s;
        } else {
            q0 = q0 * c + q0_peer * s;
            k0 = k0 * c + k0_peer * s;
        }
    }

    device float* kh_base = K_cache + (size_t)h * max_len * hd;
    device float* vh_base = V_cache + (size_t)h * max_len * hd;
    if (sg == 0) {
        const size_t own = (size_t)row * row_stride + (size_t)pos * hd;
        if (v0) { kh_base[own + d0] = k0; vh_base[own + d0] = vv0; }
        if (v1) { kh_base[own + d1] = k1; vh_base[own + d1] = vv1; }
    }

    float scale_log2 = st->inv_sqrt_hd * MS_LOG2E;
    q0 *= scale_log2;
    q1 *= scale_log2;

    float a0 = 0.0f, a1 = 0.0f;
    float m_val = MS_NEG_LARGE, l_val = 0.0f;
    for (int t = int(sg); t <= pos; t += 8) {
        float kk0 = k0, kk1 = k1, vt0 = vv0, vt1 = vv1;
        if (t < pos) {
            const size_t at = (size_t)slots[t] * row_stride + (size_t)t * hd;
            kk0 = v0 ? kh_base[at + d0] : 0.0f;
            kk1 = v1 ? kh_base[at + d1] : 0.0f;
            vt0 = v0 ? vh_base[at + d0] : 0.0f;
            vt1 = v1 ? vh_base[at + d1] : 0.0f;
        }
        float score = simd_sum((v0 ? q0 * kk0 : 0.0f) + (v1 ? q1 * kk1 : 0.0f));
        float m_new = max(m_val, score);
        float alpha = (m_val <= -1e29f) ? 0.0f : fast::exp2(clamp(m_val - m_new, -115.0f, 0.0f));
        float beta  = fast::exp2(clamp(score - m_new, -115.0f, 0.0f));
        l_val = fma(l_val, alpha, beta);
        m_val = m_new;
        if (v0) a0 = fma(a0, alpha, beta * vt0);
        if (v1) a1 = fma(a1, alpha, beta * vt1);
    }

    threadgroup float s_m[8], s_l[8];
    threadgroup float s_a[8][64];
    if (lane == 0) { s_m[sg] = m_val; s_l[sg] = l_val; }
    s_a[sg][d0] = a0;
    s_a[sg][d1] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float mg = MS_NEG_LARGE;
        for (int j = 0; j < 8; ++j) mg = max(mg, s_m[j]);
        float lg = 0.0f, t0 = 0.0f, t1 = 0.0f;
        for (int j = 0; j < 8; ++j) {
            float w = (s_m[j] <= -1e29f) ? 0.0f : fast::exp2(clamp(s_m[j] - mg, -115.0f, 0.0f));
            lg = fma(s_l[j], w, lg);
            t0 = fma(s_a[j][d0], w, t0);
            t1 = fma(s_a[j][d1], w, t1);
        }
        float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        if (v0) ctx[h_off + d0] = t0 * inv_l;
        if (v1) ctx[h_off + d1] = t1 * inv_l;
    }
}

// 4g. HIGH-OCCUPANCY CACHELINE-ALIGNED CROSS-ATTENTION (branchless fast::exp2 + Split-K across all cores!)
//     Single-stage for short T_enc <= 128: Grid: (n_heads, 1, 1), TG: (512, 1, 1)
kernel void ms_dec_cross_attn(
    device const MsDecState* st [[buffer(0)]],
    device const float* q_in [[buffer(1)]],   // [D]
    device const half2* Kc2 [[buffer(2)]],    // [H, T_enc, 32] half2
    device const half2* Vc2 [[buffer(3)]],    // [H, T_enc, 32] half2
    device float* ctx [[buffer(4)]],          // [D]
    uint2 tg2 [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    const uint row = tg2.y;
    const uint tgid = tg2.x;
    q_in += (size_t)row * st->D;
    ctx += (size_t)row * st->D;
    int h = int(tgid);
    if (h >= st->n_heads) return;

    int hd = st->head_dim;
    int T_enc = st->T_enc;
    int h_off = h * hd;
    int d0 = int(lane) * 2;
    float scale_log2 = st->inv_sqrt_hd * MS_LOG2E;

    float2 q = float2(
        (d0     < hd) ? (q_in[h_off + d0]     * scale_log2) : 0.0f,
        (d0 + 1 < hd) ? (q_in[h_off + d0 + 1] * scale_log2) : 0.0f);

    float2 acc = float2(0.0f);
    float m_val = MS_NEG_LARGE, l_val = 0.0f;

    size_t h_base = (size_t)h * T_enc * 32;
    device const half2* kp = Kc2 + h_base + (size_t)sg * 32 + lane;
    device const half2* vp = Vc2 + h_base + (size_t)sg * 32 + lane;
    for (int t = int(sg); t < T_enc; t += 16) {
        float2 k = float2(*kp);
        float2 v = float2(*vp);
        float score = simd_sum(dot(q, k));
        float m_new = max(m_val, score);
        float alpha = (m_val <= -1e29f) ? 0.0f : fast::exp2(clamp(m_val - m_new, -115.0f, 0.0f));
        float beta  = fast::exp2(clamp(score - m_new, -115.0f, 0.0f));
        l_val = fma(l_val, alpha, beta);
        m_val = m_new;
        acc = fma(acc, alpha, beta * v);
        kp += 16 * 32;
        vp += 16 * 32;
    }

    threadgroup float s_m[16], s_l[16];
    threadgroup float2 s_a[16][32];
    if (lane == 0) { s_m[sg] = m_val; s_l[sg] = l_val; }
    s_a[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float mg = MS_NEG_LARGE;
        for (int j = 0; j < 16; ++j) mg = max(mg, s_m[j]);
        float lg = 0.0f;
        float2 tot = float2(0.0f);
        for (int j = 0; j < 16; ++j) {
            float w = (s_m[j] <= -1e29f) ? 0.0f : fast::exp2(clamp(s_m[j] - mg, -115.0f, 0.0f));
            lg += s_l[j] * w;
            tot = fma(s_a[j][lane], w, tot);
        }
        float inv_lg = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        float2 res = tot * inv_lg;
        if (d0     < hd) ctx[h_off + d0]     = res.x;
        if (d0 + 1 < hd) ctx[h_off + d0 + 1] = res.y;
    }
}

// 4g-split. Split-K Cross-Attention Stage 1: Grid = (n_heads, n_splits, 1), TG = (256, 1, 1) (8 SGs!)
//           Saturates all 18+ GPU cores on M3 Pro for long clips (T_enc > 128)!
kernel void ms_dec_cross_attn_part(
    device const MsDecState* st [[buffer(0)]],
    device const float* q_in [[buffer(1)]],   // [D]
    device const half2* Kc2 [[buffer(2)]],    // [H, T_enc, 32] half2
    device const half2* Vc2 [[buffer(3)]],    // [H, T_enc, 32] half2
    device float2* part_ml [[buffer(4)]],     // [H, S] (m, l)
    device float2* part_a [[buffer(5)]],      // [H, S, 32] float2
    constant int& n_splits [[buffer(6)]],
    uint3 tg3 [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    const uint row = tg3.z;
    const uint2 tgid = tg3.xy;
    q_in += (size_t)row * st->D;
    part_ml += (size_t)row * st->n_heads * n_splits;
    part_a += (size_t)row * st->n_heads * n_splits * 32;
    int h = int(tgid.x);
    int s = int(tgid.y);
    if (h >= st->n_heads || s >= n_splits) return;

    int hd = st->head_dim;
    int T_enc = st->T_enc;
    int h_off = h * hd;
    int d0 = int(lane) * 2;
    float scale_log2 = st->inv_sqrt_hd * MS_LOG2E;

    float2 q = float2(
        (d0     < hd) ? (q_in[h_off + d0]     * scale_log2) : 0.0f,
        (d0 + 1 < hd) ? (q_in[h_off + d0 + 1] * scale_log2) : 0.0f);

    int chunk = (T_enc + n_splits - 1) / n_splits;
    int t0 = s * chunk;
    int t1 = min(T_enc, t0 + chunk);

    float2 acc = float2(0.0f);
    float m_val = MS_NEG_LARGE, l_val = 0.0f;

    size_t h_base = (size_t)h * T_enc * 32;
    int ts = t0 + int(sg);
    device const half2* kp = Kc2 + h_base + (size_t)ts * 32 + lane;
    device const half2* vp = Vc2 + h_base + (size_t)ts * 32 + lane;
    for (int t = ts; t < t1; t += 8) {
        float2 k = float2(*kp);
        float2 v = float2(*vp);
        float score = simd_sum(dot(q, k));
        float m_new = max(m_val, score);
        float alpha = (m_val <= -1e29f) ? 0.0f : fast::exp2(clamp(m_val - m_new, -115.0f, 0.0f));
        float beta  = fast::exp2(clamp(score - m_new, -115.0f, 0.0f));
        l_val = fma(l_val, alpha, beta);
        m_val = m_new;
        acc = fma(acc, alpha, beta * v);
        kp += 8 * 32;
        vp += 8 * 32;
    }

    threadgroup float s_m[8], s_l[8];
    threadgroup float2 s_a[8][32];
    if (lane == 0) { s_m[sg] = m_val; s_l[sg] = l_val; }
    s_a[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float mg = MS_NEG_LARGE;
        for (int j = 0; j < 8; ++j) mg = max(mg, s_m[j]);
        float lg = 0.0f;
        float2 tot = float2(0.0f);
        for (int j = 0; j < 8; ++j) {
            float w = (s_m[j] <= -1e29f) ? 0.0f : fast::exp2(clamp(s_m[j] - mg, -115.0f, 0.0f));
            lg += s_l[j] * w;
            tot = fma(s_a[j][lane], w, tot);
        }
        int pidx = h * n_splits + s;
        if (lane == 0) part_ml[pidx] = float2(mg, lg);
        part_a[(size_t)pidx * 32 + lane] = tot;
    }
}

// 4g-merge. Split-K Cross-Attention Stage 2: Grid = (n_heads, 1, 1), TG = (32, 1, 1)
kernel void ms_dec_cross_attn_merge(
    device const MsDecState* st [[buffer(0)]],
    device const float2* part_ml [[buffer(1)]],
    device const float2* part_a [[buffer(2)]],
    device float* ctx [[buffer(3)]],
    constant int& n_splits [[buffer(4)]],
    uint2 tg2 [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    const uint row = tg2.y;
    const uint tgid = tg2.x;
    part_ml += (size_t)row * st->n_heads * n_splits;
    part_a += (size_t)row * st->n_heads * n_splits * 32;
    ctx += (size_t)row * st->D;
    int h = int(tgid);
    if (h >= st->n_heads) return;

    int hd = st->head_dim;
    int h_off = h * hd;
    int d0 = int(lane) * 2;
    int base = h * n_splits;

    float mg = MS_NEG_LARGE;
    for (int s = 0; s < n_splits; ++s) mg = max(mg, part_ml[base + s].x);
    float lg = 0.0f;
    float2 tot = float2(0.0f);
    for (int s = 0; s < n_splits; ++s) {
        float2 ml = part_ml[base + s];
        float w = (ml.x <= -1e29f) ? 0.0f : fast::exp2(clamp(ml.x - mg, -115.0f, 0.0f));
        lg += ml.y * w;
        tot = fma(part_a[(size_t)(base + s) * 32 + lane], w, tot);
    }
    float inv_lg = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    float2 res = tot * inv_lg;
    if (d0     < hd) ctx[h_off + d0]     = res.x;
    if (d0 + 1 < hd) ctx[h_off + d0 + 1] = res.y;
}

// 4h. Single-TG 1024-element Argmax + State Commit + Fused Next-Token Embedding Lookup (1 TG x 1024t)!
kernel void ms_dec_argmax_embed_step(
    device MsDecState* st [[buffer(0)]],
    device const float* tg_max_val [[buffer(1)]],
    device const int* tg_max_idx [[buffer(2)]],
    device const float* emb [[buffer(3)]],
    device float* dec_x [[buffer(4)]],
    device int* out_tokens [[buffer(5)]],
    constant int& n_tgs [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;

    float best_v = MS_NEG_LARGE;
    int best_i = 0;
    for (int i = int(tid); i < n_tgs; i += 1024) {
        float v = tg_max_val[i];
        int ix = tg_max_idx[i];
        if (v > best_v || (v == best_v && ix < best_i)) { best_v = v; best_i = ix; }
    }

    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float s_v[32];
    threadgroup int s_i[32];
    threadgroup int s_next_tok;
    if (lane == 0) { s_v[sg] = best_v; s_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float bv = s_v[0];
        int bi = s_i[0];
        for (int j = 1; j < 32; ++j) {
            if (s_v[j] > bv || (s_v[j] == bv && s_i[j] < bi)) {
                bv = s_v[j];
                bi = s_i[j];
            }
        }
        int n = st->n_out;
        out_tokens[n] = bi;
        st->n_out = n + 1;
        st->cur_token = bi;
        st->pos = st->pos + 1;
        if (bi == st->eos_id || st->n_out >= st->max_tokens || st->pos >= st->max_cache_len) {
            st->done = 1;
            s_next_tok = -1;
        } else {
            s_next_tok = bi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int nt = s_next_tok;
    if (nt >= 0 && int(tid) < st->D) {
        dec_x[tid] = emb[(size_t)nt * st->D + tid];
    }
}

// =========================================================================
// 5. BEAM SEARCH ROWS (rows = beams; the host controller picks parents and tokens)
// =========================================================================
// Row r's next decoder input: the embedding of tokens[r]. Grid (D, rows).
kernel void ms_beam_embed(
    device const MsDecState* st [[buffer(0)]],
    device const float* emb [[buffer(1)]],
    device const int* tokens [[buffer(2)]],
    device float* x [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (int(gid.x) >= st->D) return;
    x[(size_t)gid.y * st->D + gid.x] = emb[(size_t)tokens[gid.y] * st->D + gid.x];
}

// Per row: fp32 log_softmax of the logits and its top K (descending, the lower
// token id first on equal values). One 1024-thread threadgroup per row.
inline bool ms_beam_before(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

kernel void ms_beam_logprob_topk(
    device const float* logits [[buffer(0)]],
    device float* out_lp [[buffer(1)]],
    device int* out_tok [[buffer(2)]],
    constant int2& vk [[buffer(3)]],          // (vocab, K)
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int V = vk.x, K = vk.y;
    device const float* x = logits + (size_t)row * V;
    threadgroup float s_v[32];
    threadgroup int s_i[32];
    threadgroup float s_best_v;
    threadgroup int s_best_i;

    float m = -INFINITY;
    for (int i = int(tid); i < V; i += 1024) m = max(m, x[i]);
    m = simd_max(m);
    if (lane == 0) s_v[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = s_v[0];
    for (int j = 1; j < 32; ++j) m = max(m, s_v[j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum = 0.0f;
    for (int i = int(tid); i < V; i += 1024) sum += precise::exp(x[i] - m);
    sum = simd_sum(sum);
    if (lane == 0) s_v[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.0f;
    for (int j = 0; j < 32; ++j) sum += s_v[j];
    const float log_sum = precise::log(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // K rounds: each picks the best entry ordered after the previous pick.
    float prev_v = INFINITY;
    int prev_i = -1;
    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int bi = INT_MAX;
        for (int i = int(tid); i < V; i += 1024) {
            const float v = x[i];
            if (ms_beam_before(prev_v, prev_i, v, i) && ms_beam_before(v, i, bv, bi)) { bv = v; bi = i; }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(bv, off);
            const int oi = simd_shuffle_down(bi, off);
            if (ms_beam_before(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_v[sg] = bv; s_i[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            for (int j = 1; j < 32; ++j) {
                if (ms_beam_before(s_v[j], s_i[j], bv, bi)) { bv = s_v[j]; bi = s_i[j]; }
            }
            s_best_v = bv;
            s_best_i = bi;
            out_lp[(size_t)row * K + k] = (bv - m) - log_sum;
            out_tok[(size_t)row * K + k] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prev_v = s_best_v;
        prev_i = s_best_i;
    }
}

// =========================================================================
// 6. CLIPS OF ONE LENGTH DECODED TOGETHER: a product reads its weights once for all of them
//    (with tf_metal_blocks.metal and the attention of tf_metal_step.metal)
// =========================================================================
struct MsClips {
    int count, done;                        // clips; whether all have ended
    int token[32], length[32], ended[32];   // of each clip: its next input, its tokens so far, whether it has ended
};
struct MsClipsProduct { int N, K; };
struct MsClipsCache { int D, H, hd, rotary, cap, pos; };
struct MsClipsPick { int V, K, share; };    // share: tokens that a threadgroup looks at
struct MsClipsBest { float value; int token; };
struct MsClipsStep { int shares, cap, max_tokens, eos; };

constant int MS_CLIPS_END [[function_constant(20)]]; // what ms_clips_product does with the sums
enum { MS_CLIPS_STORE, MS_CLIPS_ADD, MS_CLIPS_ADD_BIAS, MS_CLIPS_SWIGLU };

// Bias-free layer norm of a row for each clip, at most 512 channels. Grid: [clips], 32 threads.
kernel void ms_clips_norm(
    device const MsClips& c [[buffer(0)]],
    device const float4* X [[buffer(1)]],
    device const float4* w [[buffer(2)]],
    device float4* Y [[buffer(3)]],
    constant int& D [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (c.done) return;
    const int wide = D >> 2;
    device const float4* x = X + size_t(row) * wide;
    float sum = 0.0f, squares = 0.0f;
    for (int i = int(lane); i < wide; i += 32) {
        const float4 v = x[i];
        sum += dot(v, float4(1.0f));
        squares += dot(v, v);
    }
    const float mean = simd_sum(sum) / float(D), inv = rsqrt(max(simd_sum(squares) / float(D) - mean * mean, 0.0f) + 1e-5f);
    for (int i = int(lane); i < wide; i += 32) Y[size_t(row) * wide + i] = (x[i] - mean) * inv * w[i];
}

// Y[clips, N] from X[clips, K] * W[N, K]^T with X in FP32 and W in FP16. MS_CLIPS_SWIGLU has 2 * N rows of W, the second half for the gates.
// These products are small: a few SIMD groups that each run along all channels would mostly wait for the memory, so P of them share a tile.
// Grid: [blocks of clips, blocks of outputs]. N is a multiple of 8 and K one of 8 * U.
template <int RM, int RN, int U, int P>
kernel void ms_clips_product(
    device const MsClips& c [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device const half* W [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant MsClipsProduct& p [[buffer(5)]],
    threadgroup float2* part [[threadgroup(0)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const bool gate = MS_CLIPS_END == MS_CLIPS_SWIGLU;
    const int m0 = int(at.x) * 8 * RM, n0 = int(at.y) * 8 * (gate ? 1 : RN);
    if (c.done || m0 >= c.count || n0 >= p.N) return;
    float2 sum[RM][RN];
    block_sums<RM, RN, U, P>(sum, X, W, c.count, p.N, p.K, m0, n0, gate, part, lane, sg);
    BLOCK_EACH(r, RM) {
        const int m = m0 + r * 8 + block_row(lane);
        if (r % P != int(sg) || m >= c.count) continue;
        BLOCK_EACH(n, gate ? 1 : RN) {
            const int j = n0 + n * 8 + block_col(lane);
            if (j >= p.N) continue;
            device float2* to = (device float2*)(Y + size_t(m) * p.N + j);
            float2 y = sum[r][n];
            if (gate) {
                const float2 g = sum[r][RN - 1] + *(device const float2*)(bias + p.N + j);
                y = g / (1.0f + exp(-g)) * (y + *(device const float2*)(bias + j));
            }
            if (MS_CLIPS_END == MS_CLIPS_ADD_BIAS) y += *(device const float2*)(bias + j);
            if (MS_CLIPS_END == MS_CLIPS_ADD || MS_CLIPS_END == MS_CLIPS_ADD_BIAS) y += *to;
            *to = y;
        }
    }
}
template [[host_name("ms_clips_product_1")]] kernel decltype(ms_clips_product<1, 2, 2, 4>) ms_clips_product<1, 2, 2, 4>;
template [[host_name("ms_clips_product_2")]] kernel decltype(ms_clips_product<2, 2, 2, 4>) ms_clips_product<2, 2, 2, 4>;

// Turns the queries and keys at p.pos and puts the keys and values into the caches [clip][head][position][hd]. qkv has 3 * D values a clip.
// Grid: [H, clips], 32 threads.
kernel void ms_clips_cache(
    device const MsClips& c [[buffer(0)]],
    device float* qkv [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    device float* K [[buffer(3)]],
    device float* V [[buffer(4)]],
    constant MsClipsCache& p [[buffer(5)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int d = int(lane) * 2; // a lane has a pair of channels
    if (c.ended[at.y] || d >= p.hd) return;
    device float2* q = (device float2*)(qkv + size_t(at.y) * 3 * p.D + int(at.x) * p.hd + d);
    device const float2* k = (device const float2*)((device const float*)q + p.D);
    const size_t to = ((size_t(at.y) * p.H + at.x) * p.cap + p.pos) * p.hd + d;
    float2 key = *k;
    if (d < p.rotary) {
        const float2 query = *q;
        float co;
        const float si = sincos(float(p.pos) * inv_freq[d >> 1], co);
        *q = float2(query.x * co - query.y * si, query.y * co + query.x * si);
        key = float2(key.x * co - key.y * si, key.y * co + key.x * si);
    }
    *(device float2*)(K + to) = key;
    *(device float2*)(V + to) = *(device const float2*)((device const float*)k + p.D);
}

// The best token of every clip in a share of the vocabulary; of equal logits the lowest. best is [share][32].
// Grid: [blocks of clips, shares]. Threadgroup memory: two times the sums of the P SIMD groups.
template <int RM, int RN, int U, int P>
kernel void ms_clips_pick(
    device const MsClips& c [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device const half* W [[buffer(2)]],
    device MsClipsBest* best [[buffer(3)]],
    constant MsClipsPick& p [[buffer(4)]],
    threadgroup float2* part [[threadgroup(0)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int m0 = int(at.x) * 8 * RM, from = int(at.y) * p.share, to = min(from + p.share, p.V);
    if (c.done || m0 >= c.count) return;
    float top[RM];
    int token[RM];
    BLOCK_EACH(r, RM) { top[r] = -FLT_MAX; token[r] = INT_MAX; }
    for (int n0 = from; n0 < to; n0 += 8 * RN) {
        float2 sum[RM][RN];
        // One SIMD group may still add up the parts of a tile while another writes its part of the next one, so these take turns.
        threadgroup float2* mine = part + (((n0 - from) / (8 * RN)) & 1) * P * RM * RN * 32;
        block_sums<RM, RN, U, P>(sum, X, W, c.count, p.V, p.K, m0, n0, false, mine, lane, sg);
        BLOCK_EACH(r, RM) BLOCK_EACH(n, RN) {
            if (r % P != int(sg)) continue;
            const int j = n0 + n * 8 + block_col(lane);
            if (j < p.V && sum[r][n].x > top[r]) { top[r] = sum[r][n].x; token[r] = j; }
            if (j + 1 < p.V && sum[r][n].y > top[r]) { top[r] = sum[r][n].y; token[r] = j + 1; }
        }
    }
    BLOCK_EACH(r, RM) {
        // Lanes that differ in the bits 0 and 3 have the same clip.
        for (ushort bit = 1; bit <= 8; bit *= 8) {
            const float v = simd_shuffle_xor(top[r], bit);
            const int t = simd_shuffle_xor(token[r], bit);
            if (v > top[r] || (v == top[r] && t < token[r])) { top[r] = v; token[r] = t; }
        }
        const int m = m0 + r * 8 + block_row(lane);
        if (r % P == int(sg) && block_col(lane) == 0 && m < c.count) best[size_t(at.y) * 32 + m] = { top[r], token[r] };
    }
}
template [[host_name("ms_clips_pick_1")]] kernel decltype(ms_clips_pick<1, 2, 2, 4>) ms_clips_pick<1, 2, 2, 4>;
template [[host_name("ms_clips_pick_4")]] kernel decltype(ms_clips_pick<4, 2, 2, 1>) ms_clips_pick<4, 2, 2, 1>;

// Gives every clip that goes on its best token. Grid: a single threadgroup of 32 SIMD groups, one for each clip.
kernel void ms_clips_step(
    device MsClips& c [[buffer(0)]],
    device const MsClipsBest* best [[buffer(1)]],
    device int* tokens [[buffer(2)]], // [clip][cap]
    constant MsClipsStep& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup int won[32];
    if (c.done) return;
    float top = -FLT_MAX;
    int token = INT_MAX;
    for (int i = int(lane); int(sg) < c.count && i < p.shares; i += 32) {
        const MsClipsBest b = best[size_t(i) * 32 + sg];
        if (b.value > top || (b.value == top && b.token < token)) { top = b.value; token = b.token; }
    }
    for (ushort bit = 1; bit < 32; bit *= 2) {
        const float v = simd_shuffle_xor(top, bit);
        const int t = simd_shuffle_xor(token, bit);
        if (v > top || (v == top && t < token)) { top = v; token = t; }
    }
    if (lane == 0) won[sg] = token == INT_MAX ? 0 : token;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    int going = 0;
    for (int i = 0; i < c.count; ++i) {
        if (c.ended[i]) continue;
        const int n = c.length[i];
        tokens[size_t(i) * p.cap + n] = c.token[i] = won[i];
        c.length[i] = n + 1;
        c.ended[i] = won[i] == p.eos || n + 1 >= p.max_tokens;
        going += c.ended[i] ? 0 : 1;
    }
    c.done = going == 0;
}
