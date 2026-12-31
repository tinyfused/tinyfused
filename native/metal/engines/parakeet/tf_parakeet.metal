// SPDX-License-Identifier: MIT
// tinyfused bare-Metal 4 Parakeet Ultra / TDT 0.6B v3 specialized kernels.
// Covers the entire pipeline on GPU with ZERO CPU-GPU syncs during encode & decode:
//   1. GPU Mel spectrogram (exact parakeet-mlx L1-mag^2 STFT + Slaney mel + per-feature norm)
//   2. GPU DwStridingSubsampling 8x (conv0, dw+pw x2, channel-major transpose)
//   3. GPU RelPositionalEncoding + O(T)-memory Fused RelPos FlashAttention
//   4. GPU Fused Depthwise Conv1d (k=9) + Folded BatchNorm + SiLU
//   5. GPU Zero-Sync Blank-Skipping TDT Decoder (2x640 LSTM + Joint + Argmax + Entropy Confidence)
//      supporting BF12 (7-bit mantissas, -25% DRAM BW), fp16, group-32 q8, and group-32 q4 decoder weights.

constant float PK_LOG2E     = 1.44269504088896340736f;
constant float PK_NEG_LARGE = -1.0e30f;

inline float pk_sigmoid(float x) {
    return 1.0f / (1.0f + fast::exp2(clamp(-x * PK_LOG2E, -115.0f, 115.0f)));
}
inline float pk_silu(float x) {
    return x * pk_sigmoid(x);
}

// --- 1. GPU Mel Spectrogram (exact parakeet-mlx audio.py parity) ---

struct MelParams {
    int n_samples;
    int n_frames;
    int win_len;    // 400
    int hop_len;    // 160
    int n_mels;     // 128
    float preemph;  // 0.97
};

inline float sample_preemph_reflect(device const float* x, int n_samples, float preemph, int idx_padded) {
    // idx_padded is in [0, n_samples + 512), where 256 is reflect pad on each side.
    int p = idx_padded - 256;
    if (p < 0) p = -p;
    else if (p >= n_samples) p = 2 * (n_samples - 1) - p;
    p = clamp(p, 0, n_samples - 1);
    float v = x[p];
    if (p > 0) v -= preemph * x[p - 1];
    return v;
}

// 1 threadgroup (256 threads) per mel frame: 512-pt radix-2 FFT + exact parakeet-mlx mag^2 + Slaney mel + log
kernel void pk_mel_stft(
    device const float* audio [[buffer(0)]],
    device const float* hann [[buffer(1)]],
    device const float* mel_fb [[buffer(2)]],  // [128, 257]
    device float* mel_raw [[buffer(3)]],       // [n_frames, 128]
    constant MelParams& p [[buffer(4)]],
    uint frame [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (int(frame) >= p.n_frames) return;
    threadgroup float re[512];
    threadgroup float im[512];

    // Load 512 samples (400 windowed + 112 zeros) with bit-reversal permutation for 512-pt FFT
    int base = int(frame) * p.hop_len;
    for (int pass = 0; pass < 2; ++pass) {
        int k = int(tid) + pass * 256;
        float val = 0.0f;
        if (k < p.win_len) {
            val = sample_preemph_reflect(audio, p.n_samples, p.preemph, base + k) * hann[k];
        }
        uint rev = reverse_bits(uint(k)) >> 23; // 9-bit reversal for N=512
        re[rev] = val;
        im[rev] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 9 radix-2 stages (256 butterflies per stage, 1 butterfly per thread)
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

        float r0 = re[i0], m0 = im[i0];
        float r1 = re[i1], m1 = im[i1];
        float tr = wr * r1 - wi * m1;
        float ti = wr * m1 + wi * r1;

        re[i0] = r0 + tr;
        im[i0] = m0 + ti;
        re[i1] = r0 - tr;
        im[i1] = m0 - ti;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store parakeet-mlx power spectrum: (|re| + |im|)^2 into re[0..256]
    {
        float a = fabs(re[tid]) + fabs(im[tid]);
        im[tid] = a * a; // reuse im[0..256] as power spectrum
        if (tid == 0) {
            float a256 = fabs(re[256]) + fabs(im[256]);
            im[256] = a256 * a256;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads compute 128 mel bins
    if (int(tid) < p.n_mels) {
        device const float* fb = mel_fb + int(tid) * 257;
        float acc = 0.0f;
        for (int k = 0; k < 257; ++k) {
            acc += fb[k] * im[k];
        }
        mel_raw[int(frame) * p.n_mels + int(tid)] = log(acc + 1e-5f);
    }
}

// Per-feature normalization across time: 1 threadgroup (256 threads) per mel bin
kernel void pk_mel_norm(
    device const float* mel_raw [[buffer(0)]],
    device float* mel_norm [[buffer(1)]],
    constant MelParams& p [[buffer(2)]],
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
        s_mean[0] = tot / float(T);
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
        s_sq[0] = 1.0f / (sqrt(tot / float(T)) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = s_sq[0];
    for (int t = int(tid); t < T; t += int(tpg)) {
        mel_norm[t * M + int(m)] = (mel_raw[t * M + int(m)] - mean) * inv_std;
    }
}

// --- 2. GPU DwStridingSubsampling 8x ---

struct SubConvParams {
    int T_in, F_in;
    int T_out, F_out;
    int C;
};

// Conv0: [T_in, F_in] f32 -> [T_out, F_out, 256] half, 3x3 stride 2 pad 1 + ReLU
kernel void pk_sub_conv0(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],  // [256, 9]
    device const float* b [[buffer(2)]],  // [256]
    device half* y [[buffer(3)]],         // [T_out, F_out, 256]
    constant SubConvParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]) // x=c, y=f_out, z=t_out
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

// Depthwise 3x3 stride 2 pad 1: [T_in, F_in, 256] half -> [T_out, F_out, 256] half
kernel void pk_sub_dw(
    device const half* x [[buffer(0)]],
    device const float* w [[buffer(1)]],  // [256, 9]
    device const float* b [[buffer(2)]],  // [256]
    device half* y [[buffer(3)]],         // [T_out, F_out, 256]
    constant SubConvParams& p [[buffer(4)]],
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

// Transpose [T, F=16, C=256] -> [T, C=256, F=16] = [T, 4096]
kernel void pk_sub_transpose(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant SubConvParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) // x=c, y=f, z=t
{
    int c = int(gid.x), f = int(gid.y), t = int(gid.z);
    if (c >= p.C || f >= p.F_out || t >= p.T_out) return;
    dst[(t * p.C + c) * p.F_out + f] = src[(t * p.F_out + f) * p.C + c];
}

// --- 3. GPU RelPositionalEncoding & O(T)-memory Fused RelPos FlashAttention ---

struct RelPosParams {
    int T;
    int D;
};

// Generates pos_emb[2*T - 1, D] in half (matches parakeet_mlx RelPositionalEncoding)
kernel void pk_rel_pos_emb(
    device half* pos_emb [[buffer(0)]],
    constant RelPosParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]) // x = pair idx [0..D/2), y = pos row [0..2T-1)
{
    int pair = int(gid.x);
    int row = int(gid.y);
    int L = 2 * p.T - 1;
    if (pair >= p.D / 2 || row >= L) return;
    float pos = float((p.T - 1) - row);
    float div = exp(float(2 * pair) * (-9.210340371976184f / float(p.D)));
    float ang = pos * div;
    pos_emb[row * p.D + 2 * pair]     = half(sin(ang));
    pos_emb[row * p.D + 2 * pair + 1] = half(cos(ang));
}

struct AttnParams {
    int T;
    int H;      // 8
    int Dh;     // 128
    float scale; // 1 / sqrt(128)
    int ac_stride; // elements per row in AC (aligned for MPS)
    int bd_stride; // elements per row in BD (aligned for MPS)
};

struct DwConvParams {
    int T;
    int D; // 1024
};

// O(T)-memory High-Reuse simdgroup_matrix RelPos FlashAttention-2!
//   BQ=32, BK=32, BP=64, Dh=128, 4 SGs (128 threads), 28.8 KB TG SRAM (<=32 KB):
//   - Cuts K & V DRAM reads 2x (59 passes vs 118 at T=1875) and P DRAM reads 1.5x!
//   - Full K[32,128] and V[32,128] loaded in ONE shot (zero dk-split!), exact Qu/Qv parity!
//   - o_acc is rescaled by a diagonal matrix, only on tiles with a new max
//   Grid: ((T + 31) / 32, 8, 1), TG: (128, 1, 1)
kernel void pk_relpos_flash_attn(
    device const half* QKV [[buffer(0)]],
    device const half* P [[buffer(1)]],
    device const float* bias_u [[buffer(2)]],
    device const float* bias_v [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant AttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = q_block (32 rows/TG), y = head
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int BQ = 32;
    constexpr int BK = 32;
    constexpr int BP = 64;         // covers BQ + BK - 1 = 63 rows of P
    constexpr int STRIDE_Q  = 136; // 128 + 8 pad (16B aligned, bank-conflict free)
    constexpr int STRIDE_DK = 72;  // 64  + 8 pad (16B aligned, bank-conflict free)

    int h = int(tgid.y);
    int i0 = int(tgid.x) * BQ;
    int T = p.T;
    if (h >= p.H || i0 >= T) return;

    int D = p.H * p.Dh;      // 1024
    int stride_qkv = 3 * D;  // 3072
    int h_off = h * p.Dh;
    int Lpos = 2 * T - 1;
    float scale_log2 = p.scale * PK_LOG2E;

    // 28,800 bytes total TG SRAM (<= 32 KB; 4 SGs = 128 threads/TG -> full 4 SGs/core!)
    // sTile (9,216 B = 4,608 halfs = 2,304 floats) is reused across:
    //   1) Full K[32, 128] (32 * 136 half = 8,704 B)
    //   2) Half P[64,  64] (64 *  72 half = 9,216 B)
    //   3) sAC[32, 32] f32 (0..4095 B) + sBD[32, 40] f32 (4096..9215 B)
    //   4) 2-batch o_acc rescale scratch (4 SGs x 512 f32 = 8,192 B)
    //   5) Full V[32, 128] (32 * 136 half = 8,704 B) — sProb is separate (zero overlap!)
    alignas(16) threadgroup half  sQu[BQ * STRIDE_Q];    // 8,704 B
    alignas(16) threadgroup half  sQv[BQ * STRIDE_Q];    // 8,704 B
    alignas(16) threadgroup half  sTile[BP * STRIDE_DK]; // 9,216 B
    alignas(16) threadgroup half  sProb[BQ * BK];        // 2,048 B
    alignas(16) threadgroup float sAlpha[BQ];            //   128 B

    int d4 = int(lane) * 4;
    float4 bu = *(device const float4*)(bias_u + h_off + d4);
    float4 bv = *(device const float4*)(bias_v + h_off + d4);

    // Load Qu = Q + u and Qv = Q + v ONCE (32 rows / 4 SGs = 8 rows/SG, coalesced 256B/row!)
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
    for (int r = 0; r < 8; ++r) { m_row[r] = PK_NEG_LARGE; l_row[r] = 0.0f; }

    device const half* K_base = QKV + D + h_off;
    device const half* V_base = QKV + 2 * D + h_off;
    device const half* P_base = P + h_off;

    threadgroup float* sAC = (threadgroup float*)sTile;        // [32, 32] f32 -> bytes 0..4095
    threadgroup float* sBD = (threadgroup float*)sTile + 1024; // [32, 40] f32 -> bytes 4096..9215
    int p_sg_row0 = (3 - int(sgid)) * 8;                       // sgid 0..3 -> P rows 24, 16, 8, 0

    for (int j0 = 0; j0 < T; j0 += BK) {
        simdgroup_float8x8 ac[4];
        simdgroup_float8x8 bd[5];
        for (int n = 0; n < 4; ++n) ac[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int n = 0; n < 5; ++n) bd[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        // 1. Load FULL K[32, 128] in ONE shot (8 rows/SG = 8 coalesced half4 loads/thread!)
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

        // 2. Load P[64, 128] in two dk=64 halves (64 * 16 = 1024 half4s -> 8 half4 loads/thread!)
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

        // 3. Store AC & BD into sTile, run 1-lane-per-key online softmax with fast::exp2 -> sProb!
        for (int n = 0; n < 4; ++n) simdgroup_store(ac[n], sAC + int(sgid) * 256 + n * 8, 32);
        for (int n = 0; n < 5; ++n) simdgroup_store(bd[n], sBD + int(sgid) * 320 + n * 8, 40);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool need_rescale = false;
        float alpha_r[8];
        int c = int(lane);
        bool valid_c = (j0 + c < T);
        for (int r_sg = 0; r_sg < 8; ++r_sg) {
            int row = int(sgid) * 8 + r_sg;
            float s = valid_c ? ((sAC[row * 32 + c] + sBD[row * 40 + c + (7 - r_sg)]) * scale_log2) : PK_NEG_LARGE;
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

        // 4. Load FULL V[32, 128] in ONE shot (8 rows/SG = 8 coalesced half4 loads/thread!)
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

    // 5. Finalize O * (1 / l_row) in 2 batches of 8 tiles with coalesced half4 stores!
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

// --- Fast MPS-assisted encoder helpers (zero extra memory trips!) ---

kernel void pk_silu_inplace_f16(
    device half4* x [[buffer(0)]],
    constant int& n4 [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= n4) return;
    float4 v = float4(x[gid]);
    x[gid] = half4(v / (1.0f + fast::exp2(clamp(-v * PK_LOG2E, -115.0f, 115.0f))));
}

kernel void pk_glu_f16(
    device const half* src [[buffer(0)]], // [T, 2048]
    device half* dst [[buffer(1)]],       // [T, 1024]
    constant DwConvParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) // x = c4 [0..256), y = t [0..T)
{
    int c4 = int(gid.x) * 4, t = int(gid.y);
    if (c4 >= p.D || t >= p.T) return;
    float4 a = float4(*(device const half4*)(src + t * (2 * p.D) + c4));
    float4 b = float4(*(device const half4*)(src + t * (2 * p.D) + p.D + c4));
    *(device half4*)(dst + t * p.D + c4) = half4(a / (1.0f + fast::exp2(clamp(-b * PK_LOG2E, -115.0f, 115.0f))));
}

kernel void pk_add_bias_f32(
    device float* x [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant NormParams& p [[buffer(2)]], // M=rows, D=cols
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), r = int(gid.y);
    if (c < p.D && r < p.M) x[r * p.D + c] += b[c];
}

// Split QKV[T, 3072] into contiguous [8, T, 128] buffers Qu(Q+u), Qv(Q+v), Kh, Vh
kernel void pk_qkv_prep_heads(
    device const half* QKV [[buffer(0)]],
    device const float* bias_u [[buffer(1)]],
    device const float* bias_v [[buffer(2)]],
    device half* Qu [[buffer(3)]],
    device half* Qv [[buffer(4)]],
    device half* Kh [[buffer(5)]],
    device half* Vh [[buffer(6)]],
    constant AttnParams& p [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]) // x = d4 [0..32), y = t [0..T), z = h [0..8)
{
    int d4 = int(gid.x) * 4, t = int(gid.y), h = int(gid.z);
    if (d4 >= p.Dh || t >= p.T || h >= p.H) return;
    int D = p.H * p.Dh;
    int h_off = h * p.Dh + d4;
    int src_base = t * 3 * D + h_off;
    int dst_off = (h * p.T + t) * p.Dh + d4;

    float4 q = float4(*(device const half4*)(QKV + src_base));
    float4 bu = *(device const float4*)(bias_u + h_off);
    float4 bv = *(device const float4*)(bias_v + h_off);
    *(device half4*)(Qu + dst_off) = half4(q + bu);
    *(device half4*)(Qv + dst_off) = half4(q + bv);
    *(device half4*)(Kh + dst_off) = *(device const half4*)(QKV + src_base + D);
    *(device half4*)(Vh + dst_off) = *(device const half4*)(QKV + src_base + 2 * D);
}

// Transpose P[Lpos, 1024] -> Ph[8, Lpos, 128]
kernel void pk_pos_to_heads(
    device const half* P [[buffer(0)]],
    device half* Ph [[buffer(1)]],
    constant RelPosParams& p [[buffer(2)]], // T = Lpos, D = 1024
    uint3 gid [[thread_position_in_grid]])  // x = d4 [0..32), y = row [0..Lpos), z = h [0..8)
{
    int d4 = int(gid.x) * 4, row = int(gid.y), h = int(gid.z);
    if (d4 >= 128 || row >= p.T || h >= 8) return;
    *(device half4*)(Ph + (h * p.T + row) * 128 + d4) =
        *(device const half4*)(P + row * 1024 + h * 128 + d4);
}

// Slice cached P_cache_h[8, kPrePosLen, 128] -> contiguous Ph[8, Lpos, 128] (3.5 us/layer, 100% MPS-aligned!)
struct PosSliceParams { int Lpos, cache_len, row_off; };
kernel void pk_pos_cache_slice(
    device const half* cache_h [[buffer(0)]],
    device half* Ph [[buffer(1)]],
    constant PosSliceParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) // x = d4 [0..32), y = row [0..Lpos), z = h [0..8)
{
    int d4 = int(gid.x) * 4, row = int(gid.y), h = int(gid.z);
    if (d4 >= 128 || row >= p.Lpos || h >= 8) return;
    *(device half4*)(Ph + (h * p.Lpos + row) * 128 + d4) =
        *(device const half4*)(cache_h + (h * p.cache_len + p.row_off + row) * 128 + d4);
}

// Single-encoder simdgroup_matrix Batched RelPos Attention GEMMs (ZERO MPS encoder switches!)
struct BatchedGemmParams {
    int M, N, K;
    int a_stride;     // elements per row of A
    int b_stride;     // elements per row of B
    int b_mat_rows;   // rows per head in B (supports direct P_cache slice with ZERO copy!)
    int b_row_off;    // starting row offset inside each head of B
    int c_stride;     // elements per row of C
    float alpha;
};

// C[h, M, N] = alpha * A[h, M, K] @ B[h, b_row_off + 0..N, K]^T   (BM=32, BN=32, BK=32, 128t)
kernel void pk_batched_gemm_nt(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    constant BatchedGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]], // x=n_blk, y=m_blk, z=head
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    constexpr int BM = 32, BN = 32, BK = 32, STRIDE = 40;
    int h = int(tgid.z);
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    if (m0 >= p.M || n0 >= p.N || h >= 8) return;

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

// Flat-output Batched AV: Out[M, 8*128] = A[h, M, K] @ B[h, K, 128] (eliminates heads_to_flat!)
// Requires a_stride = (K+3)&~3 with zeroed tail in [K..a_stride) and N=128.
kernel void pk_batched_gemm_nn_flat(
    device const half* A [[buffer(0)]],   // [8, T, a_stride]
    device const half* B [[buffer(1)]],   // [8, T, 128]
    device half* Out [[buffer(2)]],       // [T, 1024]
    constant BatchedGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]], // x=n_blk [0..4), y=m_blk, z=head [0..8)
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
                if (gm < p.M && gn < p.N) Out[gm * 1024 + h * 128 + gn] = half(myOut[p64]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Fused RelShift + Softmax in-place on AC[8, T, ac_stride] using BD[8, T, bd_stride]!
// Register-cached single-read path for T <= 2048 (3x fewer DRAM reads + 1x fast::exp2 instead of 2x exp)!
// Also zeros padding columns [T..ac_stride) so pk_batched_gemm_nn_flat can use safe half4 loads!
kernel void pk_relpos_softmax_inplace(
    device half* AC [[buffer(0)]],       // [8, T, ac_stride]
    device const half* BD [[buffer(1)]], // [8, T, bd_stride]
    constant AttnParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = i [0..T), y = h [0..8)
    uint tid [[thread_index_in_threadgroup]],
    uint2 tpg2 [[threads_per_threadgroup]])
{
    int i = int(tgid.x), h = int(tgid.y), T = p.T;
    if (i >= T || h >= p.H) return;
    uint tpg = tpg2.x;
    int p_shift = (T - 1) - i;
    device half* ac_row = AC + (size_t)(h * T + i) * p.ac_stride;
    device const half* bd_row = BD + (size_t)(h * T + i) * p.bd_stride;

    threadgroup float s_mx[32], s_sum[32];

    if (T <= int(tpg) * 8) {
        // Fast single-read register-cached path (covers all T <= 2048 with tpg=256!)
        float sv[8];
        int cnt = 0;
        float mx = PK_NEG_LARGE;
        for (int j = int(tid); j < T; j += int(tpg)) {
            float s = float(ac_row[j]) + float(bd_row[j + p_shift]);
            sv[cnt++] = s;
            mx = max(mx, s);
        }
        mx = simd_max(mx);
        if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float g = PK_NEG_LARGE;
            for (uint k = 0; k < (tpg >> 5); ++k) g = max(g, s_mx[k]);
            s_mx[0] = g;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmax = s_mx[0];

        float sum = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            float e = fast::exp2(clamp((sv[k] - gmax) * PK_LOG2E, -115.0f, 0.0f));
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
        float mx = PK_NEG_LARGE;
        for (int j = int(tid); j < T; j += int(tpg)) {
            float s = float(ac_row[j]) + float(bd_row[j + p_shift]);
            mx = max(mx, s);
        }
        mx = simd_max(mx);
        if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float g = PK_NEG_LARGE;
            for (uint k = 0; k < (tpg >> 5); ++k) g = max(g, s_mx[k]);
            s_mx[0] = g;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmax = s_mx[0];

        float sum = 0.0f;
        for (int j = int(tid); j < T; j += int(tpg)) {
            float s = float(ac_row[j]) + float(bd_row[j + p_shift]);
            sum += fast::exp2(clamp((s - gmax) * PK_LOG2E, -115.0f, 0.0f));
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
            ac_row[j] = half(fast::exp2(clamp((s - gmax) * PK_LOG2E, -115.0f, 0.0f)) * inv_z);
        }
    }
    if (int(tid) < p.ac_stride - T) {
        ac_row[T + int(tid)] = half(0.0h);
    }
}

// Transpose Oh[8, T, 128] -> Out[T, 1024]
kernel void pk_heads_to_flat(
    device const half* Oh [[buffer(0)]],
    device half* Out [[buffer(1)]],
    constant AttnParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) // x = d4 [0..32), y = t [0..T), z = h [0..8)
{
    int d4 = int(gid.x) * 4, t = int(gid.y), h = int(gid.z);
    if (d4 >= p.Dh || t >= p.T || h >= p.H) return;
    *(device half4*)(Out + t * 1024 + h * 128 + d4) =
        *(device const half4*)(Oh + (h * p.T + t) * 128 + d4);
}

// --- 4. GPU Fused Depthwise Conv1d (k=9) + Folded BatchNorm + SiLU ---

kernel void pk_dwconv1d_k9_silu(
    device const half* x [[buffer(0)]],      // [T, D]
    device const float* dw_w [[buffer(1)]],  // [D, 9] (BN-folded)
    device const float* dw_b [[buffer(2)]],  // [D]    (BN-folded)
    device half* y [[buffer(3)]],            // [T, D]
    constant DwConvParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])   // x = c, y = t
{
    int c = int(gid.x), t = int(gid.y);
    if (c >= p.D || t >= p.T) return;
    device const float* wc = dw_w + c * 9;
    float acc = dw_b[c];
    for (int k = 0; k < 9; ++k) {
        int ti = t + k - 4;
        if (ti >= 0 && ti < p.T) {
            acc += float(x[ti * p.D + c]) * wc[k];
        }
    }
    y[t * p.D + c] = half(pk_silu(acc));
}

// --- 5. GPU Zero-Sync Blank-Skipping TDT Decoder (BF12 / FP16 / Q8 / Q4) ---

struct TdtState {
    int t;
    int T;
    int last_token;   // -1 initially (zero embed), else [0..8191]
    int new_symbols;
    int max_symbols;  // 10
    int need_lstm;    // 1 when LSTM+pred must run, 0 on blank-skip!
    int n_emitted;
    int max_out;
    int done;
    int quant_mode;   // 0 = fp16 (or bf12), 1 = q8_g32, 2 = q4_g32
};

// BF12 packer & unpacker (matches tfmetal::pack_bf12_pool ABI)
struct PkBf12PackParams {
    int N, K, esc_cap, pad0;
};

struct PkBf12RawEsc {
    int row;
    ushort col;
    ushort val_bits;
};

struct PkTdtBf12Params {
    int layer_idx;
    int n_esc;
    float scale;
    int pad0;
};

inline void pk_pack_bf12_pair(
    ushort2 w, int row, int col0, int esc_cap,
    device uchar* W_hi8, device uchar* W_lo4,
    device atomic_uint* esc_cnt, device PkBf12RawEsc* esc_raw,
    uint gid)
{
    uchar hi0, lo0, hi1, lo1;
    {
        uint h32 = uint(w.x);
        uint exp = (h32 >> 10) & 0x1Fu;
        uint rb  = 3u + ((h32 >> 3) & 1u);
        uint hr  = (h32 + rb) & ~7u;
        uint hre = (hr >> 10) & 0x1Fu;
        if (exp >= 16u || hre >= 16u) {
            uint slot = atomic_fetch_add_explicit(esc_cnt, 1u, memory_order_relaxed);
            if (int(slot) < esc_cap) esc_raw[slot] = { row, ushort(col0), w.x };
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
            if (int(slot) < esc_cap) esc_raw[slot] = { row, ushort(col0 + 1), w.y };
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

kernel void pk_pack_bf12(
    device const ushort* src      [[buffer(0)]],
    device uchar*        W_hi8    [[buffer(1)]],
    device uchar*        W_lo4    [[buffer(2)]],
    device atomic_uint*  esc_cnt  [[buffer(3)]],
    device PkBf12RawEsc* esc_raw  [[buffer(4)]],
    constant PkBf12PackParams& p  [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int K2 = p.K >> 1;
    uint total = uint(p.N) * uint(K2);
    if (gid >= total) return;

    int row = int(gid) / K2;
    int col0 = (int(gid) - row * K2) << 1;
    ushort2 w = *(device const ushort2*)(src + (size_t)gid * 2);
    pk_pack_bf12_pair(w, row, col0, p.esc_cap, W_hi8, W_lo4, esc_cnt, esc_raw, gid);
}

// Power-of-2 exponent-shifted BF12 packer (scale = 1/16 -> covers |w| < 32.0 with ZERO escapes on lstm1 & joint.out!)
kernel void pk_pack_bf12_s4(
    device const ushort* src      [[buffer(0)]],
    device uchar*        W_hi8    [[buffer(1)]],
    device uchar*        W_lo4    [[buffer(2)]],
    device atomic_uint*  esc_cnt  [[buffer(3)]],
    device PkBf12RawEsc* esc_raw  [[buffer(4)]],
    constant PkBf12PackParams& p  [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int K2 = p.K >> 1;
    uint total = uint(p.N) * uint(K2);
    if (gid >= total) return;

    int row = int(gid) / K2;
    int col0 = (int(gid) - row * K2) << 1;
    ushort2 w_raw = *(device const ushort2*)(src + (size_t)gid * 2);
    ushort2 w = as_type<ushort2>(half2(float2(as_type<half2>(w_raw)) * 0.0625f));
    pk_pack_bf12_pair(w, row, col0, p.esc_cap, W_hi8, W_lo4, esc_cnt, esc_raw, gid);
}

inline float4 pk_unpack_bf12_x4(uchar4 hi, ushort lo16) {
    ushort4 h    = ushort4(hi);
    ushort4 nib  = ushort4(lo16 & 0xFu, (lo16 >> 4) & 0xFu, (lo16 >> 8) & 0xFu, (lo16 >> 12) & 0xFu);
    ushort4 bits = ((h & 0x80u) << 8) | ((h & 0x7Fu) << 7) | (nib << 3);
    return float4(as_type<half4>(bits));
}

// Compute 4 LSTM units (16 rows = 4 units x 4 gates) per TG, truly sharing xh[1280] in registers across all 4 rows!
// Dispatched with 160 TGs x 128 threads (4 simdgroups -> 4 gates for unit u0..u0+3)
kernel void pk_tdt_lstm_fused(
    device const TdtState* st [[buffer(0)]],
    device const half* embed [[buffer(1)]],
    device const float* x_in [[buffer(2)]],
    device const float* h_prev [[buffer(3)]],
    device const float* c_prev [[buffer(4)]],
    device const void* Wxh [[buffer(5)]],
    device const half* Sxh [[buffer(6)]],
    device const float* bias [[buffer(7)]],
    device float* h_cand [[buffer(8)]],
    device float* c_cand [[buffer(9)]],
    constant int& layer_idx [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done || !st->need_lstm) return;
    int u0 = int(tgid) * 4;
    if (u0 >= 640) return;

    alignas(16) threadgroup float xh[1280];
    int tok = st->last_token;
    for (int k = int(tid); k < 640; k += 128) {
        xh[k] = (layer_idx == 0) ? ((tok < 0) ? 0.0f : float(embed[tok * 640 + k])) : x_in[k];
        xh[640 + k] = h_prev[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each simdgroup sgid computes gate sgid (0=i, 1=f, 2=g, 3=o) for all 4 units u0..u0+3 sharing xh in registers!
    int r0 = int(sgid) * 640 + u0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int qm = st->quant_mode;

    if (qm == 0) {
        device const half* w0 = (device const half*)Wxh + (size_t)r0 * 1280;
        for (int k = int(lane) * 8; k < 1280; k += 256) {
            float4 xlo = *(threadgroup const float4*)(xh + k);
            float4 xhi = *(threadgroup const float4*)(xh + k + 4);
            uint4 u0v = *(device const uint4*)(w0 + k);
            uint4 u1v = *(device const uint4*)(w0 + 1280 + k);
            uint4 u2v = *(device const uint4*)(w0 + 2560 + k);
            uint4 u3v = *(device const uint4*)(w0 + 3840 + k);
            a0 += dot(float4(as_type<half4>(u0v.xy)), xlo) + dot(float4(as_type<half4>(u0v.zw)), xhi);
            a1 += dot(float4(as_type<half4>(u1v.xy)), xlo) + dot(float4(as_type<half4>(u1v.zw)), xhi);
            a2 += dot(float4(as_type<half4>(u2v.xy)), xlo) + dot(float4(as_type<half4>(u2v.zw)), xhi);
            a3 += dot(float4(as_type<half4>(u3v.xy)), xlo) + dot(float4(as_type<half4>(u3v.zw)), xhi);
        }
    } else if (qm == 1) {
        device const char* w0 = (device const char*)Wxh + (size_t)r0 * 1280;
        device const half* s0 = Sxh + (size_t)r0 * 40;
        for (int k = int(lane) * 8; k < 1280; k += 256) {
            int g = k >> 5;
            float4 xlo = *(threadgroup const float4*)(xh + k);
            float4 xhi = *(threadgroup const float4*)(xh + k + 4);
            uint2 q0 = *(device const uint2*)(w0 + k);
            uint2 q1 = *(device const uint2*)(w0 + 1280 + k);
            uint2 q2 = *(device const uint2*)(w0 + 2560 + k);
            uint2 q3 = *(device const uint2*)(w0 + 3840 + k);
            a0 += float(s0[g])       * (dot(float4(as_type<char4>(q0.x)), xlo) + dot(float4(as_type<char4>(q0.y)), xhi));
            a1 += float(s0[40 + g])  * (dot(float4(as_type<char4>(q1.x)), xlo) + dot(float4(as_type<char4>(q1.y)), xhi));
            a2 += float(s0[80 + g])  * (dot(float4(as_type<char4>(q2.x)), xlo) + dot(float4(as_type<char4>(q2.y)), xhi));
            a3 += float(s0[120 + g]) * (dot(float4(as_type<char4>(q3.x)), xlo) + dot(float4(as_type<char4>(q3.y)), xhi));
        }
    } else {
        device const uchar* w0 = (device const uchar*)Wxh + (size_t)r0 * 640;
        device const half* s0 = Sxh + (size_t)r0 * 40;
        int g_in_chunk = int(lane >> 3);
        int k4_in_g    = int(lane & 7) << 2;
        for (int ch = 0; ch < 10; ++ch) {
            int g = (ch << 2) + g_in_chunk;
            int k = (g << 5) + k4_in_g;
            int kb = k >> 1;
            float4 xv = *(threadgroup const float4*)(xh + k);
            { uchar2 pb = *(device const uchar2*)(w0 + kb);        a0 += float(s0[g])       * dot(float4(int(pb.x & 15) - 8, int(pb.x >> 4) - 8, int(pb.y & 15) - 8, int(pb.y >> 4) - 8), xv); }
            { uchar2 pb = *(device const uchar2*)(w0 + 640 + kb);  a1 += float(s0[40 + g])  * dot(float4(int(pb.x & 15) - 8, int(pb.x >> 4) - 8, int(pb.y & 15) - 8, int(pb.y >> 4) - 8), xv); }
            { uchar2 pb = *(device const uchar2*)(w0 + 1280 + kb); a2 += float(s0[80 + g])  * dot(float4(int(pb.x & 15) - 8, int(pb.x >> 4) - 8, int(pb.y & 15) - 8, int(pb.y >> 4) - 8), xv); }
            { uchar2 pb = *(device const uchar2*)(w0 + 1920 + kb); a3 += float(s0[120 + g]) * dot(float4(int(pb.x & 15) - 8, int(pb.x >> 4) - 8, int(pb.y & 15) - 8, int(pb.y >> 4) - 8), xv); }
        }
    }

    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);

    threadgroup float gates[4][4]; // [du][gate]
    if (lane == 0) {
        gates[0][sgid] = bias[r0 + 0] + a0;
        gates[1][sgid] = bias[r0 + 1] + a1;
        gates[2][sgid] = bias[r0 + 2] + a2;
        gates[3][sgid] = bias[r0 + 3] + a3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 4) {
        int u = u0 + int(tid);
        float gi = pk_sigmoid(gates[tid][0]);
        float gf = pk_sigmoid(gates[tid][1]);
        float gg = tf_tanh(gates[tid][2]);
        float go = pk_sigmoid(gates[tid][3]);
        float c_new = gf * c_prev[u] + gi * gg;
        c_cand[u] = c_new;
        h_cand[u] = go * tf_tanh(c_new);
    }
}

// BF12 2-plane + CSR escape list LSTM kernel (K=1280 = 2*512 + 256, zero tail!)
kernel void pk_tdt_lstm_fused_bf12(
    device const TdtState* st       [[buffer(0)]],
    device const half* embed        [[buffer(1)]],
    device const float* x_in        [[buffer(2)]],
    device const float* h_prev      [[buffer(3)]],
    device const float* c_prev      [[buffer(4)]],
    device const uchar* W_hi8       [[buffer(5)]],
    device const uchar* W_lo4       [[buffer(6)]],
    device const int* esc_ptr       [[buffer(7)]],
    device const ushort* esc_col    [[buffer(8)]],
    device const half* esc_val      [[buffer(9)]],
    device const float* bias        [[buffer(10)]],
    device float* h_cand            [[buffer(11)]],
    device float* c_cand            [[buffer(12)]],
    constant PkTdtBf12Params& p     [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done || !st->need_lstm) return;
    int u0 = int(tgid) * 4;
    if (u0 >= 640) return;

    alignas(16) threadgroup float xh[1280];
    int tok = st->last_token;
    for (int k = int(tid); k < 640; k += 128) {
        xh[k] = (p.layer_idx == 0) ? ((tok < 0) ? 0.0f : float(embed[tok * 640 + k])) : x_in[k];
        xh[640 + k] = h_prev[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = int(sgid) * 640 + u0;
    device const uchar* wh0 = W_hi8 + (size_t)r0 * 1280;
    device const uchar* wl0 = W_lo4 + (size_t)r0 * 640;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int gk = int(lane) * 16; gk < 1024; gk += 512) {
        threadgroup const float* xp = xh + gk;
        float4 xq0 = *(threadgroup const float4*)(xp);
        float4 xq1 = *(threadgroup const float4*)(xp + 4);
        float4 xq2 = *(threadgroup const float4*)(xp + 8);
        float4 xq3 = *(threadgroup const float4*)(xp + 12);
        int gk2 = gk >> 1;
        { uint4 h = *(device const uint4*)(wh0 + gk);        uint2 l = *(device const uint2*)(wl0 + gk2);
          a0 += dot(pk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),     xq1)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),     xq3); }
        { uint4 h = *(device const uint4*)(wh0 + 1280 + gk); uint2 l = *(device const uint2*)(wl0 + 640 + gk2);
          a1 += dot(pk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),     xq1)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),     xq3); }
        { uint4 h = *(device const uint4*)(wh0 + 2560 + gk); uint2 l = *(device const uint2*)(wl0 + 1280 + gk2);
          a2 += dot(pk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),     xq1)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),     xq3); }
        { uint4 h = *(device const uint4*)(wh0 + 3840 + gk); uint2 l = *(device const uint2*)(wl0 + 1920 + gk2);
          a3 += dot(pk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),     xq1)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),     xq3); }
    }
    {
        int gk = 1024 + int(lane) * 8;
        int gk2 = gk >> 1;
        float4 xlo = *(threadgroup const float4*)(xh + gk);
        float4 xhi = *(threadgroup const float4*)(xh + gk + 4);
        { uint2 h = *(device const uint2*)(wh0 + gk);        uint l = *(device const uint*)(wl0 + gk2);
          a0 += dot(pk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l & 0xFFFFu)), xlo)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l >> 16)),     xhi); }
        { uint2 h = *(device const uint2*)(wh0 + 1280 + gk); uint l = *(device const uint*)(wl0 + 640 + gk2);
          a1 += dot(pk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l & 0xFFFFu)), xlo)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l >> 16)),     xhi); }
        { uint2 h = *(device const uint2*)(wh0 + 2560 + gk); uint l = *(device const uint*)(wl0 + 1280 + gk2);
          a2 += dot(pk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l & 0xFFFFu)), xlo)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l >> 16)),     xhi); }
        { uint2 h = *(device const uint2*)(wh0 + 3840 + gk); uint l = *(device const uint*)(wl0 + 1920 + gk2);
          a3 += dot(pk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l & 0xFFFFu)), xlo)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l >> 16)),     xhi); }
    }

    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);

    threadgroup float gates[4][4];
    if (lane == 0) {
        if (p.n_esc != 0) {
            for (int e = esc_ptr[r0 + 0], ee = esc_ptr[r0 + 1]; e < ee; ++e) a0 += float(esc_val[e]) * xh[esc_col[e]];
            for (int e = esc_ptr[r0 + 1], ee = esc_ptr[r0 + 2]; e < ee; ++e) a1 += float(esc_val[e]) * xh[esc_col[e]];
            for (int e = esc_ptr[r0 + 2], ee = esc_ptr[r0 + 3]; e < ee; ++e) a2 += float(esc_val[e]) * xh[esc_col[e]];
            for (int e = esc_ptr[r0 + 3], ee = esc_ptr[r0 + 4]; e < ee; ++e) a3 += float(esc_val[e]) * xh[esc_col[e]];
        }
        gates[0][sgid] = fma(a0, p.scale, bias[r0 + 0]);
        gates[1][sgid] = fma(a1, p.scale, bias[r0 + 1]);
        gates[2][sgid] = fma(a2, p.scale, bias[r0 + 2]);
        gates[3][sgid] = fma(a3, p.scale, bias[r0 + 3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 4) {
        int u = u0 + int(tid);
        float gi = pk_sigmoid(gates[tid][0]);
        float gf = pk_sigmoid(gates[tid][1]);
        float gg = tf_tanh(gates[tid][2]);
        float go = pk_sigmoid(gates[tid][3]);
        float c_new = gf * c_prev[u] + gi * gg;
        c_cand[u] = c_new;
        h_cand[u] = go * tf_tanh(c_new);
    }
}

// Compute pred_proj[640]: 40 TGs x 128 threads (4 SGs x 4 rows = 16 rows/TG), sharing hs[640] in registers!
kernel void pk_tdt_pred_proj(
    device const TdtState* st [[buffer(0)]],
    device const float* h1_cand [[buffer(1)]],
    device const void* Wp [[buffer(2)]],
    device const half* Sp [[buffer(3)]],
    device const float* bp [[buffer(4)]],
    device float* pred_proj [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done || !st->need_lstm) return;
    int r0 = int(tgid) * 16 + int(sgid) * 4;

    alignas(16) threadgroup float hs[640];
    for (int k = int(tid); k < 640; k += 128) hs[k] = h1_cand[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int qm = st->quant_mode;
    if (qm == 0) {
        device const half* w0 = (device const half*)Wp + (size_t)r0 * 640;
        for (int k = int(lane) * 8; k < 512; k += 256) {
            float4 xlo = *(threadgroup const float4*)(hs + k);
            float4 xhi = *(threadgroup const float4*)(hs + k + 4);
            uint4 u0 = *(device const uint4*)(w0 + k);
            uint4 u1 = *(device const uint4*)(w0 + 640 + k);
            uint4 u2 = *(device const uint4*)(w0 + 1280 + k);
            uint4 u3 = *(device const uint4*)(w0 + 1920 + k);
            a0 += dot(float4(as_type<half4>(u0.xy)), xlo) + dot(float4(as_type<half4>(u0.zw)), xhi);
            a1 += dot(float4(as_type<half4>(u1.xy)), xlo) + dot(float4(as_type<half4>(u1.zw)), xhi);
            a2 += dot(float4(as_type<half4>(u2.xy)), xlo) + dot(float4(as_type<half4>(u2.zw)), xhi);
            a3 += dot(float4(as_type<half4>(u3.xy)), xlo) + dot(float4(as_type<half4>(u3.zw)), xhi);
        }
        {
            int k = 512 + int(lane) * 4;
            float4 xv = *(threadgroup const float4*)(hs + k);
            a0 += dot(float4(*(device const half4*)(w0 + k)), xv);
            a1 += dot(float4(*(device const half4*)(w0 + 640 + k)), xv);
            a2 += dot(float4(*(device const half4*)(w0 + 1280 + k)), xv);
            a3 += dot(float4(*(device const half4*)(w0 + 1920 + k)), xv);
        }
    } else {
        device const char* w0 = (device const char*)Wp + (size_t)r0 * 640;
        device const half* s0 = Sp + (size_t)r0 * 20;
        for (int k = int(lane) * 8; k < 512; k += 256) {
            int g = k >> 5;
            float4 xlo = *(threadgroup const float4*)(hs + k);
            float4 xhi = *(threadgroup const float4*)(hs + k + 4);
            uint2 q0 = *(device const uint2*)(w0 + k);
            uint2 q1 = *(device const uint2*)(w0 + 640 + k);
            uint2 q2 = *(device const uint2*)(w0 + 1280 + k);
            uint2 q3 = *(device const uint2*)(w0 + 1920 + k);
            a0 += float(s0[g])      * (dot(float4(as_type<char4>(q0.x)), xlo) + dot(float4(as_type<char4>(q0.y)), xhi));
            a1 += float(s0[20 + g]) * (dot(float4(as_type<char4>(q1.x)), xlo) + dot(float4(as_type<char4>(q1.y)), xhi));
            a2 += float(s0[40 + g]) * (dot(float4(as_type<char4>(q2.x)), xlo) + dot(float4(as_type<char4>(q2.y)), xhi));
            a3 += float(s0[60 + g]) * (dot(float4(as_type<char4>(q3.x)), xlo) + dot(float4(as_type<char4>(q3.y)), xhi));
        }
        {
            int k = 512 + int(lane) * 4;
            int g = k >> 5;
            float4 xv = *(threadgroup const float4*)(hs + k);
            a0 += float(s0[g])      * dot(float4(*(device const char4*)(w0 + k)), xv);
            a1 += float(s0[20 + g]) * dot(float4(*(device const char4*)(w0 + 640 + k)), xv);
            a2 += float(s0[40 + g]) * dot(float4(*(device const char4*)(w0 + 1280 + k)), xv);
            a3 += float(s0[60 + g]) * dot(float4(*(device const char4*)(w0 + 1920 + k)), xv);
        }
    }

    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        pred_proj[r0 + 0] = bp[r0 + 0] + a0;
        pred_proj[r0 + 1] = bp[r0 + 1] + a1;
        pred_proj[r0 + 2] = bp[r0 + 2] + a2;
        pred_proj[r0 + 3] = bp[r0 + 3] + a3;
    }
}

// BF12 2-plane + CSR escape list pred_proj[640] (K=640 = 512 + 128!)
kernel void pk_tdt_pred_proj_bf12(
    device const TdtState* st       [[buffer(0)]],
    device const float* h1_cand     [[buffer(1)]],
    device const uchar* W_hi8       [[buffer(2)]],
    device const uchar* W_lo4       [[buffer(3)]],
    device const int* esc_ptr       [[buffer(4)]],
    device const ushort* esc_col    [[buffer(5)]],
    device const half* esc_val      [[buffer(6)]],
    device const float* bp          [[buffer(7)]],
    device float* pred_proj         [[buffer(8)]],
    constant PkTdtBf12Params& p     [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done || !st->need_lstm) return;
    int r0 = int(tgid) * 16 + int(sgid) * 4;

    alignas(16) threadgroup float hs[640];
    for (int k = int(tid); k < 640; k += 128) hs[k] = h1_cand[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar* wh0 = W_hi8 + (size_t)r0 * 640;
    device const uchar* wl0 = W_lo4 + (size_t)r0 * 320;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    {
        int gk = int(lane) * 16;
        int gk2 = gk >> 1;
        threadgroup const float* xp = hs + gk;
        float4 xq0 = *(threadgroup const float4*)(xp);
        float4 xq1 = *(threadgroup const float4*)(xp + 4);
        float4 xq2 = *(threadgroup const float4*)(xp + 8);
        float4 xq3 = *(threadgroup const float4*)(xp + 12);
        { uint4 h = *(device const uint4*)(wh0 + gk);        uint2 l = *(device const uint2*)(wl0 + gk2);
          a0 += dot(pk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),     xq1)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),     xq3); }
        { uint4 h = *(device const uint4*)(wh0 + 640 + gk);  uint2 l = *(device const uint2*)(wl0 + 320 + gk2);
          a1 += dot(pk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),     xq1)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),     xq3); }
        { uint4 h = *(device const uint4*)(wh0 + 1280 + gk); uint2 l = *(device const uint2*)(wl0 + 640 + gk2);
          a2 += dot(pk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),     xq1)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),     xq3); }
        { uint4 h = *(device const uint4*)(wh0 + 1920 + gk); uint2 l = *(device const uint2*)(wl0 + 960 + gk2);
          a3 += dot(pk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),     xq1)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),     xq3); }
    }
    {
        int gk = 512 + int(lane) * 4;
        int gk2 = gk >> 1;
        float4 xv = *(threadgroup const float4*)(hs + gk);
        a0 += dot(pk_unpack_bf12_x4(*(device const uchar4*)(wh0 + gk),        *(device const ushort*)(wl0 + gk2)),       xv);
        a1 += dot(pk_unpack_bf12_x4(*(device const uchar4*)(wh0 + 640 + gk),  *(device const ushort*)(wl0 + 320 + gk2)), xv);
        a2 += dot(pk_unpack_bf12_x4(*(device const uchar4*)(wh0 + 1280 + gk), *(device const ushort*)(wl0 + 640 + gk2)), xv);
        a3 += dot(pk_unpack_bf12_x4(*(device const uchar4*)(wh0 + 1920 + gk), *(device const ushort*)(wl0 + 960 + gk2)), xv);
    }

    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        if (p.n_esc != 0) {
            for (int e = esc_ptr[r0 + 0], ee = esc_ptr[r0 + 1]; e < ee; ++e) a0 += float(esc_val[e]) * hs[esc_col[e]];
            for (int e = esc_ptr[r0 + 1], ee = esc_ptr[r0 + 2]; e < ee; ++e) a1 += float(esc_val[e]) * hs[esc_col[e]];
            for (int e = esc_ptr[r0 + 2], ee = esc_ptr[r0 + 3]; e < ee; ++e) a2 += float(esc_val[e]) * hs[esc_col[e]];
            for (int e = esc_ptr[r0 + 3], ee = esc_ptr[r0 + 4]; e < ee; ++e) a3 += float(esc_val[e]) * hs[esc_col[e]];
        }
        pred_proj[r0 + 0] = fma(a0, p.scale, bp[r0 + 0]);
        pred_proj[r0 + 1] = fma(a1, p.scale, bp[r0 + 1]);
        pred_proj[r0 + 2] = fma(a2, p.scale, bp[r0 + 2]);
        pred_proj[r0 + 3] = fma(a3, p.scale, bp[r0 + 3]);
    }
}

// High-occupancy 4-rows-per-simdgroup Joint Output (FP16 uint4 / Q8 uint2 / Q4):
//   Each TG has 8 simdgroups (256 threads) x 4 rows = 32 output rows/TG => 257 TGs for 8198 rows!
kernel void pk_tdt_joint_logits(
    device const TdtState* st [[buffer(0)]],
    device const float* enc_proj [[buffer(1)]],
    device const float* pred_proj [[buffer(2)]],
    device const void* Wo [[buffer(3)]],
    device const half* So [[buffer(4)]],
    device const float* bo [[buffer(5)]],
    device float* logits [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;

    alignas(16) threadgroup float hj[640];
    int t = min(st->t, st->T - 1);
    device const float* ep = enc_proj + (size_t)t * 640;
    for (int k = int(tid); k < 640; k += 256) {
        hj[k] = max(0.0f, ep[k] + pred_proj[k]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = int(tgid) * 32 + int(sgid) * 4;
    if (r0 >= 8198) return;
    int qm = st->quant_mode;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    bool v1 = (r0 + 1 < 8198), v2 = (r0 + 2 < 8198), v3 = (r0 + 3 < 8198);

    if (qm == 0) {
        device const half* w0 = (device const half*)Wo + (size_t)r0 * 640;
        for (int k = int(lane) * 8; k < 512; k += 256) {
            float4 xlo = *(threadgroup const float4*)(hj + k);
            float4 xhi = *(threadgroup const float4*)(hj + k + 4);
            uint4 u0 = *(device const uint4*)(w0 + k);
            a0 += dot(float4(as_type<half4>(u0.xy)), xlo) + dot(float4(as_type<half4>(u0.zw)), xhi);
            if (v1) { uint4 u1 = *(device const uint4*)(w0 + 640 + k);  a1 += dot(float4(as_type<half4>(u1.xy)), xlo) + dot(float4(as_type<half4>(u1.zw)), xhi); }
            if (v2) { uint4 u2 = *(device const uint4*)(w0 + 1280 + k); a2 += dot(float4(as_type<half4>(u2.xy)), xlo) + dot(float4(as_type<half4>(u2.zw)), xhi); }
            if (v3) { uint4 u3 = *(device const uint4*)(w0 + 1920 + k); a3 += dot(float4(as_type<half4>(u3.xy)), xlo) + dot(float4(as_type<half4>(u3.zw)), xhi); }
        }
        {
            int k = 512 + int(lane) * 4;
            float4 xv = *(threadgroup const float4*)(hj + k);
            a0 += dot(float4(*(device const half4*)(w0 + k)), xv);
            if (v1) a1 += dot(float4(*(device const half4*)(w0 + 640 + k)), xv);
            if (v2) a2 += dot(float4(*(device const half4*)(w0 + 1280 + k)), xv);
            if (v3) a3 += dot(float4(*(device const half4*)(w0 + 1920 + k)), xv);
        }
    } else if (qm == 1) {
        device const char* w0 = (device const char*)Wo + (size_t)r0 * 640;
        device const half* s0 = So + (size_t)r0 * 20;
        for (int k = int(lane) * 8; k < 512; k += 256) {
            int g = k >> 5;
            float4 xlo = *(threadgroup const float4*)(hj + k);
            float4 xhi = *(threadgroup const float4*)(hj + k + 4);
            uint2 q0 = *(device const uint2*)(w0 + k);
            a0 += float(s0[g]) * (dot(float4(as_type<char4>(q0.x)), xlo) + dot(float4(as_type<char4>(q0.y)), xhi));
            if (v1) { uint2 q1 = *(device const uint2*)(w0 + 640 + k);  a1 += float(s0[20 + g]) * (dot(float4(as_type<char4>(q1.x)), xlo) + dot(float4(as_type<char4>(q1.y)), xhi)); }
            if (v2) { uint2 q2 = *(device const uint2*)(w0 + 1280 + k); a2 += float(s0[40 + g]) * (dot(float4(as_type<char4>(q2.x)), xlo) + dot(float4(as_type<char4>(q2.y)), xhi)); }
            if (v3) { uint2 q3 = *(device const uint2*)(w0 + 1920 + k); a3 += float(s0[60 + g]) * (dot(float4(as_type<char4>(q3.x)), xlo) + dot(float4(as_type<char4>(q3.y)), xhi)); }
        }
        {
            int k = 512 + int(lane) * 4;
            int g = k >> 5;
            float4 xv = *(threadgroup const float4*)(hj + k);
            a0 += float(s0[g]) * dot(float4(*(device const char4*)(w0 + k)), xv);
            if (v1) a1 += float(s0[20 + g]) * dot(float4(*(device const char4*)(w0 + 640 + k)), xv);
            if (v2) a2 += float(s0[40 + g]) * dot(float4(*(device const char4*)(w0 + 1280 + k)), xv);
            if (v3) a3 += float(s0[60 + g]) * dot(float4(*(device const char4*)(w0 + 1920 + k)), xv);
        }
    } else {
        device const uchar* W = (device const uchar*)Wo;
        int g_in_chunk = int(lane >> 3);
        int k4_in_g    = int(lane & 7) << 2;
        for (int ch = 0; ch < 5; ++ch) {
            int g = (ch << 2) + g_in_chunk;
            int k = (g << 5) + k4_in_g;
            int kb = k >> 1;
            float4 xv = *(threadgroup const float4*)(hj + k);
            {
                uchar2 pb = *(device const uchar2*)(W + (r0 + 0) * 320 + kb);
                float4 qv = float4(int(pb.x & 15) - 8, int(pb.x >> 4) - 8, int(pb.y & 15) - 8, int(pb.y >> 4) - 8);
                a0 += float(So[(r0 + 0) * 20 + g]) * dot(qv, xv);
            }
            if (v1) {
                uchar2 pb = *(device const uchar2*)(W + (r0 + 1) * 320 + kb);
                float4 qv = float4(int(pb.x & 15) - 8, int(pb.x >> 4) - 8, int(pb.y & 15) - 8, int(pb.y >> 4) - 8);
                a1 += float(So[(r0 + 1) * 20 + g]) * dot(qv, xv);
            }
            if (v2) {
                uchar2 pb = *(device const uchar2*)(W + (r0 + 2) * 320 + kb);
                float4 qv = float4(int(pb.x & 15) - 8, int(pb.x >> 4) - 8, int(pb.y & 15) - 8, int(pb.y >> 4) - 8);
                a2 += float(So[(r0 + 2) * 20 + g]) * dot(qv, xv);
            }
            if (v3) {
                uchar2 pb = *(device const uchar2*)(W + (r0 + 3) * 320 + kb);
                float4 qv = float4(int(pb.x & 15) - 8, int(pb.x >> 4) - 8, int(pb.y & 15) - 8, int(pb.y >> 4) - 8);
                a3 += float(So[(r0 + 3) * 20 + g]) * dot(qv, xv);
            }
        }
    }

    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (v2) a2 = simd_sum(a2);
    if (v3) a3 = simd_sum(a3);

    if (lane == 0) {
        logits[r0 + 0] = a0 + bo[r0 + 0];
        if (v1) logits[r0 + 1] = a1 + bo[r0 + 1];
        if (v2) logits[r0 + 2] = a2 + bo[r0 + 2];
        if (v3) logits[r0 + 3] = a3 + bo[r0 + 3];
    }
}

// BF12 2-plane + CSR escape list Joint Output [8198, 640] (257 TGs x 256t, -25% DRAM BW on every TDT step!)
kernel void pk_tdt_joint_logits_bf12(
    device const TdtState* st       [[buffer(0)]],
    device const float* enc_proj    [[buffer(1)]],
    device const float* pred_proj   [[buffer(2)]],
    device const uchar* W_hi8       [[buffer(3)]],
    device const uchar* W_lo4       [[buffer(4)]],
    device const int* esc_ptr       [[buffer(5)]],
    device const ushort* esc_col    [[buffer(6)]],
    device const half* esc_val      [[buffer(7)]],
    device const float* bo          [[buffer(8)]],
    device float* logits            [[buffer(9)]],
    constant PkTdtBf12Params& p     [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;

    alignas(16) threadgroup float hj[640];
    int t = min(st->t, st->T - 1);
    device const float* ep = enc_proj + (size_t)t * 640;
    for (int k = int(tid); k < 640; k += 256) {
        hj[k] = max(0.0f, ep[k] + pred_proj[k]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = int(tgid) * 32 + int(sgid) * 4;
    if (r0 >= 8198) return;
    bool v1 = (r0 + 1 < 8198), v2 = (r0 + 2 < 8198), v3 = (r0 + 3 < 8198);

    device const uchar* wh0 = W_hi8 + (size_t)r0 * 640;
    device const uchar* wl0 = W_lo4 + (size_t)r0 * 320;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    {
        int gk = int(lane) * 16;
        int gk2 = gk >> 1;
        threadgroup const float* xp = hj + gk;
        float4 xq0 = *(threadgroup const float4*)(xp);
        float4 xq1 = *(threadgroup const float4*)(xp + 4);
        float4 xq2 = *(threadgroup const float4*)(xp + 8);
        float4 xq3 = *(threadgroup const float4*)(xp + 12);
        { uint4 h = *(device const uint4*)(wh0 + gk);        uint2 l = *(device const uint2*)(wl0 + gk2);
          a0 += dot(pk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),     xq1)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),     xq3); }
        if (v1) { uint4 h = *(device const uint4*)(wh0 + 640 + gk);  uint2 l = *(device const uint2*)(wl0 + 320 + gk2);
          a1 += dot(pk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),     xq1)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),     xq3); }
        if (v2) { uint4 h = *(device const uint4*)(wh0 + 1280 + gk); uint2 l = *(device const uint2*)(wl0 + 640 + gk2);
          a2 += dot(pk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),     xq1)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),     xq3); }
        if (v3) { uint4 h = *(device const uint4*)(wh0 + 1920 + gk); uint2 l = *(device const uint2*)(wl0 + 960 + gk2);
          a3 += dot(pk_unpack_bf12_x4(as_type<uchar4>(h.x), ushort(l.x & 0xFFFFu)), xq0)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.y), ushort(l.x >> 16)),     xq1)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.z), ushort(l.y & 0xFFFFu)), xq2)
              + dot(pk_unpack_bf12_x4(as_type<uchar4>(h.w), ushort(l.y >> 16)),     xq3); }
    }
    {
        int gk = 512 + int(lane) * 4;
        int gk2 = gk >> 1;
        float4 xv = *(threadgroup const float4*)(hj + gk);
        a0 += dot(pk_unpack_bf12_x4(*(device const uchar4*)(wh0 + gk), *(device const ushort*)(wl0 + gk2)), xv);
        if (v1) a1 += dot(pk_unpack_bf12_x4(*(device const uchar4*)(wh0 + 640 + gk),  *(device const ushort*)(wl0 + 320 + gk2)), xv);
        if (v2) a2 += dot(pk_unpack_bf12_x4(*(device const uchar4*)(wh0 + 1280 + gk), *(device const ushort*)(wl0 + 640 + gk2)), xv);
        if (v3) a3 += dot(pk_unpack_bf12_x4(*(device const uchar4*)(wh0 + 1920 + gk), *(device const ushort*)(wl0 + 960 + gk2)), xv);
    }

    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (v2) a2 = simd_sum(a2);
    if (v3) a3 = simd_sum(a3);

    if (lane == 0) {
        if (p.n_esc != 0) {
            for (int e = esc_ptr[r0 + 0], ee = esc_ptr[r0 + 1]; e < ee; ++e) a0 += float(esc_val[e]) * hj[esc_col[e]];
            if (v1) for (int e = esc_ptr[r0 + 1], ee = esc_ptr[r0 + 2]; e < ee; ++e) a1 += float(esc_val[e]) * hj[esc_col[e]];
            if (v2) for (int e = esc_ptr[r0 + 2], ee = esc_ptr[r0 + 3]; e < ee; ++e) a2 += float(esc_val[e]) * hj[esc_col[e]];
            if (v3) for (int e = esc_ptr[r0 + 3], ee = esc_ptr[r0 + 4]; e < ee; ++e) a3 += float(esc_val[e]) * hj[esc_col[e]];
        }
        logits[r0 + 0] = fma(a0, p.scale, bo[r0 + 0]);
        if (v1) logits[r0 + 1] = fma(a1, p.scale, bo[r0 + 1]);
        if (v2) logits[r0 + 2] = fma(a2, p.scale, bo[r0 + 2]);
        if (v3) logits[r0 + 3] = fma(a3, p.scale, bo[r0 + 3]);
    }
}

// Single-TG argmax + register-cached single-read softmax entropy confidence + TDT state update!
// Dispatched with 1 TG x 1024 threads.
kernel void pk_tdt_step_select(
    device TdtState* st [[buffer(0)]],
    device const float* logits [[buffer(1)]], // [8198]: [0..8192] tokens (8192=blank), [8193..8197] durations
    device float* h0 [[buffer(2)]],
    device float* c0 [[buffer(3)]],
    device float* h1 [[buffer(4)]],
    device float* c1 [[buffer(5)]],
    device const float* h0_cand [[buffer(6)]],
    device const float* c0_cand [[buffer(7)]],
    device const float* h1_cand [[buffer(8)]],
    device const float* c1_cand [[buffer(9)]],
    device int* out_tokens [[buffer(10)]],
    device int* out_frames [[buffer(11)]],
    device int* out_durs [[buffer(12)]],
    device float* out_confs [[buffer(13)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;

    const int V = 8193;
    float lv[9];
    int cnt = 0;
    float best_v = PK_NEG_LARGE;
    int best_i = 0;
    for (int i = int(tid); i < V; i += 1024) {
        float v = logits[i];
        lv[cnt++] = v;
        if (v > best_v) { best_v = v; best_i = i; }
    }

    // Reduce max + argmax across simdgroup then across 32 simdgroups
    threadgroup float s_max[32];
    threadgroup int s_idx[32];
    float sg_max = simd_max(best_v);
    int cand_i = (best_v == sg_max) ? best_i : 0x7FFFFFFF;
    int sg_idx = simd_min(cand_i);
    if (lane == 0) { s_max[sgid] = sg_max; s_idx[sgid] = sg_idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0) {
        float v = s_max[lane];
        int ix = s_idx[lane];
        float gmax = simd_max(v);
        int gidx = simd_min((v == gmax) ? ix : 0x7FFFFFFF);
        if (lane == 0) { s_max[0] = gmax; s_idx[0] = gidx; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float max_logit = s_max[0];
    int pred_token = s_idx[0];

    // Commit LSTM state in parallel across threads 0..639 if non-blank!
    if (pred_token != 8192 && int(tid) < 640) {
        h0[tid] = h0_cand[tid];
        c0[tid] = c0_cand[tid];
        h1[tid] = h1_cand[tid];
        c1[tid] = c1_cand[tid];
    }

    // Compute softmax entropy confidence from register-cached lv[] (ZERO extra DRAM reads + single fast::exp2!)
    float conf = 1.0f;
    threadgroup float s_z[32], s_ent[32];
    if (pred_token != 8192) {
        float sum_exp = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            float e = fast::exp2(clamp((lv[k] - max_logit) * PK_LOG2E, -115.0f, 0.0f));
            lv[k] = e;
            sum_exp += e;
        }
        sum_exp = simd_sum(sum_exp);
        if (lane == 0) s_z[sgid] = sum_exp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0) {
            float tot = simd_sum(s_z[lane]);
            if (lane == 0) s_z[0] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_z = 1.0f / s_z[0];

        float ent = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            float p = lv[k] * inv_z;
            ent -= p * log(p + 1e-10f);
        }
        ent = simd_sum(ent);
        if (lane == 0) s_ent[sgid] = ent;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0) {
            float tot_ent = simd_sum(s_ent[lane]);
            if (lane == 0) s_ent[0] = tot_ent;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // max_entropy = log(8193) = 9.011035680770874
        conf = 1.0f - (s_ent[0] / 9.011035680770874f);
    }

    if (tid == 0) {
        // Duration argmax over [8193..8197] -> durations [0, 1, 2, 3, 4]
        int best_d = 0;
        float best_dv = logits[8193];
        for (int d = 1; d < 5; ++d) {
            if (logits[8193 + d] > best_dv) { best_dv = logits[8193 + d]; best_d = d; }
        }
        if (pred_token != 8192) {
            int pos = st->n_emitted;
            if (pos < st->max_out) {
                out_tokens[pos] = pred_token;
                out_frames[pos] = st->t;
                out_durs[pos] = best_d;
                out_confs[pos] = conf;
                st->n_emitted = pos + 1;
            }
            st->last_token = pred_token;
            st->need_lstm = 1;
        } else {
            st->need_lstm = 0;
        }

        st->t += best_d;
        st->new_symbols += 1;
        if (best_d != 0) {
            st->new_symbols = 0;
        } else if (st->max_symbols > 0 && st->new_symbols >= st->max_symbols) {
            st->t += 1;
            st->new_symbols = 0;
        }
        if (st->t >= st->T) {
            st->done = 1;
        }
    }
}
