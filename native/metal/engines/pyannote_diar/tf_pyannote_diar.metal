// SPDX-License-Identifier: MIT
// tinyfused bare-Metal pyannote speaker diarization kernels (tf_pyannote_diar.metal).
//
// Stage 1, PyanNet (pyannote/segmentation-3.0):
//   pd_wav_stats -> pd_sinc_conv_pool (normalize + sinc Conv1d + abs + MaxPool) ->
//   pd_chan_stats -> pd_conv5_pool (InstanceNorm + LeakyReLU prologue, Conv1d k5,
//   bias + MaxPool epilogue) x2 -> pd_norm_lrelu -> 4 x (pd_gemm_nt_f32 W_ih +
//   pd_lstm_rec recurrence) -> 2 x pd_gemm_nt_f32 (LeakyReLU) -> pd_cls_logsoftmax.
// Stage 2, WeSpeaker ResNet34 (pyannote/wespeaker-voxceleb-resnet34-LM):
//   pd_fbank (Kaldi fbank, radix-2 FFT-512) -> pd_fbank_mean -> pd_stem_conv ->
//   16 BasicBlocks of pd_conv_* and pd_wino_* (NHWC, FP32 weights and activations, fused
//   bias + residual + ReLU) -> pd_tstp_seg1 (weighted statistics pooling + seg_1).
//
// The engine compiles with fast math, so every transcendental that sets parity
// (exp, log, tanh, sqrt, rsqrt) uses the precise:: variant.
#include <metal_stdlib>
using namespace metal;

struct PdWavParams   { int N; float eps; };
struct PdSincParams  { int N; int T0p; float wn_w; float wn_b; };
struct PdStatParams  { int T; int C; float eps; };
struct PdConv5Params { int Tin; int Cin; int Tp; float slope; };
struct PdNormParams  { int total; int C; float slope; };
struct PdGemmParams  { int M; int N; int K; int act; float slope; };
struct PdLstmParams  { int T; int step0; int nsteps; };
struct PdClsParams   { int M; int C; };
struct PdFbankParams { int N; int T; float scale; float preemph; float log_floor; };
struct PdMeanParams  { int T; };
struct PdStemParams  { int H; int W; };
struct PdConvParams  { int B; int H; int W; int Ho; int Wo; int Cin; int Cout; int ksize; int stride; int pad; int has_res; int relu; };
struct PdWinoParams  { int B; int H; int W; int C; int first; int rows; int has_res; };
struct PdPoolParams  { int Tp; int Fw; int S; int has_w; };

constant int PD_SINC_STRIDE = 10;
constant int PD_SINC_K = 256;      // 251 taps zero-padded to 256
constant int PD_SINC_C = 80;
constant int PD_SINC_BM = 48;      // conv rows per threadgroup (16 pooled rows)
constant int PD_C5_BM = 48;
constant int PD_C5_COUT = 64;      // 60 channels zero-padded to 64
constant int PD_HID = 128;
constant int PD_GATES = 512;
constant int PD_FFT = 512;
constant int PD_FRAME = 400;
constant int PD_MELS = 80;
constant int PD_FEAT_H = 10;       // ResNet output height (80 mel / 8)
constant int PD_FEAT_C = 256;      // ResNet output channels
constant int PD_STATS = 2 * PD_FEAT_H * PD_FEAT_C;
constant int PD_EMB = 256;
constant int PD_POOL_TMAX = 2048;

static inline float pd_lrelu(float x, float s) { return x >= 0.0f ? x : s * x; }
static inline float pd_sigmoid(float x) { return 1.0f / (1.0f + precise::exp(-x)); }

// Sum across a threadgroup of up to 32 SIMD-groups; every thread gets the total.
static inline float pd_tg_sum(float v, threadgroup float* scratch, uint sg, uint lane, uint nsg) {
    v = simd_sum(v);
    if (lane == 0) scratch[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = (lane < nsg) ? scratch[lane] : 0.0f;
    r = simd_sum(r);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// =========================================================================
// Stage 1: SincNet
// =========================================================================
// InstanceNorm1d(1) statistics of each waveform: (mean, rstd).
kernel void pd_wav_stats(
    device const float* wav [[buffer(0)]],
    device float2* stats [[buffer(1)]],
    constant PdWavParams& p [[buffer(2)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint ntg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[32];
    uint nsg = (ntg + 31) / 32;
    device const float* x = wav + (size_t)b * (size_t)p.N;
    float s = 0.0f;
    for (int i = int(tid); i < p.N; i += int(ntg)) s += x[i];
    float mean = pd_tg_sum(s, scratch, sg, lane, nsg) / float(p.N);
    float q = 0.0f;
    for (int i = int(tid); i < p.N; i += int(ntg)) { float d = x[i] - mean; q = fma(d, d, q); }
    float var = pd_tg_sum(q, scratch, sg, lane, nsg) / float(p.N);
    if (tid == 0) stats[b] = float2(mean, precise::rsqrt(var + p.eps));
}

// Normalized waveform -> sinc Conv1d(1->80, k=251, s=10) -> abs -> MaxPool1d(3).
// 6 SIMD-groups; SIMD-group g owns conv rows [8g, 8g+8) x 80 filters.
kernel void pd_sinc_conv_pool(
    device const float* wav [[buffer(0)]],
    device const float2* wstats [[buffer(1)]],
    device const float* filt [[buffer(2)]],      // [80, 256]
    device float* out [[buffer(3)]],             // [B, T0p, 80]
    constant PdSincParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_x[(PD_SINC_BM - 1) * PD_SINC_STRIDE + PD_SINC_K + 8];
    threadgroup float s_y[PD_SINC_BM * PD_SINC_C];
    const int b = int(tg.y);
    const int r0 = int(tg.x) * PD_SINC_BM;
    const float2 st = wstats[b];
    const float a = st.y * p.wn_w;
    const float c0 = p.wn_b - st.x * a;
    device const float* x = wav + (size_t)b * (size_t)p.N;
    const int base = r0 * PD_SINC_STRIDE;
    const int nload = (PD_SINC_BM - 1) * PD_SINC_STRIDE + PD_SINC_K;
    for (int i = int(tid); i < nload; i += 192) {
        int gi = base + i;
        s_x[i] = gi < p.N ? fma(x[gi], a, c0) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[10];
    for (int n = 0; n < 10; ++n) acc[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup const float* arow = s_x + int(sg) * 8 * PD_SINC_STRIDE;
    for (int k0 = 0; k0 < PD_SINC_K; k0 += 8) {
        simdgroup_float8x8 af;
        simdgroup_load(af, arow + k0, PD_SINC_STRIDE);
        for (int n = 0; n < 10; ++n) {
            simdgroup_float8x8 bf;
            simdgroup_load(bf, filt + n * 8 * PD_SINC_K + k0, PD_SINC_K, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[n], af, bf, acc[n]);
        }
    }
    for (int n = 0; n < 10; ++n) simdgroup_store(acc[n], s_y + int(sg) * 8 * PD_SINC_C + n * 8, PD_SINC_C);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int p0 = r0 / 3;
    for (int i = int(tid); i < (PD_SINC_BM / 3) * PD_SINC_C; i += 192) {
        int pr = i / PD_SINC_C, c = i % PD_SINC_C;
        int gp = p0 + pr;
        if (gp >= p.T0p) continue;
        int r = 3 * pr * PD_SINC_C + c;
        float m = max(abs(s_y[r]), max(abs(s_y[r + PD_SINC_C]), abs(s_y[r + 2 * PD_SINC_C])));
        out[((size_t)b * (size_t)p.T0p + (size_t)gp) * PD_SINC_C + c] = m;
    }
}

// Per (batch, channel) InstanceNorm statistics over time of y [B, T, C]: (mean, rstd).
// Grid (ceil(C / 32), B); 8 SIMD-groups stride time, lanes own channels.
kernel void pd_chan_stats(
    device const float* y [[buffer(0)]],
    device float2* st [[buffer(1)]],
    constant PdStatParams& p [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8][32];
    threadgroup float tot[32];
    const int b = int(tg.y);
    const int c = int(tg.x) * 32 + int(lane);
    const bool ok = c < p.C;
    device const float* yb = y + (size_t)b * (size_t)p.T * (size_t)p.C;
    float s = 0.0f;
    if (ok) for (int t = int(sg); t < p.T; t += 8) s += yb[(size_t)t * p.C + c];
    part[sg][lane] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float r = 0.0f;
        for (int i = 0; i < 8; ++i) r += part[i][lane];
        tot[lane] = r / float(p.T);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = tot[lane];
    float q = 0.0f;
    if (ok) for (int t = int(sg); t < p.T; t += 8) { float d = yb[(size_t)t * p.C + c] - mean; q = fma(d, d, q); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    part[sg][lane] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && ok) {
        float r = 0.0f;
        for (int i = 0; i < 8; ++i) r += part[i][lane];
        st[(size_t)b * p.C + c] = float2(mean, precise::rsqrt(r / float(p.T) + p.eps));
    }
}

// InstanceNorm + LeakyReLU (prologue, on load) -> Conv1d(Cin -> 64, k=5) -> +bias -> MaxPool1d(3).
// 6 SIMD-groups; SIMD-group g owns conv rows [8g, 8g+8) x 64 output channels.
kernel void pd_conv5_pool(
    device const float* y [[buffer(0)]],         // [B, Tin, Cin] pre-norm
    device const float2* st [[buffer(1)]],       // [B, Cin]
    device const float* nrm [[buffer(2)]],       // [2, Cin] gamma; beta
    device const float* W [[buffer(3)]],         // [64, 5 * Cin] tap-major
    device const float* bias [[buffer(4)]],      // [64]
    device float* out [[buffer(5)]],             // [B, Tp, 64]
    constant PdConv5Params& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_x[(PD_C5_BM + 4) * PD_SINC_C + 8];
    threadgroup float s_y[PD_C5_BM * PD_C5_COUT];
    const int b = int(tg.y);
    const int r0 = int(tg.x) * PD_C5_BM;
    const int Cin = p.Cin;
    const int K = 5 * Cin;
    device const float* yb = y + (size_t)b * (size_t)p.Tin * (size_t)Cin;
    device const float2* sb = st + (size_t)b * Cin;
    const int nload = (PD_C5_BM + 4) * Cin;
    for (int i = int(tid); i < nload + 8; i += 192) {
        int row = r0 + i / Cin, c = i % Cin;
        float v = 0.0f;
        if (i < nload && row < p.Tin) {
            float2 s2 = sb[c];
            v = pd_lrelu((yb[(size_t)row * Cin + c] - s2.x) * s2.y * nrm[c] + nrm[Cin + c], p.slope);
        }
        s_x[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[8];
    for (int n = 0; n < 8; ++n) acc[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup const float* arow = s_x + int(sg) * 8 * Cin;
    for (int k0 = 0; k0 < K; k0 += 8) {
        simdgroup_float8x8 af;
        simdgroup_load(af, arow + k0, ulong(Cin));
        for (int n = 0; n < 8; ++n) {
            simdgroup_float8x8 bf;
            simdgroup_load(bf, W + n * 8 * K + k0, ulong(K), ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[n], af, bf, acc[n]);
        }
    }
    for (int n = 0; n < 8; ++n) simdgroup_store(acc[n], s_y + int(sg) * 8 * PD_C5_COUT + n * 8, PD_C5_COUT);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int p0 = r0 / 3;
    for (int i = int(tid); i < (PD_C5_BM / 3) * PD_C5_COUT; i += 192) {
        int pr = i / PD_C5_COUT, c = i % PD_C5_COUT;
        int gp = p0 + pr;
        if (gp >= p.Tp) continue;
        int r = 3 * pr * PD_C5_COUT + c;
        float m = max(s_y[r], max(s_y[r + PD_C5_COUT], s_y[r + 2 * PD_C5_COUT]));
        out[((size_t)b * (size_t)p.Tp + (size_t)gp) * PD_C5_COUT + c] = m + bias[c];
    }
}

// Final SincNet InstanceNorm + LeakyReLU: y [B, T, C] -> x [B, T, C].
kernel void pd_norm_lrelu(
    device const float* y [[buffer(0)]],
    device const float2* st [[buffer(1)]],
    device const float* nrm [[buffer(2)]],
    device float* x [[buffer(3)]],
    constant PdNormParams& p [[buffer(4)]],
    constant int& T [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= p.total) return;
    int c = int(gid) % p.C;
    int b = int(gid) / (p.C * T);
    float2 s2 = st[(size_t)b * p.C + c];
    x[gid] = pd_lrelu((y[gid] - s2.x) * s2.y * nrm[c] + nrm[p.C + c], p.slope);
}

// =========================================================================
// Stage 1: LSTM + classifier head
// =========================================================================
// C[M, N] = A[M, K] . W[N, K]^T + bias (+ LeakyReLU when act == 1). FP32.
// 32x64 tile, BK = 32, 4 SIMD-groups (2 x 2), each 16x32 = 2x4 fragments; coalesced float4
// staging. K % 32 == 0 and N % 64 == 0 (host-checked); rows beyond M are masked. Tiles with
// 4x4 fragments per SIMD-group measured ~4x slower on M3 (register pressure).
kernel void pd_gemm_nt_f32(
    device const float* A [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant PdGemmParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 32, BN = 64, BK = 32, SK = BK + 4, TM = 2, TN = 4;
    threadgroup float sA[BM * SK];
    threadgroup float sW[BN * SK];
    threadgroup float sOut[4 * 64];
    const int m0 = int(tg.y) * BM, n0 = int(tg.x) * BN;
    const int sm = int(sg) / 2, sn = int(sg) % 2;
    simdgroup_float8x8 acc[TM][TN];
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k0 = 0; k0 < p.K; k0 += BK) {
        for (int i = int(tid); i < BM * (BK / 4); i += 128) {
            int r = i / (BK / 4), c4 = i % (BK / 4);
            int gm = m0 + r;
            float4 v = gm < p.M ? *(device const float4*)(A + (size_t)gm * p.K + k0 + c4 * 4) : float4(0.0f);
            *(threadgroup float4*)(sA + r * SK + c4 * 4) = v;
        }
        for (int i = int(tid); i < BN * (BK / 4); i += 128) {
            int r = i / (BK / 4), c4 = i % (BK / 4);
            *(threadgroup float4*)(sW + r * SK + c4 * 4) = *(device const float4*)(W + (size_t)(n0 + r) * p.K + k0 + c4 * 4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 af[TM], bf[TN];
            for (int i = 0; i < TM; ++i) simdgroup_load(af[i], sA + (sm * TM * 8 + i * 8) * SK + kk, SK);
            for (int j = 0; j < TN; ++j) simdgroup_load(bf[j], sW + (sn * TN * 8 + j * 8) * SK + kk, SK, ulong2(0, 0), true);
            for (int i = 0; i < TM; ++i)
                for (int j = 0; j < TN; ++j) simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* my = sOut + int(sg) * 64;
    for (int i = 0; i < TM; ++i) {
        for (int j = 0; j < TN; ++j) {
            simdgroup_store(acc[i][j], my, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = 0; e < 2; ++e) {
                int q = int(lane) * 2 + e;
                int gm = m0 + (sm * TM + i) * 8 + (q >> 3);
                int gn = n0 + (sn * TN + j) * 8 + (q & 7);
                if (gm < p.M) {
                    float v = my[q] + bias[gn];
                    C[(size_t)gm * p.N + gn] = p.act ? pd_lrelu(v, p.slope) : v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// One direction of one LSTM layer for one sequence, steps [step0, step0 + nsteps).
// Grid (B, 2 directions); 512 threads = one per interleaved gate row (row = 4 * unit + gate,
// gates i, f, g, o). The first PD_LSTM_KREG columns of the thread's FP32 W_hh row stay in
// registers and the rest stream from cache: holding all 128 columns (256 KB per direction)
// overflows the register file and measured ~2x slower per step on M3. The four gates of a
// unit are adjacent lanes, so the cell update needs only SIMD shuffles and each step needs
// one threadgroup barrier (double-buffered h). h and c persist in device memory so a
// sequence can be split across dispatches (60 Hz guard mode); step0 == 0 starts from zero.
constant int PD_LSTM_KREG = 64;

kernel void pd_lstm_rec(
    device const float* gx [[buffer(0)]],        // [B, T, 1024]: W_ih x + b for both directions
    device const float* whh [[buffer(1)]],       // [2 * 512, 128]
    device float* out [[buffer(2)]],             // [B, T, 256]
    device float* hstate [[buffer(3)]],          // [B, 2, 128]
    device float* cstate [[buffer(4)]],          // [B, 2, 128]
    constant PdLstmParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float4 s_h[2][PD_HID / 4];
    const int b = int(tg.x);
    const int d = int(tg.y);
    const int row = int(tid);
    const int unit = row >> 2;
    const int gate = row & 3;
    device const float4* wrow = (device const float4*)(whh + ((size_t)d * PD_GATES + row) * PD_HID);
    float4 wr[PD_LSTM_KREG / 4];
    for (int i = 0; i < PD_LSTM_KREG / 4; ++i) wr[i] = wrow[i];

    const bool resume = p.step0 > 0;
    device float* hs = hstate + ((size_t)b * 2 + d) * PD_HID;
    device float* cs = cstate + ((size_t)b * 2 + d) * PD_HID;
    if (row < PD_HID) ((threadgroup float*)s_h[0])[row] = resume ? hs[row] : 0.0f;
    float c = resume ? cs[unit] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* gxb = gx + (size_t)b * p.T * 1024 + d * PD_GATES + row;
    device float* ob = out + (size_t)b * p.T * 256 + d * PD_HID + unit;
    int cur = 0;
    for (int s = 0; s < p.nsteps; ++s) {
        const int step = p.step0 + s;
        const int t = d == 0 ? step : p.T - 1 - step;
        float acc = gxb[(size_t)t * 1024];
        for (int k4 = 0; k4 < PD_LSTM_KREG / 4; ++k4) acc += dot(wr[k4], s_h[cur][k4]);
        for (int k4 = PD_LSTM_KREG / 4; k4 < PD_HID / 4; ++k4) acc += dot(wrow[k4], s_h[cur][k4]);
        const float a = gate == 2 ? precise::tanh(acc) : pd_sigmoid(acc);
        const float fg = simd_shuffle_down(a, 1);
        const float gg = simd_shuffle_down(a, 2);
        const float og = simd_shuffle_down(a, 3);
        c = fg * c + a * gg;
        const float h = og * precise::tanh(c);
        if (gate == 0) {
            ((threadgroup float*)s_h[cur ^ 1])[unit] = h;
            ob[(size_t)t * 256] = h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur ^= 1;
    }
    if (gate == 0) {
        hs[unit] = ((threadgroup float*)s_h[cur])[unit];
        cs[unit] = c;
    }
}

// Classifier Linear(128 -> C) + LogSoftmax, one SIMD-group per frame.
kernel void pd_cls_logsoftmax(
    device const float* x [[buffer(0)]],         // [M, 128]
    device const float* W [[buffer(1)]],         // [C, 128]
    device const float* bias [[buffer(2)]],      // [C]
    device float* out [[buffer(3)]],             // [M, C]
    constant PdClsParams& p [[buffer(4)]],
    uint gsg [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int m = int(tgid) * 8 + int(gsg);
    if (m >= p.M) return;
    float4 xv = ((device const float4*)(x + (size_t)m * PD_HID))[lane];
    float logits[8];
    float mx = -INFINITY;
    for (int c = 0; c < 8; ++c) {
        if (c >= p.C) { logits[c] = -INFINITY; continue; }
        float v = simd_sum(dot(xv, ((device const float4*)(W + (size_t)c * PD_HID))[lane])) + bias[c];
        logits[c] = v;
        mx = max(mx, v);
    }
    float se = 0.0f;
    for (int c = 0; c < p.C; ++c) se += precise::exp(logits[c] - mx);
    float lse = mx + precise::log(se);
    if (int(lane) < p.C) out[(size_t)m * p.C + lane] = logits[lane] - lse;
}

// =========================================================================
// Stage 2: Kaldi fbank (one frame per threadgroup, 256 threads)
// =========================================================================
kernel void pd_fbank(
    device const float* wav [[buffer(0)]],       // [B, N]
    device const float* window [[buffer(1)]],    // [400]
    device const float2* twiddle [[buffer(2)]],  // [256] (cos, -sin)(2 pi k / 512)
    device const float* mel [[buffer(3)]],       // [80, 256]
    device const int2* mel_range [[buffer(4)]],  // [80]
    device float* fb [[buffer(5)]],              // [B, T, 80]
    constant PdFbankParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float s_fr[PD_FRAME];
    threadgroup float2 s_z[PD_FFT];
    threadgroup float s_pow[PD_FFT / 2];
    threadgroup float scratch[32];
    const int t = int(tg.x), b = int(tg.y);
    device const float* x = wav + (size_t)b * (size_t)p.N + (size_t)t * 160;
    float s = 0.0f;
    for (int i = int(tid); i < PD_FRAME; i += 256) {
        float v = x[i] * p.scale;
        s_fr[i] = v;
        s += v;
    }
    const float mean = pd_tg_sum(s, scratch, sg, lane, 8) / float(PD_FRAME);
    for (int i = int(tid); i < PD_FFT; i += 256) {
        float v = 0.0f;
        if (i < PD_FRAME) {
            float cur = s_fr[i] - mean;
            float prev = s_fr[i > 0 ? i - 1 : 0] - mean;
            v = (cur - p.preemph * prev) * window[i];
        }
        s_z[reverse_bits(uint(i)) >> 23] = float2(v, 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int len = 2; len <= PD_FFT; len <<= 1) {
        int half_len = len >> 1;
        int grp = int(tid) / half_len, pos = int(tid) % half_len;
        int i0 = grp * len + pos, i1 = i0 + half_len;
        float2 w = twiddle[pos * (PD_FFT / len)];
        float2 u = s_z[i0], v = s_z[i1];
        float2 tv = float2(v.x * w.x - v.y * w.y, v.x * w.y + v.y * w.x);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_z[i0] = u + tv;
        s_z[i1] = u - tv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float2 z = s_z[tid];
    s_pow[tid] = z.x * z.x + z.y * z.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < PD_MELS) {
        int2 r = mel_range[tid];
        device const float* mrow = mel + (size_t)tid * (PD_FFT / 2);
        float e = 0.0f;
        for (int k = r.x; k < r.y; ++k) e = fma(mrow[k], s_pow[k], e);
        fb[((size_t)b * p.T + t) * PD_MELS + tid] = precise::log(max(e, p.log_floor));
    }
}

// Per-utterance mean of each mel bin over time: [B, 80].
kernel void pd_fbank_mean(
    device const float* fb [[buffer(0)]],
    device float* mean [[buffer(1)]],
    constant PdMeanParams& p [[buffer(2)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (int(tid) >= PD_MELS) return;
    device const float* f = fb + (size_t)b * p.T * PD_MELS + tid;
    float s = 0.0f;
    for (int t = 0; t < p.T; ++t) s += f[(size_t)t * PD_MELS];
    mean[(size_t)b * PD_MELS + tid] = s / float(p.T);
}

// ResNet stem: centered fbank (H = mel, W = time) -> Conv2d(1 -> 32, 3x3, pad 1) + bias + ReLU,
// NHWC output [B, 80, T, 32]. One thread per output pixel.
kernel void pd_stem_conv(
    device const float* fb [[buffer(0)]],        // [B, T, 80]
    device const float* mean [[buffer(1)]],      // [B, 80]
    device const float* w [[buffer(2)]],         // [9, 32]
    device const float* bias [[buffer(3)]],      // [32]
    device float* out [[buffer(4)]],             // [B, 80, T, 32]
    constant PdStemParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float s_w[9 * 32];
    threadgroup float s_b[32];
    for (int i = int(tid); i < 9 * 32; i += 256) s_w[i] = w[i];
    if (tid < 32) s_b[tid] = bias[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int b = int(tg.y);
    const int pix = int(tg.x) * 256 + int(tid);
    if (pix >= p.H * p.W) return;
    const int oy = pix / p.W, ox = pix % p.W;
    float in[9];
    for (int tap = 0; tap < 9; ++tap) {
        int iy = oy + tap / 3 - 1, ix = ox + tap % 3 - 1;
        bool ok = iy >= 0 && iy < p.H && ix >= 0 && ix < p.W;
        in[tap] = ok ? fb[((size_t)b * p.W + ix) * PD_MELS + iy] - mean[(size_t)b * PD_MELS + iy] : 0.0f;
    }
    device float4* o = (device float4*)(out + (((size_t)b * p.H + oy) * p.W + ox) * 32);
    for (int c4 = 0; c4 < 8; ++c4) {
        float4 acc = float4(s_b[c4 * 4], s_b[c4 * 4 + 1], s_b[c4 * 4 + 2], s_b[c4 * 4 + 3]);
        for (int tap = 0; tap < 9; ++tap) {
            acc += in[tap] * float4(s_w[tap * 32 + c4 * 4], s_w[tap * 32 + c4 * 4 + 1],
                                    s_w[tap * 32 + c4 * 4 + 2], s_w[tap * 32 + c4 * 4 + 3]);
        }
        o[c4] = max(acc, 0.0f);
    }
}

// Implicit-GEMM NHWC FP32 Conv2d (k x k, stride, pad) with a fused bias + residual + ReLU
// epilogue. M = B*Ho*Wo pixels, N = Cout, K = k*k*Cin. Weights are tap-major
// [k*k, Cin, Cout]; Cin and Cout are multiples of 16 / BN. FP32 storage is what keeps
// short-mask speaker embeddings at cos >= 0.99999 against PyTorch: FP16 activations put
// 2-pooled-frame embeddings at 0.99998.
template <int BM, int BN, int SG_M, int SG_N>
kernel void pd_conv_nhwc(
    device const float* X [[buffer(0)]],
    device const float* Wt [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* R [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant PdConvParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int BK = 16, VEC = 4, SA = BK + 8, SB = BN + 8;
    constexpr int NT = SG_M * SG_N * 32;
    constexpr int TM = BM / SG_M / 8, TN = BN / SG_N / 8;
    threadgroup float sA[BM * SA];
    threadgroup float sB[BK * SB];
    threadgroup int s_b[BM], s_oy[BM], s_ox[BM];
    threadgroup float sOut[SG_M * SG_N * 64];

    const int M = p.B * p.Ho * p.Wo;
    const int m0 = int(tg.y) * BM, n0 = int(tg.x) * BN;
    for (int i = int(tid); i < BM; i += NT) {
        int gm = m0 + i;
        int hw = p.Ho * p.Wo;
        s_b[i] = gm < M ? gm / hw : -1;
        int r = gm % hw;
        s_oy[i] = r / p.Wo;
        s_ox[i] = r % p.Wo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sm = int(sg) / SG_N, sn = int(sg) % SG_N;
    simdgroup_float8x8 acc[TM][TN];
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int ntaps = p.ksize * p.ksize;
    for (int tap = 0; tap < ntaps; ++tap) {
        const int dy = tap / p.ksize - p.pad, dx = tap % p.ksize - p.pad;
        device const float* wt = Wt + (size_t)tap * p.Cin * p.Cout;
        for (int ci0 = 0; ci0 < p.Cin; ci0 += BK) {
            for (int i = int(tid); i < BM * (BK / VEC); i += NT) {
                int r = i / (BK / VEC), c4 = (i % (BK / VEC)) * VEC;
                int bb = s_b[r];
                int iy = s_oy[r] * p.stride + dy, ix = s_ox[r] * p.stride + dx;
                bool ok = bb >= 0 && iy >= 0 && iy < p.H && ix >= 0 && ix < p.W;
                float4 v = float4(0.0f);
                if (ok) v = *(device const float4*)(X + (((size_t)bb * p.H + iy) * p.W + ix) * p.Cin + ci0 + c4);
                *(threadgroup float4*)(sA + r * SA + c4) = v;
            }
            for (int i = int(tid); i < BK * (BN / VEC); i += NT) {
                int r = i / (BN / VEC), c4 = (i % (BN / VEC)) * VEC;
                *(threadgroup float4*)(sB + r * SB + c4) =
                    *(device const float4*)(wt + (size_t)(ci0 + r) * p.Cout + n0 + c4);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("unroll")
            for (int kk = 0; kk < BK; kk += 8) {
                simdgroup_float8x8 af[TM], bf[TN];
                for (int i = 0; i < TM; ++i) simdgroup_load(af[i], sA + ((sm * TM + i) * 8) * SA + kk, SA);
                for (int j = 0; j < TN; ++j) simdgroup_load(bf[j], sB + kk * SB + (sn * TN + j) * 8, SB);
                for (int i = 0; i < TM; ++i)
                    for (int j = 0; j < TN; ++j) simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* my = sOut + int(sg) * 64;
    for (int i = 0; i < TM; ++i) {
        for (int j = 0; j < TN; ++j) {
            simdgroup_store(acc[i][j], my, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = 0; e < 2; ++e) {
                int q = int(lane) * 2 + e;
                int gm = m0 + (sm * TM + i) * 8 + (q >> 3);
                int gn = n0 + (sn * TN + j) * 8 + (q & 7);
                if (gm >= M) continue;
                float v = my[q] + bias[gn];
                size_t o = (size_t)gm * p.Cout + gn;
                if (p.has_res) v += R[o];
                if (p.relu) v = max(v, 0.0f);
                Y[o] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 2 x 4 fragments per SIMD-group (TM = 2, TN = 4): measured 2.7-3.1 TFLOP/s on M3 Pro;
// 4 x 4 FP32 fragments measured ~0.8 TFLOP/s.
template [[host_name("pd_conv_32x64")]] kernel void pd_conv_nhwc<32, 64, 2, 2>(device const float*, device const float*, device const float*, device const float*, device float*, constant PdConvParams&, uint2, uint, uint, uint);
template [[host_name("pd_conv_64x32")]] kernel void pd_conv_nhwc<64, 32, 4, 1>(device const float*, device const float*, device const float*, device const float*, device float*, constant PdConvParams&, uint2, uint, uint, uint);

// Winograd F(4x4, 3x3) for the stride-1 convolutions with 64 or more channels: a quarter of
// the products of pd_conv_nhwc. With 32 channels the transforms cost what the products save.
// A dispatch covers tiles [first, first + rows) of the batch, counted along W, then H, then B.
// V and M are [36 planes, rows, channels].
//
// B^T with the rows scaled by 1/4, 1/4, 1/4, 1/2, 1/2, 1/4. The host scales G back.
static inline void pd_wino_bt(thread const float (&d)[6], thread float (&v)[6]) {
    const float even = d[4] - d[2], odd = 2.0f * (d[3] - d[1]);
    v[0] = (d[0] - d[2]) + 0.25f * even;
    v[1] = 0.25f * (d[4] + d[3]) - (d[1] + d[2]);
    v[2] = 0.25f * (d[4] - d[3]) + (d[1] - d[2]);
    v[3] = 0.5f * (even + odd);
    v[4] = 0.5f * (even - odd);
    v[5] = (d[1] - d[3]) + 0.25f * (d[5] - d[3]);
}

static inline void pd_wino_at(thread const float (&m)[6], thread float (&y)[4]) {
    const float sum12 = m[1] + m[2], sum34 = m[3] + m[4], diff12 = m[1] - m[2], diff34 = m[3] - m[4];
    y[0] = m[0] + sum12 + sum34;
    y[1] = diff12 + 2.0f * diff34;
    y[2] = sum12 + 4.0f * sum34;
    y[3] = diff12 + 8.0f * diff34 + m[5];
}

// Batch item and top left output pixel of a tile.
static inline int3 pd_wino_tile(int tile, constant PdWinoParams& p) {
    const int across = (p.W + 3) / 4, tiles = (p.H + 3) / 4 * across;
    return int3(tile / tiles, tile % tiles / across * 4, tile % across * 4);
}

// One thread per channel of a tile, so a SIMD group reads adjacent channels.
kernel void pd_wino_in(
    device const float* X [[buffer(0)]],
    device float* V [[buffer(1)]],
    constant PdWinoParams& p [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int id = int(tg.x) * 256 + int(tid), row = id / p.C, c = id % p.C;
    if (row >= p.rows) return;
    const int3 at = pd_wino_tile(p.first + row, p);
    const bool stored = at.x < p.B;
    X += (size_t)at.x * p.H * p.W * p.C + c;
    float v[6][6];
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int y = at.y + j - 1;
        float d[6];
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int x = at.z + i - 1;
            d[i] = stored && y >= 0 && y < p.H && x >= 0 && x < p.W ? X[(y * p.W + x) * p.C] : 0.0f;
        }
        pd_wino_bt(d, v[j]);
    }
    V += row * p.C + c;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        const float d[6] = {v[0][i], v[1][i], v[2][i], v[3][i], v[4][i], v[5][i]};
        float u[6];
        pd_wino_bt(d, u);
        #pragma unroll
        for (int j = 0; j < 6; ++j) V[(6 * j + i) * p.rows * p.C] = u[j];
    }
}

template <int BLOCKS>
static inline void pd_wino_product(device const float* a, device const float* g, device float* m, int C) {
    simdgroup_float8x8 y00(0.0f), y10(0.0f), y20(0.0f), y30(0.0f), y01(0.0f), y11(0.0f), y21(0.0f), y31(0.0f);
    for (int k = 0; k < C; k += 8) {
        simdgroup_float8x8 x, g0, g1;
        simdgroup_load(g0, g + k * 16, 16);
        simdgroup_load(g1, g + k * 16 + 8, 16);
        simdgroup_load(x, a + k, C);
        simdgroup_multiply_accumulate(y00, x, g0, y00);
        simdgroup_multiply_accumulate(y01, x, g1, y01);
        if (BLOCKS > 1) {
            simdgroup_load(x, a + 8 * C + k, C);
            simdgroup_multiply_accumulate(y10, x, g0, y10);
            simdgroup_multiply_accumulate(y11, x, g1, y11);
        }
        if (BLOCKS > 2) {
            simdgroup_load(x, a + 16 * C + k, C);
            simdgroup_multiply_accumulate(y20, x, g0, y20);
            simdgroup_multiply_accumulate(y21, x, g1, y21);
        }
        if (BLOCKS > 3) {
            simdgroup_load(x, a + 24 * C + k, C);
            simdgroup_multiply_accumulate(y30, x, g0, y30);
            simdgroup_multiply_accumulate(y31, x, g1, y31);
        }
    }
    simdgroup_store(y00, m, C);
    simdgroup_store(y01, m + 8, C);
    if (BLOCKS > 1) {
        simdgroup_store(y10, m + 8 * C, C);
        simdgroup_store(y11, m + 8 * C + 8, C);
    }
    if (BLOCKS > 2) {
        simdgroup_store(y20, m + 16 * C, C);
        simdgroup_store(y21, m + 16 * C + 8, C);
    }
    if (BLOCKS > 3) {
        simdgroup_store(y30, m + 24 * C, C);
        simdgroup_store(y31, m + 24 * C + 8, C);
    }
}

// One SIMD group computes 32 rows of 16 outputs of one plane. The host rounds p.rows up to a
// multiple of 8 with tiles past the batch, which pd_wino_out does not store.
kernel void pd_wino_gemm(
    device const float* V [[buffer(0)]],
    device const float* G [[buffer(1)]],         // [36, C / 16, C, 16]
    device float* M [[buffer(2)]],
    constant PdWinoParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]])   // (16 outputs of 32 rows, plane)
{
    const int panels = p.C / 16, panel = int(tg.x) % panels, row = int(tg.x) / panels * 32, plane = int(tg.y);
    V += (plane * p.rows + row) * p.C;
    G += (plane * panels + panel) * p.C * 16;
    M += (plane * p.rows + row) * p.C + panel * 16;
    switch (min(32, p.rows - row) / 8) {
        case 1: pd_wino_product<1>(V, G, M, p.C); break;
        case 2: pd_wino_product<2>(V, G, M, p.C); break;
        case 3: pd_wino_product<3>(V, G, M, p.C); break;
        default: pd_wino_product<4>(V, G, M, p.C);
    }
}

// Bias, residual and ReLU as in pd_conv_nhwc.
kernel void pd_wino_out(
    device const float* M [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* R [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant PdWinoParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int id = int(tg.x) * 256 + int(tid), row = id / p.C, c = id % p.C;
    const int3 at = pd_wino_tile(p.first + row, p);
    if (row >= p.rows || at.x >= p.B) return;
    M += row * p.C + c;
    float a[4][6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        float m[6], y[4];
        #pragma unroll
        for (int j = 0; j < 6; ++j) m[j] = M[(6 * j + i) * p.rows * p.C];
        pd_wino_at(m, y);
        #pragma unroll
        for (int j = 0; j < 4; ++j) a[j][i] = y[j];
    }
    const size_t image = (size_t)at.x * p.H * p.W;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float y[4];
        pd_wino_at(a[j], y);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (at.y + j >= p.H || at.z + i >= p.W) continue;
            const size_t o = (image + (at.y + j) * p.W + at.z + i) * p.C + c;
            Y[o] = max(y[i] + bias[c] + (p.has_res ? R[o] : 0.0f), 0.0f);
        }
    }
}

// Weighted temporal statistics pooling + seg_1, one threadgroup (1024 threads) per
// (speaker, batch). feat is NHWC [B, 10, Tp, 256]; statistics are ordered (c f) as in
// rearrange("b c f t -> b (c f) t"). Weights follow pyannote StatsPool: nearest-resampled
// mask w_t (index table computed on the host in IEEE float), v1 = sum(w) + 1e-8,
// var = sum(w (x - mean)^2) / (v1 - sum(w^2) / v1 + 1e-8). Without weights: mean and
// unbiased std (correction = 1).
kernel void pd_tstp_seg1(
    device const float* feat [[buffer(0)]],
    device const float* mask [[buffer(1)]],      // [B, S, Fw] when has_w
    device const int* widx [[buffer(2)]],        // [Tp]
    device const float* W [[buffer(3)]],         // [256, 5120]
    device const float* bias [[buffer(4)]],      // [256]
    device float* out [[buffer(5)]],             // [B, S, 256]
    constant PdPoolParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float s_stats[PD_STATS];
    threadgroup float s_w[PD_POOL_TMAX];
    threadgroup float scratch[32];
    const int s = int(tg.x), b = int(tg.y);
    float sw = 0.0f, sw2 = 0.0f;
    for (int t = int(tid); t < p.Tp; t += 1024) {
        float w = 1.0f;
        if (p.has_w) w = mask[((size_t)b * p.S + s) * p.Fw + widx[t]];
        s_w[t] = w;
        sw += w;
        sw2 = fma(w, w, sw2);
    }
    sw = pd_tg_sum(sw, scratch, sg, lane, 32);
    sw2 = pd_tg_sum(sw2, scratch, sg, lane, 32);
    const float v1 = p.has_w ? sw + 1e-8f : float(p.Tp);
    // max() pins torch's evaluation order (v1 - sw2/v1) + 1e-8 under fast math: with one
    // pooled frame v1 - sw2/v1 is exactly 0, and reassociating to (v1 + 1e-8) - sw2/v1
    // gave 0/0 = NaN where pyannote returns std 0. sum(w)^2 >= sum(w^2) for w >= 0.
    const float denom = p.has_w ? max(v1 - precise::divide(sw2, v1), 0.0f) + 1e-8f : float(p.Tp - 1);
    for (int f2 = int(tid); f2 < PD_FEAT_H * PD_FEAT_C; f2 += 1024) {
        int h = f2 / PD_FEAT_C, c = f2 % PD_FEAT_C;
        device const float* xp = feat + (((size_t)b * PD_FEAT_H + h) * p.Tp) * PD_FEAT_C + c;
        float m = 0.0f;
        for (int t = 0; t < p.Tp; ++t) m = fma(xp[(size_t)t * PD_FEAT_C], s_w[t], m);
        m = precise::divide(m, v1);
        float q = 0.0f;
        for (int t = 0; t < p.Tp; ++t) {
            float dx = xp[(size_t)t * PD_FEAT_C] - m;
            q = fma(dx * dx, s_w[t], q);
        }
        int f = c * PD_FEAT_H + h;
        s_stats[f] = m;
        s_stats[PD_STATS / 2 + f] = precise::sqrt(precise::divide(q, denom));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int n = int(sg); n < PD_EMB; n += 32) {
        device const float4* wr = (device const float4*)(W + (size_t)n * PD_STATS);
        threadgroup const float4* sv = (threadgroup const float4*)s_stats;
        float a = 0.0f;
        for (int k4 = int(lane); k4 < PD_STATS / 4; k4 += 32) a += dot(wr[k4], sv[k4]);
        a = simd_sum(a);
        if (lane == 0) out[((size_t)b * p.S + s) * PD_EMB + n] = a + bias[n];
    }
}
