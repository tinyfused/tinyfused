// SPDX-License-Identifier: MIT
// tinyfused bare-CUDA pyannote speaker diarization kernels (tf_pyannote_diar_cuda.cuh).
// Compiled at runtime by NVRTC (no fast math: expf / logf / sqrtf stay accurate; pd_sigmoid says what it uses).
//
// Stage 1, PyanNet (pyannote/segmentation-3.0):
//   pd_wav_stats -> pd_sinc_conv_pool (waveform InstanceNorm folded into the load, sinc
//   Conv1d k251 s10, abs, MaxPool3) -> pd_chan_stats -> pd_conv5_pool (InstanceNorm +
//   LeakyReLU prologue, Conv1d k5, MaxPool3 + bias epilogue) x2 -> pd_norm_lrelu ->
//   4 x (pd_linear_pairs as W_ih projection + pd_lstm_* recurrence) -> 2 x pd_linear_pairs (LeakyReLU) ->
//   pd_cls_logsoftmax.
// Stage 2, WeSpeaker ResNet34 (pyannote/wespeaker-voxceleb-resnet34-LM):
//   pd_fbank (Kaldi fbank, radix-2 FFT-512) -> pd_fbank_mean -> pd_stem_conv ->
//   16 BasicBlocks of pd_winograd (3x3, stride 1) and pd_conv_* (implicit-GEMM), both
//   FP32 with fused bias + residual + ReLU -> pd_tstp_stats (weighted statistics pooling) ->
//   pd_long_linear (seg_1; pd_linear above 128 rows).
//
// Every matrix product of these two has the accuracy of FP32. FP16 or TF32 operands alone put short-mask embeddings at
// cos 0.99998 and change the speaker of a few frames in ten thousand. The products of the linear layers of PyanNet and,
// for many clips, of its recurrence run on tensor cores with every operand as the sum of two FP16 numbers (pd_pairs).
// The others are FFMA.
//
// Stage 2 also has an FP16 form, the default on cards that can run it: pd_stem_conv_half -> pd_along_*
// and pd_conv_half (tensor cores) -> pd_tstp_stats_half. The front end, the pooling and the last
// layer stay FP32.
#include "tf_cuda_common.cuh"
#include "tf_cuda_winograd.cuh"

#define PD_SINC_STRIDE 10
#define PD_SINC_C 80
#define PD_C5_COUT 64       // 60 channels zero-padded to 64
#define PD_HID 128
#define PD_GATES 512
#define PD_FFT 512
#define PD_FRAME 400
#define PD_MELS 80
#define PD_FEAT_H 10        // ResNet output height (80 mel / 8)
#define PD_FEAT_C 256       // ResNet output channels
#define PD_STATS 5120
#define PD_POOL_TMAX 2048
#define PD_ROWS 2560        // rows times channels of an activation of the ResNet, the same in every stage
#define PD_SLOT (PD_ROWS / 2 + 16 * 3 * PD_ROWS)  // words of the centres of one clip

// max(x, lo) that keeps NaN, as torch does. fmaxf would return lo and hide invalid audio.
__device__ __forceinline__ float pd_atleast(float x, float lo) { return x < lo ? lo : x; }
__device__ __forceinline__ float pd_lrelu(float x, float s) { return x >= 0.0f ? x : s * x; }
// With the approximate instructions of the card, off by about 2e-7. tanh x is 2 sigmoid(2x) - 1.
__device__ __forceinline__ float pd_sigmoid(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }

// Two FP16 numbers in one word.
__device__ __forceinline__ float pd_low(unsigned v) { return __half2float(__ushort_as_half((unsigned short)v)); }
__device__ __forceinline__ float pd_high(unsigned v) { return __half2float(__ushort_as_half((unsigned short)(v >> 16))); }
__device__ __forceinline__ unsigned pd_pack(float a, float b) {
    return (unsigned)__half_as_ushort(__float2half(a)) | (unsigned)__half_as_ushort(__float2half(b)) << 16;
}

// Two FP32 numbers as FP16 pairs: a word of the high parts, which are a and b in FP16, and one of the low parts, which
// are what that left out. The sum of the two has 22 bits. Both are PD_PAIR_SCALE times the number, up to 1023 here:
// without the factor the low part of 0.1 is too small for the normal numbers of FP16 and loses three bits.
#define PD_PAIR_SCALE 64.0f
#define PD_PAIR_PRODUCT (1.0f / (PD_PAIR_SCALE * PD_PAIR_SCALE))
__device__ __forceinline__ uint2 pd_pairs(float a, float b) {
    a *= PD_PAIR_SCALE;
    b *= PD_PAIR_SCALE;
    const unsigned high = pd_pack(a, b);
    return make_uint2(high, pd_pack(a - pd_low(high), b - pd_high(high)));
}

// The activations of the FP16 ResNet: a sign, 4 bits of exponent and 11 of mantissa, one more than FP16
// has, up to 1023. The exponent is that of an FP32 number smaller by PD_FINE_UP, and these functions take and
// return such small numbers, so that a scale that a transform has anyway can include the factor. Two numbers in a
// word, as above.
#define PD_FINE_UP 0x1p121f
__device__ __forceinline__ float pd_fine_low(unsigned v) { return __int_as_float((int)(v << 16) >> 4 & 0x87fff000); }
__device__ __forceinline__ float pd_fine_high(unsigned v) { return __int_as_float((int)v >> 4 & 0x87fff000); }
__device__ __forceinline__ unsigned pd_fine_pack(float a, float b) {  // both within +-1023.5 / PD_FINE_UP
    const unsigned u = __float_as_uint(a) + 0x800u, v = __float_as_uint(b) + 0x800u;
    return __byte_perm(u << 4 & 0x7fffffffu | u & 0x80000000u, v << 4 & 0x7fffffffu | v & 0x80000000u, 0x7632);
}
// max(x, 0) + less for an x of normal size and a small less.
__device__ __forceinline__ float pd_fine_relu(float x, float less) {
    return fmaf(__saturatef(x * (1.0f / 1023.5f)), 1023.5f / PD_FINE_UP, less);
}
__device__ __forceinline__ float pd_fine_cut(float x) { return fminf(fmaxf(x, -1023.5f), 1023.5f) * (1.0f / PD_FINE_UP); }

// Block-wide sum (blockDim.x a multiple of 32); every thread gets the total.
__device__ __forceinline__ float pd_block_sum(float v, float* scratch) {
    v = tf_warp_sum(v);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) scratch[wid] = v;
    __syncthreads();
    float r = lane < nw ? scratch[lane] : 0.0f;
    r = tf_warp_sum(r);
    __syncthreads();
    return r;
}

// Eight floats of a thread, at to. One store of a warp covers whole sectors of 32 bytes when neighbours, of whom
// odd says which this is, trade halves first. Halves of sectors cost as much as whole ones. Every thread of a warp
// has to call this, and those outside the output say so.
__device__ __forceinline__ void pd_store8(float4* to, float4 low, float4 high, bool odd, bool inside)
{
    float4 give = odd ? low : high;
    give = make_float4(__shfl_xor_sync(0xffffffffu, give.x, 1), __shfl_xor_sync(0xffffffffu, give.y, 1),
                       __shfl_xor_sync(0xffffffffu, give.z, 1), __shfl_xor_sync(0xffffffffu, give.w, 1));
    if (!inside) return;
    to[odd ? -1 : 0] = odd ? give : low;
    to[odd ? 1 : 2] = odd ? high : give;
}

// =========================================================================
// Stage 1: SincNet
// =========================================================================
// Mean and squared deviations of the values of one thread, in one pass over them (Welford). A second pass for
// the deviations would read everything from memory again. Parts are joined by count * mean first, then by apart().
struct PdMoments {
    float count, mean, squares;
    __device__ __forceinline__ void add(float x) {
        count += 1.0f;
        const float d = x - mean;
        mean = fmaf(d, __fdividef(1.0f, count), mean);
        squares = fmaf(d, x - mean, squares);
    }
    __device__ __forceinline__ float apart(float whole) const { return fmaf(count * (mean - whole), mean - whole, squares); }
    __device__ __forceinline__ void join(const PdMoments& o) {
        if (o.count == 0.0f) return;
        if (count == 0.0f) { *this = o; return; }
        const float n = count + o.count, share = __fdividef(o.count, n), d = o.mean - mean;
        squares += fmaf(d * d, count * share, o.squares);
        mean = fmaf(d, share, mean);
        count = n;
    }
};

// Mean and squares of what a block writes, by channel, for pd_chan_stats, which would otherwise read every value from
// memory again. A thread holds two rows of N channels from lane % ACROSS * N, of which count are there. put() joins
// those of a warp and leaves them in shared memory, and after a barrier get() joins the warps and stores them.
template <int C, int WARPS>
struct PdBlockMoments {
    float2 part[WARPS][C];
    float count[WARPS];
    template <int N>
    __device__ __forceinline__ void put(const float (&rows)[2][N], float there) {
        const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
        PdMoments own[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const float d = there == 2.0f ? 0.5f * (rows[1][j] - rows[0][j]) : 0.0f;
            own[j] = {there, there == 0.0f ? 0.0f : rows[0][j] + d, 2.0f * d * d};
        }
#pragma unroll
        for (int d = C / N; d < 32; d *= 2) {
            const float more = __shfl_xor_sync(0xffffffffu, own[0].count, d);
#pragma unroll
            for (int j = 0; j < N; ++j)
                own[j].join({more, __shfl_xor_sync(0xffffffffu, own[j].mean, d), __shfl_xor_sync(0xffffffffu, own[j].squares, d)});
        }
        if (lane < C / N)
#pragma unroll
            for (int j = 0; j < N; ++j) part[w][lane * N + j] = make_float2(own[j].mean, own[j].squares);
        if (lane == 0) count[w] = own[0].count;
    }
    __device__ __forceinline__ void get(float2* to) const {
        const int c = threadIdx.x;
        if (c >= C) return;
        PdMoments all{0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < WARPS; ++w) all.join({count[w], part[w][c].x, part[w][c].y});
        to[c] = make_float2(all.mean, all.squares);
    }
};

// InstanceNorm1d(1) statistics of each waveform: (mean, rstd). Grid B, 1024 threads.
extern "C" __global__ void __launch_bounds__(1024) pd_wav_stats(
    const float* __restrict__ wav, float2* __restrict__ stats, int N, float eps)
{
    __shared__ float scratch[32];
    const float* x = wav + (size_t)blockIdx.x * (size_t)N;
    PdMoments own{0.0f, 0.0f, 0.0f};
    for (int i = threadIdx.x; i < N; i += blockDim.x) own.add(x[i]);
    const float mean = pd_block_sum(own.count * own.mean, scratch) / (float)N;
    const float var = pd_block_sum(own.apart(mean), scratch) / (float)N;
    if (threadIdx.x == 0) stats[blockIdx.x] = make_float2(mean, 1.0f / sqrtf(var + eps));
}

// Normalized waveform -> sinc Conv1d(1 -> 80, k 251, s 10) -> abs -> MaxPool1d(3). The first 40 filters are
// even and the others odd about tap 125, so the two samples of a pair are added or subtracted first, which
// leaves half of the products. half is [80, 128], what the engine makes of the filters (fold_sinc_filters).
// Grid (ceil(T0p / 64), B), 256 threads: 192 conv rows x 80 filters per block, thread tile
// 6 rows (= 2 pooled rows) x 10 filters. The filters stream through shared memory 32 taps at a time, and the
// next ones are on their way in registers while a block multiplies.
#define PD_SINC_BM 192
#define PD_SINC_KC 32
#define PD_SINC_MID 125
extern "C" __global__ void __launch_bounds__(256, 2) pd_sinc_conv_pool(
    const float* __restrict__ wav, const float2* __restrict__ wstats, const float* __restrict__ half,
    float* __restrict__ out, float2* __restrict__ parts, int N, int T0p, float wn_w, float wn_b)
{
    constexpr int SAMPLES = (PD_SINC_BM - 1) * PD_SINC_STRIDE + 2 * PD_SINC_MID + 1, LINE = PD_SINC_C + 2;
    constexpr int TAPS = 128, QUADS = PD_SINC_C * PD_SINC_KC / 4, FV = (QUADS + 255) / 256;
    constexpr int ROWS = PD_SINC_BM / 3, SV = (SAMPLES + 255) / 256;
    struct Output { float rows[ROWS][PD_SINC_C]; PdBlockMoments<PD_SINC_C, 8> moments; };
    __shared__ __align__(16) float shared[sizeof(Output) / 4];  // the samples and filters, and the output at the end
    static_assert(SAMPLES + 1 + PD_SINC_KC * LINE <= sizeof(Output) / 4, "shared memory");
    float* s_x = shared;
    float* s_f = shared + SAMPLES + 1;
    const int tid = threadIdx.x, tx = tid & 7, ty = tid >> 3;
    const int b = blockIdx.y;
    const int r0 = blockIdx.x * PD_SINC_BM;
    const float2 st = wstats[b];
    const float a = st.y * wn_w;
    const float c0 = wn_b - st.x * a;
    const float* x = wav + (size_t)b * (size_t)N;
    const int base = r0 * PD_SINC_STRIDE;
    float4 next[FV];
    auto load = [&](int k0) {
#pragma unroll
        for (int v = 0; v < FV; ++v) {
            const int i = tid + v * 256;
            if (i < QUADS) next[v] = *reinterpret_cast<const float4*>(half + i / (PD_SINC_KC / 4) * TAPS + k0 + i % (PD_SINC_KC / 4) * 4);
        }
    };
    load(0);
    float samples[SV];
#pragma unroll
    for (int v = 0; v < SV; ++v) {
        const int i = tid + v * 256, gi = base + i;
        samples[v] = i < SAMPLES && gi < N ? fmaf(x[gi], a, c0) : 0.0f;
    }
#pragma unroll
    for (int v = 0; v < SV; ++v)
        if (tid + v * 256 < SAMPLES) s_x[tid + v * 256] = samples[v];
    const float sign = tx < 4 ? 1.0f : -1.0f;
    float acc[6][10];
#pragma unroll
    for (int i = 0; i < 6; ++i)
#pragma unroll
        for (int j = 0; j < 10; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < TAPS; k0 += PD_SINC_KC) {
        __syncthreads();
#pragma unroll
        for (int v = 0; v < FV; ++v) {
            const int i = tid + v * 256;
            float* to = s_f + i % (PD_SINC_KC / 4) * 4 * LINE + i / (PD_SINC_KC / 4);
            if (i < QUADS) {
                to[0] = next[v].x; to[LINE] = next[v].y; to[2 * LINE] = next[v].z; to[3 * LINE] = next[v].w;
            }
        }
        __syncthreads();
        if (k0 + PD_SINC_KC < TAPS) load(k0 + PD_SINC_KC);
#pragma unroll 2
        for (int kk = 0; kk < PD_SINC_KC; ++kk) {
            float av[6];
            float2 fv[5];
#pragma unroll
            for (int i = 0; i < 6; ++i) {
                const float* row = s_x + (ty * 6 + i) * PD_SINC_STRIDE;
                av[i] = fmaf(sign, row[2 * PD_SINC_MID - k0 - kk], row[k0 + kk]);
            }
#pragma unroll
            for (int j = 0; j < 5; ++j) fv[j] = reinterpret_cast<const float2*>(s_f + kk * LINE + tx * 10)[j];
#pragma unroll
            for (int i = 0; i < 6; ++i)
#pragma unroll
                for (int j = 0; j < 5; ++j) {
                    acc[i][2 * j] = fmaf(av[i], fv[j].x, acc[i][2 * j]);
                    acc[i][2 * j + 1] = fmaf(av[i], fv[j].y, acc[i][2 * j + 1]);
                }
        }
    }
    float rows[2][10];
#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int j = 0; j < 10; ++j)
            rows[q][j] = fmaxf(fabsf(acc[3 * q][j]), fmaxf(fabsf(acc[3 * q + 1][j]), fabsf(acc[3 * q + 2][j])));
    const int there = min(T0p - r0 / 3, ROWS);  // rows of the block
    Output& output = *reinterpret_cast<Output*>(shared);
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int j = 0; j < 10; ++j) output.rows[ty * 2 + q][tx * 10 + j] = rows[q][j];
    output.moments.put(rows, (float)min(max(there - ty * 2, 0), 2));
    __syncthreads();
    // Neighbouring floats from neighbouring threads: ten channels of a thread would touch a sector of memory for each float.
    float4* to = reinterpret_cast<float4*>(out + ((size_t)b * T0p + r0 / 3) * PD_SINC_C);
#pragma unroll
    for (int i = tid; i < ROWS * PD_SINC_C / 4; i += 256)
        if (i < there * (PD_SINC_C / 4)) to[i] = reinterpret_cast<const float4*>(output.rows)[i];
    output.moments.get(parts + ((size_t)b * ((T0p + ROWS - 1) / ROWS) + blockIdx.x) * PD_SINC_C);
}

// Per (batch, channel) InstanceNorm statistics over time, (mean, rstd), of the parts [B, ceil(T / R), C] that the
// blocks before it left, one for every R of the T values. Grid (ceil(C / 32), B), 256 threads: 8 warps stride
// the parts, lanes own channels.
extern "C" __global__ void __launch_bounds__(256) pd_chan_stats(
    const float2* __restrict__ parts, float2* __restrict__ st, int T, int R, int C, float eps)
{
    __shared__ float part[3][8][32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int b = blockIdx.y, count = (T + R - 1) / R;
    const int c = blockIdx.x * 32 + lane;
    const bool ok = c < C;
    PdMoments own{0.0f, 0.0f, 0.0f};
    if (ok)
        for (int i = w; i < count; i += 8) {
            const float2 m = parts[((size_t)b * count + i) * C + c];
            own.join({(float)min(R, T - i * R), m.x, m.y});
        }
    part[0][w][lane] = own.count; part[1][w][lane] = own.mean; part[2][w][lane] = own.squares;
    __syncthreads();
    if (w == 0 && ok) {
        float mean = 0.0f, var = 0.0f;
        for (int i = 0; i < 8; ++i) mean += part[0][i][lane] * part[1][i][lane];
        mean /= (float)T;
        for (int i = 0; i < 8; ++i) var += PdMoments{part[0][i][lane], part[1][i][lane], part[2][i][lane]}.apart(mean);
        st[(size_t)b * C + c] = make_float2(mean, 1.0f / sqrtf(var / (float)T + eps));
    }
}

// InstanceNorm + LeakyReLU (prologue, on load) -> Conv1d(Cin -> 64, k 5) -> MaxPool1d(3) + bias.
// Grid (ceil(Tp / 32), B), 128 threads: 96 conv rows x 64 channels, thread tile 6 x 8. A row of
// s_x has four values more than channels, so that the rows that a warp reads together lie in
// different memory banks. The weight is tap-major [64, 5 * Cin].
// The weights of the next inputs are on their way in registers while a block multiplies.
#define PD_C5_BM 96
#define PD_C5_KC 16
extern "C" __global__ void __launch_bounds__(128) pd_conv5_pool(
    const float* __restrict__ y, const float2* __restrict__ st, const float* __restrict__ nrm,
    const float* __restrict__ W, const float* __restrict__ bias, float* __restrict__ out,
    float2* __restrict__ parts, int Tin, int Cin, int Tp, float slope)
{
    constexpr int NT = 128, WV = PD_C5_KC * PD_C5_COUT / 4 / NT;  // float4 of the weights for each thread
    __shared__ __align__(16) float s_x[(PD_C5_BM + 4) * (PD_SINC_C + 4)];
    __shared__ __align__(16) float s_w[PD_C5_KC * 68];
    const int tid = threadIdx.x, tx = tid & 7, ty = tid >> 3;
    const int b = blockIdx.y;
    const int r0 = blockIdx.x * PD_C5_BM;
    const int K = 5 * Cin;
    const float* yb = y + (size_t)b * (size_t)Tin * (size_t)Cin;
    const float2* sb = st + (size_t)b * Cin;
    float4 next[WV];
    auto load = [&](int k0) {
#pragma unroll
        for (int v = 0; v < WV; ++v) {
            const int i = tid + v * NT;
            next[v] = *reinterpret_cast<const float4*>(W + (size_t)(i / (PD_C5_KC / 4)) * K + k0 + i % (PD_C5_KC / 4) * 4);
        }
    };
    load(0);
    const int quads = Cin / 4, pitch = Cin + 4;
#pragma unroll 4
    for (int i = tid; i < (PD_C5_BM + 4) * quads; i += NT) {
        const int row = r0 + i / quads, c = i % quads;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (row < Tin) {
            v = reinterpret_cast<const float4*>(yb)[(size_t)row * quads + c];
            const float4 s0 = reinterpret_cast<const float4*>(sb)[2 * c], s1 = reinterpret_cast<const float4*>(sb)[2 * c + 1];
            const float4 m = reinterpret_cast<const float4*>(nrm)[c], d = reinterpret_cast<const float4*>(nrm)[quads + c];
            v.x = pd_lrelu((v.x - s0.x) * s0.y * m.x + d.x, slope);
            v.y = pd_lrelu((v.y - s0.z) * s0.w * m.y + d.y, slope);
            v.z = pd_lrelu((v.z - s1.x) * s1.y * m.z + d.z, slope);
            v.w = pd_lrelu((v.w - s1.z) * s1.w * m.w + d.w, slope);
        }
        reinterpret_cast<float4*>(s_x)[i / quads * (pitch / 4) + c] = v;
    }
    float acc[6][8];
#pragma unroll
    for (int i = 0; i < 6; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += PD_C5_KC) {
        __syncthreads();
#pragma unroll
        for (int v = 0; v < WV; ++v) {
            const int i = tid + v * NT, n = i / (PD_C5_KC / 4);
            float* to = s_w + i % (PD_C5_KC / 4) * 4 * 68 + n;
            to[0] = next[v].x; to[68] = next[v].y; to[2 * 68] = next[v].z; to[3 * 68] = next[v].w;
        }
        __syncthreads();
        if (k0 + PD_C5_KC < K) load(k0 + PD_C5_KC);
        const float* window = s_x + (ty * 6 + k0 / Cin) * pitch + k0 % Cin;  // Cin is a multiple of PD_C5_KC
#pragma unroll
        for (int kk = 0; kk < PD_C5_KC; ++kk) {
            float av[6];
#pragma unroll
            for (int i = 0; i < 6; ++i) av[i] = window[i * pitch + kk];
            const float4* row = reinterpret_cast<const float4*>(&s_w[kk * 68 + tx * 8]);
            const float4 w0 = row[0], w1 = row[1];
#pragma unroll
            for (int i = 0; i < 6; ++i) {
                acc[i][0] = fmaf(av[i], w0.x, acc[i][0]);
                acc[i][1] = fmaf(av[i], w0.y, acc[i][1]);
                acc[i][2] = fmaf(av[i], w0.z, acc[i][2]);
                acc[i][3] = fmaf(av[i], w0.w, acc[i][3]);
                acc[i][4] = fmaf(av[i], w1.x, acc[i][4]);
                acc[i][5] = fmaf(av[i], w1.y, acc[i][5]);
                acc[i][6] = fmaf(av[i], w1.z, acc[i][6]);
                acc[i][7] = fmaf(av[i], w1.w, acc[i][7]);
            }
        }
    }
    float rows[2][8];
#pragma unroll
    for (int j = 0; j < 8; j += 4) {
        const float4 bv = *reinterpret_cast<const float4*>(bias + tx * 8 + j);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const float (&r)[8] = acc[3 * q], (&s)[8] = acc[3 * q + 1], (&t)[8] = acc[3 * q + 2];
            rows[q][j] = fmaxf(r[j], fmaxf(s[j], t[j])) + bv.x;
            rows[q][j + 1] = fmaxf(r[j + 1], fmaxf(s[j + 1], t[j + 1])) + bv.y;
            rows[q][j + 2] = fmaxf(r[j + 2], fmaxf(s[j + 2], t[j + 2])) + bv.z;
            rows[q][j + 3] = fmaxf(r[j + 3], fmaxf(s[j + 3], t[j + 3])) + bv.w;
        }
    }
    const int first = r0 / 3 + ty * 2, there = min(max(Tp - first, 0), 2);
#pragma unroll
    for (int q = 0; q < 2; ++q)
        pd_store8(reinterpret_cast<float4*>(out + ((size_t)b * (size_t)Tp + (size_t)(first + q)) * PD_C5_COUT + tx * 8),
                  make_float4(rows[q][0], rows[q][1], rows[q][2], rows[q][3]),
                  make_float4(rows[q][4], rows[q][5], rows[q][6], rows[q][7]), tx & 1, q < there);
    typedef PdBlockMoments<PD_C5_COUT, NT / 32> Moments;
    static_assert(sizeof(s_w) >= sizeof(Moments), "shared memory");
    Moments& moments = *reinterpret_cast<Moments*>(s_w);
    __syncthreads();
    moments.put(rows, (float)there);
    __syncthreads();
    moments.get(parts + ((size_t)b * ((Tp + 31) / 32) + blockIdx.x) * PD_C5_COUT);
}

// Final SincNet InstanceNorm + LeakyReLU: y [B, T, C] -> x [B, T, C].
extern "C" __global__ void __launch_bounds__(256) pd_norm_lrelu(
    const float* __restrict__ y, const float2* __restrict__ st, const float* __restrict__ nrm,
    float* __restrict__ x, int total, int C, int T, float slope)
{
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    const int c = gid % C;
    const int b = gid / (C * T);
    const float2 s2 = st[(size_t)b * C + c];
    x[gid] = pd_lrelu((y[gid] - s2.x) * s2.y * nrm[c] + nrm[C + c], slope);
}

// =========================================================================
// Stage 1: BiLSTM recurrence + classifier
// =========================================================================
// Both directions of one LSTM layer. Four blocks take SEQ sequences, two blocks per direction
// with 64 units each, so that W_hh stays in registers: eight lanes share a unit, and each holds
// the weights of the four gates (i, f, g, o) for 16 of the 128 inputs. These are four times four
// neighbours, 32 apart: then the eight lanes read all memory banks at once and none of them twice. The two halves of a
// direction trade their states after every step, which needs a cooperative launch. A state travels
// in one 64-bit word with the number of its step, so that the reader knows when it has arrived. A
// flag for all of them would have to wait until every state is written, and be read before them.
// swap keeps [group][direction][2][2][128] words, and turns the last number of each half.
template <int SEQ>
__device__ __forceinline__ void pd_lstm(
    const float* gx, const float* whh, float* out, volatile unsigned long long* swap, unsigned* turns, int T, int B)
{
    constexpr int INPUTS = PD_HID / 8, UNITS = PD_HID / 2;
    __shared__ __align__(16) float state[2][SEQ][PD_HID];
    const int lane = threadIdx.x, part = lane % 8;
    const int half = blockIdx.x % 2, direction = blockIdx.x / 2 % 2, group = blockIdx.x / 4;
    const int unit = half * UNITS + lane / 8, row = direction * PD_GATES + 4 * unit;
    float held[INPUTS][4];
#pragma unroll
    for (int k = 0; k < INPUTS; ++k)
#pragma unroll
        for (int g = 0; g < 4; ++g) held[k][g] = whh[(size_t)(row + g) * PD_HID + k / 4 * 32 + part * 4 + k % 4];
    if (lane < SEQ * PD_HID) state[0][0][lane] = 0.0f;
    float cell[SEQ], input[SEQ];
    size_t frames[SEQ];
#pragma unroll
    for (int q = 0; q < SEQ; ++q) {
        cell[q] = 0.0f;
        frames[q] = (size_t)min(group * SEQ + q, B - 1) * T;  // a missing last sequence repeats the one before
    }
    auto load = [&](int t) {
#pragma unroll
        for (int q = 0; q < SEQ; ++q) input[q] = part < 4 ? gx[(frames[q] + t) * (2 * PD_GATES) + row + part] : 0.0f;
    };
    load(direction ? T - 1 : 0);
    // The place does not depend on SEQ: numbers only grow there, so an old state is never taken for a new one.
    swap += (size_t)(group * 2 + direction) * (2 * 2 * PD_HID);
    turns += (group * 2 + direction) * 2 + half;
    const unsigned before = *turns;  // equal for both halves
    __syncthreads();
    for (int s = 0; s < T; ++s) {
        const int t = direction ? T - 1 - s : s, now = s % 2;
        const unsigned turn = before + s + 1;
        float sum[SEQ][4];
#pragma unroll
        for (int i = 0; i < SEQ * 4; ++i) sum[i / 4][i % 4] = part == i % 4 ? input[i / 4] : 0.0f;
        if (s + 1 < T) load(direction ? t - 1 : t + 1);
#pragma unroll
        for (int q = 0; q < SEQ; ++q) {
            const float4* from = reinterpret_cast<const float4*>(state[now][q] + part * 4);
#pragma unroll
            for (int k = 0; k < INPUTS; k += 4) {
                const float4 h = from[k / 4 * 8];
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    sum[q][g] = fmaf(held[k][g], h.x, sum[q][g]);
                    sum[q][g] = fmaf(held[k + 1][g], h.y, sum[q][g]);
                    sum[q][g] = fmaf(held[k + 2][g], h.z, sum[q][g]);
                    sum[q][g] = fmaf(held[k + 3][g], h.w, sum[q][g]);
                }
            }
            // Halve the lanes and the gates of each together: a lane ends with gate part % 4.
            const bool odd = part & 1, high = part & 2;
            float a = odd ? sum[q][1] : sum[q][0], b = odd ? sum[q][3] : sum[q][2];
            a += __shfl_xor_sync(0xffffffffu, odd ? sum[q][0] : sum[q][1], 1);
            b += __shfl_xor_sync(0xffffffffu, odd ? sum[q][2] : sum[q][3], 1);
            float g = high ? b : a;
            g += __shfl_xor_sync(0xffffffffu, high ? a : b, 2);
            g += __shfl_xor_sync(0xffffffffu, g, 4);
            // One form for the gates and the input, which takes fewer instructions than both functions of the library.
            const bool gate = part % 4 != 2;
            g = pd_sigmoid(gate ? g : 2.0f * g);
            g = gate ? g : fmaf(2.0f, g, -1.0f);
            const float forget = __shfl_xor_sync(0xffffffffu, g, 1);
            const float update = __shfl_xor_sync(0xffffffffu, g, 2);
            const float output = __shfl_xor_sync(0xffffffffu, g, 3);
            if (part == 0) {
                cell[q] = forget * cell[q] + g * update;
                const float h = output * fmaf(2.0f, pd_sigmoid(2.0f * cell[q]), -1.0f);
                state[1 - now][q][unit] = h;
                if (s + 1 < T) swap[((1 - now) * 2 + q) * PD_HID + unit] = (unsigned long long)turn << 32 | __float_as_uint(h);
                out[(frames[q] + t) * (2 * PD_HID) + direction * PD_HID + unit] = h;
            }
        }
        if (s + 1 == T) break;
        if (lane < SEQ * UNITS) {
            const int q = lane / UNITS, other = (1 - half) * UNITS + lane % UNITS;
            unsigned long long word;
            do word = swap[((1 - now) * 2 + q) * PD_HID + other];
            while ((unsigned)(word >> 32) != turn);
            state[1 - now][q][other] = __uint_as_float((unsigned)word);
        }
        __syncthreads();
    }
    if (lane == 0) *turns = before + T - 1;
}

#define PD_LSTM(SEQ)                                                                                        \
    extern "C" __global__ void __launch_bounds__(512, 1) pd_lstm_##SEQ(                                     \
        const float* __restrict__ gx,   /* [B, T, 1024]: W_ih x + b for both directions */                  \
        const float* __restrict__ whh,  /* [2 * 512, 128], row 4 * unit + gate */                           \
        float* __restrict__ out,        /* [B, T, 256] */                                                   \
        volatile unsigned long long* swap, unsigned* turns, int T, int B)                                   \
    {                                                                                                       \
        pd_lstm<SEQ>(gx, whh, out, swap, turns, T, B);                                                      \
    }
PD_LSTM(1)
PD_LSTM(2)

// The same recurrence on tensor cores, for eight sequences at a time: the products are those of pd_linear_pairs, with W_hh
// in registers. Eight blocks take a group, four per direction with 32 units each. A warp has the four gates of four units, and a
// thread one gate of two units in two sequences. Four neighbours then trade, so that each has all gates of one cell.
#define PD_LSTM_SEQ 8
#define PD_LSTM_PARTS 4
extern "C" __global__ void __launch_bounds__(256) pd_lstm_pairs(
    const float* __restrict__ gx, const float* __restrict__ whh, float* __restrict__ out,
    volatile unsigned long long* swap, unsigned* turns, int T, int B)
{
    constexpr int SEQ = PD_LSTM_SEQ, PARTS = PD_LSTM_PARTS, UNITS = PD_HID / PARTS;
    // The high and the low parts, in the order in which the threads of a warp hold them for a product: a thread reads four
    // words in a row. Any other order makes the threads wait for each other's memory banks.
    __shared__ __align__(16) unsigned short state[2][2][SEQ * PD_HID];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gate = lane >> 2 & 3;
    const int part = blockIdx.x % PARTS, direction = blockIdx.x / PARTS % 2, group = blockIdx.x / (2 * PARTS);
    const int row = direction * PD_GATES + 4 * (part * UNITS + warp * 4) + (lane >> 2);  // and the one eight below
    unsigned high[PD_HID / 8][2], low[PD_HID / 8][2];
#pragma unroll
    for (int i = 0; i < PD_HID / 4; ++i) {
        const float2 v = *reinterpret_cast<const float2*>(whh + (size_t)(row + i % 2 * 8) * PD_HID + i / 2 * 8 + (lane & 3) * 2);
        const uint2 w = pd_pairs(v.x, v.y);
        high[i / 2][i % 2] = w.x;
        low[i / 2][i % 2] = w.y;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) reinterpret_cast<unsigned*>(state[0])[tid + i * 256] = 0u;
    // A missing sequence of the last group repeats the last one, and does not write.
    const int frames[2] = {min(group * SEQ + (lane & 3) * 2, B - 1) * T, min(group * SEQ + (lane & 3) * 2 + 1, B - 1) * T};
    float input[4], cell = 0.0f;
    auto load = [&](int t) {
#pragma unroll
        for (int i = 0; i < 4; ++i) input[i] = gx[(size_t)(frames[i % 2] + t) * (2 * PD_GATES) + row + i / 2 * 8];
    };
    load(direction ? T - 1 : 0);
    const int odd = gate & 1, upper = gate >> 1;
    const int unit = part * UNITS + warp * 4 + (lane >> 4) + 2 * upper, q = (lane & 3) * 2 + odd;
    swap += (size_t)(group * 2 + direction) * (2 * SEQ * PD_HID);
    turns += (group * 2 + direction) * PARTS + part;
    const unsigned before = *turns;  // equal for the four parts
    __syncthreads();
    for (int s = 0; s < T; ++s) {
        const int t = direction ? T - 1 - s : s, now = s % 2;
        const unsigned turn = before + s + 1;
        const float now_input[4] = {input[0], input[1], input[2], input[3]};
        if (s + 1 < T) load(direction ? t - 1 : t + 1);
        // Tensor cores cut the end off a sum instead of rounding it. So they add up 16 products only, the small ones first,
        // and FP32 additions do the rest.
        unsigned h[PD_HID / 32][2][4];
        float part16[PD_HID / 16][4];
#pragma unroll
        for (int i = 0; i < PD_HID / 32 * 2; ++i) {
            const uint4 four = reinterpret_cast<const uint4*>(state[now][i % 2])[i / 2 * 32 + lane];
            h[i / 2][i % 2][0] = four.x; h[i / 2][i % 2][1] = four.y; h[i / 2][i % 2][2] = four.z; h[i / 2][i % 2][3] = four.w;
        }
#pragma unroll
        for (int i = 0; i < PD_HID / 4; ++i) part16[i / 4][i % 4] = 0.0f;
#pragma unroll
        for (int i = 0; i < 3 * (PD_HID / 16); ++i) {
            const int k = i % (PD_HID / 16), form = i / (PD_HID / 16);  // high W by low x, low W by high x, high by high
            const unsigned(*w)[2] = (form == 1 ? low : high) + 2 * k, *x = h[k / 2][form == 0] + k % 2 * 2;
            float* a = part16[k];
            tf_mma_m16n8k16_f16_f32_compat(a[0], a[1], a[2], a[3], w[0][0], w[0][1], w[1][0], w[1][1], x[0], x[1], a[0], a[1], a[2], a[3]);
        }
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int n = PD_HID / 32; n > 0; n /= 2)
#pragma unroll
                for (int k = 0; k < n; ++k) part16[k][i] += part16[k + n][i];
            const float g = fmaf(part16[0][i], PD_PAIR_PRODUCT, now_input[i]), y = pd_sigmoid(gate != 2 ? g : 2.0f * g);
            v[i] = gate != 2 ? y : fmaf(2.0f, y, -1.0f);
        }
        // Gates by cells, transposed: first between neighbours in gate, then between pairs of them.
        float even[2], uneven[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float keep = odd ? v[2 * i + 1] : v[2 * i], got = __shfl_xor_sync(0xffffffffu, odd ? v[2 * i] : v[2 * i + 1], 4);
            even[i] = odd ? got : keep;
            uneven[i] = odd ? keep : got;
        }
        const float keep0 = upper ? even[1] : even[0], got0 = __shfl_xor_sync(0xffffffffu, upper ? even[0] : even[1], 8);
        const float keep1 = upper ? uneven[1] : uneven[0], got1 = __shfl_xor_sync(0xffffffffu, upper ? uneven[0] : uneven[1], 8);
        const float in = upper ? got0 : keep0, update = upper ? keep0 : got0, forget = upper ? got1 : keep1, output = upper ? keep1 : got1;
        cell = forget * cell + in * update;
        const float y = output * fmaf(2.0f, pd_sigmoid(2.0f * cell), -1.0f);
        if (group * SEQ + q < B) out[(size_t)(frames[odd] + t) * (2 * PD_HID) + direction * PD_HID + unit] = y;
        if (s + 1 == T) break;
        volatile unsigned long long* board = swap + (1 - now) * SEQ * PD_HID;
        board[q * PD_HID + unit] = (unsigned long long)turn << 32 | __float_as_uint(y);
        auto keep = [&](int seq, int place, float x) {
            const uint2 w = pd_pairs(x, 0.0f);
            const int at = ((place / 32 * 32 + seq * 4 + place % 8 / 2) * 4 + place / 8 % 4) * 2 + place % 2;
            state[1 - now][0][at] = (unsigned short)w.x;
            state[1 - now][1][at] = (unsigned short)w.y;
        };
        keep(q, unit, y);
        unsigned long long word[PARTS - 1];
        bool there;
        do {
            there = true;
#pragma unroll
            for (int i = 0; i < PARTS - 1; ++i) {
                word[i] = board[warp * PD_HID + (part + 1 + i) % PARTS * UNITS + lane];
                there = there && (unsigned)(word[i] >> 32) == turn;
            }
        } while (!there);
#pragma unroll
        for (int i = 0; i < PARTS - 1; ++i) keep(warp, (part + 1 + i) % PARTS * UNITS + lane, __uint_as_float((unsigned)word[i]));
        __syncthreads();
    }
    if (tid == 0) *turns = before + T - 1;
}

// Classifier Linear(128 -> C) + LogSoftmax, one warp per frame (8 frames per block).
extern "C" __global__ void __launch_bounds__(256) pd_cls_logsoftmax(
    const float* __restrict__ x, const float* __restrict__ W, const float* __restrict__ bias,
    float* __restrict__ out, int M, int C)
{
    const int m = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (m >= M) return;
    const float4 xv = reinterpret_cast<const float4*>(x + (size_t)m * PD_HID)[lane];
    float logits[8];
    float mx = -INFINITY;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        float v = -INFINITY;
        if (c < C) {
            const float4 w = reinterpret_cast<const float4*>(W + (size_t)c * PD_HID)[lane];
            v = tf_warp_sum(w.x * xv.x + w.y * xv.y + w.z * xv.z + w.w * xv.w) + bias[c];
        }
        logits[c] = v;
        mx = fmaxf(mx, v);
    }
    float se = 0.0f;
#pragma unroll
    for (int c = 0; c < 8; ++c)
        if (c < C) se += expf(logits[c] - mx);
    const float lse = mx + logf(se);
    float mine = 0.0f;
#pragma unroll
    for (int c = 0; c < 8; ++c)
        if (lane == c) mine = logits[c];
    if (lane < C) out[(size_t)m * C + lane] = mine - lse;
}

// =========================================================================
// Stage 2: Kaldi fbank (one frame per block, 256 threads)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256) pd_fbank(
    const float* __restrict__ wav, const float* __restrict__ window, const float2* __restrict__ twiddle,
    const float* __restrict__ mel, const int2* __restrict__ mel_range, float* __restrict__ fb,
    int N, int T, float scale, float preemph, float log_floor)
{
    __shared__ float s_fr[PD_FRAME];
    __shared__ float2 s_z[PD_FFT];
    __shared__ float s_pow[PD_FFT / 2];
    __shared__ float scratch[32];
    const int t = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const float* x = wav + (size_t)b * (size_t)N + (size_t)t * 160;
    float s = 0.0f;
    for (int i = tid; i < PD_FRAME; i += 256) {
        const float v = x[i] * scale;
        s_fr[i] = v;
        s += v;
    }
    const float mean = pd_block_sum(s, scratch) / (float)PD_FRAME;
    for (int i = tid; i < PD_FFT; i += 256) {
        float v = 0.0f;
        if (i < PD_FRAME) {
            const float cur = s_fr[i] - mean;
            const float prev = s_fr[i > 0 ? i - 1 : 0] - mean;
            v = (cur - preemph * prev) * window[i];
        }
        s_z[__brev((unsigned)i) >> 23] = make_float2(v, 0.0f);
    }
    __syncthreads();
    for (int len = 2; len <= PD_FFT; len <<= 1) {
        const int half_len = len >> 1;
        const int grp = tid / half_len, pos = tid % half_len;
        const int i0 = grp * len + pos, i1 = i0 + half_len;
        const float2 w = twiddle[pos * (PD_FFT / len)];
        const float2 u = s_z[i0], v = s_z[i1];
        const float2 tv = make_float2(v.x * w.x - v.y * w.y, v.x * w.y + v.y * w.x);
        __syncthreads();
        s_z[i0] = make_float2(u.x + tv.x, u.y + tv.y);
        s_z[i1] = make_float2(u.x - tv.x, u.y - tv.y);
        __syncthreads();
    }
    const float2 z = s_z[tid];
    s_pow[tid] = z.x * z.x + z.y * z.y;
    __syncthreads();
    if (tid < PD_MELS) {
        const int2 r = mel_range[tid];
        const float* mrow = mel + (size_t)tid * (PD_FFT / 2);
        float e = 0.0f;
        for (int k = r.x; k < r.y; ++k) e = fmaf(mrow[k], s_pow[k], e);
        fb[((size_t)b * T + t) * PD_MELS + tid] = logf(pd_atleast(e, log_floor));
    }
}

// Per-utterance mean of each mel bin over time: [B, 80]. Grid B, 128 threads.
extern "C" __global__ void __launch_bounds__(128) pd_fbank_mean(
    const float* __restrict__ fb, float* __restrict__ mean, int T)
{
    const int tid = threadIdx.x;
    if (tid >= PD_MELS) return;
    const float* f = fb + (size_t)blockIdx.x * T * PD_MELS + tid;
    float s = 0.0f;
    for (int t = 0; t < T; ++t) s += f[(size_t)t * PD_MELS];
    mean[(size_t)blockIdx.x * PD_MELS + tid] = s / (float)T;
}

// ResNet stem: centered fbank (H = mel, W = time) -> Conv2d(1 -> 32, 3x3, pad 1) + bias +
// ReLU. One thread per output pixel. store(b, pixel, c4, v) keeps channels 4 c4 .. 4 c4 + 3.
template <class Store>
__device__ __forceinline__ void pd_stem(
    const float* __restrict__ fb, const float* __restrict__ mean, const float* __restrict__ w,
    const float* __restrict__ bias, int H, int W, Store store)
{
    __shared__ __align__(16) float s_w[9 * 32];
    __shared__ __align__(16) float s_b[32];
    const int tid = threadIdx.x;
    for (int i = tid; i < 9 * 32; i += 256) s_w[i] = w[i];
    if (tid < 32) s_b[tid] = bias[tid];
    __syncthreads();
    const int b = blockIdx.y;
    const int pix = blockIdx.x * 256 + tid;
    if (pix >= H * W) return;
    const int oy = pix / W, ox = pix % W;
    float in[9];
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        const int iy = oy + tap / 3 - 1, ix = ox + tap % 3 - 1;
        const bool ok = iy >= 0 && iy < H && ix >= 0 && ix < W;
        in[tap] = ok ? fb[((size_t)b * W + ix) * PD_MELS + iy] - mean[(size_t)b * PD_MELS + iy] : 0.0f;
    }
#pragma unroll
    for (int c4 = 0; c4 < 8; ++c4) {
        float4 acc = reinterpret_cast<const float4*>(s_b)[c4];
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const float4 wv = reinterpret_cast<const float4*>(s_w + tap * 32)[c4];
            acc.x = fmaf(in[tap], wv.x, acc.x);
            acc.y = fmaf(in[tap], wv.y, acc.y);
            acc.z = fmaf(in[tap], wv.z, acc.z);
            acc.w = fmaf(in[tap], wv.w, acc.w);
        }
        store(b, pix, c4, make_float4(pd_atleast(acc.x, 0.0f), pd_atleast(acc.y, 0.0f), pd_atleast(acc.z, 0.0f), pd_atleast(acc.w, 0.0f)));
    }
}

// Output [B, 8, 80, T, 4].
extern "C" __global__ void __launch_bounds__(256) pd_stem_conv(
    const float* __restrict__ fb, const float* __restrict__ mean, const float* __restrict__ w,
    const float* __restrict__ bias, float4* __restrict__ out, int H, int W)
{
    pd_stem(fb, mean, w, bias, H, W, [=](int b, int pix, int c4, float4 v) { out[((size_t)b * 8 + c4) * H * W + pix] = v; });
}

// Output [B, 2, 80, T, 16], less the centre (see "The ResNet in FP16").
extern "C" __global__ void __launch_bounds__(256) pd_stem_conv_half(
    const float* __restrict__ fb, const float* __restrict__ mean, const float* __restrict__ w,
    const float* __restrict__ bias, const uint2* __restrict__ less, const int* __restrict__ slot,
    uint2* __restrict__ out, int H, int W)
{
    const uint2* c = less + (size_t)slot[blockIdx.y] * (PD_SLOT / 2);
    pd_stem(fb, mean, w, bias, H, W, [=](int b, int pix, int c4, float4 v) {
        const uint2 m = c[(c4 / 4 * H + pix / W) * 4 + c4 % 4];
        out[(((size_t)b * 2 + c4 / 4) * H * W + pix) * 4 + c4 % 4] =
            make_uint2(pd_fine_pack(pd_fine_relu(v.x, pd_fine_low(m.x)), pd_fine_relu(v.y, pd_fine_high(m.x))),
                       pd_fine_pack(pd_fine_relu(v.z, pd_fine_low(m.y)), pd_fine_relu(v.w, pd_fine_high(m.y))));
    });
}


// =========================================================================
// Implicit-GEMM FP32 conv, and the Linear layers
// =========================================================================
// An activation of the ResNet lies as [B, C / 4, H, W, 4]: neighbouring pixels of four channels
// share cache lines. With the channels last, a strip of pixels touched one line per pixel, and
// a Winograd block needed more lines at a time than the L1 cache holds.
// Y[m, n] = act(sum_k A[m, k] Wt[k, n] + bias[n] (+ R[m, n])), M = B * Ho * Wo, N = Cout,
// K = ksize^2 * Cin, A the implicit im2col of X. Wt is [K, N] row-major, tap-major as packed.
// BM x BN tile, BK 16 inside one tap (Cin % 16 == 0), TM x TN outputs per thread,
// double-buffered shared memory fed by register prefetch. act: 0 none, 1 ReLU, 2 LeakyReLU.
struct PdConvArgs {
    int B, H, W, Ho, Wo, Cin, Cout, ksize, stride, pad, act;
    float slope;
    int planar;  // [B, C / 4, H, W, 4] instead of [B, H, W, C]
};

template <int BM, int BN, int TM, int TN>
__device__ __forceinline__ void pd_conv_tile(
    const float* __restrict__ X, const float* __restrict__ Wt, const float* __restrict__ bias,
    const float* __restrict__ R, float* __restrict__ Y, const PdConvArgs& p)
{
    constexpr int BK = 16;
    constexpr int NTX = BN / TN, NT = NTX * (BM / TM);
    constexpr int AV = BM * BK / 4 / NT;     // float4 A loads per thread per k-tile
    constexpr int BTOT = BK * BN / 4;        // float4 B loads per k-tile
    constexpr int BV = (BTOT + NT - 1) / NT;
    constexpr int SAP = BM + 4;
    static_assert(AV >= 1 && AV * NT * 4 == BM * BK && TM % 4 == 0 && TN % 4 == 0, "tile shape");
    __shared__ __align__(16) float sA[2][BK][SAP];
    __shared__ __align__(16) float sB[2][BK][BN];

    const int tid = threadIdx.x, tx = tid % NTX, ty = tid / NTX;
    const int M = p.B * p.Ho * p.Wo;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int HWo = p.Ho * p.Wo;
    // Distances in floats between pixels and between groups of four channels.
    const size_t xp = p.planar ? 4 : p.Cin, xc = p.planar ? (size_t)4 * p.H * p.W : 4;
    const size_t yp = p.planar ? 4 : p.Cout, yc = p.planar ? (size_t)4 * HWo : 4;

    // Fixed (row, k4) slots of this thread's A loads and their output pixels.
    int a_row[AV], a_k4[AV], a_iy[AV], a_ix[AV];
    size_t a_base[AV];
#pragma unroll
    for (int v = 0; v < AV; ++v) {
        const int idx = tid + v * NT;
        a_row[v] = idx >> 2;
        a_k4[v] = (idx & 3) * 4;
        const int gm = m0 + a_row[v];
        const int bb = gm / HWo, r = gm % HWo;
        a_iy[v] = gm < M ? (r / p.Wo) * p.stride - p.pad : -0x40000000;
        a_ix[v] = (r % p.Wo) * p.stride - p.pad;
        a_base[v] = (size_t)bb * p.H * p.W * p.Cin;
    }
    const int KT = p.ksize * p.ksize * p.Cin / BK;
    float4 ra[AV], rb[BV];

    auto load = [&](int kt) {
        const int k0 = kt * BK;
        const int tap = k0 / p.Cin, ci0 = k0 - tap * p.Cin;
        const int dy = tap / p.ksize, dx = tap - (tap / p.ksize) * p.ksize;
#pragma unroll
        for (int v = 0; v < AV; ++v) {
            const int iy = a_iy[v] + dy, ix = a_ix[v] + dx;
            ra[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W) {
                ra[v] = *reinterpret_cast<const float4*>(
                    X + a_base[v] + ((size_t)iy * p.W + ix) * xp + (size_t)((ci0 + a_k4[v]) / 4) * xc);
            }
        }
#pragma unroll
        for (int v = 0; v < BV; ++v) {
            const int idx = tid + v * NT;
            const int k = idx / (BN / 4), n4 = (idx % (BN / 4)) * 4;
            if (BTOT % NT == 0 || idx < BTOT)
                rb[v] = *reinterpret_cast<const float4*>(Wt + (size_t)(k0 + k) * p.Cout + n0 + n4);
        }
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int v = 0; v < AV; ++v) {
            sA[buf][a_k4[v] + 0][a_row[v]] = ra[v].x;
            sA[buf][a_k4[v] + 1][a_row[v]] = ra[v].y;
            sA[buf][a_k4[v] + 2][a_row[v]] = ra[v].z;
            sA[buf][a_k4[v] + 3][a_row[v]] = ra[v].w;
        }
#pragma unroll
        for (int v = 0; v < BV; ++v) {
            const int idx = tid + v * NT;
            const int k = idx / (BN / 4), n4 = (idx % (BN / 4)) * 4;
            if (BTOT % NT == 0 || idx < BTOT) *reinterpret_cast<float4*>(&sB[buf][k][n4]) = rb[v];
        }
    };

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    load(0);
    store(0);
    __syncthreads();
    for (int kt = 0; kt < KT; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < KT) load(kt + 1);
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float av[TM], bv[TN];
#pragma unroll
            for (int i = 0; i < TM; i += 4) {
                const float4 t4 = *reinterpret_cast<const float4*>(&sA[buf][k][ty * TM + i]);
                av[i] = t4.x; av[i + 1] = t4.y; av[i + 2] = t4.z; av[i + 3] = t4.w;
            }
#pragma unroll
            for (int j = 0; j < TN; j += 4) {
                const float4 t4 = *reinterpret_cast<const float4*>(&sB[buf][k][tx * TN + j]);
                bv[j] = t4.x; bv[j + 1] = t4.y; bv[j + 2] = t4.z; bv[j + 3] = t4.w;
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        if (kt + 1 < KT) store(buf ^ 1);
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < TN; j += 4) {
        const int gn = n0 + tx * TN + j;
        const float4 bb = *reinterpret_cast<const float4*>(bias + gn);
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int gm = m0 + ty * TM + i;
            if (gm >= M) continue;
            const size_t o = (size_t)(gm / HWo) * HWo * p.Cout + (gm % HWo) * yp + (size_t)(gn / 4) * yc;
            float4 v = make_float4(acc[i][j] + bb.x, acc[i][j + 1] + bb.y, acc[i][j + 2] + bb.z, acc[i][j + 3] + bb.w);
            if (R) {
                const float4 r4 = *reinterpret_cast<const float4*>(R + o);
                v.x += r4.x; v.y += r4.y; v.z += r4.z; v.w += r4.w;
            }
            if (p.act == 1) {
                v.x = pd_atleast(v.x, 0.0f); v.y = pd_atleast(v.y, 0.0f);
                v.z = pd_atleast(v.z, 0.0f); v.w = pd_atleast(v.w, 0.0f);
            } else if (p.act == 2) {
                v.x = pd_lrelu(v.x, p.slope); v.y = pd_lrelu(v.y, p.slope);
                v.z = pd_lrelu(v.z, p.slope); v.w = pd_lrelu(v.w, p.slope);
            }
            *reinterpret_cast<float4*>(Y + o) = v;
        }
    }
}

// Cout (N) % 64 == 0: 128 x 64 tile, 8 x 4 per thread, 256 threads.
extern "C" __global__ void __launch_bounds__(256) pd_conv_128x64(
    const float* __restrict__ X, const float* __restrict__ Wt, const float* __restrict__ bias,
    const float* __restrict__ R, float* __restrict__ Y, PdConvArgs p)
{
    pd_conv_tile<128, 64, 8, 4>(X, Wt, bias, R, Y, p);
}

// A Linear layer with N % 64 == 0: Y[m, n] = act(sum_k X[m, k] Wt[k, n] + bias[n]), LeakyReLU if act is set.
// X and Y have the channels last, and Wt was transposed once at create. pd_conv_128x64 without the pixels: grid (N / 64, ceil(M / 128)), 256 threads, 8 x 4 outputs each.
extern "C" __global__ void __launch_bounds__(256) pd_linear(
    const float* __restrict__ X, const float* __restrict__ Wt, const float* __restrict__ bias, float* __restrict__ Y,
    int M, int N, int K, int act, float slope)
{
    constexpr int BM = 128, BN = 64, TM = 8, TN = 4, KC = 16, NT = 256, ACROSS = BN / TN, SAP = BM + 4;
    constexpr int AV = BM * KC / 4 / NT;
    __shared__ __align__(16) float sA[KC][SAP];
    __shared__ __align__(16) float sB[KC][BN];
    const int tid = threadIdx.x, tx = tid % ACROSS, ty = tid / ACROSS;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    float4 ra[AV], rb;
    auto load = [&](int k0) {
#pragma unroll
        for (int v = 0; v < AV; ++v) {
            const int i = tid + v * NT, m = m0 + i / 4;
            ra[v] = m < M ? *reinterpret_cast<const float4*>(X + (size_t)m * K + k0 + i % 4 * 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        rb = *reinterpret_cast<const float4*>(Wt + (size_t)(k0 + ty) * N + n0 + tx * 4);
    };
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    load(0);
    for (int k0 = 0; k0 < K; k0 += KC) {
        __syncthreads();
#pragma unroll
        for (int v = 0; v < AV; ++v) {
            const int i = tid + v * NT;
            float* to = &sA[i % 4 * 4][i / 4];
            to[0] = ra[v].x; to[SAP] = ra[v].y; to[2 * SAP] = ra[v].z; to[3 * SAP] = ra[v].w;
        }
        *reinterpret_cast<float4*>(&sB[ty][tx * 4]) = rb;
        __syncthreads();
        if (k0 + KC < K) load(k0 + KC);
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const float4* a4 = reinterpret_cast<const float4*>(&sA[k][ty * TM]);
            const float4 b = *reinterpret_cast<const float4*>(&sB[k][tx * 4]);
            float a[TM];
#pragma unroll
            for (int i = 0; i < TM; i += 4) { const float4 t = a4[i / 4]; a[i] = t.x; a[i + 1] = t.y; a[i + 2] = t.z; a[i + 3] = t.w; }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                acc[i][0] = fmaf(a[i], b.x, acc[i][0]);
                acc[i][1] = fmaf(a[i], b.y, acc[i][1]);
                acc[i][2] = fmaf(a[i], b.z, acc[i][2]);
                acc[i][3] = fmaf(a[i], b.w, acc[i][3]);
            }
        }
    }
    const int n = n0 + tx * TN;
    const float4 more = *reinterpret_cast<const float4*>(bias + n);
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int m = m0 + ty * TM + i;
        if (m >= M) continue;
        float4 v = make_float4(acc[i][0] + more.x, acc[i][1] + more.y, acc[i][2] + more.z, acc[i][3] + more.w);
        if (act) v = make_float4(pd_lrelu(v.x, slope), pd_lrelu(v.y, slope), pd_lrelu(v.z, slope), pd_lrelu(v.w, slope));
        *reinterpret_cast<float4*>(Y + (size_t)m * N + n) = v;
    }
}

// pd_linear on tensor cores, with the accuracy of FP32. Each operand is the sum of two FP16 numbers, and of the four
// products only that of the two low parts is left out, which a sum in FP32 would lose anyway. Plain FP16 changes the
// speaker of a few frames in ten thousand. Wt comes from pd_linear_pairs_weights. Grid (N / 128, ceil(M / 128)), 256 threads, a warp has
// 32 rows x 64 outputs. Shared memory has both operands in the order in which the threads of a warp hold them, four words
// for a thread in a row: X as [16 rows][part][thread], W as [8 outputs][thread] with both parts.
extern "C" __global__ void __launch_bounds__(256) pd_linear_pairs(
    const float* __restrict__ X, const uint4* __restrict__ Wt, const float* __restrict__ bias, float* __restrict__ Y,
    int M, int N, int K, int act, float slope)
{
    constexpr int SIDE = 128, KC = 16, NT = 256, QUADS = SIDE * KC / 4, EACH = QUADS / NT;
    __shared__ __align__(16) unsigned sX[SIDE / 16][2][32][4];
    __shared__ uint4 sW[SIDE / 8][32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int m0 = blockIdx.y * SIDE, n0 = blockIdx.x * SIDE, down = warp % 4 * 32, across = warp / 4 * 64;
    const uint4* weights = Wt + (size_t)blockIdx.x * (K / KC) * QUADS + tid;
    const float* rows = X + (size_t)(m0 + tid / 4) * K + tid % 4 * 4;
    float4 x[EACH];
    uint4 w[EACH];
    auto load = [&]() {  // and go to the next KC inputs
#pragma unroll
        for (int v = 0; v < EACH; ++v) {
            x[v] = m0 + tid / 4 + v * (NT / 4) < M ? *reinterpret_cast<const float4*>(rows + v * (NT / 4) * K) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            w[v] = weights[v * NT];
        }
        rows += KC;
        weights += QUADS;
    };
    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i / 32][i / 4 % 8][i % 4] = 0.0f;
    load();
    for (int k0 = 0; k0 < K; k0 += KC) {
        __syncthreads();
#pragma unroll
        for (int v = 0; v < EACH; ++v) {
            const int i = tid + v * NT, m = i / 4, quad = i % 4, at = m % 8 * 4 + quad % 2 * 2, word = quad / 2 * 2 + m % 16 / 8;
            const uint2 a = pd_pairs(x[v].x, x[v].y), b = pd_pairs(x[v].z, x[v].w);
            sX[m / 16][0][at][word] = a.x;
            sX[m / 16][0][at + 1][word] = b.x;
            sX[m / 16][1][at][word] = a.y;
            sX[m / 16][1][at + 1][word] = b.y;
            sW[i / 32][i % 32] = w[v];
        }
        __syncthreads();
        if (k0 + KC < K) load();
        const uint4* mine = reinterpret_cast<const uint4*>(sX[warp % 4 * 2][0][lane]);
        const uint4 a[2][2] = {{mine[0], mine[32]}, {mine[64], mine[96]}};  // [rows][part]
        const uint4* columns = sW[warp / 4 * 8] + lane;
        uint4 b[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) b[h] = columns[h * 32];
        // As in pd_lstm_pairs: sums of 16 products on the tensor cores, the small ones first, and FP32 additions for the rest.
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float part[8][4];
#pragma unroll
            for (int i = 0; i < 32; ++i) part[i / 4][i % 4] = 0.0f;
#pragma unroll
            for (int i = 0; i < 24; ++i) {
                const int form = i / 8;  // low x by high W, high x by low W, high by high
                float* c = part[i % 8];
                const uint4 x = a[r][form == 0], w = b[i % 8];
                tf_mma_m16n8k16_f16_f32_compat(c[0], c[1], c[2], c[3], x.x, x.y, x.z, x.w, form == 1 ? w.z : w.x, form == 1 ? w.w : w.y, c[0], c[1], c[2], c[3]);
            }
#pragma unroll
            for (int i = 0; i < 32; ++i) acc[r][i / 4][i % 4] += part[i / 4][i % 4];
        }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const int n = n0 + across + 8 * h + (lane & 3) * 2;
        const float2 more = *reinterpret_cast<const float2*>(bias + n);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = m0 + down + 8 * i + (lane >> 2);
            float2 v = make_float2(fmaf(acc[i / 2][h][i % 2 * 2], PD_PAIR_PRODUCT, more.x), fmaf(acc[i / 2][h][i % 2 * 2 + 1], PD_PAIR_PRODUCT, more.y));
            if (act) v = make_float2(pd_lrelu(v.x, slope), pd_lrelu(v.y, slope));
            if (m < M) *reinterpret_cast<float2*>(Y + (size_t)m * N + n) = v;
        }
    }
}

// Weights [N, K] in FP32 -> [N / 128][K / 16][16][32][4], sW of pd_linear_pairs for every 16 inputs: a thread has the high
// parts for the first and the last eight inputs, and then the low ones.
extern "C" __global__ void __launch_bounds__(256) pd_linear_pairs_weights(
    const float* __restrict__ W, unsigned* __restrict__ out, int N, int K)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * K / 2) return;
    const int n = i / (K / 2), k = i % (K / 2) * 2;
    const uint2 v = pd_pairs(W[2 * i], W[2 * i + 1]);
    unsigned* to = out + ((size_t)(n / 128 * (K / 16) + k / 16) * (16 * 32) + n % 128 / 8 * 32 + n % 8 * 4 + k % 8 / 2) * 4 + k % 16 / 8;
    to[0] = v.x;
    to[2] = v.y;
}

// Cout == 32: 128 x 32 tile, 4 x 4 per thread, 256 threads.
extern "C" __global__ void __launch_bounds__(256) pd_conv_128x32(
    const float* __restrict__ X, const float* __restrict__ Wt, const float* __restrict__ bias,
    const float* __restrict__ R, float* __restrict__ Y, PdConvArgs p)
{
    pd_conv_tile<128, 32, 4, 4>(X, Wt, bias, R, Y, p);
}

// The stride-1 3x3 convolutions of WeSpeaker, with bias, residual and ReLU as in pd_conv_tile.
// Winograd F(4x4, 3x3) as in tf_cuda_winograd.cuh, but a block takes 16 tiles of one tile row, so
// its input is one strip of 6 x 66 pixels. All threads fetch that strip two rounds of channels
// ahead, one or two pixels each. When every transform thread fetched its own 36 values, the block waited
// for them longer than for anything else.
struct PdWino {
    static constexpr int T = 16, CIN = 4, COUT = 32, PLANES = 36, ROUNDS = 2;
    static constexpr int TM = 8, TN = 8;                     // tiles and outputs per product thread
    static constexpr int DOWN = T / TM, ACROSS = COUT / TN;
    static constexpr int PRODUCT = PLANES * DOWN * ACROSS;   // the transform threads come after these
    static constexpr int THREADS = PRODUCT + T * CIN;
    static constexpr int WIDE = 4 * T + 2, PIXELS = 6 * WIDE;
    static constexpr int PITCH = (PIXELS / 32 + 1) * 32 + 1; // channel c starts in memory bank c
    static constexpr int WEIGHTS = CIN * PLANES * COUT, INPUT = CIN * PLANES * T, RAW = CIN * PITCH;
    static constexpr int COLS = COUT / ROUNDS, STEP = TN / ROUNDS, TASKS = T * COLS;
    static constexpr int SHARED = PLANES * TASKS;
    static_assert(WEIGHTS + INPUT + RAW <= SHARED && TASKS <= PRODUCT, "block size");
};

// The pixels of the strip that a thread fetches, and their way into shared memory.
struct PdWinoStrip {
    static constexpr int EACH = 2;
    const float* at[EACH];
    size_t plane;  // floats from four channels to the next four
    int slot[EACH];
    float4 v[EACH];

    __device__ __forceinline__ PdWinoStrip(const float* X, const TfWinograd& p, int b, int y0, int x0) : plane((size_t)p.H * p.W) {
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            // Only transform threads have registers left for a second pixel.
            const int id = threadIdx.x, q = i == 0 ? id : id < PdWino::PRODUCT ? PdWino::PIXELS : id + PdWino::T * PdWino::CIN;
            const int y = y0 + q / PdWino::WIDE - 1, x = x0 + q % PdWino::WIDE - 1;
            slot[i] = q < PdWino::PIXELS ? q : -1;
            at[i] = q < PdWino::PIXELS && y >= 0 && y < p.H && x >= 0 && x < p.W
                ? X + (((size_t)b * (p.Cin / 4) * p.H + y) * p.W + x) * 4 : nullptr;
            v[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __device__ __forceinline__ void fetch(int k) {
#pragma unroll
        for (int i = 0; i < EACH; ++i)
            if (at[i]) v[i] = *reinterpret_cast<const float4*>(at[i] + k * plane);
    }
    __device__ __forceinline__ void put(float* raw) const {
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            if (slot[i] < 0) continue;
            float* o = raw + slot[i];
            o[0] = v[i].x; o[PdWino::PITCH] = v[i].y; o[2 * PdWino::PITCH] = v[i].z; o[3 * PdWino::PITCH] = v[i].w;
        }
    }
};

__device__ __forceinline__ void pd_wino_transform(float* shared, PdWinoStrip& strip, int Cin) {
    const int id = threadIdx.x - PdWino::PRODUCT, lane = id % PdWino::CIN, tile = id / PdWino::CIN;
    float* raw = shared + PdWino::WEIGHTS + PdWino::INPUT;
    float* out = shared + PdWino::WEIGHTS + lane * PdWino::PLANES * PdWino::T + tile;
    const float* in = raw + lane * PdWino::PITCH + 4 * tile;
    for (int k = 0; k < Cin; k += PdWino::CIN) {
        if (k + PdWino::CIN < Cin) strip.fetch(k + PdWino::CIN);
        float v[6][6], u[6][6];
#pragma unroll
        for (int j = 0; j < 6; ++j) {
            const float* r = in + j * PdWino::WIDE;
            const float d[6] = {r[0], r[1], r[2], r[3], r[4], r[5]};
            tf_wino_bt(d, v[j]);
        }
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const float d[6] = {v[0][i], v[1][i], v[2][i], v[3][i], v[4][i], v[5][i]};
            tf_wino_bt(d, u[i]);
        }
        tf_wino_sync();
#pragma unroll
        for (int plane = 0; plane < PdWino::PLANES; ++plane) out[plane * PdWino::T] = u[plane % 6][plane / 6];
        if (k + PdWino::CIN < Cin) strip.put(raw);
        tf_wino_sync();
    }
    // The barriers of the output transform wait for every thread of the block.
#pragma unroll
    for (int i = 0; i < 2 * PdWino::ROUNDS; ++i) tf_wino_sync();
}

extern "C" __global__ void __launch_bounds__(PdWino::THREADS) pd_winograd(
    const float* __restrict__ X, const float* __restrict__ G, const float* __restrict__ bias,
    const float* __restrict__ R, float* __restrict__ Y, TfWinograd p)
{
    using W = PdWino;
    __shared__ __align__(16) float shared[W::SHARED];
    const int groups = p.Cout / W::COUT, group = blockIdx.x % groups, first = blockIdx.x / groups;
    const int strips = ((p.W + 3) / 4 + W::T - 1) / W::T, rows = (p.H + 3) / 4;
    const int b = first / (rows * strips), y0 = first / strips % rows * 4, x0 = first % strips * 4 * W::T;
    PdWinoStrip strip(X, p, b, y0, x0);
    float* raw = shared + W::WEIGHTS + W::INPUT;
    strip.fetch(0);
    tf_wino_sync();
    strip.put(raw);
    tf_wino_sync();
    if (threadIdx.x >= W::PRODUCT) {
        pd_wino_transform(shared, strip, p.Cin);
        return;
    }

    constexpr int VECTORS = W::WEIGHTS / 4, FETCH = VECTORS / W::PRODUCT;
    static_assert(FETCH * W::PRODUCT == VECTORS, "every product thread fetches as many weights");
    const int tid = threadIdx.x, plane = tid / (W::DOWN * W::ACROSS);
    const int down = tid / W::ACROSS % W::DOWN * W::TM, right = tid % W::ACROSS;
    const float* a = shared + W::WEIGHTS + plane * W::T + down;
    const float* g = shared + plane * W::COUT + right * W::TN;
    const float4* weights = reinterpret_cast<const float4*>(G) + (size_t)group * p.Cin * (VECTORS / W::CIN) + tid;
    float4 next[FETCH];
    auto fetch = [&](int k) {
#pragma unroll
        for (int i = 0; i < FETCH; ++i) next[i] = weights[(size_t)k * (VECTORS / W::CIN) + i * W::PRODUCT];
    };
    float sum[W::TM][W::TN];
#pragma unroll
    for (int i = 0; i < W::TM * W::TN; ++i) sum[i / W::TN][i % W::TN] = 0.0f;
    fetch(0);
    if (W::CIN < p.Cin) strip.fetch(W::CIN);
    for (int k = 0; k < p.Cin; k += W::CIN) {
        tf_wino_sync();
#pragma unroll
        for (int i = 0; i < FETCH; ++i) reinterpret_cast<float4*>(shared)[tid + i * W::PRODUCT] = next[i];
        if (k + W::CIN < p.Cin) strip.put(raw);
        tf_wino_sync();
        if (k + W::CIN < p.Cin) fetch(k + W::CIN);
        if (k + 2 * W::CIN < p.Cin) strip.fetch(k + 2 * W::CIN);
#pragma unroll
        for (int q = 0; q < W::CIN; ++q) {
            float x[W::TM], w[W::TN];
#pragma unroll
            for (int i = 0; i < W::TM; i += 4) {
                const float4 t = *reinterpret_cast<const float4*>(a + q * W::PLANES * W::T + i);
                x[i] = t.x; x[i + 1] = t.y; x[i + 2] = t.z; x[i + 3] = t.w;
            }
#pragma unroll
            for (int j = 0; j < W::TN; j += 4) {
                const float4 t = *reinterpret_cast<const float4*>(g + q * W::PLANES * W::COUT + j);
                w[j] = t.x; w[j + 1] = t.y; w[j + 2] = t.z; w[j + 3] = t.w;
            }
#pragma unroll
            for (int i = 0; i < W::TM; ++i)
#pragma unroll
                for (int j = 0; j < W::TN; ++j) sum[i][j] = fmaf(x[i], w[j], sum[i][j]);
        }
    }

    // In each round, one thread transforms one output channel of one tile.
    const int col = tid % W::COLS, x1 = x0 + tid / W::COLS * 4;
#pragma unroll
    for (int round = 0; round < W::ROUNDS; ++round) {
        tf_wino_sync();
#pragma unroll
        for (int i = 0; i < W::TM; ++i)
#pragma unroll
            for (int j = 0; j < W::STEP; ++j)
                shared[plane * W::TASKS + (down + i) * W::COLS + right * W::STEP + j] = sum[i][round * W::STEP + j];
        tf_wino_sync();
        if (tid >= W::TASKS || x1 >= p.W) continue;
        const int n = group * W::COUT + col / W::STEP * W::TN + round * W::STEP + col % W::STEP;
        const float shift = bias[n];
        const size_t corner = (((size_t)b * (p.Cout / 4) + n / 4) * p.H + y0) * p.W + x1;
        float half[4][6];
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            float m[6], y[4];
#pragma unroll
            for (int j = 0; j < 6; ++j) m[j] = shared[(6 * j + i) * W::TASKS + tid];
            tf_wino_at(m, y);
#pragma unroll
            for (int j = 0; j < 4; ++j) half[j][i] = y[j];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float y[4];
            tf_wino_at(half[j], y);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (y0 + j >= p.H || x1 + i >= p.W) continue;
                const size_t o = (corner + (size_t)j * p.W + i) * 4 + n % 4;
                float v = y[i] + shift;
                if (R) v += R[o];
                Y[o] = pd_atleast(v, 0.0f);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) pd_winograd_weights(
    const float* __restrict__ W, float* __restrict__ G, int Cin, int Cout)
{
    tf_winograd_weights(G, Cin, Cout, [=](int tap, int k, int n) { return W[((size_t)tap * Cin + k) * Cout + n]; });
}

// Weighted temporal statistics pooling. Grid (S * 10, B): a block has one row of the image, a thread one channel.
// feat(b, c, h, t) reads one feature, less centre(b, c, h); statistics [B * S, 5120] are ordered (c f) as in
// rearrange("b c f t -> b (c f) t"). Weights follow pyannote StatsPool: nearest-resampled
// mask w_t (index table from the host in IEEE float), v1 = sum(w) + 1e-8,
// var = sum(w (x - mean)^2) / (v1 - sum(w^2) / v1 + 1e-8). Unweighted: mean and unbiased
// std. The max(., 0) matches the Metal kernel (sum(w)^2 >= sum(w^2) for w >= 0).
template <class Feature, class Centre>
__device__ __forceinline__ void pd_tstp(
    Feature feat, Centre centre, const float* __restrict__ mask, const int* __restrict__ widx,
    float* __restrict__ stats, int Tp, int Fw, int S, int has_w)
{
    __shared__ float s_w[PD_POOL_TMAX];
    __shared__ float scratch[32];
    const int s = blockIdx.x / PD_FEAT_H, h = blockIdx.x % PD_FEAT_H, b = blockIdx.y, tid = threadIdx.x;
    float sw = 0.0f, sw2 = 0.0f;
    for (int t = tid; t < Tp; t += 256) {
        const float w = has_w ? mask[((size_t)b * S + s) * Fw + widx[t]] : 1.0f;
        s_w[t] = w;
        sw += w;
        sw2 = fmaf(w, w, sw2);
    }
    sw = pd_block_sum(sw, scratch);
    sw2 = pd_block_sum(sw2, scratch);
    const float v1 = has_w ? sw + 1e-8f : (float)Tp;
    const float denom = has_w ? fmaxf(v1 - sw2 / v1, 0.0f) + 1e-8f : (float)(Tp - 1);
    float* o = stats + ((size_t)b * S + s) * PD_STATS;
    static_assert(PD_FEAT_C == 256, "a thread for every channel");
    const int c = tid, f = c * PD_FEAT_H + h;
    float m = 0.0f;
    for (int t = 0; t < Tp; ++t) m = fmaf(feat(b, c, h, t), s_w[t], m);
    m = m / v1;
    // The mean of the centre is the centre, except under an empty mask.
    const float whole = centre(b, c, h), part = whole * (sw / v1), rest = whole - part;
    float q = 0.0f;
    for (int t = 0; t < Tp; ++t) {
        const float dx = feat(b, c, h, t) - m + rest;
        q = fmaf(dx * dx, s_w[t], q);
    }
    o[f] = m + part;
    o[PD_STATS / 2 + f] = sqrtf(q / denom);
}

// The last layer: Y[m, n] = sum_k X[m, k] W[n, k] + bias[n] with K = 5120 and few rows. pd_conv_*
// goes through K in one block, one tile after the other, which takes as long for one row as for
// 128. Here the threads of a block share K. Grid (N / 4, ceil(M / 8)).
extern "C" __global__ void __launch_bounds__(256) pd_long_linear(
    const float* __restrict__ X, const float* __restrict__ W, const float* __restrict__ bias,
    float* __restrict__ Y, int M, int N, int K)
{
    constexpr int ROWS = 8, OUTPUTS = 4;
    __shared__ float part[ROWS * OUTPUTS][8];
    const int tid = threadIdx.x, m0 = blockIdx.y * ROWS, n0 = blockIdx.x * OUTPUTS;
    float acc[ROWS * OUTPUTS];
#pragma unroll
    for (int i = 0; i < ROWS * OUTPUTS; ++i) acc[i] = 0.0f;
    for (int k = tid; k < K; k += 256) {
        float w[OUTPUTS];
#pragma unroll
        for (int j = 0; j < OUTPUTS; ++j) w[j] = W[(size_t)(n0 + j) * K + k];
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (m0 + i >= M) continue;
            const float x = X[(size_t)(m0 + i) * K + k];
#pragma unroll
            for (int j = 0; j < OUTPUTS; ++j) acc[i * OUTPUTS + j] = fmaf(x, w[j], acc[i * OUTPUTS + j]);
        }
    }
#pragma unroll
    for (int i = 0; i < ROWS * OUTPUTS; ++i) {
        const float s = tf_warp_sum(acc[i]);
        if ((tid & 31) == 0) part[i][tid >> 5] = s;
    }
    __syncthreads();
    if (tid >= ROWS * OUTPUTS || m0 + tid / OUTPUTS >= M) return;
    float s = bias[n0 + tid % OUTPUTS];
#pragma unroll
    for (int i = 0; i < 8; ++i) s += part[tid][i];
    Y[(size_t)(m0 + tid / OUTPUTS) * N + n0 + tid % OUTPUTS] = s;
}

// Features [B, 64, 10, Tp, 4].
extern "C" __global__ void __launch_bounds__(256) pd_tstp_stats(
    const float* __restrict__ feat, const float* __restrict__ mask, const int* __restrict__ widx,
    float* __restrict__ stats, int Tp, int Fw, int S, int has_w)
{
    pd_tstp([=](int b, int c, int h, int t) { return feat[((((size_t)b * (PD_FEAT_C / 4) + c / 4) * PD_FEAT_H + h) * Tp + t) * 4 + c % 4]; },
            [](int, int, int) { return 0.0f; }, mask, widx, stats, Tp, Fw, S, has_w);
}

// Features [B, 16, 10, Tp, 16] of the FP16 ResNet. The sums are FP32. Audio with a NaN has a NaN in the mean
// of its features, and mean * 0 brings it here, because the activations cannot carry it.
extern "C" __global__ void __launch_bounds__(256) pd_tstp_stats_half(
    const unsigned* __restrict__ feat, const unsigned* __restrict__ less, const int* __restrict__ slot,
    const float* __restrict__ mean, const float* __restrict__ mask, const int* __restrict__ widx,
    float* __restrict__ stats, int Tp, int Fw, int S, int has_w)
{
    auto read = [](unsigned v, int c) { return (c % 2 ? pd_fine_high(v) : pd_fine_low(v)) * PD_FINE_UP; };
    pd_tstp([=](int b, int c, int h, int t) { return read(feat[((((size_t)b * (PD_FEAT_C / 16) + c / 16) * PD_FEAT_H + h) * Tp + t) * 8 + c % 16 / 2], c); },
            [=](int b, int c, int h) { return mean[(size_t)b * PD_MELS] * 0.0f - read(less[(size_t)slot[b] * PD_SLOT + (c / 16 * PD_FEAT_H + h) * 8 + c % 16 / 2], c); },
            mask, widx, stats, Tp, Fw, S, has_w);
}

// dst[c, r] = src[r, c] for a row-major [rows, cols] matrix (create-time weight layout).
extern "C" __global__ void __launch_bounds__(256) pd_transpose(
    const float* __restrict__ src, float* __restrict__ dst, int rows, int cols)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    const int r = i / cols, c = i % cols;
    dst[(size_t)c * rows + r] = src[i];
}

// =========================================================================
// The ResNet in FP16 on tensor cores
// =========================================================================
// An activation lies as [B, C / 16, H, W, 16]: sixteen channels are one row of a tensor-core
// product. PdConvArgs is the argument of the FP32 kernels above.
//
// FP16 alone is too coarse for this network: a short piece of speech is off by 5e-3 and silence by 2e-2, both
// here and in plain FP16 convolutions. Three things bring every kind of audio below 3e-3:
//
// 1. The centre. Silence, or any frame that stands still, is the same column of numbers at every time, so its
//    rounding errors add up and do not average out. An activation is therefore stored as its difference d to the
//    centre c, the FP32 answer of the network to one frame that lasts forever. For a convolution
//    f(c + d) = f(c) + f(d): pd_still works out f(c) once for a clip, one column per layer, and the products
//    only see d, which is zero where nothing changes. Left and right of the image d is -c. The frame is the one
//    that stands still for longest, or else the mean frame, whose centres are the same for all clips.
// 2. The transform of the convolutions goes along time only and uses the points 0, +-1, inf, so that it is one sum for
//    each number. The weights are rounded up or down so that their errors cancel (pd_along_weights).
// 3. Activations are stored with 12 significant bits, not 11 (pd_fine).
//
// The centres of a clip start slot[b] * PD_SLOT words from the start: behind the first layer -c, and for each
// block f(c), -c in its middle, f(c) and -c at its end. f(c) is [C, H] in FP32 with the bias, -c is an
// activation of width 1.

struct PdHalfArgs {
    int B, H, W, C;
    int plain;  // the output is FP16, for the convolutions that copy it into a product
};

// The FP16 neighbour of a number on the other side of it than exact + error, which is one of the two.
__device__ __forceinline__ float pd_other_half(float exact, float error) {
    const unsigned short bits = __half_as_ushort(__float2half(exact + error));
    const bool up = error < 0.0f;
    return __half2float(__ushort_as_half((unsigned short)((bits & 0x7fffu) == 0 ? (up ? 0x0001u : 0x8001u)
                                                          : up == (bits >> 15 == 0) ? bits + 1u : bits - 1u)));
}

// 3x3 convolution of stride 1 with bias, optional residual and ReLU: Winograd F(2, 3) along time, and the three rows of
// the filter as three products. That is 6 products for an output pixel. F(2x4, 3x3) needs 3, but its 24 planes have to
// be made again for every 32 output channels, and the products waited for them: 32 clips of 10 s took 1.1 to 1.5 times
// as long. Here a transform is one sum, serves up to 64 output channels and all three rows of the filter, and loses so
// little that no plane needs a second number. F(2x2) with the same points needs 4 products, but a tone was off by 6e-3.
//
// A block computes ROWS rows of 16 tiles, 32 pixels, in COUT channels. A warp has five rows of eight channels, or of 16
// in two of the four planes: then a row that it loads serves twice as many products, but two warps have to add up.
// Step s, sixteen input channels: all threads transform RAW into INPUT, then they multiply INPUT by the weights,
// while the pixels and the weights of step s + 1 come in. Shared memory: [LINES][34 pixels][16] as stored,
// [4 planes][LINES][16 tiles][16] in FP16, and by turns the weights [COUT / 32][3 taps][4 planes][32][16].
template <int ROWS_, int COUT_>
struct PdAlong {
    static constexpr int ROWS = ROWS_, COUT = COUT_, PLANES = 4, TAPS = 3, TILES = 16, OWN = 5;
    static constexpr int LINES = ROWS + 2, SPAN = 2 * TILES + 2, HALVES = ROWS / OWN;
    static constexpr int PART = 32 * PLANES * HALVES, THREADS = PART * (COUT / 32);  // PART threads for 32 channels
    static constexpr int RAW = LINES * SPAN * 8, INPUT = PLANES * LINES * TILES * 8, WEIGHTS = TAPS * PLANES * 32 * 8;  // words
    static constexpr int COPIES = (LINES * SPAN * 2 + THREADS - 1) / THREADS, FETCH = WEIGHTS / 4 / PART;
    static constexpr int UNITS = (LINES * TILES * 8 + THREADS - 1) / THREADS;
    static constexpr int BLOCKS = COUT == 64 && ROWS == 5 ? 2 : 1;  // of a core, for the registers of a thread
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    static constexpr int GROUPS = 2;  // of eight channels for a warp. A Turing core loads for as long as it multiplies.
#else
    static constexpr int GROUPS = 1;
#endif
};

// A copy of 16 bytes into shared memory that does not hold up the products.
struct PdCopy {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    uint4 v;
    __device__ __forceinline__ void start(unsigned*, const uint4* from, bool ok) { v = ok ? *from : make_uint4(0u, 0u, 0u, 0u); }
    __device__ __forceinline__ void end(unsigned* to) { *reinterpret_cast<uint4*>(to) = v; }
#else
    __device__ __forceinline__ void start(unsigned* to, const uint4* from, bool ok) { tf_cp_async_16_zero(to, from, ok); }
    __device__ __forceinline__ void end(unsigned*) {}
#endif
};

// acc[r - v][i] += a * w[v] for the taps v that take row r to one of the OWN rows of the warp.
template <int OWN>
__device__ __forceinline__ void pd_along_products(float (&acc)[OWN][4][4], int i, int r, const unsigned (&a)[4], const unsigned (&w)[3][2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // Eight input channels at a time, so that no product waits for the one before it.
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int v = 0; v < 3; ++v) {
            if (r - v < 0 || r - v >= OWN) continue;
            float* c = acc[r - v][i];
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[2 * k]), "r"(a[2 * k + 1]), "r"(w[v][k]));
        }
#else
#pragma unroll
    for (int v = 0; v < 3; ++v) {
        if (r - v < 0 || r - v >= OWN) continue;
        float* c = acc[r - v][i];
        tf_mma_m16n8k16_f16_f32_compat(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], w[v][0], w[v][1], c[0], c[1], c[2], c[3]);
    }
#endif
}

// The thread and block numbers, read anew wherever they stand: beside 80 sums there are few registers, and what follows
// from these numbers would be kept in local memory.
__device__ __forceinline__ int pd_thread() { int v; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(v)); return v; }
__device__ __forceinline__ int pd_block_x() { int v; asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(v)); return v; }
__device__ __forceinline__ int pd_block_y() { int v; asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(v)); return v; }

// Grid C / COUT, ceil(ceil(W / 2) / 16), B * H / ROWS. G is what pd_along_weights writes. H is a multiple of ROWS.
template <class S>
__device__ __forceinline__ void pd_along(
    const uint4* __restrict__ X, const uint4* __restrict__ G, const uint4* __restrict__ aside, const float* __restrict__ still,
    const unsigned* __restrict__ less, const int* __restrict__ slot, const unsigned* R, unsigned* Y, const PdHalfArgs& p)
{
    extern __shared__ __align__(16) unsigned shared[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, half = warp / 4 % S::HALVES, part = tid / S::PART;
    const int n8 = S::GROUPS == 1 ? warp & 3 : (warp & 1) * 2, pair = warp >> 1 & 1;  // with 16 channels, pair has planes 1 and 2
    const int steps = p.C / 16, b = blockIdx.z / (p.H / S::ROWS), y0 = blockIdx.z % (p.H / S::ROWS) * S::ROWS, centre = slot[b];
    unsigned *raw = shared, *input = raw + S::RAW, *weights = input + S::INPUT;
    auto turn = [&](int s) { return weights + (s % 2 * (S::COUT / 32) + part) * S::WEIGHTS; };

    PdCopy pixel[S::COPIES], tap[S::FETCH];
    auto start_pixels = [&](int s) {
        const int t = pd_thread(), x0 = pd_block_y() * 2 * S::TILES;
#pragma unroll
        for (int i = 0; i < S::COPIES; ++i) {
            const int id = t + i * S::THREADS, y = y0 - 1 + id / (2 * S::SPAN), x = x0 - 1 + id % (2 * S::SPAN) / 2;
            if (id >= S::LINES * S::SPAN * 2) continue;
            const bool ok = y >= 0 && y < p.H, inside = x >= 0 && x < p.W;
            const uint4* from = inside ? X + ((size_t)((b * steps + s) * p.H + y) * p.W + x) * 2
                                       : aside + (size_t)centre * (PD_SLOT / 4) + (s * p.H + y) * 2;
            pixel[i].start(raw + id * 4, (ok ? from : X) + id % 2, ok);
        }
    };
    auto end_pixels = [&]() {
#pragma unroll
        for (int i = 0; i < S::COPIES; ++i) {
            const int id = tid + i * S::THREADS;
            if (id < S::LINES * S::SPAN * 2) pixel[i].end(raw + id * 4);
        }
    };
    auto start_weights = [&](int s) {
        const int t = pd_thread() % S::PART;
        const uint4* taps = G + (size_t)((pd_block_x() * (S::COUT / 32) + part) * steps + s) * (S::WEIGHTS / 4) + t;
#pragma unroll
        for (int i = 0; i < S::FETCH; ++i) tap[i].start(turn(s) + (t + i * S::PART) * 4, taps + i * S::PART, true);
    };
    auto end_weights = [&](int s) {
#pragma unroll
        for (int i = 0; i < S::FETCH; ++i) tap[i].end(turn(s) + (tid % S::PART + i * S::PART) * 4);
    };

    float acc[S::OWN][4][4];
#pragma unroll
    for (int i = 0; i < S::OWN * 16; ++i) acc[i / 16][i / 4 % 4][i % 4] = 0.0f;
    start_pixels(0);
    start_weights(0);
    end_pixels();
    end_weights(0);
    for (int s = 0; s < steps; ++s) {
        tf_cp_async_wait_all();
        __syncthreads();
#pragma unroll
        for (int i = 0; i < S::UNITS; ++i) {
            const int id = tid + i * S::THREADS, line = id / (S::TILES * 8), tile = id / 8 % S::TILES, c = id % 8;
            if (S::UNITS * S::THREADS > S::LINES * S::TILES * 8 && line >= S::LINES) continue;
            const unsigned* d = raw + (line * S::SPAN + 2 * tile) * 8 + c;
            unsigned* to = input + (line * S::TILES + tile) * 8 + c;
            const unsigned d0 = d[0], d1 = d[8], d2 = d[16], d3 = d[24];
            const float a0 = pd_fine_low(d0), a1 = pd_fine_low(d1), a2 = pd_fine_low(d2), a3 = pd_fine_low(d3);
            const float b0 = pd_fine_high(d0), b1 = pd_fine_high(d1), b2 = pd_fine_high(d2), b3 = pd_fine_high(d3);
            constexpr int NEXT = S::LINES * S::TILES * 8;
            to[0] = pd_pack((a0 - a2) * PD_FINE_UP, (b0 - b2) * PD_FINE_UP);
            to[NEXT] = pd_pack((a1 + a2) * PD_FINE_UP, (b1 + b2) * PD_FINE_UP);
            to[2 * NEXT] = pd_pack((a2 - a1) * PD_FINE_UP, (b2 - b1) * PD_FINE_UP);
            to[3 * NEXT] = pd_pack((a3 - a1) * PD_FINE_UP, (b3 - b1) * PD_FINE_UP);
        }
        __syncthreads();
        const bool more = s + 1 < steps;
        if (more) {
            start_pixels(s + 1);
            start_weights(s + 1);
        }
        // The sums stay in the registers of the warp to the end. That leaves room for the operands of one row of one
        // plane. The other warps of the core work while they come in.
#pragma unroll
        for (int own = 0; own < S::PLANES / S::GROUPS; ++own) {
            const int plane = S::GROUPS == 1 ? own : pair ? 1 + own : own * 3;
            const unsigned* g = turn(s) + (plane * 32 + n8 * 8 + (lane & 7)) * 8 + (lane >> 3 & 1) * 4;
            const unsigned* in = input + ((plane * S::LINES + S::OWN * half) * S::TILES + (lane & 15)) * 8 + (lane >> 4) * 4;
            constexpr int TAP = S::PLANES * 32 * 8;
            unsigned a[4], w[S::GROUPS][S::TAPS][2];
#pragma unroll
            for (int q = 0; q < S::GROUPS; ++q) {
                tf_ldmatrix_x4(w[q][0][0], w[q][0][1], w[q][1][0], w[q][1][1], g + q * 64 + (lane >> 4) * TAP);
                tf_ldmatrix_x2(w[q][2][0], w[q][2][1], g + q * 64 + 2 * TAP);
            }
#pragma unroll
            for (int r = 0; r < S::OWN + 2; ++r) {
                tf_ldmatrix_x4(a[0], a[1], a[2], a[3], in + r * S::TILES * 8);
#pragma unroll
                for (int q = 0; q < S::GROUPS; ++q) pd_along_products(acc, own * S::GROUPS + q, r, a, w[q]);
            }
        }
        if (more) {
            end_pixels();
            end_weights(s + 1);
        }
    }

    // A tile is two pixels, planes 0 + 1 + 2 and 1 - 2 + 3. A thread makes both for two channels of two tiles in five
    // rows. With 16 channels it makes one of them, from its own sums and what the other warp gives it, for four channels.
    // Either way its registers are halved. Then all that it still needs is fetched together, so that the latency of the
    // memory comes once.
    float sum[S::OWN][4][2];
    if (S::GROUPS == 1) {
#pragma unroll
        for (int i = 0; i < S::OWN * 8; ++i) {
            const int e = i / 4 % 2 * 2 + i % 2, right = i / 2 % 2;
            const auto& m = acc[i / 8];
            sum[i / 8][i / 2 % 4][i % 2] = (right ? m[1][e] - m[2][e] : m[1][e] + m[2][e]) + m[right * 3][e];
        }
    } else {
        __syncthreads();  // no warp needs the weights and the input any more
        float *take = reinterpret_cast<float*>(shared) + warp * 32 * S::OWN * 8 + lane, *give = reinterpret_cast<float*>(shared) + (warp ^ 2) * 32 * S::OWN * 8 + lane;
#pragma unroll
        for (int i = 0; i < S::OWN * 8; ++i) {
            const int e = i / 4 % 2 * 2 + i % 2, q = i / 2 % 2;
            const auto& m = acc[i / 8];
            give[i * 32] = pair ? m[q][e] + m[2 + q][e] : m[2 + q][e];
            sum[i / 8][i / 2 % 4][i % 2] = pair ? m[q][e] - m[2 + q][e] : m[q][e];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < S::OWN * 8; ++i) sum[i / 8][i / 2 % 4][i % 2] += take[i * 32];
    }
    constexpr int PIXELS = 2 / S::GROUPS;
#pragma unroll 1
    for (int q = 0; q < S::GROUPS; ++q) {
        const int n = (blockIdx.x * (S::COUT / 32) + part) * 32 + (n8 + q) * 8 + (lane & 3) * 2, y1 = y0 + S::OWN * half;
        const int x1 = (blockIdx.y * S::TILES + (lane >> 2)) * 2 + (S::GROUPS == 1 ? 0 : pair);
        const size_t own = (size_t)centre * PD_SLOT;
        const size_t corner = ((((size_t)b * steps + n / 16) * p.H + y1) * p.W) * 8 + n % 16 / 2;
        unsigned residual[S::OWN][2 * PIXELS], cut[S::OWN];
        float whole[S::OWN][2];
#pragma unroll
        for (int h = 0; h < S::OWN; ++h) {
            const float* f = still + own + n * p.H + y1 + h;
            whole[h][0] = f[0];
            whole[h][1] = f[p.H];
            cut[h] = less[own + (n / 16 * p.H + y1 + h) * 8 + n % 16 / 2];
            if (!R) continue;
#pragma unroll
            for (int i = 0; i < 2 * PIXELS; ++i) residual[h][i] = R[corner + ((size_t)h * p.W + min(x1 + i / PIXELS * 16 + i % PIXELS, p.W - 1)) * 8];
        }
#pragma unroll
        for (int h = 0; h < S::OWN; ++h)
#pragma unroll
            for (int i = 0; i < 2 * PIXELS; ++i) {
                const int x = x1 + i / PIXELS * 16 + i % PIXELS;
                if (x >= p.W) continue;
                auto mine = [&](int c) { return S::GROUPS == 1 ? sum[h][i][c] : q ? sum[h][i % 2 * 2 + 1][c] : sum[h][i % 2 * 2][c]; };
                float u = mine(0) + whole[h][0], v = mine(1) + whole[h][1];
                if (R) { u += pd_fine_low(residual[h][i]) * PD_FINE_UP; v += pd_fine_high(residual[h][i]) * PD_FINE_UP; }
                Y[corner + ((size_t)h * p.W + x) * 8] = p.plain ? pd_pack(pd_atleast(u, 0.0f) + pd_low(cut[h]), pd_atleast(v, 0.0f) + pd_high(cut[h]))
                                                                : pd_fine_pack(pd_fine_relu(u, pd_fine_low(cut[h])), pd_fine_relu(v, pd_fine_high(cut[h])));
            }
    }
}

#define PD_ALONG(ROWS, COUT)                                                                                              \
    extern "C" __global__ void __launch_bounds__(PdAlong<ROWS, COUT>::THREADS, PdAlong<ROWS, COUT>::BLOCKS) pd_along_##ROWS##x##COUT( \
        const uint4* __restrict__ X, const uint4* __restrict__ G, const uint4* __restrict__ aside,                         \
        const float* __restrict__ still, const unsigned* __restrict__ less, const int* __restrict__ slot,                  \
        const unsigned* R, unsigned* Y, PdHalfArgs p)                                                                      \
    {                                                                                                                      \
        pd_along<PdAlong<ROWS, COUT>>(X, G, aside, still, less, slot, R, Y, p);                                            \
    }
PD_ALONG(10, 32)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800  // a Turing card allows a block 64 KiB, and has them for one at a time
PD_ALONG(10, 64)
PD_ALONG(5, 64)
PD_ALONG(5, 32)
#endif

// Weights [9, Cin, Cout] in FP32 -> [Cout / 32][Cin / 16][3][4][32][16] in FP16. One thread per pair of channels.
extern "C" __global__ void __launch_bounds__(256) pd_along_weights(const float* __restrict__ W, __half* __restrict__ G, int Cin, int Cout)
{
    const int id = blockIdx.x * 256 + threadIdx.x;
    if (id >= Cin * Cout) return;
    const int k = id / Cout, n = id % Cout;
    const float ACROSS[4][3] = {{1, 0, 0}, {0.5f, 0.5f, 0.5f}, {0.5f, -0.5f, 0.5f}, {0, 0, 1}};
    float exact[12], error[12];  // the FP16 number is their sum
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        float s = 0.0f;
#pragma unroll
        for (int t = 0; t < 3; ++t) s = fmaf(ACROSS[i % 4][t], W[((size_t)(i / 4 * 3 + t) * Cin + k) * Cout + n], s);
        exact[i] = s;
        error[i] = __half2float(__float2half(s)) - s;
    }
    // Every other number goes to the FP16 neighbour above or below, whichever lets the errors of the 12 numbers cancel
    // in the pixels that come out. MEET says how much two of them meet there, for an image whose neighbouring pixels have
    // a correlation R of 0.5 down and 0.8 across: R down, and B^T R B * A A^T of the transforms across.
    const float MEET_DOWN[3][3] = {{1, 0.5f, 0.25f}, {0.5f, 1, 0.5f}, {0.25f, 0.5f, 1}};
    const float MEET_ACROSS[4][4] = {{0.72f, -0.36f, -0.36f, 0}, {-0.36f, 7.2f, 0, -0.36f}, {-0.36f, 0, 0.8f, -0.36f}, {0, -0.36f, -0.36f, 0.72f}};
    for (int sweep = 0; sweep < 4; ++sweep)
#pragma unroll
        for (int c = 0; c < 12; ++c) {
            float pull = 0.0f;
#pragma unroll
            for (int o = 0; o < 12; ++o) pull = fmaf(MEET_DOWN[c / 4][o / 4] * MEET_ACROSS[c % 4][o % 4], error[o], pull);
            const float moved = pd_other_half(exact[c], error[c]) - exact[c], step = moved - error[c];
            if (step * (2.0f * pull + step * MEET_ACROSS[c % 4][c % 4]) < 0.0f) error[c] = moved;
        }
    __half* out = G + ((size_t)(n / 32) * (Cin / 16) + k / 16) * 12 * 32 * 16 + n % 32 * 16 + k % 16;
#pragma unroll
    for (int i = 0; i < 12; ++i) out[i * 32 * 16] = __float2half(exact[i] + error[i]);
}

// Any other convolution as an implicit matrix product: 64 output pixels x 64 output channels in a
// block of four warps, sixteen channels of one tap in a step. The ring holds four steps, so that
// memory latency stays hidden. Grid (Cout / 64, ceil(B * Ho * Wo / 64)).
// With centres (see pd_along) the output is less its centre. Without, for the 1x1 shortcut, it is f(d) alone.
extern "C" __global__ void __launch_bounds__(128) pd_conv_half(
    const uint4* __restrict__ X, const uint4* __restrict__ Wt, const uint4* __restrict__ aside,
    const float* __restrict__ still, const unsigned* __restrict__ less, const int* __restrict__ slot,
    unsigned* __restrict__ Y, PdConvArgs p)
{
    constexpr int M = 64, N = 64, RING = 4, SIDE = 64 * 8;  // words of one side of a step
    __shared__ __align__(16) unsigned shared[RING][2][SIDE];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, taps = p.ksize * p.ksize, steps = taps * (p.Cin / 16);
    const int pixels = p.Ho * p.Wo, total = p.B * pixels;
    const uint4* weights = Wt + (size_t)blockIdx.x * steps * (SIDE / 4) + tid;
    const int at = blockIdx.y * M + tid / 2, b = at / pixels, in = at % pixels;
    const int iy = in / p.Wo * p.stride - p.pad, ix = in % p.Wo * p.stride - p.pad;
    const uint4* image = X + (size_t)b * (p.Cin / 16) * p.H * p.W * 2 + tid % 2;
    const uint4* beside = still ? aside + (at < total ? (size_t)slot[b] : 0) * (PD_SLOT / 4) + tid % 2 : X;
    auto fetch = [&](int s) {
        if (s < steps) {
            const int y = iy + s % taps / p.ksize, x = ix + s % taps % p.ksize;
            const bool ok = at < total && y >= 0 && y < p.H, inside = x >= 0 && x < p.W;
            const size_t row = (size_t)(s / taps) * p.H + y;
            tf_cp_async_16_zero(shared[s % RING][0] + tid * 4, !ok ? X : inside ? image + (row * p.W + x) * 2 : beside + row * 2, ok);
            tf_cp_async_cg_16(shared[s % RING][1] + tid * 4, weights + (size_t)s * (SIDE / 4));
        }
        tf_cp_async_commit();
    };
    float acc[N / 8][4];
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i / 4][i % 4] = 0.0f;
    for (int s = 0; s < RING - 1; ++s) fetch(s);
    for (int s = 0; s < steps; ++s) {
        tf_cp_async_wait_group<RING - 2>();
        __syncthreads();
        fetch(s + RING - 1);  // into the place that step s - 1 has left
        const unsigned *x = shared[s % RING][0], *g = shared[s % RING][1];
        unsigned a[4];
        tf_ldmatrix_x4(a[0], a[1], a[2], a[3], x + (16 * warp + (lane & 15)) * 8 + (lane >> 4) * 4);
#pragma unroll
        for (int m = 0; m < N / 16; ++m) {
            unsigned w[4];
            tf_ldmatrix_x4(w[0], w[1], w[2], w[3], g + (16 * m + (lane & 7) + (lane >> 4) * 8) * 8 + (lane >> 3 & 1) * 4);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float* c = acc[m * 2 + h];
                tf_mma_m16n8k16_f16_f32_compat(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], w[2 * h], w[2 * h + 1], c[0], c[1], c[2], c[3]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int m = blockIdx.y * M + 16 * warp + (lane >> 2) + 8 * j;
        if (m >= total) continue;
        const int y = m % pixels / p.Wo;
        const size_t own = still ? (size_t)slot[m / pixels] * PD_SLOT : 0;
#pragma unroll
        for (int h = 0; h < N / 8; ++h) {
            const int n = blockIdx.x * N + 8 * h + (lane & 3) * 2;
            float u = acc[h][2 * j], v = acc[h][2 * j + 1];
            if (still) {
                const float* f = still + own + n * p.Ho + y;
                const unsigned c = less[own + (n / 16 * p.Ho + y) * 8 + n % 16 / 2];
                u = pd_fine_relu(u + f[0], pd_fine_low(c));
                v = pd_fine_relu(v + f[p.Ho], pd_fine_high(c));
            } else {
                u = pd_fine_cut(u);
                v = pd_fine_cut(v);
            }
            Y[(((size_t)(m / pixels) * (p.Cout / 16) + n / 16) * pixels + m % pixels) * 8 + n % 16 / 2] = pd_fine_pack(u, v);
        }
    }
}

// Weights [taps, Cin, Cout] in FP32 -> [Cout / 64][Cin / 16][taps][64][16] in FP16.
extern "C" __global__ void __launch_bounds__(256) pd_conv_half_weights(
    const float* __restrict__ W, __half* __restrict__ out, int taps, int Cin, int Cout)
{
    const int id = blockIdx.x * 256 + threadIdx.x;
    if (id >= taps * Cin * Cout) return;
    const int t = id / (Cin * Cout), k = id / Cout % Cin, n = id % Cout;
    out[((((size_t)(n / 64) * (Cin / 16) + k / 16) * taps + t) * 64 + n % 64) * 16 + k % 16] = __float2half(W[id]);
}

// out[3, Cin, Cout] = the 3x3 weights [3, 3, Cin, Cout] summed across: all that a convolution needs for an image
// that does not change in time.
extern "C" __global__ void __launch_bounds__(256) pd_still_weights(
    const float* __restrict__ W, float* __restrict__ out, int pairs)
{
    const int id = blockIdx.x * 256 + threadIdx.x;
    if (id >= 3 * pairs) return;
    const float* w = W + (size_t)(id / pairs) * 3 * pairs + id % pairs;
    out[id] = w[0] + w[pairs] + w[2 * (size_t)pairs];
}

struct PdStillBlock {
    const float *w1, *b1, *w2, *b2, *ws, *bs;  // w1 and w2 from pd_still_weights, ws the 1x1 shortcut or null
    int cin, cout, stride;
    int plain;  // PdHalfArgs::plain of its second convolution
};

// sum += w * c for one column c [Cin, H], w [taps, Cin, Cout]. A thread has output channel tid % Cout in ten rows.
__device__ __forceinline__ void pd_still_conv(
    const float* c, const float* __restrict__ w, int taps, int cin, int cout, int h, int stride, float (&sum)[10])
{
    const int n = threadIdx.x % cout, y0 = threadIdx.x / cout * 10;
    for (int k = 0; k < cin; ++k)
        for (int v = 0; v < taps; ++v) {
            const float x = w[(size_t)(v * cin + k) * cout + n];
#pragma unroll
            for (int i = 0; i < 10; ++i) {
                const int y = (y0 + i) * stride + v - taps / 2;
                if (y >= 0 && y < h) sum[i] = fmaf(x, c[k * h + y], sum[i]);
            }
        }
}

// The centres of a clip in slot b + 1, for the frame that stands still for longest, if any does for STILL frames. If
// not, the clip uses slot 0, the centres of the mean frame, which are filled once with fixed = 1. Grid B, one block
// per clip: a network of one column, which would take longer as a launch for every layer.
extern "C" __global__ void __launch_bounds__(256) pd_still(
    const float* __restrict__ fb, const float* __restrict__ mean, const float* __restrict__ stem_w,
    const float* __restrict__ stem_b, const PdStillBlock* __restrict__ blocks, float* __restrict__ table,
    int* __restrict__ slot, int T, int fixed)
{
    constexpr int STILL = 5;
    __shared__ unsigned char same[PD_POOL_TMAX * 8];
    __shared__ float column[2][PD_ROWS];
    __shared__ int found;
    const int tid = threadIdx.x, b = blockIdx.x;
    const float* clip = fb + (size_t)b * T * PD_MELS;
    if (!fixed) {
        for (int t = tid + 1; t < T; t += 256) {
            const float* f = clip + (size_t)t * PD_MELS;
            int m = 0;
            while (m < PD_MELS && f[m] == f[m - PD_MELS]) ++m;
            same[t] = m == PD_MELS;
        }
        __syncthreads();
        if (tid == 0) {
            int run = 0, best = STILL - 2, at = -1;
            for (int t = 1; t < T; ++t) {
                run = same[t] ? run + 1 : 0;
                if (run > best) { best = run; at = t; }
            }
            found = at;
            slot[b] = at < 0 ? 0 : b + 1;
        }
        __syncthreads();
        if (found < 0) return;
    }
    float* out = table + (fixed ? 0 : (size_t)(b + 1) * PD_SLOT);
    // Stores -c in the format of the activation and leaves c, rounded to it, for the next layer.
    auto store = [&](float* to, float* next, float c, int n, int y, int h, int plain) {
        const unsigned v = plain ? pd_pack(-c, 0.0f) : pd_fine_pack(pd_fine_cut(-c), 0.0f);
        reinterpret_cast<unsigned short*>(to)[(n / 16 * h + y) * 16 + n % 16] = (unsigned short)v;
        next[n * h + y] = plain ? -pd_low(v) : -pd_fine_low(v) * PD_FINE_UP;
    };
    {
        const int n = tid % 32, y0 = tid / 32 * 10;
#pragma unroll
        for (int i = 0; i < 10; ++i) {
            float sum = stem_b[n];
            for (int tap = 0; tap < 9; ++tap) {
                const int y = y0 + i + tap / 3 - 1;
                if (!fixed && y >= 0 && y < PD_MELS)
                    sum = fmaf(clip[(size_t)found * PD_MELS + y] - mean[(size_t)b * PD_MELS + y], stem_w[tap * 32 + n], sum);
            }
            store(out, column[0], pd_atleast(sum, 0.0f), n, y0 + i, PD_MELS, 0);
        }
    }
    out += PD_ROWS / 2;
    int h = PD_MELS;
    for (int i = 0; i < 16; ++i, out += 3 * PD_ROWS) {
        const PdStillBlock p = blocks[i];
        const int n = tid % p.cout, y0 = tid / p.cout * 10, below = PD_ROWS / p.cout;
        float sum[10], end[10];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 10; ++j) {
            sum[j] = p.b1[n];
            end[j] = p.b2[n] + (p.ws ? p.bs[n] : column[0][n * h + y0 + j]);
        }
        pd_still_conv(column[0], p.w1, 3, p.cin, p.cout, h, p.stride, sum);
        if (p.ws) pd_still_conv(column[0], p.ws, 1, p.cin, p.cout, h, p.stride, end);
#pragma unroll
        for (int j = 0; j < 10; ++j) {
            out[n * below + y0 + j] = sum[j];
            store(out + PD_ROWS, column[1], pd_atleast(sum[j], 0.0f), n, y0 + j, below, 0);
        }
        __syncthreads();
        h = below;
        pd_still_conv(column[1], p.w2, 3, p.cout, p.cout, h, 1, end);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 10; ++j) {
            out[PD_ROWS * 3 / 2 + n * h + y0 + j] = end[j];
            store(out + PD_ROWS * 5 / 2, column[0], pd_atleast(end[j], 0.0f), n, y0 + j, h, p.plain);
        }
    }
}
