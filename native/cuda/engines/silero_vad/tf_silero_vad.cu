// SPDX-License-Identifier: MIT
// Compiled at runtime by NVRTC. These fields mirror the host Params layout.
struct Params {
    unsigned offsets[15];
    unsigned chunk, layers, samples, chunks, clear_state;
};

struct Frontend {
    float wave[640];
    float spectrum[516];
    float even[512];
    float odd[128];
};

struct Recurrent {
    float h[2][128];
    float c[2][128];
    float gates[512];
    float partial[4];
};

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float4 load4(const float* ptr) {
    return __ldg(reinterpret_cast<const float4*>(ptr));
}

__device__ __forceinline__ float4 fma4(float4 a, float b, float4 c) {
    return make_float4(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y),
                       fmaf(a.z, b, c.z), fmaf(a.w, b, c.w));
}

template<unsigned FFT>
__device__ __forceinline__ void stft(const float* basis, Frontend& s, unsigned tid) {
    constexpr unsigned bins = FFT / 2 + 1;
    for (unsigned bin = tid; bin < bins; bin += 128) {
        float4 re{}, im{};
        for (unsigned j = 0; j < FFT; ++j) {
            const float wr = __ldg(basis + j * 2 * bins + bin);
            const float wi = __ldg(basis + (j * 2 + 1) * bins + bin);
            const float4 x = make_float4(s.wave[j], s.wave[j + FFT / 2],
                                         s.wave[j + FFT], s.wave[j + FFT * 3 / 2]);
            re = fma4(x, wr, re);
            im = fma4(x, wi, im);
        }
        s.spectrum[bin] = sqrtf(fmaf(re.x, re.x, im.x * im.x));
        s.spectrum[bins + bin] = sqrtf(fmaf(re.y, re.y, im.y * im.y));
        s.spectrum[2 * bins + bin] = sqrtf(fmaf(re.z, re.z, im.z * im.z));
        s.spectrum[3 * bins + bin] = sqrtf(fmaf(re.w, re.w, im.w * im.w));
    }
}

template<unsigned Inputs, unsigned Outputs, unsigned Frames, unsigned OutFrames, int Stride>
__device__ __forceinline__ void conv(const float* weights, const float* bias,
                 const float* x, float* y, unsigned tid) {
    constexpr unsigned vectors = Outputs / 4;
    if (tid >= vectors * OutFrames) return;
    const unsigned channel = (tid % vectors) * 4;
    const int frame = int(tid / vectors);
    float4 sum = load4(bias + channel);
    #pragma unroll
    for (int tap = 0; tap < 3; ++tap) {
        const int index = frame * Stride + tap - 1;
        if (index < 0 || index >= int(Frames)) continue;
        const float* w = weights + tap * Inputs * Outputs + channel;
        for (unsigned j = 0; j < Inputs; ++j) {
            const float4 coeff = load4(w + j * Outputs);
            const float value = x[unsigned(index) * Inputs + j];
            sum = fma4(coeff, value, sum);
        }
    }
    y[frame * Outputs + channel] = fmaxf(sum.x, 0.0f);
    y[frame * Outputs + channel + 1] = fmaxf(sum.y, 0.0f);
    y[frame * Outputs + channel + 2] = fmaxf(sum.z, 0.0f);
    y[frame * Outputs + channel + 3] = fmaxf(sum.w, 0.0f);
}

__device__ __forceinline__ void front(const float* weights, const float* audio, const float* state,
                  const Params& p, Frontend& s, unsigned i, unsigned tid) {
    const unsigned context = p.chunk / 8;
    const unsigned start = i * p.chunk;
    const unsigned remaining = p.samples - start;
    if (tid < context) {
        s.wave[tid] = i ? audio[start - context + tid] : p.clear_state ? 0.0f : state[tid];
        const unsigned reflected = p.chunk - 2 - tid;
        s.wave[context + p.chunk + tid] = reflected < remaining ? audio[start + reflected] : 0.0f;
    }
    for (unsigned j = 4 * tid; j < p.chunk; j += 512) {
        float4 x = make_float4(0, 0, 0, 0);
        if (j + 3 < remaining) x = load4(audio + start + j);
        else if (j < remaining) {
            x.x = audio[start + j];
            if (j + 1 < remaining) x.y = audio[start + j + 1];
            if (j + 2 < remaining) x.z = audio[start + j + 2];
        }
        s.wave[context + j] = x.x;
        s.wave[context + j + 1] = x.y;
        s.wave[context + j + 2] = x.z;
        s.wave[context + j + 3] = x.w;
    }
    __syncthreads();
    if (p.chunk == 512) stft<256>(weights + p.offsets[0], s, tid);
    else stft<128>(weights + p.offsets[0], s, tid);
    __syncthreads();
    if (p.chunk == 512)
        conv<129, 128, 4, 4, 1>(weights + p.offsets[1], weights + p.offsets[2],
                                s.spectrum, s.even, tid);
    else
        conv<65, 128, 4, 4, 1>(weights + p.offsets[1], weights + p.offsets[2],
                               s.spectrum, s.even, tid);
    __syncthreads();
    conv<128, 64, 4, 2, 2>(weights + p.offsets[3], weights + p.offsets[4], s.even, s.odd, tid);
    __syncthreads();
    conv<64, 64, 2, 1, 2>(weights + p.offsets[5], weights + p.offsets[6], s.odd, s.even, tid);
    __syncthreads();
    conv<64, 128, 1, 1, 1>(weights + p.offsets[7], weights + p.offsets[8], s.even, s.odd, tid);
    __syncthreads();
}

// The first 128 products depend only on this chunk. Compute those with the
// feature extractor so the single recurrent block only reads hidden weights.
// Keep bias and FP32 FMAs in exactly the same order as the streaming path.
__device__ __forceinline__ float4 lstm_input(const float* weights, const float* bias,
                                            const float* x, unsigned tid) {
    const unsigned at = tid * 4;
    float4 sum = load4(bias + at);
    #pragma unroll 8
    for (unsigned j = 0; j < 128; ++j)
        sum = fma4(load4(weights + j * 512 + at), x[j], sum);
    return sum;
}

__device__ __forceinline__ void lstm_update(const float* weights, float4 sum, float* h,
                                           float* c, float* gates, unsigned tid) {
    const unsigned at = tid * 4;
    #pragma unroll 8
    for (unsigned j = 0; j < 128; ++j)
        sum = fma4(load4(weights + (j + 128) * 512 + at), h[j], sum);
    gates[at] = sum.x;
    gates[at + 1] = sum.y;
    gates[at + 2] = sum.z;
    gates[at + 3] = sum.w;
    __syncthreads();
    const float cell = fmaf(sigmoid(gates[128 + tid]), c[tid],
                            sigmoid(gates[tid]) * tanhf(gates[256 + tid]));
    const float hidden = sigmoid(gates[384 + tid]) * tanhf(cell);
    c[tid] = cell;
    h[tid] = hidden;
}

__device__ __forceinline__ void read_state(const float* state, const Params& p,
                       Recurrent& s, unsigned tid) {
    for (unsigned layer = 0; layer < p.layers; ++layer) {
        s.h[layer][tid] = p.clear_state ? 0.0f : state[64 + layer * 256 + tid];
        s.c[layer][tid] = p.clear_state ? 0.0f : state[192 + layer * 256 + tid];
    }
}

__device__ __forceinline__ void write_context(const float* audio, float* state, const Params& p,
                          unsigned tid) {
    const unsigned context = p.chunk / 8, start = (p.chunks - 1) * p.chunk;
    if (tid < context) {
        const unsigned j = p.chunk - context + tid;
        state[tid] = j < p.samples - start ? audio[start + j] : 0.0f;
    }
}

__device__ __forceinline__ void write_state(const float* audio, float* state, const Params& p,
                        const Recurrent& s, unsigned tid) {
    write_context(audio, state, p, tid);
    for (unsigned layer = 0; layer < p.layers; ++layer) {
        state[64 + layer * 256 + tid] = s.h[layer][tid];
        state[192 + layer * 256 + tid] = s.c[layer][tid];
    }
}

__device__ __forceinline__ void head(const float* weights, float hidden, float* out,
                 const Params& p, float* partial, unsigned tid) {
    float sum = weights[p.offsets[13] + tid] * fmaxf(hidden, 0.0f);
    #pragma unroll
    for (unsigned delta = 16; delta; delta /= 2)
        sum += __shfl_xor_sync(0xffffffffu, sum, delta);
    if (tid % 32 == 0) partial[tid / 32] = sum;
    __syncthreads();
    if (tid == 0)
        *out = sigmoid(weights[p.offsets[14]] + partial[0] + partial[1] + partial[2] + partial[3]);
}

__device__ __forceinline__ void recurrent(const float* weights, const float* x, float* out,
                      const Params& p, Recurrent& s, unsigned tid) {
    const float4 input = lstm_input(weights + p.offsets[9], weights + p.offsets[10], x, tid);
    lstm_update(weights + p.offsets[9], input, s.h[0], s.c[0], s.gates, tid);
    if (p.layers == 2) {
        __syncthreads();
        const float4 next = lstm_input(weights + p.offsets[11], weights + p.offsets[12], s.h[0], tid);
        lstm_update(weights + p.offsets[11], next, s.h[1], s.c[1], s.gates, tid);
    }
    head(weights, s.h[p.layers - 1][tid], out, p, s.partial, tid);
}

extern "C" __global__ __launch_bounds__(128)
void silero_vad_step(const float* weights, const float* audio, float* state, float* out, Params p) {
    __shared__ Frontend front_scratch;
    __shared__ Recurrent recurrent_scratch;
    const unsigned tid = threadIdx.x;
    read_state(state, p, recurrent_scratch, tid);
    front(weights, audio, state, p, front_scratch, 0, tid);
    recurrent(weights, front_scratch.odd, out, p, recurrent_scratch, tid);
    write_state(audio, state, p, recurrent_scratch, tid);
}

// The chunks a block of silero_vad_features_projected takes, the same number as in the engine. They share every weight that a
// thread reads: with one chunk a block the reads take six times as long on a T4. The sums keep the order of front().
#define TOGETHER 4

struct FrontendTogether {
    union {
        float4 wave[TOGETHER][256]; // sample j of the four frames
        float even[TOGETHER][512];
    };
    float spectrum[TOGETHER][516];
    float odd[TOGETHER][128];
};

// As conv, for Each chunks a thread. Every group of vectors * OutFrames threads takes the next ones.
template<unsigned Inputs, unsigned Outputs, unsigned Frames, unsigned OutFrames, int Stride, unsigned Each, unsigned In, unsigned Out>
__device__ __forceinline__ void conv_together(const float* weights, const float* bias, const float (&x)[TOGETHER][In],
                                              float (&y)[TOGETHER][Out], unsigned tid) {
    constexpr unsigned vectors = Outputs / 4, units = vectors * OutFrames;
    const unsigned first = tid / units * Each;
    if (first >= TOGETHER) return;
    const unsigned channel = (tid % vectors) * 4;
    const int frame = int(tid % units / vectors);
    float4 sum[Each];
    sum[0] = load4(bias + channel);
    #pragma unroll
    for (unsigned c = 1; c < Each; ++c) sum[c] = sum[0];
    #pragma unroll
    for (int tap = 0; tap < 3; ++tap) {
        const int index = frame * Stride + tap - 1;
        if (index < 0 || index >= int(Frames)) continue;
        const float* w = weights + tap * Inputs * Outputs + channel;
        #pragma unroll 8
        for (unsigned j = 0; j < Inputs; ++j) {
            const float4 coeff = load4(w + j * Outputs);
            #pragma unroll
            for (unsigned c = 0; c < Each; ++c) sum[c] = fma4(coeff, x[first + c][unsigned(index) * Inputs + j], sum[c]);
        }
    }
    #pragma unroll
    for (unsigned c = 0; c < Each; ++c)
        *reinterpret_cast<float4*>(y[first + c] + frame * Outputs + channel) =
            make_float4(fmaxf(sum[c].x, 0.0f), fmaxf(sum[c].y, 0.0f), fmaxf(sum[c].z, 0.0f), fmaxf(sum[c].w, 0.0f));
}

template<unsigned FFT>
__device__ __forceinline__ void front_together(const float* weights, const float* audio, const float* state, const Params& p,
                                               FrontendTogether& s, unsigned first, unsigned tid) {
    constexpr unsigned bins = FFT / 2 + 1, half = FFT / 2, context = FFT / 4;
    // Frame f has the samples from f * half: `context` samples before the chunk, the chunk, and `context` of its end reflected.
    const auto sample = [&](unsigned i, unsigned at) -> float {
        const unsigned start = i * p.chunk, remaining = p.samples - start;
        if (at < context) return i ? audio[start - context + at] : p.clear_state ? 0.0f : state[at];
        const unsigned j = at < context + p.chunk ? at - context : p.chunk - 2 - (at - context - p.chunk);
        return j < remaining ? audio[start + j] : 0.0f;
    };
    #pragma unroll
    for (unsigned c = 0; c < TOGETHER; ++c) {
        if (first + c >= p.chunks) break;
        for (unsigned j = tid; j < FFT; j += 128)
            s.wave[c][j] = make_float4(sample(first + c, j), sample(first + c, j + half), sample(first + c, j + 2 * half), sample(first + c, j + 3 * half));
    }
    __syncthreads();
    // The last bin takes a second turn.
    const float* basis = weights + p.offsets[0];
    #pragma unroll 1
    for (unsigned turn = 0; turn < 2; ++turn) {
        const unsigned bin = turn ? 128 + tid : tid;
        if (bin >= bins) break;
        float4 re[TOGETHER], im[TOGETHER];
        #pragma unroll
        for (unsigned c = 0; c < TOGETHER; ++c) re[c] = im[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll 8
        for (unsigned j = 0; j < FFT; ++j) {
            const float wr = __ldg(basis + j * 2 * bins + bin), wi = __ldg(basis + (j * 2 + 1) * bins + bin);
            #pragma unroll
            for (unsigned c = 0; c < TOGETHER; ++c) {
                const float4 x = s.wave[c][j];
                re[c] = fma4(x, wr, re[c]);
                im[c] = fma4(x, wi, im[c]);
            }
        }
        #pragma unroll
        for (unsigned c = 0; c < TOGETHER; ++c) {
            s.spectrum[c][bin] = sqrtf(fmaf(re[c].x, re[c].x, im[c].x * im[c].x));
            s.spectrum[c][bins + bin] = sqrtf(fmaf(re[c].y, re[c].y, im[c].y * im[c].y));
            s.spectrum[c][2 * bins + bin] = sqrtf(fmaf(re[c].z, re[c].z, im[c].z * im[c].z));
            s.spectrum[c][3 * bins + bin] = sqrtf(fmaf(re[c].w, re[c].w, im[c].w * im[c].w));
        }
    }
    __syncthreads();
    conv_together<bins, 128, 4, 4, 1, TOGETHER>(weights + p.offsets[1], weights + p.offsets[2], s.spectrum, s.even, tid);
    __syncthreads();
    conv_together<128, 64, 4, 2, 2, 1>(weights + p.offsets[3], weights + p.offsets[4], s.even, s.odd, tid);
    __syncthreads();
    conv_together<64, 64, 2, 1, 2, 1>(weights + p.offsets[5], weights + p.offsets[6], s.odd, s.even, tid);
    __syncthreads();
    conv_together<64, 128, 1, 1, 1, 1>(weights + p.offsets[7], weights + p.offsets[8], s.even, s.odd, tid);
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(128, 2)
void silero_vad_features_projected(const float* weights, const float* audio, const float* state,
                         float4* features, Params p) {
    __shared__ __align__(16) FrontendTogether scratch;
    const unsigned tid = threadIdx.x, first = blockIdx.x * TOGETHER;
    if (p.chunk == 512) front_together<256>(weights, audio, state, p, scratch, first, tid);
    else front_together<128>(weights, audio, state, p, scratch, first, tid);
    // lstm_input of every chunk
    const unsigned at = tid * 4;
    float4 sum[TOGETHER];
    sum[0] = load4(weights + p.offsets[10] + at);
    #pragma unroll
    for (unsigned c = 1; c < TOGETHER; ++c) sum[c] = sum[0];
    #pragma unroll 8
    for (unsigned j = 0; j < 128; ++j) {
        const float4 coeff = load4(weights + p.offsets[9] + j * 512 + at);
        #pragma unroll
        for (unsigned c = 0; c < TOGETHER; ++c) sum[c] = fma4(coeff, scratch.odd[c][j], sum[c]);
    }
    #pragma unroll
    for (unsigned c = 0; c < TOGETHER; ++c)
        if (first + c < p.chunks) features[(size_t)(first + c) * 128 + tid] = sum[c];
}

// One LSTM layer over every chunk. Each thread owns two gates of one unit: input and forget, or cell and
// output. The 256 KB of recurrent weights stay in the block, the first `kept` columns in registers and the
// others in shared memory, because reading them again for each chunk takes longer than the arithmetic.
// `gates` holds the input projections of each chunk, and the new hidden state replaces their first 128
// values. The sums keep the order of lstm_update, so the results equal those of silero_vad_step.
extern "C" __global__ __launch_bounds__(256, 1)
void silero_vad_lstm(const float* weights, float* state, float* gates, Params p, unsigned layer) {
    constexpr unsigned kept = 106;
    __shared__ __align__(16) float h[2][128];
    __shared__ __align__(8) float2 held[128 - kept][256];
    const unsigned tid = threadIdx.x, lane = tid % 32, late = lane / 16;
    const unsigned unit = tid / 32 * 16 + lane % 16, row = late * 256 + unit;
    const float* recurrent = weights + p.offsets[9 + 2 * layer] + 128 * 512 + row;
    float w[kept], v[kept];
    #pragma unroll
    for (unsigned j = 0; j < kept; ++j) {
        w[j] = __ldg(recurrent + j * 512);
        v[j] = __ldg(recurrent + j * 512 + 128);
    }
    for (unsigned j = kept; j < 128; ++j)
        held[j - kept][tid] = make_float2(__ldg(recurrent + j * 512), __ldg(recurrent + j * 512 + 128));
    state += 64 + layer * 256 + unit;
    if (!late) h[0][unit] = p.clear_state ? 0.0f : state[0];
    float cell = p.clear_state ? 0.0f : state[128];
    float next0 = gates[row], next1 = gates[row + 128];
    __syncthreads();
    for (unsigned i = 0; i < p.chunks; ++i) {
        float sum0 = next0, sum1 = next1;
        // Read ahead, before the barrier that lets another thread overwrite these values.
        if (i + 1 < p.chunks) {
            next0 = gates[(i + 1) * 512 + row];
            next1 = gates[(i + 1) * 512 + row + 128];
        }
        const float4* four = reinterpret_cast<const float4*>(h[i % 2]);
        #pragma unroll
        for (unsigned j = 0; j < 128; ++j) {
            const float4 x4 = four[j / 4];
            const float x = j % 4 == 0 ? x4.x : j % 4 == 1 ? x4.y : j % 4 == 2 ? x4.z : x4.w;
            const float2 pair = j < kept ? make_float2(w[j % kept], v[j % kept]) : held[(j - kept) % (128 - kept)][tid];
            sum0 = fmaf(pair.x, x, sum0);
            sum1 = fmaf(pair.y, x, sum1);
        }
        const float value0 = late ? tanhf(sum0) : sigmoid(sum0), value1 = sigmoid(sum1);
        const float update = __shfl_down_sync(0xffffffffu, value0, 16);
        const float output = __shfl_down_sync(0xffffffffu, value1, 16);
        if (!late) {
            cell = fmaf(value1, cell, value0 * update);
            const float hidden = output * tanhf(cell);
            h[(i + 1) % 2][unit] = hidden;
            gates[i * 512 + unit] = hidden;
        }
        __syncthreads();
    }
    if (!late) {
        state[0] = h[p.chunks % 2][unit];
        state[128] = cell;
    }
}

// Replaces each chunk's hidden state of the first layer with the second layer's input projection.
extern "C" __global__ __launch_bounds__(128)
void silero_vad_project(const float* weights, float4* gates, Params p) {
    __shared__ float x[128];
    const unsigned tid = threadIdx.x;
    gates += blockIdx.x * 128;
    x[tid] = reinterpret_cast<const float*>(gates)[tid];
    __syncthreads();
    gates[tid] = lstm_input(weights + p.offsets[11], weights + p.offsets[12], x, tid);
}

extern "C" __global__ __launch_bounds__(128)
void silero_vad_head(const float* weights, const float* audio, float* state, const float* gates,
                     float* out, Params p) {
    __shared__ float partial[4];
    const unsigned tid = threadIdx.x, i = blockIdx.x;
    head(weights, gates[i * 512 + tid], out + i, p, partial, tid);
    if (i + 1 == p.chunks) write_context(audio, state, p, tid);
}


// Multi-stream Strict FP32 persistent-SMEM kernels: 1 block (128 threads) = 1 independent audio stream!
// All S streams share the same 1.2 MB weights at ~100% L2 cache hit rate across all GPU SMs!
extern "C" __global__ __launch_bounds__(128)
void silero_vad_step_multi_f32(
    const float* __restrict__ weights,
    const float* __restrict__ audio_batch,   // [S, p.chunk] float32
    float* __restrict__ states_batch,        // [S, 576] float32 (in/out)
    float* __restrict__ out_batch,           // [S] float32
    Params p)
{
    __shared__ Frontend front_scratch;
    __shared__ Recurrent recurrent_scratch;
    const unsigned tid = threadIdx.x;
    const unsigned s = blockIdx.x;
    const float* audio = audio_batch + (size_t)s * p.chunk;
    float* state = states_batch + (size_t)s * 576u;
    read_state(state, p, recurrent_scratch, tid);
    front(weights, audio, state, p, front_scratch, 0, tid);
    recurrent(weights, front_scratch.odd, out_batch + s, p, recurrent_scratch, tid);
    write_state(audio, state, p, recurrent_scratch, tid);
}

extern "C" __global__ __launch_bounds__(128)
void silero_vad_step_multi_i16(
    const float* __restrict__ weights,
    const short* __restrict__ audio_i16_batch, // [S, p.chunk] int16 PCM (2x less PCIe traffic!)
    float* __restrict__ states_batch,          // [S, 576] float32 (in/out)
    float* __restrict__ out_batch,             // [S] float32
    Params p)
{
    __shared__ Frontend front_scratch;
    __shared__ Recurrent recurrent_scratch;
    const unsigned tid = threadIdx.x;
    const unsigned s = blockIdx.x;
    const short* audio_i16 = audio_i16_batch + (size_t)s * p.chunk;
    float* state = states_batch + (size_t)s * 576u;
    read_state(state, p, recurrent_scratch, tid);

    // Load int16 PCM directly into Frontend::wave (exact i16 / 32768.0f scaling, Strict FP32!)
    const unsigned context = p.chunk / 8;
    const float scale = 1.0f / 32768.0f;
    if (tid < context) {
        front_scratch.wave[tid] = p.clear_state ? 0.0f : state[tid];
        const unsigned reflected = p.chunk - 2 - tid;
        front_scratch.wave[context + p.chunk + tid] = (float)audio_i16[reflected] * scale;
    }
    for (unsigned j = 4 * tid; j < p.chunk; j += 512) {
        const short4 x = *reinterpret_cast<const short4*>(audio_i16 + j);
        front_scratch.wave[context + j]     = (float)x.x * scale;
        front_scratch.wave[context + j + 1] = (float)x.y * scale;
        front_scratch.wave[context + j + 2] = (float)x.z * scale;
        front_scratch.wave[context + j + 3] = (float)x.w * scale;
    }
    __syncthreads();
    if (p.chunk == 512) stft<256>(weights + p.offsets[0], front_scratch, tid);
    else stft<128>(weights + p.offsets[0], front_scratch, tid);
    __syncthreads();
    if (p.chunk == 512)
        conv<129, 128, 4, 4, 1>(weights + p.offsets[1], weights + p.offsets[2],
                                front_scratch.spectrum, front_scratch.even, tid);
    else
        conv<65, 128, 4, 4, 1>(weights + p.offsets[1], weights + p.offsets[2],
                               front_scratch.spectrum, front_scratch.even, tid);
    __syncthreads();
    conv<128, 64, 4, 2, 2>(weights + p.offsets[3], weights + p.offsets[4], front_scratch.even, front_scratch.odd, tid);
    __syncthreads();
    conv<64, 64, 2, 1, 2>(weights + p.offsets[5], weights + p.offsets[6], front_scratch.odd, front_scratch.even, tid);
    __syncthreads();
    conv<64, 128, 1, 1, 1>(weights + p.offsets[7], weights + p.offsets[8], front_scratch.even, front_scratch.odd, tid);
    __syncthreads();

    recurrent(weights, front_scratch.odd, out_batch + s, p, recurrent_scratch, tid);

    if (tid < context) {
        const unsigned j = p.chunk - context + tid;
        state[tid] = (float)audio_i16[j] * scale;
    }
    for (unsigned layer = 0; layer < p.layers; ++layer) {
        state[64 + layer * 256 + tid] = recurrent_scratch.h[layer][tid];
        state[192 + layer * 256 + tid] = recurrent_scratch.c[layer][tid];
    }
}
