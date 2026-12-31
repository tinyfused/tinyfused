// SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;

struct Params {
    uint offsets[15];
    uint chunk, layers, samples, chunks, clear_state;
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

static float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static float4 load4(device const float* ptr) {
    return *reinterpret_cast<device const float4*>(ptr);
}

template<uint FFT>
static void stft(device const float* basis, threadgroup Frontend& s, uint tid) {
    constexpr uint bins = FFT / 2 + 1;
    for (uint bin = tid; bin < bins; bin += 128) {
        float4 re = 0.0f, im = 0.0f;
        for (uint j = 0; j < FFT; ++j) {
            float4 x(s.wave[j], s.wave[j + FFT / 2], s.wave[j + FFT], s.wave[j + FFT * 3 / 2]);
            re = fma(x, basis[(j * 2) * bins + bin], re);
            im = fma(x, basis[(j * 2 + 1) * bins + bin], im);
        }
        float4 mag = sqrt(fma(re, re, im * im));
        for (uint frame = 0; frame < 4; ++frame)
            s.spectrum[frame * bins + bin] = mag[frame];
    }
}

template<uint Inputs, uint Outputs, uint Frames, uint OutFrames, int Stride>
static void conv(device const float* weights, device const float* bias,
                 threadgroup const float* x, threadgroup float* y, uint tid) {
    constexpr uint vectors = Outputs / 4;
    if (tid >= vectors * OutFrames) return;
    const uint channel = (tid % vectors) * 4;
    const int frame = int(tid / vectors);
    float4 sum = load4(bias + channel);
    for (int tap = 0; tap < 3; ++tap) {
        const int index = frame * Stride + tap - 1;
        if (index < 0 || index >= int(Frames)) continue;
        device const float* w = weights + tap * Inputs * Outputs + channel;
        for (uint j = 0; j < Inputs; ++j) {
            const float4 coeff = load4(w + j * Outputs);
            const float value = x[uint(index) * Inputs + j];
            sum = fma(coeff, value, sum);
        }
    }
    y[frame * Outputs + channel] = max(sum.x, 0.0f);
    y[frame * Outputs + channel + 1] = max(sum.y, 0.0f);
    y[frame * Outputs + channel + 2] = max(sum.z, 0.0f);
    y[frame * Outputs + channel + 3] = max(sum.w, 0.0f);
}

static void front(device const float* weights, device const float* audio, device const float* state,
                  constant const Params& p, threadgroup Frontend& s, uint i, uint tid) {
    const uint context = p.chunk / 8;
    const uint start = i * p.chunk;
    const uint remaining = p.samples - start;
    if (tid < context) {
        s.wave[tid] = i ? audio[start - context + tid] : p.clear_state ? 0.0f : state[tid];
        const uint reflected = p.chunk - 2 - tid;
        s.wave[context + p.chunk + tid] = reflected < remaining ? audio[start + reflected] : 0.0f;
    }
    for (uint j = 4 * tid; j < p.chunk; j += 512) {
        float4 x = 0.0f;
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.chunk == 512) stft<256>(weights + p.offsets[0], s, tid);
    else stft<128>(weights + p.offsets[0], s, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.chunk == 512)
        conv<129, 128, 4, 4, 1>(weights + p.offsets[1], weights + p.offsets[2],
                                s.spectrum, s.even, tid);
    else
        conv<65, 128, 4, 4, 1>(weights + p.offsets[1], weights + p.offsets[2],
                               s.spectrum, s.even, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    conv<128, 64, 4, 2, 2>(weights + p.offsets[3], weights + p.offsets[4], s.even, s.odd, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    conv<64, 64, 2, 1, 2>(weights + p.offsets[5], weights + p.offsets[6], s.odd, s.even, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    conv<64, 128, 1, 1, 1>(weights + p.offsets[7], weights + p.offsets[8], s.even, s.odd, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// The input half of the gates depends on one chunk only, so a batch computes it for all
// chunks at once. The order of the sums is that of the streaming path.
static float4 lstm_input(device const float* weights, device const float* bias,
                         threadgroup const float* x, uint tid) {
    const uint at = tid * 4;
    float4 sum = load4(bias + at);
    for (uint j = 0; j < 128; ++j) sum = fma(load4(weights + j * 512 + at), x[j], sum);
    return sum;
}

static void lstm_update(device const float* weights, float4 sum, threadgroup float* h,
                        threadgroup float* c, threadgroup float* gates, uint tid) {
    const uint at = tid * 4;
    for (uint j = 0; j < 128; ++j) sum = fma(load4(weights + (j + 128) * 512 + at), h[j], sum);
    gates[at] = sum.x;
    gates[at + 1] = sum.y;
    gates[at + 2] = sum.z;
    gates[at + 3] = sum.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Fast tanh can produce NaN for finite cell values in long v5 clips.
    const float cell = fma(sigmoid(gates[128 + tid]), c[tid],
                            sigmoid(gates[tid]) * precise::tanh(gates[256 + tid]));
    const float hidden = sigmoid(gates[384 + tid]) * precise::tanh(cell);
    c[tid] = cell;
    h[tid] = hidden;
}

static void read_state(device const float* state, constant const Params& p,
                       threadgroup Recurrent& s, uint tid) {
    for (uint layer = 0; layer < p.layers; ++layer) {
        s.h[layer][tid] = p.clear_state ? 0.0f : state[64 + layer * 256 + tid];
        s.c[layer][tid] = p.clear_state ? 0.0f : state[192 + layer * 256 + tid];
    }
}

static void write_context(device const float* audio, device float* state, constant const Params& p,
                          uint tid) {
    const uint context = p.chunk / 8, start = (p.chunks - 1) * p.chunk;
    if (tid < context) {
        const uint j = p.chunk - context + tid;
        state[tid] = j < p.samples - start ? audio[start + j] : 0.0f;
    }
}

static void write_state(device const float* audio, device float* state, constant const Params& p,
                        threadgroup const Recurrent& s, uint tid) {
    write_context(audio, state, p, tid);
    for (uint layer = 0; layer < p.layers; ++layer) {
        state[64 + layer * 256 + tid] = s.h[layer][tid];
        state[192 + layer * 256 + tid] = s.c[layer][tid];
    }
}

static void head(device const float* weights, float hidden, device float* out,
                 constant const Params& p, threadgroup float* partial, uint tid) {
    const float sum = simd_sum(weights[p.offsets[13] + tid] * max(hidden, 0.0f));
    if (tid % 32 == 0) partial[tid / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0)
        *out = sigmoid(weights[p.offsets[14]] + partial[0] + partial[1] + partial[2] + partial[3]);
}

kernel void silero_vad(device const float* weights [[buffer(0)]],
                       device const float* audio [[buffer(1)]],
                       device float* state [[buffer(2)]],
                       device float* out [[buffer(3)]],
                       constant Params& p [[buffer(4)]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup Frontend front_scratch;
    threadgroup Recurrent recurrent_scratch;
    read_state(state, p, recurrent_scratch, tid);
    front(weights, audio, state, p, front_scratch, 0, tid);
    for (uint layer = 0; layer < p.layers; ++layer) {
        threadgroup const float* x = layer ? recurrent_scratch.h[0] : front_scratch.odd;
        const float4 input = lstm_input(weights + p.offsets[9 + 2 * layer],
                                        weights + p.offsets[10 + 2 * layer], x, tid);
        lstm_update(weights + p.offsets[9 + 2 * layer], input, recurrent_scratch.h[layer],
                    recurrent_scratch.c[layer], recurrent_scratch.gates, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    head(weights, recurrent_scratch.h[p.layers - 1][tid], out, p, recurrent_scratch.partial, tid);
    write_state(audio, state, p, recurrent_scratch, tid);
}

kernel void silero_vad_features(device const float* weights [[buffer(0)]],
                                device const float* audio [[buffer(1)]],
                                device const float* state [[buffer(2)]],
                                device float4* gates [[buffer(3)]],
                                constant Params& p [[buffer(4)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint i [[threadgroup_position_in_grid]]) {
    threadgroup Frontend scratch;
    front(weights, audio, state, p, scratch, i, tid);
    gates[i * 128 + tid] = lstm_input(weights + p.offsets[9], weights + p.offsets[10],
                                      scratch.odd, tid);
}

// One LSTM layer over every chunk. Each thread owns one gate of one unit and keeps some of
// its 128 recurrent weights in registers, because reading all 256 KB again for each chunk
// takes longer than the arithmetic. `gates` holds the input projections of each chunk, and
// the new hidden state replaces their first 128 values. The sums keep the order of
// lstm_update, so the results equal those of silero_vad.
kernel void silero_vad_lstm(device const float* weights [[buffer(0)]],
                            device float* state [[buffer(2)]],
                            device float* gates [[buffer(3)]],
                            constant Params& p [[buffer(4)]],
                            constant uint& layer [[buffer(5)]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint kept = 8; // 64 was faster, but four such engines at once reset an M3 Pro
    threadgroup float h[2][128];
    const uint lane = tid % 32, gate = lane / 8;
    const uint unit = tid / 32 * 8 + lane % 8, row = gate * 128 + unit;
    device const float* recurrent = weights + p.offsets[9 + 2 * layer] + 128 * 512 + row;
    float w[kept];
    for (uint j = 0; j < kept; ++j) w[j] = recurrent[j * 512];
    state += 64 + layer * 256 + unit;
    if (gate == 0) h[0][unit] = p.clear_state ? 0.0f : state[0];
    float cell = p.clear_state ? 0.0f : state[128];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < p.chunks; ++i) {
        float sum = gates[i * 512 + row];
        threadgroup const float* x = h[i % 2];
        for (uint j = 0; j < kept; ++j) sum = fma(w[j], x[j], sum);
        for (uint j = kept; j < 128; ++j) sum = fma(recurrent[j * 512], x[j], sum);
        const float value = gate == 2 ? precise::tanh(sum) : sigmoid(sum);
        const float forget = simd_shuffle_down(value, 8);
        const float update = simd_shuffle_down(value, 16);
        const float output = simd_shuffle_down(value, 24);
        if (gate == 0) {
            cell = fma(forget, cell, value * update);
            const float hidden = output * precise::tanh(cell);
            h[(i + 1) % 2][unit] = hidden;
            gates[i * 512 + unit] = hidden;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (gate == 0) {
        state[0] = h[p.chunks % 2][unit];
        state[128] = cell;
    }
}

// Replaces each chunk's hidden state of the first layer with the second layer's input projection.
kernel void silero_vad_project(device const float* weights [[buffer(0)]],
                               device float4* gates [[buffer(3)]],
                               constant Params& p [[buffer(4)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint i [[threadgroup_position_in_grid]]) {
    threadgroup float x[128];
    gates += i * 128;
    x[tid] = reinterpret_cast<device const float*>(gates)[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gates[tid] = lstm_input(weights + p.offsets[11], weights + p.offsets[12], x, tid);
}

kernel void silero_vad_head(device const float* weights [[buffer(0)]],
                            device const float* audio [[buffer(1)]],
                            device float* state [[buffer(2)]],
                            device const float* gates [[buffer(3)]],
                            constant Params& p [[buffer(4)]],
                            device float* out [[buffer(5)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint i [[threadgroup_position_in_grid]]) {
    threadgroup float partial[4];
    head(weights, gates[i * 512 + tid], out + i, p, partial, tid);
    if (i + 1 == p.chunks) write_context(audio, state, p, tid);
}
