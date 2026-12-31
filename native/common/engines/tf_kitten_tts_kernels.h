// SPDX-License-Identifier: MIT
#pragma once

namespace tfkitten {

// One kernel source is compiled by Metal or NVRTC from the engine library.
// This keeps the numerical conventions and parameter layout identical.
inline constexpr char kernels[] = R"kitten(
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define KT_INLINE inline
#define KT_KERNEL kernel
#define KT_DEVICE device
#define KT_LOCAL threadgroup
#define KT_CONST constant
#define KT_ARG(i) [[buffer(i)]]
#define KT_PARAM constant Params& p [[buffer(6)]]
#define KT_GRID , uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]
#define KT_IDS
#define KT_SYNC() threadgroup_barrier(mem_flags::mem_threadgroup)
#define KT_SUM(x) simd_sum(x)
#define KT_INTS(p) reinterpret_cast<device const int*>(p)
#define KT_OUT_INTS(p) reinterpret_cast<device int*>(p)
#else
using uint = unsigned int;
#define KT_INLINE __device__ __forceinline__
#define KT_KERNEL extern "C" __global__
#define KT_DEVICE
#define KT_LOCAL __shared__
#define KT_CONST __device__ __constant__
#define KT_ARG(i)
#define KT_PARAM Params p
#define KT_GRID
#define KT_IDS const uint lane = threadIdx.x; const uint group = blockIdx.x; const uint gid = group * blockDim.x + lane;
#define KT_SYNC() __syncthreads()
#define KT_SUM(x) kt_sum(x)
#define KT_INTS(p) reinterpret_cast<const int*>(p)
#define KT_OUT_INTS(p) reinterpret_cast<int*>(p)
KT_INLINE float kt_sum(float x) {
    for (int step = 16; step > 0; step >>= 1) x += __shfl_xor_sync(0xffffffffu, x, step);
    return x;
}
#endif

struct Params {
    int op, rows, cols, a, b, c, d, e;
    float scale, extra;
};

#define KT_BUFFERS \
    KT_DEVICE const float* a KT_ARG(0), KT_DEVICE const float* b KT_ARG(1), \
    KT_DEVICE const float* c KT_ARG(2), KT_DEVICE const float* d KT_ARG(3), \
    KT_DEVICE const float* e KT_ARG(4), KT_DEVICE float* out KT_ARG(5), KT_PARAM KT_GRID

KT_INLINE float kt_angle(float x) {
    const float turns = rint(x * 0.15915494309189535f);
    return fma(turns, 1.7484555314695172e-7f, fma(-turns, 6.2831854820251465f, x));
}

KT_INLINE float kt_sin(float x) {
#ifdef __METAL_VERSION__
    return sin(kt_angle(x));
#else
    return __sinf(kt_angle(x));
#endif
}

KT_INLINE float kt_cos(float x) {
#ifdef __METAL_VERSION__
    return cos(kt_angle(x));
#else
    return __cosf(kt_angle(x));
#endif
}

KT_INLINE float kt_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

KT_INLINE float kt_tanh(float x) {
    return tanh(fmin(10.f, fmax(-10.f, x)));
}

KT_INLINE float kt_divide(float numerator, float denominator) {
#ifdef __METAL_VERSION__
    return precise::divide(numerator, denominator);
#else
    return __fdiv_rn(numerator, denominator);
#endif
}

KT_KERNEL void kitten_point(KT_BUFFERS) {
    KT_IDS
    if (gid >= uint(p.rows * p.cols)) return;
    const int row = int(gid) / p.cols, col = int(gid) % p.cols;
    float result = 0.f;
    switch (p.op) {
    case 0: // embedding
        result = b[KT_INTS(a)[row] * p.cols + col];
        if (p.a) result += c[gid];
        break;
    case 1: // bias and optional GELU
        result = a[gid] + b[col];
        if (p.a) result *= 0.5f * (1.f + kt_tanh(0.7978845608028654f * fma(0.044715f * result, result * result, result)));
        break;
    case 2: // leaky ReLU
        result = a[gid];
        if (result < 0.f) result *= p.scale;
        break;
    case 3: // scaled residual
        result = p.a ? kt_divide(a[gid] + b[gid], p.scale) : (a[gid] + b[gid]) * p.scale;
        break;
    case 4: // concatenate time-major channels, broadcasting the second input if requested
        if (col < p.a) result = a[row * p.a + col];
        else if (col < p.a + p.b) result = b[(p.d ? 0 : row * p.b) + col - p.a];
        else if (col < p.a + p.b + p.c) result = c[row * p.c + col - p.a - p.b];
        else {
            const int width = p.cols - p.a - p.b - p.c;
            result = d[row * width + col - p.a - p.b - p.c];
        }
        break;
    case 5: { // gather a convolution window for tiled matrix multiplication
        const int time = row * p.c + (col / p.b) * p.e - p.d;
        if (time >= 0 && time < p.a) result = a[time * p.b + col % p.b];
        break;
    }
    case 6: { // sum the two contributing matrix rows for stride times two transposed convolutions
        const int stride = p.a;
        const int sample = row + stride / 2;
        const int origin = sample / stride;
        const int tap = sample % stride;
        const int width = 2 * stride * p.cols;
        if (origin < p.b) result = a[origin * width + tap * p.cols + col];
        if (origin > 0) result += a[(origin - 1) * width + (tap + stride) * p.cols + col];
        result += b[col];
        break;
    }
    case 7: { // stride-two, three-tap depthwise transposed convolution
        const int time = row / 2;
        const int base = col * 3;
        const float input = a[time * p.cols + col];
        if ((row & 1) == 0) {
            result = input * b[base + 1];
        } else {
            result = input * b[base + 2];
            if (row + 1 < p.rows) result = fma(a[(time + 1) * p.cols + col], b[base], result);
        }
        result += c[col];
        break;
    }
    case 8: // nearest-neighbour upsampling
        result = a[(row / 2) * p.cols + col];
        break;
    case 9: // duration alignment
        result = a[KT_INTS(b)[row] * p.cols + col];
        break;
    case 10: { // sigmoid duration bins, with the reference rounding rule
        for (int bin = 0; bin < 50; ++bin) result += kt_sigmoid(a[row * 50 + bin]);
        const float duration = rint(result / b[0]);
        KT_OUT_INTS(out)[gid] = isfinite(duration) ? int(fmin(4097.f, fmax(1.f, duration))) : 4097;
        return;
    }
    case 11: // one-sample left reflection padding
        result = a[(row == 0 ? 1 : row - 1) * p.cols + col];
        break;
    }
    out[gid] = result;
}

KT_KERNEL void kitten_layer(KT_BUFFERS) {
    KT_IDS
    KT_LOCAL float sums[128];
    KT_LOCAL float squares[128];
    const int offset = int(group) * p.cols;
    float sum = 0.f;
    for (int col = int(lane); col < p.cols; col += 128) {
        const float x = a[offset + col] + (p.a == 1 ? d[offset + col] : 0.f);
        sum += x;
    }
    sums[lane] = sum;
    KT_SYNC();
    for (int step = 64; step > 0; step >>= 1) {
        if (lane < uint(step)) {
            sums[lane] += sums[lane + step];
        }
        KT_SYNC();
    }
    const float mean = kt_divide(sums[0], float(p.cols));
    float square = 0.f;
    for (int col = int(lane); col < p.cols; col += 128) {
        const float delta = (a[offset + col] + (p.a == 1 ? d[offset + col] : 0.f)) - mean;
        square = fma(delta, delta, square);
    }
    squares[lane] = square;
    KT_SYNC();
    for (int step = 64; step > 0; step >>= 1) {
        if (lane < uint(step)) squares[lane] += squares[lane + step];
        KT_SYNC();
    }
    const float variance = kt_divide(squares[0], float(p.cols));
    const float inv = 1.f / sqrt(variance + p.scale);
    for (int col = int(lane); col < p.cols; col += 128) {
        const float x = a[offset + col] + (p.a == 1 ? d[offset + col] : 0.f);
        const float gain = b[col] + (p.a == 2 ? 1.f : 0.f);
        const float bias = p.a == 2 ? b[p.cols + col] : c[col];
        const float y = fma((x - mean) * inv, gain, bias);
        out[offset + col] = y >= 0.f ? y : y * p.extra;
    }
}

// One channel for each group, with the rows spread over its 128 threads.
KT_KERNEL void kitten_instance(KT_BUFFERS) {
#ifdef __METAL_VERSION__
#pragma clang fp reassociate(off) contract(off)
#endif
    KT_IDS
    KT_LOCAL float sums[128];
    KT_LOCAL float squares[128];
    const int col = int(group);
    float sum = 0.f, sum_error = 0.f;
    for (int row = int(lane); row < p.rows; row += 128) {
        const float x = a[row * p.cols + col];
        const float corrected = x - sum_error;
        const float next = sum + corrected;
        sum_error = (next - sum) - corrected;
        sum = next;
    }
    sums[lane] = sum;
    KT_SYNC();
    for (int step = 64; step >= 1; step >>= 1) {
        if (lane < uint(step)) {
            sums[lane] += sums[lane + step];
        }
        KT_SYNC();
    }
    const float mean = kt_divide(sums[0], float(p.rows));
    // Center before squaring so nearly constant channels retain their variance.
    float square = 0.f, square_error = 0.f;
    for (int row = int(lane); row < p.rows; row += 128) {
        const float delta = a[row * p.cols + col] - mean;
        const float corrected = fma(delta, delta, -square_error);
        const float next = square + corrected;
        square_error = (next - square) - corrected;
        square = next;
    }
    squares[lane] = square;
    KT_SYNC();
    for (int step = 64; step >= 1; step >>= 1) {
        if (lane < uint(step)) squares[lane] += squares[lane + step];
        KT_SYNC();
    }
    const float variance = kt_divide(squares[0], float(p.rows));
#ifdef __METAL_VERSION__
    const float stdev = precise::sqrt(variance + 1e-5f);
#else
    const float stdev = __fsqrt_rn(variance + 1e-5f);
#endif
    const float gain = kt_divide(p.b ? d[col] : 1.f, stdev);
    const float bias = p.b ? e[col] : 0.f;
    const float style_gain = 1.f + b[col], style_bias = b[p.cols + col];
    const float alpha = p.a ? c[col] : 0.f;
    for (int row = int(lane); row < p.rows; row += 128) {
        const int offset = row * p.cols + col;
        const float normalized = fma(a[offset] - mean, gain, bias);
        const float x = style_gain * normalized + style_bias;
        if (p.a) {
            const float sine = kt_sin(alpha * x);
            out[offset] = x + sine * sine / alpha;
        } else {
            out[offset] = x >= 0.f ? x : x * 0.2f;
        }
    }
}

KT_KERNEL void kitten_attention(KT_BUFFERS) {
    KT_IDS
    KT_LOCAL float scores[512];
    KT_LOCAL float reduction[128];
    const int heads = p.cols / 64;
    const int row = int(group) / heads, head = int(group) % heads;
    const int channel = head * 64 + int(lane % 32);
    const int qindex = row * 3 * p.cols + channel;
    const float qa = a[qindex], qb = a[qindex + 32];
    for (int key = int(lane / 32); key < p.rows; key += 4) {
        const int kindex = (3 * key + 1) * p.cols + channel;
        const float score = KT_SUM(fma(qa, a[kindex], qb * a[kindex + 32])) * 0.125f;
        if (lane % 32 == 0) scores[key] = score;
    }
    KT_SYNC();
    float maximum = -3.402823466e38f;
    for (int key = int(lane); key < p.rows; key += 128) maximum = fmax(maximum, scores[key]);
    reduction[lane] = maximum;
    KT_SYNC();
    for (int step = 64; step > 0; step >>= 1) {
        if (lane < uint(step)) reduction[lane] = fmax(reduction[lane], reduction[lane + step]);
        KT_SYNC();
    }
    maximum = reduction[0];
    KT_SYNC();
    float sum = 0.f;
    for (int key = int(lane); key < p.rows; key += 128) {
        const float term = exp(scores[key] - maximum);
        scores[key] = term;
        sum += term;
    }
    reduction[lane] = sum;
    KT_SYNC();
    for (int step = 64; step > 0; step >>= 1) {
        if (lane < uint(step)) reduction[lane] += reduction[lane + step];
        KT_SYNC();
    }
    const int col = head * 64 + int(lane % 64);
    float partial = 0.f;
    for (int key = int(lane / 64); key < p.rows; key += 2)
        partial = fma(scores[key], a[(3 * key + 2) * p.cols + col], partial);
    const float inv = 1.f / reduction[0];
    KT_SYNC();
    reduction[lane] = partial;
    KT_SYNC();
    if (lane < 64) out[row * p.cols + col] = (partial + reduction[lane + 64]) * inv;
}

KT_KERNEL void kitten_lstm(KT_BUFFERS) {
    KT_IDS
    KT_LOCAL float state[256];
    KT_LOCAL float cell[256];
    KT_LOCAL float gates[1024];
    const int hidden = p.cols;
    const int direction = int(group);
    const KT_DEVICE float* weights = b + direction * hidden * 4 * hidden;
    const int state_offset = direction * 2 * hidden;
    for (int j = int(lane); j < hidden; j += 128) {
        state[j] = p.a ? c[state_offset + j] : 0.f;
        cell[j] = p.a ? c[state_offset + hidden + j] : 0.f;
    }
    KT_SYNC();
    const int end = p.b ? p.a + p.b : p.rows;
    for (int step = p.a; step < end; ++step) {
        const int row = direction == 0 ? step : p.rows - 1 - step;
        const int offset = (row * 2 + direction) * 4 * hidden;
        for (int j = int(lane) * 4; j < 4 * hidden; j += 512) {
            float i = 0.f, f = 0.f, g = 0.f, o = 0.f;
            if (step > 0) {
                for (int k = 0; k < hidden; ++k) {
                    const float x = state[k];
                    const int w = k * 4 * hidden + j;
                    i = fma(x, weights[w], i);
                    f = fma(x, weights[w + 1], f);
                    g = fma(x, weights[w + 2], g);
                    o = fma(x, weights[w + 3], o);
                }
            }
            gates[j] = a[offset + j] + i;
            gates[j + 1] = a[offset + j + 1] + f;
            gates[j + 2] = a[offset + j + 2] + g;
            gates[j + 3] = a[offset + j + 3] + o;
        }
        KT_SYNC();
        for (int j = int(lane); j < hidden; j += 128) {
            const float update = kt_sigmoid(gates[j]) * kt_tanh(gates[2 * hidden + j]);
            cell[j] = fma(kt_sigmoid(gates[hidden + j]), cell[j], update);
            const float next = kt_sigmoid(gates[3 * hidden + j]) * kt_tanh(cell[j]);
            state[j] = next;
            out[(row * 2 + direction) * hidden + j] = next;
        }
        KT_SYNC();
    }
    if (end < p.rows) {
        KT_DEVICE float* memory = const_cast<KT_DEVICE float*>(c);
        for (int j = int(lane); j < hidden; j += 128) {
            memory[state_offset + j] = state[j];
            memory[state_offset + hidden + j] = cell[j];
        }
    }
}

KT_CONST float kitten_tau = 6.2831853071795864769f;
// torch.hann_window(20), which is not symmetric in FP32. PyTorch computes it on the host, and one value differs
// between Arm and x86.
#ifdef __METAL_VERSION__
#define KT_HANN_8 .904508531f
#else
#define KT_HANN_8 .904508471f
#endif
KT_CONST float hann[20] = {
    0.f, .02447173f, .0954914987f, .206107378f, .345491529f,
    .5f, .654508531f, .793892622f, KT_HANN_8, .9755283f,
    1.f, .97552824f, .904508471f, .793892503f, .654508531f,
    .5f, .345491439f, .206107259f, .0954913795f, .02447173f
};
KT_CONST float cosine[20] = {
    1.f, .9510565163f, .8090169944f, .5877852523f, .3090169944f, 0.f,
    -.3090169944f, -.5877852523f, -.8090169944f, -.9510565163f, -1.f,
    -.9510565163f, -.8090169944f, -.5877852523f, -.3090169944f, 0.f,
    .3090169944f, .5877852523f, .8090169944f, .9510565163f
};

KT_KERNEL void kitten_phase(KT_BUFFERS) {
#ifdef __METAL_VERSION__
#pragma clang fp reassociate(off) contract(off)
#endif
    KT_IDS
    if (gid >= 9) return;
    const float harmonic = float(gid + 1);
    // The excitation scales these running sums by 1885 radians, so the last bit of every step and the order of
    // additions are audible in the error. Both follow PyTorch on the same device.
#ifdef __METAL_VERSION__
    // The engine sums the rows afterwards.
    for (int row = 0; row < p.rows; ++row) {
        const float turns = kt_divide(a[row] * harmonic, 24000.f);
        out[row * 9 + gid] = turns - floor(turns);
    }
#else
    float sum = 0.f;
    for (int row = 0; row < p.rows; ++row) {
        const float turns = __fmul_rn(__fmul_rn(a[row], harmonic), 1.f / 24000.f);
        sum = __fadd_rn(sum, turns - floor(turns));
        out[row * 9 + gid] = sum;
    }
#endif
}

// Phase of the excitation between two running sums, rounded like the original on each device.
KT_INLINE float kitten_radians(float left, float right, float fraction) {
#ifdef __METAL_VERSION__
#pragma clang fp reassociate(off) contract(off)
#endif
    left = left * kitten_tau * 300.f;
    right = right * kitten_tau * 300.f;
#ifdef __METAL_VERSION__
    return fma(fraction, right, (1.f - fraction) * left);
#else
    return fma(1.f - fraction, left, fraction * right);
#endif
}

// The functions PyTorch calls. The shorter versions above and in fast math round differently.
#ifdef __METAL_VERSION__
#define kitten_sine precise::sin
#define kitten_tanh precise::tanh
#define kitten_product(x, y) ((x) * (y))
#else
#define kitten_sine sinf
#define kitten_tanh tanhf
#define kitten_product(x, y) __fmul_rn(x, y)  // never part of a fused operation
#endif

KT_INLINE float kitten_uniform(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return (float(x >> 8u) + 1.f) * (1.f / 16777217.f);
}

KT_KERNEL void kitten_excitation(KT_BUFFERS) {
#ifdef __METAL_VERSION__
#pragma clang fp reassociate(off) contract(off)
#endif
    KT_IDS
    if (gid >= uint(p.rows)) return;
    const bool voiced = a[gid / 300] > 10.f;
    const float sample = fmin(float(p.a - 1), fmax(0.f, fma(1.f / 300.f, float(gid) + .5f, -.5f)));
    const int left = int(sample), right = left + int(left + 1 < p.a);
    const float fraction = sample - float(left);
    const uint seed = uint(KT_INTS(e)[0]);
    // The matrix product of PyTorch adds nine values in four lanes on MPS and in one on CUDA.
#ifdef __METAL_VERSION__
    const int lanes = 4;
#else
    const int lanes = 1;
#endif
    float sums[4] = {0.f, 0.f, 0.f, 0.f};
    for (int h = 0; h < 9; ++h) {
        const float phase = kitten_radians(b[left * 9 + h], b[right * 9 + h], fraction);
        float value = voiced ? kitten_product(0.1f, kitten_sine(phase)) : 0.f;
        if (seed != 0u) {
            const uint index = gid * 9u + uint(h);
            const float u = kitten_uniform(seed ^ (index * 0x9e3779b9u));
            const float v = kitten_uniform((seed + 1u) ^ (index * 0x85ebca6bu));
            value += sqrt(-2.f * log(u)) * kt_cos(kitten_tau * v) * (voiced ? .003f : .1f / 3.f);
        }
        sums[h % lanes] = fma(value, c[h], sums[h % lanes]);
    }
    out[gid] = kitten_tanh(((sums[0] + sums[2]) + (sums[1] + sums[3])) + d[0]);
}

KT_INLINE int kitten_reflect(int sample, int samples) {
    if (sample < 0) return -sample;
    return sample < samples ? sample : 2 * samples - 2 - sample;
}

KT_INLINE float kitten_sine_20(int twentieths) {
    return cosine[(twentieths + 15) % 20];
}

#ifndef __METAL_VERSION__
// Rotate a value clockwise by twentieths of a turn.
KT_INLINE void kitten_turn(float& re, float& im, int twentieths) {
    const float c = cosine[twentieths], s = kitten_sine_20(twentieths), r = re;
    re = fma(r, c, kitten_product(im, s));
    im = fma(-r, s, kitten_product(im, c));
}
#endif

// The network reads the angle of every frequency, and the angle jumps where a value crosses the negative real axis.
// On which side it falls can depend on the last bit, so all steps up to here round like the original.
KT_KERNEL void kitten_stft(KT_BUFFERS) {
    KT_IDS
#ifdef __METAL_VERSION__
    // The engine transforms these windowed frames afterwards.
    if (gid >= uint(p.rows * 20)) return;
    const int position = int(gid % 20);
    out[gid] = a[kitten_reflect(int(gid / 20) * 5 - 10 + position, p.a)] * hann[position];
#else
    if (gid >= uint(p.rows * 11)) return;
    const int frame = int(gid / 11), frequency = int(gid % 11);
    // The steps of cuFFT, which give its bits: transforms of 5 samples for four parts, each at bin 0, 1 or 2, then two
    // stages of 2. The last part turns twice. Frequencies 3, 4, 8 and 9 are the conjugates of 17, 16, 12 and 11.
    const bool mirrored = frequency % 5 > 2;
    const int source = mirrored ? 20 - frequency : frequency;
    const int bin = source % 5, quarter = source / 5;
    float re[4], im[4];
    for (int part = 0; part < 4; ++part) {
        float x[5];
        for (int i = 0; i < 5; ++i) {
            const int position = part + 4 * i;
            x[i] = kitten_product(a[kitten_reflect(frame * 5 - 10 + position, p.a)], hann[position]);
        }
        const float sum = x[1] + x[4], inner = x[2] + x[3], difference = x[1] - x[4], other = x[2] - x[3];
        const int turn = 4 * bin;
        re[part] = fma(inner, cosine[2 * turn % 20], fma(sum, cosine[turn], x[0]));
        im[part] = -fma(other, kitten_sine_20(2 * turn), kitten_product(difference, kitten_sine_20(turn)));
        if (part > 1) kitten_turn(re[part], im[part], 2 * bin);
    }
    const float half = quarter % 2 == 0 ? 1.f : -1.f;
    const float even_re = re[0] + half * re[2], even_im = im[0] + half * im[2];
    float odd_re = re[1] + half * re[3], odd_im = im[1] + half * im[3];
    kitten_turn(odd_re, odd_im, bin);
    const float side = quarter < 2 ? 1.f : -1.f;
    const float real = even_re + side * (quarter % 2 == 0 ? odd_re : odd_im) + 0.f;
    float imaginary = even_im + side * (quarter % 2 == 0 ? odd_im : -odd_re);
    if (mirrored) imaginary = -imaginary;
    imaginary = frequency % 10 == 0 ? 0.f : imaginary + 0.f;  // cuFFT has no negative zero, which would turn pi into -pi
    out[frame * 22 + frequency] = sqrt(fma(real, real, imaginary * imaginary));
    out[frame * 22 + 11 + frequency] = atan2(imaginary, real);
#endif
}

KT_KERNEL void kitten_spectrum(KT_BUFFERS) {
    KT_IDS
    if (gid >= uint(p.rows * 11)) return;
    const int frame = int(gid / 11), frequency = int(gid % 11);
    const int index = frame * 22 + frequency;
    const float value = a[index];
    const float amplitude = p.a ? (value > 20.f ? value : (value < -15.f ? exp(value) : log(1.f + exp(value)))) : exp(value);
    const float phase = kt_sin(a[index + 11]);
    out[index] = amplitude * kt_cos(phase);
    out[index + 11] = amplitude * kt_sin(phase);
}

KT_KERNEL void kitten_inverse(KT_BUFFERS) {
    KT_IDS
    if (gid >= uint(p.rows * 20)) return;
    const int frame = int(gid / 20), sample = int(gid % 20);
    const int base = frame * 22;
    float value = a[base] + a[base + 10] * (sample % 2 == 0 ? 1.f : -1.f);
    for (int frequency = 1; frequency < 10; ++frequency) {
        const int index = (sample * frequency) % 20;
        value += 2.f * fma(a[base + frequency], cosine[index], -a[base + 11 + frequency] * cosine[(index + 15) % 20]);
    }
    out[gid] = value * 0.05f * hann[sample];
}

KT_KERNEL void kitten_audio(KT_BUFFERS) {
    KT_IDS
    if (gid >= uint(p.rows)) return;
    const int sample = int(gid) + 10;
    const int first = sample < 19 ? 0 : (sample - 15) / 5;
    const int last = sample / 5 < p.a ? sample / 5 : p.a - 1;
    float sum = 0.f, scale = 0.f;
    for (int frame = first; frame <= last; ++frame) {
        const int offset = sample - 5 * frame;
        sum += a[20 * frame + offset];
        scale = fma(hann[offset], hann[offset], scale);
    }
    out[gid] = sum / scale;
}
)kitten";

} // namespace tfkitten
