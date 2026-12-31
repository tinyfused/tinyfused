// SPDX-License-Identifier: MIT OR Apache-2.0
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define DF_DEVICE inline
#define DF_READ device const
#define DF_WRITE device
#define DF_LOCAL threadgroup
#define DF_SHARED threadgroup
#define DF_SYNC() threadgroup_barrier(mem_flags::mem_threadgroup)
#define DF_HALF half
#define DF_TO_HALF(x) half(x)
#define DF_FROM_HALF(x) float(x)


struct Params {
    int frames, samples, fft, hop, erb, df, order, ahead;
    int base, count, rows, ci, co, fi, fo, kt, kf;
    int stride, flags, k, n, groups, act, aux;
    int radices[12];
    float alpha, low, high, beta;
};

enum Flag {
    Transpose = 1, Residual = 2, Intermediate = 4, Concat = 8, HasBias = 16,
    VectorConv = 32, HalfOutput = 64
};
enum Activation { None, Relu, Sigmoid, Tanh, Lsnr };

struct alignas(8) Complex { float re, im; };

DF_DEVICE float4 load_half4(device const half* p) {
    return float4(*reinterpret_cast<device const half4*>(p));
}

DF_DEVICE void store_half4(device half* p, float4 v) {
    *reinterpret_cast<device half4*>(p) = half4(v);
}

DF_DEVICE Complex cmul(Complex a, Complex b) {
    return {fma(a.re, b.re, -a.im * b.im), fma(a.re, b.im, a.im * b.re)};
}

DF_DEVICE float logistic(float x) { return 1.0f / (1.0f + exp(-x)); }

DF_DEVICE float activate(float x, Params p) {
    switch (p.act) {
        case Relu: return fmax(x, 0.0f);
        case Sigmoid: return logistic(x);
        case Tanh: return tanh(x);
        case Lsnr: return fma(logistic(x), p.high - p.low, p.low);
        default: return x;
    }
}

// Mixed-radix DIT stages on a digit-reversed input. The root table is shared
// by analysis and synthesis. One workgroup owns a whole frame.
DF_DEVICE void fft_stages(DF_LOCAL Complex* a, DF_LOCAL Complex* b, DF_READ float* roots,
                          Params p, int lane, int lanes, bool inverse) {
    int sub = 1;
    for (int stage = 0; stage < 12 && p.radices[stage]; ++stage) {
        const int radix = p.radices[stage];
        const int size = sub * radix;
        const int root_stride = p.fft / size;
        for (int index = lane; index < p.fft; index += lanes) {
            const int k = index % size;
            const int input = index - k + k % sub;
            Complex sum = a[input];
            for (int j = 1; j < radix; ++j) {
                const int root = 2 * ((j * k) % size) * root_stride;
                const Complex w{roots[root], inverse ? roots[root + 1] : -roots[root + 1]};
                Complex v = cmul(a[input + j * sub], w);
                sum.re += v.re;
                sum.im += v.im;
            }
            b[index] = sum;
        }
        DF_SYNC();
        DF_LOCAL Complex* previous = a;
        a = b;
        b = previous;
        sub = size;
    }
}

DF_DEVICE bool fft_in_second(Params p) {
    int count = 0;
    while (count < 12 && p.radices[count]) ++count;
    return (count & 1) != 0;
}

kernel void df3_stft(
    DF_READ float* pcm [[buffer(0)]],
    DF_READ float* tables [[buffer(1)]],
    DF_WRITE Complex* spec [[buffer(2)]],
    constant Params& p [[buffer(6)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_lane [[thread_index_in_threadgroup]],
    uint raw_lanes [[threads_per_threadgroup]])
{
    const int group = int(raw_group);
    const int lane = int(raw_lane);
    const int lanes = int(raw_lanes);
    DF_SHARED Complex a[2048], b[2048];
    const int frame = p.base + group;
    const int start = frame * p.hop - (p.fft - p.hop);
    for (int i = lane; i < p.fft; i += lanes) {
        const int index = int(tables[3 * p.fft + i]);
        const int sample = start + index;
        a[i] = {(sample >= 0 && sample < p.samples) ? pcm[sample] * tables[index] : 0.0f, 0.0f};
    }
    DF_SYNC();
    fft_stages(a, b, tables + p.fft, p, lane, lanes, false);
    DF_LOCAL const Complex* result = fft_in_second(p) ? b : a;
    const int bins = p.fft / 2 + 1;
    const float scale = (2.0f * p.hop) / (p.fft * p.fft);
    if ((frame * bins) % 2 == 0) {
        for (int i = lane * 2; i + 1 < bins; i += lanes * 2) {
            const Complex a0 = result[i], a1 = result[i + 1];
            *reinterpret_cast<DF_WRITE float4*>(spec + frame * bins + i) =
                float4(a0.re * scale, i == 0 ? 0.0f : a0.im * scale,
                     a1.re * scale, i + 1 == bins - 1 ? 0.0f : a1.im * scale);
        }
        if (lane == 0 && bins % 2) spec[frame * bins + bins - 1] = {result[bins - 1].re * scale, 0.0f};
        return;
    }
    for (int i = lane; i < bins; i += lanes) {
        spec[frame * bins + i] = {result[i].re * scale,
            (i == 0 || i == bins - 1) ? 0.0f : result[i].im * scale};
    }
}

kernel void df3_istft(
    DF_READ Complex* spec [[buffer(0)]],
    DF_READ float* tables [[buffer(1)]],
    DF_WRITE float* time [[buffer(2)]],
    constant Params& p [[buffer(6)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_lane [[thread_index_in_threadgroup]],
    uint raw_lanes [[threads_per_threadgroup]])
{
    const int group = int(raw_group);
    const int lane = int(raw_lane);
    const int lanes = int(raw_lanes);
    DF_SHARED Complex a[2048], b[2048];
    const int frame = p.base + group;
    const int bins = p.fft / 2 + 1;
    for (int i = lane; i < p.fft; i += lanes) {
        const int j = int(tables[3 * p.fft + i]);
        const bool conjugate = j >= bins;
        Complex v = spec[frame * bins + (conjugate ? p.fft - j : j)];
        if (conjugate) v.im = -v.im;
        if (j == 0 || j == bins - 1) v.im = 0.0f;
        a[i] = v;
    }
    DF_SYNC();
    fft_stages(a, b, tables + p.fft, p, lane, lanes, true);
    DF_LOCAL const Complex* result = fft_in_second(p) ? b : a;
    if (p.fft % 4 == 0) {
        for (int i = lane * 4; i < p.fft; i += lanes * 4) {
            const float4 w = *reinterpret_cast<DF_READ float4*>(tables + i);
            *reinterpret_cast<DF_WRITE float4*>(time + frame * p.fft + i) =
                float4(result[i].re * w.x, result[i + 1].re * w.y,
                     result[i + 2].re * w.z, result[i + 3].re * w.w);
        }
        return;
    }
    for (int i = lane; i < p.fft; i += lanes) time[frame * p.fft + i] = result[i].re * tables[i];
}

kernel void df3_overlap_add(
    DF_READ float* time [[buffer(0)]],
    DF_WRITE float* pcm [[buffer(1)]],
    constant Params& p [[buffer(6)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_lane [[thread_index_in_threadgroup]],
    uint raw_lanes [[threads_per_threadgroup]])
{
    const int item = int(raw_group) * int(raw_lanes) + int(raw_lane);
    if (item >= p.count) return;
    const int sample = p.base + item;
    const int last = sample / p.hop + p.fft / p.hop;
    float sum = 0.0f;
    for (int frame = sample / p.hop; frame < last && frame < p.frames; ++frame) {
        const int j = sample - frame * p.hop + p.fft - p.hop;
        sum += time[frame * p.fft + j];
    }
    pcm[sample] = sum;
}

kernel void df3_feature_magnitudes(
    DF_READ Complex* spec [[buffer(0)]],
    DF_READ float* tables [[buffer(1)]],
    DF_WRITE float* magnitudes [[buffer(2)]],
    constant Params& p [[buffer(6)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_lane [[thread_index_in_threadgroup]],
    uint raw_lanes [[threads_per_threadgroup]])
{
    const int item = int(raw_group) * int(raw_lanes) + int(raw_lane);
    if (item >= p.count) return;
    const int bins = p.fft / 2 + 1;
    const int width = p.erb + p.df;
    const int index = p.base + item;
    const int frame = index / width, feature = index % width;
    if (feature < p.erb) {
        const int first = int(tables[4 * p.fft + feature]);
        const int last = int(tables[4 * p.fft + feature + 1]);
    float power = 0.0f;
    int k = first;
    if ((frame * bins + k) % 2 != 0 && k < last) {
        const Complex v = spec[frame * bins + k++];
        power += fma(v.re, v.re, v.im * v.im);
    }
    for (; k + 1 < last; k += 2) {
        const float4 v = *reinterpret_cast<DF_READ float4*>(spec + frame * bins + k);
        power += fma(v.x, v.x, v.y * v.y);
        power += fma(v.z, v.z, v.w * v.w);
    }
    if (k < last) {
        const Complex v = spec[frame * bins + k];
        power += fma(v.re, v.re, v.im * v.im);
    }
    const float db = 10.0f * log10(power / (last - first) + 1e-10f);
        magnitudes[index] = db;
    } else {
        const Complex v = spec[frame * bins + feature - p.erb];
        magnitudes[index] = sqrt(fma(v.re, v.re, v.im * v.im));
    }
}

kernel void df3_features(
    DF_READ Complex* spec [[buffer(0)]],
    DF_READ float* magnitudes [[buffer(1)]],
    DF_WRITE float* erb [[buffer(2)]],
    DF_WRITE Complex* df [[buffer(3)]],
    DF_WRITE float* state [[buffer(4)]],
    constant Params& p [[buffer(6)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_lane [[thread_index_in_threadgroup]],
    uint raw_lanes [[threads_per_threadgroup]])
{
    const int item = int(raw_group) * int(raw_lanes) + int(raw_lane);
    if (item >= p.count) return;
    const int bins = p.fft / 2 + 1;
    const int width = p.erb + p.df;
    const int end = p.base + p.rows;
    const float update = 1.0f - p.alpha;
    if (item < p.erb) {
        float mean = p.base ? state[item] : -60.0f - 30.0f * item / (p.erb - 1);
        for (int frame = p.base; frame < end; ++frame) {
            const float db = magnitudes[frame * width + item];
            mean = fma(db, update, mean * p.alpha);
            if (frame >= p.ahead) erb[(frame - p.ahead) * p.erb + item] = (db - mean) / 40.0f;
        }
        state[item] = mean;
        if (end == p.frames) {
            for (int frame = p.frames - p.ahead; frame < p.frames; ++frame) {
                if (frame >= 0) erb[frame * p.erb + item] = 0.0f;
            }
        }
    } else {
        const int bin = item - p.erb;
        float mean = p.base ? state[item] : 0.001f - 0.0009f * bin / (p.df - 1);
        for (int frame = p.base; frame < end; ++frame) {
            const Complex v = spec[frame * bins + bin];
            mean = fma(magnitudes[frame * width + item], update, mean * p.alpha);
            const float denom = sqrt(fmax(mean, 1e-30f));
            if (frame >= p.ahead) df[(frame - p.ahead) * p.df + bin] = {v.re / denom, v.im / denom};
        }
        state[item] = mean;
        if (end == p.frames) {
            for (int frame = p.frames - p.ahead; frame < p.frames; ++frame) {
                if (frame >= 0) df[frame * p.df + bin] = {0.0f, 0.0f};
            }
        }
    }
}

DF_DEVICE int conv_position(int t, int f, int ktap, int ftap, Params p) {
    int it, ix;
    if (p.flags & Transpose) {
        it = t - ktap;
        const int numerator = f + p.kf / 2 - ftap;
        if (numerator < 0 || numerator % p.stride) return -1;
        ix = numerator / p.stride;
    } else {
        it = t + ktap - (p.kt - 1);
        ix = f * p.stride + ftap - p.kf / 2;
    }
    if (it < 0 || it >= p.frames || ix < 0 || ix >= p.fi) return -1;
    return (it * p.fi + ix) * p.ci;
}

kernel void df3_gather_conv(
    DF_READ float* input [[buffer(0)]],
    DF_READ float* residual [[buffer(1)]],
    DF_WRITE DF_HALF* out [[buffer(2)]],
    constant Params& p [[buffer(6)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_lane [[thread_index_in_threadgroup]],
    uint raw_lanes [[threads_per_threadgroup]])
{
    const int item = int(raw_group) * int(raw_lanes) + int(raw_lane);
    if (item >= p.count) return;
    const int row = p.aux + item / p.k;
    const int k = item % p.k;
    const int tap = k / p.ci;
    float v = 0.0f;
    if (tap < p.kt * p.kf) {
        const int offset = conv_position(row / p.fo, row % p.fo, tap / p.kf, tap % p.kf, p);
        if (offset >= 0) {
            const int index = offset + k % p.ci;
            v = input[index];
            if (p.flags & Residual) v += residual[index];
        }
    }
    out[item] = DF_TO_HALF(v);
}

kernel void df3_spatial_conv(
    DF_READ float* input [[buffer(0)]],
    DF_READ float* residual [[buffer(1)]],
    DF_READ DF_HALF* w [[buffer(2)]],
    DF_READ float* bias [[buffer(3)]],
    DF_WRITE unsigned char* out [[buffer(4)]],
    constant Params& p [[buffer(6)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_lane [[thread_index_in_threadgroup]],
    uint raw_lanes [[threads_per_threadgroup]])
{
    const int item = int(raw_group) * int(raw_lanes) + int(raw_lane);
    if (item >= p.count) return;
    const bool intermediate = (p.flags & Intermediate) != 0;
    const int width = intermediate ? p.k : p.co;
    if (p.flags & VectorConv) {
        const int row = p.aux + (item * 4) / width;
        const int oc = (item * 4) % width;
        float4 sum = 0.0f;
        if (oc < p.co) {
            const bool depthwise = p.groups > 1;
            const int inputs = depthwise ? 1 : p.ci;
            const int t = row / p.fo, f = row % p.fo;
            for (int kt = 0; kt < p.kt; ++kt) {
                for (int kf = 0; kf < p.kf; ++kf) {
                    const int position = conv_position(t, f, kt, kf, p);
                    if (position < 0) continue;
                    const int tap = ((kt * p.kf + kf) * inputs) * p.co + oc;
                    for (int k = 0; k < inputs; ++k) {
                        float4 value;
                        if (depthwise) {
                            value = *reinterpret_cast<DF_READ float4*>(input + position + oc);
                            if (p.flags & Residual) {
                                const float4 skip = *reinterpret_cast<DF_READ float4*>(residual + position + oc);
                                value += skip;
                            }
                        } else {
                            float v = input[position + k];
                            if (p.flags & Residual) v += residual[position + k];
                            value = float4(v);
                        }
                        const float4 coeff = load_half4(w + tap + k * p.co);
                        sum = fma(value, coeff, sum);
                    }
                }
            }
        }
        if (intermediate) {
            store_half4(reinterpret_cast<DF_WRITE DF_HALF*>(out) + item * 4, sum);
        } else {
            const float4 b = *reinterpret_cast<DF_READ float4*>(bias + oc);
            *reinterpret_cast<DF_WRITE float4*>(out + (row * p.co + oc) * sizeof(float)) =
                float4(activate(sum.x + b.x, p), activate(sum.y + b.y, p),
                     activate(sum.z + b.z, p), activate(sum.w + b.w, p));
        }
        return;
    }
    const int row = p.aux + item / width;
    const int oc = item % width;
    float sum = 0.0f;
    if (oc < p.co) {
        const int inputs = p.ci / p.groups;
        const int ic = oc / (p.co / p.groups) * inputs;
        const int t = row / p.fo, f = row % p.fo;
        for (int kt = 0; kt < p.kt; ++kt) {
            for (int kf = 0; kf < p.kf; ++kf) {
                const int position = conv_position(t, f, kt, kf, p);
                if (position < 0) continue;
                const int tap = ((kt * p.kf + kf) * inputs) * p.co + oc;
                for (int k = 0; k < inputs; ++k) {
                    const int index = position + ic + k;
                    float v = input[index];
                    if (p.flags & Residual) v += residual[index];
                    sum = fma(v, DF_FROM_HALF(w[tap + k * p.co]), sum);
                }
            }
        }
    }
    if (intermediate) reinterpret_cast<DF_WRITE DF_HALF*>(out)[item] = DF_TO_HALF(sum);
    else reinterpret_cast<DF_WRITE float*>(out)[row * p.co + oc] = activate(sum + bias[oc], p);
}

// Four outputs per thread for groups of at least four outputs, so that they span
// at most two groups. Padded outputs of an intermediate row are zero.
kernel void df3_group_conv(
    device const float* input [[buffer(0)]],
    device const float* residual [[buffer(1)]],
    device const half* w [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device void* out [[buffer(4)]],
    constant Params& p [[buffer(6)]],
    uint item [[thread_position_in_grid]])
{
    if (int(item) >= p.count) return;
    const bool intermediate = p.flags & Intermediate;
    const int width = intermediate ? p.k : p.co;
    const int row = p.aux + item * 4 / width, oc = item * 4 % width;
    const int inputs = p.ci / p.groups, outputs = p.co / p.groups;
    const int from = min(oc, p.co - 4); // the weights of the last outputs end the tensor
    const int g0 = from / outputs * inputs, g1 = (from + 3) / outputs * inputs;
    const bool4 upper = (from + int4(0, 1, 2, 3)) / outputs * inputs != g0;
    const int t = row / p.fo, f = row % p.fo;
    float4 sum = 0.0f;
    for (int tap = 0; tap < p.kt * p.kf && oc < p.co; ++tap) {
        const int position = conv_position(t, f, tap / p.kf, tap % p.kf, p);
        if (position < 0) continue;
        device const float* x = input + position;
        device const float* y = residual + position;
        device const half* coeff = w + tap * inputs * p.co + from;
        for (int k = 0; k < inputs; ++k) {
            float2 v(x[g0 + k], x[g1 + k]);
            if (p.flags & Residual) v += float2(y[g0 + k], y[g1 + k]);
            sum = fma(select(float4(v.x), float4(v.y), upper),
                      float4(*reinterpret_cast<device const packed_half4*>(coeff + k * p.co)), sum);
        }
    }
    if (intermediate) {
        const int shift = oc - from;
        half4 v = 0;
        for (int i = 0; i + shift < 4; ++i) v[i] = half(sum[i + shift]);
        reinterpret_cast<device half4*>(out)[item] = oc < p.co ? v : half4(0);
    } else {
        const float4 b = *reinterpret_cast<device const packed_float4*>(bias + oc);
        reinterpret_cast<device float4*>(out)[(row * p.co + oc) / 4] =
            float4(activate(sum.x + b.x, p), activate(sum.y + b.y, p),
                   activate(sum.z + b.z, p), activate(sum.w + b.w, p));
    }
}

kernel void df3_finish_conv(
    DF_READ float* sum [[buffer(0)]],
    DF_READ float* bias [[buffer(1)]],
    DF_WRITE float* out [[buffer(2)]],
    constant Params& p [[buffer(6)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_lane [[thread_index_in_threadgroup]],
    uint raw_lanes [[threads_per_threadgroup]])
{
    const int item = int(raw_group) * int(raw_lanes) + int(raw_lane);
    if (item >= p.count) return;
    const int row = item / p.co;
    const int c = item % p.co;
    out[(p.aux + row) * p.co + c] = activate(sum[row * p.n + c] + bias[c], p);
}

kernel void df3_combine(
    DF_READ float* x [[buffer(0)]],
    DF_READ float* y [[buffer(1)]],
    DF_WRITE float* out [[buffer(2)]],
    constant Params& p [[buffer(6)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_lane [[thread_index_in_threadgroup]],
    uint raw_lanes [[threads_per_threadgroup]])
{
    const int item = int(raw_group) * int(raw_lanes) + int(raw_lane);
    if (item >= p.count) return;
    const int index = p.base + item;
    if (p.flags & Concat) {
        const int c = index % p.co, first = (index / p.co) * p.ci;
        out[index] = c < p.ci ? x[first + c] : y[first + c - p.ci];
    } else {
        out[index] = x[index] + y[index];
    }
}

kernel void df3_pack_linear(
    DF_READ float* x [[buffer(0)]],
    DF_WRITE DF_HALF* out [[buffer(1)]],
    constant Params& p [[buffer(6)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_lane [[thread_index_in_threadgroup]],
    uint raw_lanes [[threads_per_threadgroup]])
{
    const int item = int(raw_group) * int(raw_lanes) + int(raw_lane);
    if (item >= p.count) return;
    const int k = item % p.k;
    const int row = p.aux + item / p.k;
    out[item] = DF_TO_HALF(k < p.ci ? x[row * p.ci + k] : 0.0f);
}

kernel void df3_group_linear(
    DF_READ float* x [[buffer(0)]],
    DF_READ DF_HALF* w [[buffer(1)]],
    DF_READ float* bias [[buffer(2)]],
    DF_WRITE void* out [[buffer(3)]],
    constant Params& p [[buffer(6)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_lane [[thread_index_in_threadgroup]],
    uint raw_lanes [[threads_per_threadgroup]])
{
    const int item = int(raw_group) * int(raw_lanes) + int(raw_lane);
    if (item >= p.count) return;
    const int i = p.base + item;
    const int row = i / p.co, c = i % p.co;
    const int xi = row * p.ci + c / p.n * p.k;
    const int wi = c * p.k;
    float sum = 0.0f;
    if (p.k % 4 == 0) {
        for (int k = 0; k < p.k; k += 4) {
            const float4 v = *reinterpret_cast<DF_READ float4*>(x + xi + k);
            const float4 coeff = load_half4(w + wi + k);
            sum = fma(v.x, coeff.x, sum);
            sum = fma(v.y, coeff.y, sum);
            sum = fma(v.z, coeff.z, sum);
            sum = fma(v.w, coeff.w, sum);
        }
    } else {
        for (int k = 0; k < p.k; ++k) sum = fma(x[xi + k], DF_FROM_HALF(w[wi + k]), sum);
    }
    if (p.flags & HasBias) sum += bias[c];
    const float value = activate(sum, p);
    if (p.flags & HalfOutput) reinterpret_cast<device half*>(out)[i] = half(value);
    else reinterpret_cast<device float*>(out)[i] = value;
}

// One SIMD group computes 8 frames by 16 outputs of one group. It needs group
// widths that are multiples of 8; df3_group_linear covers the other shapes.
kernel void df3_group_gemm(
    device const float* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device void* out [[buffer(3)]],
    constant Params& p [[buffer(6)]],
    uint3 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const int first = p.base / p.co + int(at.z) * 8, group = at.y, col = at.x * 16;
    const bool second = col + 8 < p.n;
    x += first * p.ci + group * p.k;
    w += (group * p.n + col) * p.k;
    simdgroup_float8x8 a = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), b = a;
    for (int k = 0; k < p.k; k += 8) {
        simdgroup_float8x8 v;
        simdgroup_half8x8 coeff;
        simdgroup_load(v, x + k, p.ci);
        simdgroup_load(coeff, w + k, p.k, 0, true);
        simdgroup_multiply_accumulate(a, v, coeff, a);
        if (second) {
            simdgroup_load(coeff, w + 8 * p.k + k, p.k, 0, true);
            simdgroup_multiply_accumulate(b, v, coeff, b);
        }
    }
    threadgroup float sums[128];
    simdgroup_store(a, sums, 16);
    simdgroup_store(b, sums + 8, 16);
    DF_SYNC();
    for (int i = lane; i < 128; i += 32) {
        const int c = col + i % 16;
        if (c >= p.n) continue;
        const int to = (first + i / 16) * p.co + group * p.n + c;
        const float value = activate(sums[i] + ((p.flags & HasBias) ? bias[group * p.n + c] : 0.0f), p);
        if (p.flags & HalfOutput) reinterpret_cast<device half*>(out)[to] = half(value);
        else reinterpret_cast<device float*>(out)[to] = value;
    }
}

kernel void df3_finish_linear(
    DF_READ float* x [[buffer(0)]],
    DF_READ float* bias [[buffer(1)]],
    DF_WRITE float* out [[buffer(2)]],
    constant Params& p [[buffer(6)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_lane [[thread_index_in_threadgroup]],
    uint raw_lanes [[threads_per_threadgroup]])
{
    const int item = int(raw_group) * int(raw_lanes) + int(raw_lane);
    if (item >= p.count) return;
    const int row = item / p.co, c = item % p.co;
    float v = x[row * p.n + c];
    if (p.flags & HasBias) v += bias[c];
    out[(p.aux + row) * p.co + c] = activate(v, p);
}

// The three recurrent gates share the previous state. Alternating the two
// workgroup arrays needs only one barrier per timestep, including for H > 256.
kernel void df3_gru(
    DF_READ float* gates [[buffer(0)]],
    DF_READ DF_HALF* w [[buffer(1)]],
    DF_READ float* bias [[buffer(2)]],
    DF_WRITE float* out [[buffer(3)]],
    constant Params& p [[buffer(6)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_lane [[thread_index_in_threadgroup]],
    uint raw_lanes [[threads_per_threadgroup]])
{
    const int lane = int(raw_lane);
    const int lanes = int(raw_lanes);
    DF_SHARED float states[2][512];
    const int h = p.ci;
    for (int j = lane; j < h; j += lanes) states[0][j] = p.base ? out[(p.base - 1) * h + j] : 0.0f;
    DF_SYNC();
    int current = 0;
    for (int step = 0; step < p.count; ++step) {
        const int t = p.base + step;
        for (int j = lane; j < h; j += lanes) {
            float r = bias[3 * h + j], z = bias[4 * h + j], n = bias[5 * h + j];
            for (int k = 0; k < h; ++k) {
                const float prev = states[current][k];
                const int index = (k * h + j) * 4;
                const float4 coeff = load_half4(w + index);
                r = fma(prev, coeff.x, r);
                z = fma(prev, coeff.y, z);
                n = fma(prev, coeff.z, n);
            }
            const int i = t * 3 * h + j;
            r = logistic(gates[i] + bias[j] + r);
            z = logistic(gates[i + h] + bias[h + j] + z);
            n = tanh(gates[i + 2 * h] + bias[2 * h + j] + r * n);
            const float result = fma(z, states[current][j] - n, n);
            states[1 - current][j] = result;
            out[t * h + j] = result;
        }
        DF_SYNC();
        current = 1 - current;
    }
}

kernel void df3_gru_parallel(
    DF_READ float* gates [[buffer(0)]],
    DF_READ DF_HALF* w [[buffer(1)]],
    DF_READ float* bias [[buffer(2)]],
    DF_WRITE float* out [[buffer(3)]],
    constant Params& p [[buffer(6)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_lane [[thread_index_in_threadgroup]],
    uint raw_lanes [[threads_per_threadgroup]])
{
    const int lane = int(raw_lane);
    const int lanes = int(raw_lanes);
    DF_SHARED float states[2][512];
    DF_SHARED float4 partial[3][512];
    const int h = p.ci;
    const int columns = lanes / 4;
    const int part = lane / columns, column = lane % columns;
    if (part == 0) {
        for (int j = column; j < h; j += columns)
            states[0][j] = p.base ? out[(p.base - 1) * h + j] : 0.0f;
    }
    DF_SYNC();
    int current = 0;
    for (int step = 0; step < p.count; ++step) {
        const int t = p.base + step;
        float4 local[4];
        for (int j = column; j < h; j += columns) {
            float4 sum = float4(0);
            for (int k = part; k < h; k += 4) {
                const float prev = states[current][k];
                const float4 coeff = load_half4(w + (k * h + j) * 4);
                sum.x = fma(prev, coeff.x, sum.x);
                sum.y = fma(prev, coeff.y, sum.y);
                sum.z = fma(prev, coeff.z, sum.z);
            }
            if (part == 0) local[j / columns] = sum;
            else partial[part - 1][j] = sum;
        }
        DF_SYNC();
        if (part == 0) {
            for (int j = column; j < h; j += columns) {
                const float4 a = local[j / columns], b = partial[0][j],
                             c = partial[1][j], d = partial[2][j];
                const int i = t * 3 * h + j;
                const float rh = ((a.x + b.x) + (c.x + d.x)) + bias[3 * h + j];
                const float zh = ((a.y + b.y) + (c.y + d.y)) + bias[4 * h + j];
                const float nh = ((a.z + b.z) + (c.z + d.z)) + bias[5 * h + j];
                const float r = logistic(gates[i] + bias[j] + rh);
                const float z = logistic(gates[i + h] + bias[h + j] + zh);
                const float n = tanh(gates[i + 2 * h] + bias[2 * h + j] + r * nh);
                const float result = fma(z, states[current][j] - n, n);
                states[1 - current][j] = result;
                out[t * h + j] = result;
            }
        }
        DF_SYNC();
        current = 1 - current;
    }
}

// Weights in the order df3_gru_256 reads them, so that each SIMD group loads one
// contiguous row at a time: [SIMD group][four inputs][unit][gate][lane].
kernel void df3_pack_recurrence(
    device const half4* weights [[buffer(0)]],
    device half4* packed [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    constexpr uint h = 256;
    const uint lane = index % 32, gate = index / 32 % 3, unit = index / 96 % 2;
    const uint step = index / 192 % 16, group = index / 3072;
    const uint j = group * 16 + lane / 4 * 2 + unit, k = lane % 4 * 64 + step * 4;
    packed[index] = half4(weights[k * h + j][gate], weights[(k + 1) * h + j][gate],
                          weights[(k + 2) * h + j][gate], weights[(k + 3) * h + j][gate]);
}

// Reading the weights and the state limits a step, not the arithmetic. Four lanes
// therefore share two units: each lane reads a quarter of the state once for both,
// and keeps the first `kept` of its 16 weight rows in registers for all steps.
kernel void df3_gru_256(
    device const float* gates_a [[buffer(0)]],
    device const half4* weights [[buffer(1)]],
    device const float* bias_a [[buffer(2)]],
    device float* out_a [[buffer(3)]],
    device const float* gates_b [[buffer(4)]],
    device const float* bias_b [[buffer(5)]],
    constant Params& p [[buffer(6)]],
    device float* out_b [[buffer(7)]],
    uint branch [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    constexpr int h = 256, rows = 16;
    constexpr int kept = 4; // the most that leaves room for 512 threads on M1
    const device float* gates = branch ? gates_b : gates_a;
    const device float* bias = branch ? bias_b : bias_a;
    device float* out = branch ? out_b : out_a;
    const int part = lane % 4, j = lane / 4 * 2 + part % 2;
    const bool owner = part < 2;
    weights += branch * (h * h * 3 / 4) + lane / 32 * 3072 + lane % 32;
    threadgroup float state[2][h];
    float previous = p.base && owner ? out[(p.base - 1) * h + j] : 0.0f;
    if (owner) state[0][j] = previous;
    const float3 bi(bias[j], bias[h + j], bias[2 * h + j]);
    const float3 bh(bias[3 * h + j], bias[4 * h + j], bias[5 * h + j]);
    half4 held[kept * 6];
    for (int i = 0; i < kept * 6; ++i) held[i] = weights[i * 32];
    DF_SYNC();

    int current = 0;
    for (int t = p.base; t < p.base + p.count; ++t) {
        threadgroup const float4* x = reinterpret_cast<threadgroup const float4*>(state[current]) + part * rows;
        float3 a = 0, b = 0;
        #pragma clang loop unroll(full)
        for (int i = 0; i < kept; ++i) {
            const float4 v = x[i];
            thread const half4* w = held + i * 6;
            a += float3(dot(float4(w[0]), v), dot(float4(w[1]), v), dot(float4(w[2]), v));
            b += float3(dot(float4(w[3]), v), dot(float4(w[4]), v), dot(float4(w[5]), v));
        }
        #pragma clang loop unroll(disable)
        for (int i = kept; i < rows; ++i) {
            const float4 v = x[i];
            device const half4* w = weights + i * 192;
            a += float3(dot(float4(w[0]), v), dot(float4(w[32]), v), dot(float4(w[64]), v));
            b += float3(dot(float4(w[96]), v), dot(float4(w[128]), v), dot(float4(w[160]), v));
        }
        const bool odd = part & 1;
        float3 sum = select(a, b, odd) + simd_shuffle_xor(select(b, a, odd), 1);
        sum += simd_shuffle_xor(sum, 2);
        if (owner) {
            const int at = t * 3 * h + j;
            const float r = logistic(gates[at] + bi.x + (sum.x + bh.x));
            const float z = logistic(gates[at + h] + bi.y + (sum.y + bh.y));
            const float n = tanh(gates[at + 2 * h] + bi.z + r * (sum.z + bh.z));
            previous = fma(z, previous - n, n);
            state[1 - current][j] = previous;
            out[t * h + j] = previous;
        }
        DF_SYNC();
        current = 1 - current;
    }
}

kernel void df3_filter(
    DF_READ Complex* spec [[buffer(0)]],
    DF_READ float* mask [[buffer(1)]],
    DF_READ Complex* coefs [[buffer(2)]],
    DF_READ Complex* path [[buffer(3)]],
    DF_READ float* tables [[buffer(4)]],
    DF_WRITE Complex* out [[buffer(5)]],
    constant Params& p [[buffer(6)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_lane [[thread_index_in_threadgroup]],
    uint raw_lanes [[threads_per_threadgroup]])
{
    const int item = int(raw_group) * int(raw_lanes) + int(raw_lane);
    if (item >= p.count) return;
    const int i = p.base + item;
    const int bins = p.fft / 2 + 1;
    const int row = i / bins, bin = i % bins;
    const int band = int(tables[4 * p.fft + p.erb + 1 + bin]);
    const float gain = mask[row * p.erb + band];
    Complex v{spec[i].re * gain, spec[i].im * gain};
    // The full spectrum receives the inverse ERB projection. The DF branch
    // replaces the low bins using the original spectrum and its own gains.
    if (bin < p.df) {
        v = {0.0f, 0.0f};
        for (int j = 0; j < p.order; ++j) {
            const int t = row + p.ahead - (p.order - 1) + j;
            if (t < 0 || t >= p.frames) continue;
            const int k = (row * p.df + bin) * p.order + j;
            if (k % 2 == 0 && j + 1 < p.order && t + 1 < p.frames) {
                const float4 a = *reinterpret_cast<DF_READ float4*>(coefs + k);
                const float4 b = *reinterpret_cast<DF_READ float4*>(path + k);
                const Complex first = cmul(spec[t * bins + bin], {a.x + b.x, a.y + b.y});
                const Complex second = cmul(spec[(t + 1) * bins + bin], {a.z + b.z, a.w + b.w});
                v.re += first.re;
                v.im += first.im;
                v.re += second.re;
                v.im += second.im;
                ++j;
            } else {
                const Complex w{coefs[k].re + path[k].re, coefs[k].im + path[k].im};
                const Complex product = cmul(spec[t * bins + bin], w);
                v.re += product.re;
                v.im += product.im;
            }
        }
    }
    if (p.beta > 0.0f) {
        const float input = sqrt(fma(spec[i].re, spec[i].re, spec[i].im * spec[i].im));
        const float output = sqrt(fma(v.re, v.re, v.im * v.im));
        const float ratio = fmin(1.0f, fmax(1e-12f, output / (input + 1e-12f)));
        const float s = fmax(1e-12f, sin(1.5707963267948966f * ratio));
        const float pf = (1.0f + p.beta) / (1.0f + p.beta / (s * s));
        v.re *= pf;
        v.im *= pf;
    }
    out[i] = v;
}

// SIMD matrices provide the FP16-input, FP32-accumulator Metal 3 path.
kernel void df3_gemm(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device void* out [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    constant Params& p [[buffer(6)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_lane [[thread_index_in_threadgroup]],
    uint raw_sg [[simdgroup_index_in_threadgroup]])
{
    const int tiles_n = (p.n + 15) / 16;
    const int row = int(raw_group) / tiles_n * 16;
    const int col = int(raw_group) % tiles_n * 16;
    const int lane = int(raw_lane);
    const int sg = int(raw_sg);
    const int mi = sg / 2 * 8, ni = sg % 2 * 8;
    threadgroup half as[256], bs[256];
    threadgroup float result[256];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int base = 0; base < p.k; base += 16) {
        for (int i = lane; i < 256; i += 128) {
            const int r = i / 16, k = base + i % 16;
            as[i] = row + r < p.rows && k < p.k ? x[(row + r) * p.k + k] : half(0);
            bs[i] = col + r < p.n && k < p.k ? w[(col + r) * p.k + k] : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < 16; k += 8) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, as + mi * 16 + k, 16);
            simdgroup_load(b, bs + ni * 16 + k, 16, 0, true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, result + sg * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = lane % 32; i < 64; i += 32) {
        const int r = row + mi + i / 8;
        const int c = col + ni + i % 8;
        if (r < p.rows && c < p.n) {
            const float value = activate(result[sg * 64 + i] + ((p.flags & HasBias) ? bias[c] : 0.0f), p);
            if (p.flags & HalfOutput) reinterpret_cast<device half*>(out)[r * p.n + c] = half(value);
            else reinterpret_cast<device float*>(out)[r * p.n + c] = value;
        }
    }
}
