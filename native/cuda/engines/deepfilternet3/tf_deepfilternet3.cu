// SPDX-License-Identifier: MIT OR Apache-2.0
#include "tf_cuda_common.cuh"

#define DF_DEVICE __device__ __forceinline__
#define DF_READ const
#define DF_WRITE
#define DF_LOCAL
#define DF_SHARED __shared__
#define DF_SYNC() __syncthreads()
#define DF_HALF __half
#define DF_TO_HALF(x) __float2half_rn(x)
#define DF_FROM_HALF(x) __half2float(x)


struct Params {
    int frames, samples, fft, hop, erb, df, order, ahead;
    int base, count, rows, ci, co, fi, fo, kt, kf;
    int stride, flags, k, n, groups, act, aux;
    int radices[12];
    float alpha, low, high, beta;
};

enum Flag { Transpose = 1, Residual = 2, Intermediate = 4, Concat = 8, HasBias = 16, VectorConv = 32 };
enum Activation { None, Relu, Sigmoid, Tanh, Lsnr };

struct alignas(8) Complex { float re, im; };

DF_DEVICE float4 load_half4(const __half* p) {
    const auto* pair = reinterpret_cast<const __half2*>(p);
    const float2 a = __half22float2(pair[0]), b = __half22float2(pair[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

DF_DEVICE void store_half4(__half* p, float4 v) {
    auto* pair = reinterpret_cast<__half2*>(p);
    pair[0] = __floats2half2_rn(v.x, v.y);
    pair[1] = __floats2half2_rn(v.z, v.w);
}

DF_DEVICE Complex cmul(Complex a, Complex b) {
    return {fmaf(a.re, b.re, -a.im * b.im), fmaf(a.re, b.im, a.im * b.re)};
}

DF_DEVICE float logistic(float x) { return 1.0f / (1.0f + expf(-x)); }

DF_DEVICE float activate(float x, Params p) {
    switch (p.act) {
        case Relu: return fmaxf(x, 0.0f);
        case Sigmoid: return logistic(x);
        case Tanh: return tanhf(x);
        case Lsnr: return fmaf(logistic(x), p.high - p.low, p.low);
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

extern "C" __global__ void df3_stft(
    DF_READ float* pcm,
    DF_READ float* tables,
    DF_WRITE Complex* spec,
    const void*,
    const void*,
    const void*,
    Params p)
{
    const int group = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int lanes = int(blockDim.x);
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
                make_float4(a0.re * scale, i == 0 ? 0.0f : a0.im * scale,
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

extern "C" __global__ void df3_istft(
    DF_READ Complex* spec,
    DF_READ float* tables,
    DF_WRITE float* time,
    const void*,
    const void*,
    const void*,
    Params p)
{
    const int group = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int lanes = int(blockDim.x);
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
                make_float4(result[i].re * w.x, result[i + 1].re * w.y,
                     result[i + 2].re * w.z, result[i + 3].re * w.w);
        }
        return;
    }
    for (int i = lane; i < p.fft; i += lanes) time[frame * p.fft + i] = result[i].re * tables[i];
}

extern "C" __global__ void df3_overlap_add(
    DF_READ float* time,
    DF_WRITE float* pcm,
    const void*,
    const void*,
    const void*,
    const void*,
    Params p)
{
    const int item = int(blockIdx.x * blockDim.x + threadIdx.x);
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

extern "C" __global__ void df3_feature_magnitudes(
    DF_READ Complex* spec,
    DF_READ float* tables,
    DF_WRITE float* magnitudes,
    const void*,
    const void*,
    const void*,
    Params p)
{
    const int item = int(blockIdx.x * blockDim.x + threadIdx.x);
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
        power += fmaf(v.re, v.re, v.im * v.im);
    }
    for (; k + 1 < last; k += 2) {
        const float4 v = *reinterpret_cast<DF_READ float4*>(spec + frame * bins + k);
        power += fmaf(v.x, v.x, v.y * v.y);
        power += fmaf(v.z, v.z, v.w * v.w);
    }
    if (k < last) {
        const Complex v = spec[frame * bins + k];
        power += fmaf(v.re, v.re, v.im * v.im);
    }
    const float db = 10.0f * log10f(power / (last - first) + 1e-10f);
        magnitudes[index] = db;
    } else {
        const Complex v = spec[frame * bins + feature - p.erb];
        magnitudes[index] = sqrtf(fmaf(v.re, v.re, v.im * v.im));
    }
}

extern "C" __global__ void df3_features(
    DF_READ Complex* spec,
    DF_READ float* magnitudes,
    DF_WRITE float* erb,
    DF_WRITE Complex* df,
    DF_WRITE float* state,
    const void*,
    Params p)
{
    const int item = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (item >= p.count) return;
    const int bins = p.fft / 2 + 1;
    const int width = p.erb + p.df;
    const int end = p.base + p.rows;
    const float update = 1.0f - p.alpha;
    if (item < p.erb) {
        float mean = p.base ? state[item] : -60.0f - 30.0f * item / (p.erb - 1);
        for (int frame = p.base; frame < end; ++frame) {
            const float db = magnitudes[frame * width + item];
            mean = fmaf(db, update, mean * p.alpha);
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
            mean = fmaf(magnitudes[frame * width + item], update, mean * p.alpha);
            const float denom = sqrtf(fmaxf(mean, 1e-30f));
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

extern "C" __global__ void df3_gather_conv(
    DF_READ float* input,
    DF_READ float* residual,
    DF_WRITE DF_HALF* out,
    const void*,
    const void*,
    const void*,
    Params p)
{
    const int item = int(blockIdx.x * blockDim.x + threadIdx.x);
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

extern "C" __global__ void df3_spatial_conv(
    DF_READ float* input,
    DF_READ float* residual,
    DF_READ DF_HALF* w,
    DF_READ float* bias,
    DF_WRITE unsigned char* out,
    const void*,
    Params p)
{
    const int item = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (item >= p.count) return;
    const bool intermediate = (p.flags & Intermediate) != 0;
    const int width = intermediate ? p.k : p.co;
    if (p.flags & VectorConv) {
        const int row = p.aux + (item * 4) / width;
        const int oc = (item * 4) % width;
        float4 sum = make_float4(0, 0, 0, 0);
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
                                value.x += skip.x; value.y += skip.y;
                                value.z += skip.z; value.w += skip.w;
                            }
                        } else {
                            float v = input[position + k];
                            if (p.flags & Residual) v += residual[position + k];
                            value = make_float4(v, v, v, v);
                        }
                        const float4 coeff = load_half4(w + tap + k * p.co);
                        sum.x = fmaf(value.x, coeff.x, sum.x);
                        sum.y = fmaf(value.y, coeff.y, sum.y);
                        sum.z = fmaf(value.z, coeff.z, sum.z);
                        sum.w = fmaf(value.w, coeff.w, sum.w);
                    }
                }
            }
        }
        if (intermediate) {
            store_half4(reinterpret_cast<DF_WRITE DF_HALF*>(out) + item * 4, sum);
        } else {
            const float4 b = *reinterpret_cast<DF_READ float4*>(bias + oc);
            *reinterpret_cast<DF_WRITE float4*>(out + (row * p.co + oc) * sizeof(float)) =
                make_float4(activate(sum.x + b.x, p), activate(sum.y + b.y, p),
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
                    sum = fmaf(v, DF_FROM_HALF(w[tap + k * p.co]), sum);
                }
            }
        }
    }
    if (intermediate) reinterpret_cast<DF_WRITE DF_HALF*>(out)[item] = DF_TO_HALF(sum);
    else reinterpret_cast<DF_WRITE float*>(out)[row * p.co + oc] = activate(sum + bias[oc], p);
}

extern "C" __global__ void df3_finish_conv(
    DF_READ float* sum,
    DF_READ float* bias,
    DF_WRITE float* out,
    const void*,
    const void*,
    const void*,
    Params p)
{
    const int item = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (item >= p.count) return;
    const int row = item / p.co;
    const int c = item % p.co;
    out[(p.aux + row) * p.co + c] = activate(sum[row * p.n + c] + bias[c], p);
}

extern "C" __global__ void df3_combine(
    DF_READ float* x,
    DF_READ float* y,
    DF_WRITE float* out,
    const void*,
    const void*,
    const void*,
    Params p)
{
    const int item = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (item >= p.count) return;
    const int index = p.base + item;
    if (p.flags & Concat) {
        const int c = index % p.co, first = (index / p.co) * p.ci;
        out[index] = c < p.ci ? x[first + c] : y[first + c - p.ci];
    } else {
        out[index] = x[index] + y[index];
    }
}

extern "C" __global__ void df3_pack_linear(
    DF_READ float* x,
    DF_WRITE DF_HALF* out,
    const void*,
    const void*,
    const void*,
    const void*,
    Params p)
{
    const int item = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (item >= p.count) return;
    const int k = item % p.k;
    const int row = p.aux + item / p.k;
    out[item] = DF_TO_HALF(k < p.ci ? x[row * p.ci + k] : 0.0f);
}

extern "C" __global__ void df3_group_linear(
    DF_READ float* x,
    DF_READ DF_HALF* w,
    DF_READ float* bias,
    DF_WRITE float* out,
    const void*,
    const void*,
    Params p)
{
    const int item = int(blockIdx.x * blockDim.x + threadIdx.x);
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
            sum = fmaf(v.x, coeff.x, sum);
            sum = fmaf(v.y, coeff.y, sum);
            sum = fmaf(v.z, coeff.z, sum);
            sum = fmaf(v.w, coeff.w, sum);
        }
    } else {
        for (int k = 0; k < p.k; ++k) sum = fmaf(x[xi + k], DF_FROM_HALF(w[wi + k]), sum);
    }
    if (p.flags & HasBias) sum += bias[c];
    out[i] = activate(sum, p);
}

extern "C" __global__ void df3_finish_linear(
    DF_READ float* x,
    DF_READ float* bias,
    DF_WRITE float* out,
    const void*,
    const void*,
    const void*,
    Params p)
{
    const int item = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (item >= p.count) return;
    const int row = item / p.co, c = item % p.co;
    float v = x[row * p.n + c];
    if (p.flags & HasBias) v += bias[c];
    out[(p.aux + row) * p.co + c] = activate(v, p);
}

// Four partitions of the recurrent dot product share the prior state.
// Each lane in the first partition combines the projections for its columns.
extern "C" __global__ void df3_gru(
    DF_READ float* gates,
    DF_READ DF_HALF* w,
    DF_READ float* bias,
    DF_WRITE float* out,
    const void*,
    const void*,
    Params p)
{
    const int lane = int(threadIdx.x);
    const int lanes = int(blockDim.x);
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
        float4 local[2];
        for (int j = column; j < h; j += columns) {
            float4 sum = make_float4(0, 0, 0, 0);
            for (int k = part; k < h; k += 4) {
                const float prev = states[current][k];
                const float4 coeff = load_half4(w + (k * h + j) * 4);
                sum.x = fmaf(prev, coeff.x, sum.x);
                sum.y = fmaf(prev, coeff.y, sum.y);
                sum.z = fmaf(prev, coeff.z, sum.z);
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
                const float n = tanhf(gates[i + 2 * h] + bias[2 * h + j] + r * nh);
                const float result = fmaf(z, states[current][j] - n, n);
                states[1 - current][j] = result;
                out[t * h + j] = result;
            }
        }
        DF_SYNC();
        current = 1 - current;
    }
}

// The released 256-wide recurrence is dense. Shard its output columns across
// resident blocks so each lane holds its recurrent coefficients in registers.
constexpr int gru_width = 256, gru_columns = 16, gru_parts = 16;

struct GruShare {
    float state[gru_width];
    float partial[gru_parts / 2][3][gru_columns];
};

// The products of the state with the weights of 16 columns. Lanes 0 to 15 get the sums.
DF_DEVICE float3 gru_products(GruShare& share, const float3 (&weight)[gru_width / gru_parts], int part, int column) {
    __syncthreads();
    float r = 0.0f, z = 0.0f, n = 0.0f;
    #pragma unroll
    for (int i = 0; i < gru_width / gru_parts; ++i) {
        const float s = share.state[i * gru_parts + part];
        r = fmaf(s, weight[i].x, r);
        z = fmaf(s, weight[i].y, z);
        n = fmaf(s, weight[i].z, n);
    }
    r += __shfl_xor_sync(0xffffffff, r, gru_columns);
    z += __shfl_xor_sync(0xffffffff, z, gru_columns);
    n += __shfl_xor_sync(0xffffffff, n, gru_columns);
    if (part % 2 == 0) {
        share.partial[part / 2][0][column] = r;
        share.partial[part / 2][1][column] = z;
        share.partial[part / 2][2][column] = n;
    }
    __syncthreads();
    if (part == 0) {
        #pragma unroll
        for (int i = 1; i < gru_parts / 2; ++i) {
            r += share.partial[i][0][column];
            z += share.partial[i][1][column];
            n += share.partial[i][2][column];
        }
    }
    return make_float3(r, z, n);
}

struct GruBias {
    float3 input, state;

    DF_DEVICE GruBias(const float* bias, int j)
        : input(make_float3(bias[j], bias[gru_width + j], bias[2 * gru_width + j])),
          state(make_float3(bias[3 * gru_width + j], bias[4 * gru_width + j], bias[5 * gru_width + j])) {}

    DF_DEVICE float next(float previous, float3 gates, float3 sums) const {
        const float r = logistic(gates.x + input.x + (sums.x + state.x));
        const float z = logistic(gates.y + input.y + (sums.y + state.y));
        const float n = tanhf(gates.z + input.z + r * (sums.z + state.z));
        return fmaf(z, previous - n, n);
    }
};

DF_DEVICE float3 recurrent_weight(const __half* w, int k, int j) {
    const float4 v = load_half4(w + (k * gru_width + j) * 4);
    return make_float3(v.x, v.y, v.z);
}

extern "C" __global__ __launch_bounds__(256) void df3_gru_persistent(
    DF_READ float* gates,
    DF_READ DF_HALF* w,
    DF_READ float* bias,
    DF_WRITE float* out,
    unsigned* arrived,
    const void*,
    Params p)
{
    constexpr int h = gru_width;
    const int lane = threadIdx.x, part = lane / gru_columns, column = lane % gru_columns;
    const int j = blockIdx.x * gru_columns + column;
    const GruBias b(bias, j);
    float3 weight[h / gru_parts];
    #pragma unroll
    for (int i = 0; i < h / gru_parts; ++i) weight[i] = recurrent_weight(w, i * gru_parts + part, j);

    __shared__ GruShare share;
    float previous = p.base && part == 0 ? out[(p.base - 1) * h + j] : 0.0f;
    for (int t = p.base; t < p.base + p.count; ++t) {
        share.state[lane] = t ? out[(t - 1) * h + lane] : 0.0f;
        const float3 sums = gru_products(share, weight, part, column);
        if (part == 0) {
            const float* g = gates + t * 3 * h + j;
            previous = b.next(previous, make_float3(g[0], g[h], g[2 * h]), sums);
            out[t * h + j] = previous;
        }
        tf_grid_sync(arrived, t + 1 - p.base, p.count);
    }
}

// Values that announce themselves: their buffer starts as all ones, a NaN that `publish` never stores.
constexpr unsigned not_yet = 0xffffffffu;

DF_DEVICE float await(const float* p) {
    const auto* bits = reinterpret_cast<const volatile unsigned*>(p);
    unsigned v;
    while ((v = *bits) == not_yet) {}
    return __uint_as_float(v);
}

DF_DEVICE void publish(float* p, float v) {
    const unsigned bits = __float_as_uint(v);
    *reinterpret_cast<volatile unsigned*>(p) = bits == not_yet ? 0x7fffffffu : bits;
}

struct GruUnit {
    const float* input;   // gates of a recurrence, states for a projection
    const __half* w;
    const float* bias;
    float* out;
};
struct GruChains { GruUnit units[6]; };

// Two chains of recurrence, projection and recurrence, 16 blocks per unit. No block waits for a whole step of
// the others, only for the values that it reads. So all blocks must be resident: cuLaunchCooperativeKernel.
extern "C" __global__ __launch_bounds__(256) void df3_gru_chain(GruChains chains, Params p) {
    constexpr int h = gru_width;
    enum Role { First, Projection, Second };
    const int blocks = h / gru_columns, role = blockIdx.x / blocks % 3;
    const GruUnit u = chains.units[blockIdx.x / blocks];
    const int lane = threadIdx.x, part = lane / gru_columns, column = lane % gru_columns;
    const int j = blockIdx.x % blocks * gru_columns + column;
    float3 weight[h / gru_parts];
    #pragma unroll
    for (int i = 0; i < h / gru_parts; ++i) {
        const int k = i * gru_parts + part;
        weight[i] = role != Projection ? recurrent_weight(u.w, k, j)
            : make_float3(__half2float(u.w[j * h + k]), __half2float(u.w[(h + j) * h + k]),
                          __half2float(u.w[(2 * h + j) * h + k]));
    }

    __shared__ GruShare share;
    if (role == Projection) {
        for (int t = p.base; t < p.base + p.count; ++t) {
            share.state[lane] = await(u.input + t * h + lane);
            const float3 sums = gru_products(share, weight, part, column);
            if (part == 0) {
                float* g = u.out + t * 3 * h + j;
                publish(g, sums.x);
                publish(g + h, sums.y);
                publish(g + 2 * h, sums.z);
            }
        }
        return;
    }
    const GruBias b(u.bias, j);
    float previous = p.base && part == 0 ? u.out[(p.base - 1) * h + j] : 0.0f;
    for (int t = p.base; t < p.base + p.count; ++t) {
        share.state[lane] = t ? await(u.out + (t - 1) * h + lane) : 0.0f;
        const float3 sums = gru_products(share, weight, part, column);
        if (part == 0) {
            const float* g = u.input + t * 3 * h + j;
            const float3 gates = role == First ? make_float3(g[0], g[h], g[2 * h])
                : make_float3(await(g), await(g + h), await(g + 2 * h));
            previous = b.next(previous, gates, sums);
            publish(u.out + t * h + j, previous);
        }
    }
}

extern "C" __global__ void df3_filter(
    DF_READ Complex* spec,
    DF_READ float* mask,
    DF_READ Complex* coefs,
    DF_READ Complex* path,
    DF_READ float* tables,
    DF_WRITE Complex* out,
    Params p)
{
    const int item = int(blockIdx.x * blockDim.x + threadIdx.x);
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
        const float input = sqrtf(fmaf(spec[i].re, spec[i].re, spec[i].im * spec[i].im));
        const float output = sqrtf(fmaf(v.re, v.re, v.im * v.im));
        const float ratio = fminf(1.0f, fmaxf(1e-12f, output / (input + 1e-12f)));
        const float s = fmaxf(1e-12f, sinf(1.5707963267948966f * ratio));
        const float pf = (1.0f + p.beta) / (1.0f + p.beta / (s * s));
        v.re *= pf;
        v.im *= pf;
    }
    out[i] = v;
}

// Fallback for devices or shapes without a cuBLASLt FP16-to-FP32 plan.
extern "C" __global__ void df3_gemm(
    const __half* x, const __half* w, float* out, const float* bias, const void*, const void*, Params p)
{
    const int tiles_n = (p.n + 15) / 16;
    const int row = int(blockIdx.x) / tiles_n * 16;
    const int col = int(blockIdx.x) % tiles_n * 16;
    const int lane = int(threadIdx.x), r = lane / 16, c = lane % 16;
    __shared__ float as[16][16], bs[16][16];
    float first = 0.0f, second = 0.0f;
    for (int base = 0; base < p.k; base += 16) {
        for (int i = lane; i < 256; i += 128) {
            const int j = i / 16, k = base + i % 16;
            as[j][i % 16] = row + j < p.rows && k < p.k ? __half2float(x[(row + j) * p.k + k]) : 0.0f;
            bs[j][i % 16] = col + j < p.n && k < p.k ? __half2float(w[(col + j) * p.k + k]) : 0.0f;
        }
        __syncthreads();
        for (int k = 0; k < 16; ++k) {
            first = fmaf(as[r][k], bs[c][k], first);
            second = fmaf(as[r + 8][k], bs[c][k], second);
        }
        __syncthreads();
    }
    if (row + r < p.rows && col + c < p.n) out[(row + r) * p.n + col + c] =
        activate(first + ((p.flags & HasBias) ? bias[col + c] : 0.0f), p);
    if (row + r + 8 < p.rows && col + c < p.n) out[(row + r + 8) * p.n + col + c] =
        activate(second + ((p.flags & HasBias) ? bias[col + c] : 0.0f), p);
}
