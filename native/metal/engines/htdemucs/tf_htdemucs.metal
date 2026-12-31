// SPDX-License-Identifier: MIT
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Params {
    int m, n, k, f, t, c, of, ot, sf, st, kf, kt, pf, pt, dilation, mode, fp32, base;
};

inline float gelu(float x) {
    float z = x * 0.7071067811865475f;
    float a = abs(z);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float erf = 1.0f - (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                         - 0.284496736f) * t + 0.254829592f) * t) * exp(-a * a);
    return 0.5f * x * (1.0f + (z < 0.0f ? -erf : erf));
}

inline float glu(float a, float b) { return a / (1.0f + exp(-b)); }

inline float sample(const device half* half_src, int i, int fp32) {
    return fp32 ? ((const device float*)half_src)[i] : float(half_src[i]);
}

inline void store(device half* half_dst, int i, float x, int fp32) {
    if (fp32) ((device float*)half_dst)[i] = x;
    else half_dst[i] = half(x);
}

inline float4 half4_load(device const half* x) {
    return float4(*reinterpret_cast<device const half4*>(x));
}

inline void half4_store(device half* x, float4 f) {
    *reinterpret_cast<device half4*>(x) = half4(f);
}

// i counts elements and is a multiple of four.
inline float4 sample4(device const half* half_src, int i, int fp32) {
    return fp32 ? reinterpret_cast<device const float4*>(half_src)[i / 4] : half4_load(half_src + i);
}

// Each row holds one time/frequency token with its channels contiguous.
kernel void ht_tables(
    device float* table [[buffer(0)]],
    constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    int i = (group + p.base) * 128 + lane;
    if (i >= p.m) return;
    float angle = 6.283185307179586f * float(i) / float(p.m);
    table[3 * i] = cos(angle);
    table[3 * i + 1] = sin(angle);
    table[3 * i + 2] = 0.5f - 0.5f * table[3 * i];
}

inline void fft(threadgroup float2* data, const device float* table, int n, int lane, bool inverse) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int step = 1; step < n; step *= 2) {
        for (int pair = lane; pair < n / 2; pair += 256) {
            int phase = pair % step;
            int left = (pair / step) * (2 * step) + phase;
            int w = 3 * phase * (n / (2 * step));
            float c = table[w], s = inverse ? table[w + 1] : -table[w + 1];
            float2 a = data[left], b = data[left + step];
            float2 z = float2(b.x * c - b.y * s, b.x * s + b.y * c);
            data[left] = float2(a.x + z.x, a.y + z.y);
            data[left + step] = float2(a.x - z.x, a.y - z.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ht_stft(
    const device float* audio [[buffer(0)]],
    const device float* table [[buffer(1)]],
    device float* spectrum [[buffer(2)]],
    constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float2 data[4096];
    int frame = (group + p.base) % p.t, channel = (group + p.base) / p.t;
    int pad = 3 * (p.n / 2), right = pad + p.t * p.n - p.k;
    int extra = max(0, right - p.k + 1);
    // For very short clips, extend with zeros before reflecting.
    int extended = p.k + extra;
    int start = frame * p.n - pad;
    int shift = 32 - ((31 - clz(uint(p.m))));
    if (start >= 0 && start <= p.k - p.m && (channel * p.k + start) % 4 == 0) {
        for (int i = lane * 4; i < p.m; i += 256 * 4) {
            const float4 x = *reinterpret_cast<device const float4*>(audio + channel * p.k + start + i);
            for (int j = 0; j < 4; ++j)
                data[reverse_bits(uint(i + j)) >> shift] =
                    float2(x[j] * table[3 * (i + j) + 2], 0);
        }
    } else {
        for (int i = lane; i < p.m; i += 256) {
            int loc = start + i;
            loc = loc < 0 ? -loc : (loc >= extended ? 2 * extended - 2 - loc : loc);
            float x = loc >= 0 && loc < p.k ? audio[channel * p.k + loc] : 0.0f;
            data[reverse_bits(uint(i)) >> shift] = float2(x * table[3 * i + 2], 0);
        }
    }
    fft(data, table, p.m, lane, false);
    float scale = rsqrt(float(p.m));
    for (int i = lane; i < p.m / 2; i += 256) {
        int offset = (frame * (p.m / 2) + i) * 4 + 2 * channel;
        *reinterpret_cast<device float2*>(spectrum + offset) =
            float2(data[i].x * scale, data[i].y * scale);
    }
}

struct Moments { float mean, m2, count; };

inline Moments merge(Moments a, Moments b) {
    if (b.count == 0) return a;
    float count = a.count + b.count;
    float delta = b.mean - a.mean;
    float w = b.count / count;
    return {a.mean + delta * w, a.m2 + b.m2 + delta * delta * a.count * w, count};
}

inline Moments reduce_moments(Moments value, threadgroup Moments* scratch, int lane) {
    scratch[lane] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 32) {
        // Preserve the workgroup reduction tree, then exchange the final
        // five levels in registers within the first warp or SIMD group.
        const Moments a = merge(merge(scratch[lane], scratch[lane + 128]),
                                merge(scratch[lane + 64], scratch[lane + 192]));
        const Moments b = merge(merge(scratch[lane + 32], scratch[lane + 160]),
                                merge(scratch[lane + 96], scratch[lane + 224]));
        value = merge(a, b);
        for (int stride = 16; stride; stride /= 2) {
            const Moments other{simd_shuffle_down(value.mean, stride),
                                simd_shuffle_down(value.m2, stride),
                                simd_shuffle_down(value.count, stride)};
            if (lane < stride) value = merge(value, other);
        }
        if (lane == 0) scratch[0] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}

kernel void ht_stats(
    const device float* input [[buffer(0)]],
    device Moments* partial [[buffer(1)]],
    constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    threadgroup Moments scratch[256];
    int block = group + p.base;
    int end = min((block + 1) * 4096, p.m);
    Moments value{0, 0, 0};
    for (int i = block * 4096 + lane; i < end; i += 256)
        value = merge(value, {input[i], 0, 1});
    value = reduce_moments(value, scratch, lane);
    if (lane == 0) partial[block] = value;
}

kernel void ht_stats_end(
    const device Moments* partial [[buffer(0)]],
    device float* result [[buffer(1)]],
    constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    threadgroup Moments scratch[256];
    Moments value{0, 0, 0};
    for (int i = lane; i < p.n; i += 256) value = merge(value, partial[i]);
    value = reduce_moments(value, scratch, lane);
    if (lane == 0) {
        result[0] = value.mean;
        result[1] = sqrt(max(0.0f, value.m2 / max(1.0f, value.count - 1.0f)));
    }
}

kernel void ht_standardize(
    const device float* x [[buffer(0)]],
    const device float* stats [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    int i = (group + p.base) * 128 + lane;
    if (i >= p.m) return;
    int source = p.mode ? (i % p.c) * p.t + i / p.c : i;
    store(y, i, (x[source] - stats[0]) / (stats[1] + 1e-5f), p.fp32);
}

template<int KF, int KT>
inline void unfold_four(const device half* input, device half* output, constant Params& p, int i) {
    constexpr int taps = KF * KT;
    const int channel_vectors = p.c / 4;
    if (i >= p.of * p.ot * channel_vectors) return;
    const int row = i / channel_vectors, c = i % channel_vectors;
    const int first_f = (row % p.of) * p.sf - p.pf;
    const int first_t = (row / p.of) * p.st - p.pt;
    half4 values[taps];
    #pragma clang loop unroll(full)
    for (int k = 0; k < taps; ++k) {
        const int f = first_f + k / KT, t = first_t + k % KT * p.dilation;
        values[k] = f >= 0 && f < p.f && t >= 0 && t < p.t
            ? half4(sample4(input, ((t * p.f + f) * channel_vectors + c) * 4, p.fp32))
            : half4(0);
    }

    device half4* dest = reinterpret_cast<device half4*>(output) + (row * channel_vectors + c) * taps;
    #pragma clang loop unroll(full)
    for (int k = 0; k < taps; ++k) {
        half4 v;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const int item = 4 * k + j;
            v[j] = values[item % taps][item / taps];
        }
        dest[k] = v;
    }
}

kernel void ht_unfold(
    const device half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    int i = (group + p.base) * 128 + lane;
    if (p.mode == 2) {
        if (p.kf == 3) unfold_four<3, 3>(input, output, p, i);
        else if (p.kf == 8) unfold_four<8, 1>(input, output, p, i);
        else unfold_four<1, 8>(input, output, p, i);
        return;
    }
    int patch = p.c * p.kf * p.kt;
    if (p.mode) {
        if (i >= p.of * p.ot * (p.c / 4)) return;
        const int row = i / (p.c / 4), c = i % (p.c / 4) * 4;
        const int f = row % p.of, t = row / p.of - p.pt;
        half4 taps[3];
        for (int k = 0; k < 3; ++k) {
            const int at = t + k * p.dilation;
            taps[k] = at >= 0 && at < p.t
                ? *reinterpret_cast<device const half4*>(input + (at * p.f + f) * p.c + c) : half4(0);
        }
        device half4* dst = reinterpret_cast<device half4*>(output + row * patch + c * 3);
        dst[0] = half4(taps[0].x, taps[1].x, taps[2].x, taps[0].y);
        dst[1] = half4(taps[1].y, taps[2].y, taps[0].z, taps[1].z);
        dst[2] = half4(taps[2].z, taps[0].w, taps[1].w, taps[2].w);
        return;
    }
    if (i >= p.of * p.ot * patch) return;
    int col = i % patch;
    int c = col / (p.kf * p.kt), kf = (col / p.kt) % p.kf, kt = col % p.kt;
    int pos = i / patch;
    int f = (pos % p.of) * p.sf + kf - p.pf;
    int t = (pos / p.of) * p.st + kt * p.dilation - p.pt;
    output[i] = f >= 0 && f < p.f && t >= 0 && t < p.t
        ? half(sample(input, (t * p.f + f) * p.c + c, p.fp32)) : half(0);
}

constant int norm_chunk = 2048;

// Keep the low-width DConv projection's three-tap patch in threadgroup
// memory. Four SIMD groups share this tile and the padded weight rows.
template<int C>
struct DConvTile {
    enum { hidden = C / 8, columns = (hidden + 7) / 8 * 8 };
    alignas(8) half patch[32][3 * C];
    alignas(8) half weights[columns][3 * C];
    float result[32][columns];
};

template<int C>
inline void dconv_input(device const half* x, device const half* w, device const float* b,
                        device half* y, constant Params& p, uint group, uint lane,
                        threadgroup DConvTile<C>& tile) {
    constexpr int hidden = DConvTile<C>::hidden, columns = DConvTile<C>::columns, width = 3 * C;
    const int first = int(group + p.base) * 32;
    const int rows = p.f * p.t;
    for (int i = lane; i < 32 * C / 4; i += 128) {
        const int row = i / (C / 4), c = i % (C / 4);
        const int token = first + row;
        half4 part[3];
        #pragma clang loop unroll(full)
        for (int k = 0; k < 3; ++k) {
            const int source = token + (k - 1) * p.dilation * p.f;
            part[k] = token < rows && source >= 0 && source < rows
                ? reinterpret_cast<device const half4*>(x)[source * (C / 4) + c] : half4(0);
        }
        threadgroup half4* dest = reinterpret_cast<threadgroup half4*>(&tile.patch[row][12 * c]);
        dest[0] = half4(part[0].x, part[1].x, part[2].x, part[0].y);
        dest[1] = half4(part[1].y, part[2].y, part[0].z, part[1].z);
        dest[2] = half4(part[2].z, part[0].w, part[1].w, part[2].w);
    }
    for (int i = lane; i < columns * width / 4; i += 128) {
        reinterpret_cast<threadgroup half4*>(&tile.weights[0][0])[i] = i < hidden * width / 4
            ? reinterpret_cast<device const half4*>(w)[i] : half4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int local_row = int(lane / 32) * 8;
    simdgroup_float8x8 result[columns / 8];
    for (int n = 0; n < columns / 8; ++n) result[n] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (int k = 0; k < width; k += 8) {
        simdgroup_half8x8 lhs;
        simdgroup_load(lhs, &tile.patch[local_row][k], width);
        for (int n = 0; n < columns / 8; ++n) {
            simdgroup_half8x8 rhs;
            simdgroup_load(rhs, &tile.weights[n * 8][k], width, 0, true);
            simdgroup_multiply_accumulate(result[n], lhs, rhs, result[n]);
        }
    }
    for (int n = 0; n < columns / 8; ++n) simdgroup_store(result[n], &tile.result[local_row][n * 8], columns);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int simd_lane = int(lane % 32);
    for (int i = simd_lane; i < 8 * hidden; i += 32) {
        const int row = local_row + i / hidden, c = i % hidden;
        if (first + row < rows) {
            y[(first + row) * hidden + c] = half(tile.result[row][c] + b[c]);
        }
    }
}

#define HT_DCONV(C) \
kernel void ht_dconv_##C( \
    device const half* x [[buffer(0)]], device const half* w [[buffer(1)]], \
    device const float* b [[buffer(2)]], device half* y [[buffer(3)]], \
    constant Params& p [[buffer(7)]], uint group [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_threadgroup]]) { \
    threadgroup DConvTile<C> tile; \
    dconv_input(x, w, b, y, p, group, lane, tile); \
}

HT_DCONV(48)
HT_DCONV(96)
#undef HT_DCONV

struct NormSpan { int first, stride, rows, width, channel; };

inline NormSpan norm_span(constant Params& p, int block) {
    const int width = p.c / p.n, channel = block % p.n * width;
    if (p.k == 1) return {block / p.n * p.c, p.f * p.c, p.t, width, channel};
    if (p.k == 2) return {block * p.c, p.c, 1, width, channel};
    return {0, p.c, p.f * p.t, width, channel};
}

inline Moments norm_moments(const device half* x, NormSpan span, int fp32,
                                      int lane, int begin, int end) {
    Moments value{0, 0, 0};
    if (span.width % 4 == 0) {
        for (int i = begin + 4 * lane; i < end; i += 4 * 256) {
            const int at = span.first + i / span.width * span.stride + span.channel + i % span.width;
            const float4 v = sample4(x, at, fp32);
            const float mean = (v.x + v.y + v.z + v.w) * 0.25f;
            value = merge(value, {mean, dot(v - mean, v - mean), 4.0f});
        }
        return value;
    }
    for (int i = begin + lane; i < end; i += 256) {
        const int at = span.first + i / span.width * span.stride + span.channel + i % span.width;
        value = merge(value, {sample(x, at, fp32), 0, 1});
    }
    return value;
}

kernel void ht_norm_partials(
    const device half* x [[buffer(0)]],
    device Moments* partials [[buffer(1)]],
    constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    threadgroup Moments scratch[256];
    const int group_id = group + p.base;
    const auto span = norm_span(p, group_id / p.m);
    const int begin = group_id % p.m * norm_chunk;
    auto value = norm_moments(x, span, p.fp32, lane, begin,
                              min(begin + norm_chunk, span.rows * span.width));
    value = reduce_moments(value, scratch, lane);
    if (lane == 0) partials[group_id] = value;
}

kernel void ht_norm(
    const device half* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    const device float* b [[buffer(2)]],
    device half* y [[buffer(3)]],
    device half* residual [[buffer(4)]],
    const device float* scale [[buffer(5)]],
    const device Moments* partials [[buffer(6)]],
    constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    threadgroup Moments scratch[256];
    const int group_id = group + p.base;
    const int block = p.m ? group_id / p.of : group_id;
    const auto span = norm_span(p, block);
    const int c0 = span.channel, base = span.first, step = span.stride;
    Moments value{0, 0, 0};
    if (p.m) {
        for (int i = lane; i < p.m; i += 256)
            value = merge(value, partials[block * p.m + i]);
    } else {
        value = norm_moments(x, span, p.fp32, lane, 0, span.rows * span.width);
    }
    value = reduce_moments(value, scratch, lane);
    float inv = rsqrt(max(0.0f, value.m2 / value.count) + 1e-5f);
    const bool gated = p.mode == 2 || p.mode == 3;
    const bool save_residual = p.mode == 4;
    const int out_width = gated ? span.width / 2 : span.width;
    const int begin = p.m ? group_id % p.of * norm_chunk : 0;
    const int end = p.m ? min(begin + norm_chunk, span.rows * out_width) : span.rows * out_width;
    if (out_width % 4 == 0 && (!gated || step % 8 == 0)) {
        for (int i = begin + lane * 4; i < end; i += 256 * 4) {
            const int c = c0 + i % out_width;
            const int offset = base + (i / out_width) * step;
            const int at = offset + c;
            float4 a = sample4(x, at, p.fp32);
            if (save_residual)
                reinterpret_cast<device float4*>(residual)[at / 4] = a;
            const float4 aw = *reinterpret_cast<device const float4*>(w + c);
            const float4 ab = *reinterpret_cast<device const float4*>(b + c);
            a = float4((a.x - value.mean) * inv * aw.x + ab.x,
                     (a.y - value.mean) * inv * aw.y + ab.y,
                     (a.z - value.mean) * inv * aw.z + ab.z,
                     (a.w - value.mean) * inv * aw.w + ab.w);
            if (p.mode == 1) a = float4(gelu(a.x), gelu(a.y), gelu(a.z), gelu(a.w));
            if (gated) {
                const int gate = c + out_width;
                const int gate_at = offset + gate;
                float4 g = sample4(x, gate_at, p.fp32);
                const float4 gw = *reinterpret_cast<device const float4*>(w + gate);
                const float4 gb = *reinterpret_cast<device const float4*>(b + gate);
                g = float4((g.x - value.mean) * inv * gw.x + gb.x,
                         (g.y - value.mean) * inv * gw.y + gb.y,
                         (g.z - value.mean) * inv * gw.z + gb.z,
                         (g.w - value.mean) * inv * gw.w + gb.w);
                a = float4(glu(a.x, g.x), glu(a.y, g.y), glu(a.z, g.z), glu(a.w, g.w));
                const int dst = offset / 2 + c;
                if (p.mode == 3) {
                    // p.sf encodes NormOutput. The skip has the type of the output.
                    const float4 skip = sample4(residual, dst, p.sf);
                    const float4 s = *reinterpret_cast<device const float4*>(scale + c);
                    a = float4(skip.x + s.x * a.x, skip.y + s.y * a.y,
                             skip.z + s.z * a.z, skip.w + s.w * a.w);
                }
                if (p.sf) reinterpret_cast<device float4*>(y)[dst / 4] = a;
                else half4_store(y + dst, a);
            } else {
                half4_store(y + at, a);
            }
        }
        return;
    }
    for (int i = begin + lane; i < end; i += 256) {
        int c = c0 + i % out_width;
        int offset = base + (i / out_width) * step;
        const float input = sample(x, offset + c, p.fp32);
        if (save_residual) reinterpret_cast<device float*>(residual)[offset + c] = input;
        float z = (input - value.mean) * inv * w[c] + b[c];
        if (p.mode == 1) z = gelu(z);
        if (gated) {
            int gate = c + out_width;
            float v = (sample(x, offset + gate, p.fp32) - value.mean) * inv * w[gate] + b[gate];
            z = glu(z, v);
            if (p.mode == 3) z = float(residual[offset / 2 + c]) + scale[c] * z;
            y[offset / 2 + c] = half(z);
        } else {
            if (p.sf) reinterpret_cast<device float*>(y)[offset + c] = z;
            else y[offset + c] = half(z);
        }
    }
}

kernel void ht_norm_tokens(
    const device half* x [[buffer(0)]],
    const device float4* w [[buffer(1)]],
    const device float4* b [[buffer(2)]],
    device half4* y [[buffer(3)]],
    device float4* residual [[buffer(4)]],
    constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = (group + p.base) * 4 + simd;
    if (row >= uint(p.f * p.t)) return;
    const uint width = p.c / 4, base = row * width;
    Moments value{0, 0, 0};
    for (uint c = lane; c < width; c += 32) {
        const uint at = base + c;
        const float4 v = sample4(x, 4 * at, p.fp32);
        const float mean = (v.x + v.y + v.z + v.w) * 0.25f;
        value = merge(value, {mean, dot(v - mean, v - mean), 4.0f});
        if (p.mode == 4) residual[at] = v;
    }
    for (uint delta = 16; delta; delta /= 2) {
        const Moments other{simd_shuffle_down(value.mean, delta), simd_shuffle_down(value.m2, delta),
                            simd_shuffle_down(value.count, delta)};
        if (lane < delta) value = merge(value, other);
    }
    const float mean = simd_broadcast(value.mean, 0);
    const float inv = rsqrt(max(0.0f, simd_broadcast(value.m2, 0) / p.c) + 1e-5f);
    for (uint c = lane; c < width; c += 32) {
        const uint at = base + c;
        const float4 v = sample4(x, 4 * at, p.fp32);
        y[at] = half4((v - mean) * inv * w[c] + b[c]);
    }
}

kernel void ht_point(
    const device half* x [[buffer(0)]],
    const device half* extra [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    int i = (group + p.base) * 128 + lane;
    if (i >= p.f * p.t * p.c) return;
    int c = i % p.c, row = i / p.c;
    float z = sample(x, i, p.fp32);
    if (p.mode == 1) z += sample(extra, i, p.fp32);
    if (p.mode == 2) z = gelu(z);
    if (p.mode == 3) z = glu(float(x[2 * row * p.c + c]), float(x[(2 * row + 1) * p.c + c]));
    if (p.mode == 4) z += ((const device float*)extra)[(row % p.f) * p.c + c];
    if (p.mode == 5) {
        int axis = c < p.c / 2 ? row / p.f : row % p.f;
        float exponent = float((c % (p.c / 2)) / 2) / float(p.c / 4);
        float phase = float(axis) * exp(-9.210340371976184f * exponent);
        z += c % 2 ? cos(phase) : sin(phase);
    }
    if (p.mode == 6) {
        float exponent = float(c % (p.c / 2)) / float(p.c / 2 - 1);
        float phase = float(row) * exp(-9.210340371976184f * exponent);
        z += c < p.c / 2 ? cos(phase) : sin(phase);
    }
    store(y, i, z, p.fp32);
}

kernel void ht_transpose(
    const device half* x [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    int i = (group + p.base) * 128 + lane;
    if (i >= p.of * p.ot * p.c) return;
    int c = i % p.c, f = (i / p.c) % p.of, t = i / (p.c * p.of);
    int target = (p.mode ? f : t) + p.pf;
    int limit = p.mode ? p.f : p.t;
    float total = bias[c];
    for (int tap = target % p.n; tap < p.k; tap += p.n) {
        int at = (target - tap) / p.n;
        if (at >= 0 && at < limit) {
            int row = p.mode ? t * p.f + at : at * p.f + f;
            total += sample(x, (row * p.k + tap) * p.c + c, p.m);
        }
    }
    store(y, i, p.fp32 ? gelu(total) : total, p.m);
}

kernel void ht_crop(
    const device half* x [[buffer(0)]],
    device half* y [[buffer(1)]],
    constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    int i = (group + p.base) * 128 + lane;
    if (i >= p.of * p.ot * p.c) return;
    int c = i % p.c, f = (i / p.c) % p.of + p.pf, t = i / (p.c * p.of) + p.pt;
    float z = float(x[(t * p.f + f) * p.c + c]);
    store(y, i, p.mode ? gelu(z) : z, p.fp32);
}

// Each SIMD group computes eight queries against a 32-key tile using 8x8
// matrix operations. The running softmax and output stay local to the group.
template<int D>
struct AttentionTile {
    alignas(8) half q[8 * D], k[32 * D], v[32 * D], prob[8 * 32];
    float scores[8 * 32], values[8 * D];
};

template<int D>
inline void attention(
    device const half* q, device const half* kv, device half* out, constant Params& p,
    int block, int lane, threadgroup AttentionTile<D>& tile)
{
    int head = block % p.k, width = p.c / p.k;
    int first_query = (block / p.k) * 8;
    int qstride = p.mode ? p.c : 3 * p.c, stride = p.mode ? 2 * p.c : 3 * p.c;
    int kbase = head * width + (p.mode ? 0 : p.c);
    for (int i = lane; i < 8 * D; i += 32) {
        int row = first_query + i / D, c = i % D;
        tile.q[i] = row < p.m && c < width ? q[row * qstride + head * width + c] : half(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 queries[D / 8];
    for (int c = 0; c < D / 8; ++c) simdgroup_load(queries[c], tile.q + 8 * c, D);
    int qr = lane / 4, kc = lane % 4;
    float peak = -3.402823466e38f, den = 0;
    float running[D / 4] = {};
    float scale = rsqrt(float(width)) * 1.4426950408889634f;
    for (int start = 0; start < p.n; start += 32) {
        if (width % 4 == 0) {
            for (int i = lane * 4; i < 32 * D; i += 32 * 4) {
                int row = start + i / D, c = i % D;
                int at = row * stride + kbase + c;
                bool valid = row < p.n && c < width;
                *reinterpret_cast<threadgroup half4*>(tile.k + i) =
                    valid ? *reinterpret_cast<device const half4*>(kv + at) : half4(0);
                *reinterpret_cast<threadgroup half4*>(tile.v + i) =
                    valid ? *reinterpret_cast<device const half4*>(kv + at + p.c) : half4(0);
            }
        } else {
            for (int i = lane; i < 32 * D; i += 32) {
                int row = start + i / D, c = i % D;
                int at = row * stride + kbase + c;
                bool valid = row < p.n && c < width;
                tile.k[i] = valid ? kv[at] : half(0);
                tile.v[i] = valid ? kv[at + p.c] : half(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int key = 0; key < 32; key += 8) {
            auto acc = make_filled_simdgroup_matrix<float, 8, 8>(0);
            for (int c = 0; c < D / 8; ++c) {
                simdgroup_half8x8 keys;
                simdgroup_load(keys, tile.k + key * D + 8 * c, D, 0, true);
                simdgroup_multiply_accumulate(acc, queries[c], keys, acc);
            }
            simdgroup_store(acc, tile.scores + key, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tile_peak = peak;
        for (int key = kc; key < 32; key += 4) {
            float score = start + key < p.n ? tile.scores[qr * 32 + key] * scale : -3.402823466e38f;
            tile.scores[qr * 32 + key] = score;
            tile_peak = max(tile_peak, score);
        }
        tile_peak = max(tile_peak, simd_shuffle_xor(tile_peak, 1));
        tile_peak = max(tile_peak, simd_shuffle_xor(tile_peak, 2));
        float old = exp2(peak - tile_peak), sum = 0;
        for (int key = kc; key < 32; key += 4) {
            float prob = exp2(tile.scores[qr * 32 + key] - tile_peak);
            tile.prob[qr * 32 + key] = half(prob);
            sum += prob;
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        den = den * old + sum;
        peak = tile_peak;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int col = 0; col < D; col += 8) {
            auto acc = make_filled_simdgroup_matrix<float, 8, 8>(0);
            for (int key = 0; key < 32; key += 8) {
                simdgroup_half8x8 prob, value;
                simdgroup_load(prob, tile.prob + key, 32);
                simdgroup_load(value, tile.v + key * D + col, D);
                simdgroup_multiply_accumulate(acc, prob, value, acc);
            }
            simdgroup_store(acc, tile.values + col, D);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int col = 0; col < D / 4; ++col)
            running[col] = running[col] * old + tile.values[qr * D + kc + 4 * col];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    int row = first_query + qr;
    if (row < p.m) {
        for (int col = kc; col < width; col += 4)
            out[row * p.c + head * width + col] = half(running[col / 4] / den);
    }
}

#define HT_ATTENTION(D) \
kernel void ht_attention_ ## D( \
    device const half* q [[buffer(0)]], \
    device const half* kv [[buffer(1)]], \
    device half* out [[buffer(2)]], \
    constant Params& p [[buffer(7)]], \
    uint group [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_threadgroup]]) { \
    threadgroup AttentionTile<D> scratch; \
    attention<D>(q, kv, out, p, int(group) + p.base, lane, scratch); \
}

HT_ATTENTION(8)
HT_ATTENTION(16)
HT_ATTENTION(32)
HT_ATTENTION(64)
HT_ATTENTION(128)
#undef HT_ATTENTION

#if __METAL_VERSION__ >= 400
kernel void ht_attention_m4(
    device const half* q [[buffer(0)]], device const half* kv [[buffer(1)]],
    device half* out [[buffer(2)]], constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int block = int(group) + p.base;
    const int width = p.c / p.k;
    const int head = block % p.k * width;
    const int row = block / p.k * audio_flash::BM;
    const int query_stride = p.mode ? p.c : 3 * p.c;
    const int kv_stride = p.mode ? 2 * p.c : 3 * p.c;
    device const half* key = kv + head + (p.mode ? 0 : p.c);
    threadgroup audio_flash::Tile tile;
    audio_flash::run(q + row * query_stride + head, key, key + p.c,
                     out + row * p.c + head, p.m - row, p.n, query_stride,
                     kv_stride, p.c, rsqrt(float(width)), tid, lane, tile);
}
#endif

kernel void ht_istft(
    const device half* spectrum [[buffer(0)]],
    const device float* stats [[buffer(1)]],
    const device float* table [[buffer(2)]],
    device float* frames [[buffer(3)]],
    constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float2 data[4096];
    int frame = (group + p.base) % p.t, channel = (group + p.base) / p.t;
    int shift = 32 - (31 - clz(uint(p.m))), bins = p.m / 2;
    for (int i = lane; i < p.m; i += 256) {
        int b = i > bins ? p.m - i : i;
        float2 z = float2(0, 0);
        if (b != bins) {
            int at = ((frame * bins + b) * p.c + channel) * 2;
            const float2 v = p.fp32 ? reinterpret_cast<device const float2*>(spectrum)[at / 2]
                                     : float2(*reinterpret_cast<device const half2*>(spectrum + at));
            z.x = v.x * stats[1] + stats[0];
            if (b) z.y = (v.y * stats[1] + stats[0]) * (i > bins ? -1 : 1);
        }
        data[reverse_bits(uint(i)) >> shift] = z;
    }
    fft(data, table, p.m, lane, true);
    float scale = rsqrt(float(p.m));
    device float* dst = frames + (channel * p.t + frame) * p.m;
    for (int i = lane * 4; i < p.m; i += 256 * 4) {
        *reinterpret_cast<device float4*>(dst + i) =
            float4(scale * data[i].x * table[3 * i + 2],
                 scale * data[i + 1].x * table[3 * i + 5],
                 scale * data[i + 2].x * table[3 * i + 8],
                 scale * data[i + 3].x * table[3 * i + 11]);
    }
}

kernel void ht_overlap(
    const device float* frames [[buffer(0)]],
    const device half* waveform [[buffer(1)]],
    const device float* stats [[buffer(2)]],
    const device float* table [[buffer(3)]],
    device float* output [[buffer(4)]],
    constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    int i = (group + p.base) * 128 + lane;
    if (i >= p.k * p.c) return;
    int s = i % p.k, c = i / p.k;
    int pos = s + 3 * (p.n / 2), top = pos / p.n;
    float value = 0, envelope = 0;
    for (int j = top, tap = pos % p.n; tap < p.m; --j, tap += p.n) {
        if (j >= 0 && j < p.t) value += frames[(c * p.t + j) * p.m + tap];
        float w = table[3 * tap + 2];
        envelope += w * w;
    }
    output[i] = value / envelope + sample(waveform, s * p.c + c, p.fp32) * stats[1] + stats[0];
}

// Four SIMD groups own 16-by-32 tiles. Zero-fill the edges of every K strip.
kernel void ht_gemm(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device void* result [[buffer(3)]],
    constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    const int columns = (p.n + 63) / 64;
    const int row0 = (int(group) / columns) * 32;
    const int col0 = (int(group) % columns) * 64;
    const int row = int(simd / 2) * 16;
    const int col = int(simd % 2) * 32;
    threadgroup half input[32 * 16], weight[64 * 16];
    threadgroup float scratch[4 * 64];
    simdgroup_float8x8 accum[2][4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            accum[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);

    for (int pos = 0; pos < p.k; pos += 16) {
        for (uint i = tid; i < 32 * 16; i += 128) {
            int r = row0 + int(i / 16), k = pos + int(i % 16);
            input[i] = r < p.m && k < p.k ? x[r * p.k + k] : half(0);
        }
        for (uint i = tid; i < 64 * 16; i += 128) {
            int r = col0 + int(i / 16), k = pos + int(i % 16);
            weight[i] = r < p.n && k < p.k ? w[r * p.k + k] : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < 16; k += 8) {
            simdgroup_half8x8 a[2], btiles[4];
            for (int i = 0; i < 2; ++i) simdgroup_load(a[i], input + (row + i * 8) * 16 + k, 16);
            for (int j = 0; j < 4; ++j)
                simdgroup_load(btiles[j], weight + (col + j * 8) * 16 + k, 16, 0, true);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(accum[i][j], a[i], btiles[j], accum[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* tile = scratch + simd * 64;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(accum[i][j], tile, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint el = tid % 32; el < 64; el += 32) {
                int r = row0 + row + i * 8 + int(el / 8);
                int c = col0 + col + j * 8 + int(el % 8);
                if (r >= p.m || c >= p.n) continue;
                float z = tile[el] + (p.fp32 ? b[c] : 0.0f);
                if (p.mode == 2) ((device float*)result)[r * p.n + c] += z;
                else store((device half*)result, r * p.n + c, p.mode == 1 ? gelu(z) : z, p.mode == 4);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// For short frequency bands, the entire DConv output fits in one group.
// Keep the rounded projection tile local until its group norm is known.
template<int C>
struct DConvOutputTile {
    enum { hidden = C / 8, padded = (hidden + 7) / 8 * 8, rows = 48, cols = 2 * C };
    alignas(8) half features[rows][padded], weights[cols][padded], projected[rows][cols];
    alignas(16) float product[8][8][8];
    Moments moments[256];
};

template<int C>
inline void dconv_output(device const half* x, device const half* w, device const float* b,
                         device const float* affine, device const float* shift,
                         device const float* scale, device half* skip, constant Params& p,
                         int f, uint tid, threadgroup DConvOutputTile<C>& tile) {
    constexpr int hidden = DConvOutputTile<C>::hidden, padded = DConvOutputTile<C>::padded,
                  rows = DConvOutputTile<C>::rows, cols = DConvOutputTile<C>::cols;
    const int padded_rows = (p.t + 7) / 8 * 8;
    for (int i = int(tid); i < padded_rows * padded; i += 256) {
        const int row = i / padded, col = i % padded;
        tile.features[row][col] = row < p.t && col < hidden ? x[(row * p.f + f) * hidden + col] : half(0);
    }
    for (int i = int(tid); i < cols * padded; i += 256) {
        const int row = i / padded, col = i % padded;
        tile.weights[row][col] = col < hidden ? w[row * hidden + col] : half(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int warp = int(tid) / 32, lane = int(tid) % 32, row = warp * 8;
    const bool used = row < padded_rows && row < rows;
    simdgroup_half8x8 lhs[padded / 8];
    for (int k = 0; used && k < padded / 8; ++k)
        simdgroup_load(lhs[k], &tile.features[row][k * 8], padded);
    for (int col = 0; col < cols; col += 8) {
        auto acc = make_filled_simdgroup_matrix<float, 8, 8>(0);
        for (int k = 0; used && k < padded / 8; ++k) {
            simdgroup_half8x8 rhs;
            simdgroup_load(rhs, &tile.weights[col][k * 8], padded, 0, true);
            simdgroup_multiply_accumulate(acc, lhs[k], rhs, acc);
        }
        simdgroup_store(acc, &tile.product[warp][0][0], 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = lane; used && i < 64; i += 32)
            tile.projected[row + i / 8][col + i % 8] =
                half(tile.product[warp][i / 8][i % 8] + b[col + i % 8]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    Moments value{0, 0, 0};
    for (int i = int(tid); i < p.t * cols; i += 256)
        value = merge(value, {float(tile.projected[i / cols][i % cols]), 0, 1});
    value = reduce_moments(value, tile.moments, int(tid));
    const float inv = rsqrt(max(0.0f, value.m2 / value.count) + 1e-5f);
    for (int i = int(tid); i < p.t * C; i += 256) {
        const int row = i / C, col = i % C;
        const float a = (float(tile.projected[row][col]) - value.mean) * inv * affine[col] + shift[col];
        const float g = (float(tile.projected[row][col + C]) - value.mean) * inv * affine[col + C] + shift[col + C];
        const int dest = (row * p.f + f) * C + col;
        skip[dest] = half(float(skip[dest]) + scale[col] * glu(a, g));
    }
}

#define HT_DCONV_OUT(C) \
kernel void ht_dconv_out_##C( \
    device const half* x [[buffer(0)]], device const half* w [[buffer(1)]], \
    device const float* b [[buffer(2)]], device const float* affine [[buffer(3)]], \
    device const float* shift [[buffer(4)]], device const float* scale [[buffer(5)]], \
    device half* skip [[buffer(6)]], constant Params& p [[buffer(7)]], \
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup DConvOutputTile<C> tile; \
    dconv_output(x, w, b, affine, shift, scale, skip, p, int(group) + p.base, tid, tile); \
}
HT_DCONV_OUT(48)
HT_DCONV_OUT(96)
#undef HT_DCONV_OUT

// Convolution of the outer level in FP32 with half weights. Each group reads the patches of 32
// tokens straight from the input. A patch buffer of floats would take 300 MB in the last decoder.
// N counts the matrix columns, two for each output channel of a GLU.
template<int C, int KF, int KT, int N>
struct OuterTile {
    enum { taps = KF * KT, k = C * taps, chunk = k < 48 ? k : 48, rows = 32 };
    alignas(16) float patch[rows][chunk];
    alignas(16) float shared[N * (chunk > rows ? chunk : rows)];  // Weights, then products.
};

// Load the columns [start, start + chunk) of the patches and of the weights.
template<int C, int KF, int KT, int N>
inline void outer_load(device const float* x, device const half* w, constant Params& p,
                       int token, int start, int tid,
                       threadgroup OuterTile<C, KF, KT, N>& tile) {
    using Tile = OuterTile<C, KF, KT, N>;
    constexpr int taps = Tile::taps, K = Tile::k, chunk = Tile::chunk;
    const int f0 = token % p.of * p.sf - p.pf, t0 = token / p.of * p.st - p.pt;
    const bool used = token < p.of * p.ot;
    for (int i = tid % 4; i < chunk; i += 4) {
        const int col = start + i;
        const int f = f0 + col / KT % KF, t = t0 + col % KT;
        const bool inside = used && f >= 0 && f < p.f && t >= 0 && t < p.t;
        tile.patch[tid / 4][i] = inside ? x[(t * p.f + f) * C + col / taps] : 0.0f;
    }
    for (int i = tid; i < N * chunk / 4; i += 128) {
        const int n = i / (chunk / 4), at = n * K + start + i % (chunk / 4) * 4;
        reinterpret_cast<threadgroup float4*>(tile.shared)[i] = half4_load(w + at);
    }
}

// Add the bias, apply GELU or GLU and write the eight tokens of one SIMD group.
inline void outer_store(threadgroup const float* product, device const float* b, device float* y,
                        constant Params& p, int first, int lane) {
    const bool gated = p.mode == 3;
    const int width = gated ? p.n / 2 : p.n, count = p.of * p.ot;
    for (int i = lane; i < 8 * width; i += 32) {
        const int row = i / width, c = i % width, at = row * p.n + c;
        if (first + row >= count) continue;
        const float z = product[at] + b[c];
        y[(first + row) * width + c] = gated ? glu(z, product[at + width] + b[c + width]) : gelu(z);
    }
}

template<int C, int KF, int KT, int N>
inline void outer_conv(device const float* x, device const half* w, device const float* b,
                       device float* y, constant Params& p, uint group, int tid,
                       threadgroup OuterTile<C, KF, KT, N>& tile) {
    using Tile = OuterTile<C, KF, KT, N>;
    constexpr int K = Tile::k, chunk = Tile::chunk;
    const int first = int(group + p.base) * Tile::rows, simd = tid / 32;
    simdgroup_float8x8 sum[N / 8];
    for (int n = 0; n < N / 8; ++n) sum[n] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (int start = 0; start < K; start += chunk) {
        outer_load<C, KF, KT, N>(x, w, p, first + tid / 4, start, tid, tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < chunk; k += 8) {
            simdgroup_float8x8 lhs, rhs;
            simdgroup_load(lhs, &tile.patch[simd * 8][k], chunk);
            for (int n = 0; n < N / 8; ++n) {
                simdgroup_load(rhs, tile.shared + n * 8 * chunk + k, chunk, 0, true);
                simdgroup_multiply_accumulate(sum[n], lhs, rhs, sum[n]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* product = tile.shared + simd * 8 * N;
    for (int n = 0; n < N / 8; ++n) simdgroup_store(sum[n], product + n * 8, N);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    outer_store(product, b, y, p, first + simd * 8, tid % 32);
}

#define HT_OUTER_CONV(C, KF, KT, N) \
kernel void ht_outer_conv_##C##_##KF##x##KT( \
    device const float* x [[buffer(0)]], device const half* w [[buffer(1)]], \
    device const float* b [[buffer(2)]], device float* y [[buffer(3)]], \
    constant Params& p [[buffer(7)]], uint group [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup OuterTile<C, KF, KT, N> tile; \
    outer_conv<C, KF, KT, N>(x, w, b, y, p, group, tid, tile); \
}
HT_OUTER_CONV(4, 8, 1, 48)   // First convolution, frequency and time.
HT_OUTER_CONV(2, 1, 8, 48)
HT_OUTER_CONV(48, 1, 1, 96)  // Rewrite with a context of 0 to 3, frequency and time.
HT_OUTER_CONV(48, 3, 3, 96)
HT_OUTER_CONV(48, 1, 3, 96)
HT_OUTER_CONV(48, 5, 5, 96)
HT_OUTER_CONV(48, 1, 5, 96)
HT_OUTER_CONV(48, 7, 7, 96)
HT_OUTER_CONV(48, 1, 7, 96)
#undef HT_OUTER_CONV

kernel void ht_outer_in(
    device const float* x [[buffer(0)]], device const half* w [[buffer(1)]],
    device const float* b [[buffer(2)]], device float* y [[buffer(3)]],
    constant Params& p [[buffer(7)]], uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    int i = (int(group) + p.base) * 128 + int(lane);
    if (i >= p.f * p.t * 6) return;
    int row = i / 6, c = i % 6;
    float sum = 0;
    for (int tap = 0; tap < 3; ++tap) {
        int src = row + (tap - 1) * p.dilation * p.f;
        if (src < 0 || src >= p.f * p.t) continue;
        for (int k = 0; k < 48; ++k)
            sum = fma(x[src * 48 + k], float(w[c * 144 + k * 3 + tap]), sum);
    }
    y[i] = sum + b[c];
}

kernel void ht_outer_out(
    device const float* x [[buffer(0)]], device const half* w [[buffer(1)]],
    device const float* b [[buffer(2)]], device float* y [[buffer(3)]],
    constant Params& p [[buffer(7)]], uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    int i = (int(group) + p.base) * 128 + int(lane);
    if (i >= p.f * p.t * 96) return;
    int row = i / 96, c = i % 96;
    float sum = 0;
    for (int k = 0; k < 6; ++k)
        sum = fma(x[row * 6 + k], float(w[c * 6 + k]), sum);
    y[i] = sum + b[c];
}

kernel void ht_outer_transpose(
    device const float4* x [[buffer(0)]],
    device const half4* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    int i = (int(group) + p.base) * 128 + int(lane);
    if (i >= p.of * p.ot * p.c) return;
    int c = i % p.c;
    int target = (p.mode ? (i / p.c) % p.of : i / p.c) + p.pf;
    float4 sum = float4(0);
    for (int tap = target % 4; tap < 8; tap += 4) {
        int src = (target - tap) / 4;
        if (src < 0 || src >= (p.mode ? p.f : p.t)) continue;
        int row = p.mode ? (i / (p.c * p.of)) * p.f + src : src;
        for (int k = 0; k < 12; ++k)
            sum = fma(x[row * 12 + k], float4(w[(tap * p.c + c) * 12 + k]), sum);
    }
    y[i] = ((sum.x + sum.y) + (sum.z + sum.w)) + bias[c];
}
