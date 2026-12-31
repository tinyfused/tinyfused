// SPDX-License-Identifier: MIT
#pragma once

namespace tfkitten {

// Kernels that replace several steps of the shared program on Metal. Normalized
// convolutions take four parallel passes. kitten_instance gives each threadgroup all
// rows of one channel, so a layer with few channels leaves most of the GPU idle.
inline constexpr char fused_kernels[] = R"kitten(
constant int stats_rows = 512;

// One SIMD group reduces 512 rows of four channels to a mean and a sum of
// squared deviations from it. The second scan also corrects the mean.
kernel void kitten_stats(
    device const float4* x [[buffer(0)]],
    device float4* out [[buffer(5)]],
    constant Params& p [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const int quads = p.cols / 4, first = int(group) / quads * stats_rows;
    const int count = min(stats_rows, p.rows - first);
    x += first * quads + int(group) % quads;
    float4 sum = 0.f, square = 0.f;
    for (int row = lane; row < count; row += 32) sum += x[row * quads];
    const float4 mean = simd_sum(sum) / float(count);
    sum = 0.f;
    for (int row = lane; row < count; row += 32) {
        const float4 delta = x[row * quads] - mean;
        sum += delta;
        square = fma(delta, delta, square);
    }
    sum = simd_sum(sum);
    square = simd_sum(square);
    if (lane == 0) {
        out[2 * group] = mean + sum / float(count);
        out[2 * group + 1] = max(square - sum * sum / float(count), 0.f);
    }
}

// Merge the blocks and apply the style: (mean, gain / deviation, bias, gain) per channel.
kernel void kitten_style(
    device const float* stats [[buffer(0)]],
    device const float4* style [[buffer(1)]],
    device const float4* weight [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float4* out [[buffer(5)]],
    constant Params& p [[buffer(6)]],
    uint channel [[thread_position_in_grid]])
{
    const int col = channel;
    if (col >= p.cols) return;
    const int blocks = (p.rows + stats_rows - 1) / stats_rows;
    stats += col / 4 * 8 + col % 4;
    const float origin = stats[0];
    float mean = 0.f, square = 0.f;
    for (int i = 0; i < blocks; ++i)
        mean += (stats[i * 2 * p.cols] - origin) * float(min(stats_rows, p.rows - i * stats_rows));
    mean = origin + mean / float(p.rows);
    for (int i = 0; i < blocks; ++i) {
        const float delta = stats[i * 2 * p.cols] - mean;
        square += stats[i * 2 * p.cols + 4] + delta * delta * float(min(stats_rows, p.rows - i * stats_rows));
    }
    float gain = 1.f + bias[col], offset = bias[p.cols + col];
    for (int i = 0; i < 32; ++i) {
        gain += dot(weight[col * 32 + i], style[i]);
        offset += dot(weight[(p.cols + col) * 32 + i], style[i]);
    }
    out[col] = float4(mean, gain / sqrt(square / float(p.rows) + 1e-5f), offset, gain);
}

// Four channels per thread, with p.b rows of zeros on each side. The normalization may have a gain and a bias of
// its own (p.c) before the style.
kernel void kitten_activate(
    device const float4* x [[buffer(0)]],
    device const float4x4* coefs [[buffer(1)]],
    device const float4* alpha [[buffer(2)]],
    device const float4* norm_gain [[buffer(3)]],
    device const float4* norm_bias [[buffer(4)]],
    device float4* out [[buffer(5)]],
    constant Params& p [[buffer(6)]],
    uint at [[thread_position_in_grid]])
{
    const int quads = p.cols / 4, row = int(at) / quads - p.b, quad = int(at) % quads;
    if (row >= p.rows + p.b + 31) return;
    if (row < 0 || row >= p.rows) {
        out[at] = 0.f;
        return;
    }
    const float4x4 c = transpose(coefs[quad]);
    const float4 scaled = (x[row * quads + quad] - c[0]) * c[1];
    const float4 y = p.c ? fma(scaled, norm_gain[quad], fma(c[3], norm_bias[quad], c[2])) : scaled + c[2];
    if (p.a) {
        const float4 angle = alpha[quad] * y, turns = rint(angle * 0.15915494309189535f);
        const float4 sine = sin(fma(turns, 1.7484555314695172e-7f, fma(-turns, 6.2831854820251465f, angle)));
        out[at] = y + sine * sine / alpha[quad];
    } else {
        out[at] = select(y * 0.2f, y, y >= 0.f);
    }
}

// One SIMD group computes 32 rows of 16 outputs. Input rows past the end only reach
// output rows that are not stored. Separate variables keep the matrices in registers.
// Plain products (p.b == 1) may have any inner size, and any output size from 16.
kernel void kitten_conv(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float4* residual [[buffer(3)]],
    device float* out [[buffer(5)]],
    constant Params& p [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const int tiles = (p.a + 15) / 16, first = (p.op + int(group) / tiles) * 32, col = int(group) % tiles * 16;
    const int inner = p.b * p.cols, whole = p.cols & ~7;
    const int from = p.a % 8 ? min(col, p.a - 16) : col; // stay within the weights
    const bool second = from + 8 < p.a;
    x += first * p.cols;
    weight += from * inner;
    simdgroup_float8x8 y00 = make_filled_simdgroup_matrix<float, 8, 8>(0.f), y10 = y00, y20 = y00, y30 = y00;
    simdgroup_float8x8 y01 = y00, y11 = y00, y21 = y00, y31 = y00;
    for (int tap = 0; tap < p.b; ++tap) {
        for (int k = 0; k < whole; k += 8) {
            device const float* source = x + tap * p.c * p.cols + k;
            simdgroup_float8x8 a0, a1, a2, a3, w;
            simdgroup_load(a0, source, p.cols);
            simdgroup_load(a1, source + 8 * p.cols, p.cols);
            simdgroup_load(a2, source + 16 * p.cols, p.cols);
            simdgroup_load(a3, source + 24 * p.cols, p.cols);
            simdgroup_load(w, weight + tap * p.cols + k, inner, 0, true);
            simdgroup_multiply_accumulate(y00, a0, w, y00);
            simdgroup_multiply_accumulate(y10, a1, w, y10);
            simdgroup_multiply_accumulate(y20, a2, w, y20);
            simdgroup_multiply_accumulate(y30, a3, w, y30);
            if (second) {
                simdgroup_load(w, weight + 8 * inner + tap * p.cols + k, inner, 0, true);
                simdgroup_multiply_accumulate(y01, a0, w, y01);
                simdgroup_multiply_accumulate(y11, a1, w, y11);
                simdgroup_multiply_accumulate(y21, a2, w, y21);
                simdgroup_multiply_accumulate(y31, a3, w, y31);
            }
        }
    }
    threadgroup float4 tile[128];
    threadgroup float* sums = reinterpret_cast<threadgroup float*>(tile);
    simdgroup_store(y00, sums, 16);
    simdgroup_store(y01, sums + 8, 16);
    simdgroup_store(y10, sums + 128, 16);
    simdgroup_store(y11, sums + 136, 16);
    simdgroup_store(y20, sums + 256, 16);
    simdgroup_store(y21, sums + 264, 16);
    simdgroup_store(y30, sums + 384, 16);
    simdgroup_store(y31, sums + 392, 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = lane; i < 128; i += 32) {
        const int row = first + i / 4, at = i % 4 * 4, c = from + at;
        if (row >= p.rows || c >= p.a) continue;
        float4 y = tile[i];
        for (int k = whole; k < p.cols; ++k) {
            device const float* w = weight + at * inner + k;
            y = fma(x[i / 4 * p.cols + k], float4(w[0], w[inner], w[2 * inner], w[3 * inner]), y);
        }
        if (p.e & 1) y += *reinterpret_cast<device const packed_float4*>(bias + c);
        if (p.e & 2) y *= 0.5f * (1.f + tanh(clamp(0.7978845608028654f * fma(0.044715f * y, y * y, y), -10.f, 10.f)));
        const int to = row * p.a + c;
        if (p.a % 4) {
            for (int j = max(0, col - c); j < 4; ++j) out[to + j] = y[j];
            continue;
        }
        if (p.d) y = precise::divide(y + residual[to / 4], p.scale);
        reinterpret_cast<device float4*>(out)[to / 4] = y;
    }
}

// Attention for 8 queries of one head. Eight SIMD groups share the keys, then the
// rows of the softmax, then the columns of the values.
kernel void kitten_heads(
    device const float* qkv [[buffer(0)]],
    device float* out [[buffer(5)]],
    constant Params& p [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint part [[simdgroup_index_in_threadgroup]])
{
    threadgroup float scores[8 * 512], tile[8 * 64];
    const int heads = p.cols / 64, head = int(group) % heads, first = int(group) / heads * 8;
    const int stride = 3 * p.cols;
    device const float* query = qkv + first * stride + head * 64;
    device const float* key = qkv + p.cols + head * 64;
    for (int k = part * 8; k < p.rows; k += 64) {
        simdgroup_float8x8 a, b, sum = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        for (int i = 0; i < 64; i += 8) {
            simdgroup_load(a, query + i, stride);
            simdgroup_load(b, key + k * stride + i, stride, 0, true);
            simdgroup_multiply_accumulate(sum, a, b, sum);
        }
        simdgroup_store(sum, scores + k, 512);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* row = scores + part * 512;
    float maximum = -INFINITY, total = 0.f;
    for (int k = lane; k < p.rows; k += 32) maximum = max(maximum, row[k]);
    maximum = simd_max(maximum);
    for (int k = lane; k < p.rows; k += 32) {
        row[k] = exp((row[k] - maximum) * 0.125f);
        total += row[k];
    }
    total = simd_sum(total);
    for (int k = lane; k < p.rows; k += 32) row[k] /= total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float* value = qkv + 2 * p.cols + head * 64 + part * 8;
    simdgroup_float8x8 a, b, sum = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    int k = 0;
    for (; k + 8 <= p.rows; k += 8) {
        simdgroup_load(a, scores + k, 512);
        simdgroup_load(b, value + k * stride, stride);
        simdgroup_multiply_accumulate(sum, a, b, sum);
    }
    simdgroup_store(sum, tile + part * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = lane; i < 64; i += 32) {
        const int r = i / 8, c = part * 8 + i % 8;
        if (first + r >= p.rows) continue;
        float y = tile[r * 64 + c];
        for (int j = k; j < p.rows; ++j) y = fma(scores[r * 512 + j], value[j * stride + i % 8], y);
        out[(first + r) * p.cols + head * 64 + c] = y;
    }
}

// The same product as kitten_conv, one output per thread, for a few outputs.
kernel void kitten_dot(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(5)]],
    constant Params& p [[buffer(6)]],
    uint at [[thread_position_in_grid]])
{
    const int row = int(at) / p.a, col = int(at) % p.a;
    if (row >= p.rows) return;
    x += row * p.cols;
    weight += col * p.cols;
    float4 sums = 0.f;
    int k = 0;
    for (; k + 4 <= p.cols; k += 4)
        sums = fma(*reinterpret_cast<device const packed_float4*>(x + k),
                   *reinterpret_cast<device const packed_float4*>(weight + k), sums);
    float y = dot(sums, float4(1.f));
    for (; k < p.cols; ++k) y = fma(x[k], weight[k], y);
    out[at] = y + (p.e & 1 ? bias[col] : 0.f);
}

// Both directions of an LSTM, one threadgroup each. Four lanes share a unit: each
// reads a quarter of the state and keeps its weights for all four gates in registers,
// so a step loads no weights. `state` carries the recurrence between dispatches.
template <int units, int kept>
kernel void kitten_recurrence(
    device const float* gates [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* state [[buffer(2)]],
    device float* out [[buffer(5)]],
    constant Params& p [[buffer(6)]],
    uint direction [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    constexpr int inputs = units / 4;
    const int unit = lane / 4, part = lane % 4, first = part * inputs;
    threadgroup float hidden[2][units];
    weight += int(direction) * units * 4 * units + first * 4 * units + unit;
    state += int(direction) * 2 * units + unit;
    float4 held[kept];
    for (int k = 0; k < kept; ++k) {
        device const float* w = weight + k * 4 * units;
        held[k] = float4(w[0], w[units], w[2 * units], w[3 * units]);
    }
    float cell = p.a ? state[units] : 0.f;
    if (part == 0) hidden[0][unit] = p.a ? state[0] : 0.f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int step = 0; step < p.b; ++step) {
        const int row = direction == 0 ? p.a + step : p.rows - 1 - p.a - step;
        threadgroup const float* from = hidden[step % 2] + first;
        float4 sum = 0.f;
        #pragma clang loop unroll(full)
        for (int k = 0; k < kept; ++k) sum = fma(held[k], from[k], sum);
        for (int k = kept; k < inputs; ++k) {
            device const float* w = weight + k * 4 * units;
            sum = fma(float4(w[0], w[units], w[2 * units], w[3 * units]), from[k], sum);
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        if (part == 0) {
            device const float* input = gates + (row * 2 + int(direction)) * 4 * units + unit;
            sum += float4(input[0], input[units], input[2 * units], input[3 * units]);
            const float3 gate = 1.f / (1.f + exp(-sum.xyw));
            cell = fma(gate.y, cell, gate.x * tanh(clamp(sum.z, -10.f, 10.f)));
            const float next = gate.z * tanh(clamp(cell, -10.f, 10.f));
            hidden[(step + 1) % 2][unit] = next;
            out[(row * 2 + int(direction)) * units + unit] = next;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (part == 0) {
        state[0] = hidden[p.b % 2][unit];
        state[units] = cell;
    }
}

template [[host_name("kitten_lstm_96_24")]] kernel void kitten_recurrence<96, 24>(
    device const float*, device const float*, device float*, device float*, constant Params&, uint, uint);
template [[host_name("kitten_lstm_128_32")]] kernel void kitten_recurrence<128, 32>(
    device const float*, device const float*, device float*, device float*, constant Params&, uint, uint);
template [[host_name("kitten_lstm_128_16")]] kernel void kitten_recurrence<128, 16>(
    device const float*, device const float*, device float*, device float*, constant Params&, uint, uint);
template [[host_name("kitten_lstm_256_4")]] kernel void kitten_recurrence<256, 4>(
    device const float*, device const float*, device float*, device float*, constant Params&, uint, uint);
)kitten";

} // namespace tfkitten
