// SPDX-License-Identifier: MIT
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
using Half = half;

struct Params {
    int rows, d, k, grid, shift, batch, seq, mode, base;
    float eps;
};

inline float reduce(float x, uint tid, uint threads, threadgroup float* scratch) {
    x = simd_sum(x);
    if (threads == 32) return x;
    if ((tid & 31) == 0) scratch[tid / 32] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = scratch[0] + scratch[1] + scratch[2] + scratch[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// Erf-form GELU, using the same erf approximation as the text encoder.
inline float gelu(float x) {
    float arg = x * 0.7071067811865475f;
    float z = fabs(arg);
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                   - 0.284496736f) * t + 0.254829592f) * t;
    return 0.5f * x * (1.0f + copysign(1.0f - poly * exp(-z * z), arg));
}

inline int audio_row(int window, int pos, int grid, int shift) {
    int side = grid / 8;
    int sample = window / (side * side);
    int wy = window / side % side;
    int wx = window % side;
    int y = (wy * 8 + pos / 8 + shift) & (grid - 1);
    int x = (wx * 8 + pos % 8 + shift) & (grid - 1);
    return (sample * grid + y) * grid + x;
}

inline float cubic(float x) {
    // Keys bicubic interpolation, a = -0.75, matching the audio encoder.
    x = fabs(x);
    if (x <= 1.0f) return ((1.25f * x - 2.25f) * x * x) + 1.0f;
    return ((-0.75f * x + 3.75f) * x - 6.0f) * x + 3.0f;
}

kernel void clap_patch(
    device const float* mel [[buffer(0)]],
    device const int* flags [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device Half* out [[buffer(4)]],
    constant Params& p [[buffer(7)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_tid [[thread_index_in_threadgroup]],
    uint raw_threads [[threads_per_threadgroup]]) {
    int group = int(raw_group), tid = int(raw_tid), threads = int(raw_threads);
    int index = group * threads + tid + p.base;
    int width = p.d;
    int row = index / (4 * width);
    if (row >= p.rows) return;
    int px = row & 63;
    int py = (row / 64) & 63;
    int sample = row / 4096;
    int c = index % (4 * width);
    int crop = width == 4 ? 0 : 1 + px / 21;
    if (width == 12 && (px == 63 || !flags[sample])) {
        out[index] = half(0.0f);
        return;
    }
    int y = py * 4 + c / width;
    int x = (width == 4 ? px : px % 21) * width + c % width;
    int f = y % 64;
    float t = float(y / 64 * 256 + x) * (1000.0f / 1023.0f);
    int lo = int(t);
    device const float* src = mel + (sample * 4 + crop) * 1001 * 64 + f;
    float result = 0.0f;
    _Pragma("unroll")
    for (int j = -1; j <= 2; ++j) {
        float v = src[min(max(lo + j, 0), 1000) * 64];
        result += cubic(t - float(lo + j)) * (v * scale[f] + bias[f]);
    }
    out[index] = half(result);
}

kernel void clap_bias_act(
    device Half* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device Half* state [[buffer(2)]],
    constant Params& p [[buffer(7)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_tid [[thread_index_in_threadgroup]],
    uint raw_threads [[threads_per_threadgroup]]) {
    int group = int(raw_group), tid = int(raw_tid), threads = int(raw_threads);
    int i = group * threads + tid + p.base;
    if (i >= p.rows * p.d) return;
    float v = float(x[i]) + bias[i % p.d];
    if (p.mode == 4) {
        state[i] = half(float(state[i]) + v);
    } else {
        if (p.mode == 1) v = gelu(v);
        if (p.mode == 2) v = max(0.0f, v);
        if (p.mode == 3) v = tanh(v);
        x[i] = half(v);
    }
}

inline float norm_input(device const Half* input, device const Half* state,
                    device const float* bias, int i, int d, int mode) {
    float x = float(input[i]);
    return mode ? x + bias[d] + float(state[i]) : x;
}

kernel void clap_norm(
    device const Half* input [[buffer(0)]],
    device Half* output [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* b [[buffer(3)]],
    device Half* state [[buffer(4)]],
    device const float* bias [[buffer(5)]],
    constant Params& p [[buffer(7)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_tid [[thread_index_in_threadgroup]],
    uint raw_threads [[threads_per_threadgroup]]) {
    int group = int(raw_group), tid = int(raw_tid), threads = int(raw_threads);
    threadgroup float scratch[4];
    int row = group + p.base;
    int start = row * p.d;
    float sum = 0.0f;
    for (int d = tid; d < p.d; d += threads)
        sum += norm_input(input, state, bias, start + d, d, p.mode);
    float mean = reduce(sum, tid, threads, scratch) / float(p.d);
    float squares = 0.0f;
    for (int d = tid; d < p.d; d += threads) {
        float v = norm_input(input, state, bias, start + d, d, p.mode) - mean;
        squares += v * v;
    }
    float inv = rsqrt(reduce(squares, tid, threads, scratch) / float(p.d) + p.eps);
    for (int d = tid; d < p.d; d += threads) {
        int i = start + d;
        float v = norm_input(input, state, bias, i, d, p.mode);
        if (p.mode == 1) state[i] = half(v);
        output[i] = half((v - mean) * inv * w[d] + b[d]);
    }
}

// 1-simdgroup-per-row, 4-rows-per-TG zero-barrier zero-TGEMM LayerNorm for D=768 (modes 0,1,2).
kernel void clap_norm_w1_768(
    device const Half* input [[buffer(0)]],
    device Half* output [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* b [[buffer(3)]],
    device Half* state [[buffer(4)]],
    device const float* bias [[buffer(5)]],
    constant Params& p [[buffer(7)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_tid [[thread_index_in_threadgroup]]) {
    const int wid = int(raw_tid >> 5);
    const int lane = int(raw_tid & 31);
    const int row = (int(raw_group) + p.base) * 4 + wid;
    if (row >= p.rows) return;
    const int start = row * 768;
    float4 v[6];
    float sum = 0.0f;
    _Pragma("unroll")
    for (int j = 0; j < 6; ++j) {
        const int q = lane + j * 32;
        float4 x = float4(*reinterpret_cast<device const half4*>(input + start + 4 * q));
        if (p.mode != 0) {
            x += *reinterpret_cast<device const float4*>(bias + 4 * q)
               + float4(*reinterpret_cast<device const half4*>(state + start + 4 * q));
            if (p.mode == 1) {
                *reinterpret_cast<device half4*>(state + start + 4 * q) = half4(x);
            }
        }
        v[j] = x;
        sum += x.x + x.y + x.z + x.w;
    }
    const float mean = simd_sum(sum) * (1.0f / 768.0f);
    float sq = 0.0f;
    _Pragma("unroll")
    for (int j = 0; j < 6; ++j) {
        v[j] -= mean;
        sq += dot(v[j], v[j]);
    }
    const float inv = rsqrt(simd_sum(sq) * (1.0f / 768.0f) + p.eps);
    _Pragma("unroll")
    for (int j = 0; j < 6; ++j) {
        const int q = lane + j * 32;
        float4 w4 = *reinterpret_cast<device const float4*>(w + 4 * q);
        float4 b4 = *reinterpret_cast<device const float4*>(b + 4 * q);
        *reinterpret_cast<device half4*>(output + start + 4 * q) = half4(v[j] * inv * w4 + b4);
    }
}

kernel void clap_aff_input(
    device const Half* x [[buffer(0)]],
    device Half* local [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const int* flags [[buffer(3)]],
    device Half* sum [[buffer(4)]],
    constant Params& p [[buffer(7)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_tid [[thread_index_in_threadgroup]],
    uint raw_threads [[threads_per_threadgroup]]) {
    int group = int(raw_group), tid = int(raw_tid), threads = int(raw_threads);
    int i = group * threads + tid + p.base;
    if (i >= p.rows * p.d) return;
    int row = i / p.d;
    float y = (flags[row / 4096] && (row & 63) != 63)
        ? float(local[i]) + bias[i % p.d] : 0.0f;
    local[i] = half(y);
    sum[i] = half(float(x[i]) + y);
}

kernel void clap_aff_mix(
    device Half* x [[buffer(0)]],
    device const Half* local [[buffer(1)]],
    device const Half* a [[buffer(2)]],
    device const Half* b [[buffer(3)]],
    device const float* ba [[buffer(4)]],
    device const float* bb [[buffer(5)]],
    device const int* flags [[buffer(6)]],
    constant Params& p [[buffer(7)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_tid [[thread_index_in_threadgroup]],
    uint raw_threads [[threads_per_threadgroup]]) {
    int group = int(raw_group), tid = int(raw_tid), threads = int(raw_threads);
    int i = group * threads + tid + p.base;
    if (i >= p.rows * p.d) return;
    int sample = i / (4096 * p.d);
    if (!flags[sample]) return;
    int c = i % p.d;
    float z = float(a[i]) + ba[c] + float(b[sample * p.d + c]) + bb[c];
    float gate = 1.0f / (1.0f + exp(-z));
    x[i] = half(2.0f * (float(x[i]) * gate + float(local[i]) * (1.0f - gate)));
}

kernel void clap_pool(
    device const Half* x [[buffer(0)]],
    device Half* out [[buffer(1)]],
    constant Params& p [[buffer(7)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_tid [[thread_index_in_threadgroup]],
    uint raw_threads [[threads_per_threadgroup]]) {
    int group = int(raw_group), tid = int(raw_tid), threads = int(raw_threads);
    threadgroup float partial[128];
    if (p.mode == 1) {
        int i = group * threads + tid + p.base;
        if (i < p.rows * p.d) out[i] = x[(i / p.d * p.k) * p.d + i % p.d];
        return;
    }
    int block = group + p.base;
    int sample = block / (p.d / 32);
    int c = (block % (p.d / 32)) * 32 + (tid & 31);
    float sum = 0.0f;
    for (int j = tid / 32; j < p.k; j += 4) sum += float(x[(sample * p.k + j) * p.d + c]);
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32)
        out[sample * p.d + c] = half((sum + partial[tid + 32] + partial[tid + 64] +
                                    partial[tid + 96]) / float(p.k));
}

kernel void clap_merge(
    device const Half* x [[buffer(0)]],
    device Half* out [[buffer(1)]],
    constant Params& p [[buffer(7)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_tid [[thread_index_in_threadgroup]],
    uint raw_threads [[threads_per_threadgroup]]) {
    int group = int(raw_group), tid = int(raw_tid), threads = int(raw_threads);
    int i = group * threads + tid + p.base;
    if (i >= p.rows * p.d) return;
    int row = i / p.d;
    int y = (row / p.grid) % p.grid;
    int col = row % p.grid;
    int sample = row / (p.grid * p.grid);
    int half_grid = p.grid / 2;
    int target = (sample * half_grid + y / 2) * half_grid + col / 2;
    int quadrant = (col & 1) * 2 + (y & 1);
    out[(target * 4 + quadrant) * p.d + i % p.d] = x[i];
}

inline float embedding(device const Half* word, device const Half* pos, device const Half* type,
                   int wi, int pi, int c, int d) {
    return float(word[wi * d + c]) + float(type[c]) + float(pos[pi * d + c]);
}

kernel void clap_embed(
    device const int* tokens [[buffer(0)]],
    device const Half* word [[buffer(1)]],
    device const Half* pos [[buffer(2)]],
    device const Half* type [[buffer(3)]],
    device const float* w [[buffer(4)]],
    device const float* b [[buffer(5)]],
    device Half* out [[buffer(6)]],
    constant Params& p [[buffer(7)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_tid [[thread_index_in_threadgroup]],
    uint raw_threads [[threads_per_threadgroup]]) {
    int group = int(raw_group), tid = int(raw_tid), threads = int(raw_threads);
    threadgroup float scratch[4];
    int row = group + p.base;
    int wi = tokens[3 * row];
    int pi = tokens[3 * row + 1];
    float sum = 0.0f;
    float sq = 0.0f;
    for (int d = tid; d < p.d; d += threads)
        sum += embedding(word, pos, type, wi, pi, d, p.d);
    float mean = reduce(sum, tid, threads, scratch) / float(p.d);
    for (int d = tid; d < p.d; d += threads) {
        float v = embedding(word, pos, type, wi, pi, d, p.d) - mean;
        sq += v * v;
    }
    float inv = rsqrt(reduce(sq, tid, threads, scratch) / float(p.d) + p.eps);
    for (int d = tid; d < p.d; d += threads) {
        float v = embedding(word, pos, type, wi, pi, d, p.d) - mean;
        out[row * p.d + d] = half(v * inv * w[d] + b[d]);
    }
}

kernel void clap_normalize(
    device const Half* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Params& p [[buffer(7)]],
    uint raw_group [[threadgroup_position_in_grid]],
    uint raw_tid [[thread_index_in_threadgroup]],
    uint raw_threads [[threads_per_threadgroup]]) {
    int group = int(raw_group), tid = int(raw_tid), threads = int(raw_threads);
    threadgroup float scratch[4];
    int row = group + p.base;
    float sum = 0.0f;
    for (int c = tid; c < p.d; c += threads) {
        float v = float(x[row * p.d + c]) + bias[c];
        sum += v * v;
    }
    float inv = rsqrt(max(reduce(sum, tid, threads, scratch), 1e-24f));
    for (int c = tid; c < p.d; c += threads) {
        int i = row * p.d + c;
        out[i] = (float(x[i]) + bias[c]) * inv;
    }
}

// Four SIMD groups own 16x32 output tiles. Double-buffer the K strips
// so cooperative loads for the next strip overlap the current multiply.
kernel void clap_gemm(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant Params& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const int tiles_n = (p.d + 63) / 64;
    const int m = p.base + int(group / tiles_n) * 32;
    const int n = int(group % tiles_n) * 64;
    const int mi = int(sg / 2) * 16;
    const int ni = int(sg % 2) * 32;
    const int lane = int(tid & 31);
    const int row = int(tid / 2);
    const int col = int(tid & 1) * 8;
    const bool a_ok = row < 32 && m + row < p.rows;
    const bool b_ok = n + row < p.d;
    constexpr int stride = 24;
    threadgroup half as[2][32 * stride], bs[2][64 * stride];
    threadgroup float tmp[4 * 64];

    simdgroup_float8x8 acc[2][4];
    _Pragma("unroll")
    for (int i = 0; i < 2; ++i)
        _Pragma("unroll")
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (row < 32) {
        uint4 av = a_ok ? *reinterpret_cast<device const uint4*>(a + (m + row) * p.k + col) : uint4(0);
        *reinterpret_cast<threadgroup uint4*>(as[0] + row * stride + col) = av;
    }
    uint4 bv = b_ok ? *reinterpret_cast<device const uint4*>(b + (n + row) * p.k + col) : uint4(0);
    *reinterpret_cast<threadgroup uint4*>(bs[0] + row * stride + col) = bv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (int base = 0; base < p.k; base += 16) {
        const int next = base + 16 + col;
        uint4 av = uint4(0);
        if (next < p.k) {
            if (a_ok) av = *reinterpret_cast<device const uint4*>(a + (m + row) * p.k + next);
            if (b_ok) bv = *reinterpret_cast<device const uint4*>(b + (n + row) * p.k + next);
        }

        _Pragma("unroll")
        for (int k = 0; k < 16; k += 8) {
            simdgroup_half8x8 aa[2], bb[4];
            simdgroup_load(aa[0], as[buf] + mi * stride + k, stride);
            simdgroup_load(aa[1], as[buf] + (mi + 8) * stride + k, stride);
            _Pragma("unroll")
            for (int j = 0; j < 4; ++j)
                simdgroup_load(bb[j], bs[buf] + (ni + j * 8) * stride + k, stride, 0, true);
            _Pragma("unroll")
            for (int i = 0; i < 2; ++i)
                _Pragma("unroll")
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], aa[i], bb[j], acc[i][j]);
        }
        if (base + 16 < p.k) {
            if (row < 32) *reinterpret_cast<threadgroup uint4*>(as[1 - buf] + row * stride + col) = av;
            *reinterpret_cast<threadgroup uint4*>(bs[1 - buf] + row * stride + col) = next < p.k ? bv : uint4(0);
        }
        buf = 1 - buf;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* tile = tmp + int(sg) * 64;
    for (int i = 0; i < 2; ++i) {
        int base_row = m + mi + i * 8;
        for (int j = 0; j < 4; ++j) {
            int base_col = n + ni + j * 8;
            simdgroup_store(acc[i][j], tile, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int start = lane * 2;
            int r = base_row + start / 8;
            int c = base_col + start % 8;
            if (r < p.rows && c < p.d)
                *reinterpret_cast<device half2*>(out + r * p.d + c) = half2(tile[start], tile[start + 1]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// One threadgroup owns one head of one window, so its keys and values are read once for all 64 queries.
// Four SIMD groups take 8 queries at a time. All 64 keys fit, so the softmax needs no running state.
kernel void clap_audio_attn(
    device const half* qkv [[buffer(0)]], device const float* bias [[buffer(1)]],
    device const float* rel [[buffer(2)]], device const int* mask [[buffer(3)]],
    device half* out [[buffer(4)]], constant Params& p [[buffer(7)]],
    uint raw_group [[threadgroup_position_in_grid]], uint raw_tid [[thread_index_in_threadgroup]])
{
    (void)mask;
    constexpr int D = 24, T = 64, VECS = T * D / 4;
    const int tid = int(raw_tid), sg = tid >> 5, lane = tid & 31;
    const int group = int(raw_group) + p.base;
    const int heads = p.d / D, h = group % heads, window = group / heads, h0 = h * D;
    const int stride = p.d * 3, side = p.grid / 8;
    const bool last_y = p.shift && window / side % side == side - 1;
    const bool last_x = p.shift && window % side == side - 1;
    const float scale = rsqrt(float(D)) * 1.4426950408889634f;
    threadgroup half4 qs[VECS], ks[VECS], vs[VECS];  // 9 KB
    threadgroup float4 work[4 * 2 * T];              // 8 KB: scores, then probabilities, then the product

    for (int i = tid; i < VECS; i += 128) {
        const int col = h0 + i % 6 * 4;
        device const half* src = qkv + audio_row(window, i / 6, p.grid, p.shift) * stride + col;
        device const float4* add = reinterpret_cast<device const float4*>(bias + col);
        qs[i] = half4(float4(*reinterpret_cast<device const half4*>(src)) + add[0]);
        ks[i] = half4(float4(*reinterpret_cast<device const half4*>(src + p.d)) + *reinterpret_cast<device const float4*>(bias + col + p.d));
        vs[i] = half4(float4(*reinterpret_cast<device const half4*>(src + 2 * p.d)) + *reinterpret_cast<device const float4*>(bias + col + 2 * p.d));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const half* q0 = reinterpret_cast<threadgroup const half*>(qs);
    threadgroup const half* k0 = reinterpret_cast<threadgroup const half*>(ks);
    threadgroup const half* v0 = reinterpret_cast<threadgroup const half*>(vs);
    threadgroup float4* mine = work + sg * 2 * T;
    threadgroup float* flat = reinterpret_cast<threadgroup float*>(mine);
    const int qr = lane >> 2, kc = lane & 3;
    for (int base = 0; base < T; base += 32) {  // every thread reaches the same barriers
        const int first = base + sg * 8;
        simdgroup_half8x8 q[D / 8];
        _Pragma("unroll")
        for (int d = 0; d < D / 8; ++d) simdgroup_load(q[d], q0 + first * D + d * 8, D);
        _Pragma("unroll")
        for (int j = 0; j < T / 8; ++j) {
            auto acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            _Pragma("unroll")
            for (int d = 0; d < D / 8; ++d) {
                simdgroup_half8x8 k;
                simdgroup_load(k, k0 + j * 8 * D + d * 8, D, 0, true);
                simdgroup_multiply_accumulate(acc, q[d], k, acc);
            }
            simdgroup_store(acc, flat + j * 8, T);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int query = first + qr;
        float4 s[4];
        float top = -1e20f;
        _Pragma("unroll")
        for (int n = 0; n < 4; ++n) {
            const int key = (kc + 4 * n) * 4;
            // Four neighbouring keys share the mask, and their relative positions run backwards.
            const int idx = (query / 8 - key / 8 + 7) * 15 + query % 8 - key % 8 + 7;
            const float4 near = float4(*reinterpret_cast<device const packed_float4*>(rel + h * 225 + idx - 3)).wzyx;
            const bool cut = (last_y && ((query ^ key) & 32)) || (last_x && ((query ^ key) & 4));
            s[n] = mine[qr * 16 + key / 4] * scale + (near - (cut ? 100.0f : 0.0f)) * 1.4426950408889634f;
            top = max(top, max(max(s[n].x, s[n].y), max(s[n].z, s[n].w)));
        }
        top = max(top, simd_shuffle_xor(top, 1));
        top = max(top, simd_shuffle_xor(top, 2));
        float sum = 0.0f;
        _Pragma("unroll")
        for (int n = 0; n < 4; ++n) {
            s[n] = exp2(s[n] - top);
            sum += dot(s[n], float4(1.0f));
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        const float inv = 1.0f / sum;
        _Pragma("unroll")
        for (int n = 0; n < 4; ++n) mine[qr * 16 + kc + 4 * n] = s[n] * inv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 res[D / 8];
        _Pragma("unroll")
        for (int d = 0; d < D / 8; ++d) res[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        _Pragma("unroll")
        for (int j = 0; j < T / 8; ++j) {
            simdgroup_float8x8 pp;
            simdgroup_load(pp, flat + j * 8, T);
            _Pragma("unroll")
            for (int d = 0; d < D / 8; ++d) {
                simdgroup_half8x8 vv;
                simdgroup_load(vv, v0 + j * 8 * D + d * 8, D);
                simdgroup_multiply_accumulate(res[d], pp, vv, res[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll")
        for (int d = 0; d < D / 8; ++d) simdgroup_store(res[d], flat + d * 8, D);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = lane; i < 8 * D / 4; i += 32) {
            const int row = audio_row(window, first + i / 6, p.grid, p.shift);
            *reinterpret_cast<device half4*>(out + row * p.d + h0 + i % 6 * 4) = half4(mine[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void clap_text_attn(
    device const half* qkv [[buffer(0)]], device const float* bias [[buffer(1)]],
    device const float* rel [[buffer(2)]], device const int* mask [[buffer(3)]],
    device half* out [[buffer(4)]], constant Params& p [[buffer(7)]],
    uint raw_group [[threadgroup_position_in_grid]], uint raw_tid [[thread_index_in_threadgroup]])
{
    (void)rel;
    constexpr int D = 64, BK = 32, BQ = 32;
    const int tid = int(raw_tid);
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int group = int(raw_group) + p.base;
    const int tiles = (p.seq + BQ - 1) / BQ;
    const int q_base = (group % tiles) * BQ;
    const int h = (group / tiles) % (p.d / D);
    const int unit = group / tiles / (p.d / D);
    const int h0 = h * D;
    const int stride = p.d * 3;
    const float scale = rsqrt(float(D)) * 1.4426950408889634f;

    threadgroup half ks[BK * D];       // 4 KB (also stages Q initially)
    threadgroup half vs[BK * D];       // 4 KB
    threadgroup float scores[4 * 256]; // 4 KB (reused for P@V halves)
    threadgroup half prob[4 * 256];    // 2 KB

    for (int i = tid; i < BQ * D; i += 128) {
        int token = q_base + (i >> 6);
        int col = h0 + (i & 63);
        ks[i] = token < p.seq ? half(float(qkv[(unit * p.seq + token) * stride + col]) + bias[col]) : half(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q[8];
    _Pragma("unroll")
    for (int d = 0; d < 8; ++d) simdgroup_load(q[d], ks + sg * 8 * D + d * 8, D);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float run[16];
    _Pragma("unroll")
    for (int c = 0; c < 16; ++c) run[c] = 0.0f;
    float m = -1e20f, l = 0.0f;
    const int qr = lane >> 2;
    const int kc = lane & 3;
    threadgroup float* my_scores = scores + sg * 256;
    threadgroup half* my_prob = prob + sg * 256;

    for (int key = 0; key < p.seq; key += BK) {
        for (int i = tid; i < BK * D; i += 128) {
            int token = key + (i >> 6);
            int col = h0 + (i & 63);
            int oi = (unit * p.seq + token) * stride + col + p.d;
            ks[i] = token < p.seq ? half(float(qkv[oi]) + bias[col + p.d]) : half(0.0f);
            vs[i] = token < p.seq ? half(float(qkv[oi + p.d]) + bias[col + 2 * p.d]) : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (int j = 0; j < 4; ++j) {
            auto acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            _Pragma("unroll")
            for (int d = 0; d < 8; ++d) {
                simdgroup_half8x8 k;
                simdgroup_load(k, ks + j * 8 * D + d * 8, D, 0, true);
                simdgroup_multiply_accumulate(acc, q[d], k, acc);
            }
            simdgroup_store(acc, my_scores + j * 8, BK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tile_max = -1e20f;
        _Pragma("unroll")
        for (int j = kc; j < BK; j += 4) {
            int token = key + j;
            float s = (token >= p.seq || !mask[(unit * p.seq + token) * 3 + 2])
                ? -1e20f
                : my_scores[qr * BK + j] * scale;
            my_scores[qr * BK + j] = s;
            tile_max = max(tile_max, s);
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
        float updated = max(m, tile_max);
        float rescale = exp2(m - updated);
        float tile_sum = 0.0f;
        _Pragma("unroll")
        for (int j = kc; j < BK; j += 4) {
            float s = my_scores[qr * BK + j];
            float e = s > -1e19f ? exp2(s - updated) : 0.0f;
            my_prob[qr * BK + j] = half(e);
            tile_sum += e;
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
        l = l * rescale + tile_sum;
        m = updated;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (int half_d = 0; half_d < 2; ++half_d) {
            _Pragma("unroll")
            for (int d = 0; d < 4; ++d) {
                auto acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                _Pragma("unroll")
                for (int j = 0; j < 4; ++j) {
                    simdgroup_half8x8 pp, vv;
                    simdgroup_load(pp, my_prob + j * 8, BK);
                    simdgroup_load(vv, vs + j * 8 * D + (half_d * 4 + d) * 8, D);
                    simdgroup_multiply_accumulate(acc, pp, vv, acc);
                }
                simdgroup_store(acc, my_scores + d * 8, 32);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("unroll")
            for (int c = 0; c < 8; ++c) {
                run[half_d * 8 + c] = run[half_d * 8 + c] * rescale + my_scores[qr * 32 + kc + c * 4];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int token = q_base + sg * 8 + qr;
    if (token < p.seq) {
        const float inv_l = 1.0f / max(l, 1e-20f);
        device half* dst = out + (unit * p.seq + token) * p.d + h0;
        _Pragma("unroll")
        for (int c = 0; c < 16; ++c) dst[kc + c * 4] = half(run[c] * inv_l);
    }
}
