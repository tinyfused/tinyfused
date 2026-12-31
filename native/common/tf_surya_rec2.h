// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <string>

#define SURYA_REC_TYPES \
enum RecCode { RecPatch, RecGemm, RecLayerNorm, RecRmsNorm, RecCast, RecAdd, RecHalfAdd, \
               RecPartition, RecRestore, RecSwinAttn, RecPatchMerge, RecEmbed, RecGeGLU, \
               RecSplitQ, RecSplitKV, RecScatter, RecAttention, RecCastBias, RecLast }; \
struct RecOp { \
    int code, count, dst, x, r, w, b; \
    int rows, cols, inner, hq, hkv, dim, width, height, window, shift, cap, keys, flags, workspace, batch; \
    float alpha; \
};

SURYA_REC_TYPES
static_assert(sizeof(RecOp) == 92, "RecOp must match the native and Python layout");

// Counts cover all lines of a batch. A line plan always has a batch of one.
struct RecIo {
    int input, input_count, context, context_count, output, output_count, batch;
};
enum RecMode { RecLine, RecPrefill, RecStep };

inline bool rec_range(int offset, uint64_t bytes, size_t limit, unsigned alignment = 4) {
    return offset >= 0 && unsigned(offset) % alignment == 0 &&
           size_t(offset) <= limit && bytes <= limit - size_t(offset);
}

// `rows` counts the rows of one line. The lines of a batch follow each other.
inline int rec_rows(const RecOp& p) { return p.rows * p.batch; }

inline bool rec_split_attention(const RecOp& p) {
    return p.rows == 1 && p.dim == 64 && p.hq / p.hkv <= 16;
}

inline bool rec_valid(const RecOp& p, size_t arena, size_t weights, size_t zero) {
    const auto a = [&](int off, uint64_t bytes) { return rec_range(off, bytes, arena); };
    const auto w = [&](int off, uint64_t bytes) { return rec_range(off, bytes, weights, 256); };
    const auto params = [](int v) { return v > 0 && v <= 131072; };
    if (!params(p.rows) || !params(p.cols) || p.count <= 0 || p.batch < 1 || p.batch > 131072 / p.rows ||
        p.inner < 0 || p.inner > 131072 || !std::isfinite(p.alpha)) return false;
    const uint64_t B = p.batch, S = p.rows, M = B * S, N = p.cols, K = p.inner, C = p.count;
    switch (p.code) {
        case RecGemm:
            return K && (p.flags == 0 || p.flags == 1) && a(p.x, M * K * 2) &&
                   a(p.dst, M * N * (p.flags ? 4 : 2)) && w(p.w, N * K * 2);
        case RecLayerNorm:
        case RecRmsNorm:
            return M * N * 4 <= zero && a(p.x, M * N * 4) && a(p.dst, M * N * 2) &&
                   w(p.w, N * 4) && (p.code == RecRmsNorm || w(p.b, N * 4)) && p.alpha > 0;
        case RecCast:
        case RecCastBias:
            return a(p.x, C * 4) && a(p.dst, C * 2) &&
                   (p.code == RecCast || p.w == -1 || w(p.w, N * 4));
        case RecAdd:
        case RecHalfAdd:
            return a(p.x, C * (p.code == RecAdd ? 4 : 2)) && a(p.dst, C * 4) &&
                   (p.r == -1 || a(p.r, C * 4)) && (p.w == -1 || w(p.w, N * 4)) &&
                   (p.b == -1 || w(p.b, C * 4));
        case RecGeGLU:
            return a(p.x, C * 4) && a(p.dst, C * 2) && C == M * N;
        case RecEmbed:
            return K && C == M * N && w(p.w, K * N * 2) && a(p.dst, C * 4) &&
                   (p.x == -1 ? M <= K : a(p.x, M * 4));
        case RecLast:
            return C == B * N && a(p.x, M * N * 4) && a(p.dst, C * 4);
        case RecPatch:
            return B == 1 && params(p.width) && params(p.height) && p.window > 0 && p.window <= 16 &&
                   p.cap == (p.width + p.window - 1) / p.window &&
                   N == uint64_t(3 * p.window * p.window) && C == M * N &&
                   M == uint64_t(p.cap) * ((p.height + p.window - 1) / p.window) &&
                   a(p.x, uint64_t(3) * p.width * p.height * 4) && a(p.dst, C * 2);
        case RecPartition:
        case RecRestore:
        case RecPatchMerge: {
            if (B != 1 || !params(p.width) || !params(p.height) || p.window <= 0 || p.window > 16 ||
                p.shift < 0 || p.shift >= p.window) return false;
            const uint64_t live = uint64_t(p.width) * p.height * N;
            const uint64_t padded = uint64_t((p.width + p.window - 1) / p.window) *
                                    ((p.height + p.window - 1) / p.window) * p.window * p.window * N;
            if (p.code == RecPartition) return C == padded && a(p.x, live * 2) && a(p.dst, C * 2);
            if (p.code == RecRestore) return C == live && a(p.x, padded * 2) && a(p.dst, C * 2);
            return p.window == 2 && C == padded && a(p.x, live * 4) && a(p.dst, C * 4);
        }
        default: break;
    }
    if (!params(p.hq) || !params(p.hkv) || p.hq % p.hkv ||
        p.dim <= 0 || p.dim > 128 || p.hq > 128) return false;
    const uint64_t Q = uint64_t(p.hq) * p.dim, KV = uint64_t(p.hkv) * p.dim;
    switch (p.code) {
        case RecSwinAttn: {
            if (B != 1 || p.window < 1 || p.window > 16 || !params(p.width) || !params(p.height) ||
                p.shift < 0 || p.shift >= p.window) return false;
            const uint64_t rows = uint64_t(p.width) * p.height * p.window * p.window;
            const uint64_t rel = 2 * p.window - 1;
            return C == rows * p.hq && a(p.x, rows * (Q + 2 * KV) * 2) && a(p.dst, rows * Q * 2) &&
                   w(p.w, rel * rel * p.hq * 4);
        }
        case RecSplitQ:
            return C == M * Q && a(p.x, C * 2) && a(p.dst, C * 2);
        case RecSplitKV:
            return C == M * KV && a(p.x, C * 4) && a(p.dst, C * 2) && a(p.r, C * 2);
        case RecScatter:
            return params(p.cap) && p.dim % 2 == 0 && S <= uint64_t(p.cap) &&
                   C == M * (Q + 2 * KV) && a(p.x, C * 2) && a(p.dst, M * Q * 2) &&
                   a(p.r, B * p.cap * KV * 2) && a(p.b, B * p.cap * KV * 2);
        case RecAttention: {
            const bool split = rec_split_attention(p);
            const unsigned kv_alignment = split ? 16 : 4;
            return params(p.cap) && p.keys > 0 && p.keys <= p.cap &&
                   (!split || rec_range(p.workspace, B * p.hq * ((p.cap + 127ull) / 128 + 1) * 66 * 4,
                                        arena, 8)) &&
                   C == M * p.hq && a(p.x, M * Q * 2) && a(p.dst, M * Q * 2) &&
                   rec_range(p.r, B * p.cap * KV * 2, arena, kv_alignment) &&
                   rec_range(p.b, B * p.cap * KV * 2, arena, kv_alignment);
        }
        default: return false;
    }
}

inline bool rec_check_scratch(size_t bytes, size_t zero) {
    return bytes > 0 && bytes <= (1ull << 30) && zero > 0 && zero <= bytes;
}

inline bool rec_check_create(const char* path, const char* shader, size_t bytes, size_t zero,
                             int capacity, int vocab, std::string& error) {
    if (path && *path && shader && *shader && rec_check_scratch(bytes, zero) &&
        capacity > 0 && capacity <= 4096 && vocab > 0 && vocab <= 131072) return true;
    error = "Invalid Surya recognition weights, capacity, or workspace";
    return false;
}

inline bool rec_check_forward(int mode, const RecOp* plan, int count, const RecIo& io,
                              const void* input, const float* context, const float* output,
                              int capacity, int vocab, int position, int batch, size_t arena, size_t weights,
                              size_t zero, int& pos, std::string& error) {
    if (mode < RecLine || mode > RecStep || !plan || count <= 0 || count > 4096 || !input || !output ||
        io.input_count <= 0 || io.output_count <= 0 || io.context_count < 0 || io.batch < 1 ||
        !rec_range(io.input, uint64_t(io.input_count) * 4, arena) ||
        !rec_range(io.output, uint64_t(io.output_count) * 4, arena) ||
        (mode == RecPrefill ? (!context || io.context_count <= 0 ||
          !rec_range(io.context, uint64_t(io.context_count) * 4, arena)) : io.context_count != 0)) {
        error = "Invalid Surya recognition input or output";
        return false;
    }
    if (mode == RecStep && position == 0) { error = "Call Surya prefill before decode"; return false; }
    pos = mode == RecStep ? position : 0;
    if (mode == RecStep && io.batch != batch) { error = "Surya decode needs the lines of its prefill"; return false; }
    if (mode != RecLine) {
        if (io.input_count % io.batch) { error = "Unequal Surya prompts in a batch"; return false; }
        if (io.input_count / io.batch > capacity - pos) { error = "Surya KV capacity exceeded"; return false; }
        if (io.output_count != int64_t(vocab) * io.batch || (mode == RecStep && io.input_count != io.batch)) {
            error = "Invalid Surya token or logits shape"; return false;
        }
        const int* ids = static_cast<const int*>(input);
        for (int i = 0; i < io.input_count; ++i) {
            if (ids[i] < 0 || ids[i] >= vocab) { error = "Invalid Surya token ID"; return false; }
        }
    }
    for (int i = 0; i < count; ++i) {
        const RecOp& p = plan[i];
        if (!rec_valid(p, arena, weights, zero) ||
            (p.code == RecScatter && (pos > p.cap || p.rows > p.cap - pos)) ||
            (p.code == RecAttention && (p.flags & 1) && (pos > p.cap || p.rows > p.cap - pos))) {
            error = "Invalid Surya recognition operation " + std::to_string(i) + " (code " + std::to_string(p.code) + ")";
            return false;
        }
    }
    return true;
}

#define SURYA_REC_STRING_IMPL(...) #__VA_ARGS__
#define SURYA_REC_STRING(...) SURYA_REC_STRING_IMPL(__VA_ARGS__)

inline constexpr char kSuryaRecTypes[] = SURYA_REC_STRING(SURYA_REC_TYPES);

inline constexpr char kSuryaRecShaders[] = R"SR(
SR_FN float sr_gelu(float x) { return 0.5f * x * (1.0f + SR_ERF(x * 0.7071067811865475f)); }

SR_FN void sr_rows(SR_RW char* a, SR_RO char* w, RecOp p, int i) {
    if (i >= p.count) return;
    SR_RW half* yh = (SR_RW half*)(a + p.dst);
    SR_RO half* xh = (SR_RO half*)(a + (p.x < 0 ? 0 : p.x));
    SR_RW float* y = (SR_RW float*)(a + p.dst);
    SR_RO float* x = (SR_RO float*)xh;
    switch (p.code) {
        case RecPatch: {
            const int side = p.window, area = side * side;
            const int channel = i / area % 3, cell = i % area, row = i / (3 * area);
            const int sy = row / p.cap * side + cell / side, sx = row % p.cap * side + cell % side;
            yh[i] = half(sy < p.height && sx < p.width ? x[(channel * p.height + sy) * p.width + sx] : 0.0f);
            break;
        }
        case RecAdd:
        case RecHalfAdd: {
            float v = p.code == RecAdd ? x[i] : float(xh[i]);
            if (p.r >= 0) v += ((SR_RO float*)(a + p.r))[i];
            if (p.w >= 0) v += ((SR_RO float*)(w + p.w))[i % p.cols];
            if (p.b >= 0) v += ((SR_RO float*)(w + p.b))[i];
            y[i] = v;
            break;
        }
        case RecPartition: {
            const int s = p.window, n = s * s, row = i / p.cols, tile = row / n, t = row % n;
            const int nw = (p.width + s - 1) / s, nh = (p.height + s - 1) / s;
            const int sy = (tile / nw * s + t / s + p.shift) % (nh * s);
            const int sx = (tile % nw * s + t % s + p.shift) % (nw * s);
            yh[i] = sy < p.height && sx < p.width ? xh[(sy * p.width + sx) * p.cols + i % p.cols] : half(0);
            break;
        }
        case RecRestore: {
            const int s = p.window, row = i / p.cols;
            const int nw = (p.width + s - 1) / s, nh = (p.height + s - 1) / s;
            const int sy = (row / p.width + nh * s - p.shift) % (nh * s);
            const int sx = (row % p.width + nw * s - p.shift) % (nw * s);
            const int tile = (sy / s) * nw + sx / s, t = sy % s * s + sx % s;
            yh[i] = xh[(tile * s * s + t) * p.cols + i % p.cols];
            break;
        }
        case RecPatchMerge: {
            const int row = i / (4 * p.cols), corner = i / p.cols % 4, step = (p.width + 1) / 2;
            const int sy = 2 * (row / step) + corner % 2, sx = 2 * (row % step) + corner / 2;
            y[i] = sy < p.height && sx < p.width ? x[(sy * p.width + sx) * p.cols + i % p.cols] : 0.0f;
            break;
        }
        case RecCastBias: {
            const float value = x[i] + (p.w < 0 ? 0.0f : ((SR_RO float*)(w + p.w))[i % p.cols]);
            yh[i] = half(p.flags ? sr_gelu(value) : value);
            break;
        }
        case RecEmbed: {
            const int row = i / p.cols;
            const int token = p.x < 0 ? row : ((SR_RO int*)x)[row];
            y[i] = token >= 0 && token < p.inner
                ? float(((SR_RO half*)(w + p.w))[token * p.cols + i % p.cols]) : 0.0f;
            break;
        }
        case RecGeGLU: {
            const int j = 2 * p.cols * (i / p.cols) + i % p.cols;
            const float g = float(xh[j]);
            yh[i] = half(SR_GELU_TANH(g) * float(xh[j + p.cols]));
            break;
        }
        case RecSplitQ: {
            const int d = i % p.dim, row = i / p.dim % p.rows, query = i / (p.rows * p.dim);
            const int line = query / p.hq, head = query % p.hq;
            yh[i] = xh[((line * p.rows + row) * p.hq + head) * p.dim + d];
            break;
        }
        case RecSplitKV: {
            const int kw = p.hkv * p.dim, d = i % p.dim, row = i / p.dim % p.rows;
            const int slot = i / (p.rows * p.dim), line = slot / p.hkv, head = slot % p.hkv;
            const int j = (line * p.rows + row) * 2 * kw + head * p.dim + d;
            yh[i] = xh[j];
            ((SR_RW half*)(a + p.r))[i] = xh[j + kw];
            break;
        }
        case RecLast:
            y[i] = x[((i / p.cols + 1) * p.rows - 1) * p.cols + i % p.cols];
            break;
    }
}

SR_FN int sr_region(int t, int window, int shift, bool last) {
    return last ? (t < window - shift ? 1 : 2) : 0;
}

SR_FN bool sr_nan_bits(unsigned int bits) {
    return (bits & 0x7fffffffu) > 0x7f800000u;
}

// A SIMD group cooperates on the channels of one query/head. Four lane-local
// accumulators cover 32..128 channels, including the 80-wide learned encoder.
SR_FN void sr_attention(SR_RW char* a, SR_RO char* w, RecOp p, int query, int lane, int pos, int split, int chunks) {
    const bool swin = p.code == RecSwinAttn;
    const bool causal = !swin && (p.flags & 1);
    const int d = p.dim, head = query % p.hq, line = query / p.hq / p.rows, row = query / p.hq % p.rows;
    const int kv = swin ? head % p.hkv : head / (p.hq / p.hkv);
    const int area = p.window * p.window, tile = swin ? row / area : 0, t = swin ? row % area : 0;
    const int stride = swin ? (p.hq + 2 * p.hkv) * d : d;
    const int keys = swin ? area : (causal ? pos + row + 1 : p.keys);
    const int qb = swin ? row * stride + head * d : ((line * p.hq + head) * p.rows + row) * d;
    SR_RO half* q = (SR_RO half*)(a + p.x);
    SR_RO half* k = swin ? q + (tile * area * stride + (p.hq + kv) * d)
                        : (SR_RO half*)(a + p.r) + (line * p.hkv + kv) * p.cap * d;
    SR_RO half* v = swin ? k + p.hkv * d : (SR_RO half*)(a + p.b) + (line * p.hkv + kv) * p.cap * d;
    SR_RO float* rel = (SR_RO float*)(w + (swin ? p.w : 0));
    const bool last_x = swin && tile % p.width + 1 == p.width;
    const bool last_y = swin && tile / p.width + 1 == p.height;
    const int wx = swin ? t % p.window : 0, wy = swin ? t / p.window : 0;
    const int rx = sr_region(wx, p.window, p.shift, last_x);
    const int ry = sr_region(wy, p.window, p.shift, last_y);
    float qr[4], acc[4] = {0, 0, 0, 0}, peak = -SR_INF, den = 0;
    for (int j = 0; j < 4; ++j) {
        const int c = lane + 32 * j;
        qr[j] = c < d ? float(q[qb + c]) : 0.0f;
    }
    const int first = split < 0 ? 0 : split * 128;
    const int end = split < 0 ? keys : min(keys, first + 128);
    for (int s = first; s < end; ++s) {
        float dot = 0;
        for (int j = 0; j < 4; ++j) {
            const int c = lane + 32 * j;
            if (c < d) dot = fma(qr[j], float(k[s * stride + c]), dot);
        }
        float score = SR_SUM(dot) * p.alpha;
        if (swin) {
            const int kx = s % p.window, ky = s / p.window;
            const int ix = wx - kx + p.window - 1, iy = wy - ky + p.window - 1;
            score += rel[(iy * (2 * p.window - 1) + ix) * p.hq + head];
            if (p.shift && (rx != sr_region(kx, p.window, p.shift, last_x) ||
                            ry != sr_region(ky, p.window, p.shift, last_y))) score -= 100.0f;
        }
        // Match the CUDA split score policy even when shader fast math is on.
        const unsigned int bits = SR_BITS(score);
        if (sr_nan_bits(bits)) { den = score; break; }
        if (bits == 0x7f800000u) score = 3.402823466e38f;
        const float next = SR_MAX(peak, score);
        const float decay = den == 0.0f ? 0.0f : SR_EXP(peak - next);
        const float mass = bits == 0xff800000u ? 0.0f : SR_EXP(score - next);
        for (int j = 0; j < 4; ++j) {
            const int c = lane + 32 * j;
            if (c < d) acc[j] = fma(acc[j], decay, mass * float(v[s * stride + c]));
        }
        den = fma(den, decay, mass);
        peak = next;
    }
    if (split >= 0) {
        SR_RW float* out = (SR_RW float*)(a + p.workspace) + (query * chunks + split) * (d + 2);
        for (int j = 0; j < 4; ++j) {
            const int c = lane + 32 * j;
            if (c < d) out[c] = acc[j];
        }
        if (lane == 0) { out[d] = peak; out[d + 1] = den; }
        return;
    }
    SR_RW half* y = (SR_RW half*)(a + p.dst) + query * d;
    for (int j = 0; j < 4; ++j) {
        const int c = lane + 32 * j;
        if (c < d) y[c] = half(den == 0 ? 0.0f : acc[j] / den);
    }
}
)SR";
