// SPDX-License-Identifier: MIT
// One decoder step of Florence-2 as one persistent kernel, for devices that can hold a block on every
// SM. The launches of the separate kernels leave memory idle between them. Here the weights of the next
// layer arrive in L2 while the current one computes. Compiled behind tf_transformer_dec_cuda.cuh, whose
// kernels still filter the logits and choose the tokens.
#pragma once

#define FL_STEP_STRING_(...) #__VA_ARGS__
#define FL_STEP_STRING(...) FL_STEP_STRING_(__VA_ARGS__)

// A BF12 matrix: sign and mantissa bytes, exponent codes, and the entries kept as FP16 per row.
#define FL_STEP_TYPES \
struct FlStepMat { const unsigned char* sm; const unsigned int *ex, *esc_off, *esc; const float* bias; unsigned int exp_bm1, rows; }; \
struct FlStepLayer { FlStepMat mat[6]; const float *norm_w[3], *norm_b[3]; void *k, *v; const void *xk, *xv; }; \
struct FlStepParams { \
    FlStepLayer layer[6];  /* in the parameters, because constant memory can be indexed */ \
    FlStepMat lm; \
    const void* tokens; \
    const float *positions, *norm_w, *norm_b; \
    float *x, *xn, *q, *act, *part, *moments, *logits; \
    int layers, D, H, ffn, max_ctx; \
    float eps, scale; \
};

// Threads of a block for one beam and for up to three. With 128 the unpacking of the weights held memory
// back. More beams need more registers for each thread, so their blocks are smaller.
constexpr int kFlStepThreads[2] = {384, 256};

FL_STEP_TYPES
constexpr char kFlStepTypes[] = FL_STEP_STRING(FL_STEP_TYPES);

constexpr char kFlStepKernels[] = R"CUDA(
#define FL_MAX_UNITS 16   // most ranges the encoder keys of a head are split into
#define FL_LOGIT_ROWS 4   // rows of the logit matrix that a warp asks for in each phase of the last layer

// Phases that read what another block wrote are separated by this barrier: `arrived` counts blocks, and
// the last one to leave the step wraps it back to zero.
__device__ __forceinline__ void fl_grid_sync(unsigned int* arrived, unsigned int& target) {
    __syncthreads();
    target += gridDim.x;
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(arrived, 1u);
        while (*(volatile unsigned int*)arrived < target) {}
        __threadfence();
    }
    __syncthreads();
}

// The rows [lo, hi) of N that this warp owns in every matrix with N rows. A block has W warps.
struct FlRows { int lo, hi; };
template <int W>
__device__ __forceinline__ FlRows fl_share(unsigned int N) {
    const unsigned int warps = gridDim.x * W, warp = blockIdx.x * W + (threadIdx.x >> 5);
    return {(int)(N * warp / warps), (int)(N * (warp + 1) / warps)};
}

// Asks for cache lines [from, to) of `w` in L2 without waiting for them.
__device__ __forceinline__ void fl_prefetch(const void* w, int from, int to) {
    const char* at = reinterpret_cast<const char*>(reinterpret_cast<uint64_t>(w) & ~127ULL);
    for (int i = from + (int)(threadIdx.x & 31); i < to; i += 32) asm volatile("prefetch.global.L2 [%0];" :: "l"(at + (size_t)i * 128));
}

// The part [from, to) / of of this warp's rows, in both planes
__device__ __forceinline__ void fl_ahead(const FlStepMat& m, int K, FlRows rows, int from, int to, int of) {
    const int lines = (rows.hi - rows.lo) * (K / 256);
    fl_prefetch(m.sm + (size_t)rows.lo * K, lines * 2 * from / of, lines * 2 * to / of);
    fl_prefetch(m.ex + (size_t)rows.lo * (K / 8), lines * from / of, lines * to / of);
}

// xs[b] = load(b, k) for K channels of B beams, normalised if there is a gain.
template <int W, int B, class Load>
__device__ __forceinline__ void fl_stage(Load load, int K, const float* gain, const float* bias, float eps, float* xs) {
    __shared__ float part[W][2 * B];
    const int tid = (int)threadIdx.x;
    float sum[2 * B];
#pragma unroll
    for (int b = 0; b < 2 * B; ++b) sum[b] = 0.0f;
    for (int k = tid * 4; k < K; k += 128 * W) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float4 v = load(b, k);
            *reinterpret_cast<float4*>(xs + b * K + k) = v;
            sum[b] += v.x + v.y + v.z + v.w;
            sum[B + b] += tf_dot4(v, v);
        }
    }
    if (gain) {
#pragma unroll
        for (int b = 0; b < 2 * B; ++b) {
            sum[b] = warp_sum(sum[b]);
            if ((tid & 31) == 0) part[tid >> 5][b] = sum[b];
        }
        __syncthreads();
#pragma unroll
        for (int b = 0; b < 2 * B; ++b) {
            sum[b] = 0.0f;
#pragma unroll
            for (int i = 0; i < W; ++i) sum[b] += part[i][b];
            sum[b] /= (float)K;
        }
        for (int k = tid * 4; k < K; k += 128 * W) {
            const float4 g = *reinterpret_cast<const float4*>(gain + k), o = *reinterpret_cast<const float4*>(bias + k);
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float mean = sum[b], inv = rsqrtf(fmaxf(sum[B + b] - mean * mean, 0.0f) + eps);
                float4* at = reinterpret_cast<float4*>(xs + b * K + k);
                const float4 v = *at;
                *at = make_float4(fmaf((v.x - mean) * inv, g.x, o.x), fmaf((v.y - mean) * inv, g.y, o.y),
                                  fmaf((v.z - mean) * inv, g.z, o.z), fmaf((v.w - mean) * inv, g.w, o.w));
            }
        }
    }
    __syncthreads();
}

// Two BF12 weights as FP16 values: exponent codes 1 to 15 fit the exponent of FP16, so all weights of a
// matrix are off by the same power of two, which fl_rows applies to the sums. Zero stays zero.
// `sm` holds the two bytes 16 bits apart, `e0` and `e1` the codes shifted to bits 10 and 26.
__device__ __forceinline__ float2 fl_pair(unsigned int sm, unsigned int e0, unsigned int e1) {
    const unsigned int h = ((sm << 8) & 0x80008000u) | ((sm << 3) & 0x03F803F8u) | (e0 & 0x3C00u) | (e1 & 0x3C000000u);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

// put(r, b, W[r] . xs[b]) for R rows from r0. All loads of a round are issued before the first is used.
template <int R, int B, class Put>
__device__ __forceinline__ void fl_rows(const FlStepMat& m, int K, const float* xs, int r0, Put put) {
    const int lane = (int)(threadIdx.x & 31);
    const unsigned char* sm = m.sm + (size_t)r0 * K + lane * 8;
    const unsigned int* ex = m.ex + (size_t)r0 * (K / 8) + lane;
    unsigned int esc[R + 1];
    float acc[R][B];
#pragma unroll
    for (int r = 0; r <= R; ++r) esc[r] = tf_ld_cs_u32(m.esc_off + r0 + r);
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) acc[r][b] = 0.0f;
    for (int base = 0; base < K; base += 768) {
        uint2 u[3][R];
        unsigned int e[3][R];
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                u[j][r] = tf_ld_cs_u2(sm + r * K + base + 256 * j);
                e[j][r] = tf_ld_cs_u32(ex + (r * K + base + 256 * j) / 8);
            }
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            float4 lo[B], hi[B];
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float4* x = reinterpret_cast<const float4*>(xs + b * K + base + 256 * j + lane * 8);
                lo[b] = x[0];
                hi[b] = x[1];
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const unsigned int c = e[j][r];
                const float2 w0 = fl_pair(__byte_perm(u[j][r].x, 0u, 0x4140u), c << 10, c << 22);
                const float2 w1 = fl_pair(__byte_perm(u[j][r].x, 0u, 0x4342u), c << 2, c << 14);
                const float2 w2 = fl_pair(__byte_perm(u[j][r].y, 0u, 0x4140u), c >> 6, c << 6);
                const float2 w3 = fl_pair(__byte_perm(u[j][r].y, 0u, 0x4342u), c >> 14, c >> 2);
#pragma unroll
                for (int b = 0; b < B; ++b)
                    acc[r][b] += tf_dot4(make_float4(w0.x, w0.y, w1.x, w1.y), lo[b]) + tf_dot4(make_float4(w2.x, w2.y, w3.x, w3.y), hi[b]);
            }
        }
    }
    const float unit = __uint_as_float((m.exp_bm1 + 15u) << 23);
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int b = 0; b < B; ++b) acc[r][b] *= unit;
        for (unsigned int i = esc[r] + lane; i < esc[r + 1]; i += 32) {
            const unsigned int kv = m.esc[i];
            const float w = tf_unpack_half4_u2(make_uint2(kv & 0xFFFFu, 0u)).x;
#pragma unroll
            for (int b = 0; b < B; ++b) acc[r][b] = fmaf(w, xs[b * K + (kv >> 16)], acc[r][b]);
        }
#pragma unroll
        for (int b = 0; b < B; ++b) acc[r][b] = warp_sum(acc[r][b]);
    }
    // Lane r stores row r. One branch for all rows, so that their loads do not wait for each other.
    float mine[B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        mine[b] = acc[0][b];
#pragma unroll
        for (int r = 1; r < R; ++r) mine[b] = lane == r ? acc[r][b] : mine[b];
    }
    if (lane < R) put(r0 + lane, mine);
}

template <int R, int B, class Put>
__device__ __forceinline__ void fl_last_rows(const FlStepMat& m, int K, const float* xs, int r0, int rows, Put put) {
    if (rows == R) fl_rows<R, B>(m, K, xs, r0, put);
    else if constexpr (R > 1) fl_last_rows<R - 1, B>(m, K, xs, r0, rows, put);
}

// The last round takes up to seven rows, so that a warp never waits for a round of one or two.
template <int B, class Put>
__device__ __forceinline__ void fl_matmul(const FlStepMat& m, int K, FlRows rows, const float* xs, Put put) {
    int lo = rows.lo;
    const int hi = rows.hi;
    for (; hi - lo > 7; lo += 4) {
        fl_ahead(m, K, {min(lo + 8, hi), min(lo + 12, hi)}, 0, 1, 1);
        fl_rows<4, B>(m, K, xs, lo, put);
    }
    fl_last_rows<7, B>(m, K, xs, lo, hi - lo, put);
}

// Keys [first, first + per) of one head for G queries. A lane holds 8 channels of one key, and each of
// the key streams of the block keeps its own running maximum, merged at the end. `at(t)` is the
// position of key t in the caches.
template <int W, int G, class At>
__device__ __forceinline__ void fl_attend(const float* const* query, const __half* K, const __half* V, At at, int first, int per, int keys,
                                          float scale, float* smem, float* const* out, float2* const* moments) {
    constexpr int AHEAD = 4, STREAMS = 4 * W;   // keys per lane loaded together
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, c = (lane & 7) * 8, last = min(keys, first + per);
    float4 q[G][2], acc[G][2];
    float m[G], mass[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float4* src = reinterpret_cast<const float4*>(query[g] + c);
        q[g][0] = make_float4(src[0].x * scale, src[0].y * scale, src[0].z * scale, src[0].w * scale);
        q[g][1] = make_float4(src[1].x * scale, src[1].y * scale, src[1].z * scale, src[1].w * scale);
        acc[g][0] = acc[g][1] = make_float4(0.f, 0.f, 0.f, 0.f);
        m[g] = -INFINITY;
        mass[g] = 0.0f;
    }
    for (int j = first + 4 * warp + (lane >> 3); j < first + per; j += STREAMS * AHEAD) {
        uint4 ku[AHEAD], vu[AHEAD];
#pragma unroll
        for (int t = 0; t < AHEAD; ++t) {
            const size_t key = at(min(j + STREAMS * t, keys - 1)) * 64 + c;
            ku[t] = *reinterpret_cast<const uint4*>(K + key);
            vu[t] = *reinterpret_cast<const uint4*>(V + key);
        }
#pragma unroll
        for (int t = 0; t < AHEAD; ++t) {
            const bool live = j + STREAMS * t < last;
            const float4 k0 = tf_unpack_half4_u2(make_uint2(ku[t].x, ku[t].y)), k1 = tf_unpack_half4_u2(make_uint2(ku[t].z, ku[t].w));
            const float4 v0 = tf_unpack_half4_u2(make_uint2(vu[t].x, vu[t].y)), v1 = tf_unpack_half4_u2(make_uint2(vu[t].z, vu[t].w));
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float s = tf_dot4(q[g][0], k0) + tf_dot4(q[g][1], k1);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                s += __shfl_xor_sync(0xffffffffu, s, 4);
                if (s == INFINITY) s = 3.402823466e38f;
                if (!live) s = -INFINITY;
                const float top = fmaxf(m[g], s), decay = m[g] == top ? 1.0f : tf_ex2_ftz(m[g] - top);
                const float w = s == -INFINITY ? 0.0f : tf_ex2_ftz(s - top);
                m[g] = top;
                mass[g] = mass[g] * decay + w;
                acc[g][0] = make_float4(acc[g][0].x * decay + w * v0.x, acc[g][0].y * decay + w * v0.y, acc[g][0].z * decay + w * v0.z, acc[g][0].w * decay + w * v0.w);
                acc[g][1] = make_float4(acc[g][1].x * decay + w * v1.x, acc[g][1].y * decay + w * v1.y, acc[g][1].z * decay + w * v1.z, acc[g][1].w * decay + w * v1.w);
            }
        }
    }
    // smem: per warp and query 64 sums, then maximum and mass
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float top = fmaxf(m[g], __shfl_xor_sync(0xffffffffu, m[g], 8));
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 16));
        const float w = m[g] == -INFINITY ? 0.0f : tf_ex2_ftz(m[g] - top);
        float a[9] = {acc[g][0].x, acc[g][0].y, acc[g][0].z, acc[g][0].w, acc[g][1].x, acc[g][1].y, acc[g][1].z, acc[g][1].w, mass[g]};
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            a[i] *= w;
            a[i] += __shfl_xor_sync(0xffffffffu, a[i], 8);
            a[i] += __shfl_xor_sync(0xffffffffu, a[i], 16);
        }
        float* dst = smem + (warp * G + g) * 66;
        if (lane < 8) {
#pragma unroll
            for (int i = 0; i < 8; ++i) dst[c + i] = a[i];
        }
        if (lane == 0) { dst[64] = top; dst[65] = a[8]; }
    }
    __syncthreads();
    for (int e = tid; e < G * 64; e += 32 * W) {
        const int g = e / 64, d = e % 64;
        float top = -INFINITY, sum = 0.0f, total = 0.0f;
#pragma unroll
        for (int i = 0; i < W; ++i) top = fmaxf(top, smem[(i * G + g) * 66 + 64]);
#pragma unroll
        for (int i = 0; i < W; ++i) {
            const float* a = smem + (i * G + g) * 66;
            const float w = a[64] == -INFINITY ? 0.0f : tf_ex2_ftz(a[64] - top);
            sum += w * a[d];
            total += w * a[65];
        }
        out[g][d] = sum;
        if (d == 0) *moments[g] = make_float2(top, total);
    }
}

template <int W, int B>
__device__ __forceinline__ void fl_step(const DecState* st, unsigned int* arrived, const FlStepParams& p)
{
    if (st->done) return;
    __shared__ __align__(16) float xs[B * 3072];
    const int D = p.D, H = p.H, pos = st->pos, enc_len = st->enc_len, active = st->active_beams, block = (int)blockIdx.x;
    const int8_t (*map)[MAX_DEC_CTX] = st->kv_map[st->ping];
    const int most = min(FL_MAX_UNITS, (int)gridDim.x / H), per = (enc_len + most * 16 - 1) / (most * 16) * 16;
    const int units = (enc_len + per - 1) / per;
    unsigned int target = 0;
    const FlRows own_d = fl_share<W>(D), own_q = fl_share<W>(3 * D), own_f = fl_share<W>(p.ffn), own_v = fl_share<W>(p.lm.rows);

    auto partial = [&](int unit, int b, int h) { return p.part + ((size_t)(unit * B + b) * H + h) * 64; };
    auto moment = [&](int unit, int b, int h) { return reinterpret_cast<float2*>(p.moments) + (b * H + h) * FL_MAX_UNITS + unit; };
    const float *gain = p.norm_w, *offset = p.norm_b;
    // Memory should never idle, nor hold a burst that delays the reads of the current phase. Each of the
    // eight phases of a layer therefore asks for an eighth of what the next layer reads. After the logits
    // the first phases of the next step are asked for, which arrive while the token is chosen.
    bool last = false;
    int l = 0, kind = 0;
    auto ahead = [&](int phase, const FlStepLayer& next) {
        if (last && kind < 6) {
            const int row = min(own_v.lo + phase * FL_LOGIT_ROWS, own_v.hi);
            fl_ahead(p.lm, D, {row, min(row + FL_LOGIT_ROWS, own_v.hi)}, 0, 1, 1);
            return;
        }
        // Sizes of the six matrices in units of D * D / 4 weights: 56 in all, seven for each phase
        constexpr int size[6] = {12, 4, 4, 4, 16, 16}, start[6] = {0, 12, 16, 20, 24, 40};
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int from = max(phase * 7 - start[i], 0), to = min(phase * 7 + 7 - start[i], size[i]);
            if (from < to) fl_ahead(next.mat[i], i == 5 ? p.ffn : D, i == 0 ? own_q : i == 4 ? own_f : own_d, from, to, size[i]);
        }
    };

    // Kinds: 0 self query, key, value; 1 self output; 2 cross query; 3 cross output; 4, 5 the MLP; 6 logits
    for (;;) {
        if (kind == 0) last = l + 1 == p.layers;
        const FlStepLayer& L = p.layer[l];
        const FlStepMat& m = kind == 6 ? p.lm : L.mat[kind];
        const int K = kind == 5 ? p.ffn : D;
        const bool norm = kind % 2 == 0;
        int ranges = 1;
        if (kind == 1 || kind == 3) {
            // The attention that feeds this product. The past of a beam lies in the rows of its ancestors.
            if (kind == 1) {
                const int h = block % H, b = block / H;
                if (b < active) {
                    const float* query[1] = {p.q + b * D + h * 64};
                    float* out[1] = {partial(0, b, h)};
                    float2* moments[1] = {moment(0, b, h)};
                    auto at = [&](int t) {
                        const int row = t < pos ? map[b][t] : b;
                        return ((size_t)min((unsigned)row, (unsigned)(MAX_BEAMS - 1)) * H + h) * p.max_ctx + t;
                    };
                    fl_attend<W, 1>(query, (const __half*)L.k, (const __half*)L.v, at, 0, (pos + 16) / 16 * 16, pos + 1, p.scale, xs, out, moments);
                }
            } else {
                ranges = units;
                const int h = block / units, unit = block % units;
                if (h < H) {
                    const float* query[B];
                    float* out[B];
                    float2* moments[B];
#pragma unroll
                    for (int b = 0; b < B; ++b) {
                        query[b] = p.q + b * D + h * 64;
                        out[b] = partial(unit, b, h);
                        moments[b] = moment(unit, b, h);
                    }
                    auto at = [&](int t) { return (size_t)h * enc_len + t; };
                    fl_attend<W, B>(query, (const __half*)L.xk, (const __half*)L.xv, at, unit * per, per, enc_len, p.scale, xs, out, moments);
                }
            }
            ahead(kind == 1 ? 1 : 4, p.layer[last ? l : l + 1]);
            fl_grid_sync(arrived, target);
        }

        const __half* token[B];
#pragma unroll
        for (int b = 0; b < B; ++b) token[b] = reinterpret_cast<const __half*>(p.tokens) + (size_t)st->cur_tok[b] * D;
        const float* place = p.positions + (size_t)pos * D;
        fl_stage<W, B>([&](int b, int k) {
            if (kind == 5) return *reinterpret_cast<const float4*>(p.act + b * K + k);
            if (kind == 1 || kind == 3) {
                const int h = k / 64;
                float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
                float top = -INFINITY, mass = 0.0f;
                for (int unit = 0; unit < ranges; ++unit) top = fmaxf(top, moment(unit, b, h)->x);
                for (int unit = 0; unit < ranges; ++unit) {
                    const float2 ml = *moment(unit, b, h);
                    const float4 v = *reinterpret_cast<const float4*>(partial(unit, b, h) + k % 64);
                    const float w = ml.x == -INFINITY ? 0.0f : tf_ex2_ftz(ml.x - top);
                    sum = make_float4(sum.x + w * v.x, sum.y + w * v.y, sum.z + w * v.z, sum.w + w * v.w);
                    mass += w * ml.y;
                }
                const float inv = mass == 0.0f ? 0.0f : 1.0f / mass;
                return make_float4(sum.x * inv, sum.y * inv, sum.z * inv, sum.w * inv);
            }
            if (l == 0 && kind == 0) {
                const float4 t = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(token[b] + k)), s = *reinterpret_cast<const float4*>(place + k);
                return make_float4(t.x + s.x, t.y + s.y, t.z + s.z, t.w + s.w);
            }
            return *reinterpret_cast<const float4*>(p.x + b * D + k);
        }, K, norm ? gain : nullptr, offset, p.eps, xs);
        // The next product adds to the normalised row. A warp keeps the rows it will write there.
        if (norm && kind < 6)
            for (int r = own_d.lo + (int)(threadIdx.x & 31); r < own_d.hi; r += 32)
#pragma unroll
                for (int b = 0; b < B; ++b) p.xn[b * D + r] = xs[b * D + r];

        fl_matmul<B>(m, K, kind == 0 ? own_q : kind == 4 ? own_f : kind == 6 ? own_v : own_d, xs, [&](int r, const float* sums) {
            float v[B];
            const float bias = m.bias ? m.bias[r] : 0.0f;
#pragma unroll
            for (int b = 0; b < B; ++b) v[b] = sums[b] + bias;
            float* to = kind == 6 ? p.logits : kind == 4 ? p.act : kind % 2 ? p.x : p.q;
            const int width = kind == 6 ? (int)p.lm.rows : kind == 4 ? p.ffn : D;
            if (kind == 0 && r >= D) {
                const int c = (r - D) % D;
                __half* cache = reinterpret_cast<__half*>(r < 2 * D ? L.k : L.v);
#pragma unroll
                for (int b = 0; b < B; ++b) cache[((size_t)(b * H + c / 64) * p.max_ctx + pos) * 64 + c % 64] = __float2half(v[b]);
                return;
            }
            if (kind == 4) {
#pragma unroll
                for (int b = 0; b < B; ++b) v[b] = dec_gelu_exact(v[b]);
            } else if (!norm) {
                float before[B];
#pragma unroll
                for (int b = 0; b < B; ++b) before[b] = p.xn[b * D + r];
#pragma unroll
                for (int b = 0; b < B; ++b) v[b] += before[b];
            }
#pragma unroll
            for (int b = 0; b < B; ++b) to[(size_t)b * width + r] = v[b];
        });
        if (kind == 6) {
            for (int phase = 0; phase < 3; ++phase) ahead(phase, p.layer[0]);
            break;
        }
        ahead(kind == 0 ? 0 : kind < 3 ? kind + 1 : kind + 2, p.layer[last ? l : l + 1]);
        fl_grid_sync(arrived, target);
        if (!norm) {
            gain = L.norm_w[kind / 2];
            offset = L.norm_b[kind / 2];
        }
        if (++kind == 6 && !last) {
            kind = 0;
            ++l;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) atomicInc(arrived, target + gridDim.x - 1);
}

extern "C" __global__ void __launch_bounds__(384) fl_step_b1(const DecState* st, unsigned int* arrived, __grid_constant__ const FlStepParams p) { fl_step<12, 1>(st, arrived, p); }
extern "C" __global__ void __launch_bounds__(256) fl_step_b3(const DecState* st, unsigned int* arrived, __grid_constant__ const FlStepParams p) { fl_step<8, 3>(st, arrived, p); }
)CUDA";
