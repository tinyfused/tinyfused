// SPDX-License-Identifier: MIT
// tinyfused reusable bare-Metal 1D Convolution, Vocoder & BiLSTM kernel suite
// Designed to power Kokoro-82M (ISTFTNet + AdainResBlk1d + BiLSTM), Piper VITS (HiFi-GAN),
// and general 1D audio/waveform models with ZERO framework overhead.
//
// Assumes tf_metal_common.metal is prepended (provides EPI at function_constant(0), tf_tanh, tf_sigmoid, tf_silu).

constant int CEPI_STORE_F32     = 0; // out[t,c] = y
constant int CEPI_RESIDUAL_F32  = 1; // out[t,c] += y               (Kokoro & Piper HiFi-GAN ResBlock)
constant int CEPI_SC_SCALE_F32  = 2; // out[t,c] = (y + skip) * sc  (AdainResBlk1d * rsqrt(2))
constant int CEPI_STORE_F16     = 3; // out_f16[t,c] = half(y)
constant int CEPI_ACC_SCALE     = 4; // out[t,c] += y * sc          (MRF 1/3 sum across parallel ResBlocks)
constant int CEPI_RB_SKIP_LRELU = 5; // out[t,c] = y + skip[t,c]; aux_f16[t,c] = half(lrelu(out, sc))
constant int CEPI_RB_SKIP_ACC   = 6; // out[t,c] += y + skip[t,c]   (Fused MRF accumulate for k_idx > 0)
constant int CEPI_RB_SKIP_STORE = 7; // out[t,c]  = y + skip[t,c]   (Fused MRF init for k_idx == 0)

struct Conv1dParams {
    int T;
    int C_in_pad;  // multiple of 32
    int C_out;
    int K_sz;
    int dilation;
    int pad;
    float scale;
};

// =========================================================================
// Products and convolutions with streamed weights
// The weights of 32 output columns lie together in the order in which a simdgroup needs them:
// [C_out/32][C_in/32][K][4 x 8 inputs][4 x 8 outputs][8 inputs][8 outputs], padded with zeros.
// =========================================================================
inline int tf_pad32(int c) { return (c + 31) & ~31; }

// FP32 rows that one simdgroup accumulates, in blocks of 8 (tfmetal::float_tile_rows): Apple9 GPUs are
// fastest with one block, older ones with three.
constant int TF_FLOAT_BLOCKS = TF_HAS_BF16 ? 1 : 3;

// acc[m, n] += sum over K taps and 32 input columns of a[k * tap + m * stride + c] * w. Returns the end of the weights it read.
template <typename M, int TM, typename A, typename W>
inline W tf_products(thread simdgroup_float8x8 (&acc)[TM][4], A a, int stride, int tap, W w, int K) {
    for (int k = 0; k < K; ++k) {
        for (int c = 0; c < 32; c += 8, w += 256) {
            M b[4];
            _Pragma("unroll")
            for (int n = 0; n < 4; ++n) simdgroup_load(b[n], w + n * 64, 8);
            _Pragma("unroll")
            for (int i = 0; i < TM; ++i) {
                M x;
                simdgroup_load(x, a + k * tap + i * 8 * stride + c, stride);
                _Pragma("unroll")
                for (int n = 0; n < 4; ++n) simdgroup_multiply_accumulate(acc[i][n], x, b[n], acc[i][n]);
            }
        }
    }
    return w;
}

template <int TM>
inline void tf_clear(thread simdgroup_float8x8 (&acc)[TM][4]) {
    for (int i = 0; i < TM; ++i)
        for (int n = 0; n < 4; ++n) acc[i][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
}

// Eight rows of 32 columns. Afterwards lane l owns the columns 4 * (l % 8) of the rows l / 8 and l / 8 + 4.
inline void tf_store_rows(thread simdgroup_float8x8 (&acc)[4], threadgroup float4* out) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int n = 0; n < 4; ++n) simdgroup_store(acc[n], (threadgroup float*)out + n * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Copies rows [t0, t0 + rows) and columns [c0, c0 + cols) of X[T, C]. Everything outside X is zero.
template <typename V4, typename X4>
inline void tf_load_rows(X4 X, threadgroup V4* sA, int t0, int rows, int T, int C, int c0, int cols, int tid, int threads) {
    int cols4 = cols >> 2;
    for (int i = tid; i < rows * cols4; i += threads) {
        int t = t0 + i / cols4, c = c0 + i % cols4 * 4;
        sA[i] = (t >= 0 && t < T && c < C) ? X[(t * C + c) >> 2] : V4(0);
    }
}

// Inputs are read without bounds checks: zeros must lie before row 0 and behind the last row. A kernel that
// writes such an input adds TF_ZERO_ROWS rows of zeros.
constant int TF_ZERO_ROWS = 64;

inline float4 tf_snake(float4 x, float4 alpha) {
    float4 s = sin(alpha * x);
    return fma(s * s, 1.0f / (alpha + 1e-9f), x);
}

inline float4 tf_lrelu(float4 x, float slope) { return select(x * slope, x, x >= 0.0f); }

struct TfConvParams { int T, C_in, C_out, K, dilation, stride, pad, skip, add, end; float slope; int groups, plane, zeros; };

// The products of the rows from t0 and the columns [n0, n0 + 32), zeros behind the last row
template <typename M, typename V>
inline void tf_conv_products(thread simdgroup_float8x8 (&acc)[TF_FLOAT_BLOCKS][4], device const V* A, device const V* W,
                        constant TfConvParams& p, int t0, int n0) {
    tf_clear(acc);
    if (t0 >= p.T) return;
    device const V* w = W + n0 * tf_pad32(p.C_in) * p.K;
    device const V* a = A + (t0 * p.stride - p.pad) * p.C_in;
    for (int c0 = 0; c0 < p.C_in; c0 += 32) w = tf_products<M>(acc, a + c0, p.stride * p.C_in, p.dilation * p.C_in, w, p.K);
}

constant int TF_END_STORE = 0; // out = y
constant int TF_END_SNAKE = 1; // out = y, A = snake(y) for the next step
constant int TF_END_MEAN  = 2; // A = lrelu(y / 3), the mean of three blocks, for the next upsampling
constant int TF_END_ACT   = 3; // A = snake(y)

constant int TF_END_STATS = 4; // out = y, A = statistics of the tile (tf_toom_conv_f32 only)

// The rest of a ResBlock convolution for row t: y += (skip ? X : 0) + (add ? out : 0), then one of TF_END_*. Returns y.
inline float4 tf_conv_finish(float4 y, int t, int c4, constant TfConvParams& p, device const float4* alpha,
                           device const float4* X, device float4* A, device float4* out) {
    int at = t * (p.C_out / 4) + c4;
    if (t >= p.T) {
        if (p.end != TF_END_STORE && p.end != TF_END_STATS && t < p.T + TF_ZERO_ROWS) A[at] = float4(0.0f);
        return 0.0f;
    }
    if (p.skip) y += X[at];
    if (p.add) y += out[at];
    if (p.end == TF_END_STORE || p.end == TF_END_SNAKE || p.end == TF_END_STATS) out[at] = y;
    if (p.end == TF_END_SNAKE || p.end == TF_END_ACT) A[at] = tf_snake(y, alpha[c4]);
    if (p.end == TF_END_MEAN) A[at] = tf_lrelu(y * (1.0f / 3.0f), p.slope);
    return y;
}

kernel void tf_residual_conv_f32(
    device const float* B [[buffer(0)]],      // [T, C_in]
    device const float* W [[buffer(1)]],
    device const float4* bias [[buffer(2)]],
    device const float4* alpha [[buffer(3)]], // of the Snake behind it
    device float4* A [[buffer(4)]],           // [T, C_out]
    constant TfConvParams& p [[buffer(5)]],
    device const float4* X [[buffer(6)]],     // [T, C_out]
    device float4* out [[buffer(7)]],         // [T, C_out], may be X
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 rows[64];
    simdgroup_float8x8 acc[TF_FLOAT_BLOCKS][4];
    int t0 = int(tgid.y) * TF_FLOAT_BLOCKS * 8, n0 = int(tgid.x) * 32, l4 = int(lane & 7), c4 = n0 / 4 + l4;
    tf_conv_products<simdgroup_float8x8>(acc, B, W, p, t0, n0);
    for (int i = 0; i < TF_FLOAT_BLOCKS; ++i) {
        tf_store_rows(acc[i], rows);
        for (int r = int(lane >> 3); r < 8; r += 4)
            tf_conv_finish(rows[r * 8 + l4] + bias[c4], t0 + i * 8 + r, c4, p, alpha, X, A, out);
    }
}

// The same with the Toom-Cook method: 7 products give the 4 output rows t, t + d, t + 2d, t + 3d for 4 taps
// (d: dilation), where the direct form takes 16. Input, weights and output are polynomials with these rows or
// taps as coefficients, evaluated at the points 0, 1, -1, 1/2, -1/2, 2 and infinity. K taps are `groups` times four.
// Row u of the transformed input belongs to the output rows from tf_toom_row(u) on.
constant float TF_TOOM_IN[7][7] = {
    {1.0f / 5, -1.0f / 10, -1.0f, 1.0f / 2, 4.0f / 5, -2.0f / 5, 0.0f},
    {0.0f, -2.0f / 9, -1.0f / 9, 1.0f, 4.0f / 9, -4.0f / 9, 0.0f},
    {0.0f, 1.0f / 6, -1.0f / 4, -7.0f / 12, 1.0f, -1.0f / 3, 0.0f},
    {0.0f, 1.0f / 2, 3.0f / 4, -1.0f, -3.0f / 4, 1.0f / 2, 0.0f},
    {0.0f, -2.0f / 5, 1.0f, 0.0f, -1.0f, 2.0f / 5, 0.0f},
    {0.0f, 1.0f / 5, 0.0f, -1.0f, 0.0f, 4.0f / 5, 0.0f},
    {0.0f, -1.0f / 5, 1.0f / 10, 1.0f, -1.0f / 2, -4.0f / 5, 2.0f / 5}};
constant float TF_TOOM_OUT[4][7] = {
    {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f},
    {0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 2.0f, 0.0f},
    {0.0f, 1.0f, 1.0f, 0.25f, 0.25f, 4.0f, 0.0f},
    {0.0f, 1.0f, -1.0f, 0.125f, -0.125f, 8.0f, 1.0f}};

inline int tf_toom_row(int u, int dilation) { return (u / dilation) * 4 * dilation + u % dilation; }

// Grid: [C / 4, transformed rows]
kernel void tf_toom_input_f32(
    device const float4* B [[buffer(0)]],     // [T, C]
    device float4* V [[buffer(1)]],           // [7, plane, C]
    constant TfConvParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x), u = int(gid.y), C4 = p.C_in / 4, t = tf_toom_row(u, p.dilation) - p.pad;
    float4 x[7];
    _Pragma("unroll")
    for (int i = 0; i < 7; ++i) x[i] = B[min(t + i * p.dilation, p.T) * C4 + c4]; // row T is zero
    _Pragma("unroll")
    for (int f = 0; f < 7; ++f) {
        float4 v = 0.0f;
        _Pragma("unroll")
        for (int i = 0; i < 7; ++i) v = fma(x[i], TF_TOOM_IN[f][i], v);
        V[(f * p.plane + u) * C4 + c4] = v;
    }
}

// Threadgroup: 8 * BLOCKS transformed rows, 32 output columns, one simdgroup per point
template <int BLOCKS>
[[max_total_threads_per_threadgroup(224)]]
kernel void tf_toom_conv_f32(
    device const float* V [[buffer(0)]],
    device const float* W [[buffer(1)]],      // one stream per point
    device const float4* bias [[buffer(2)]],
    device const float4* alpha [[buffer(3)]],
    device float4* A [[buffer(4)]],
    constant TfConvParams& p [[buffer(5)]],
    device const float4* X [[buffer(6)]],
    device float4* out [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int ROWS = BLOCKS * 8;
    threadgroup float4 points[7 * ROWS * 8];
    int u0 = int(tgid.y) * ROWS, n0 = int(tgid.x) * 32, C = p.C_out;
    device const float* w = W + (int(sg) * C + n0) * C * p.groups;
    device const float* v = V + (int(sg) * p.plane + u0) * C;
    simdgroup_float8x8 acc[BLOCKS][4];
    tf_clear(acc);
    for (int c0 = 0; c0 < C; c0 += 32) w = tf_products<simdgroup_float8x8>(acc, v + c0, C, p.dilation * C, w, p.groups);
    for (int i = 0; i < BLOCKS; ++i) tf_store_rows(acc[i], points + (int(sg) * ROWS + i * 8) * 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < ROWS * 8; i += 224) {
        int t = tf_toom_row(u0 + i / 8, p.dilation), c4 = n0 / 4 + i % 8;
        float4 y[7];
        _Pragma("unroll")
        for (int f = 0; f < 7; ++f) y[f] = points[f * ROWS * 8 + i];
        _Pragma("unroll")
        for (int j = 0; j < 4; ++j) {
            float4 sum = bias[c4];
            _Pragma("unroll")
            for (int f = 0; f < 7; ++f) sum = fma(y[f], TF_TOOM_OUT[j][f], sum);
            sum = tf_conv_finish(sum, t + j * p.dilation, c4, p, alpha, X, A, out);
            if (p.end == TF_END_STATS) points[j * ROWS * 8 + i] = sum; // only this thread has read it
        }
    }
    if (p.end != TF_END_STATS) return;

    // A[tile][mean, sum of squared distances to it, rows][C / 4]. A simdgroup: four lanes for each of 8 columns.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    int c4 = int(tid & 7), rows = 0;
    float4 total = 0.0f, squares = 0.0f;
    for (int i = int(tid >> 3); i < 4 * ROWS; i += 4) {
        if (tf_toom_row(u0 + i % ROWS, p.dilation) + i / ROWS * p.dilation >= p.T) continue;
        total += points[i * 8 + c4];
        ++rows;
    }
    total += simd_shuffle_xor(total, 8);
    total += simd_shuffle_xor(total, 16);
    rows += simd_shuffle_xor(rows, 8);
    rows += simd_shuffle_xor(rows, 16);
    float4 mean = total / float(max(rows, 1));
    for (int i = int(tid >> 3); i < 4 * ROWS; i += 4) {
        if (tf_toom_row(u0 + i % ROWS, p.dilation) + i / ROWS * p.dilation >= p.T) continue;
        float4 d = points[i * 8 + c4] - mean;
        squares = fma(d, d, squares);
    }
    squares += simd_shuffle_xor(squares, 8);
    squares += simd_shuffle_xor(squares, 16);
    if (tid >= 8) return;
    device float4* stats = A + (int(tgid.y) * 3) * (C / 4) + n0 / 4 + c4;
    stats[0] = mean;
    stats[C / 4] = squares;
    stats[C / 2] = float4(float(rows));
}

template [[host_name("tf_toom_conv_f32_2")]] kernel void tf_toom_conv_f32<2>(device const float*, device const float*, device const float4*, device const float4*, device float4*, constant TfConvParams&, device const float4*, device float4*, uint2, uint, uint);
template [[host_name("tf_toom_conv_f32_3")]] kernel void tf_toom_conv_f32<3>(device const float*, device const float*, device const float4*, device const float4*, device float4*, constant TfConvParams&, device const float4*, device float4*, uint2, uint, uint);

// =========================================================================
// 1. SHARED-MEMORY SLIDING-WINDOW SIMDGROUP_MATRIX DILATED CONV1D (FP16 or FP32 -> FP32)
//    Layout: X[T, C_in_pad], W[K_sz, C_out, C_in_pad], both fp16 or both fp32, bias[C_out] fp32
//    ZERO im2col DRAM buffer! Loads receptive-field tile sA[(BM + (K-1)*d) x 32]
//    ONCE per C_in block and reuses it across ALL K_sz taps in threadgroup SRAM!
//    Dynamic threadgroup(0) allocates exact sA size: span * BK * sizeof(T).
//    - STRIDE = BK (32 halfs = 64B): 20% smaller SRAM for higher core occupancy.
//    - USE_PIPE=1: zero-extra-live-reg software-pipelined W[ki+1] prefetch behind MMAs.
//    - Streams a_m per im row to keep live register footprint minimal.
//    - Horizontal coalesced epilogue: 32 lanes write contiguous 128B cache lines (TN==4).
// =========================================================================
template <typename T, int BM, int BN, int BK, int SG_M, int SG_N, int USE_PIPE>
kernel void tf_conv1d_sg(
    device const T* X [[buffer(0)]],
    device const T* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device void* out [[buffer(3)]],
    device const float* skip [[buffer(4)]],
    constant Conv1dParams& p [[buffer(5)]],
    device half* aux_f16 [[buffer(6)]],
    threadgroup T* sA [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    constexpr int TPG = SG_M * SG_N * 32;
    constexpr int TM = (BM / SG_M) / 8;
    constexpr int TN = (BN / SG_N) / 8;
    constexpr int STRIDE = BK; // 32 halfs = 64 bytes (20% smaller SRAM, full speed on Apple Silicon)
    constexpr int PER_U4 = 16 / int(sizeof(T)); // elements in one 16-byte load
    constexpr int ROW_SHIFT = sizeof(T) == 2 ? 2 : 3; // log2 of the loads per row
    constexpr int B_U4 = BN * (BK / PER_U4);
    constexpr int B_ITERS = B_U4 / TPG;

    alignas(16) threadgroup T sB[BN * STRIDE];

    int t0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    if (t0 >= p.T || n0 >= p.C_out) return;

    int sg_m = int(sgid) / SG_N;
    int sg_n = int(sgid) % SG_N;
    uint lane = tid & 31;

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll")
    for (int im = 0; im < TM; ++im)
        _Pragma("unroll")
        for (int in = 0; in < TN; ++in)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int span = BM + (p.K_sz - 1) * p.dilation;
    int a_u4 = span * (BK / PER_U4); // 4 uint4 (32 halfs) per row — 16-byte aligned!
    int t_base = t0 - p.pad;
    size_t w_tap_stride = (size_t)p.C_out * (size_t)p.C_in_pad;
    bool full_t = (t_base >= 0 && t_base + span <= p.T);
    bool full_n = (n0 + BN <= p.C_out);

    for (int c0 = 0; c0 < p.C_in_pad; c0 += BK) {
        // Load input receptive field tile ONCE for all K_sz taps (16-byte uint4 = half8 loads)!
        if (full_t) {
            device const T* Xb = X + (size_t)t_base * p.C_in_pad + c0;
            for (int idx = int(tid); idx < a_u4; idx += TPG) {
                int r = idx >> ROW_SHIFT;
                int c8 = (idx & (BK / PER_U4 - 1)) * PER_U4;
                *(threadgroup uint4*)(sA + r * STRIDE + c8) =
                    *(device const uint4*)(Xb + (size_t)r * p.C_in_pad + c8);
            }
        } else {
            for (int idx = int(tid); idx < a_u4; idx += TPG) {
                int r = idx >> ROW_SHIFT;
                int c8 = (idx & (BK / PER_U4 - 1)) * PER_U4;
                int gt = t_base + r;
                *(threadgroup uint4*)(sA + r * STRIDE + c8) =
                    (gt >= 0 && gt < p.T)
                        ? *(device const uint4*)(X + (size_t)gt * p.C_in_pad + c0 + c8)
                        : uint4(0);
            }
        }

        if (USE_PIPE) {
            // Single sB + register-pipelined prefetch of W[ki+1] behind MMAs (zero extra live addr regs!)
            uint4 w_next[B_ITERS];
            device const T* W0 = W + c0;
            _Pragma("unroll")
            for (int bi = 0; bi < B_ITERS; ++bi) {
                int idx = int(tid) + bi * TPG;
                int r = idx >> ROW_SHIFT;
                int c8 = (idx & (BK / PER_U4 - 1)) * PER_U4;
                int gn = n0 + r;
                *(threadgroup uint4*)(sB + r * STRIDE + c8) =
                    (full_n || gn < p.C_out)
                        ? *(device const uint4*)(W0 + (size_t)gn * p.C_in_pad + c8)
                        : uint4(0);
            }
            for (int ki = 0; ki < p.K_sz; ++ki) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ki + 1 < p.K_sz) {
                    device const T* Wn = W + (size_t)(ki + 1) * w_tap_stride + c0;
                    _Pragma("unroll")
                    for (int bi = 0; bi < B_ITERS; ++bi) {
                        int idx = int(tid) + bi * TPG;
                        int r = idx >> ROW_SHIFT;
                        int c8 = (idx & (BK / PER_U4 - 1)) * PER_U4;
                        int gn = n0 + r;
                        w_next[bi] = (full_n || gn < p.C_out)
                            ? *(device const uint4*)(Wn + (size_t)gn * p.C_in_pad + c8)
                            : uint4(0);
                    }
                }
                int a_row_off = ki * p.dilation;
                _Pragma("unroll")
                for (int kk = 0; kk < BK; kk += 8) {
                    simdgroup_matrix<T, 8, 8> b[TN];
                    _Pragma("unroll")
                    for (int in = 0; in < TN; ++in)
                        simdgroup_load(b[in], sB + ((sg_n * TN + in) * 8) * STRIDE + kk, STRIDE, 0, true);
                    _Pragma("unroll")
                    for (int im = 0; im < TM; ++im) {
                        simdgroup_matrix<T, 8, 8> a_m;
                        simdgroup_load(a_m, sA + (a_row_off + (sg_m * TM + im) * 8) * STRIDE + kk, STRIDE);
                        _Pragma("unroll")
                        for (int in = 0; in < TN; ++in)
                            simdgroup_multiply_accumulate(acc[im][in], a_m, b[in], acc[im][in]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ki + 1 < p.K_sz) {
                    _Pragma("unroll")
                    for (int bi = 0; bi < B_ITERS; ++bi) {
                        int idx = int(tid) + bi * TPG;
                        int r = idx >> ROW_SHIFT;
                        int c8 = (idx & (BK / PER_U4 - 1)) * PER_U4;
                        *(threadgroup uint4*)(sB + r * STRIDE + c8) = w_next[bi];
                    }
                }
            }
        } else {
            for (int ki = 0; ki < p.K_sz; ++ki) {
                device const T* Wk = W + (size_t)ki * w_tap_stride + c0;
                _Pragma("unroll")
                for (int bi = 0; bi < B_ITERS; ++bi) {
                    int idx = int(tid) + bi * TPG;
                    int r = idx >> ROW_SHIFT;
                    int c8 = (idx & (BK / PER_U4 - 1)) * PER_U4;
                    int gn = n0 + r;
                    *(threadgroup uint4*)(sB + r * STRIDE + c8) =
                        (full_n || gn < p.C_out)
                            ? *(device const uint4*)(Wk + (size_t)gn * p.C_in_pad + c8)
                            : uint4(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                int a_row_off = ki * p.dilation;
                _Pragma("unroll")
                for (int kk = 0; kk < BK; kk += 8) {
                    simdgroup_matrix<T, 8, 8> b[TN];
                    _Pragma("unroll")
                    for (int in = 0; in < TN; ++in)
                        simdgroup_load(b[in], sB + ((sg_n * TN + in) * 8) * STRIDE + kk, STRIDE, 0, true);
                    _Pragma("unroll")
                    for (int im = 0; im < TM; ++im) {
                        simdgroup_matrix<T, 8, 8> a_m;
                        simdgroup_load(a_m, sA + (a_row_off + (sg_m * TM + im) * 8) * STRIDE + kk, STRIDE);
                        _Pragma("unroll")
                        for (int in = 0; in < TN; ++in)
                            simdgroup_multiply_accumulate(acc[im][in], a_m, b[in], acc[im][in]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Horizontal coalesced epilogue staging (full 128B cache-line writes when TN==4, 64B when TN==2!)
    constexpr int SG_W = TN * 8;
    constexpr int EPI_BYTES = SG_M * SG_N * 8 * SG_W * 4;
    threadgroup float* sOut = (sizeof(sB) >= EPI_BYTES)
        ? (threadgroup float*)sB
        : (threadgroup float*)sA;
    threadgroup float* myOut = sOut + sgid * (8 * SG_W);

    if (TN == 4) {
        int gn = n0 + sg_n * 32 + int(lane);
        bool gn_ok = (gn < p.C_out);
        float b_val = gn_ok ? bias[gn] : 0.0f;
        for (int im = 0; im < TM; ++im) {
            int rm = t0 + (sg_m * TM + im) * 8;
            _Pragma("unroll")
            for (int in = 0; in < 4; ++in) {
                simdgroup_store(acc[im][in], myOut + in * 8, 32);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int r_max = gn_ok ? min(8, p.T - rm) : 0;
            for (int r = 0; r < r_max; ++r) {
                float y = myOut[r * 32 + lane] + b_val;
                size_t oi = (size_t)(rm + r) * p.C_out + gn;
                if (EPI == CEPI_RESIDUAL_F32) {
                    ((device float*)out)[oi] += y;
                } else if (EPI == CEPI_SC_SCALE_F32) {
                    ((device float*)out)[oi] = (y + skip[oi]) * p.scale;
                } else if (EPI == CEPI_STORE_F16) {
                    ((device half*)out)[oi] = half(y);
                } else if (EPI == CEPI_ACC_SCALE) {
                    ((device float*)out)[oi] += y * p.scale;
                } else if (EPI == CEPI_RB_SKIP_LRELU) {
                    float rv = y + skip[oi];
                    ((device float*)out)[oi] = rv;
                    aux_f16[oi] = half((rv >= 0.0f) ? rv : (rv * p.scale));
                } else if (EPI == CEPI_RB_SKIP_ACC) {
                    ((device float*)out)[oi] += y + skip[oi];
                } else if (EPI == CEPI_RB_SKIP_STORE) {
                    ((device float*)out)[oi] = y + skip[oi];
                } else {
                    ((device float*)out)[oi] = y;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        int c16 = int(lane & 15);
        int r_sub = int(lane >> 4);
        int gn = n0 + sg_n * 16 + c16;
        bool gn_ok = (gn < p.C_out);
        float b_val = gn_ok ? bias[gn] : 0.0f;
        for (int im = 0; im < TM; ++im) {
            int rm = t0 + (sg_m * TM + im) * 8;
            _Pragma("unroll")
            for (int in = 0; in < TN; ++in) {
                simdgroup_store(acc[im][in], myOut + in * 8, SG_W);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int r0 = 0; gn_ok && r0 < 8; r0 += 2) {
                int r = r0 + r_sub;
                int gt = rm + r;
                if (gt >= p.T) continue;
                float y = myOut[r * SG_W + c16] + b_val;
                size_t oi = (size_t)gt * p.C_out + gn;
                if (EPI == CEPI_RESIDUAL_F32) {
                    ((device float*)out)[oi] += y;
                } else if (EPI == CEPI_SC_SCALE_F32) {
                    ((device float*)out)[oi] = (y + skip[oi]) * p.scale;
                } else if (EPI == CEPI_STORE_F16) {
                    ((device half*)out)[oi] = half(y);
                } else if (EPI == CEPI_ACC_SCALE) {
                    ((device float*)out)[oi] += y * p.scale;
                } else if (EPI == CEPI_RB_SKIP_LRELU) {
                    float rv = y + skip[oi];
                    ((device float*)out)[oi] = rv;
                    aux_f16[oi] = half((rv >= 0.0f) ? rv : (rv * p.scale));
                } else if (EPI == CEPI_RB_SKIP_ACC) {
                    ((device float*)out)[oi] += y + skip[oi];
                } else if (EPI == CEPI_RB_SKIP_STORE) {
                    ((device float*)out)[oi] = y + skip[oi];
                } else {
                    ((device float*)out)[oi] = y;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("tf_conv1d_sg_f16_64x128")]] kernel void tf_conv1d_sg<half, 64, 128, 32, 2, 4, 1>(device const half*, device const half*, device const float*, device void*, device const float*, constant Conv1dParams&, device half*, threadgroup half*, uint2, uint, uint);
template [[host_name("tf_conv1d_sg_f16_64x64")]]  kernel void tf_conv1d_sg<half, 64,  64, 32, 2, 2, 1>(device const half*, device const half*, device const float*, device void*, device const float*, constant Conv1dParams&, device half*, threadgroup half*, uint2, uint, uint);
template [[host_name("tf_conv1d_sg_f16_64x32")]]  kernel void tf_conv1d_sg<half, 64,  32, 32, 2, 2, 1>(device const half*, device const half*, device const float*, device void*, device const float*, constant Conv1dParams&, device half*, threadgroup half*, uint2, uint, uint);
template [[host_name("tf_conv1d_sg_f16_128x32")]] kernel void tf_conv1d_sg<half, 128, 32, 32, 4, 1, 1>(device const half*, device const half*, device const float*, device void*, device const float*, constant Conv1dParams&, device half*, threadgroup half*, uint2, uint, uint);
template [[host_name("tf_conv1d_sg_f16_32x64")]]  kernel void tf_conv1d_sg<half, 32,  64, 32, 2, 2, 0>(device const half*, device const half*, device const float*, device void*, device const float*, constant Conv1dParams&, device half*, threadgroup half*, uint2, uint, uint);
template [[host_name("tf_conv1d_sg_f16_32x32")]]  kernel void tf_conv1d_sg<half, 32,  32, 32, 2, 2, 0>(device const half*, device const half*, device const float*, device void*, device const float*, constant Conv1dParams&, device half*, threadgroup half*, uint2, uint, uint);
template [[host_name("tf_conv1d_sg_f32_32x64")]]  kernel void tf_conv1d_sg<float, 32,  64, 32, 2, 2, 0>(device const float*, device const float*, device const float*, device void*, device const float*, constant Conv1dParams&, device half*, threadgroup float*, uint2, uint, uint);
template [[host_name("tf_conv1d_sg_f32_32x32")]]  kernel void tf_conv1d_sg<float, 32,  32, 32, 2, 2, 0>(device const float*, device const float*, device const float*, device void*, device const float*, constant Conv1dParams&, device half*, threadgroup float*, uint2, uint, uint);

// =========================================================================
// 1B. ZERO-IM2COL FUSED POLYPHASE CONVTRANSPOSE1D (K == 2*stride, pad == stride/2)
//     Eliminates MPS polyphase GEMM buffer + col2im + LeakyReLU round-trips!
//     For each phase r = tgid.z (0..stride-1) and block q0..q0+BM-1 (q in [0..T_in]):
//       t_raw = q * stride + r - pad = X[q] * W[r]^T + X[q-1] * W[r + stride]^T + bias
//     Only 2 weight taps per phase, loaded together into sB[0]/sB[1] with 1 barrier per BK!
//     Optionally adds src (Kokoro) and writes fused LeakyReLU -> FP16 (Piper)!
// =========================================================================
struct ConvTransposeSgParams {
    int T_in, T_out_raw, T_out_final, C_in, C_out, stride, pad;
    int reflect_left_1, add_src, write_lrelu_f16;
    float lrelu_slope;
};

template <typename T, int BM, int BN, int BK, int SG_M, int SG_N>
kernel void tf_conv_transpose1d_sg(
    device const T* X [[buffer(0)]],        // [T_in, C_in] (C_in % 32 == 0)
    device const T* W [[buffer(1)]],        // [2*stride, C_out, C_in]
    device const float* bias [[buffer(2)]],    // [C_out] fp32
    device const float* src [[buffer(3)]],     // optional [T_out_final, C_out] fp32
    device float* out [[buffer(4)]],           // [T_out_final, C_out] fp32
    device half* out_f16 [[buffer(5)]],        // optional [T_out_final, C_out] fp16
    constant ConvTransposeSgParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    constexpr int TPG = SG_M * SG_N * 32;
    constexpr int TM = (BM / SG_M) / 8;
    constexpr int TN = (BN / SG_N) / 8; // always 4 for instantiated tiles (32 lanes = 128B coalesced)
    constexpr int STRIDE = BK;          // 32 halfs = 64B
    constexpr int PER_U4 = 16 / int(sizeof(T));
    constexpr int ROW_SHIFT = sizeof(T) == 2 ? 2 : 3;
    constexpr int A_U4 = (BM + 1) * (BK / PER_U4);
    constexpr int B_U4 = BN * (BK / PER_U4);

    alignas(16) threadgroup T sA[(BM + 1) * STRIDE];
    alignas(16) threadgroup T sB[2 * BN * STRIDE];
    threadgroup T* sB0 = sB;
    threadgroup T* sB1 = sB + BN * STRIDE;

    int q0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    int r  = int(tgid.z);
    if (q0 > p.T_in || n0 >= p.C_out || r >= p.stride) return;

    int sg_m = int(sgid) / SG_N;
    int sg_n = int(sgid) % SG_N;
    uint lane = tid & 31;

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll")
    for (int im = 0; im < TM; ++im)
        _Pragma("unroll")
        for (int in = 0; in < TN; ++in)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    size_t w_tap_stride = (size_t)p.C_out * (size_t)p.C_in;
    device const T* W0_tap = W + (size_t)r * w_tap_stride;
    device const T* W1_tap = W + (size_t)(r + p.stride) * w_tap_stride;
    bool full_q = (q0 >= 1 && q0 + BM <= p.T_in);
    bool full_n = (n0 + BN <= p.C_out);

    for (int c0 = 0; c0 < p.C_in; c0 += BK) {
        // Load sA[0..BM] corresponding to input rows (q0 - 1) .. (q0 + BM - 1)
        if (full_q) {
            device const T* Xb = X + (size_t)(q0 - 1) * p.C_in + c0;
            for (int idx = int(tid); idx < A_U4; idx += TPG) {
                int row = idx >> ROW_SHIFT;
                int c8 = (idx & (BK / PER_U4 - 1)) * PER_U4;
                *(threadgroup uint4*)(sA + row * STRIDE + c8) =
                    *(device const uint4*)(Xb + (size_t)row * p.C_in + c8);
            }
        } else {
            for (int idx = int(tid); idx < A_U4; idx += TPG) {
                int row = idx >> ROW_SHIFT;
                int c8 = (idx & (BK / PER_U4 - 1)) * PER_U4;
                int gi = q0 - 1 + row;
                *(threadgroup uint4*)(sA + row * STRIDE + c8) =
                    (gi >= 0 && gi < p.T_in)
                        ? *(device const uint4*)(X + (size_t)gi * p.C_in + c0 + c8)
                        : uint4(0);
            }
        }

        // Load BOTH weight taps (k0 = r, k1 = r + stride) before ONE barrier!
        for (int idx = int(tid); idx < B_U4; idx += TPG) {
            int row = idx >> ROW_SHIFT;
            int c8 = (idx & (BK / PER_U4 - 1)) * PER_U4;
            int gn = n0 + row;
            if (full_n || gn < p.C_out) {
                size_t woff = (size_t)gn * p.C_in + c0 + c8;
                *(threadgroup uint4*)(sB0 + row * STRIDE + c8) = *(device const uint4*)(W0_tap + woff);
                *(threadgroup uint4*)(sB1 + row * STRIDE + c8) = *(device const uint4*)(W1_tap + woff);
            } else {
                *(threadgroup uint4*)(sB0 + row * STRIDE + c8) = uint4(0);
                *(threadgroup uint4*)(sB1 + row * STRIDE + c8) = uint4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Tap 0 (i = q -> sA[1..BM], W[r]) + Tap 1 (i = q - 1 -> sA[0..BM-1], W[r + stride])
        _Pragma("unroll")
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<T, 8, 8> b0[TN], b1[TN];
            _Pragma("unroll")
            for (int in = 0; in < TN; ++in) {
                int b_off = ((sg_n * TN + in) * 8) * STRIDE + kk;
                simdgroup_load(b0[in], sB0 + b_off, STRIDE, 0, true);
                simdgroup_load(b1[in], sB1 + b_off, STRIDE, 0, true);
            }
            _Pragma("unroll")
            for (int im = 0; im < TM; ++im) {
                int m_row = (sg_m * TM + im) * 8;
                simdgroup_matrix<T, 8, 8> a0, a1;
                simdgroup_load(a0, sA + (m_row + 1) * STRIDE + kk, STRIDE);
                simdgroup_load(a1, sA + m_row * STRIDE + kk, STRIDE);
                _Pragma("unroll")
                for (int in = 0; in < TN; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], a0, b0[in], acc[im][in]);
                    simdgroup_multiply_accumulate(acc[im][in], a1, b1[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Coalesced horizontal epilogue (32 lanes = 128B full cache line per output row!)
    // sB has 2*BN*64B >= 4096B contiguous for all instantiated tiles (BN >= 32).
    threadgroup float* myOut = ((threadgroup float*)sB) + sgid * 256;
    int gn = n0 + sg_n * 32 + int(lane);
    bool gn_ok = (gn < p.C_out);
    float b_val = gn_ok ? bias[gn] : 0.0f;

    for (int im = 0; im < TM; ++im) {
        int rm = q0 + (sg_m * TM + im) * 8;
        _Pragma("unroll")
        for (int in = 0; in < 4; ++in) {
            simdgroup_store(acc[im][in], myOut + in * 8, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int row = 0; gn_ok && row < 8; ++row) {
            int q = rm + row;
            int t_raw = q * p.stride + r - p.pad;
            if (t_raw < 0 || t_raw >= p.T_out_raw) continue;
            float y = myOut[row * 32 + lane] + b_val;
            if (!p.reflect_left_1) {
                size_t oi = (size_t)t_raw * p.C_out + gn;
                float v = p.add_src ? (y + src[oi]) : y;
                out[oi] = v;
                if (p.write_lrelu_f16) {
                    out_f16[oi] = half((v >= 0.0f) ? v : (v * p.lrelu_slope));
                }
            } else {
                size_t oi = (size_t)(t_raw + 1) * p.C_out + gn;
                float v = p.add_src ? (y + src[oi]) : y;
                out[oi] = v;
                if (p.write_lrelu_f16) {
                    out_f16[oi] = half((v >= 0.0f) ? v : (v * p.lrelu_slope));
                }
                if (t_raw == 1) {
                    float v0 = p.add_src ? (y + src[gn]) : y;
                    out[gn] = v0;
                    if (p.write_lrelu_f16) {
                        out_f16[gn] = half((v0 >= 0.0f) ? v0 : (v0 * p.lrelu_slope));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("tf_conv_transpose1d_sg_f16_64x64")]]  kernel void tf_conv_transpose1d_sg<half, 64,  64, 32, 2, 2>(device const half*, device const half*, device const float*, device const float*, device float*, device half*, constant ConvTransposeSgParams&, uint3, uint, uint);
template [[host_name("tf_conv_transpose1d_sg_f16_32x64")]]  kernel void tf_conv_transpose1d_sg<half, 32,  64, 32, 2, 2>(device const half*, device const half*, device const float*, device const float*, device float*, device half*, constant ConvTransposeSgParams&, uint3, uint, uint);
template [[host_name("tf_conv_transpose1d_sg_f16_128x32")]] kernel void tf_conv_transpose1d_sg<half, 128, 32, 32, 4, 1>(device const half*, device const half*, device const float*, device const float*, device float*, device half*, constant ConvTransposeSgParams&, uint3, uint, uint);
template [[host_name("tf_conv_transpose1d_sg_f32_32x64")]]  kernel void tf_conv_transpose1d_sg<float, 32,  64, 32, 2, 2>(device const float*, device const float*, device const float*, device const float*, device float*, device half*, constant ConvTransposeSgParams&, uint3, uint, uint);

// =========================================================================
// 2. GENERAL FP32 STRIDED / SMALL-CHANNEL CONV1D + PURE-FP32 SIMDGROUP_FLOAT8X8 VARIANT
//    Used for noise_convs[0] (22->256, k=12, s=6), noise_convs[1] (22->128, k=1),
//    conv_post (128->22, k=7), F0_conv/N_conv (1->1, k=3, s=2), F0_proj/N_proj.
// =========================================================================
struct StridedConvParams {
    int T_in, T_out, C_in, C_out, K_sz, stride, pad, dilation;
};

kernel void tf_conv1d_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],    // [K_sz, C_out, C_in]
    device const float* bias [[buffer(2)]], // [C_out]
    device float* out [[buffer(3)]],        // [T_out, C_out]
    constant StridedConvParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int co = int(gid.x);
    int to = int(gid.y);
    if (co >= p.C_out || to >= p.T_out) return;
    float acc = bias[co];
    int t_start = to * p.stride - p.pad;
    size_t w_k_stride = (size_t)p.C_out * p.C_in;
    for (int ki = 0; ki < p.K_sz; ++ki) {
        int ti = t_start + ki * p.dilation;
        if (ti < 0 || ti >= p.T_in) continue;
        device const float* xp = X + (size_t)ti * p.C_in;
        device const float* wp = W + (size_t)ki * w_k_stride + (size_t)co * p.C_in;
        for (int ci = 0; ci < p.C_in; ++ci) {
            acc = fma(xp[ci], wp[ci], acc);
        }
    }
    out[(size_t)to * p.C_out + co] = acc;
}

// Pure IEEE FP32 simdgroup_float8x8 strided Conv1d for small C_in <= 24 (e.g. Kokoro noise_convs[0..1]!)
// Grid: (ceil(C_out / 64), ceil(T_out / 32), 1), TG: (128, 1, 1) -> 9.2 KB SRAM (3 TGs/core!)
kernel void tf_conv1d_strided_sg_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],    // [K_sz, C_out, C_in]
    device const float* bias [[buffer(2)]], // [C_out]
    device float* out [[buffer(3)]],        // [T_out, C_out]
    constant StridedConvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    constexpr int BM = 32, BN = 64, BK = 24;
    constexpr int TPG = 128;
    constexpr int TM = 2, TN = 4;

    alignas(16) threadgroup float sA[BM * BK]; // 3,072 B
    alignas(16) threadgroup float sB[BN * BK]; // 6,144 B (total 9,216 B < 16 KB!)

    int t0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    if (t0 >= p.T_out || n0 >= p.C_out) return;

    int sg_m = int(sgid) >> 1;
    int sg_n = int(sgid) & 1;
    uint lane = tid & 31;

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll")
    for (int im = 0; im < TM; ++im)
        _Pragma("unroll")
        for (int in = 0; in < TN; ++in)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    size_t w_k_stride = (size_t)p.C_out * (size_t)p.C_in;

    for (int ki = 0; ki < p.K_sz; ++ki) {
        // Load sA[32, 24] (768 floats / 128 threads = 6 floats/thread)
        int k_off = ki * p.dilation - p.pad;
        _Pragma("unroll")
        for (int j = 0; j < 6; ++j) {
            int idx = int(tid) + j * TPG;
            int r = idx / BK;
            int c = idx - r * BK;
            int to = t0 + r;
            int ti = to * p.stride + k_off;
            sA[idx] = (to < p.T_out && ti >= 0 && ti < p.T_in && c < p.C_in)
                ? X[(size_t)ti * p.C_in + c]
                : 0.0f;
        }
        // Load sB[64, 24] (1536 floats / 128 threads = 12 floats/thread)
        device const float* Wk = W + (size_t)ki * w_k_stride;
        _Pragma("unroll")
        for (int j = 0; j < 12; ++j) {
            int idx = int(tid) + j * TPG;
            int r = idx / BK;
            int c = idx - r * BK;
            int gn = n0 + r;
            sB[idx] = (gn < p.C_out && c < p.C_in)
                ? Wk[(size_t)gn * p.C_in + c]
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 b[TN];
            _Pragma("unroll")
            for (int in = 0; in < TN; ++in)
                simdgroup_load(b[in], sB + ((sg_n * TN + in) * 8) * BK + kk, BK, 0, true);
            _Pragma("unroll")
            for (int im = 0; im < TM; ++im) {
                simdgroup_float8x8 a_m;
                simdgroup_load(a_m, sA + ((sg_m * TM + im) * 8) * BK + kk, BK);
                _Pragma("unroll")
                for (int in = 0; in < TN; ++in)
                    simdgroup_multiply_accumulate(acc[im][in], a_m, b[in], acc[im][in]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Coalesced 128B epilogue reusing sB (6144B >= 4096B)
    threadgroup float* myOut = sB + sgid * 256;
    int gn = n0 + sg_n * 32 + int(lane);
    bool gn_ok = (gn < p.C_out);
    float b_val = gn_ok ? bias[gn] : 0.0f;
    for (int im = 0; im < TM; ++im) {
        int rm = t0 + (sg_m * TM + im) * 8;
        _Pragma("unroll")
        for (int in = 0; in < 4; ++in)
            simdgroup_store(acc[im][in], myOut + in * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int r_max = gn_ok ? min(8, p.T_out - rm) : 0;
        for (int r = 0; r < r_max; ++r) {
            out[(size_t)(rm + r) * p.C_out + gn] = myOut[r * 32 + lane] + b_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =========================================================================
// 3. POLYPHASE CONVTRANSPOSE1D COL2IM + BIAS + OPTIONAL REFLECT_PAD + ADD_SRC
//    Fallback for arbitrary (K_sz, stride, pad) not matching K == 2*stride.
// =========================================================================
struct Col2ImParams {
    int T_in, T_out_raw, T_out_final, C_out, K_sz, stride, pad;
    int reflect_left_1;
    int add_src;
};

kernel void tf_col2im_transpose1d_f32(
    device const float* P [[buffer(0)]],    // [T_in, K_sz * C_out]
    device const float* bias [[buffer(1)]], // [C_out]
    device const float* src [[buffer(2)]],  // optional [T_out_final, C_out]
    device float* out [[buffer(3)]],        // [T_out_final, C_out]
    constant Col2ImParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int to = int(gid.y);
    if (c >= p.C_out || to >= p.T_out_final) return;

    int t_raw = p.reflect_left_1 ? ((to == 0) ? 1 : (to - 1)) : to;
    int num = t_raw + p.pad - (p.K_sz - 1);
    int i_min = (num <= 0) ? 0 : ((num + p.stride - 1) / p.stride);
    int i_max = min(p.T_in - 1, (t_raw + p.pad) / p.stride);
    size_t row_stride = (size_t)p.K_sz * p.C_out;

    float acc = bias[c];
    for (int i = i_min; i <= i_max; ++i) {
        int k = t_raw + p.pad - i * p.stride;
        acc += P[(size_t)i * row_stride + (size_t)k * p.C_out + c];
    }
    if (p.add_src) {
        acc += src[(size_t)to * p.C_out + c];
    }
    out[(size_t)to * p.C_out + c] = acc;
}

// =========================================================================
// 4. DEPTHWISE CONVTRANSPOSE1D (k=3, s=2, pad=1, output_padding=1)
//    Used by AdainResBlk1d.pool (both FP32 output for F0/N and FP16 padded for Decoder).
// =========================================================================
struct DwPoolParams {
    int T_in, C, C_out_pad;
};

kernel void tf_dw_conv_transpose1d_k3_s2_f32(
    device const float* X [[buffer(0)]],    // [T_in, C]
    device const float* W [[buffer(1)]],    // [C, 3]
    device const float* bias [[buffer(2)]], // [C]
    device float* out [[buffer(3)]],        // [2*T_in, C]
    constant DwPoolParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int to = int(gid.y);
    if (c >= p.C || to >= 2 * p.T_in) return;
    int i = to >> 1;
    float y = bias[c];
    if ((to & 1) == 0) {
        y = fma(X[(size_t)i * p.C + c], W[c * 3 + 1], y);
    } else {
        y = fma(X[(size_t)i * p.C + c], W[c * 3 + 2], y);
        if (i + 1 < p.T_in) {
            y = fma(X[(size_t)(i + 1) * p.C + c], W[c * 3 + 0], y);
        }
    }
    out[(size_t)to * p.C + c] = y;
}

kernel void tf_dw_conv_transpose1d_k3_s2_pad_f32(
    device const float* X [[buffer(0)]],    // [T_in, C]
    device const float* W [[buffer(1)]],    // [C, 3]
    device const float* bias [[buffer(2)]], // [C]
    device float* out [[buffer(3)]],         // [2*T_in, C_out_pad]
    constant DwPoolParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int to = int(gid.y);
    if (c >= p.C_out_pad || to >= 2 * p.T_in) return;
    if (c >= p.C) {
        out[(size_t)to * p.C_out_pad + c] = 0.0f;
        return;
    }
    int i = to >> 1;
    float y = bias[c];
    if ((to & 1) == 0) {
        y = fma(X[(size_t)i * p.C + c], W[c * 3 + 1], y);
    } else {
        y = fma(X[(size_t)i * p.C + c], W[c * 3 + 2], y);
        if (i + 1 < p.T_in) {
            y = fma(X[(size_t)(i + 1) * p.C + c], W[c * 3 + 0], y);
        }
    }
    out[(size_t)to * p.C_out_pad + c] = y;
}

// =========================================================================
// 5. FAST 1-PASS SHIFTED INSTANCENORM1D + FUSED ADAIN + SNAKE1D / LEAKYRELU
//    Shifts by ref = x[0, c] for exact single-pass variance with zero cancellation
//    and ZERO threadgroup s_buf WAR races (separate s_d / s_d2 arrays!).
// =========================================================================
struct InormParams {
    int T, C, C_pad, n_blocks;
    float eps, slope;
};

// Grid: (ceil(C / 32), n_blocks, 1), TG: (32, 8, 1) = 256 threads
kernel void tf_inorm_partial_f32(
    device const float* X [[buffer(0)]],
    device float* partial_d [[buffer(1)]],  // [n_blocks, C]
    device float* partial_d2 [[buffer(2)]], // [n_blocks, C]
    constant InormParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    int c = int(tgid.x) * 32 + int(tid2.x);
    int b = int(tgid.y);
    int ly = int(tid2.y);

    int chunk = (p.T + p.n_blocks - 1) / p.n_blocks;
    int t_start = b * chunk;
    int t_end = min(p.T, t_start + chunk);

    float sd = 0.0f, sd2 = 0.0f;
    if (c < p.C) {
        float ref = X[c]; // x[0, c]
        for (int t = t_start + ly; t < t_end; t += 8) {
            float d = X[(size_t)t * p.C + c] - ref;
            sd += d;
            sd2 = fma(d, d, sd2);
        }
    }
    threadgroup float s_d[8][32];
    threadgroup float s_d2[8][32];
    s_d[ly][tid2.x] = sd;
    s_d2[ly][tid2.x] = sd2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ly == 0 && c < p.C) {
        float td = 0.0f, td2 = 0.0f;
        for (int j = 0; j < 8; ++j) {
            td += s_d[j][tid2.x];
            td2 += s_d2[j][tid2.x];
        }
        partial_d[b * p.C + c] = td;
        partial_d2[b * p.C + c] = td2;
    }
}

// Finalize stats and fold AdaIN affine (1 + gamma[c], beta[c]) into single FMA:
//   eff_scale[c] = (1 + gamma[c]) * inv_std
//   eff_bias[c]  = beta[c] - mean * eff_scale[c]
kernel void tf_inorm_finalize_adain_f32(
    device const float* X [[buffer(0)]],
    device const float* partial_d [[buffer(1)]],
    device const float* partial_d2 [[buffer(2)]],
    device const float* gamma_p1 [[buffer(3)]], // precomputed (1 + gamma) [C]
    device const float* beta [[buffer(4)]],     // precomputed beta [C]
    device float* eff_scale [[buffer(5)]],      // [C]
    device float* eff_bias [[buffer(6)]],       // [C]
    constant InormParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    int c = int(gid);
    if (c >= p.C) return;
    float td = 0.0f, td2 = 0.0f;
    for (int b = 0; b < p.n_blocks; ++b) {
        td += partial_d[b * p.C + c];
        td2 += partial_d2[b * p.C + c];
    }
    float invT = 1.0f / float(p.T);
    float mean_d = td * invT;
    float mean = X[c] + mean_d;
    float var = max(td2 * invT - mean_d * mean_d, 0.0f);
    float sc = gamma_p1[c] * rsqrt(var + p.eps);
    eff_scale[c] = sc;
    eff_bias[c] = beta[c] - mean * sc;
}

// eff_scale and eff_bias from the statistics of the tiles of tf_toom_conv_f32. p.n_blocks: tiles.
// Threadgroup: 32, one for each four channels.
kernel void tf_inorm_finalize_tiles_f32(
    device const float4* stats [[buffer(0)]],    // [tiles][mean, sum of squared distances to it, rows][C / 4]
    device const float4* gamma_p1 [[buffer(1)]],
    device const float4* beta [[buffer(2)]],
    device float4* eff_scale [[buffer(3)]],
    device float4* eff_bias [[buffer(4)]],
    constant InormParams& p [[buffer(5)]],
    uint c4 [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    int C4 = p.C / 4;
    float4 mean = 0.0f, var = 0.0f;
    for (int i = int(lane); i < p.n_blocks; i += 32) {
        device const float4* tile = stats + i * 3 * C4 + c4;
        mean += tile[0] * tile[2 * C4];
    }
    mean = simd_sum(mean) / float(p.T);
    for (int i = int(lane); i < p.n_blocks; i += 32) {
        device const float4* tile = stats + i * 3 * C4 + c4;
        float4 d = tile[0] - mean;
        var += tile[C4] + d * d * tile[2 * C4];
    }
    var = simd_sum(var) / float(p.T);
    if (lane != 0) return;
    float4 scale = gamma_p1[c4] * rsqrt(var + p.eps);
    eff_scale[c4] = scale;
    eff_bias[c4] = beta[c4] - mean * scale;
}

// Vectorized float4 1-pass shifted InstanceNorm partial (for C % 32 == 0: 128-bit loads, 2x unrolled!)
// Grid: (C/32, n_blocks, 1), TG: (8, 32, 1) -> each thread handles 4 consecutive channels
kernel void tf_inorm_partial_vec4_f32(
    device const float4* X4 [[buffer(0)]],
    device float4* pd4 [[buffer(1)]],
    device float4* pd2_4 [[buffer(2)]],
    constant InormParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    int C4 = p.C >> 2;
    int c4 = int(tgid.x) * 8 + int(tid2.x);
    int b  = int(tgid.y);
    int ly = int(tid2.y);

    int chunk = (p.T + p.n_blocks - 1) / p.n_blocks;
    int t_start = b * chunk;
    int t_end = min(p.T, t_start + chunk);

    float4 sd = float4(0.0f), sd2 = float4(0.0f);
    if (c4 < C4) {
        float4 ref = X4[c4];
        for (int t = t_start + ly; t < t_end; t += 32) {
            float4 d = X4[(size_t)t * C4 + c4] - ref;
            sd += d;
            sd2 = fma(d, d, sd2);
        }
    }
    threadgroup float4 s_d[32][8];
    threadgroup float4 s_d2[32][8];
    s_d[ly][tid2.x] = sd;
    s_d2[ly][tid2.x] = sd2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ly == 0 && c4 < C4) {
        float4 td = float4(0.0f), td2 = float4(0.0f);
        for (int j = 0; j < 32; ++j) {
            td += s_d[j][tid2.x];
            td2 += s_d2[j][tid2.x];
        }
        pd4[(size_t)b * C4 + c4] = td;
        pd2_4[(size_t)b * C4 + c4] = td2;
    }
}

// out = snake(X * scale + bias) with TF_ZERO_ROWS rows of zeros behind it. Grid: [C / 4, T + TF_ZERO_ROWS]
kernel void tf_adain_snake_zeros_f32(
    device const float4* X [[buffer(0)]],
    device const float4* scale [[buffer(1)]],
    device const float4* bias [[buffer(2)]],
    device const float4* alpha [[buffer(3)]],
    device float4* out [[buffer(4)]],
    constant InormParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x), t = int(gid.y), i = t * (p.C / 4) + c4;
    if (t >= p.T) {
        out[i] = float4(0.0f);
        return;
    }
    float4 a = alpha[c4], y = fma(X[i], scale[c4], bias[c4]), s = sin(a * y);
    out[i] = fma(s * s, 1.0f / a, y);
}

kernel void tf_adain_lrelu_pad_f32(
    device const float* X [[buffer(0)]],
    device const float* eff_scale [[buffer(1)]],
    device const float* eff_bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant InormParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int t = int(gid.y);
    if (c >= p.C_pad || t >= p.T) return;
    if (c >= p.C) {
        out[(size_t)t * p.C_pad + c] = 0.0f;
        return;
    }
    float y = fma(X[(size_t)t * p.C + c], eff_scale[c], eff_bias[c]);
    y = (y >= 0.0f) ? y : (y * p.slope);
    out[(size_t)t * p.C_pad + c] = y;
}

// Vectorized float4 fused AdaIN + LeakyReLU (for C == C_pad and C % 4 == 0)
kernel void tf_adain_lrelu_vec4_f32(
    device const float4* X4 [[buffer(0)]],
    device const float4* eff_scale4 [[buffer(1)]],
    device const float4* eff_bias4 [[buffer(2)]],
    device float4* out4 [[buffer(3)]],
    constant InormParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int C4 = p.C >> 2;
    int c4 = int(gid.x);
    int t  = int(gid.y);
    if (c4 >= C4 || t >= p.T) return;
    float4 y = fma(X4[(size_t)t * C4 + c4], eff_scale4[c4], eff_bias4[c4]);
    y = select(y * p.slope, y, y >= float4(0.0f));
    out4[(size_t)t * C4 + c4] = y;
}

// Fused AdaIN + LeakyReLU (FP32 -> FP32) for Predictor F0/N & before pool
kernel void tf_adain_lrelu_f32(
    device const float* X [[buffer(0)]],
    device const float* eff_scale [[buffer(1)]],
    device const float* eff_bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant InormParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int t = int(gid.y);
    if (c >= p.C || t >= p.T) return;
    float y = fma(X[(size_t)t * p.C + c], eff_scale[c], eff_bias[c]);
    out[(size_t)t * p.C + c] = (y >= 0.0f) ? y : (y * p.slope);
}

// Standalone LeakyReLU FP32 -> FP16 (for Generator ups inputs AND Piper VITS HiFi-GAN ResBlocks!)
kernel void tf_lrelu_f32_to_f16(
    device const float* X [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant InormParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int t = int(gid.y);
    if (c >= p.C_pad || t >= p.T) return;
    if (c >= p.C) {
        out[(size_t)t * p.C_pad + c] = 0.0h;
        return;
    }
    float y = X[(size_t)t * p.C + c];
    out[(size_t)t * p.C_pad + c] = half((y >= 0.0f) ? y : (y * p.slope));
}

// Vectorized float4 fused scale + LeakyReLU (for Kokoro MRF 1/3; N % 4 == 0!)
struct LreluScaleVec4Params {
    int N4;
    float scale;
    float slope;
};

kernel void tf_lrelu_scale_vec4_f32(
    device const float4* X4 [[buffer(0)]],
    device float4* out4 [[buffer(1)]],
    constant LreluScaleVec4Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int i = int(gid);
    if (i >= p.N4) return;
    float4 y = X4[i] * p.scale;
    y = select(y * p.slope, y, y >= float4(0.0f));
    out4[i] = y;
}

kernel void tf_lrelu_f32_inplace(
    device float* X [[buffer(0)]],
    constant int& N [[buffer(1)]],
    constant float& slope [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= N) return;
    float y = X[gid];
    if (y < 0.0f) X[gid] = y * slope;
}

// =========================================================================
// 6. FUSED BIDIRECTIONAL LSTM (H=256 per direction, both dirs in parallel!)
//    v1: tf_bilstm_h256_f32     — 256t coalesced float4 unrolled 4x, W_hh [2,256,1024] FP32 (bit-exact FP32!)
//    v2: tf_bilstm_h256_w16_f32 — 1024t (32 SGs), W_hh [2,1024,256] FP16, 128-bit uint4 + 4-row unroll!
// =========================================================================
struct BiLstmParams {
    int T;
    int H; // 256
};

kernel void tf_bilstm_h256_f32(
    device const float4* gates_x4 [[buffer(0)]], // [T, 512] float4
    device const float4* W_hh4 [[buffer(1)]],    // [2, 256, 256] float4
    device float* out [[buffer(2)]],             // [T, 512]
    constant BiLstmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int dir = int(tgid); // 0 = forward, 1 = reverse
    threadgroup float s_h[256];
    alignas(16) threadgroup float s_gates[1024];
    s_h[tid] = 0.0f;
    float c_val = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float4* whh = W_hh4 + (size_t)dir * 256 * 256;
    int gx_off4 = dir * 256;
    int out_off = dir * 256;

    for (int step = 0; step < p.T; ++step) {
        int t = (dir == 0) ? step : (p.T - 1 - step);
        float4 acc = gates_x4[(size_t)t * 512 + gx_off4 + tid];
        if (step > 0) {
            for (int k = 0; k < 256; k += 4) {
                float h0 = s_h[k], h1 = s_h[k + 1], h2 = s_h[k + 2], h3 = s_h[k + 3];
                acc = fma(h0, whh[(k + 0) * 256 + tid], acc);
                acc = fma(h1, whh[(k + 1) * 256 + tid], acc);
                acc = fma(h2, whh[(k + 2) * 256 + tid], acc);
                acc = fma(h3, whh[(k + 3) * 256 + tid], acc);
            }
        }
        ((threadgroup float4*)s_gates)[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gi = tf_sigmoid(s_gates[tid]);
        float gf = tf_sigmoid(s_gates[tid + 256]);
        float gg = tf_tanh(s_gates[tid + 512]);
        float go = tf_sigmoid(s_gates[tid + 768]);
        c_val = fma(gf, c_val, gi * gg);
        float hn = go * tf_tanh(c_val);
        s_h[tid] = hn;
        out[(size_t)t * 512 + out_off + tid] = hn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void tf_bilstm_h256_w16_f32(
    device const float* gates_x [[buffer(0)]],   // [T, 2048]
    device const half4* W_hh4 [[buffer(1)]],     // [2, 1024, 64] half4
    device float* out [[buffer(2)]],             // [T, 512]
    constant BiLstmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int dir = int(tgid);
    alignas(16) threadgroup float4 s_h4[64];
    threadgroup float s_gates[1024];
    if (tid < 64) s_h4[tid] = float4(0.0f);
    float c_val = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half4* whh = W_hh4 + (size_t)dir * 1024 * 64;
    int gx_off = dir * 1024;
    int out_off = dir * 256;
    int r0 = int(sg) * 32;

    for (int step = 0; step < p.T; ++step) {
        int t = (dir == 0) ? step : (p.T - 1 - step);
        device const float* gx = gates_x + (size_t)t * 2048 + gx_off;
        if (step == 0) {
            s_gates[tid] = gx[tid];
        } else {
            float4 hv0 = s_h4[lane];
            float4 hv1 = s_h4[lane + 32];
            for (int ri = 0; ri < 32; ri += 4) {
                int r = r0 + ri;
                device const half4* wr0 = whh + (r + 0) * 64;
                device const half4* wr1 = whh + (r + 1) * 64;
                device const half4* wr2 = whh + (r + 2) * 64;
                device const half4* wr3 = whh + (r + 3) * 64;
                float d0 = dot(hv0, float4(wr0[lane])) + dot(hv1, float4(wr0[lane + 32]));
                float d1 = dot(hv0, float4(wr1[lane])) + dot(hv1, float4(wr1[lane + 32]));
                float d2 = dot(hv0, float4(wr2[lane])) + dot(hv1, float4(wr2[lane + 32]));
                float d3 = dot(hv0, float4(wr3[lane])) + dot(hv1, float4(wr3[lane + 32]));
                float tot0 = simd_sum(d0);
                float tot1 = simd_sum(d1);
                float tot2 = simd_sum(d2);
                float tot3 = simd_sum(d3);
                if (lane == 0) {
                    s_gates[r + 0] = gx[r + 0] + tot0;
                    s_gates[r + 1] = gx[r + 1] + tot1;
                    s_gates[r + 2] = gx[r + 2] + tot2;
                    s_gates[r + 3] = gx[r + 3] + tot3;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 256) {
            float gi = tf_sigmoid(s_gates[tid]);
            float gf = tf_sigmoid(s_gates[tid + 256]);
            float gg = tf_tanh(s_gates[tid + 512]);
            float go = tf_sigmoid(s_gates[tid + 768]);
            c_val = fma(gf, c_val, gi * gg);
            float hn = go * tf_tanh(c_val);
            ((threadgroup float*)s_h4)[tid] = hn;
            out[(size_t)t * 512 + out_off + tid] = hn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
