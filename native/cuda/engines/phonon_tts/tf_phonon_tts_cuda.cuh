// SPDX-License-Identifier: MIT
// tinyfused bare-CUDA phonon_tts kernels (gradium/phonon-31m-en: flow LM + 1-step LSD head + Mimi decoder).
// NVRTC, SM 8.0+. Activations are FP32 time-major [rows, channels]; weights FP16, group-32 int8 or BF12.
//
// Step-varying values (flow-LM position, Mimi position) live in a device PhState that kernels read by
// pointer, so a captured CUDA Graph replays any step of any utterance. Causal Conv1d(k) and
// ConvTranspose1d(k = 2s) run as one GEMM over overlapping rows: A[m, kk] = X[m * lda + kk].

#include "tf_cuda_common.cuh"

#define PH_ACT_NONE 0
#define PH_ACT_GELU 1
#define PH_ACT_SILU 2

struct PhState {
    int lm_pos;    // flow-LM tokens in the KV cache
    int mimi_pos;  // Mimi transformer rows decoded
    int pad0, pad1;
};

struct PhEpi {
    const float* bias;   // [N] or null
    const float* res;    // residual R (row stride ldr) or null: Y = R + scale * v
    const float* scale;  // [N] or null
    int ldr;
    int act;
};

__device__ __forceinline__ float ph_elu(float x) { return x > 0.0f ? x : expm1f(x); }

// Exact GELU. erfc keeps the digits that 1 + erf loses for negative inputs, where most activations lie.
__device__ __forceinline__ float ph_gelu(float x) { return 0.5f * x * erfcf(-0.70710678118654752f * x); }

__device__ __forceinline__ float ph_act(float v, int act) {
    if (act == PH_ACT_GELU) return ph_gelu(v);
    if (act == PH_ACT_SILU) return v / (1.0f + expf(-v));
    return v;
}

__device__ __forceinline__ void ph_store(float acc, int m, int n, const PhEpi& e, float* Y, int ldy) {
    float v = acc + (e.bias ? e.bias[n] : 0.0f);
    v = ph_act(v, e.act);
    if (e.res) v = e.res[(size_t)m * e.ldr + n] + (e.scale ? e.scale[n] : 1.0f) * v;
    Y[(size_t)m * ldy + n] = v;
}

// ---------------------------------------------------------------------------
// 1. FP32 SIMT tiled GEMM (Mimi transformer + SEANet): Y = epi(act_in(A) x W^T), 32x32x32 tiles,
//    128 threads x (2 rows x 4 cols). FP16 weights, FP32 accumulation. The next k-tile is loaded into
//    registers while the current one is multiplied.
//    Split-K: block z sums k in [z * kchunk, (z + 1) * kchunk). With one split the epilogue is applied in
//    place; otherwise raw partials go to part[z][M][N] and ph_gemm_reduce adds them in split order. kchunk
//    depends on K only, so every output element has the same summation order for any M (chunk size).
// ---------------------------------------------------------------------------
#define PH_T 32

struct PhGemmP {
    int M, N, K, lda, ldy, act_in, kchunk, splits;
};

extern "C" __global__ void __launch_bounds__(128) ph_gemm(
    const float* __restrict__ A, const __half* __restrict__ W, PhEpi e, float* Y, float* __restrict__ part,
    PhGemmP p)
{
    __shared__ float As[PH_T][PH_T + 1];  // [k][m]
    __shared__ float Ws[PH_T][PH_T + 1];  // [k][n]
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * PH_T, n0 = blockIdx.x * PH_T;
    const int row0 = (tid >> 3) * 2, col0 = (tid & 7) * 4;
    const int kb = blockIdx.z * p.kchunk, ke = min(p.K, kb + p.kchunk);
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float ra[8], rw[8];
    // raw tile values; out-of-range elements are 0 (ELU(0) = 0, so the activation can be applied later)
    auto load = [&](int kt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int el = tid + i * 128, r = el >> 5, c = el & 31;
            const int gm = m0 + r, gn = n0 + r, gk = kt + c;
            ra[i] = (gm < p.M && gk < ke) ? A[(size_t)gm * p.lda + gk] : 0.0f;
            rw[i] = (gn < p.N && gk < ke) ? __half2float(W[(size_t)gn * p.K + gk]) : 0.0f;
        }
    };
    load(kb);
    for (int k0 = kb; k0 < ke; k0 += PH_T) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int el = tid + i * 128, r = el >> 5, c = el & 31;
            As[c][r] = p.act_in ? ph_elu(ra[i]) : ra[i];
            Ws[c][r] = rw[i];
        }
        __syncthreads();
        if (k0 + PH_T < ke) load(k0 + PH_T);
#pragma unroll 8
        for (int kk = 0; kk < PH_T; ++kk) {
            const float a0 = As[kk][row0], a1 = As[kk][row0 + 1];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w = Ws[kk][col0 + j];
                acc[0][j] = fmaf(a0, w, acc[0][j]);
                acc[1][j] = fmaf(a1, w, acc[1][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gm = m0 + row0 + i, gn = n0 + col0 + j;
            if (gm >= p.M || gn >= p.N) continue;
            if (p.splits == 1)
                ph_store(acc[i][j], gm, gn, e, Y, p.ldy);
            else
                part[((size_t)blockIdx.z * p.M + gm) * p.N + gn] = acc[i][j];
        }
    }
}

extern "C" __global__ void ph_gemm_reduce(const float* __restrict__ part, PhEpi e, float* Y, PhGemmP p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t mn = (size_t)p.M * p.N;
    if ((size_t)i >= mn) return;
    float acc = part[i];
    for (int z = 1; z < p.splits; ++z) acc += part[(size_t)z * mn + i];
    ph_store(acc, i / p.N, i % p.N, e, Y, p.ldy);
}

// ---------------------------------------------------------------------------
// 2. Decode GEMVs (M = 1), 4 warps x 2 rows per block. The input vector is staged in shared memory,
//    optionally through a fused LayerNorm + adaLN modulation: x' = (LN(x) * w + b) * (1 + scale) + shift.
//    mode 1 fuses interleaved RoPE + K/V cache write into the epilogue of a fused QKV projection.
// ---------------------------------------------------------------------------
#define PH_MAX_K 2048

struct PhGemvP {
    int N, K;
    int has_ln, ln_affine;
    float eps;
    int mode;  // 0 plain epilogue, 1 qkv rope + kv write
    int D, cap;
};

struct PhLnIn {
    const float* w;
    const float* b;
    const float* shift;
    const float* scale;
};

struct PhKv {
    float* kc;
    float* vc;
    const float* invf;     // [32]
    const PhState* state;  // position = state->lm_pos
};

__device__ __forceinline__ void ph_stage_x(const float* __restrict__ X, const PhGemvP& p, const PhLnIn& ln,
                                           float* xs, float* red) {
    const int tid = threadIdx.x;
    for (int i = tid; i < p.K; i += 128) xs[i] = X[i];
    __syncthreads();
    if (!p.has_ln) return;
    float s = 0.0f;
    for (int i = tid; i < p.K; i += 128) s += xs[i];
    s = tf_warp_sum(s);
    if ((tid & 31) == 0) red[tid >> 5] = s;
    __syncthreads();
    float mean = (red[0] + red[1] + red[2] + red[3]) / (float)p.K;
    __syncthreads();
    float v = 0.0f;
    for (int i = tid; i < p.K; i += 128) {
        float d = xs[i] - mean;
        v += d * d;
    }
    v = tf_warp_sum(v);
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    float rstd = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)p.K + p.eps);
    __syncthreads();
    for (int i = tid; i < p.K; i += 128) {
        float t = (xs[i] - mean) * rstd;
        if (p.ln_affine) t = t * ln.w[i] + ln.b[i];
        if (ln.shift) t = t * (1.0f + ln.scale[i]) + ln.shift[i];
        xs[i] = t;
    }
    __syncthreads();
}

__device__ __forceinline__ void ph_gemv_out(float a0, float a1, int n0, bool two, const PhGemvP& p,
                                            const PhEpi& e, float* Y, const PhKv& kv) {
    if (p.mode == 1) {
        // rows n0 (even), n0 + 1 form one RoPE pair of q (n < D) or k (D <= n < 2D); v rows pass through
        int pos = kv.state->lm_pos;
        size_t slot = (size_t)(pos % p.cap) * p.D;
        if (n0 < 2 * p.D) {
            int i = (n0 % p.D) >> 1;
            float ang = (float)pos * kv.invf[i & 31];
            float sn, cs;
            sincosf(ang, &sn, &cs);
            float x0 = a0 * cs - a1 * sn, x1 = a0 * sn + a1 * cs;
            if (n0 < p.D) {
                Y[n0] = x0;
                Y[n0 + 1] = x1;
            } else {
                kv.kc[slot + n0 - p.D] = x0;
                kv.kc[slot + n0 - p.D + 1] = x1;
            }
        } else {
            kv.vc[slot + n0 - 2 * p.D] = a0;
            kv.vc[slot + n0 - 2 * p.D + 1] = a1;
        }
        return;
    }
    ph_store(a0, 0, n0, e, Y, p.N);
    if (two) ph_store(a1, 0, n0 + 1, e, Y, p.N);
}

extern "C" __global__ void __launch_bounds__(128) ph_gemv_f16(
    const float* __restrict__ X, const __half* __restrict__ W, PhGemvP p, PhLnIn ln, PhEpi e, float* Y, PhKv kv)
{
    __shared__ __align__(16) float xs[PH_MAX_K];
    __shared__ float red[4];
    ph_stage_x(X, p, ln, xs, red);
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 8 + (threadIdx.x >> 5) * 2;
    if (n0 >= p.N) return;
    const bool two = n0 + 1 < p.N;
    const __half* w0 = W + (size_t)n0 * p.K;
    const __half* w1 = two ? w0 + p.K : w0;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = lane * 8; k < p.K; k += 256) {
        float4 xl = *reinterpret_cast<const float4*>(xs + k);
        float4 xh = *reinterpret_cast<const float4*>(xs + k + 4);
        uint4 u0 = *reinterpret_cast<const uint4*>(w0 + k);
        uint4 u1 = *reinterpret_cast<const uint4*>(w1 + k);
        float4 l0 = tf_unpack_half4_u2(make_uint2(u0.x, u0.y)), h0 = tf_unpack_half4_u2(make_uint2(u0.z, u0.w));
        float4 l1 = tf_unpack_half4_u2(make_uint2(u1.x, u1.y)), h1 = tf_unpack_half4_u2(make_uint2(u1.z, u1.w));
        a0 += tf_dot4(l0, xl) + tf_dot4(h0, xh);
        a1 += tf_dot4(l1, xl) + tf_dot4(h1, xh);
    }
    a0 = tf_warp_sum(a0);
    a1 = tf_warp_sum(a1);
    if (lane == 0) ph_gemv_out(a0, a1, n0, two, p, e, Y, kv);
}

// Q8_g32: int8 [N, K] + FP16 scales [N, K / 32]; each lane takes 16 weights (half a group) per pass
extern "C" __global__ void __launch_bounds__(128) ph_gemv_q8(
    const float* __restrict__ X, const int8_t* __restrict__ Wq, const __half* __restrict__ Ws, PhGemvP p, PhLnIn ln,
    PhEpi e, float* Y, PhKv kv)
{
    __shared__ __align__(16) float xs[PH_MAX_K];
    __shared__ float red[4];
    ph_stage_x(X, p, ln, xs, red);
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 8 + (threadIdx.x >> 5) * 2;
    if (n0 >= p.N) return;
    const bool two = n0 + 1 < p.N;
    const int G = p.K >> 5;
    const int8_t* q0 = Wq + (size_t)n0 * p.K;
    const int8_t* q1 = two ? q0 + p.K : q0;
    const __half* s0 = Ws + (size_t)n0 * G;
    const __half* s1 = two ? s0 + G : s0;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = lane * 16; k < p.K; k += 512) {
        const int g = k >> 5;
        uint4 qa = *reinterpret_cast<const uint4*>(q0 + k);
        uint4 qb = *reinterpret_cast<const uint4*>(q1 + k);
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 x = *reinterpret_cast<const float4*>(xs + k + 4 * j);
            uint32_t w0j = j == 0 ? qa.x : j == 1 ? qa.y : j == 2 ? qa.z : qa.w;
            uint32_t w1j = j == 0 ? qb.x : j == 1 ? qb.y : j == 2 ? qb.z : qb.w;
            d0 += tf_dot4(tf_q8x4_to_float4(w0j), x);
            d1 += tf_dot4(tf_q8x4_to_float4(w1j), x);
        }
        a0 += __half2float(s0[g]) * d0;
        a1 += __half2float(s1[g]) * d1;
    }
    a0 = tf_warp_sum(a0);
    a1 = tf_warp_sum(a1);
    if (lane == 0) ph_gemv_out(a0, a1, n0, two, p, e, Y, kv);
}

// BF12 planes: hi8 [N, K] (sign + 4-bit exponent + 3 mantissa bits) + lo4 [N, K / 2]; CSR FP16 escapes
struct PhBf12 {
    const uint8_t* lo4;
    const int32_t* esc_ptr;
    const uint16_t* esc_col;
    const __half* esc_val;
    int n_esc;
    int pad0;
};

extern "C" __global__ void __launch_bounds__(128) ph_gemv_bf12(
    const float* __restrict__ X, const uint8_t* __restrict__ Wh, PhBf12 b, PhGemvP p, PhLnIn ln, PhEpi e, float* Y,
    PhKv kv)
{
    __shared__ __align__(16) float xs[PH_MAX_K];
    __shared__ float red[4];
    ph_stage_x(X, p, ln, xs, red);
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 8 + (threadIdx.x >> 5) * 2;
    if (n0 >= p.N) return;
    const bool two = n0 + 1 < p.N;
    const int K2 = p.K >> 1;
    const uint8_t* h0 = Wh + (size_t)n0 * p.K;
    const uint8_t* l0 = b.lo4 + (size_t)n0 * K2;
    const uint8_t* h1 = two ? h0 + p.K : h0;
    const uint8_t* l1 = two ? l0 + K2 : l0;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = lane * 8; k < p.K; k += 256) {
        float4 xl = *reinterpret_cast<const float4*>(xs + k);
        float4 xh = *reinterpret_cast<const float4*>(xs + k + 4);
        uint2 hv0 = *reinterpret_cast<const uint2*>(h0 + k);
        uint32_t lv0 = *reinterpret_cast<const uint32_t*>(l0 + (k >> 1));
        uint2 hv1 = *reinterpret_cast<const uint2*>(h1 + k);
        uint32_t lv1 = *reinterpret_cast<const uint32_t*>(l1 + (k >> 1));
        a0 += tf_dot4(tf_bf12x4_fixed_to_float4(hv0.x, lv0 & 0xFFFFu), xl) +
              tf_dot4(tf_bf12x4_fixed_to_float4(hv0.y, lv0 >> 16), xh);
        a1 += tf_dot4(tf_bf12x4_fixed_to_float4(hv1.x, lv1 & 0xFFFFu), xl) +
              tf_dot4(tf_bf12x4_fixed_to_float4(hv1.y, lv1 >> 16), xh);
    }
    if (b.n_esc != 0) {
        for (int i = b.esc_ptr[n0] + lane; i < b.esc_ptr[n0 + 1]; i += 32)
            a0 += __half2float(b.esc_val[i]) * xs[b.esc_col[i]];
        if (two)
            for (int i = b.esc_ptr[n0 + 1] + lane; i < b.esc_ptr[n0 + 2]; i += 32)
                a1 += __half2float(b.esc_val[i]) * xs[b.esc_col[i]];
    }
    a0 = tf_warp_sum(a0);
    a1 = tf_warp_sum(a1);
    if (lane == 0) ph_gemv_out(a0, a1, n0, two, p, e, Y, kv);
}

struct PhBf12PackP {
    int N, K, esc_cap, pad0;
};

struct PhBf12RawEsc {
    int32_t row;
    uint16_t col;
    uint16_t val_bits;
};

__device__ __forceinline__ void ph_bf12_one(uint32_t h32, int row, int col, uint32_t* cnt, PhBf12RawEsc* raw,
                                            int cap, uint8_t& hi, uint8_t& lo) {
    // Two groups of BF16 weights do not fit and keep their FP16 value as an escape: 2.0 and more, and those below
    // the smallest normal FP16, which use more than seven of its mantissa bits. A matrix with too many of them
    // stays FP16.
    const bool fits = ((h32 >> 10) & 0x1Fu) < 16u && (h32 & 7u) == 0u;
    if (!fits) {
        uint32_t slot = atomicAdd(cnt, 1u);
        if ((int)slot < cap) {
            raw[slot].row = row;
            raw[slot].col = (uint16_t)col;
            raw[slot].val_bits = (uint16_t)h32;
        }
        hi = 0;
        lo = 0;
    } else {
        hi = (uint8_t)(((h32 >> 8) & 0x80u) | ((h32 >> 7) & 0x7Fu));
        lo = (uint8_t)((h32 >> 3) & 0xFu);
    }
}

// Device BF12 packer (parameter and escape layout of tfcuda::Bf12Pool::build)
extern "C" __global__ void ph_pack_bf12(const uint16_t* __restrict__ src, uint8_t* hi8, uint8_t* lo4, uint32_t* cnt,
                                        PhBf12RawEsc* raw, PhBf12PackP p)
{
    const uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int K2 = p.K >> 1;
    if (gid >= (uint64_t)p.N * (uint64_t)K2) return;
    const int row = (int)(gid / (uint64_t)K2);
    const int col = (int)(gid - (uint64_t)row * K2) * 2;
    uint8_t hi0, lo0, hi1, lo1;
    ph_bf12_one(src[gid * 2], row, col, cnt, raw, p.esc_cap, hi0, lo0);
    ph_bf12_one(src[gid * 2 + 1], row, col + 1, cnt, raw, p.esc_cap, hi1, lo1);
    hi8[gid * 2] = hi0;
    hi8[gid * 2 + 1] = hi1;
    lo4[gid] = (uint8_t)(lo0 | (lo1 << 4));
}

// ---------------------------------------------------------------------------
// 3. Row LayerNorm (prefill / Mimi), 128 threads per row
// ---------------------------------------------------------------------------
struct PhLnP {
    int M, D;
    float eps;
    int pad0;
};

extern "C" __global__ void __launch_bounds__(128) ph_layernorm(
    const float* __restrict__ X, const float* __restrict__ w, const float* __restrict__ b, float* Y, PhLnP p)
{
    __shared__ float red[4];
    const int tid = threadIdx.x;
    const float* x = X + (size_t)blockIdx.x * p.D;
    float s = 0.0f;
    for (int i = tid; i < p.D; i += 128) s += x[i];
    s = tf_warp_sum(s);
    if ((tid & 31) == 0) red[tid >> 5] = s;
    __syncthreads();
    float mean = (red[0] + red[1] + red[2] + red[3]) / (float)p.D;
    __syncthreads();
    float v = 0.0f;
    for (int i = tid; i < p.D; i += 128) {
        float d = x[i] - mean;
        v += d * d;
    }
    v = tf_warp_sum(v);
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    float rstd = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)p.D + p.eps);
    float* y = Y + (size_t)blockIdx.x * p.D;
    for (int i = tid; i < p.D; i += 128) y[i] = (x[i] - mean) * rstd * w[i] + b[i];
}

// Output LayerNorm of one row -> h, EOS logit, and advance the flow-LM position by `advance`
extern "C" __global__ void __launch_bounds__(128) ph_out_norm_eos(
    const float* __restrict__ X, const float* __restrict__ w, const float* __restrict__ b,
    const float* __restrict__ eos_w, const float* __restrict__ eos_b, float* h, float* eos, PhState* st, int D,
    float eps, int advance)
{
    __shared__ float red[4];
    const int tid = threadIdx.x;
    float s = 0.0f;
    for (int i = tid; i < D; i += 128) s += X[i];
    s = tf_warp_sum(s);
    if ((tid & 31) == 0) red[tid >> 5] = s;
    __syncthreads();
    float mean = (red[0] + red[1] + red[2] + red[3]) / (float)D;
    __syncthreads();
    float v = 0.0f;
    for (int i = tid; i < D; i += 128) {
        float d = X[i] - mean;
        v += d * d;
    }
    v = tf_warp_sum(v);
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    float rstd = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)D + eps);
    __syncthreads();
    float dot = 0.0f;
    for (int i = tid; i < D; i += 128) {
        float t = (X[i] - mean) * rstd * w[i] + b[i];
        h[i] = t;
        dot += t * eos_w[i];
    }
    dot = tf_warp_sum(dot);
    if ((tid & 31) == 0) red[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        eos[0] = red[0] + red[1] + red[2] + red[3] + eos_b[0];
        st->lm_pos += advance;
    }
}

// ---------------------------------------------------------------------------
// 4. Interleaved RoPE of M rows of a fused [q | k | v] buffer + K/V cache write (slot = pos % cap)
// ---------------------------------------------------------------------------
struct PhRopeP {
    int M, D, cap, which;  // which: 0 = state->lm_pos, 1 = state->mimi_pos
};

extern "C" __global__ void ph_rope_kv(float* QKV, float* Kc, float* Vc, const float* __restrict__ invf,
                                      const PhState* st, PhRopeP p)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // pair index in [0, D / 2)
    const int m = blockIdx.y;
    if (i >= p.D / 2 || m >= p.M) return;
    const int pos = (p.which ? st->mimi_pos : st->lm_pos) + m;
    float sn, cs;
    sincosf((float)pos * invf[i & 31], &sn, &cs);
    float* row = QKV + (size_t)m * 3 * p.D;
    float q0 = row[2 * i], q1 = row[2 * i + 1];
    float k0 = row[p.D + 2 * i], k1 = row[p.D + 2 * i + 1];
    row[2 * i] = q0 * cs - q1 * sn;
    row[2 * i + 1] = q0 * sn + q1 * cs;
    const size_t slot = (size_t)(pos % p.cap) * p.D;
    Kc[slot + 2 * i] = k0 * cs - k1 * sn;
    Kc[slot + 2 * i + 1] = k0 * sn + k1 * cs;
    Vc[slot + 2 * i] = row[2 * p.D + 2 * i];
    Vc[slot + 2 * i + 1] = row[2 * p.D + 2 * i + 1];
}

// ---------------------------------------------------------------------------
// 5. Causal (optionally windowed) attention, Dh = 64. One block (PH_ATTN_WARPS warps) per (query, head);
//    warps take 32-key tiles round-robin (lane = key for scores, lane = 2 dims for values) and merge their
//    online softmax states in shared memory in fixed warp order. Query row stride is ldq (3 D for fused QKV
//    buffers). The host reads the block size back from the kernel's max-threads attribute.
// ---------------------------------------------------------------------------
struct PhAttnP {
    int D, H, cap, window, ldq, which;
    float scale;
    int pad0;
};

#define PH_ATTN_WARPS 16

extern "C" __global__ void __launch_bounds__(32 * PH_ATTN_WARPS) ph_attn(
    const float* __restrict__ Q, const float* __restrict__ Kc, const float* __restrict__ Vc, float* O,
    const PhState* st, PhAttnP p)
{
    __shared__ __align__(16) float qs[64];
    __shared__ float wm[PH_ATTN_WARPS], wl[PH_ATTN_WARPS];
    __shared__ float wacc[PH_ATTN_WARPS][64];
    const int m = blockIdx.x / p.H, h = blockIdx.x % p.H;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos = (p.which ? st->mimi_pos : st->lm_pos) + m;
    const int lo = p.window > 0 ? max(0, pos - p.window + 1) : 0;
    if (threadIdx.x < 64) qs[threadIdx.x] = Q[(size_t)m * p.ldq + h * 64 + threadIdx.x] * p.scale;
    __syncthreads();
    float mx = -INFINITY, l = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    for (int k0 = lo + warp * 32; k0 <= pos; k0 += 32 * PH_ATTN_WARPS) {
        // the whole 32-key value tile is loaded up front (lane = 2 dims, one coalesced 256 B row per key) so
        // its loads overlap the key loads; keys past pos read the (finite) row of pos and get weight 0
        float2 vt[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int kj = min(k0 + j, pos);
            vt[j] = *reinterpret_cast<const float2*>(Vc + (size_t)(kj % p.cap) * p.D + h * 64 + 2 * lane);
        }
        const int key = k0 + lane;
        const bool ok = key <= pos;
        float s = -INFINITY;
        if (ok) {
            const float4* kr = reinterpret_cast<const float4*>(Kc + (size_t)(key % p.cap) * p.D + h * 64);
            const float4* q4 = reinterpret_cast<const float4*>(qs);
            float t = 0.0f;
#pragma unroll
            for (int d = 0; d < 16; ++d) t += tf_dot4(q4[d], kr[d]);
            s = t;
        }
        const float bm = tf_warp_max(s);
        const float nm = fmaxf(mx, bm);
        const float corr = expf(mx - nm);
        const float pr = ok ? expf(s - nm) : 0.0f;
        l = l * corr + tf_warp_sum(pr);
        acc0 *= corr;
        acc1 *= corr;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float pj = __shfl_sync(0xffffffffu, pr, j);
            acc0 = fmaf(pj, vt[j].x, acc0);
            acc1 = fmaf(pj, vt[j].y, acc1);
        }
        mx = nm;
    }
    if (lane == 0) {
        wm[warp] = mx;
        wl[warp] = l;
    }
    wacc[warp][2 * lane] = acc0;
    wacc[warp][2 * lane + 1] = acc1;
    __syncthreads();
    if (threadIdx.x < 64) {
        float gm = wm[0];
#pragma unroll
        for (int w = 1; w < PH_ATTN_WARPS; ++w) gm = fmaxf(gm, wm[w]);
        float num = 0.0f, den = 0.0f;
#pragma unroll
        for (int w = 0; w < PH_ATTN_WARPS; ++w) {
            const float c = wl[w] > 0.0f ? expf(wm[w] - gm) : 0.0f;
            num += c * wacc[w][threadIdx.x];
            den += c * wl[w];
        }
        O[(size_t)m * p.D + h * 64 + threadIdx.x] = num / den;
    }
}

// ---------------------------------------------------------------------------
// 6. Prompt assembly, elementwise helpers
// ---------------------------------------------------------------------------
extern "C" __global__ void ph_embed_prompt(const int32_t* __restrict__ ids, const __half* __restrict__ emb,
                                           const float* __restrict__ bos, float* X, int n_text, int D, int row0,
                                           int vocab)
{
    const int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (d >= D || r > n_text) return;
    float v;
    if (r < n_text) {
        const int id = min(max(ids[r], 0), vocab - 1);
        v = __half2float(emb[(size_t)id * D + d]);
    } else {
        v = bos[d];
    }
    X[(size_t)(row0 + r) * D + d] = v;
}

extern "C" __global__ void ph_gelu_inplace(float* X, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) X[i] = ph_gelu(X[i]);
}

extern "C" __global__ void ph_f16_to_f32(const __half* __restrict__ src, float* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

extern "C" __global__ void ph_denorm(const float* __restrict__ x, const float* __restrict__ sd,
                                     const float* __restrict__ mean, float* y, int n, int L)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] * sd[i % L] + mean[i % L];
}

// ---------------------------------------------------------------------------
// 7. Mimi input: latent projection (1x1 conv) + depthwise ConvTranspose1d(k = 2S, stride S)
//    out[f * S + j, c] = up[c, j] * proj(f)[c] + up[c, j + S] * proj(f - 1)[c]; f = -1 is the history latent
// ---------------------------------------------------------------------------
extern "C" __global__ void ph_mimi_in(const float* __restrict__ den, const float* __restrict__ hist,
                                      const float* __restrict__ Wp, const float* __restrict__ up, float* Y, int F,
                                      int C, int L, int S)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= C || t >= F * S) return;
    const int f = t / S, j = t % S;
    const float* cur = den + (size_t)f * L;
    const float* prev = f > 0 ? den + (size_t)(f - 1) * L : hist;
    const float* wr = Wp + (size_t)c * L;
    float pc = 0.0f, pp = 0.0f;
    for (int k = 0; k < L; ++k) {
        pc = fmaf(wr[k], cur[k], pc);
        pp = fmaf(wr[k], prev[k], pp);
    }
    Y[(size_t)t * C + c] = up[(size_t)c * 2 * S + j] * pc + up[(size_t)c * 2 * S + j + S] * pp;
}

// History carry: copy n floats arena[src] -> arena[dst] per descriptor; advances the Mimi position
struct PhCarry {
    uint32_t src, dst, n, pad0;
};

extern "C" __global__ void ph_carry(float* arena, const PhCarry* __restrict__ desc, PhState* st, int advance) {
    const PhCarry d = desc[blockIdx.y];
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < d.n; i += gridDim.x * blockDim.x)
        arena[d.dst + i] = arena[d.src + i];
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) st->mimi_pos += advance;
}

// Final SEANet conv (Cin -> 1, kernel k) with ELU on load: one warp per output sample, lanes stride the
// K = k * Cin contiguous inputs, fixed-order warp reduction
extern "C" __global__ void ph_conv_out(const float* __restrict__ Z, const float* __restrict__ w, float* out, int T,
                                       int Cin, int K, float bias)
{
    const int t = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    const float* z = Z + (size_t)t * Cin;
    float s = 0.0f;
    for (int kk = lane; kk < K; kk += 32) s = fmaf(ph_elu(z[kk]), w[kk], s);
    s = tf_warp_sum(s);
    if (lane == 0) out[t] = s + bias;
}
