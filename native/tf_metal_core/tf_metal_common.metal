// SPDX-License-Identifier: MIT
// tinyfused reusable bare-Metal common kernels (v2 — zero register spill, high occupancy):
//   - Non-paired and paired-GLU (fp16 / q8 / q4) simdgroup_matrix GEMMs on one register-prefetch core
//   - Full tile family: 16x32 (64t), 32x32 (128t), 32x64 (128t), 64x64 (128t)
//   - Three weight formats: fp16 (exact), q8_g32 (2x less DRAM), q4_g32 (4x less DRAM)
//   - All 9 in-register/SRAM fused epilogues: STORE, SILU, GLU, SWIGLU, RESIDUAL, FLOAT, RELU, GELU_EXACT, GELU_TANH
//   - Register-prefetch pipelined fp16 / q8 / q4 non-paired GEMM core (shared by the three weight formats)
//   - Register-cached packed_float4 LayerNorm (fp32->fp16, fp32 in-place), residual-fused LayerNorm / RMSNorm,
//     fp32->fp16 cast (scalar + 4-wide), fused QKV split + RoPE + KV-cache scatter
// Architectural techniques inspired by BradleyFarquharson/cohere-metal (MIT).

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant int EPI [[function_constant(0)]];
constant bool HAS_BIAS [[function_constant(1)]];

constant int EPI_STORE __attribute__((unused)) = 0;
constant int EPI_SILU     = 1;
constant int EPI_GLU      = 2;
constant int EPI_SWIGLU __attribute__((unused)) = 3;
constant int EPI_RESIDUAL = 4;
constant int EPI_FLOAT    = 5;
constant int EPI_RELU     = 6;
constant int EPI_GELU_EXACT = 7;   // same numbering as tfmetal::M4Epi
constant int EPI_GELU_TANH  = 8;

struct GemmParams {
    int M, N, K;
    float scale;
};

inline float tf_silu(float x) { return x / (1.0f + exp(clamp(-x, -80.0f, 80.0f))); }
inline float tf_sigmoid(float x) { return 1.0f / (1.0f + exp(clamp(-x, -80.0f, 80.0f))); }
inline float tf_tanh(float x) { return tanh(clamp(x, -15.0f, 15.0f)); }
// Abramowitz & Stegun 7.1.26 erf (|err| <= 1.5e-7), fast-math safe.
inline float tfc_erf(float x) {
    float a = fabs(x), t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return copysign(y, x);
}
inline float tfc_gelu_exact(float x) { return 0.5f * x * (1.0f + tfc_erf(x * 0.70710678118654752f)); }
inline float tfc_gelu_tanh(float x) { return 0.5f * x * (1.0f + tf_tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))); }

// Four adjacent halves of a row with `count` valid elements from src on (count <= 0: zeros). One 64-bit load
// when all four are in range and the address is 8-byte aligned (row stride K % 4 == 0); otherwise bounded
// element loads, so an odd K never reads past the row or misaligns a half4 access.
inline half4 tfc_load_half4(device const half* src, int count) {
    if (count >= 4 && (ulong(src) & 7ul) == 0ul) return *(device const half4*)src;
    half4 v = half4(0.0h);
    for (int j = 0; j < min(count, 4); ++j) v[j] = src[j];
    return v;
}
// Eight adjacent halves -> lo / hi. One 128-bit load when all eight are in range and 16-byte aligned, otherwise
// two bounded half4 loads (zeros past `count`).
inline void tfc_load_half8(device const half* src, int count, thread half4& lo, thread half4& hi) {
    if (count >= 8 && (ulong(src) & 15ul) == 0ul) {
        float4 raw = *(device const float4*)src;
        lo = as_type<half4>(raw.xy);
        hi = as_type<half4>(raw.zw);
        return;
    }
    lo = tfc_load_half4(src, count);
    hi = count > 4 ? tfc_load_half4(src + 4, count - 4) : half4(0.0h);
}

// Element k of row r of a [rows, K] fp16 matrix as half4; k4 (= K % 4 == 0, uniform per launch) skips the bounds.
inline half4 tfc_row_half4(device const half* A, int r, int k, int K, bool k4) {
    if (k4) return *(device const half4*)(A + r * K + k);
    return tfc_load_half4(A + size_t(r) * size_t(K) + k, K - k);
}

inline void store_tile_single(
    threadgroup float* myOut,
    device const float* bias,
    device void* out,
    int rm, int cn, int M, int N, float scale, uint lane)
{
    for (int e = 0; e < 2; ++e) {
        int p64 = int(lane) * 2 + e;
        int r = p64 >> 3;
        int c = p64 & 7;
        int gm = rm + r;
        int gn = cn + c;
        if (gm >= M || gn >= N) continue;
        float y = myOut[p64];
        if (HAS_BIAS) y += bias[gn];
        if (EPI == EPI_RESIDUAL) {
            ((device float*)out)[gm * N + gn] += scale * y;
        } else if (EPI == EPI_FLOAT) {
            ((device float*)out)[gm * N + gn] = y;
        } else if (EPI == EPI_RELU) {
            ((device half*)out)[gm * N + gn] = half(max(y, 0.0f));
        } else if (EPI == EPI_GELU_EXACT) {
            ((device half*)out)[gm * N + gn] = half(tfc_gelu_exact(y));
        } else if (EPI == EPI_GELU_TANH) {
            ((device half*)out)[gm * N + gn] = half(tfc_gelu_tanh(y));
        } else {
            ((device half*)out)[gm * N + gn] = half(EPI == EPI_SILU ? tf_silu(y) : y);
        }
    }
}

inline void store_tile_paired(
    threadgroup float* myOut,
    threadgroup float* myOut2,
    device const float* bias,
    device void* out,
    int rm, int cn, int M, int N, uint lane)
{
    for (int e = 0; e < 2; ++e) {
        int p64 = int(lane) * 2 + e;
        int r = p64 >> 3;
        int c = p64 & 7;
        int gm = rm + r;
        int gn = cn + c;
        if (gm >= M || gn >= N) continue;
        float a = myOut[p64];
        float b = myOut2[p64];
        if (HAS_BIAS) { a += bias[gn]; b += bias[gn + N]; }
        float y = (EPI == EPI_GLU) ? (a * tf_sigmoid(b)) : (tf_silu(a) * b);
        ((device half*)out)[gm * N + gn] = half(y);
    }
}

// =========================================================================
// 1. NON-PAIRED GEMM CORE (fp16 / q8_g32 / q4_g32 weights, ZERO acc2 spill!)
//    Register-prefetch pipeline: the global loads (and q8 / q4 dequant) of tile k+1 are issued right after
//    tile k is staged, so their latency hides behind the simdgroup MMAs of tile k. Same threadgroup memory
//    as before (a doubled smem buffer halved occupancy on M3 and was slower). The MMA order over k is
//    unchanged, so results are bit-identical to the previous kernels.
// =========================================================================
// Each lane moves 8 adjacent K values of one row per load (lo, hi). K8: K % 8 == 0, so a group that starts inside
// a row ends inside it and rows are 16-byte aligned: one 128-bit fp16 load. fp16 kernels pick K8 = false for any
// other K (bounded loads, chosen once per launch, so the K % 8 == 0 path pays nothing). q8 / q4 weights require
// K % 32 == 0 (the group-32 quantisation contract), so they are always K8; the 8 values share one scale.
inline void tfc_x_load8(device const half* X, int gm, int k, int K, bool k8, thread half4& lo, thread half4& hi) {
    if (k8) {
        float4 raw = *(device const float4*)(X + gm * K + k);
        lo = as_type<half4>(raw.xy);
        hi = as_type<half4>(raw.zw);
    } else {
        tfc_load_half8(X + size_t(gm) * size_t(K) + k, K - k, lo, hi);
    }
}
template <bool K8_>
struct WLoadF16 {
    enum : bool { K8 = K8_ };
    device const half* W; int K;
    inline void operator()(int gn, int k, thread half4& lo, thread half4& hi) const { tfc_x_load8(W, gn, k, K, K8, lo, hi); }
};
struct WLoadQ8 {
    enum : bool { K8 = true };
    device const char* Wq; device const half* Ws; int K, nGroups;
    inline void operator()(int gn, int k, thread half4& lo, thread half4& hi) const {
        device const char* q = Wq + gn * K + k;
        half s = Ws[gn * nGroups + (k >> 5)];
        lo = half4(*(device const char4*)q) * s;
        hi = half4(*(device const char4*)(q + 4)) * s;
    }
};
struct WLoadQ4 {
    enum : bool { K8 = true };
    device const uchar* Wq; device const half* Ws; int K2, nGroups;
    inline void operator()(int gn, int k, thread half4& lo, thread half4& hi) const {
        uchar4 pb = *(device const uchar4*)(Wq + gn * K2 + (k >> 1));
        half s = Ws[gn * nGroups + (k >> 5)];
        lo = half4(half(int(pb.x & 15) - 8), half(int(pb.x >> 4) - 8), half(int(pb.y & 15) - 8), half(int(pb.y >> 4) - 8)) * s;
        hi = half4(half(int(pb.z & 15) - 8), half(int(pb.z >> 4) - 8), half(int(pb.w & 15) - 8), half(int(pb.w >> 4) - 8)) * s;
    }
};

// Global -> registers for one BK step (zero-filled outside M / N / K). Lane idx owns row idx / 4, K values
// (idx % 4) * 8 .. + 7 of the tile, held as two half4 registers. PAIRED: the B tile holds 2 * BN rows, rows
// [0, BN) from weight rows n0 + r (up) and rows [BN, 2 BN) from weight rows N + n0 + (r - BN) (gate).
template <int BM, int BN, int BK, int TPG, bool PAIRED, typename WL>
inline void gemm_sg_fetch(
    device const half* X, WL wl, constant GemmParams& p, int m0, int n0, int k0, uint tid,
    thread half4* ra, thread half4* rb)
{
    constexpr int A_IT = BM * (BK / 8) / TPG, B_IT = (PAIRED ? 2 : 1) * BN * (BK / 8) / TPG;
    const int K = p.K;
    _Pragma("unroll")
    for (int j = 0; j < A_IT; ++j) {
        int idx = int(tid) + j * TPG, r = idx >> 2, c8 = (idx & 3) << 3, gm = m0 + r;
        if (gm < p.M && k0 + c8 < K) tfc_x_load8(X, gm, k0 + c8, K, WL::K8, ra[2 * j], ra[2 * j + 1]);
        else { ra[2 * j] = half4(0.0h); ra[2 * j + 1] = half4(0.0h); }
    }
    _Pragma("unroll")
    for (int j = 0; j < B_IT; ++j) {
        int idx = int(tid) + j * TPG, r = idx >> 2, c8 = (idx & 3) << 3;
        const bool gate = PAIRED && r >= BN;
        int gn = n0 + (gate ? r - BN : r);
        if (gn < p.N && k0 + c8 < K) wl(gate ? gn + p.N : gn, k0 + c8, rb[2 * j], rb[2 * j + 1]);
        else { rb[2 * j] = half4(0.0h); rb[2 * j + 1] = half4(0.0h); }
    }
}

// Registers -> one threadgroup tile buffer (rows padded to BK + 8 halves; PAIRED: 2 * BN B rows, gate after up).
template <int BM, int BN, int BK, int TPG, bool PAIRED>
inline void gemm_sg_stash(threadgroup half* sA, threadgroup half* sB, uint tid, thread const half4* ra, thread const half4* rb)
{
    constexpr int A_IT = BM * (BK / 8) / TPG, B_IT = (PAIRED ? 2 : 1) * BN * (BK / 8) / TPG, STRIDE = BK + 8;
    _Pragma("unroll")
    for (int j = 0; j < A_IT; ++j) {
        threadgroup half* d = sA + ((int(tid) + j * TPG) >> 2) * STRIDE + (((int(tid) + j * TPG) & 3) << 3);
        *(threadgroup half4*)d = ra[2 * j];
        *(threadgroup half4*)(d + 4) = ra[2 * j + 1];
    }
    _Pragma("unroll")
    for (int j = 0; j < B_IT; ++j) {
        threadgroup half* d = sB + ((int(tid) + j * TPG) >> 2) * STRIDE + (((int(tid) + j * TPG) & 3) << 3);
        *(threadgroup half4*)d = rb[2 * j];
        *(threadgroup half4*)(d + 4) = rb[2 * j + 1];
    }
}

// PAIRED (GLU / SWIGLU): one A tile feeds two accumulator sets, acc (up rows) and acc2 (gate rows) from a B tile
// of 2 * BN rows staged in the same step. Each accumulator sees its k values in the same order as the unpaired
// kernel, so the result is bit-identical to the previous paired kernels; what changed is the schedule (one A
// stage, one prefetch, two barriers per K step instead of a B re-stage and four barriers, unrolled loops).
template <int BM, int BN, int BK, int SG_M, int SG_N, bool PAIRED, typename WL>
inline void gemm_sg_core(
    device const half* X, WL wl, device const float* bias, device void* out, constant GemmParams& p,
    threadgroup half* sA, threadgroup half* sB, threadgroup float* sOut,
    uint2 tgid, uint tid, uint sgid)
{
    constexpr int TPG = SG_M * SG_N * 32;
    constexpr int TM = (BM / SG_M) / 8;
    constexpr int TN = (BN / SG_N) / 8;
    constexpr int STRIDE = BK + 8;
    constexpr int A_VECS = BM * (BK / 8), B_VECS = BN * (BK / 8);   // 8-half groups per tile
    constexpr int A_IT = A_VECS / TPG, B_IT = (PAIRED ? 2 : 1) * B_VECS / TPG;
    static_assert(A_VECS % TPG == 0 && ((PAIRED ? 2 : 1) * B_VECS) % TPG == 0, "tile load must divide evenly over the threadgroup");
    static_assert(BK == 32, "row/col decode in gemm_sg_fetch assumes 4 groups of 8 halves per BK row");

    int m0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    if (m0 >= p.M || n0 >= p.N) return;

    int sg_m = int(sgid) / SG_N;
    int sg_n = int(sgid) % SG_N;
    uint lane = tid & 31;
    int K = p.K;

    simdgroup_float8x8 acc[TM][TN];
    simdgroup_float8x8 acc2[PAIRED ? TM : 1][PAIRED ? TN : 1];
    _Pragma("unroll")
    for (int im = 0; im < TM; ++im)
        _Pragma("unroll")
        for (int in = 0; in < TN; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            if (PAIRED) acc2[PAIRED ? im : 0][PAIRED ? in : 0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    half4 ra[2 * A_IT], rb[2 * B_IT];
    gemm_sg_fetch<BM, BN, BK, TPG, PAIRED>(X, wl, p, m0, n0, 0, tid, ra, rb);
    for (int k0 = 0; k0 < K; k0 += BK) {
        gemm_sg_stash<BM, BN, BK, TPG, PAIRED>(sA, sB, tid, ra, rb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // tile k0 + BK is fetched into registers while the MMAs below run on tile k0
        if (k0 + BK < K) gemm_sg_fetch<BM, BN, BK, TPG, PAIRED>(X, wl, p, m0, n0, k0 + BK, tid, ra, rb);
        _Pragma("unroll")
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a[TM];
            simdgroup_half8x8 b[TN];
            _Pragma("unroll")
            for (int im = 0; im < TM; ++im)
                simdgroup_load(a[im], sA + ((sg_m * TM + im) * 8) * STRIDE + kk, STRIDE);
            _Pragma("unroll")
            for (int in = 0; in < TN; ++in)
                simdgroup_load(b[in], sB + ((sg_n * TN + in) * 8) * STRIDE + kk, STRIDE, 0, true);
            simdgroup_half8x8 b2[PAIRED ? TN : 1];
            if (PAIRED) {
                _Pragma("unroll")
                for (int in = 0; in < TN; ++in)
                    simdgroup_load(b2[PAIRED ? in : 0], sB + (BN + (sg_n * TN + in) * 8) * STRIDE + kk, STRIDE, 0, true);
            }
            _Pragma("unroll")
            for (int im = 0; im < TM; ++im)
                _Pragma("unroll")
                for (int in = 0; in < TN; ++in)
                    simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
            if (PAIRED) {
                _Pragma("unroll")
                for (int im = 0; im < TM; ++im)
                    _Pragma("unroll")
                    for (int in = 0; in < TN; ++in)
                        simdgroup_multiply_accumulate(acc2[PAIRED ? im : 0][PAIRED ? in : 0], a[im], b2[PAIRED ? in : 0],
                                                      acc2[PAIRED ? im : 0][PAIRED ? in : 0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);   // the next stash overwrites the tile
    }

    // PAIRED: sOut holds 2 * SG_M * SG_N * 64 floats, the gate scratch of simdgroup s at s * 64 + SG_M * SG_N * 64.
    threadgroup float* myOut = sOut + sgid * 64;
    threadgroup float* myOut2 = myOut + SG_M * SG_N * 64;
    _Pragma("unroll")
    for (int im = 0; im < TM; ++im) {
        int rm = m0 + (sg_m * TM + im) * 8;
        _Pragma("unroll")
        for (int in = 0; in < TN; ++in) {
            int cn = n0 + (sg_n * TN + in) * 8;
            // The 8x8 scratch is written by simdgroup_store and read back by other lanes: fence before the read,
            // and again before the next tile's store overwrites it. An M1 does not order them with a
            // simdgroup_barrier. All SIMD groups must reach a threadgroup_barrier, so none skips its outer tiles.
            simdgroup_store(acc[im][in], myOut, 8);
            if (PAIRED) simdgroup_store(acc2[PAIRED ? im : 0][PAIRED ? in : 0], myOut2, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (PAIRED) store_tile_paired(myOut, myOut2, bias, out, rm, cn, p.M, p.N, lane);
            else store_tile_single(myOut, bias, out, rm, cn, p.M, p.N, p.scale, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Paired tile BM x BN. Measured on M3 Pro (bench_core_fusion --only glu, vs gemm_sg at 2N + an activation pass):
// with both accumulator sets live, 64x64 holds 32 8x8 float accumulators per simdgroup and ran 3.4x slower than
// the unfused path, and 16x32 / 32x32 ran 10-20 % slower; computed as two BM x BN/2 column halves (the same
// accumulator count as the unpaired BM x BN kernel) they match or beat it. 32x64 is fastest unsplit.
// The output tile and therefore the engines' dispatch grid ((N + BN - 1) / BN, (M + BM - 1) / BM) are unchanged.
template <bool B> struct TfBool {};
template <int BM, int BN, int BK, int SG_M, int SG_N, typename WL>
inline void gemm_sg_paired_impl(
    device const half* X, WL wl, device const float* bias, device void* out, constant GemmParams& p,
    threadgroup half* sA, threadgroup half* sB, threadgroup float* sOut, uint2 tgid, uint tid, uint sgid, TfBool<true>)
{
    // half h of output tile tgid.x is column tile 2 * tgid.x + h of width BN / 2; the barrier keeps the second
    // half's first stash behind every simdgroup's last epilogue read of the shared scratch.
    for (int h = 0; h < 2; ++h) {
        gemm_sg_core<BM, BN / 2, BK, SG_M, SG_N, true>(X, wl, bias, out, p, sA, sB, sOut, uint2(tgid.x * 2 + uint(h), tgid.y), tid, sgid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
template <int BM, int BN, int BK, int SG_M, int SG_N, typename WL>
inline void gemm_sg_paired_impl(
    device const half* X, WL wl, device const float* bias, device void* out, constant GemmParams& p,
    threadgroup half* sA, threadgroup half* sB, threadgroup float* sOut, uint2 tgid, uint tid, uint sgid, TfBool<false>)
{
    gemm_sg_core<BM, BN, BK, SG_M, SG_N, true>(X, wl, bias, out, p, sA, sB, sOut, tgid, tid, sgid);
}
template <int BM, int BN, int BK, int SG_M, int SG_N, typename WL>
inline void gemm_sg_paired(
    device const half* X, WL wl, device const float* bias, device void* out, constant GemmParams& p,
    threadgroup half* sA, threadgroup half* sB, threadgroup float* sOut, uint2 tgid, uint tid, uint sgid)
{
    constexpr bool kSplit = !(BM == 32 && BN == 64);
    gemm_sg_paired_impl<BM, BN, BK, SG_M, SG_N>(X, wl, bias, out, p, sA, sB, sOut, tgid, tid, sgid, TfBool<kSplit>{});
}

#define TF_GEMM_SG_SMEM(BM, BN, BK, SG_M, SG_N)                       \
    threadgroup half sA[BM * (BK + 8)];                               \
    threadgroup half sB[BN * (BK + 8)];                               \
    threadgroup float sOut[SG_M * SG_N * 64]
#define TF_GEMM_SG_SMEM_PAIRED(BM, BN, BK, SG_M, SG_N)                \
    threadgroup half sA[BM * (BK + 8)];                               \
    threadgroup half sB[2 * BN * (BK + 8)];                           \
    threadgroup float sOut[2 * SG_M * SG_N * 64]

template <int BM, int BN, int BK, int SG_M, int SG_N>
kernel void gemm_sg_f16(
    device const half* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device void* out [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    TF_GEMM_SG_SMEM(BM, BN, BK, SG_M, SG_N);
    if ((p.K & 7) == 0) gemm_sg_core<BM, BN, BK, SG_M, SG_N, false>(X, WLoadF16<true>{W, p.K}, bias, out, p, sA, sB, sOut, tgid, tid, sgid);
    else gemm_sg_core<BM, BN, BK, SG_M, SG_N, false>(X, WLoadF16<false>{W, p.K}, bias, out, p, sA, sB, sOut, tgid, tid, sgid);
}

// =========================================================================
// 2. PAIRED FP16 GEMM (GLU / SWIGLU only!)
// =========================================================================
template <int BM, int BN, int BK, int SG_M, int SG_N>
kernel void gemm_sg_glu_f16(
    device const half* X [[buffer(0)]],
    device const half* W [[buffer(1)]],      // [2N, K]: rows [0, N) up, [N, 2N) gate
    device const float* bias [[buffer(2)]],  // [2N] (HAS_BIAS)
    device void* out [[buffer(3)]],          // [M, N] f16
    constant GemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    TF_GEMM_SG_SMEM_PAIRED(BM, BN, BK, SG_M, SG_N);
    if ((p.K & 7) == 0) gemm_sg_paired<BM, BN, BK, SG_M, SG_N>(X, WLoadF16<true>{W, p.K}, bias, out, p, sA, sB, sOut, tgid, tid, sgid);
    else gemm_sg_paired<BM, BN, BK, SG_M, SG_N>(X, WLoadF16<false>{W, p.K}, bias, out, p, sA, sB, sOut, tgid, tid, sgid);
}

// =========================================================================
// 3. NON-PAIRED Q8_G32 GEMM (2x less DRAM, shared register-prefetch core)
// =========================================================================
template <int BM, int BN, int BK, int SG_M, int SG_N>
kernel void gemm_sg_q8(
    device const half* X [[buffer(0)]],
    device const char* Wq [[buffer(1)]],
    device const half* Ws [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device void* out [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    TF_GEMM_SG_SMEM(BM, BN, BK, SG_M, SG_N);
    gemm_sg_core<BM, BN, BK, SG_M, SG_N, false>(X, WLoadQ8{Wq, Ws, p.K, p.K >> 5}, bias, out, p, sA, sB, sOut, tgid, tid, sgid);
}

// =========================================================================
// 4. PAIRED Q8_G32 GEMM (GLU / SWIGLU only)
// =========================================================================
template <int BM, int BN, int BK, int SG_M, int SG_N>
kernel void gemm_sg_glu_q8(
    device const half* X [[buffer(0)]],
    device const char* Wq [[buffer(1)]],     // [2N, K] int8: rows [0, N) up, [N, 2N) gate
    device const half* Ws [[buffer(2)]],     // [2N, K/32] fp16 scales
    device const float* bias [[buffer(3)]],
    device void* out [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    TF_GEMM_SG_SMEM_PAIRED(BM, BN, BK, SG_M, SG_N);
    gemm_sg_paired<BM, BN, BK, SG_M, SG_N>(X, WLoadQ8{Wq, Ws, p.K, p.K >> 5}, bias, out, p, sA, sB, sOut, tgid, tid, sgid);
}

// =========================================================================
// 5. NON-PAIRED Q4_G32 GEMM (4x less DRAM, shared register-prefetch core)
// =========================================================================
template <int BM, int BN, int BK, int SG_M, int SG_N>
kernel void gemm_sg_q4(
    device const half* X [[buffer(0)]],
    device const uchar* Wq [[buffer(1)]],   // [N, K/2] packed nibbles (+8 offset)
    device const half* Ws [[buffer(2)]],    // [N, K/32] fp16 scales
    device const float* bias [[buffer(3)]],
    device void* out [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    TF_GEMM_SG_SMEM(BM, BN, BK, SG_M, SG_N);
    gemm_sg_core<BM, BN, BK, SG_M, SG_N, false>(X, WLoadQ4{Wq, Ws, p.K >> 1, p.K >> 5}, bias, out, p, sA, sB, sOut, tgid, tid, sgid);
}

// Tile instantiations covering small M/N (high occupancy!) through large M/N
// =========================================================================
// 5b. PAIRED Q4_G32 GEMM (GLU / SWIGLU): [2N, K/2] packed nibbles, rows [0, N) up, [N, 2N) gate
// =========================================================================
template <int BM, int BN, int BK, int SG_M, int SG_N>
kernel void gemm_sg_glu_q4(
    device const half* X [[buffer(0)]],
    device const uchar* Wq [[buffer(1)]],
    device const half* Ws [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device void* out [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    TF_GEMM_SG_SMEM_PAIRED(BM, BN, BK, SG_M, SG_N);
    gemm_sg_paired<BM, BN, BK, SG_M, SG_N>(X, WLoadQ4{Wq, Ws, p.K >> 1, p.K >> 5}, bias, out, p, sA, sB, sOut, tgid, tid, sgid);
}

template [[host_name("gemm_sg_f16_16x32")]]     kernel void gemm_sg_f16<16, 32, 32, 1, 2>(device const half*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_f16_32x32")]]     kernel void gemm_sg_f16<32, 32, 32, 2, 2>(device const half*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_f16_32x64")]]     kernel void gemm_sg_f16<32, 64, 32, 2, 2>(device const half*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_f16_64x64")]]     kernel void gemm_sg_f16<64, 64, 32, 2, 2>(device const half*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);

template [[host_name("gemm_sg_glu_f16_16x32")]] kernel void gemm_sg_glu_f16<16, 32, 32, 1, 2>(device const half*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_glu_f16_32x32")]] kernel void gemm_sg_glu_f16<32, 32, 32, 2, 2>(device const half*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_glu_f16_32x64")]] kernel void gemm_sg_glu_f16<32, 64, 32, 2, 2>(device const half*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_glu_f16_64x64")]] kernel void gemm_sg_glu_f16<64, 64, 32, 2, 2>(device const half*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);

template [[host_name("gemm_sg_q8_16x32")]]      kernel void gemm_sg_q8<16, 32, 32, 1, 2>(device const half*, device const char*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_q8_32x32")]]      kernel void gemm_sg_q8<32, 32, 32, 2, 2>(device const half*, device const char*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_q8_32x64")]]      kernel void gemm_sg_q8<32, 64, 32, 2, 2>(device const half*, device const char*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_q8_64x64")]]      kernel void gemm_sg_q8<64, 64, 32, 2, 2>(device const half*, device const char*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);

template [[host_name("gemm_sg_glu_q8_16x32")]]  kernel void gemm_sg_glu_q8<16, 32, 32, 1, 2>(device const half*, device const char*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_glu_q8_32x32")]]  kernel void gemm_sg_glu_q8<32, 32, 32, 2, 2>(device const half*, device const char*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_glu_q8_32x64")]]  kernel void gemm_sg_glu_q8<32, 64, 32, 2, 2>(device const half*, device const char*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_glu_q8_64x64")]]  kernel void gemm_sg_glu_q8<64, 64, 32, 2, 2>(device const half*, device const char*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);

template [[host_name("gemm_sg_q4_16x32")]]      kernel void gemm_sg_q4<16, 32, 32, 1, 2>(device const half*, device const uchar*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_q4_32x32")]]      kernel void gemm_sg_q4<32, 32, 32, 2, 2>(device const half*, device const uchar*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_q4_32x64")]]      kernel void gemm_sg_q4<32, 64, 32, 2, 2>(device const half*, device const uchar*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_q4_64x64")]]      kernel void gemm_sg_q4<64, 64, 32, 2, 2>(device const half*, device const uchar*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_glu_q4_16x32")]]  kernel void gemm_sg_glu_q4<16, 32, 32, 1, 2>(device const half*, device const uchar*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_glu_q4_32x32")]]  kernel void gemm_sg_glu_q4<32, 32, 32, 2, 2>(device const half*, device const uchar*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_glu_q4_32x64")]]  kernel void gemm_sg_glu_q4<32, 64, 32, 2, 2>(device const half*, device const uchar*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);
template [[host_name("gemm_sg_glu_q4_64x64")]]  kernel void gemm_sg_glu_q4<64, 64, 32, 2, 2>(device const half*, device const uchar*, device const half*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);

// =========================================================================
// 6. ROW NORMS (register-cached, packed_float4 vectorized) + FP32 -> FP16 CAST
// =========================================================================
// One threadgroup per row, any threadgroup size that is a multiple of 32 (engines use 128 / 256).
// Rows are read from device memory ONCE into registers when D/4 <= TF_NORM_NV * tpg (D <= 4096 at
// 128 threads), and the variance is the exact centred sum over the cached values (no E[x^2] - mean^2
// cancellation). Wider rows fall back to a re-reading path with the same results.
// packed_float4 / packed_half4 only need 4-byte / 2-byte alignment, so any D (D % 4 != 0 included)
// and any buffer offset are legal; the D % 4 tail is one scalar per thread for tid < D % 4.

struct NormParams {
    int M, D;
    float eps;
};

// Residual-fused norms: h = x + residual (+ bias), y = half(norm(h) * w (+ b)). h may alias x or residual.
struct FusedNormParams {
    int M, D;
    float eps;
    int has_bias;   // 1: add b after the scale (LayerNorm beta / RMSNorm bias); 0: b is never read
};

constant constexpr int TF_NORM_NV = 4;   // float4 registers per thread (max); D <= 16 * tpg is cached

// Sum over the threadgroup, returned to every thread. sbuf holds one slot per simdgroup (<= 32) and must
// not be reused by another reduction of the same row (each call site has its own slots): one barrier.
inline float tfc_tg_sum(float v, threadgroup float* sbuf, uint tid, uint tpg) {
    v = simd_sum(v);
    if ((tid & 31u) == 0u) sbuf[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    uint nsg = (tpg + 31u) >> 5;
    for (uint j = 0; j < nsg; ++j) t += sbuf[j];
    return t;
}

// Threadgroup sum of a float2, returned to every thread; one barrier (sbuf: 64 floats, not reused per row).
// DEVICE: the barrier also orders device memory, for a caller that then overwrites what other threads read before.
template <bool DEVICE>
inline float2 tfc_tg_sum2(float2 v, threadgroup float* sbuf, uint tid, uint tpg) {
    v = simd_sum(v);
    if ((tid & 31u) == 0u) { sbuf[tid >> 5] = v.x; sbuf[32 + (tid >> 5)] = v.y; }
    if (DEVICE) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 t = float2(0.0f);
    uint nsg = (tpg + 31u) >> 5;
    for (uint j = 0; j < nsg; ++j) t += float2(sbuf[j], sbuf[32 + j]);
    return t;
}

// Register-cached row (D/4 <= NV * tpg): the row is read from device memory exactly once.
template <int NV, bool RESID, bool STORE_H, bool RMS, bool OUT_F16>
inline void tfc_norm_row_cached(
    device const float* xr, device const float* rr, device float* hr,
    device const float* w, device const float* b, bool has_b,
    device void* yr, int D, float eps,
    threadgroup float* sbuf, uint tid, uint tpg)
{
    const int D4 = D >> 2, tail = D & 3, T = int(tpg), it = int(tid);
    device const packed_float4* x4 = (device const packed_float4*)xr;
    device const packed_float4* r4 = (device const packed_float4*)rr;
    device packed_float4* h4 = (device packed_float4*)hr;
    device const packed_float4* w4 = (device const packed_float4*)w;
    device const packed_float4* b4 = (device const packed_float4*)b;
    const bool has_t = it < tail;
    const int ti = (D4 << 2) + it;
    const float invD = 1.0f / float(D);
    float4 c[NV];
    _Pragma("unroll")
    for (int k = 0; k < NV; ++k) {
        int i = it + k * T;
        float4 v = float4(0.0f);
        if (i < D4) {
            v = float4(x4[i]);
            if (RESID) v += float4(r4[i]);
        }
        c[k] = v;
    }
    float tv = 0.0f;
    if (has_t) {
        tv = xr[ti];
        if (RESID) tv += rr[ti];
    }
    // y = (h - sh) * inv - mean_z * inv, evaluated as one fma in shifted coordinates: mean = sh + mean_z is
    // never formed in f32 (for x = [2^24, 2^24 + 2] that sum rounds and the output becomes [0, 2]).
    float sh = 0.0f, inv, nmi = 0.0f;
    if (RMS) {
        float ss = has_t ? tv * tv : 0.0f;
        _Pragma("unroll")
        for (int k = 0; k < NV; ++k) ss += dot(c[k], c[k]);   // padded lanes are exactly 0
        inv = rsqrt(tfc_tg_sum(ss, sbuf, tid, tpg) * invD + eps);
    } else {
        // Shifted single-pass moments (shift = h[0], a value of the row, so |mean - shift| ~ std): one
        // reduction, one barrier, no catastrophic E[x^2] - mean^2 cancellation for offset rows.
        sh = xr[0];
        if (RESID) sh += rr[0];
        float2 a = float2(0.0f);
        _Pragma("unroll")
        for (int k = 0; k < NV; ++k) {
            if (it + k * T < D4) { float4 d = c[k] - sh; a += float2((d.x + d.y) + (d.z + d.w), dot(d, d)); }
        }
        if (has_t) { float d = tv - sh; a += float2(d, d * d); }
        // Thread 0 overwrites the shift below if h or a float y aliases x. A half y does not.
        a = tfc_tg_sum2<STORE_H || !OUT_F16>(a, sbuf, tid, tpg) * invD;
        inv = rsqrt(max(a.y - a.x * a.x, 0.0f) + eps);
        nmi = -a.x * inv;
    }
    _Pragma("unroll")
    for (int k = 0; k < NV; ++k) {
        int i = it + k * T;
        if (i < D4) {
            // h is stored only after the reduction barrier: every read of x / residual (including the shift
            // h[0]) has happened, so h may alias x or residual without a race.
            if (STORE_H) h4[i] = packed_float4(c[k]);
            float4 o = fma(c[k] - sh, float4(inv), float4(nmi)) * float4(w4[i]);
            if (has_b) o += float4(b4[i]);
            if (OUT_F16) ((device packed_half4*)yr)[i] = packed_half4(half4(o));
            else ((device packed_float4*)yr)[i] = packed_float4(o);
        }
    }
    if (has_t) {
        if (STORE_H) hr[ti] = tv;
        float o = fma(tv - sh, inv, nmi) * w[ti];
        if (has_b) o += b[ti];
        if (OUT_F16) ((device half*)yr)[ti] = half(o);
        else ((device float*)yr)[ti] = o;
    }
}

// One normalised row. RESID: h = x + r is formed (and stored to hout when STORE_H). RMS: no centring.
// OUT_F16: y is half, else float (may alias x for the in-place LayerNorm).
template <bool RESID, bool STORE_H, bool RMS, bool OUT_F16>
inline void tfc_norm_row(
    device const float* xr, device const float* rr, device float* hr,
    device const float* w, device const float* b, bool has_b,
    device void* yr, int D, float eps,
    threadgroup float* sbuf /* 64 floats */, uint tid, uint tpg)
{
    const int D4 = D >> 2, T = int(tpg), it = int(tid);
    const float invD = 1.0f / float(D);

    // NV = 1 for the common D/4 <= tpg rows (fewest registers, highest occupancy), else NV = TF_NORM_NV.
    if (D4 <= T) {
        tfc_norm_row_cached<1, RESID, STORE_H, RMS, OUT_F16>(xr, rr, hr, w, b, has_b, yr, D, eps, sbuf, tid, tpg);
        return;
    }
    if (D4 <= TF_NORM_NV * T) {
        tfc_norm_row_cached<TF_NORM_NV, RESID, STORE_H, RMS, OUT_F16>(xr, rr, hr, w, b, has_b, yr, D, eps, sbuf, tid, tpg);
        return;
    }

    // Wide rows: pass 1 forms h (written back when STORE_H, then re-read from there) and the moments, pass 2 the
    // output. Every element is owned by one thread. LayerNorm uses the same shifted moments as the cached path;
    // the shift is read before any h store, and a barrier orders that read before h may overwrite x / residual.
    device const float* src = (RESID && STORE_H) ? (device const float*)hr : xr;
    float sh = 0.0f;
    if (!RMS) {
        sh = xr[0];
        if (RESID) sh += rr[0];
        if (RESID && STORE_H) threadgroup_barrier(mem_flags::mem_device);
    }
    float2 a = float2(0.0f);
    for (int i = it; i < D; i += T) {
        float v = xr[i];
        if (RESID) { v += rr[i]; if (STORE_H) hr[i] = v; }
        float z = v - sh;
        a += float2(z, z * z);
    }
    float inv, nmi = 0.0f;
    if (RMS) {
        inv = rsqrt(tfc_tg_sum(a.y, sbuf, tid, tpg) * invD + eps);
    } else {
        a = tfc_tg_sum2<!OUT_F16>(a, sbuf, tid, tpg) * invD;   // a float y may alias x
        inv = rsqrt(max(a.y - a.x * a.x, 0.0f) + eps);
        nmi = -a.x * inv;
    }
    for (int i = it; i < D; i += T) {
        float v = src[i];
        if (RESID && !STORE_H) v += rr[i];
        float o = fma(v - sh, inv, nmi) * w[i];
        if (has_b) o += b[i];
        if (OUT_F16) ((device half*)yr)[i] = half(o);
        else ((device float*)yr)[i] = o;
    }
}

kernel void layernorm_f32_to_f16(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M || p.D <= 0) return;
    threadgroup float sbuf[64];
    size_t off = size_t(row) * size_t(p.D);
    tfc_norm_row<false, false, false, true>(x + off, x + off, nullptr, w, b, true, y + off, p.D, p.eps, sbuf, tid, tpg);
}

kernel void layernorm_f32_inplace(
    device float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M || p.D <= 0) return;
    threadgroup float sbuf[64];
    size_t off = size_t(row) * size_t(p.D);
    tfc_norm_row<false, false, false, false>(x + off, x + off, nullptr, w, b, true, x + off, p.D, p.eps, sbuf, tid, tpg);
}

// h = x + residual (f32, written back: the residual stream), y = half(LayerNorm(h) * w + b) in ONE pass.
kernel void fused_residual_layernorm_f32_to_f16(
    device const float* x        [[buffer(0)]],
    device const float* residual [[buffer(1)]],
    device const float* w        [[buffer(2)]],
    device const float* b        [[buffer(3)]],
    device float* h              [[buffer(4)]],
    device half* y               [[buffer(5)]],
    constant FusedNormParams& p  [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M || p.D <= 0) return;
    threadgroup float sbuf[64];
    size_t off = size_t(row) * size_t(p.D);
    tfc_norm_row<true, true, false, true>(x + off, residual + off, h + off, w, b, p.has_bias != 0, y + off, p.D, p.eps, sbuf, tid, tpg);
}

// h = x + residual (f32, written back), y = half(h / sqrt(mean(h^2) + eps) * w (+ b)) in ONE pass.
kernel void fused_residual_rmsnorm_f32_to_f16(
    device const float* x        [[buffer(0)]],
    device const float* residual [[buffer(1)]],
    device const float* w        [[buffer(2)]],
    device const float* b        [[buffer(3)]],
    device float* h              [[buffer(4)]],
    device half* y               [[buffer(5)]],
    constant FusedNormParams& p  [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M || p.D <= 0) return;
    threadgroup float sbuf[64];
    size_t off = size_t(row) * size_t(p.D);
    tfc_norm_row<true, true, true, true>(x + off, residual + off, h + off, w, b, p.has_bias != 0, y + off, p.D, p.eps, sbuf, tid, tpg);
}

// One element per thread (dispatchThreads(N)): the ABI every existing engine uses.
kernel void cast_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant int& N [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) < N) dst[gid] = half(src[gid]);
}

// Four elements per thread (dispatchThreads(ceil(N / 4))): one 16 B load + one 8 B store per thread.
kernel void cast_f32_to_f16_v4(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant int& N [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int i = int(gid) << 2;
    if (i + 3 < N) {
        ((device packed_half4*)(dst + i))[0] = packed_half4(half4(float4(((device const packed_float4*)(src + i))[0])));
    } else {
        for (; i < N; ++i) dst[i] = half(src[i]);
    }
}

// =========================================================================
// 7. FUSED QKV SPLIT + 1D RoPE + KV-CACHE SCATTER (FP16)
// =========================================================================
// qkv:   [B, S, (Hq + 2 * Hkv) * D] half (packed projection output: Q heads, then K heads, then V heads)
// q_out: [B, Hq, S, D] half          (rotated)
// k/v:   [B, Hkv, max_seq, D] half   (K rotated) written at slot pos_offset + s
// RoPE angle (pos_offset + s) * theta^(-2i / rope_dims), fp32, precise sin/cos. rope_dims even, <= D; dims >=
// rope_dims pass through. interleaved = 0: rotate_half pairs (i, i + rope_dims / 2) (NeoX / HF); 1: pairs
// (2i, 2i + 1) (GPT-J). Launch through tfmetal::encode_qkv_rope_scatter, which validates the shape and picks
// the grid: dispatchThreads(units, Hq + 2 * Hkv, B * S) with
//   D % 4 == 0 and rope_dims % 4 == 0: units = D / 4, each thread moves 4 values (two pairs / one half4).
//   otherwise (odd D, rope_dims % 4 == 2): units = rope_dims / 2 + (D - rope_dims), one pair or one element.
struct QkvRopeParams {
    int B, S, Hq, Hkv, D, rope_dims, max_seq, pos_offset, interleaved;
    float log2_theta;
};

inline float2 tfc_rope_cs(float pos, int i, int rd, float log2_theta) {
    float ang = pos * exp2(-float(2 * i) / float(rd) * log2_theta);
    return float2(precise::cos(ang), precise::sin(ang));
}

kernel void fused_qkv_rope_kv_scatter_f16(
    device const half* qkv     [[buffer(0)]],
    device half* q_out         [[buffer(1)]],
    device half* k_cache       [[buffer(2)]],
    device half* v_cache       [[buffer(3)]],
    constant QkvRopeParams& p  [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int t = int(gid.x), head = int(gid.y), tok = int(gid.z);
    const int D = p.D, rd = p.rope_dims, Hq = p.Hq, Hkv = p.Hkv;
    const bool vec4 = ((D | rd) & 3) == 0;
    const int units = vec4 ? (D >> 2) : (rd >> 1) + (D - rd);
    if (t >= units || head >= Hq + 2 * Hkv || tok >= p.B * p.S || (rd & 1) || rd < 0 || rd > D) return;
    const int bb = tok / p.S, s = tok - bb * p.S;
    const int slot = p.pos_offset + s;
    if (slot < 0 || slot >= p.max_seq) return;

    device const half* src = qkv + (size_t(tok) * size_t(Hq + 2 * Hkv) + size_t(head)) * size_t(D);
    device half* dst;
    bool rot = head < Hq + Hkv;
    if (head < Hq) {
        dst = q_out + ((size_t(bb) * size_t(Hq) + size_t(head)) * size_t(p.S) + size_t(s)) * size_t(D);
    } else {
        int kh = rot ? head - Hq : head - Hq - Hkv;
        size_t off = ((size_t(bb) * size_t(Hkv) + size_t(kh)) * size_t(p.max_seq) + size_t(slot)) * size_t(D);
        dst = (rot ? k_cache : v_cache) + off;
    }
    const float pos = float(slot);

    if (!vec4) {
        // Scalar fallback: on Q / K heads unit t < rope_dims / 2 rotates pair t and the rest copy one
        // pass-through element each.
        const int hp = rd >> 1;
        if (!rot) {
            // V: copy elements t and t + units (units >= D / 2), so every element is written exactly once.
            dst[t] = src[t];
            if (t + units < D) dst[t + units] = src[t + units];
            return;
        }
        if (t >= hp) { int e = rd + (t - hp); dst[e] = src[e]; return; }
        int i0 = p.interleaved ? 2 * t : t, i1 = p.interleaved ? 2 * t + 1 : t + hp;
        float2 cs = tfc_rope_cs(pos, t, rd, p.log2_theta);
        float a = float(src[i0]), bv = float(src[i1]);
        dst[i0] = half(a * cs.x - bv * cs.y);
        dst[i1] = half(bv * cs.x + a * cs.y);
        return;
    }

    const int nrot = rd >> 2;   // threads that rotate (4 values = 2 pairs each)
    if (!rot || t >= nrot) {
        int e = rot ? rd + ((t - nrot) << 2) : (t << 2);
        ((device packed_half4*)(dst + e))[0] = ((device const packed_half4*)(src + e))[0];
        return;
    }
    const int i0 = 2 * t, i1 = 2 * t + 1;   // the two frequency indices of this thread
    float2 c0 = tfc_rope_cs(pos, i0, rd, p.log2_theta), c1 = tfc_rope_cs(pos, i1, rd, p.log2_theta);
    if (p.interleaved) {
        float4 v = float4(half4(((device const packed_half4*)(src + 4 * t))[0]));
        float4 o = float4(v.x * c0.x - v.y * c0.y, v.y * c0.x + v.x * c0.y,
                          v.z * c1.x - v.w * c1.y, v.w * c1.x + v.z * c1.y);
        ((device packed_half4*)(dst + 4 * t))[0] = packed_half4(half4(o));
    } else {
        const int hr = rd >> 1;
        float2 a = float2(half2(((device const packed_half2*)(src + i0))[0]));
        float2 bv = float2(half2(((device const packed_half2*)(src + i0 + hr))[0]));
        float2 oa = float2(a.x * c0.x - bv.x * c0.y, a.y * c1.x - bv.y * c1.y);
        float2 ob = float2(bv.x * c0.x + a.x * c0.y, bv.y * c1.x + a.y * c1.y);
        ((device packed_half2*)(dst + i0))[0] = packed_half2(half2(oa));
        ((device packed_half2*)(dst + i0 + hr))[0] = packed_half2(half2(ob));
    }
}
