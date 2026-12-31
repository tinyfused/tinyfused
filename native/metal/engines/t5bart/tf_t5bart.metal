// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal T5 / mT5 / UMT5 / BART / mBART Kernels (tf_t5bart.metal)
// Single-encoder simdgroup GEMM + half4 GEMV + W4 masked attention + fast-math-safe GeGLU.
// Strictly Spec N8 compliant: ZERO simdgroup_barrier, uniform threadgroup_barrier control flow.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline float t5b_erf(float x) {
    float s = x < 0.0f ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(clamp(-ax * ax, -80.0f, 0.0f));
    return s * y;
}
static inline float t5b_gelu(float x) { return 0.5f * x * (1.0f + t5b_erf(x * 0.70710678118654752440f)); }
static inline float t5b_gelu_tanh(float x) {
    // Clamp before tanh so Metal -ffast-math never yields inf/inf = NaN for |x| > 10.7 (Flan-T5 GeGLU!).
    float c = clamp(0.7978845608028654f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(c));
}

struct EmbedParams {
    int B, S, D, vocab_size, max_pos, pos_offset, pos_start;
    int has_pos_emb, has_emb_ln, is_rms, is_pre_ln;
    float emb_scale, eps;
};
struct NormParams      { int M, D, is_rms, has_bias, write_f32, write_f16; float eps; };
struct RelBiasParams   { int S, H, num_buckets, max_distance, bidirectional; };
struct AttnParams      {
    int B, S_q, S_k, H, Dh, is_causal, step_offset, has_rel, q_stride, kv_max, rel_center, has_mask;
    float scale;
};
struct KVScatterParams { int B, S, H, Dh, max_steps, step_offset, src_stride, k_off, v_off; };
struct ResNormParams   { int M, D, is_rms, has_bias, do_ln, is_pre_ln, write_xnorm; float eps; float out_scale; };
struct ActParams       { int M, N, act_type, has_bias; };
struct BiasF16Params   { int M, N; };
struct SliceScaleParams{ int M, N, N_pad, has_bias; float scale; };
struct ArgmaxParams    { int B, V; };
struct ArgmaxPartParams{ int B, V, V_stride, n_parts; };
struct QkvScatterM1Params { int K, H, Dh, max_steps, step_offset, has_bias; };
struct StepUpdateParams{ int B, step, total_steps, pad_id, eos_id; };
struct GemmParams      {
    int M, N, K;
    int out_f32;   // 0 = half, 1 = float
    int accum;     // 0 = overwrite, 1 = C += A @ W^T (only when out_f32 == 1)
    int has_bias;  // 0 = no bias, 1 = add bias[n]
    int act_type;  // -1 = none, 0 = relu, 1 = gelu, 2 = gelu_tanh, 3 = geglu (W has [2*N, K])
    float scale;   // output multiplier (1.0f normally, d_model^-0.5 for T5 tied lm_head)
};

static inline float t5b_apply_act(float v, int act_type) {
    if (act_type == 0) return max(v, 0.0f);
    if (act_type == 1) return t5b_gelu(v);
    if (act_type == 2) return t5b_gelu_tanh(v);
    return v;
}

// =========================================================================
// 1. High-Bandwidth 128-bit (half4 x 2) GEMV for M == 1 (B=1 decode!)
//    2 simdgroups (64 threads) per TG, 2 output cols per simdgroup -> 4 cols/TG
//    (128 TGs for D=512 -> 7+ TGs/core on M3 Pro for full memory latency hiding!).
//    For act_type == 3 (GeGLU): 1 output col (gate + up) per simdgroup -> 2 cols/TG.
//    Zero threadgroup_barrier needed!
// =========================================================================
struct half8_t { half4 a; half4 b; };

kernel void t5b_gemv_m1_nt_f16(
    device const half* X       [[buffer(0)]],
    device const half* W       [[buffer(1)]],
    device const float* bias   [[buffer(2)]],
    device void* out           [[buffer(3)]],
    constant GemmParams& p     [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int K = p.K;
    int k8_end = K >> 3;
    int k4_tail = (K >> 2) & 1;
    device const half8_t* x8 = (device const half8_t*)X;

    if (p.act_type == 3) {
        int n = int(tgid) * 2 + int(sgid);
        if (n >= p.N) return;
        device const half8_t* wg = (device const half8_t*)(W + size_t(n) * size_t(K));
        device const half8_t* wu = (device const half8_t*)(W + size_t(n + p.N) * size_t(K));
        float g = 0.0f, u = 0.0f;
        for (int k = int(lane); k < k8_end; k += 32) {
            half8_t xv = x8[k];
            float4 xa = float4(xv.a), xb = float4(xv.b);
            half8_t wgv = wg[k], wuv = wu[k];
            g += dot(xa, float4(wgv.a)) + dot(xb, float4(wgv.b));
            u += dot(xa, float4(wuv.a)) + dot(xb, float4(wuv.b));
        }
        if (k4_tail && lane == 0) {
            int k4 = k8_end << 1;
            float4 xv = float4(((device const half4*)X)[k4]);
            g += dot(xv, float4(((device const half4*)(W + size_t(n) * size_t(K)))[k4]));
            u += dot(xv, float4(((device const half4*)(W + size_t(n + p.N) * size_t(K)))[k4]));
        }
        g = simd_sum(g); u = simd_sum(u);
        if (lane == 0) {
            if (p.has_bias) { g += bias[n]; u += bias[n + p.N]; }
            ((device half*)out)[n] = half(clamp(t5b_gelu_tanh(g) * u, -65504.0f, 65504.0f));
        }
        return;
    }

    int n0 = (int(tgid) * 2 + int(sgid)) * 2;
    if (n0 >= p.N) return;
    int n1 = n0 + 1;
    bool has1 = (n1 < p.N);
    device const half8_t* w0 = (device const half8_t*)(W + size_t(n0) * size_t(K));
    device const half8_t* w1 = has1 ? (device const half8_t*)(W + size_t(n1) * size_t(K)) : w0;

    float a0 = 0.0f, a1 = 0.0f;
    for (int k = int(lane); k < k8_end; k += 32) {
        half8_t xv = x8[k];
        float4 xa = float4(xv.a), xb = float4(xv.b);
        half8_t w0v = w0[k];
        a0 += dot(xa, float4(w0v.a)) + dot(xb, float4(w0v.b));
        if (has1) {
            half8_t w1v = w1[k];
            a1 += dot(xa, float4(w1v.a)) + dot(xb, float4(w1v.b));
        }
    }
    if (k4_tail && lane == 0) {
        int k4 = k8_end << 1;
        float4 xv = float4(((device const half4*)X)[k4]);
        a0 += dot(xv, float4(((device const half4*)(W + size_t(n0) * size_t(K)))[k4]));
        if (has1) a1 += dot(xv, float4(((device const half4*)(W + size_t(n1) * size_t(K)))[k4]));
    }
    a0 = simd_sum(a0);
    if (has1) a1 = simd_sum(a1);

    if (lane == 0) {
        float y0 = a0 * p.scale + (p.has_bias ? bias[n0] : 0.0f);
        if (p.act_type >= 0) y0 = t5b_apply_act(y0, p.act_type);
        if (p.out_f32) {
            device float* op = (device float*)out;
            op[n0] = p.accum ? (op[n0] + y0) : y0;
        } else {
            ((device half*)out)[n0] = half(clamp(y0, -65504.0f, 65504.0f));
        }
        if (has1) {
            float y1 = a1 * p.scale + (p.has_bias ? bias[n1] : 0.0f);
            if (p.act_type >= 0) y1 = t5b_apply_act(y1, p.act_type);
            if (p.out_f32) {
                device float* op = (device float*)out;
                op[n1] = p.accum ? (op[n1] + y1) : y1;
            } else {
                ((device half*)out)[n1] = half(clamp(y1, -65504.0f, 65504.0f));
            }
        }
    }
}

// =========================================================================
// 2. Multi-row 128-bit FP32-accum GEMV for 2 <= M <= 4 (zero barriers, exact FP32!)
//    Reads each W element ONCE for all M rows (same BW as M=1, pure FP32 dot,
//    fused scale + bias + act including GeGLU). 64 threads/TG (2 simdgroups).
// =========================================================================
kernel void t5b_gemm_8x32_nt_f16(
    device const half* X       [[buffer(0)]],
    device const half* W       [[buffer(1)]],
    device const float* bias   [[buffer(2)]],
    device void* out           [[buffer(3)]],
    constant GemmParams& p     [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int M = p.M;
    int K = p.K;
    int k8_end = K >> 3;
    int k4_tail = (K >> 2) & 1;

    if (p.act_type == 3) {
        int n = int(tgid) * 2 + int(sgid);
        if (n >= p.N) return;
        device const half8_t* wg = (device const half8_t*)(W + size_t(n) * size_t(K));
        device const half8_t* wu = (device const half8_t*)(W + size_t(n + p.N) * size_t(K));
        float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = int(lane); k < k8_end; k += 32) {
            half8_t wgv = wg[k], wuv = wu[k];
            float4 wga = float4(wgv.a), wgb = float4(wgv.b);
            float4 wua = float4(wuv.a), wub = float4(wuv.b);
            for (int m = 0; m < M; ++m) {
                half8_t xv = ((device const half8_t*)(X + size_t(m) * size_t(K)))[k];
                float4 xa = float4(xv.a), xb = float4(xv.b);
                g[m] += dot(xa, wga) + dot(xb, wgb);
                u[m] += dot(xa, wua) + dot(xb, wub);
            }
        }
        if (k4_tail && lane == 0) {
            int k4 = k8_end << 1;
            float4 wgv = float4(((device const half4*)(W + size_t(n) * size_t(K)))[k4]);
            float4 wuv = float4(((device const half4*)(W + size_t(n + p.N) * size_t(K)))[k4]);
            for (int m = 0; m < M; ++m) {
                float4 xv = float4(((device const half4*)(X + size_t(m) * size_t(K)))[k4]);
                g[m] += dot(xv, wgv);
                u[m] += dot(xv, wuv);
            }
        }
        for (int m = 0; m < M; ++m) {
            float gm = simd_sum(g[m]);
            float um = simd_sum(u[m]);
            if (lane == 0) {
                if (p.has_bias) { gm += bias[n]; um += bias[n + p.N]; }
                ((device half*)out)[size_t(m) * size_t(p.N) + size_t(n)] =
                    half(clamp(t5b_gelu_tanh(gm) * um, -65504.0f, 65504.0f));
            }
        }
        return;
    }

    int n0 = (int(tgid) * 2 + int(sgid)) * 2;
    if (n0 >= p.N) return;
    int n1 = n0 + 1;
    bool has1 = (n1 < p.N);
    device const half8_t* w0 = (device const half8_t*)(W + size_t(n0) * size_t(K));
    device const half8_t* w1 = has1 ? (device const half8_t*)(W + size_t(n1) * size_t(K)) : w0;

    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = int(lane); k < k8_end; k += 32) {
        half8_t w0v = w0[k];
        float4 w0a = float4(w0v.a), w0b = float4(w0v.b);
        half8_t w1v = has1 ? w1[k] : w0v;
        float4 w1a = float4(w1v.a), w1b = float4(w1v.b);
        for (int m = 0; m < M; ++m) {
            half8_t xv = ((device const half8_t*)(X + size_t(m) * size_t(K)))[k];
            float4 xa = float4(xv.a), xb = float4(xv.b);
            a0[m] += dot(xa, w0a) + dot(xb, w0b);
            if (has1) a1[m] += dot(xa, w1a) + dot(xb, w1b);
        }
    }
    if (k4_tail && lane == 0) {
        int k4 = k8_end << 1;
        float4 w0v = float4(((device const half4*)(W + size_t(n0) * size_t(K)))[k4]);
        float4 w1v = has1 ? float4(((device const half4*)(W + size_t(n1) * size_t(K)))[k4]) : w0v;
        for (int m = 0; m < M; ++m) {
            float4 xv = float4(((device const half4*)(X + size_t(m) * size_t(K)))[k4]);
            a0[m] += dot(xv, w0v);
            if (has1) a1[m] += dot(xv, w1v);
        }
    }
    for (int m = 0; m < M; ++m) {
        float s0 = simd_sum(a0[m]);
        float s1 = has1 ? simd_sum(a1[m]) : 0.0f;
        if (lane == 0) {
            float y0 = s0 * p.scale + (p.has_bias ? bias[n0] : 0.0f);
            if (p.act_type >= 0) y0 = t5b_apply_act(y0, p.act_type);
            size_t idx0 = size_t(m) * size_t(p.N) + size_t(n0);
            if (p.out_f32) {
                device float* op = (device float*)out;
                op[idx0] = p.accum ? (op[idx0] + y0) : y0;
            } else {
                ((device half*)out)[idx0] = half(clamp(y0, -65504.0f, 65504.0f));
            }
            if (has1) {
                float y1 = s1 * p.scale + (p.has_bias ? bias[n1] : 0.0f);
                if (p.act_type >= 0) y1 = t5b_apply_act(y1, p.act_type);
                size_t idx1 = size_t(m) * size_t(p.N) + size_t(n1);
                if (p.out_f32) {
                    device float* op = (device float*)out;
                    op[idx1] = p.accum ? (op[idx1] + y1) : y1;
                } else {
                    ((device half*)out)[idx1] = half(clamp(y1, -65504.0f, 65504.0f));
                }
            }
        }
    }
}

kernel void t5b_step_update(
    device const int* argmax_in [[buffer(0)]],
    device int* dec_ids         [[buffer(1)]],
    device int* finished        [[buffer(2)]],
    device int* gen_out         [[buffer(3)]],
    constant StepUpdateParams& p[[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    int b = int(gid);
    if (b >= p.B) return;
    int tok = finished[b] ? p.pad_id : argmax_in[b];
    if (tok == p.eos_id) finished[b] = 1;
    dec_ids[b] = tok;
    gen_out[size_t(b) * size_t(p.total_steps) + size_t(p.step + 1)] = tok;
}

// =========================================================================
// 2. Single-encoder simdgroup_half8x8 Tiled GEMM (BM=32, BN=64, BK=32, SG=2x2)
//    Grid: (ceil(N/64), ceil(M/32), 1), TG: (128, 1, 1). Uniform barriers only!
// =========================================================================
kernel void t5b_gemm_32x64_nt_f16(
    device const half* X       [[buffer(0)]],
    device const half* W       [[buffer(1)]],
    device const float* bias   [[buffer(2)]],
    device void* out           [[buffer(3)]],
    constant GemmParams& p     [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]])
{
    constexpr int BM = 32, BN = 64, BK = 32, SG_M = 2, SG_N = 2;
    constexpr int TPG = 128, TM = 2, TN = 4, STRIDE = 40;
    constexpr int A_VECS = BM * (BK / 4); // 256
    constexpr int B_VECS = BN * (BK / 4); // 512

    threadgroup half sA[BM * STRIDE];
    threadgroup half sB[BN * STRIDE];

    int m0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    int sg_m = int(sgid) / SG_N;
    int sg_n = int(sgid) % SG_N;
    uint lane = tid & 31;
    int K = p.K;

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll")
    for (int im = 0; im < TM; ++im) {
        _Pragma("unroll")
        for (int in = 0; in < TN; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    bool full_m = (m0 + BM <= p.M);
    bool full_n = (n0 + BN <= p.N);
    bool aligned_k = ((K & 3) == 0);

    for (int k0 = 0; k0 < K; k0 += BK) {
        bool full_k = aligned_k && (k0 + BK <= K);
        if (full_m && full_k) {
            _Pragma("unroll")
            for (int idx = int(tid); idx < A_VECS; idx += TPG) {
                int r = idx >> 3;
                int c4 = (idx & 7) << 2;
                *(threadgroup half4*)(sA + r * STRIDE + c4) =
                    *(device const half4*)(X + size_t(m0 + r) * size_t(K) + k0 + c4);
            }
        } else {
            for (int idx = int(tid); idx < A_VECS; idx += TPG) {
                int r = idx >> 3;
                int c4 = (idx & 7) << 2;
                int gm = m0 + r;
                half4 v = half4(0.0h);
                if (gm < p.M) {
                    int gk = k0 + c4;
                    if (gk + 4 <= K) {
                        v = *(device const half4*)(X + size_t(gm) * size_t(K) + gk);
                    } else if (gk < K) {
                        device const half* xp = X + size_t(gm) * size_t(K) + gk;
                        v.x = xp[0];
                        if (gk + 1 < K) v.y = xp[1];
                        if (gk + 2 < K) v.z = xp[2];
                    }
                }
                *(threadgroup half4*)(sA + r * STRIDE + c4) = v;
            }
        }
        if (full_n && full_k) {
            _Pragma("unroll")
            for (int idx = int(tid); idx < B_VECS; idx += TPG) {
                int r = idx >> 3;
                int c4 = (idx & 7) << 2;
                *(threadgroup half4*)(sB + r * STRIDE + c4) =
                    *(device const half4*)(W + size_t(n0 + r) * size_t(K) + k0 + c4);
            }
        } else {
            for (int idx = int(tid); idx < B_VECS; idx += TPG) {
                int r = idx >> 3;
                int c4 = (idx & 7) << 2;
                int gn = n0 + r;
                half4 v = half4(0.0h);
                if (gn < p.N) {
                    int gk = k0 + c4;
                    if (gk + 4 <= K) {
                        v = *(device const half4*)(W + size_t(gn) * size_t(K) + gk);
                    } else if (gk < K) {
                        device const half* wp = W + size_t(gn) * size_t(K) + gk;
                        v.x = wp[0];
                        if (gk + 1 < K) v.y = wp[1];
                        if (gk + 2 < K) v.z = wp[2];
                    }
                }
                *(threadgroup half4*)(sB + r * STRIDE + c4) = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a[TM];
            simdgroup_half8x8 b[TN];
            _Pragma("unroll")
            for (int im = 0; im < TM; ++im) {
                simdgroup_load(a[im], sA + ((sg_m * TM + im) * 8) * STRIDE + kk, STRIDE);
            }
            _Pragma("unroll")
            for (int in = 0; in < TN; ++in) {
                simdgroup_load(b[in], sB + ((sg_n * TN + in) * 8) * STRIDE + kk, STRIDE, 0, true);
            }
            _Pragma("unroll")
            for (int im = 0; im < TM; ++im) {
                _Pragma("unroll")
                for (int in = 0; in < TN; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[SG_M * SG_N * TN * 64];
    threadgroup float* myOut = sOut + sgid * (TN * 64);
    for (int im = 0; im < TM; ++im) {
        int rm = m0 + (sg_m * TM + im) * 8;
        _Pragma("unroll")
        for (int in = 0; in < TN; ++in) {
            simdgroup_store(acc[im][in], myOut + in * 64, 8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll")
        for (int in = 0; in < TN; ++in) {
            int cn = n0 + (sg_n * TN + in) * 8;
            threadgroup float* tile = myOut + in * 64;
            _Pragma("unroll")
            for (int e = 0; e < 2; ++e) {
                int p64 = int(lane) * 2 + e;
                int gm = rm + (p64 >> 3);
                int gn = cn + (p64 & 7);
                if (gm < p.M && gn < p.N) {
                    float y = tile[p64] * p.scale + (p.has_bias ? bias[gn] : 0.0f);
                    size_t idx = size_t(gm) * size_t(p.N) + size_t(gn);
                    if (p.out_f32) {
                        device float* op = (device float*)out;
                        op[idx] = p.accum ? (op[idx] + y) : y;
                    } else {
                        ((device half*)out)[idx] = half(y);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =========================================================================
// 3. Embedding, Normalization, Relative Position Bias, Masked Attention
// =========================================================================
kernel void t5b_embed_f32(
    device const int* ids [[buffer(0)]],
    device const half* tok_emb [[buffer(1)]],
    device const float* pos_emb [[buffer(2)]],
    device const float* ln_w [[buffer(3)]],
    device const float* ln_b [[buffer(4)]],
    device float* out_res [[buffer(5)]],
    device half* out_xnorm [[buffer(6)]],
    constant EmbedParams& p [[buffer(7)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(bid);
    if (row >= p.B * p.S) return;
    int s = row % p.S;
    int tok = clamp(ids[row], 0, p.vocab_size - 1);
    int pos = p.pos_start + s + p.pos_offset;
    if (p.has_pos_emb) pos = clamp(pos, 0, p.max_pos - 1);

    device const half* te = tok_emb + size_t(tok) * p.D;
    device const float* pe = p.has_pos_emb ? (pos_emb + size_t(pos) * p.D) : nullptr;
    device float* rr = out_res + size_t(row) * p.D;
    device half* yr = out_xnorm + size_t(row) * p.D;

    float s1 = 0.0f, s2 = 0.0f;
    for (int d = int(tid); d < p.D; d += int(tpg)) {
        float v = float(te[d]) * p.emb_scale + (p.has_pos_emb ? pe[d] : 0.0f);
        rr[d] = v;
        if (p.has_emb_ln || p.is_pre_ln) {
            if (!p.is_rms) s1 += v;
            s2 += v * v;
        }
    }
    if (!p.has_emb_ln && !p.is_pre_ln) {
        for (int d = int(tid); d < p.D; d += int(tpg)) yr[d] = half(rr[d]);
        return;
    }
    threadgroup float sm1[8], sm2[8], s_mean, s_inv;
    s1 = simd_sum(s1); s2 = simd_sum(s2);
    uint wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
        if (p.is_rms) { s_mean = 0.0f; s_inv = rsqrt(ts2 / float(p.D) + p.eps); }
        else { float m = ts1 / float(p.D); s_mean = m; s_inv = rsqrt(max(ts2 / float(p.D) - m * m, 0.0f) + p.eps); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean, inv = s_inv;
    for (int d = int(tid); d < p.D; d += int(tpg)) {
        float o = (rr[d] - mean) * inv * ln_w[d] + (!p.is_rms ? ln_b[d] : 0.0f);
        if (p.has_emb_ln && !p.is_pre_ln) rr[d] = o;
        yr[d] = half(o);
    }
}

kernel void t5b_norm_f32_to_f16(
    device float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device half* y_f16 [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(bid);
    if (row >= p.M) return;
    device float* xr = x + size_t(row) * p.D;
    device half* yr = y_f16 + size_t(row) * p.D;
    float s1 = 0.0f, s2 = 0.0f;
    for (int d = int(tid); d < p.D; d += int(tpg)) {
        float v = xr[d]; if (!p.is_rms) s1 += v; s2 += v * v;
    }
    threadgroup float sm1[8], sm2[8], s_mean, s_inv;
    s1 = simd_sum(s1); s2 = simd_sum(s2);
    uint wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
        if (p.is_rms) { s_mean = 0.0f; s_inv = rsqrt(ts2 / float(p.D) + p.eps); }
        else { float m = ts1 / float(p.D); s_mean = m; s_inv = rsqrt(max(ts2 / float(p.D) - m * m, 0.0f) + p.eps); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean, inv = s_inv;
    for (int d = int(tid); d < p.D; d += int(tpg)) {
        float o = (xr[d] - mean) * inv * w[d] + (p.has_bias ? b[d] : 0.0f);
        if (p.write_f32) xr[d] = o;
        if (p.write_f16) yr[d] = half(o);
    }
}

kernel void t5b_rel_bias_1d(
    device const float* rel_embed [[buffer(0)]],
    device float* rel_bias_1d [[buffer(1)]],
    constant RelBiasParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int idx = int(gid.x), h = int(gid.y);
    int span = 2 * p.S - 1;
    if (idx >= span || h >= p.H) return;
    int rel = idx - (p.S - 1);
    int nb = p.num_buckets, bucket = 0;
    if (p.bidirectional) {
        nb >>= 1;
        if (rel > 0) bucket += nb;
        rel = rel < 0 ? -rel : rel;
    } else {
        rel = (rel < 0) ? -rel : 0;
    }
    int max_exact = nb >> 1;
    if (rel < max_exact) bucket += rel;
    else {
        float val = log(float(rel) / float(max_exact)) /
                    log(float(p.max_distance) / float(max_exact)) *
                    float(nb - max_exact);
        int lb = max_exact + int(val);
        if (lb >= nb) lb = nb - 1;
        bucket += lb;
    }
    rel_bias_1d[size_t(h) * span + idx] = rel_embed[size_t(bucket) * p.H + h];
}

kernel void t5b_enc_attn_f16(
    device const half* QKV [[buffer(0)]],
    device const float* rel_bias_1d [[buffer(1)]],
    device const int* enc_mask [[buffer(2)]],
    device half* Out [[buffer(3)]],
    constant AttnParams& p [[buffer(4)]],
    uint3 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int qi = int(bid.x), h = int(bid.y), b = int(bid.z);
    if (qi >= p.S_q || h >= p.H || b >= p.B) return;
    int ID = p.H * p.Dh, stride = 3 * ID, ho = h * p.Dh;
    size_t base = size_t(b) * p.S_q * stride;
    device const float* rb_h = p.has_rel ? (rel_bias_1d + size_t(h) * (2 * p.S_q - 1)) : nullptr;
    device const int* m_row = p.has_mask ? (enc_mask + size_t(b) * p.S_k) : nullptr;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
    int n_el = (p.Dh + 31) >> 5;
    size_t q_off = base + size_t(qi) * stride + ho;
    for (int e = 0; e < n_el; ++e) {
        int d = int(tid) + (e << 5);
        if (d < p.Dh) q_reg[e] = float(QKV[q_off + d]) * p.scale;
    }
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k = 0; k < p.S_k; ++k) {
        if (p.has_mask && m_row[k] == 0) continue;
        size_t ro = base + size_t(k) * stride + ho;
        float dp = 0.0f;
        for (int e = 0; e < n_el; ++e) {
            int d = int(tid) + (e << 5);
            if (d < p.Dh) dp = fma(q_reg[e], float(QKV[ro + ID + d]), dp);
        }
        float sc = simd_sum(dp);
        if (p.has_rel) sc += rb_h[k - qi + (p.S_q - 1)];
        float m_new = max(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(max(m_i - m_new, -80.0f));
        float w = exp(max(sc - m_new, -80.0f));
        l_i = l_i * alpha + w; m_i = m_new;
        for (int e = 0; e < n_el; ++e) {
            int d = int(tid) + (e << 5);
            if (d < p.Dh) acc[e] = fma(w, float(QKV[ro + 2 * ID + d]), acc[e] * alpha);
        }
    }
    float inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device half* dst = Out + (size_t(b) * p.S_q + qi) * ID + ho;
    for (int e = 0; e < n_el; ++e) {
        int d = int(tid) + (e << 5);
        if (d < p.Dh) dst[d] = half(acc[e] * inv);
    }
}

kernel void t5b_kv_scatter(
    device const half* src [[buffer(0)]],
    device half* k_cache [[buffer(1)]],
    device half* v_cache [[buffer(2)]],
    constant KVScatterParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int hd = int(gid.x), bs = int(gid.y);
    int total_hd = p.H * p.Dh;
    if (hd >= total_hd || bs >= p.B * p.S) return;
    int b = bs / p.S, s = bs - b * p.S;
    int h = hd / p.Dh, d = hd - h * p.Dh;
    size_t s_base = size_t(bs) * p.src_stride + hd;
    size_t c_idx = ((size_t(b) * p.H + h) * p.max_steps + (p.step_offset + s)) * p.Dh + d;
    k_cache[c_idx] = src[s_base + p.k_off];
    v_cache[c_idx] = src[s_base + p.v_off];
}

// Vectorized half4 KV scatter (4x fewer threads, coalesced 64-bit stores when Dh % 4 == 0)
kernel void t5b_kv_scatter_v4(
    device const half* src [[buffer(0)]],
    device half* k_cache [[buffer(1)]],
    device half* v_cache [[buffer(2)]],
    constant KVScatterParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int hd4 = int(gid.x), bs = int(gid.y);
    int total_hd4 = (p.H * p.Dh) >> 2;
    if (hd4 >= total_hd4 || bs >= p.B * p.S) return;
    int b = bs / p.S, s = bs - b * p.S;
    int dh4 = p.Dh >> 2;
    int h = hd4 / dh4, d4 = hd4 - h * dh4;
    size_t s_base = size_t(bs) * p.src_stride + size_t(hd4 << 2);
    size_t c_idx = (((size_t(b) * p.H + h) * p.max_steps + (p.step_offset + s)) * p.Dh) + size_t(d4 << 2);
    *(device half4*)(k_cache + c_idx) = *(device const half4*)(src + s_base + p.k_off);
    *(device half4*)(v_cache + c_idx) = *(device const half4*)(src + s_base + p.v_off);
}

// Fast vectorized half2 encoder self-attention for Dh == 64 (used when enc_mask is active)
kernel void t5b_enc_attn_dh64_f16(
    device const half* QKV [[buffer(0)]],
    device const float* rel_bias_1d [[buffer(1)]],
    device const int* enc_mask [[buffer(2)]],
    device half* Out [[buffer(3)]],
    constant AttnParams& p [[buffer(4)]],
    uint3 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int qi = int(bid.x), h = int(bid.y), b = int(bid.z);
    if (qi >= p.S_q || h >= p.H || b >= p.B) return;
    int ID = p.H * 64, stride = 3 * ID, ho = h * 64;
    size_t base = size_t(b) * p.S_q * stride;
    device const float* rb_h = p.has_rel ? (rel_bias_1d + size_t(h) * (2 * p.S_q - 1)) : nullptr;
    device const int* m_row = p.has_mask ? (enc_mask + size_t(b) * p.S_k) : nullptr;

    device const half2* qr2 = (device const half2*)(QKV + base + size_t(qi) * stride + ho);
    float2 qv = float2(qr2[tid]) * p.scale;
    float2 acc = float2(0.0f);
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k = 0; k < p.S_k; ++k) {
        if (p.has_mask && m_row[k] == 0) continue;
        size_t ro = base + size_t(k) * stride + ho;
        float2 kv = float2(((device const half2*)(QKV + ro + ID))[tid]);
        float sc = simd_sum(qv.x * kv.x + qv.y * kv.y);
        if (p.has_rel) sc += rb_h[k - qi + (p.S_q - 1)];
        float m_new = max(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(max(m_i - m_new, -80.0f));
        float w = exp(max(sc - m_new, -80.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        float2 vv = float2(((device const half2*)(QKV + ro + 2 * ID))[tid]);
        acc = fma(float2(w), vv, acc * alpha);
    }
    float inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device half2* dst2 = (device half2*)(Out + (size_t(b) * p.S_q + qi) * ID + ho);
    dst2[tid] = half2(acc * inv);
}

kernel void t5b_kv_attn_f16(
    device const half* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device const float* rel_bias_1d [[buffer(3)]],
    device const int* k_mask [[buffer(4)]],
    device half* Out [[buffer(5)]],
    constant AttnParams& p [[buffer(6)]],
    uint3 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int qi = int(bid.x), h = int(bid.y), b = int(bid.z);
    if (qi >= p.S_q || h >= p.H || b >= p.B) return;
    int ID = p.H * p.Dh;
    device const half* qr = Q + (size_t(b) * p.S_q + qi) * p.q_stride + h * p.Dh;
    device const half* kh = K_cache + (size_t(b) * p.H + h) * p.kv_max * p.Dh;
    device const half* vh = V_cache + (size_t(b) * p.H + h) * p.kv_max * p.Dh;
    device const float* rb_h = p.has_rel ? (rel_bias_1d + size_t(h) * (2 * p.rel_center + 1)) : nullptr;
    device const int* m_row = p.has_mask ? (k_mask + size_t(b) * p.S_k) : nullptr;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
    int n_el = (p.Dh + 31) >> 5;
    for (int e = 0; e < n_el; ++e) {
        int d = int(tid) + (e << 5);
        if (d < p.Dh) q_reg[e] = float(qr[d]) * p.scale;
    }
    int abs_q = p.step_offset + qi;
    int k_end = p.is_causal ? min(p.S_k, abs_q + 1) : p.S_k;

    float m_i = -INFINITY, l_i = 0.0f;
    for (int k = 0; k < k_end; ++k) {
        if (p.has_mask && m_row[k] == 0) continue;
        device const half* kr = kh + size_t(k) * p.Dh;
        float dp = 0.0f;
        for (int e = 0; e < n_el; ++e) {
            int d = int(tid) + (e << 5);
            if (d < p.Dh) dp = fma(q_reg[e], float(kr[d]), dp);
        }
        float sc = simd_sum(dp);
        if (p.has_rel) sc += rb_h[k - abs_q + p.rel_center];
        float m_new = max(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(max(m_i - m_new, -80.0f));
        float w = exp(max(sc - m_new, -80.0f));
        l_i = l_i * alpha + w; m_i = m_new;
        device const half* vr = vh + size_t(k) * p.Dh;
        for (int e = 0; e < n_el; ++e) {
            int d = int(tid) + (e << 5);
            if (d < p.Dh) acc[e] = fma(w, float(vr[d]), acc[e] * alpha);
        }
    }
    float inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device half* dst = Out + (size_t(b) * p.S_q + qi) * ID + h * p.Dh;
    for (int e = 0; e < n_el; ++e) {
        int d = int(tid) + (e << 5);
        if (d < p.Dh) dst[d] = half(acc[e] * inv);
    }
}

// One thread group for each row. With a thread for every 4 channels no channel is read twice.
kernel void t5b_res_norm(
    device float4* res [[buffer(0)]],
    device const float4* bias [[buffer(1)]],
    device const float4* ln_w [[buffer(2)]],
    device const float4* ln_b [[buffer(3)]],
    device half4* xnorm [[buffer(4)]],
    constant ResNormParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int D4 = p.D >> 2, step = int(tpg);
    device float4* r = res + size_t(row) * D4;
    float4 kept = float4(0.0f); // the first value of this thread
    float2 s = float2(0.0f);    // the sums of the values and of their squares
    for (int i = int(tid); i < D4; i += step) {
        float4 v = r[i];
        if (p.has_bias) { v += bias[i]; r[i] = v; }
        if (i < step) kept = v;
        s += float2(p.is_rms ? 0.0f : dot(v, float4(1.0f)), dot(v, v));
    }
    if (!p.do_ln) return;
    threadgroup float2 part[32];
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = float2(0.0f);
    for (uint j = 0; j < nsg; ++j) s += part[j];
    s /= float(p.D);
    const float mean = p.is_rms ? 0.0f : s.x, inv = rsqrt(max(s.y - mean * mean, 0.0f) + p.eps);
    for (int i = int(tid); i < D4; i += step) {
        float4 o = ((i < step ? kept : r[i]) - mean) * inv * ln_w[i];
        if (!p.is_rms) o += ln_b[i];
        if (!p.is_pre_ln) r[i] = o;
        if (p.write_xnorm) xnorm[size_t(row) * D4 + i] = half4(o * p.out_scale);
    }
}

kernel void t5b_bias_act_f16(
    device const half* in_x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* out_x [[buffer(2)]],
    constant ActParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), m = int(gid.y);
    if (c >= p.N || m >= p.M) return;
    if (p.act_type == 3) {
        size_t base = size_t(m) * (2 * p.N);
        float g = float(in_x[base + c]) + (p.has_bias ? bias[c] : 0.0f);
        float u = float(in_x[base + p.N + c]) + (p.has_bias ? bias[p.N + c] : 0.0f);
        float y = clamp(t5b_gelu_tanh(g) * u, -65504.0f, 65504.0f);
        out_x[size_t(m) * p.N + c] = half(y);
        return;
    }
    float v = float(in_x[size_t(m) * p.N + c]) + (p.has_bias ? bias[c] : 0.0f);
    if (p.act_type == 0) v = max(v, 0.0f);
    else if (p.act_type == 1) v = t5b_gelu(v);
    else v = t5b_gelu_tanh(v);
    out_x[size_t(m) * p.N + c] = half(clamp(v, -65504.0f, 65504.0f));
}

kernel void t5b_add_bias_f16(
    device half* x [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant BiasF16Params& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), m = int(gid.y);
    if (c >= p.N || m >= p.M) return;
    size_t idx = size_t(m) * p.N + c;
    x[idx] = half(float(x[idx]) + b[c]);
}

kernel void t5b_scale_bias_slice_f32(
    device const float* src [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant SliceScaleParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int n = int(gid.x), m = int(gid.y);
    if (n >= p.N || m >= p.M) return;
    float v = src[size_t(m) * p.N_pad + n] * p.scale + (p.has_bias ? bias[n] : 0.0f);
    dst[size_t(m) * p.N + n] = v;
}

// Fused self-QKV GEMV + KV-cache scatter for M == 1 decode (eliminates p_kv_scatter dispatch!)
kernel void t5b_gemv_qkv_scatter_m1(
    device const half* X        [[buffer(0)]],
    device const half* W        [[buffer(1)]],
    device const float* bias    [[buffer(2)]],
    device half* q_out          [[buffer(3)]],
    device half* k_cache        [[buffer(4)]],
    device half* v_cache        [[buffer(5)]],
    constant QkvScatterM1Params& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int ID = p.H * p.Dh;
    int N = 3 * ID;
    int n0 = (int(tgid) * 2 + int(sgid)) * 2;
    if (n0 >= N) return;
    int n1 = n0 + 1;
    bool has1 = (n1 < N);
    int K = p.K;
    int k8_end = K >> 3;
    int k4_tail = (K >> 2) & 1;
    device const half8_t* x8 = (device const half8_t*)X;
    device const half8_t* w0 = (device const half8_t*)(W + size_t(n0) * size_t(K));
    device const half8_t* w1 = has1 ? (device const half8_t*)(W + size_t(n1) * size_t(K)) : w0;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = int(lane); k < k8_end; k += 32) {
        half8_t xv = x8[k];
        float4 xa = float4(xv.a), xb = float4(xv.b);
        half8_t w0v = w0[k];
        a0 += dot(xa, float4(w0v.a)) + dot(xb, float4(w0v.b));
        if (has1) {
            half8_t w1v = w1[k];
            a1 += dot(xa, float4(w1v.a)) + dot(xb, float4(w1v.b));
        }
    }
    if (k4_tail && lane == 0) {
        int k4 = k8_end << 1;
        float4 xv = float4(((device const half4*)X)[k4]);
        a0 += dot(xv, float4(((device const half4*)(W + size_t(n0) * size_t(K)))[k4]));
        if (has1) a1 += dot(xv, float4(((device const half4*)(W + size_t(n1) * size_t(K)))[k4]));
    }
    a0 = simd_sum(a0);
    if (has1) a1 = simd_sum(a1);
    if (lane == 0) {
        float vals[2] = { a0, a1 };
        int cnt = has1 ? 2 : 1;
        for (int j = 0; j < cnt; ++j) {
            int n = n0 + j;
            half hv = half(clamp(vals[j] + (p.has_bias ? bias[n] : 0.0f), -65504.0f, 65504.0f));
            if (n < ID) {
                q_out[n] = hv;
            } else if (n < 2 * ID) {
                int hd = n - ID;
                int h = hd / p.Dh, d = hd - h * p.Dh;
                k_cache[(size_t(h) * p.max_steps + p.step_offset) * p.Dh + d] = hv;
            } else {
                int hd = n - 2 * ID;
                int h = hd / p.Dh, d = hd - h * p.Dh;
                v_cache[(size_t(h) * p.max_steps + p.step_offset) * p.Dh + d] = hv;
            }
        }
    }
}

// Two-stage parallel argmax across all GPU cores (64 TGs/row -> 1 TG/row)
kernel void t5b_argmax_part_f32(
    device const float* logits [[buffer(0)]],
    device float* part_vals    [[buffer(1)]],
    device int* part_ids       [[buffer(2)]],
    constant ArgmaxPartParams& p [[buffer(3)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    int part = int(bid.x);
    int b = int(bid.y);
    device const float* row = logits + size_t(b) * size_t(p.V_stride);
    int chunk = (p.V + p.n_parts - 1) / p.n_parts;
    int s0 = part * chunk;
    int s1 = min(s0 + chunk, p.V);
    float bv = -INFINITY;
    int bi = s0;
    for (int i = s0 + int(tid); i < s1; i += 128) {
        float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
    threadgroup float sv[128];
    threadgroup int si[128];
    sv[tid] = bv;
    si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float best_v = sv[0];
        int best_i = si[0];
        for (int j = 1; j < 128; ++j) {
            if (sv[j] > best_v || (sv[j] == best_v && si[j] < best_i)) {
                best_v = sv[j];
                best_i = si[j];
            }
        }
        size_t oidx = size_t(b) * size_t(p.n_parts) + size_t(part);
        part_vals[oidx] = best_v;
        part_ids[oidx] = best_i;
    }
}

kernel void t5b_argmax_final_f32(
    device const float* part_vals [[buffer(0)]],
    device const int* part_ids    [[buffer(1)]],
    device int* out_ids           [[buffer(2)]],
    constant ArgmaxPartParams& p  [[buffer(3)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int b = int(bid);
    size_t base = size_t(b) * size_t(p.n_parts);
    float v = (int(tid) < p.n_parts) ? part_vals[base + tid] : -INFINITY;
    int idx = (int(tid) < p.n_parts) ? part_ids[base + tid] : 0;
    threadgroup float sv[64];
    threadgroup int si[64];
    sv[tid] = v;
    si[tid] = idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float best_v = sv[0];
        int best_i = si[0];
        for (int j = 1; j < p.n_parts; ++j) {
            if (sv[j] > best_v || (sv[j] == best_v && si[j] < best_i)) {
                best_v = sv[j];
                best_i = si[j];
            }
        }
        out_ids[b] = best_i;
    }
}

kernel void t5b_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst        [[buffer(1)]],
    constant int& n         [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int i = int(gid);
    if (i < n) dst[i] = half(src[i]);
}

kernel void t5b_argmax_f32(
    device const float* logits [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    constant ArgmaxParams& p [[buffer(2)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int b = int(bid);
    if (b >= p.B) return;
    device const float* row = logits + size_t(b) * p.V;
    float bv = -INFINITY; int bi = 0;
    for (int i = int(tid); i < p.V; i += int(tpg)) {
        float v = row[i]; if (v > bv) { bv = v; bi = i; }
    }
    threadgroup float sv[256]; threadgroup int si[256];
    sv[tid] = bv; si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float best_v = sv[0]; int best_i = si[0];
        for (uint j = 1; j < tpg; ++j) {
            if (sv[j] > best_v || (sv[j] == best_v && si[j] < best_i)) { best_v = sv[j]; best_i = si[j]; }
        }
        out_ids[b] = best_i;
    }
}
