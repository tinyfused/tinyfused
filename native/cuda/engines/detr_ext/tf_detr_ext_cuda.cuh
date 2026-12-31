// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA DETR Family Kernels (tf_detr_ext_cuda.cuh)
// Covers Package 12: RT-DETR v2, Table Transformer (DETR), and Grounding DINO!
// Incorporates fused multi-scale deformable attention (softmax + L-level bilinear sampling + weighted sum
// in a single pass, zero grid_sample intermediate tensors!).

#include "tf_cnn_core.cuh"

extern "C" __global__ void detr_add_bias_f16(__half* __restrict__ x, const float* __restrict__ b, int M, int D) {
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        size_t i = (size_t)m * D + d;
        x[i] = __float2half(__half2float(x[i]) + b[d]);
    }
}

// Four values per thread, for the FP16 tensors of a caller. Grid: ((n / 4 + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void detr_f16_to_f32(const __half* __restrict__ s, float* __restrict__ d, size_t n) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) if (i + j < n) d[i + j] = __half2float(s[i + j]);
}

extern "C" __global__ void detr_f32_to_f16(const float* __restrict__ s, __half* __restrict__ d, size_t n) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) if (i + j < n) d[i + j] = __float2half(s[i + j]);
}

// =========================================================================
// Attention with free row strides: tf_fa2_mma_impl of tf_cnn_core.cuh (no causal mask), but Q, K / V and the output each
// have their own stride. It reads the output of a projection where it lies: Q, K and V side by side for self-attention, and
// the keys and values of all layers side by side for the memory and the text.
// Grid: ((Sq + 63) / 64, H, B), Block: (128, 1, 1).
// =========================================================================
#if defined(TF_HAS_MMA_SM75) && TF_HAS_MMA_SM75
template <int DH_PAD>
__device__ __forceinline__ void detr_fa2_impl(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half* __restrict__ Out,
    int B, int Sq, int Sk, int H, int Dh, int ldq, int ldkv, int ldo, float scale)
{
    int b  = (int)blockIdx.z;
    int h  = (int)blockIdx.y;
    int q0 = (int)blockIdx.x * 64;
    if (b >= B || h >= H || q0 >= Sq) return;

    int tid   = (int)threadIdx.x; // 0..127 (4 warps)
    int warp  = tid >> 5;         // 0..3 (16 query rows per warp)
    int lane  = tid & 31;
    int grp   = lane >> 2;        // 0..7
    int t_grp = lane & 3;         // 0..3

    size_t b_q_base  = (size_t)b * Sq * ldq + (size_t)h * Dh;
    size_t b_kv_base = (size_t)b * Sk * ldkv + (size_t)h * Dh;
    size_t b_o_base  = (size_t)b * Sq * ldo + (size_t)h * Dh;

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale = scale * LOG2E;

    constexpr int KK = DH_PAD / 16;
    constexpr int NJ = DH_PAD / 8;
    constexpr int K_STRIDE = DH_PAD + 8; // +8 half padding -> 16B aligned & bank-conflict-free!

    // 1. Load Q directly into MMA A-fragments q_reg[KK][4] (ZERO smem, ZERO barrier!)
    int gq0 = q0 + warp * 16 + grp;
    int gq1 = gq0 + 8;
    uint32_t q_reg[KK][4];
    #pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
        int c_lo = kk * 16 + t_grp * 2;
        int c_hi = c_lo + 8;
        if (gq0 < Sq) {
            const __half* qr0 = Q + b_q_base + (size_t)gq0 * ldq;
            if (c_lo + 1 < Dh) {
                float2 f = __half22float2(*reinterpret_cast<const __half2*>(qr0 + c_lo));
                q_reg[kk][0] = tf_pack_f32x2_to_f16x2(f.x * q_scale, f.y * q_scale);
            } else {
                float f0 = (c_lo < Dh) ? (__half2float(qr0[c_lo]) * q_scale) : 0.0f;
                q_reg[kk][0] = tf_pack_f32x2_to_f16x2(f0, 0.0f);
            }
            if (c_hi + 1 < Dh) {
                float2 f = __half22float2(*reinterpret_cast<const __half2*>(qr0 + c_hi));
                q_reg[kk][2] = tf_pack_f32x2_to_f16x2(f.x * q_scale, f.y * q_scale);
            } else {
                float f0 = (c_hi < Dh) ? (__half2float(qr0[c_hi]) * q_scale) : 0.0f;
                q_reg[kk][2] = tf_pack_f32x2_to_f16x2(f0, 0.0f);
            }
        } else {
            q_reg[kk][0] = 0u; q_reg[kk][2] = 0u;
        }
        if (gq1 < Sq) {
            const __half* qr1 = Q + b_q_base + (size_t)gq1 * ldq;
            if (c_lo + 1 < Dh) {
                float2 f = __half22float2(*reinterpret_cast<const __half2*>(qr1 + c_lo));
                q_reg[kk][1] = tf_pack_f32x2_to_f16x2(f.x * q_scale, f.y * q_scale);
            } else {
                float f0 = (c_lo < Dh) ? (__half2float(qr1[c_lo]) * q_scale) : 0.0f;
                q_reg[kk][1] = tf_pack_f32x2_to_f16x2(f0, 0.0f);
            }
            if (c_hi + 1 < Dh) {
                float2 f = __half22float2(*reinterpret_cast<const __half2*>(qr1 + c_hi));
                q_reg[kk][3] = tf_pack_f32x2_to_f16x2(f.x * q_scale, f.y * q_scale);
            } else {
                float f0 = (c_hi < Dh) ? (__half2float(qr1[c_hi]) * q_scale) : 0.0f;
                q_reg[kk][3] = tf_pack_f32x2_to_f16x2(f0, 0.0f);
            }
        } else {
            q_reg[kk][1] = 0u; q_reg[kk][3] = 0u;
        }
    }

    __shared__ __align__(16) __half sK[2][32 * K_STRIDE];
    __shared__ __align__(16) __half sV[2][32 * K_STRIDE];

    float o_acc[NJ][4];
    #pragma unroll
    for (int j = 0; j < NJ; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;

    constexpr int DH4 = DH_PAD >> 2;
    constexpr int DH8 = DH_PAD >> 3;
    const bool fast_async = (Dh == DH_PAD) && ((ldkv & 7) == 0);
    int k_limit = Sk;
    int k_full_end = k_limit & ~31;

    auto load_tile_async = [&](int stage, int k_tile, bool check_sk) {
        #pragma unroll
        for (int idx = tid; idx < 32 * DH8; idx += 128) {
            int r = idx / DH8;
            int c8 = (idx - r * DH8) << 3;
            int gk = k_tile + r;
            bool ok = !check_sk || (gk < Sk);
            size_t ro = b_kv_base + (size_t)(ok ? gk : 0) * ldkv + c8;
            tf_cp_async_16_zero(sK[stage] + r * K_STRIDE + c8, K + ro, ok);
            tf_cp_async_16_zero(sV[stage] + r * K_STRIDE + c8, V + ro, ok);
        }
        tf_cp_async_commit();
    };

    auto load_tile_sync = [&](int stage, int k_tile, bool check_sk) {
        #pragma unroll
        for (int idx = tid; idx < 32 * DH4; idx += 128) {
            int r = idx / DH4;
            int c4 = (idx - r * DH4) << 2;
            int gk = k_tile + r;
            uint2 ku = make_uint2(0u, 0u), vu = make_uint2(0u, 0u);
            if (!check_sk || gk < Sk) {
                if (c4 + 3 < Dh) {
                    size_t ro = b_kv_base + (size_t)gk * ldkv + c4;
                    ku = tf_ld_cs_u2(K + ro);
                    vu = tf_ld_cs_u2(V + ro);
                } else if (c4 < Dh) {
                    size_t ro = b_kv_base + (size_t)gk * ldkv + c4;
                    __half kt[4] = {__float2half(0.0f), __float2half(0.0f), __float2half(0.0f), __float2half(0.0f)};
                    __half vt[4] = {__float2half(0.0f), __float2half(0.0f), __float2half(0.0f), __float2half(0.0f)};
                    for (int e = 0; e < 4 && c4 + e < Dh; ++e) { kt[e] = K[ro + e]; vt[e] = V[ro + e]; }
                    ku = *reinterpret_cast<const uint2*>(kt);
                    vu = *reinterpret_cast<const uint2*>(vt);
                }
            }
            *reinterpret_cast<uint2*>(sK[stage] + r * K_STRIDE + c4) = ku;
            *reinterpret_cast<uint2*>(sV[stage] + r * K_STRIDE + c4) = vu;
        }
    };

    // Phase 1: Mask-free interior tiles with 2-stage cp.async double-buffering on aligned fast path!
    if (k_full_end > 0) {
        int stage = 0;
        if (fast_async) load_tile_async(stage, 0, false);
        for (int k0 = 0; k0 < k_full_end; k0 += 32) {
            if (fast_async) {
                int next_k0 = k0 + 32;
                if (next_k0 < k_full_end) {
                    load_tile_async(stage ^ 1, next_k0, false);
                    tf_cp_async_wait_group<1>();
                } else {
                    tf_cp_async_wait_all();
                }
            } else {
                load_tile_sync(stage, k0, false);
            }
            __syncthreads();

            const __half* curK = sK[stage];
            const __half* curV = sV[stage];
            float s_acc[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int kk = 0; kk < KK; ++kk) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b0, b1;
                    tf_ldmatrix_x2(b0, b1, curK + (nt * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                    tf_mma_m16n8k16_f16_f32_compat(
                        s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                        q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                        b0, b1,
                        s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
                }
            }

            float mb0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                              fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
            float mb1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                              fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
            mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
            mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
            mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
            mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

            if (k0 == 0) {
                m0 = mb0; m1 = mb1; l0 = 0.0f; l1 = 0.0f;
            } else {
                if (mb0 > m0) {
                    float a0 = tf_ex2_ftz(fmaxf(m0 - mb0, -115.0f));
                    #pragma unroll
                    for (int j = 0; j < NJ; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
                    l0 *= a0; m0 = mb0;
                }
                if (mb1 > m1) {
                    float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
                    #pragma unroll
                    for (int j = 0; j < NJ; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
                    l1 *= a1; m1 = mb1;
                }
            }

            float lb0 = 0.0f, lb1 = 0.0f;
            uint32_t p_reg[2][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float p0 = tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f));
                float p1 = tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f));
                float p2 = tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f));
                float p3 = tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f));
                lb0 += p0 + p1; lb1 += p2 + p3;
                p_reg[nt >> 1][(nt & 1) * 2 + 0] = tf_pack_f32x2_to_f16x2(p0, p1);
                p_reg[nt >> 1][(nt & 1) * 2 + 1] = tf_pack_f32x2_to_f16x2(p2, p3);
            }
            lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
            lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
            l0 += lb0; l1 += lb1;

            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                int row_ld = kk * 16 + v_ld_row;
                #pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    uint32_t vb0, vb1;
                    tf_ldmatrix_x2_trans(vb0, vb1, curV + row_ld * K_STRIDE + j * 8);
                    tf_mma_m16n8k16_f16_f32_compat(
                        o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                        p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                        vb0, vb1,
                        o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
                }
            }
            __syncthreads();
            if (fast_async) stage ^= 1;
        }
    }

    // Phase 2: the last, partial tile (k_full_end .. k_limit - 1)
    for (int k0 = k_full_end; k0 < k_limit; k0 += 32) {
        if (fast_async) {
            load_tile_async(0, k0, true);
            tf_cp_async_wait_all();
        } else {
            load_tile_sync(0, k0, true);
        }
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK[0] + (nt * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                tf_mma_m16n8k16_f16_f32_compat(
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                    q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                    b0, b1,
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
            }
        }

        float mb0 = -INFINITY, mb1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int gk0 = k0 + nt * 8 + t_grp * 2;
            int gk1 = gk0 + 1;
            bool v00 = (gk0 < Sk);
            bool v01 = (gk1 < Sk);
            bool v10 = (gk0 < Sk);
            bool v11 = (gk1 < Sk);
            if (!v00) s_acc[nt][0] = -INFINITY;
            if (!v01) s_acc[nt][1] = -INFINITY;
            if (!v10) s_acc[nt][2] = -INFINITY;
            if (!v11) s_acc[nt][3] = -INFINITY;
            mb0 = fmaxf(mb0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            mb1 = fmaxf(mb1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1)); mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1)); mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        if (m0 == -INFINITY) { m0 = mb0; l0 = 0.0f; }
        else if (mb0 > m0) {
            float a0 = tf_ex2_ftz(fmaxf(m0 - mb0, -115.0f));
            #pragma unroll
            for (int j = 0; j < NJ; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
            l0 *= a0; m0 = mb0;
        }
        if (m1 == -INFINITY) { m1 = mb1; l1 = 0.0f; }
        else if (mb1 > m1) {
            float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
            #pragma unroll
            for (int j = 0; j < NJ; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
            l1 *= a1; m1 = mb1;
        }

        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int gk0 = k0 + nt * 8 + t_grp * 2;
            int gk1 = gk0 + 1;
            bool v00 = (gk0 < Sk) && (m0 > -INFINITY);
            bool v01 = (gk1 < Sk) && (m0 > -INFINITY);
            bool v10 = (gk0 < Sk) && (m1 > -INFINITY);
            bool v11 = (gk1 < Sk) && (m1 > -INFINITY);
            float p0 = v00 ? tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f)) : 0.0f;
            float p1 = v01 ? tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f)) : 0.0f;
            float p2 = v10 ? tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f)) : 0.0f;
            float p3 = v11 ? tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f)) : 0.0f;
            lb0 += p0 + p1; lb1 += p2 + p3;
            p_reg[nt >> 1][(nt & 1) * 2 + 0] = tf_pack_f32x2_to_f16x2(p0, p1);
            p_reg[nt >> 1][(nt & 1) * 2 + 1] = tf_pack_f32x2_to_f16x2(p2, p3);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int row_ld = kk * 16 + v_ld_row;
            #pragma unroll
            for (int j = 0; j < NJ; ++j) {
                uint32_t vb0, vb1;
                tf_ldmatrix_x2_trans(vb0, vb1, sV[0] + row_ld * K_STRIDE + j * 8);
                tf_mma_m16n8k16_f16_f32_compat(
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
            }
        }
        __syncthreads();
    }

    // 3. Final row normalize in registers & direct half2 store to Out (ZERO smem!)
    float inv_l0 = 1.0f / fmaxf(l0, 1e-20f);
    float inv_l1 = 1.0f / fmaxf(l1, 1e-20f);
    if (gq0 < Sq) {
        __half* dst = Out + b_o_base + (size_t)gq0 * ldo;
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
            int col = j * 8 + t_grp * 2;
            if (col + 1 < Dh) {
                *reinterpret_cast<uint32_t*>(dst + col) =
                    tf_pack_f32x2_to_f16x2(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
            } else if (col < Dh) {
                dst[col] = __float2half(o_acc[j][0] * inv_l0);
            }
        }
    }
    if (gq1 < Sq) {
        __half* dst = Out + b_o_base + (size_t)gq1 * ldo;
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
            int col = j * 8 + t_grp * 2;
            if (col + 1 < Dh) {
                *reinterpret_cast<uint32_t*>(dst + col) =
                    tf_pack_f32x2_to_f16x2(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
            } else if (col < Dh) {
                dst[col] = __float2half(o_acc[j][2] * inv_l1);
            }
        }
    }
}

#define DETR_DEFINE_FA2(DH_PAD) \
extern "C" __global__ void detr_fa2_hd##DH_PAD##_f16( \
    const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V, \
    __half* __restrict__ Out, \
    int B, int Sq, int Sk, int H, int Dh, int ldq, int ldkv, int ldo, float scale) \
{ \
    detr_fa2_impl<DH_PAD>(Q, K, V, Out, B, Sq, Sk, H, Dh, ldq, ldkv, ldo, scale); \
}
DETR_DEFINE_FA2(32)
DETR_DEFINE_FA2(64)
DETR_DEFINE_FA2(128)
#undef DETR_DEFINE_FA2
#endif

// The same for other head sizes up to 512 and for GPUs without Tensor Cores: one query per warp.
// Grid: ((Sq + 3) / 4, H, B), Block: (128, 1, 1)
extern "C" __global__ void detr_mha_f16(
    const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V,
    __half* __restrict__ Out,
    int B, int Sq, int Sk, int H, int Dh, int ldq, int ldkv, int ldo, float scale)
{
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int qi = (int)blockIdx.x * 4 + warp, h = (int)blockIdx.y, b = (int)blockIdx.z;
    if (h >= H || b >= B || qi >= Sq) return;
    __shared__ float s_q[4 * 512], s_a[4 * 512];
    float* sq = s_q + warp * 512;
    float* sa = s_a + warp * 512;
    const __half* qr = Q + ((size_t)b * Sq + qi) * ldq + h * Dh;
    const __half* kb = K + (size_t)b * Sk * ldkv + h * Dh;
    const __half* vb = V + (size_t)b * Sk * ldkv + h * Dh;
    for (int d = lane; d < Dh; d += 32) { sq[d] = __half2float(qr[d]) * scale; sa[d] = 0.0f; }
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k = 0; k < Sk; ++k) {
        const __half* kr = kb + (size_t)k * ldkv;
        float dp = 0.0f;
        for (int d = lane; d < Dh; d += 32) dp = fmaf(sq[d], __half2float(kr[d]), dp);
        float sc = tf_warp_sum(dp);
        float m_new = fmaxf(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : __expf(fmaxf(m_i - m_new, -80.0f));
        float w = __expf(fmaxf(sc - m_new, -80.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        const __half* vr = vb + (size_t)k * ldkv;
        for (int d = lane; d < Dh; d += 32) sa[d] = fmaf(w, __half2float(vr[d]), sa[d] * alpha);
    }
    float inv = 1.0f / fmaxf(l_i, 1e-20f);
    __half* dst = Out + ((size_t)b * Sq + qi) * ldo + h * Dh;
    for (int d = lane; d < Dh; d += 32) dst[d] = __float2half(sa[d] * inv);
}

struct DeformAttnParams {
    int B, Q, S_val, H, Dh, L, P;
    int h0, w0, h1, w1, h2, w2, h3, w3;
    int ldv;      // row stride of `value`
    int lds, aw;  // row stride of `samp`, and where the weights start in a row
};

__device__ __forceinline__ float detr_to_pixel(float loc, float extent) {
    float grid = 2.0f * loc - 1.0f;
    float px = 0.5f * __fmaf_rn(grid + 1.0f, extent, -1.0f);
    return (px >= -1.0f && px < extent) ? px : -2.0f;
}

// Fused 4-Warp Multi-Scale Deformable Attention (softmax + L-level bilinear grid_sample + weighted sum!)
// Grid: ((B * Q + 3) / 4, H, 1), Block: (Dh, 4, 1) (4 queries/block = 100% occupancy; bilinear coords
// & softmax weights computed ONCE per (q, h, l, p) in shared memory instead of redundantly x32!)
extern "C" __global__ void detr_ms_deform_attn_f16(
    const __half* __restrict__ value,       // [B, S_val, ldv], this layer's H*Dh channels first
    const float* __restrict__ ref_pts,      // [B, Q, L, 2] in [0, 1]
    const float* __restrict__ samp,         // [B, Q, lds]: offsets [H, L, P, 2], then from p.aw the logits [H, L, P]
    __half* __restrict__ out,               // [B, Q, H*Dh]
    DeformAttnParams p)
{
    int ty = (int)threadIdx.y; // 0..3
    int d  = (int)threadIdx.x; // 0..Dh-1
    int bq = (int)blockIdx.x * 4 + ty;
    int h  = (int)blockIdx.y;
    if (bq >= p.B * p.Q || h >= p.H || d >= p.Dh) return;
    int b = bq / p.Q;
    int D = p.H * p.Dh;
    int LP = p.L * p.P;
    int hs[4] = { p.h0, p.h1, p.h2, p.h3 };
    int ws[4] = { p.w0, p.w1, p.w2, p.w3 };

    const float* o_base = samp + (size_t)bq * p.lds + h * LP * 2;
    const float* w_base = samp + (size_t)bq * p.lds + p.aw + h * LP;
    const float* r_base = ref_pts + (size_t)bq * p.L * 2;
    const __half* v_b = value + (size_t)b * p.S_val * p.ldv;
    int ch = h * p.Dh + d;

    if (LP <= 32 && p.Dh == 32) {
        // Fast warp-cooperative path: lane `d` computes point `d` ONCE, broadcasts via __shfl_sync!
        float wl = (d < LP) ? w_base[d] : -INFINITY;
        float wmax = tf_warp_max(wl);
        float we = (d < LP) ? __expf(wl - wmax) : 0.0f;
        float wsum = tf_warp_sum(we);
        float w_norm = we / fmaxf(wsum, 1e-20f);

        int i00 = -1, i01 = -1, i10 = -1, i11 = -1;
        float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
        if (d < LP) {
            int l = d / p.P;
            int lvl_base = 0;
            for (int ll = 0; ll < l; ++ll) lvl_base += hs[ll] * ws[ll];
            int H_l = hs[l], W_l = ws[l];
            float loc_x = r_base[l * 2 + 0] + o_base[d * 2 + 0] / (float)W_l;
            float loc_y = r_base[l * 2 + 1] + o_base[d * 2 + 1] / (float)H_l;
            float px = detr_to_pixel(loc_x, (float)W_l);
            float py = detr_to_pixel(loc_y, (float)H_l);
            int x0 = (int)floorf(px), y0 = (int)floorf(py);
            float wx1 = px - (float)x0, wx0 = 1.0f - wx1;
            float wy1 = py - (float)y0, wy0 = 1.0f - wy1;
            if ((unsigned)y0 < (unsigned)H_l && (unsigned)x0 < (unsigned)W_l) {
                i00 = lvl_base + y0 * W_l + x0; c00 = wx0 * wy0 * w_norm;
            }
            if ((unsigned)y0 < (unsigned)H_l && (unsigned)(x0 + 1) < (unsigned)W_l) {
                i01 = lvl_base + y0 * W_l + x0 + 1; c01 = wx1 * wy0 * w_norm;
            }
            if ((unsigned)(y0 + 1) < (unsigned)H_l && (unsigned)x0 < (unsigned)W_l) {
                i10 = lvl_base + (y0 + 1) * W_l + x0; c10 = wx0 * wy1 * w_norm;
            }
            if ((unsigned)(y0 + 1) < (unsigned)H_l && (unsigned)(x0 + 1) < (unsigned)W_l) {
                i11 = lvl_base + (y0 + 1) * W_l + x0 + 1; c11 = wx1 * wy1 * w_norm;
            }
        }
        float acc = 0.0f;
        for (int idx = 0; idx < LP; ++idx) {
            int j00 = __shfl_sync(0xffffffffu, i00, idx);
            int j01 = __shfl_sync(0xffffffffu, i01, idx);
            int j10 = __shfl_sync(0xffffffffu, i10, idx);
            int j11 = __shfl_sync(0xffffffffu, i11, idx);
            float k00 = __shfl_sync(0xffffffffu, c00, idx);
            float k01 = __shfl_sync(0xffffffffu, c01, idx);
            float k10 = __shfl_sync(0xffffffffu, c10, idx);
            float k11 = __shfl_sync(0xffffffffu, c11, idx);
            if (j00 >= 0) acc = fmaf(__half2float(v_b[(size_t)j00 * p.ldv + ch]), k00, acc);
            if (j01 >= 0) acc = fmaf(__half2float(v_b[(size_t)j01 * p.ldv + ch]), k01, acc);
            if (j10 >= 0) acc = fmaf(__half2float(v_b[(size_t)j10 * p.ldv + ch]), k10, acc);
            if (j11 >= 0) acc = fmaf(__half2float(v_b[(size_t)j11 * p.ldv + ch]), k11, acc);
        }
        out[(size_t)bq * D + ch] = __float2half(acc);
        return;
    }

    // General fallback for Dh != 32 or LP > 32
    float wmax = -INFINITY;
    for (int i = 0; i < LP; ++i) wmax = fmaxf(wmax, w_base[i]);
    float wsum = 0.0f;
    float w_sm[32];
    for (int i = 0; i < LP; ++i) {
        w_sm[i] = __expf(w_base[i] - wmax);
        wsum += w_sm[i];
    }
    float inv_w = 1.0f / fmaxf(wsum, 1e-20f);

    float acc = 0.0f;
    int lvl_base = 0;
    for (int l = 0; l < p.L; ++l) {
        int H_l = hs[l], W_l = ws[l];
        float rx = r_base[l * 2 + 0];
        float ry = r_base[l * 2 + 1];
        for (int pt = 0; pt < p.P; ++pt) {
            int idx = l * p.P + pt;
            float loc_x = rx + o_base[idx * 2 + 0] / (float)W_l;
            float loc_y = ry + o_base[idx * 2 + 1] / (float)H_l;
            float px = detr_to_pixel(loc_x, (float)W_l);
            float py = detr_to_pixel(loc_y, (float)H_l);
            int x0 = (int)floorf(px), y0 = (int)floorf(py);
            float wx1 = px - (float)x0, wx0 = 1.0f - wx1;
            float wy1 = py - (float)y0, wy0 = 1.0f - wy1;
            float sample = 0.0f;
            if (y0 >= 0 && y0 < H_l && x0 >= 0 && x0 < W_l)
                sample = fmaf(__half2float(v_b[(size_t)(lvl_base + y0 * W_l + x0) * p.ldv + ch]), wx0 * wy0, sample);
            if (y0 >= 0 && y0 < H_l && (x0 + 1) >= 0 && (x0 + 1) < W_l)
                sample = fmaf(__half2float(v_b[(size_t)(lvl_base + y0 * W_l + x0 + 1) * p.ldv + ch]), wx1 * wy0, sample);
            if ((y0 + 1) >= 0 && (y0 + 1) < H_l && x0 >= 0 && x0 < W_l)
                sample = fmaf(__half2float(v_b[(size_t)(lvl_base + (y0 + 1) * W_l + x0) * p.ldv + ch]), wx0 * wy1, sample);
            if ((y0 + 1) >= 0 && (y0 + 1) < H_l && (x0 + 1) >= 0 && (x0 + 1) < W_l)
                sample = fmaf(__half2float(v_b[(size_t)(lvl_base + (y0 + 1) * W_l + x0 + 1) * p.ldv + ch]), wx1 * wy1, sample);
            acc = fmaf(sample, w_sm[idx] * inv_w, acc);
        }
        lvl_base += H_l * W_l;
    }
    out[(size_t)bq * D + ch] = __float2half(acc);
}
