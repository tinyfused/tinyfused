// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Swin Transformer & SegFormer Kernels (tf_swin_segformer_cuda.cuh)
// Covers Package 14:
//   - Swin: Fused cyclic-roll window partition + 2D Relative-Position-Bias Masked Window MHSA + Patch Merging
//   - SegFormer: Overlapped Patch Embed + Spatial-Reduction Attention (SRA) + Mix-FFN (DWConv3x3) + All-MLP Decode Head

#include "tf_cnn_core.cuh"

// Fused zero-pad + cyclic roll (-shift, -shift) + window partition:
// [B, H, W, C] -> [B*(Hp/ws)*(Wp/ws), ws*ws, C] FP16 (handles non-divisible H/W per Swin & Spec W5/N4).
extern "C" __global__ void swin_roll_win_part_f16(
    const __half* __restrict__ src, __half* __restrict__ dst,
    int B, int H, int W, int Hp, int Wp, int C, int ws, int shift)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    int HWp = Hp * Wp;
    int total_rows = B * HWp;
    int nw_h = Hp / ws, nw_w = Wp / ws;
    int sw2 = ws * ws;
    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < total_rows; row += (int)(gridDim.y * blockDim.y)) {
        int b = row / HWp;
        int rem = row - b * HWp;
        int ry = rem / Wp, rx = rem - ry * Wp;
        int sy = ry + shift; if (sy >= Hp) sy -= Hp;
        int sx = rx + shift; if (sx >= Wp) sx -= Wp;
        int wy = ry / ws, wx = rx / ws;
        int ly = ry - wy * ws, lx = rx - wx * ws;
        size_t out_row = (((size_t)b * nw_h + wy) * nw_w + wx) * sw2 + ly * ws + lx;
        __half v = (sy < H && sx < W)
            ? src[(((size_t)b * H + sy) * W + sx) * C + c]
            : __float2half(0.0f);
        dst[out_row * C + c] = v;
    }
}

// Fused window unpartition + reverse cyclic roll (+shift, +shift) + unpad crop:
// [B*(Hp/ws)*(Wp/ws), ws*ws, C] -> [B, H, W, C] FP16.
extern "C" __global__ void swin_win_unpart_unroll_f16(
    const __half* __restrict__ src, __half* __restrict__ dst,
    int B, int H, int W, int Hp, int Wp, int C, int ws, int shift)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    int HW = H * W;
    int total_rows = B * HW;
    int nw_h = Hp / ws, nw_w = Wp / ws;
    int sw2 = ws * ws;
    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < total_rows; row += (int)(gridDim.y * blockDim.y)) {
        int b = row / HW;
        int rem = row - b * HW;
        int sy = rem / W, sx = rem - sy * W;
        int ry = sy - shift; if (ry < 0) ry += Hp;
        int rx = sx - shift; if (rx < 0) rx += Wp;
        int wy = ry / ws, wx = rx / ws;
        int ly = ry - wy * ws, lx = rx - wx * ws;
        size_t in_row = (((size_t)b * nw_h + wy) * nw_w + wx) * sw2 + ly * ws + lx;
        dst[(((size_t)b * H + sy) * W + sx) * C + c] = src[in_row * C + c];
    }
}

// Split FP32 QKV [M, 3*D] (+ optional FP32 bias) -> Q, K, V [M, D] FP16 (single FP16 round, grid-stride N4 safe)
extern "C" __global__ void swin_split_qkv_f16(
    const float* __restrict__ qkv, const float* __restrict__ b,
    __half* __restrict__ Q, __half* __restrict__ K, __half* __restrict__ V, int M, int D)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    float bq = b ? b[d] : 0.0f;
    float bk = b ? b[D + d] : 0.0f;
    float bv = b ? b[2 * D + d] : 0.0f;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        size_t sb = (size_t)m * (3 * D), db = (size_t)m * D + d;
        Q[db] = __float2half(qkv[sb + d] + bq);
        K[db] = __float2half(qkv[sb + D + d] + bk);
        V[db] = __float2half(qkv[sb + 2 * D + d] + bv);
    }
}

extern "C" __global__ void swin_add_bias_f16(__half* __restrict__ x, const float* __restrict__ b, int M, int D) {
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    float bv = b[d];
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        size_t i = (size_t)m * D + d;
        x[i] = __float2half(__half2float(x[i]) + bv);
    }
}

// Swin Windowed MHSA with 2D Relative Position Bias [H, ws^2, ws^2] & Optional Shifted-Window Mask [nW, ws^2, ws^2]!
// Grid: ((Sq + 3)/4, H, B_win), Block: (128, 1, 1)
extern "C" __global__ void swin_win_mha_f16(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    const float* __restrict__ rpb,   // optional [H, Sq, Sk]
    const float* __restrict__ mask,  // optional [nW, Sq, Sk]
    __half* __restrict__ Out,
    int B_win, int nW, int Sq, int Sk, int H, int Dh, float scale)
{
    constexpr int NQ = 4;
    constexpr int BK = 32;
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int qi = (int)blockIdx.x * NQ + warp, h = (int)blockIdx.y, bw = (int)blockIdx.z;
    if (h >= H || bw >= B_win) return;
    int D = H * Dh;
    const __half* kb = K + (size_t)bw * Sk * D + h * Dh;
    const __half* vb = V + (size_t)bw * Sk * D + h * Dh;
    int win_id = (nW > 0) ? (bw % nW) : 0;

    float rq[4] = {0, 0, 0, 0}, acc[4] = {0, 0, 0, 0};
    bool valid = (qi < Sq);
    if (valid) {
        const __half* qr = Q + ((size_t)bw * Sq + qi) * D + h * Dh;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = lane + j * 32;
            if (d < Dh) rq[j] = __half2float(qr[d]) * scale;
        }
    }
    __shared__ __half sK[BK * 128], sV[BK * 128];
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k0 = 0; k0 < Sk; k0 += BK) {
        int lim = min(BK, Sk - k0);
        for (int idx = tid; idx < lim * Dh; idx += 128) {
            int r = idx / Dh, c = idx - r * Dh;
            sK[r * Dh + c] = kb[(size_t)(k0 + r) * D + c];
            sV[r * Dh + c] = vb[(size_t)(k0 + r) * D + c];
        }
        __syncthreads();
        if (valid) {
            for (int r = 0; r < lim; ++r) {
                const __half* kr = sK + r * Dh;
                float dp = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int d = lane + j * 32;
                    if (d < Dh) dp = fmaf(rq[j], __half2float(kr[d]), dp);
                }
                float sc = tf_warp_sum(dp);
                int ki = k0 + r;
                if (rpb)  sc += rpb[((size_t)h * Sq + qi) * Sk + ki];
                if (mask) sc += mask[((size_t)win_id * Sq + qi) * Sk + ki];
                float m_new = fmaxf(m_i, sc);
                float alpha = (m_i == -INFINITY) ? 0.0f : __expf(fmaxf(m_i - m_new, -80.0f));
                float w = __expf(fmaxf(sc - m_new, -80.0f));
                l_i = l_i * alpha + w;
                m_i = m_new;
                const __half* vr = sV + r * Dh;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int d = lane + j * 32;
                    if (d < Dh) acc[j] = fmaf(w, __half2float(vr[d]), acc[j] * alpha);
                }
            }
        }
        __syncthreads();
    }
    if (valid) {
        float inv = 1.0f / fmaxf(l_i, 1e-20f);
        __half* dst = Out + ((size_t)bw * Sq + qi) * D + h * Dh;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = lane + j * 32;
            if (d < Dh) dst[d] = __float2half(acc[j] * inv);
        }
    }
}

// Window geometry of one block: a [B, H, W] map, padded to [Hp, Wp], rolled by -shift, cut into ws x ws windows.
struct SwinWinParams {
    int B, H, W, Hp, Wp, C, ws, shift;
};

// Pixel row in the [B, H, W] map of token t of window win (counted over the batch), or -1 for a padding token.
__device__ __forceinline__ long long swin_window_pixel(const SwinWinParams& p, int win, int t) {
    const int nw_w = p.Wp / p.ws, n_win = (p.Hp / p.ws) * nw_w;
    const int b = win / n_win, w = win - b * n_win, wy = w / nw_w, wx = w - wy * nw_w;
    const int ty = t / p.ws, tx = t - ty * p.ws;
    int y = wy * p.ws + ty + p.shift, x = wx * p.ws + tx + p.shift;
    if (y >= p.Hp) y -= p.Hp;
    if (x >= p.Wp) x -= p.Wp;
    return (y < p.H && x < p.W) ? ((long long)b * p.H + y) * p.W + x : -1;
}

// Narrow 1-warp-per-token LayerNorm + zero padding + cyclic shift + window partition (C <= 128, C % 4 == 0).
// Block (32, 8, 1): zero shared memory, zero barriers, grid-stride safe over row = [0, B*Hp*Wp).
extern "C" __global__ void swin_ln_win_part_narrow_f16(
    const float* __restrict__ src, const float* __restrict__ w, const float* __restrict__ b,
    __half* __restrict__ dst, SwinWinParams p, float eps)
{
    const int Sw = p.ws * p.ws, C4 = p.C >> 2, M_p = p.B * p.Hp * p.Wp;
    const int lane = (int)threadIdx.x;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 g = lane < C4 ? reinterpret_cast<const float4*>(w)[lane] : zero;
    const float4 o = lane < C4 ? reinterpret_cast<const float4*>(b)[lane] : zero;
    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M_p; row += (int)(gridDim.y * blockDim.y)) {
        const long long pix = swin_window_pixel(p, row / Sw, row % Sw);
        uint2* out = reinterpret_cast<uint2*>(dst) + (size_t)row * C4;
        if (pix < 0) {
            if (lane < C4) out[lane] = make_uint2(0u, 0u);
            continue;
        }
        const float4 v = lane < C4 ? reinterpret_cast<const float4*>(src)[(size_t)pix * C4 + lane] : zero;
        const float s1 = tf_warp_sum(v.x + v.y + v.z + v.w);
        const float s2 = tf_warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        const float mean = s1 / (float)p.C;
        const float inv = rsqrtf(fmaxf(s2 / (float)p.C - mean * mean, 0.0f) + eps);
        if (lane < C4) {
            out[lane] = tf_pack_float4_u2(make_float4(
                (v.x - mean) * inv * g.x + o.x, (v.y - mean) * inv * g.y + o.y,
                (v.z - mean) * inv * g.z + o.z, (v.w - mean) * inv * g.w + o.w));
        }
    }
}

// LayerNorm + zero padding + cyclic shift + window partition in one pass, C % 4 == 0: [B, H, W, C] FP32 ->
// [windows, ws * ws, C] FP16. One block per window token; same arithmetic as cnn_layernorm_f32.
extern "C" __global__ void swin_ln_win_part_f16(
    const float* __restrict__ src, const float* __restrict__ w, const float* __restrict__ b,
    __half* __restrict__ dst, SwinWinParams p, float eps)
{
    __shared__ float sm1[32], sm2[32], s_mean, s_inv;
    const int row = (int)blockIdx.x, Sw = p.ws * p.ws, C4 = p.C >> 2;
    if (row >= p.B * p.Hp * p.Wp) return;
    const int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const long long pix = swin_window_pixel(p, row / Sw, row % Sw);
    uint2* out = reinterpret_cast<uint2*>(dst) + (size_t)row * C4;
    if (pix < 0) {
        for (int i = tid; i < C4; i += tpg) out[i] = make_uint2(0u, 0u);
        return;
    }
    const float4* in = reinterpret_cast<const float4*>(src) + (size_t)pix * C4;
    float4 loc[4];
    float s1 = 0.0f, s2 = 0.0f;
    int n = 0;
    for (int i = tid; i < C4; i += tpg, ++n) {
        const float4 v = in[i];
        if (n < 4) loc[n] = v;
        s1 += v.x + v.y + v.z + v.w;
        s2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    s1 = tf_warp_sum(s1); s2 = tf_warp_sum(s2);
    if ((tid & 31) == 0) { sm1[tid >> 5] = s1; sm2[tid >> 5] = s2; }
    __syncthreads();
    if (tid == 0) {
        float t1 = 0.0f, t2 = 0.0f;
        for (int j = 0; j < (tpg >> 5); ++j) { t1 += sm1[j]; t2 += sm2[j]; }
        const float mean = t1 / (float)p.C;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(t2 / (float)p.C - mean * mean, 0.0f) + eps);
    }
    __syncthreads();
    const float mean = s_mean, inv = s_inv;
    n = 0;
    for (int i = tid; i < C4; i += tpg, ++n) {
        const float4 v = (n < 4) ? loc[n] : in[i];
        const float4 g = reinterpret_cast<const float4*>(w)[i], o = reinterpret_cast<const float4*>(b)[i];
        out[i] = tf_pack_float4_u2(make_float4(
            (v.x - mean) * inv * g.x + o.x, (v.y - mean) * inv * g.y + o.y,
            (v.z - mean) * inv * g.z + o.z, (v.w - mean) * inv * g.w + o.w));
    }
}

// Ampere/Turing Tensor Core MMA Swin Windowed FlashAttention-2 (Dh == 32)
// Fuses 2D Relative Position Bias [H, Sw, Sw] + Optional Shifted-Window Mask [nW, Sw, Sw]!
// Reads the FP32 QKV rows [windows, Sw, 3 * C] as the projection wrote them and writes FP16 straight to the
// unshifted, unpadded [B, H, W, C] map; padding tokens are dropped.
// Grid: ((Sw + 63)/64, heads, windows), Block: (128, 1, 1)
#if defined(TF_HAS_MMA_SM75) && TF_HAS_MMA_SM75
__device__ __forceinline__ float2 swin_round_f16(float2 v) { return __half22float2(__float22half2_rn(v)); }

extern "C" __global__ void swin_win_fa2_mma_hd32_f16(
    const float* __restrict__ QKV,
    const float* __restrict__ rpb,   // optional [H, Sw, Sw]
    const float* __restrict__ mask,  // optional [nW, Sw, Sw]
    __half* __restrict__ Out,
    SwinWinParams p, float scale)
{
    const int Sq = p.ws * p.ws, Sk = Sq, D = p.C, H = D / 32;
    const int nW = (p.Hp / p.ws) * (p.Wp / p.ws), B_win = p.B * nW;
    int bw = (int)blockIdx.z;
    int h  = (int)blockIdx.y;
    int q0 = (int)blockIdx.x * 64;
    if (bw >= B_win || h >= H || q0 >= Sq) return;

    int tid   = (int)threadIdx.x;
    int warp  = tid >> 5;
    int lane  = tid & 31;
    int grp   = lane >> 2;
    int t_grp = lane & 3;
    int win_id = bw % nW;

    const float* q_base = QKV + (size_t)bw * (size_t)Sq * (3 * D) + (size_t)h * 32;
    const float* k_base = q_base + D;
    const float* v_base = k_base + D;

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale = scale * LOG2E;
    constexpr int K_STRIDE = 40; // 32 + 8

    int gq0 = q0 + warp * 16 + grp;
    int gq1 = gq0 + 8;
    uint32_t q_reg[2][4];
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        int c_lo = kk * 16 + t_grp * 2;
        int c_hi = c_lo + 8;
        if (gq0 < Sq) {
            const float* qr0 = q_base + (size_t)gq0 * (3 * D);
            float2 f0 = swin_round_f16(*reinterpret_cast<const float2*>(qr0 + c_lo));
            float2 f2 = swin_round_f16(*reinterpret_cast<const float2*>(qr0 + c_hi));
            q_reg[kk][0] = tf_pack_f32x2_to_f16x2(f0.x * q_scale, f0.y * q_scale);
            q_reg[kk][2] = tf_pack_f32x2_to_f16x2(f2.x * q_scale, f2.y * q_scale);
        } else { q_reg[kk][0] = 0u; q_reg[kk][2] = 0u; }
        if (gq1 < Sq) {
            const float* qr1 = q_base + (size_t)gq1 * (3 * D);
            float2 f1 = swin_round_f16(*reinterpret_cast<const float2*>(qr1 + c_lo));
            float2 f3 = swin_round_f16(*reinterpret_cast<const float2*>(qr1 + c_hi));
            q_reg[kk][1] = tf_pack_f32x2_to_f16x2(f1.x * q_scale, f1.y * q_scale);
            q_reg[kk][3] = tf_pack_f32x2_to_f16x2(f3.x * q_scale, f3.y * q_scale);
        } else { q_reg[kk][1] = 0u; q_reg[kk][3] = 0u; }
    }

    __shared__ __align__(16) __half sK[32 * K_STRIDE];
    __shared__ __align__(16) __half sV[32 * K_STRIDE];

    float o_acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;
    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;

    const float* rpb_r0  = (rpb  && gq0 < Sq) ? (rpb  + ((size_t)h * Sq + gq0) * Sk) : nullptr;
    const float* rpb_r1  = (rpb  && gq1 < Sq) ? (rpb  + ((size_t)h * Sq + gq1) * Sk) : nullptr;
    const float* mask_r0 = (mask && gq0 < Sq) ? (mask + ((size_t)win_id * Sq + gq0) * Sk) : nullptr;
    const float* mask_r1 = (mask && gq1 < Sq) ? (mask + ((size_t)win_id * Sq + gq1) * Sk) : nullptr;

    for (int k0 = 0; k0 < Sk; k0 += 32) {
        // 32 rows x 4 (uint4=8 halfs) = 128 copies = 1 per thread!
        int r = tid >> 2;
        int c8 = (tid & 3) << 3;
        int gk = k0 + r;
        uint2* k_row = reinterpret_cast<uint2*>(sK + r * K_STRIDE + c8);
        uint2* v_row = reinterpret_cast<uint2*>(sV + r * K_STRIDE + c8);
        if (gk < Sk) {
            size_t ro = (size_t)gk * (3 * D) + c8;
            const float4* kr = reinterpret_cast<const float4*>(k_base + ro);
            const float4* vr = reinterpret_cast<const float4*>(v_base + ro);
            const float4 ka = kr[0], kb = kr[1], va = vr[0], vb = vr[1];
            k_row[0] = tf_pack_float4_u2(ka); k_row[1] = tf_pack_float4_u2(kb);
            v_row[0] = tf_pack_float4_u2(va); v_row[1] = tf_pack_float4_u2(vb);
        } else {
            k_row[0] = k_row[1] = v_row[0] = v_row[1] = make_uint2(0u, 0u);
        }
        __syncthreads();

        float s_acc[4][4] = {{0}};
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK + (nt * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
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
            if (gq0 < Sq && gk0 < Sk) {
                float b = (rpb_r0 ? rpb_r0[gk0] : 0.0f) + (mask_r0 ? mask_r0[gk0] : 0.0f);
                s_acc[nt][0] = fmaf(b, LOG2E, s_acc[nt][0]);
            } else s_acc[nt][0] = -INFINITY;
            if (gq0 < Sq && gk1 < Sk) {
                float b = (rpb_r0 ? rpb_r0[gk1] : 0.0f) + (mask_r0 ? mask_r0[gk1] : 0.0f);
                s_acc[nt][1] = fmaf(b, LOG2E, s_acc[nt][1]);
            } else s_acc[nt][1] = -INFINITY;
            if (gq1 < Sq && gk0 < Sk) {
                float b = (rpb_r1 ? rpb_r1[gk0] : 0.0f) + (mask_r1 ? mask_r1[gk0] : 0.0f);
                s_acc[nt][2] = fmaf(b, LOG2E, s_acc[nt][2]);
            } else s_acc[nt][2] = -INFINITY;
            if (gq1 < Sq && gk1 < Sk) {
                float b = (rpb_r1 ? rpb_r1[gk1] : 0.0f) + (mask_r1 ? mask_r1[gk1] : 0.0f);
                s_acc[nt][3] = fmaf(b, LOG2E, s_acc[nt][3]);
            } else s_acc[nt][3] = -INFINITY;
            mb0 = fmaxf(mb0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            mb1 = fmaxf(mb1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1)); mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1)); mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        if (m0 == -INFINITY) { m0 = mb0; l0 = 0.0f; }
        else if (mb0 > m0) {
            float a0 = tf_ex2_ftz(fmaxf(m0 - mb0, -115.0f));
            #pragma unroll
            for (int j = 0; j < 4; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
            l0 *= a0; m0 = mb0;
        }
        if (m1 == -INFINITY) { m1 = mb1; l1 = 0.0f; }
        else if (mb1 > m1) {
            float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
            #pragma unroll
            for (int j = 0; j < 4; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
            l1 *= a1; m1 = mb1;
        }

        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int gk0 = k0 + nt * 8 + t_grp * 2, gk1 = gk0 + 1;
            float p0 = (gq0 < Sq && gk0 < Sk && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f)) : 0.0f;
            float p1 = (gq0 < Sq && gk1 < Sk && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f)) : 0.0f;
            float p2 = (gq1 < Sq && gk0 < Sk && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f)) : 0.0f;
            float p3 = (gq1 < Sq && gk1 < Sk && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f)) : 0.0f;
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
            for (int j = 0; j < 4; ++j) {
                uint32_t vb0, vb1;
                tf_ldmatrix_x2_trans(vb0, vb1, sV + row_ld * K_STRIDE + j * 8);
                tf_mma_m16n8k16_f16_f32_compat(
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
            }
        }
        __syncthreads();
    }

    float inv0 = 1.0f / fmaxf(l0, 1e-20f);
    float inv1 = 1.0f / fmaxf(l1, 1e-20f);
    const long long pix0 = (gq0 < Sq) ? swin_window_pixel(p, bw, gq0) : -1;
    const long long pix1 = (gq1 < Sq) ? swin_window_pixel(p, bw, gq1) : -1;
    if (pix0 >= 0) {
        __half* dst = Out + (size_t)pix0 * D + h * 32;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col = j * 8 + t_grp * 2;
            *reinterpret_cast<uint32_t*>(dst + col) = tf_pack_f32x2_to_f16x2(o_acc[j][0] * inv0, o_acc[j][1] * inv0);
        }
    }
    if (pix1 >= 0) {
        __half* dst = Out + (size_t)pix1 * D + h * 32;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col = j * 8 + t_grp * 2;
            *reinterpret_cast<uint32_t*>(dst + col) = tf_pack_f32x2_to_f16x2(o_acc[j][2] * inv1, o_acc[j][3] * inv1);
        }
    }
}

// FP16-QKV variant of swin_win_fa2_mma_hd32_f16: reads FP16 QKV [windows, Sw, 3*C] with single 128-bit uint4 loads!
extern "C" __global__ void swin_win_fa2_mma_hd32_qkv16(
    const __half* __restrict__ QKV,
    const float* __restrict__ rpb,   // optional [H, Sw, Sw]
    const float* __restrict__ mask,  // optional [nW, Sw, Sw]
    __half* __restrict__ Out,
    SwinWinParams p, float scale)
{
    const int Sq = p.ws * p.ws, Sk = Sq, D = p.C, H = D / 32;
    const int nW = (p.Hp / p.ws) * (p.Wp / p.ws), B_win = p.B * nW;
    int bw = (int)blockIdx.z;
    int h  = (int)blockIdx.y;
    int q0 = (int)blockIdx.x * 64;
    if (bw >= B_win || h >= H || q0 >= Sq) return;

    int tid   = (int)threadIdx.x;
    int warp  = tid >> 5;
    int lane  = tid & 31;
    int grp   = lane >> 2;
    int t_grp = lane & 3;
    int win_id = bw % nW;

    const __half* q_base = QKV + (size_t)bw * (size_t)Sq * (3 * D) + (size_t)h * 32;
    const __half* k_base = q_base + D;
    const __half* v_base = k_base + D;

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale = scale * LOG2E;
    constexpr int K_STRIDE = 40; // 32 + 8

    int gq0 = q0 + warp * 16 + grp;
    int gq1 = gq0 + 8;
    uint32_t q_reg[2][4];
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        int c_lo = kk * 16 + t_grp * 2;
        int c_hi = c_lo + 8;
        if (gq0 < Sq) {
            const __half* qr0 = q_base + (size_t)gq0 * (3 * D);
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(qr0 + c_lo));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(qr0 + c_hi));
            q_reg[kk][0] = tf_pack_f32x2_to_f16x2(f0.x * q_scale, f0.y * q_scale);
            q_reg[kk][2] = tf_pack_f32x2_to_f16x2(f2.x * q_scale, f2.y * q_scale);
        } else { q_reg[kk][0] = 0u; q_reg[kk][2] = 0u; }
        if (gq1 < Sq) {
            const __half* qr1 = q_base + (size_t)gq1 * (3 * D);
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(qr1 + c_lo));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(qr1 + c_hi));
            q_reg[kk][1] = tf_pack_f32x2_to_f16x2(f1.x * q_scale, f1.y * q_scale);
            q_reg[kk][3] = tf_pack_f32x2_to_f16x2(f3.x * q_scale, f3.y * q_scale);
        } else { q_reg[kk][1] = 0u; q_reg[kk][3] = 0u; }
    }

    __shared__ __align__(16) __half sK[32 * K_STRIDE];
    __shared__ __align__(16) __half sV[32 * K_STRIDE];

    float o_acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;
    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;

    const float* rpb_r0  = (rpb  && gq0 < Sq) ? (rpb  + ((size_t)h * Sq + gq0) * Sk) : nullptr;
    const float* rpb_r1  = (rpb  && gq1 < Sq) ? (rpb  + ((size_t)h * Sq + gq1) * Sk) : nullptr;
    const float* mask_r0 = (mask && gq0 < Sq) ? (mask + ((size_t)win_id * Sq + gq0) * Sk) : nullptr;
    const float* mask_r1 = (mask && gq1 < Sq) ? (mask + ((size_t)win_id * Sq + gq1) * Sk) : nullptr;

    for (int k0 = 0; k0 < Sk; k0 += 32) {
        int r = tid >> 2;
        int c8 = (tid & 3) << 3;
        int gk = k0 + r;
        uint4* k_dst = reinterpret_cast<uint4*>(sK + r * K_STRIDE + c8);
        uint4* v_dst = reinterpret_cast<uint4*>(sV + r * K_STRIDE + c8);
        if (gk < Sk) {
            size_t ro = (size_t)gk * (3 * D) + c8;
            *k_dst = *reinterpret_cast<const uint4*>(k_base + ro);
            *v_dst = *reinterpret_cast<const uint4*>(v_base + ro);
        } else {
            *k_dst = make_uint4(0u, 0u, 0u, 0u);
            *v_dst = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        float s_acc[4][4] = {{0}};
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK + (nt * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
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
            if (gq0 < Sq && gk0 < Sk) {
                float b = (rpb_r0 ? rpb_r0[gk0] : 0.0f) + (mask_r0 ? mask_r0[gk0] : 0.0f);
                s_acc[nt][0] = fmaf(b, LOG2E, s_acc[nt][0]);
            } else s_acc[nt][0] = -INFINITY;
            if (gq0 < Sq && gk1 < Sk) {
                float b = (rpb_r0 ? rpb_r0[gk1] : 0.0f) + (mask_r0 ? mask_r0[gk1] : 0.0f);
                s_acc[nt][1] = fmaf(b, LOG2E, s_acc[nt][1]);
            } else s_acc[nt][1] = -INFINITY;
            if (gq1 < Sq && gk0 < Sk) {
                float b = (rpb_r1 ? rpb_r1[gk0] : 0.0f) + (mask_r1 ? mask_r1[gk0] : 0.0f);
                s_acc[nt][2] = fmaf(b, LOG2E, s_acc[nt][2]);
            } else s_acc[nt][2] = -INFINITY;
            if (gq1 < Sq && gk1 < Sk) {
                float b = (rpb_r1 ? rpb_r1[gk1] : 0.0f) + (mask_r1 ? mask_r1[gk1] : 0.0f);
                s_acc[nt][3] = fmaf(b, LOG2E, s_acc[nt][3]);
            } else s_acc[nt][3] = -INFINITY;
            mb0 = fmaxf(mb0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            mb1 = fmaxf(mb1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1)); mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1)); mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        if (m0 == -INFINITY) { m0 = mb0; l0 = 0.0f; }
        else if (mb0 > m0) {
            float a0 = tf_ex2_ftz(fmaxf(m0 - mb0, -115.0f));
            #pragma unroll
            for (int j = 0; j < 4; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
            l0 *= a0; m0 = mb0;
        }
        if (m1 == -INFINITY) { m1 = mb1; l1 = 0.0f; }
        else if (mb1 > m1) {
            float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
            #pragma unroll
            for (int j = 0; j < 4; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
            l1 *= a1; m1 = mb1;
        }

        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int gk0 = k0 + nt * 8 + t_grp * 2, gk1 = gk0 + 1;
            float p0 = (gq0 < Sq && gk0 < Sk && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f)) : 0.0f;
            float p1 = (gq0 < Sq && gk1 < Sk && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f)) : 0.0f;
            float p2 = (gq1 < Sq && gk0 < Sk && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f)) : 0.0f;
            float p3 = (gq1 < Sq && gk1 < Sk && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f)) : 0.0f;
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
            for (int j = 0; j < 4; ++j) {
                uint32_t vb0, vb1;
                tf_ldmatrix_x2_trans(vb0, vb1, sV + row_ld * K_STRIDE + j * 8);
                tf_mma_m16n8k16_f16_f32_compat(
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
            }
        }
        __syncthreads();
    }

    float inv0 = 1.0f / fmaxf(l0, 1e-20f);
    float inv1 = 1.0f / fmaxf(l1, 1e-20f);
    const long long pix0 = (gq0 < Sq) ? swin_window_pixel(p, bw, gq0) : -1;
    const long long pix1 = (gq1 < Sq) ? swin_window_pixel(p, bw, gq1) : -1;
    if (pix0 >= 0) {
        __half* dst = Out + (size_t)pix0 * D + h * 32;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col = j * 8 + t_grp * 2;
            *reinterpret_cast<uint32_t*>(dst + col) = tf_pack_f32x2_to_f16x2(o_acc[j][0] * inv0, o_acc[j][1] * inv0);
        }
    }
    if (pix1 >= 0) {
        __half* dst = Out + (size_t)pix1 * D + h * 32;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col = j * 8 + t_grp * 2;
            *reinterpret_cast<uint32_t*>(dst + col) = tf_pack_f32x2_to_f16x2(o_acc[j][2] * inv1, o_acc[j][3] * inv1);
        }
    }
}
#endif

// Vectorized 128-bit (8x FP16) in-place exact erf-GELU (grid-stride safe, total8 = total / 8).
extern "C" __global__ void swin_gelu_inplace_vec8_f16(__half* __restrict__ x, size_t total8) {
    uint4* x8 = reinterpret_cast<uint4*>(x);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total8; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = x8[i];
        float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        float2 c = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        float2 d = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        uint4 o;
        o.x = tf_pack_f32x2_to_f16x2(tf_geluf(a.x), tf_geluf(a.y));
        o.y = tf_pack_f32x2_to_f16x2(tf_geluf(b.x), tf_geluf(b.y));
        o.z = tf_pack_f32x2_to_f16x2(tf_geluf(c.x), tf_geluf(c.y));
        o.w = tf_pack_f32x2_to_f16x2(tf_geluf(d.x), tf_geluf(d.y));
        x8[i] = o;
    }
}

// Swin Patch Merging with odd-dimension zero-padding (matches HF SwinPatchMerging.maybe_pad):
// [B, H, W, C] -> [B, (H+1)/2, (W+1)/2, 4*C] (order: (0,0), (1,0), (0,1), (1,1)).
extern "C" __global__ void swin_patch_merge_f32(
    const float* __restrict__ src, float* __restrict__ dst, int B, int H, int W, int C)
{
    int Ho = (H + 1) >> 1, Wo = (W + 1) >> 1;
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    int total_rows = B * Ho * Wo;
    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < total_rows; row += (int)(gridDim.y * blockDim.y)) {
        int b = row / (Ho * Wo);
        int rem = row - b * (Ho * Wo);
        int oh = rem / Wo, ow = rem - oh * Wo;
        int y0 = 2 * oh, y1 = y0 + 1, x0 = 2 * ow, x1 = x0 + 1;
        const float* sb = src + (size_t)b * H * W * C;
        float* db = dst + (size_t)row * (4 * C);
        db[0 * C + c] = sb[((size_t)y0 * W + x0) * C + c];
        db[1 * C + c] = (y1 < H) ? sb[((size_t)y1 * W + x0) * C + c] : 0.0f;
        db[2 * C + c] = (x1 < W) ? sb[((size_t)y0 * W + x1) * C + c] : 0.0f;
        db[3 * C + c] = (y1 < H && x1 < W) ? sb[((size_t)y1 * W + x1) * C + c] : 0.0f;
    }
}

// Fused Swin Patch Merging + exact FP32 LayerNorm -> FP16 ([B, H, W, C] -> [B*Ho*Wo, 4*C] FP16, C % 4 == 0).
// Eliminates intermediate [B*Ho*Wo, 4*C] FP32 d_b write+read and 3 kernel launches per Swin forward!
extern "C" __global__ void swin_patch_merge_ln_f16(
    const float* __restrict__ src, const float* __restrict__ w, const float* __restrict__ b,
    __half* __restrict__ dst_f16, int B, int H, int W, int C, float eps)
{
    __shared__ float sm1[32], sm2[32], s_mean, s_inv;
    const int Ho = (H + 1) >> 1, Wo = (W + 1) >> 1;
    const int row = (int)blockIdx.x;
    if (row >= B * Ho * Wo) return;
    const int bn = row / (Ho * Wo);
    const int rem = row - bn * (Ho * Wo);
    const int oh = rem / Wo, ow = rem - oh * Wo;
    const int y0 = oh << 1, y1 = y0 + 1, x0 = ow << 1, x1 = x0 + 1;
    const int C4 = C >> 2, D4 = C << 2, D4_4 = C;
    const int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const float4* src4 = reinterpret_cast<const float4*>(src) + (size_t)bn * H * W * C4;
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 loc[4];
    float s1 = 0.0f, s2 = 0.0f;
    int n = 0;
    for (int i = tid; i < D4_4; i += tpg, ++n) {
        const int q = i / C4;
        const int c4 = i - q * C4;
        const int py = (q & 1) ? y1 : y0;
        const int px = (q & 2) ? x1 : x0;
        const float4 v = (py < H && px < W) ? src4[((size_t)py * W + px) * C4 + c4] : zero4;
        if (n < 4) loc[n] = v;
        s1 += v.x + v.y + v.z + v.w;
        s2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    s1 = tf_warp_sum(s1); s2 = tf_warp_sum(s2);
    if ((tid & 31) == 0) { sm1[tid >> 5] = s1; sm2[tid >> 5] = s2; }
    __syncthreads();
    if (tid == 0) {
        float t1 = 0.0f, t2 = 0.0f;
        for (int j = 0; j < (tpg >> 5); ++j) { t1 += sm1[j]; t2 += sm2[j]; }
        const float mean = t1 / (float)D4;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(t2 / (float)D4 - mean * mean, 0.0f) + eps);
    }
    __syncthreads();
    const float mean = s_mean, inv = s_inv;
    const float4* gw = reinterpret_cast<const float4*>(w);
    const float4* gb = reinterpret_cast<const float4*>(b);
    uint2* out = reinterpret_cast<uint2*>(dst_f16) + (size_t)row * D4_4;
    n = 0;
    for (int i = tid; i < D4_4; i += tpg, ++n) {
        float4 v;
        if (n < 4) {
            v = loc[n];
        } else {
            const int q = i / C4;
            const int c4 = i - q * C4;
            const int py = (q & 1) ? y1 : y0;
            const int px = (q & 2) ? x1 : x0;
            v = (py < H && px < W) ? src4[((size_t)py * W + px) * C4 + c4] : zero4;
        }
        const float4 g = gw[i], o = gb[i];
        out[i] = tf_pack_float4_u2(make_float4(
            (v.x - mean) * inv * g.x + o.x, (v.y - mean) * inv * g.y + o.y,
            (v.z - mean) * inv * g.z + o.z, (v.w - mean) * inv * g.w + o.w));
    }
}

// Patch embedding input straight from an NCHW image (FP16 or FP32): [B, C, H_in, W_in] -> FP16 rows
// [B * H_out * W_out, Kh * Kw * C], the layout of cnn_im2col_f32_to_f16.
extern "C" __global__ void swin_im2col_nchw_f16(
    const void* __restrict__ src, __half* __restrict__ col, CnnIm2ColParams p, int in_is_f16)
{
    const int K_col = p.Kh * p.Kw * p.C_in, k = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= K_col) return;
    const int hw = p.H_out * p.W_out, M = p.B * hw;
    const int c = k % p.C_in, kk = k / p.C_in, kh = kk / p.Kw, kw = kk - kh * p.Kw;
    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M; row += (int)(gridDim.y * blockDim.y)) {
        const int b = row / hw, rem = row - b * hw, oh = rem / p.W_out, ow = rem - oh * p.W_out;
        const int ih = oh * p.sh - p.ph + kh * p.dh, iw = ow * p.sw - p.pw + kw * p.dw;
        __half v = __float2half(0.0f);
        if ((unsigned)ih < (unsigned)p.H_in && (unsigned)iw < (unsigned)p.W_in) {
            const size_t i = (((size_t)b * p.C_in + c) * p.H_in + ih) * p.W_in + iw;
            v = in_is_f16 ? static_cast<const __half*>(src)[i] : __float2half(static_cast<const float*>(src)[i]);
        }
        col[(size_t)row * K_col + k] = v;
    }
}

// Flat FP32 -> FP16 cast for classifier logits / flat token outputs
extern "C" __global__ void swin_f32_to_f16_flat(
    const float* __restrict__ src, __half* __restrict__ dst, size_t total)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = __float2half(src[i]);
    }
}

// Segmentation logits: classifier output [B * H * W, C_pad] FP32 + bias -> NCHW [B, C, H, W] (FP16 or FP32).
// A block turns a tile of 32 pixels x 32 channels in shared memory, so global reads and writes are both contiguous.
// Grid (ceil(C / 32), B * ceil(H * W / 32)), block 256.
extern "C" __global__ void swin_seg_logits_nchw(
    const float* __restrict__ src, const float* __restrict__ bias, void* __restrict__ dst,
    int B, int HW, int C, int C_pad, int out_is_f16)
{
    __shared__ float tile[32][32];
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const int c0 = (int)blockIdx.x * 32, tiles = (HW + 31) / 32, c_in = c0 + lane;
    for (int t = (int)blockIdx.y; t < B * tiles; t += (int)gridDim.y) {
        const int b = t / tiles, p0 = (t - b * tiles) * 32;
        if (c_in < C) {
            const float bv = bias[c_in];
            for (int i = warp; i < 32 && p0 + i < HW; i += 8) {
                tile[lane][i] = src[((size_t)b * HW + p0 + i) * C_pad + c_in] + bv;
            }
        }
        __syncthreads();
        if (p0 + lane < HW) {
            for (int i = warp; i < 32 && c0 + i < C; i += 8) {
                const size_t o = ((size_t)b * C + c0 + i) * HW + p0 + lane;
                const float v = tile[i][lane];
                if (out_is_f16) static_cast<__half*>(dst)[o] = __float2half(v);
                else static_cast<float*>(dst)[o] = v;
            }
        }
        __syncthreads();
    }
}

// LayerNorm for narrow rows, C <= 128 and C % 4 == 0: [M, C] FP32 -> FP32 (dst_f32 may be src) and/or FP16.
// Block (32, rows): one warp holds a whole row, so there is no shared memory and no barrier. cnn_layernorm_f32 gives
// each row a block of 128 threads, of which only C / 4 have work. Same formula; the last bits can differ.
extern "C" __global__ void swin_layernorm_narrow(
    const float* src, const float* __restrict__ w, const float* __restrict__ b,
    float* dst_f32, __half* __restrict__ dst_f16, int M, int C, float eps)
{
    const int C4 = C >> 2, i = (int)threadIdx.x;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 g = i < C4 ? reinterpret_cast<const float4*>(w)[i] : zero;
    const float4 o = i < C4 ? reinterpret_cast<const float4*>(b)[i] : zero;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        const size_t at = (size_t)m * C4 + i;
        const float4 v = i < C4 ? reinterpret_cast<const float4*>(src)[at] : zero;
        const float s1 = tf_warp_sum(v.x + v.y + v.z + v.w);
        const float s2 = tf_warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        const float mean = s1 / (float)C, inv = rsqrtf(fmaxf(s2 / (float)C - mean * mean, 0.0f) + eps);
        if (i >= C4) continue;
        const float4 r = make_float4((v.x - mean) * inv * g.x + o.x, (v.y - mean) * inv * g.y + o.y,
                                     (v.z - mean) * inv * g.z + o.z, (v.w - mean) * inv * g.w + o.w);
        if (dst_f32) reinterpret_cast<float4*>(dst_f32)[at] = r;
        if (dst_f16) reinterpret_cast<uint2*>(dst_f16)[at] = tf_pack_float4_u2(r);
    }
}

// SegFormer decode head after the four folded projections (stage features times linear_fuse * linear_c, one GEMM
// per stage at the stage's own resolution): bilinear upsample (align_corners=False) to [H, W], sum over the stages
// in FP32, BatchNorm affine, ReLU -> FP16. A stage that already has the output size is read directly.
struct SwinFoldHeadParams {
    int B, H, W, C;
    int h[4], w[4];
};

__device__ __forceinline__ float  swin_mad(float acc, float v, float k) { return fmaf(v, k, acc); }
__device__ __forceinline__ float4 swin_mad(float4 acc, float4 v, float k) {
    return make_float4(fmaf(v.x, k, acc.x), fmaf(v.y, k, acc.y), fmaf(v.z, k, acc.z), fmaf(v.w, k, acc.w));
}
__device__ __forceinline__ void swin_affine_relu_store(__half* dst, size_t i, float v, float s, float b) {
    dst[i] = __float2half(fmaxf(fmaf(v, s, b), 0.0f));
}
__device__ __forceinline__ void swin_affine_relu_store(__half* dst, size_t i, float4 v, float4 s, float4 b) {
    reinterpret_cast<uint2*>(dst)[i] = tf_pack_float4_u2(make_float4(
        fmaxf(fmaf(v.x, s.x, b.x), 0.0f), fmaxf(fmaf(v.y, s.y, b.y), 0.0f),
        fmaxf(fmaf(v.z, s.z, b.z), 0.0f), fmaxf(fmaf(v.w, s.w, b.w), 0.0f)));
}

// T = float4 (n = C / 4 lanes) or float (n = C lanes).
template <typename T>
__device__ __forceinline__ void swin_fold_head_impl(
    const float* const* src, const float* scale, const float* bias, __half* dst, const SwinFoldHeadParams& p, int n)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= n) return;
    const T sv = reinterpret_cast<const T*>(scale)[c], bv = reinterpret_cast<const T*>(bias)[c];
    int hw = p.H * p.W, M = p.B * hw;
    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M; row += (int)(gridDim.y * blockDim.y)) {
        int bn = row / hw, rem = row - bn * hw;
        int oh = rem / p.W, ow = rem - oh * p.W;
        T acc{};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int hi = p.h[s], wi = p.w[s];
            const T* sb = reinterpret_cast<const T*>(src[s]) + (size_t)bn * hi * wi * n + c;
            if (hi == p.H && wi == p.W) {
                acc = swin_mad(acc, sb[(size_t)rem * n], 1.0f);
                continue;
            }
            float fy = ((float)oh + 0.5f) * ((float)hi / (float)p.H) - 0.5f;
            float fx = ((float)ow + 0.5f) * ((float)wi / (float)p.W) - 0.5f;
            int y0 = max((int)floorf(fy), 0), y1 = min(y0 + 1, hi - 1);
            int x0 = max((int)floorf(fx), 0), x1 = min(x0 + 1, wi - 1);
            float wy = fminf(fmaxf(fy - (float)y0, 0.0f), 1.0f);
            float wx = fminf(fmaxf(fx - (float)x0, 0.0f), 1.0f);
            acc = swin_mad(acc, sb[((size_t)y0 * wi + x0) * n], (1.0f - wx) * (1.0f - wy));
            acc = swin_mad(acc, sb[((size_t)y0 * wi + x1) * n], wx * (1.0f - wy));
            acc = swin_mad(acc, sb[((size_t)y1 * wi + x0) * n], (1.0f - wx) * wy);
            acc = swin_mad(acc, sb[((size_t)y1 * wi + x1) * n], wx * wy);
        }
        swin_affine_relu_store(dst, (size_t)row * n + c, acc, sv, bv);
    }
}

extern "C" __global__ void swin_fold_head_f16(
    const float* __restrict__ s0, const float* __restrict__ s1, const float* __restrict__ s2, const float* __restrict__ s3,
    const float* __restrict__ scale, const float* __restrict__ bias, __half* __restrict__ dst, SwinFoldHeadParams p)
{
    const float* src[4] = { s0, s1, s2, s3 };
    swin_fold_head_impl<float>(src, scale, bias, dst, p, p.C);
}

// Vectorized float4 variant when C % 4 == 0
extern "C" __global__ void swin_fold_head_vec4_f16(
    const float* __restrict__ s0, const float* __restrict__ s1, const float* __restrict__ s2, const float* __restrict__ s3,
    const float* __restrict__ scale, const float* __restrict__ bias, __half* __restrict__ dst, SwinFoldHeadParams p)
{
    const float* src[4] = { s0, s1, s2, s3 };
    swin_fold_head_impl<float4>(src, scale, bias, dst, p, p.C >> 2);
}

// Mix-FFN depthwise 3x3 convolution (stride 1, zero padding 1) + bias + exact GELU -> FP16, C % 4 == 0.
// A warp walks a run of 8 pixels in one image row, a lane owns 4 channels: the weights are read once per run and each
// step loads only the column that enters the window. Same order of operations as cnn_dwconv2d_vec4_f32.
extern "C" __global__ void swin_dwconv3x3_gelu_f16(
    const float* __restrict__ src, const float* __restrict__ w, const float* __restrict__ b,
    __half* __restrict__ dst, int B, int H, int W, int C)
{
    constexpr int RUN = 8;
    const int C4 = C >> 2, c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= C4) return;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 bv = reinterpret_cast<const float4*>(b)[c4];
    float4 k[3][3];
    const float* wc = w + (size_t)c4 * 36;
    #pragma unroll
    for (int i = 0; i < 9; ++i) k[i / 3][i % 3] = make_float4(wc[i], wc[9 + i], wc[18 + i], wc[27 + i]);
    const int runs = (W + RUN - 1) / RUN, total = B * H * runs;
    for (int run = (int)(blockIdx.y * blockDim.y + threadIdx.y); run < total; run += (int)(gridDim.y * blockDim.y)) {
        const int line = run / runs, x0 = (run - line * runs) * RUN, y = line % H;
        const bool up = y > 0, down = y + 1 < H;
        const float4* mid = reinterpret_cast<const float4*>(src) + (size_t)line * W * C4 + c4;
        const float4 *top = mid - (size_t)W * C4, *low = mid + (size_t)W * C4;
        uint2* out = reinterpret_cast<uint2*>(dst) + (size_t)line * W * C4 + c4;
        float4 v[3][3];
        auto column = [&](int x, int c) {
            const bool in = (unsigned)x < (unsigned)W;
            const size_t o = (size_t)(in ? x : 0) * C4;
            v[0][c] = (in && up) ? top[o] : zero;
            v[1][c] = in ? mid[o] : zero;
            v[2][c] = (in && down) ? low[o] : zero;
        };
        column(x0 - 1, 0);
        column(x0, 1);
        #pragma unroll
        for (int i = 0; i < RUN; ++i) {
            const int x = x0 + i;
            if (x >= W) break;
            column(x + 1, 2);
            float4 a = bv;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    a = make_float4(fmaf(v[r][c].x, k[r][c].x, a.x), fmaf(v[r][c].y, k[r][c].y, a.y),
                                    fmaf(v[r][c].z, k[r][c].z, a.z), fmaf(v[r][c].w, k[r][c].w, a.w));
                }
                v[r][0] = v[r][1];
                v[r][1] = v[r][2];
            }
            out[(size_t)x * C4] = tf_pack_float4_u2(make_float4(tf_geluf(a.x), tf_geluf(a.y), tf_geluf(a.z), tf_geluf(a.w)));
        }
    }
}
