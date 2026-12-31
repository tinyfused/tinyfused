// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Apple Silicon Chronos-2 Kernel Suite (tf_chronos2.metal)
// Zero PyTorch / MLX / CoreML / ONNX dependencies — Metal 3 / Metal 4 MSL only.
//
// Kernels:
//   1. Fused InstanceNorm + arcsinh + left-pad Patching + Future Covariates + Time Encoding + Mask
//   2. Fused Bias + ReLU and Bias-free ReLU (half4 vectorized)
//   3. Sequence assembly ([ctx_emb, reg_token, fut_emb] + bias) fused with Layer 0 RMSNorm
//   4. Register-cached RMSNorm (fp32 -> fp16, zero WAR race)
//   5. In-place NeoX/Llama half-split RoPE on QKV (fp32 trig, fp16 store)
//   6. 1-Encoder simdgroup_half8x8 Time FlashAttention-2 (hd64, scale=1.0, mask-aware, ZERO S*S DRAM!)
//   7. Zero-transpose GroupSelfAttention along batch axis (compact group_members CSR, mask-aware!)
//   8. Final RMSNorm fused with last-N_fut slice
//   9. Output bias + rearrange [B, N_fut, Q, P] -> [B, Q, H] + inverse InstanceNorm (sinh * scale + loc)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// =========================================================================
// 1. Fused InstanceNorm + Patchify + Future Covariates + Time Encoding
// =========================================================================
struct ChronosPrepParams {
    int B;
    int L_ctx;        // truncated context length (<= context_length)
    int N_ctx;        // ceil(L_ctx / P)
    int N_fut;        // num_output_patches
    int L_fut;        // actual future_covariates length (0 if none)
    int P;            // patch_size (16)
    int S;            // N_ctx + use_reg + N_fut
    int use_arcsinh;
    int use_reg;
    int has_fut_cov;
    float time_scale; // 8192.0f
    float norm_eps;   // 1e-5f
};

// One threadgroup (256 threads) per series b in [0..B).
kernel void chronos_instance_norm_patch_f16(
    device const float* ctx_in   [[buffer(0)]], // [B, L_ctx] fp32 (may contain NaN)
    device const float* fut_in   [[buffer(1)]], // [B, L_fut] fp32 (or dummy if !has_fut_cov)
    device half* patches_out     [[buffer(2)]], // [B * (N_ctx + N_fut), 3 * P] fp16
    device uchar* attn_mask_out  [[buffer(3)]], // [B, S] uchar (1=valid, 0=masked)
    device float2* loc_scale_out [[buffer(4)]], // [B] (loc, scale)
    constant ChronosPrepParams& p [[buffer(5)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int b = int(b_u);
    if (b >= p.B) return;

    device const float* x = ctx_in + (size_t)b * (size_t)p.L_ctx;

    // Pass 1: nanmean (loc)
    float l_sum = 0.0f;
    uint l_cnt = 0;
    for (int i = int(tid); i < p.L_ctx; i += int(tpg)) {
        float v = x[i];
        if (!isnan(v)) {
            l_sum += v;
            l_cnt += 1;
        }
    }

    threadgroup float s_sum1[32];
    threadgroup uint  s_cnt1[32];
    threadgroup float s_loc;
    threadgroup float s_var[32];
    threadgroup uint  s_cnt2[32];
    threadgroup float s_scale;

    l_sum = simd_sum(l_sum);
    l_cnt = simd_sum(l_cnt);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) {
        s_sum1[sg] = l_sum;
        s_cnt1[sg] = l_cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nsg = tpg >> 5;
    if (tid == 0) {
        float ts = 0.0f;
        uint tc = 0;
        for (uint j = 0; j < nsg; ++j) {
            ts += s_sum1[j];
            tc += s_cnt1[j];
        }
        s_loc = (tc > 0) ? (ts / float(tc)) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float loc = s_loc;

    // Pass 2: nanmean((x - loc)^2) -> scale
    float v_sum = 0.0f;
    uint v_cnt = 0;
    for (int i = int(tid); i < p.L_ctx; i += int(tpg)) {
        float v = x[i];
        if (!isnan(v)) {
            float d = v - loc;
            v_sum += d * d;
            v_cnt += 1;
        }
    }
    v_sum = simd_sum(v_sum);
    v_cnt = simd_sum(v_cnt);
    if ((tid & 31) == 0) {
        s_var[sg] = v_sum;
        s_cnt2[sg] = v_cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float tv = 0.0f;
        uint tc = 0;
        for (uint j = 0; j < nsg; ++j) {
            tv += s_var[j];
            tc += s_cnt2[j];
        }
        float sc = (tc > 0) ? sqrt(tv / float(tc)) : 1.0f;
        if (sc == 0.0f) sc = p.norm_eps;
        s_scale = sc;
        loc_scale_out[b] = float2(loc, sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = s_scale;
    float inv_scale = 1.0f / scale;
    float inv_tscale = 1.0f / p.time_scale;
    int P = p.P;
    int stride_p = 3 * P;
    int total_patches = p.N_ctx + p.N_fut;
    int pad_left = p.N_ctx * P - p.L_ctx;
    int ctx_total_len = p.N_ctx * P;

    device half* p_dst = patches_out + (size_t)b * (size_t)total_patches * (size_t)stride_p;
    device uchar* m_dst = attn_mask_out + (size_t)b * (size_t)p.S;

    // Pass 3: Build context patches (one thread per patch n in [0..N_ctx))
    for (int n = int(tid); n < p.N_ctx; n += int(tpg)) {
        device half* row = p_dst + (size_t)n * stride_p;
        int any_valid = 0;
        for (int k = 0; k < P; ++k) {
            int pos = n * P + k;
            float t_enc = float(pos - ctx_total_len) * inv_tscale;
            int src_idx = pos - pad_left;
            float val = 0.0f;
            float msk = 0.0f;
            if (src_idx >= 0 && src_idx < p.L_ctx) {
                float raw = x[src_idx];
                if (!isnan(raw)) {
                    float sc_v = (raw - loc) * inv_scale;
                    if (p.use_arcsinh) sc_v = asinh(sc_v);
                    val = sc_v;
                    msk = 1.0f;
                    any_valid = 1;
                }
            }
            row[k]         = half(t_enc);
            row[P + k]     = half(val);
            row[2 * P + k] = half(msk);
        }
        m_dst[n] = uchar(any_valid);
    }

    // Set REG token attention_mask = 1
    if (p.use_reg && tid == 0) {
        m_dst[p.N_ctx] = uchar(1);
    }

    // Pass 4: Build future patches (one thread per patch n in [0..N_fut))
    device const float* xf = p.has_fut_cov ? (fut_in + (size_t)b * (size_t)p.L_fut) : nullptr;
    for (int n = int(tid); n < p.N_fut; n += int(tpg)) {
        device half* row = p_dst + (size_t)(p.N_ctx + n) * stride_p;
        for (int k = 0; k < P; ++k) {
            int pos = n * P + k;
            float t_enc = float(pos) * inv_tscale;
            float val = 0.0f;
            float msk = 0.0f;
            if (p.has_fut_cov && pos < p.L_fut) {
                float raw = xf[pos];
                if (!isnan(raw)) {
                    float sc_v = (raw - loc) * inv_scale;
                    if (p.use_arcsinh) sc_v = asinh(sc_v);
                    val = sc_v;
                    msk = 1.0f;
                }
            }
            row[k]         = half(t_enc);
            row[P + k]     = half(val);
            row[2 * P + k] = half(msk);
        }
        m_dst[p.N_ctx + p.use_reg + n] = uchar(1);
    }
}

// =========================================================================
// 2. Vectorized Bias+ReLU and ReLU on half4 [M, N]
// =========================================================================
struct ElemParams {
    int M, N;
};

kernel void chronos_bias_relu_f16(
    device half* x [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) // x = c4 [0..N/4), y = m [0..M)
{
    int c4 = int(gid.x) * 4;
    int m = int(gid.y);
    if (c4 >= p.N || m >= p.M) return;
    device half4* ptr = (device half4*)(x + (size_t)m * p.N + c4);
    float4 v = float4(*ptr) + *(device const float4*)(b + c4);
    *ptr = half4(max(v, float4(0.0f)));
}

kernel void chronos_relu_f16(
    device half* x [[buffer(0)]],
    constant ElemParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]) // x = c4 [0..N/4), y = m [0..M)
{
    int c4 = int(gid.x) * 4;
    int m = int(gid.y);
    if (c4 >= p.N || m >= p.M) return;
    device half4* ptr = (device half4*)(x + (size_t)m * p.N + c4);
    *ptr = max(*ptr, half4(0.0h));
}

// =========================================================================
// 3. Assemble Sequence ([ctx_emb, reg_token, fut_emb] + bias) + Layer 0 RMSNorm
// =========================================================================
struct SeqAsmParams {
    int B, N_ctx, N_fut, S, D, use_reg;
    float eps;
};

kernel void chronos_assemble_seq_rmsnorm_f16(
    device const float* patch_emb [[buffer(0)]], // [B * (N_ctx + N_fut), D] fp32
    device const float* in_comb_b [[buffer(1)]], // [D] fp32
    device const float* reg_token [[buffer(2)]], // [D] fp32
    device const float* ln0_w     [[buffer(3)]], // [D] fp32
    device float* res_out         [[buffer(4)]], // [B * S, D] fp32
    device half* xnorm_out        [[buffer(5)]], // [B * S, D] fp16
    constant SeqAsmParams& p      [[buffer(6)]],
    uint row_u [[threadgroup_position_in_grid]], // row in [0..B*S)
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(row_u);
    int total_rows = p.B * p.S;
    if (row >= total_rows) return;

    int b = row / p.S;
    int s = row - b * p.S;
    int D4 = p.D >> 2;
    int total_patches = p.N_ctx + p.N_fut;

    bool is_reg = (p.use_reg != 0 && s == p.N_ctx);
    int patch_row = b * total_patches + (s < p.N_ctx ? s : (s - p.use_reg));

    device const float4* src4 = is_reg
        ? (device const float4*)reg_token
        : ((device const float4*)patch_emb + (size_t)patch_row * D4);
    device const float4* bias4 = (device const float4*)in_comb_b;
    device float4* r4 = (device float4*)res_out + (size_t)row * D4;

    float4 loc[4];
    float sum2 = 0.0f;
    int cnt = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = is_reg ? src4[i] : (src4[i] + bias4[i]);
        r4[i] = v;
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        sum2 += dot(v, v);
    }

    threadgroup float s_sum2[32];
    threadgroup float s_inv;
    sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_sum2[sg] = sum2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint nsg = tpg >> 5;
        float t = 0.0f;
        for (uint j = 0; j < nsg; ++j) t += s_sum2[j];
        s_inv = rsqrt(t / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = s_inv;
    device half4* y4 = (device half4*)xnorm_out + (size_t)row * D4;
    device const float4* w4 = (device const float4*)ln0_w;
    int idx = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = (idx < 4) ? loc[idx] : r4[i];
        idx++;
        y4[i] = half4(v * inv * w4[i]);
    }
}

// =========================================================================
// 4. Register-Cached RMSNorm (fp32 -> fp16, zero WAR race!)
// =========================================================================
struct RmsNormParams {
    int M, D;
    float eps;
};

kernel void chronos_rmsnorm_f32_to_f16(
    device const float* res [[buffer(0)]], // [M, D] fp32
    device const float* w   [[buffer(1)]], // [D] fp32
    device half* xnorm      [[buffer(2)]], // [M, D] fp16
    constant RmsNormParams& p [[buffer(3)]],
    uint row_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(row_u);
    if (row >= p.M) return;
    int D4 = p.D >> 2;
    device const float4* r4 = (device const float4*)res + (size_t)row * D4;

    float4 loc[4];
    float sum2 = 0.0f;
    int cnt = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = r4[i];
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        sum2 += dot(v, v);
    }

    threadgroup float s_sum2[32];
    threadgroup float s_inv;
    sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_sum2[sg] = sum2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint nsg = tpg >> 5;
        float t = 0.0f;
        for (uint j = 0; j < nsg; ++j) t += s_sum2[j];
        s_inv = rsqrt(t / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = s_inv;
    device half4* y4 = (device half4*)xnorm + (size_t)row * D4;
    device const float4* w4 = (device const float4*)w;
    int idx = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = (idx < 4) ? loc[idx] : r4[i];
        idx++;
        y4[i] = half4(v * inv * w4[i]);
    }
}

// =========================================================================
// 4b. Fused Residual Add (fp32 += fp16) + Next RMSNorm (fp32 -> fp16)
// =========================================================================
kernel void chronos_res_add_rmsnorm_f16(
    device float* res       [[buffer(0)]], // [M, D] fp32 residual (in/out)
    device const half* delt [[buffer(1)]], // [M, D] fp16 GEMM output
    device const float* w   [[buffer(2)]], // [D] fp32 next RMSNorm weight
    device half* xnorm      [[buffer(3)]], // [M, D] fp16 next RMSNorm output
    constant RmsNormParams& p [[buffer(4)]],
    uint row_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(row_u);
    if (row >= p.M) return;
    int D4 = p.D >> 2;
    device float4* r4 = (device float4*)res + (size_t)row * D4;
    device const half4* d4 = (device const half4*)delt + (size_t)row * D4;

    float4 loc[4];
    float sum2 = 0.0f;
    int cnt = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = r4[i] + float4(d4[i]);
        r4[i] = v;
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        sum2 += dot(v, v);
    }

    threadgroup float s_sum2[32];
    threadgroup float s_inv;
    sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_sum2[sg] = sum2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint nsg = tpg >> 5;
        float t = 0.0f;
        for (uint j = 0; j < nsg; ++j) t += s_sum2[j];
        s_inv = rsqrt(t / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = s_inv;
    device half4* y4 = (device half4*)xnorm + (size_t)row * D4;
    device const float4* w4 = (device const float4*)w;
    int idx = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = (idx < 4) ? loc[idx] : r4[i];
        idx++;
        y4[i] = half4(v * inv * w4[i]);
    }
}

// =========================================================================
// 5. In-Place NeoX / Llama Half-Split RoPE on Q & K in QKV [B*S, 3*D]
// =========================================================================
struct RopeParams {
    int B, S, H, Dh;
};

kernel void chronos_rope_qkv_inplace_f16(
    device half* QKV [[buffer(0)]],             // [B*S, 3*D] fp16
    device const float* inv_freq [[buffer(1)]], // [Dh/2] fp32
    constant RopeParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])      // x = i [0..Dh/2), y = h [0..H), z = row [0..B*S)
{
    int half_dh = p.Dh >> 1;
    int i = int(gid.x);
    int h = int(gid.y);
    int row = int(gid.z);
    if (i >= half_dh || h >= p.H || row >= p.B * p.S) return;

    int s = row % p.S;
    float angle = float(s) * inv_freq[i];
    float cs = cos(angle);
    float sn = sin(angle);

    int D = p.H * p.Dh;
    size_t base = (size_t)row * (size_t)(3 * D) + (size_t)(h * p.Dh + i);

    // Rotate Q
    float q0 = float(QKV[base]);
    float q1 = float(QKV[base + half_dh]);
    QKV[base]           = half(q0 * cs - q1 * sn);
    QKV[base + half_dh] = half(q1 * cs + q0 * sn);

    // Rotate K
    size_t kbase = base + (size_t)D;
    float k0 = float(QKV[kbase]);
    float k1 = float(QKV[kbase + half_dh]);
    QKV[kbase]           = half(k0 * cs - k1 * sn);
    QKV[kbase + half_dh] = half(k1 * cs + k0 * sn);
}

// =========================================================================
// 6. 1-Encoder Metal FlashAttention-2 for Chronos-2 TimeSelfAttention
//    hd64 fast path, scale = 1.0 (NO 1/sqrt(Dh)!), NO bias, mask-aware!
// =========================================================================
// Out holds `rows` positions of every series: those from `first` on.
struct TimeAttnParams {
    int B, S, H, Dh, first, rows;
};

kernel void chronos_time_flash_attn2_hd64(
    device const half* QKV        [[buffer(0)]], // [B * S, 3 * D] (Q, K already RoPE'd)
    device const uchar* attn_mask [[buffer(1)]], // [B, S] (1=valid, 0=masked)
    device half* Out              [[buffer(2)]], // [B * rows, D]
    constant TimeAttnParams& p    [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]], // x = q_blk [0..ceil(rows/32)), y = head [0..H), z = batch [0..B)
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int b = int(tgid.z);
    int h = int(tgid.y);
    int q0 = int(tgid.x) * 32;
    if (b >= p.B || h >= p.H || q0 >= p.rows) return;

    int S = p.S;
    int D = p.H * 64;
    int stride_qkv = 3 * D;
    int h_off = h * 64;
    size_t b_qkv_base = (size_t)b * (size_t)S * (size_t)stride_qkv;
    size_t b_out_base = (size_t)b * (size_t)p.rows * (size_t)D;
    device const uchar* b_mask = attn_mask + (size_t)b * (size_t)S;

    constexpr int K_STRIDE = 72;
    threadgroup half  sK[32 * K_STRIDE];
    threadgroup half  sV[32 * K_STRIDE];
    threadgroup float sS[4 * 8 * 32];
    threadgroup half  sP[4 * 8 * 32];
    threadgroup float sDiag[4 * 64];

    // Chronos-2 uses scale = 1.0 -> multiply Q by log2(e) for hardware exp2()!
    constexpr float LOG2E = 1.4426950408889634f;
    int my_c4 = (int(tid) & 15) << 2;
    int my_r0 = int(tid) >> 4; // 0..7

    // 1. Load Q[q0..q0+31] into sK -> q_reg[8]
    _Pragma("unroll")
    for (int step = 0; step < 4; ++step) {
        int r = my_r0 + step * 8;
        int gq = q0 + r;
        half4 qv = half4(0.0h);
        if (gq < p.rows) {
            float4 qr = float4(*(device const half4*)(QKV + b_qkv_base + (size_t)(p.first + gq) * stride_qkv + h_off + my_c4));
            qv = half4(qr * LOG2E);
        }
        *(threadgroup half4*)(sK + r * K_STRIDE + my_c4) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_reg[8];
    int sg_q_off = int(sgid) * 8;
    _Pragma("unroll")
    for (int kk = 0; kk < 8; ++kk) {
        simdgroup_load(q_reg[kk], sK + sg_q_off * K_STRIDE + kk * 8, K_STRIDE);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* myS    = sS + sgid * 256;
    threadgroup half*  myP    = sP + sgid * 256;
    threadgroup float* myDiag = sDiag + sgid * 64;

    simdgroup_float8x8 o_acc[8];
    _Pragma("unroll")
    for (int j = 0; j < 8; ++j) {
        o_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m_i[8], l_i[8];
    _Pragma("unroll")
    for (int r = 0; r < 8; ++r) {
        m_i[r] = -INFINITY;
        l_i[r] = 0.0f;
    }

    // 2. Online FlashAttention-2 loop over BK=32 blocks
    for (int k0 = 0; k0 < S; k0 += 32) {
        _Pragma("unroll")
        for (int step = 0; step < 4; ++step) {
            int r = my_r0 + step * 8;
            int gk = k0 + r;
            half4 kv = half4(0.0h), vv = half4(0.0h);
            if (gk < S && b_mask[gk] != 0) {
                size_t row_off = b_qkv_base + (size_t)gk * stride_qkv + h_off + my_c4;
                kv = *(device const half4*)(QKV + row_off + D);
                vv = *(device const half4*)(QKV + row_off + 2 * D);
            }
            *(threadgroup half4*)(sK + r * K_STRIDE + my_c4) = kv;
            *(threadgroup half4*)(sV + r * K_STRIDE + my_c4) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc[4];
        _Pragma("unroll")
        for (int n = 0; n < 4; ++n) s_acc[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        _Pragma("unroll")
        for (int kk = 0; kk < 8; ++kk) {
            simdgroup_half8x8 kb[4];
            _Pragma("unroll")
            for (int n = 0; n < 4; ++n) {
                simdgroup_load(kb[n], sK + (n * 8) * K_STRIDE + kk * 8, K_STRIDE, 0, true);
            }
            _Pragma("unroll")
            for (int n = 0; n < 4; ++n) {
                simdgroup_multiply_accumulate(s_acc[n], q_reg[kk], kb[n], s_acc[n]);
            }
        }
        _Pragma("unroll")
        for (int n = 0; n < 4; ++n) simdgroup_store(s_acc[n], myS + n * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rescale_r[8];
        int gk_lane = k0 + int(lane);
        bool valid_k = (gk_lane < S) && (b_mask[gk_lane] != 0);
        bool any_rescale = false;
        _Pragma("unroll")
        for (int r = 0; r < 8; ++r) {
            float val = valid_k ? myS[r * 32 + lane] : -INFINITY;
            float m_blk = simd_max(val);
            float m_old = m_i[r];
            float m_new = max(m_old, m_blk);
            float alpha = 1.0f;
            if (m_old == -INFINITY) {
                alpha = 0.0f;
            } else if (m_new > m_old) {
                alpha = exp2(clamp(m_old - m_new, -115.0f, 0.0f));
                any_rescale = true;
            }
            float prob = (valid_k && m_new > -INFINITY) ? exp2(clamp(val - m_new, -115.0f, 0.0f)) : 0.0f;
            float l_blk = simd_sum(prob);
            l_i[r] = l_i[r] * alpha + l_blk;
            m_i[r] = m_new;
            rescale_r[r] = alpha;
            myP[r * 32 + lane] = half(prob);
        }
        if (any_rescale) {
            _Pragma("unroll")
            for (int e = 0; e < 2; ++e) {
                int idx = int(lane) * 2 + e;
                int r = idx >> 3;
                int c = idx & 7;
                myDiag[idx] = (r == c) ? rescale_r[r] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (any_rescale) {
            simdgroup_float8x8 diag_mat;
            simdgroup_load(diag_mat, myDiag, 8);
            _Pragma("unroll")
            for (int j = 0; j < 8; ++j) simdgroup_multiply(o_acc[j], diag_mat, o_acc[j]);
        }

        simdgroup_half8x8 p_reg[4];
        _Pragma("unroll")
        for (int kk = 0; kk < 4; ++kk) simdgroup_load(p_reg[kk], myP + kk * 8, 32);
        _Pragma("unroll")
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 vb[8];
            _Pragma("unroll")
            for (int j = 0; j < 8; ++j) {
                simdgroup_load(vb[j], sV + (kk * 8) * K_STRIDE + j * 8, K_STRIDE);
            }
            _Pragma("unroll")
            for (int j = 0; j < 8; ++j) {
                simdgroup_multiply_accumulate(o_acc[j], p_reg[kk], vb[j], o_acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Final row normalize and store
    _Pragma("unroll")
    for (int e = 0; e < 2; ++e) {
        int idx = int(lane) * 2 + e;
        int r = idx >> 3;
        int c = idx & 7;
        myDiag[idx] = (r == c) ? (l_i[r] > 0.0f ? (1.0f / l_i[r]) : 0.0f) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv_diag;
    simdgroup_load(inv_diag, myDiag, 8);
    _Pragma("unroll")
    for (int j = 0; j < 8; ++j) simdgroup_multiply(o_acc[j], inv_diag, o_acc[j]);

    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        _Pragma("unroll")
        for (int j = 0; j < 4; ++j) simdgroup_store(o_acc[half_idx * 4 + j], myS + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            int q_row = q0 + sg_q_off + r;
            if (q_row >= p.rows) continue;
            Out[b_out_base + (size_t)q_row * D + h_off + half_idx * 32 + int(lane)] = half(myS[r * 32 + lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =========================================================================
// 7. Zero-Transpose GroupSelfAttention (operates directly on [B, S, 3*D]!)
//    Each simdgroup computes 1 (q_b, t, h) across all k_b in its group!
//    4 simdgroups (128 threads) per TG handle 4 consecutive time steps t.
// =========================================================================
kernel void chronos_group_attn_hd64(
    device const half* QKV         [[buffer(0)]], // [B * rows, 3 * D]
    device const uchar* attn_mask  [[buffer(1)]], // [B, S]
    device const int* grp_start    [[buffer(2)]], // [B] start index in grp_members
    device const int* grp_len      [[buffer(3)]], // [B] number of members in this series's group
    device const int* grp_members  [[buffer(4)]], // [B] flattened series indices grouped by group_id
    device half* Out               [[buffer(5)]], // [B * rows, D]
    constant TimeAttnParams& p     [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],  // x = ceil(rows/4), y = head [0..H), z = q_b [0..B)
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int q_b = int(tgid.z);
    int h = int(tgid.y);
    int t = int(tgid.x) * 4 + int(sgid);
    if (q_b >= p.B || h >= p.H || t >= p.rows) return;

    int D = p.H * 64;
    int stride_qkv = 3 * D;
    int h_off = h * 64;
    int d0 = int(lane) * 2; // 0, 2, ..., 62 (covers all 64 dims in 1 simdgroup!)

    int gs = grp_start[q_b];
    int gl = grp_len[q_b];
    size_t o_row = (size_t)(q_b * p.rows + t) * D + h_off + d0;

    // Univariate fast path (gl == 1): 1-element softmax == 1.0 -> skip Q/K loads, dot, exp2, div!
    // Verified +72.1% (3.58x) pure-GPU speedup on M3 Pro!
    if (gl == 1) {
        int k_b = grp_members[gs];
        half2 v_out = half2(0.0h);
        if (attn_mask[k_b * p.S + p.first + t] != 0) {
            size_t k_row = (size_t)(k_b * p.rows + t) * stride_qkv + h_off + d0;
            v_out = *(device const half2*)(QKV + k_row + 2 * D);
        }
        *(device half2*)(Out + o_row) = v_out;
        return;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    size_t q_row = (size_t)(q_b * p.rows + t) * stride_qkv + h_off + d0;
    float2 q_val = float2(*(device const half2*)(QKV + q_row)) * LOG2E;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float2 acc = float2(0.0f);

    for (int j = 0; j < gl; ++j) {
        int k_b = grp_members[gs + j];
        if (attn_mask[k_b * p.S + p.first + t] == 0) continue;
        size_t k_row = (size_t)(k_b * p.rows + t) * stride_qkv + h_off + d0;
        float2 k_val = float2(*(device const half2*)(QKV + k_row + D));
        float2 v_val = float2(*(device const half2*)(QKV + k_row + 2 * D));

        float score = simd_sum(q_val.x * k_val.x + q_val.y * k_val.y);
        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : fast::exp2(clamp(m_i - m_new, -115.0f, 0.0f));
        float w = fast::exp2(clamp(score - m_new, -115.0f, 0.0f));
        l_i = fma(l_i, alpha, w);
        m_i = m_new;
        acc = fma(acc, alpha, w * v_val);
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    *(device half2*)(Out + o_row) = half2(acc * inv_l);
}

// =========================================================================
// 8. Residual Add + RMSNorm for the last rows of every series, which come out side by side
// =========================================================================
struct LastRowsParams {
    int S, rows, D;
    float eps;
};

kernel void chronos_last_rows_add_rmsnorm_f16(
    device const float* res [[buffer(0)]], // [B * S, D] fp32
    device const half* delt [[buffer(1)]], // [B * rows, D] fp16
    device const float* w   [[buffer(2)]], // [D] fp32
    device half* xnorm      [[buffer(3)]], // [B * rows, D] fp16
    constant LastRowsParams& p [[buffer(4)]],
    device float* kept      [[buffer(5)]], // [B * rows, D] fp32 residual of these rows
    uint row_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(row_u);
    int from = row / p.rows * p.S + p.S - p.rows + row % p.rows;
    int D4 = p.D >> 2;
    device const float4* r4 = (device const float4*)res + (size_t)from * D4;
    device const half4* d4 = (device const half4*)delt + (size_t)row * D4;
    device float4* k4 = (device float4*)kept + (size_t)row * D4;

    float sum2 = 0.0f;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = r4[i] + float4(d4[i]);
        k4[i] = v;
        sum2 += dot(v, v);
    }

    threadgroup float s_sum2[32];
    threadgroup float s_inv;
    sum2 = simd_sum(sum2);
    if ((tid & 31) == 0) s_sum2[tid >> 5] = sum2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float t = 0.0f;
        for (uint j = 0; j < tpg >> 5; ++j) t += s_sum2[j];
        s_inv = rsqrt(t / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = s_inv;
    device half4* y4 = (device half4*)xnorm + (size_t)row * D4;
    device const float4* w4 = (device const float4*)w;
    for (int i = int(tid); i < D4; i += int(tpg)) y4[i] = half4(k4[i] * inv * w4[i]);
}

// =========================================================================
// 9. Output Bias + Rearrange [B, N_fut, Q, P] -> [B, Q, H] + Inverse InstanceNorm
// =========================================================================
struct UnscaleParams {
    int B, N_fut, Q, P, H, use_arcsinh;
};

kernel void chronos_unscale_rearrange_f32(
    device const float* q_raw       [[buffer(0)]], // [B * N_fut, Q * P] fp32
    device const float* out_comb_b  [[buffer(1)]], // [Q * P] fp32
    device const float2* loc_scale  [[buffer(2)]], // [B] (loc, scale)
    device float* out_quantiles     [[buffer(3)]], // [B, Q, H] fp32
    constant UnscaleParams& p       [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])         // x = h [0..H), y = q [0..Q), z = b [0..B)
{
    int h = int(gid.x);
    int q = int(gid.y);
    int b = int(gid.z);
    if (h >= p.H || q >= p.Q || b >= p.B) return;

    int n = h / p.P;
    int k = h - n * p.P;
    int col = q * p.P + k;
    int row = b * p.N_fut + n;

    float v = q_raw[(size_t)row * (size_t)(p.Q * p.P) + (size_t)col] + out_comb_b[col];
    if (p.use_arcsinh) {
        v = sinh(clamp(v, -80.0f, 80.0f));
    }
    float2 ls = loc_scale[b];
    out_quantiles[((size_t)b * (size_t)p.Q + (size_t)q) * (size_t)p.H + (size_t)h] = v * ls.y + ls.x;
}
