// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Piper TTS (VITS HiFi-GAN) Metal kernel suite.
// Assumes tf_metal_common.metal + tf_metal_conv1d.metal are prepended.
// Follows all 4 Apple Silicon bare-Metal rules:
//   1. Fast-math safe tf_tanh / pp_fast_sigmoid / tf_erf (clamped exp2/tanh -> zero NaN)
//   2. Separate threadgroup reduction arrays (zero WAR race)
//   3. Private GPU intermediate buffers
//   4. 60 Hz interactive command-buffer chunking support

constant float PP_LOG2E = 1.4426950408889634f;

inline float pp_fast_exp(float x) {
    return fast::exp2(x * PP_LOG2E);
}

inline float pp_fast_sigmoid(float x) {
    return 1.0f / (1.0f + fast::exp2(clamp(-x, -80.0f, 80.0f) * PP_LOG2E));
}

inline float tf_erf(float x) {
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float r = 1.0f - poly * pp_fast_exp(clamp(-ax * ax, -80.0f, 0.0f));
    return (x >= 0.0f) ? r : -r;
}

inline float tf_gelu_exact(float x) {
    return 0.5f * x * (1.0f + tf_erf(x * 0.7071067811865475f));
}

// =========================================================================
// 1. TextEncoder Embedding: out[t, c] = emb[ids[t], c] * sqrt(D) (float4 vectorized!)
// =========================================================================
struct EmbedParams {
    int T, D;
    float scale;
};

kernel void pp_embed_f32(
    device const int* ids [[buffer(0)]],
    device const float* emb [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    device half* out_f16 [[buffer(3)]],
    constant EmbedParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int t = int(gid.y);
    if (c >= p.D || t >= p.T) return;
    int id = ids[t];
    float v = emb[(size_t)id * p.D + c] * p.scale;
    size_t idx = (size_t)t * p.D + c;
    out_f32[idx] = v;
    out_f16[idx] = half(v);
}

kernel void pp_embed_vec4_f32(
    device const int* ids [[buffer(0)]],
    device const float4* emb4 [[buffer(1)]],
    device float4* out_f32_4 [[buffer(2)]],
    device half4* out_f16_4 [[buffer(3)]],
    constant EmbedParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int D4 = p.D >> 2;
    int c4 = int(gid.x);
    int t  = int(gid.y);
    if (c4 >= D4 || t >= p.T) return;
    int id = ids[t];
    float4 v = emb4[(size_t)id * D4 + c4] * p.scale;
    size_t idx = (size_t)t * D4 + c4;
    out_f32_4[idx] = v;
    out_f16_4[idx] = half4(v);
}

// =========================================================================
// 2A. TextEncoder Pure-FP32 simdgroup_float8x8 Relative-Position FlashAttention-2
//     Zero-spill 15.5 KB SRAM (< 16 KB -> 2 TGs/core!), 100% pure IEEE FP32!
//     Precomputes Q * rel_k ONCE before KV loop; accumulates window P weights in
//     3 registers/lane and applies rel_v ONCE in epilogue!
//     Supports head_dim == 96, window_size <= 4 (Piper VITS standard).
//     Grid: (n_heads, ceil(T / 32), 1), TG: (128, 1, 1) (4 SGs, 8 Q rows/SG)
// =========================================================================
struct RelAttnParams {
    int T, D, n_heads, head_dim, window_size;
    float inv_sqrt_d;
};

kernel void pp_rel_attn_sg_f32(
    device const float* qkv [[buffer(0)]],
    device const float* rel_k [[buffer(1)]],
    device const float* rel_v [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant RelAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int BQ = 32;
    constexpr int BKV = 16;
    constexpr int HD = 96;
    constexpr int HD4 = HD / 4; // 24 float4s per row

    int h  = int(tgid.x);
    int q0 = int(tgid.y) * BQ;
    if (h >= p.n_heads || q0 >= p.T) return;

    // 12,288 + 2,048 + 1,152 = 15,488 B < 16 KB -> 2 TGs/core!
    alignas(16) threadgroup float sKV[2 * BKV * HD]; // [32, 96] during Q init & epilogue; sK[16,96] + sV[16,96] in loop
    alignas(16) threadgroup float sS[4 * 8 * BKV];   // 8x16 score/prob tile per SG
    alignas(16) threadgroup float sQRK[BQ * 9];      // Q*rel_k in loop, reused for rel_p in epilogue!

    int D = p.D;
    int h_off = h * HD;
    int stride = 3 * D;
    int win = p.window_size;
    int n_win = 2 * win + 1; // <= 9
    float scale_log2e = p.inv_sqrt_d * PP_LOG2E;

    // 1. Load Q[q0..q0+31, 0..95] * (inv_sqrt_d * LOG2E) into sKV (768 float4s / 128 threads = 6 each)
    _Pragma("unroll")
    for (int j = 0; j < 6; ++j) {
        int idx4 = int(tid) + j * 128;
        int r = idx4 / HD4;
        int c4 = idx4 - r * HD4;
        int qr = q0 + r;
        float4 qv = (qr < p.T)
            ? (*(device const float4*)(qkv + (size_t)qr * stride + h_off + c4 * 4)) * scale_log2e
            : float4(0.0f);
        *(threadgroup float4*)(sKV + idx4 * 4) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load Q into hardware FP32 simdgroup registers (12 x 8x8 = 8x96 per SG)
    simdgroup_float8x8 q_reg[12];
    simdgroup_float8x8 o_reg[12];
    threadgroup float* myQ = sKV + int(sg) * 8 * HD;
    _Pragma("unroll")
    for (int c = 0; c < 12; ++c) {
        simdgroup_load(q_reg[c], myQ + c * 8, HD);
    }

    // Precompute sQRK[sg*8 + r][w] = dot(Q_scaled[r], rel_k[w]) ONCE before KV loop!
    for (int r = 0; r < 8; ++r) {
        float q0l = myQ[r * HD + int(lane)];
        float q1l = myQ[r * HD + 32 + int(lane)];
        float q2l = myQ[r * HD + 64 + int(lane)];
        for (int w = 0; w < n_win; ++w) {
            device const float* rkw = rel_k + w * HD;
            float d = fma(q0l, rkw[lane], fma(q1l, rkw[32 + lane], q2l * rkw[64 + lane]));
            float tot = simd_sum(d);
            if (lane == 0) sQRK[(int(sg) * 8 + r) * 9 + w] = tot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Online softmax state (each row owned by 4 lanes: cg = lane & 3, row = lane >> 2)
    int row = int(lane >> 2);
    int cg  = int(lane & 3);
    int q_local = int(sg) * 8 + row;
    int q_row = q0 + q_local;
    float m_val = -1e30f;
    float l_val = 0.0f;
    float rp0 = 0.0f, rp1 = 0.0f, rp2 = 0.0f; // rel_p for w = cg, cg+4, cg+8 (3 regs/lane!)

    threadgroup float* sK = sKV;
    threadgroup float* sV = sKV + BKV * HD;
    threadgroup float* myS = sS + int(sg) * (8 * BKV);
    threadgroup float* myDiag = sK + int(sg) * 64; // the scores have used up K by then

    for (int kv = 0; kv < p.T; kv += BKV) {
        // Load K[kv..kv+15] and V[kv..kv+15] (384 float4s each / 128 threads = 3 each)
        _Pragma("unroll")
        for (int j = 0; j < 3; ++j) {
            int idx4 = int(tid) + j * 128;
            int r = idx4 / HD4;
            int c4 = idx4 - r * HD4;
            int kt = kv + r;
            if (kt < p.T) {
                device const float* base = qkv + (size_t)kt * stride + h_off + c4 * 4;
                *(threadgroup float4*)(sK + idx4 * 4) = *(device const float4*)(base + D);
                *(threadgroup float4*)(sV + idx4 * 4) = *(device const float4*)(base + 2 * D);
            } else {
                *(threadgroup float4*)(sK + idx4 * 4) = float4(0.0f);
                *(threadgroup float4*)(sV + idx4 * 4) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q * K^T (8 x 16 = 2 simdgroup_float8x8 tiles!)
        simdgroup_float8x8 s0, s1;
        {
            simdgroup_float8x8 k0, k1;
            simdgroup_load(k0, sK, HD, 0, true);
            simdgroup_load(k1, sK + 8 * HD, HD, 0, true);
            simdgroup_multiply(s0, q_reg[0], k0);
            simdgroup_multiply(s1, q_reg[0], k1);
        }
        _Pragma("unroll")
        for (int c = 1; c < 12; ++c) {
            simdgroup_float8x8 k0, k1;
            simdgroup_load(k0, sK + c * 8, HD, 0, true);
            simdgroup_load(k1, sK + 8 * HD + c * 8, HD, 0, true);
            simdgroup_multiply_accumulate(s0, q_reg[c], k0, s0);
            simdgroup_multiply_accumulate(s1, q_reg[c], k1, s1);
        }
        simdgroup_store(s0, myS, BKV);
        simdgroup_store(s1, myS + 8, BKV);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across 4 lanes per row
        float sv[4];
        bool row_overlaps_win = (kv + BKV - 1 >= q_row - win && kv <= q_row + win);
        _Pragma("unroll")
        for (int e = 0; e < 4; ++e) {
            int col = cg * 4 + e;
            int kt = kv + col;
            if (kt < p.T) {
                float val = myS[row * BKV + col];
                if (row_overlaps_win) {
                    int rel = kt - q_row;
                    if (rel >= -win && rel <= win) {
                        val += sQRK[q_local * 9 + (rel + win)];
                    }
                }
                sv[e] = val;
            } else {
                sv[e] = -1e30f;
            }
        }
        float lmax = max(max(sv[0], sv[1]), max(sv[2], sv[3]));
        lmax = max(lmax, simd_shuffle_xor(lmax, 1));
        lmax = max(lmax, simd_shuffle_xor(lmax, 2));

        float m_new = max(m_val, lmax);
        bool did_rescale = (kv > 0 && m_new > m_val);
        float alpha = did_rescale ? fast::exp2(max(m_val - m_new, -115.0f)) : 1.0f;

        float pv[4];
        float psum = 0.0f;
        _Pragma("unroll")
        for (int e = 0; e < 4; ++e) {
            int kt = kv + cg * 4 + e;
            float p_e = (kt < p.T) ? fast::exp2(max(sv[e] - m_new, -115.0f)) : 0.0f;
            pv[e] = p_e;
            psum += p_e;
        }
        psum += simd_shuffle_xor(psum, 1);
        psum += simd_shuffle_xor(psum, 2);
        l_val = fma(l_val, alpha, psum);
        m_val = m_new;
        if (did_rescale) {
            rp0 *= alpha;
            rp1 *= alpha;
            rp2 *= alpha;
        }

        // Write P[8][16] into myS and the rescale of O as an 8x8 diagonal matrix into myDiag. SIMD groups differ in
        // whether they rescale, so only the products depend on it, not the barrier.
        _Pragma("unroll")
        for (int e = 0; e < 4; ++e) {
            myS[row * BKV + cg * 4 + e] = pv[e];
        }
        myDiag[row * 8 + cg] = cg == row ? alpha : 0.0f;
        myDiag[row * 8 + cg + 4] = cg + 4 == row ? alpha : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_any(did_rescale)) {
            simdgroup_float8x8 d_mat;
            simdgroup_load(d_mat, myDiag, 8);
            _Pragma("unroll")
            for (int c = 0; c < 12; ++c) {
                simdgroup_multiply(o_reg[c], d_mat, o_reg[c]);
            }
        }

        // Capture relative-window P weights (only when this KV tile overlaps window!)
        if (row_overlaps_win) {
            int w0 = cg;
            if (w0 < n_win) {
                int j0 = q_row + w0 - win;
                if (j0 >= kv && j0 < kv + BKV && j0 < p.T) rp0 = myS[row * BKV + (j0 - kv)];
            }
            int w1 = cg + 4;
            if (w1 < n_win) {
                int j1 = q_row + w1 - win;
                if (j1 >= kv && j1 < kv + BKV && j1 < p.T) rp1 = myS[row * BKV + (j1 - kv)];
            }
            int w2 = cg + 8;
            if (w2 < n_win) {
                int j2 = q_row + w2 - win;
                if (j2 >= kv && j2 < kv + BKV && j2 < p.T) rp2 = myS[row * BKV + (j2 - kv)];
            }
        }

        // O += P * V (24 hardware FP32 tensor MMAs!)
        simdgroup_float8x8 p0, p1;
        simdgroup_load(p0, myS, BKV);
        simdgroup_load(p1, myS + 8, BKV);
        if (kv == 0) {
            _Pragma("unroll")
            for (int c = 0; c < 12; ++c) {
                simdgroup_float8x8 v0, v1;
                simdgroup_load(v0, sV + c * 8, HD);
                simdgroup_load(v1, sV + 8 * HD + c * 8, HD);
                simdgroup_multiply(o_reg[c], p0, v0);
                simdgroup_multiply_accumulate(o_reg[c], p1, v1, o_reg[c]);
            }
        } else {
            _Pragma("unroll")
            for (int c = 0; c < 12; ++c) {
                simdgroup_float8x8 v0, v1;
                simdgroup_load(v0, sV + c * 8, HD);
                simdgroup_load(v1, sV + 8 * HD + c * 8, HD);
                simdgroup_multiply_accumulate(o_reg[c], p0, v0, o_reg[c]);
                simdgroup_multiply_accumulate(o_reg[c], p1, v1, o_reg[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: store o_reg into sKV, store rp into sQRK, add rel_v contribution ONCE & normalize!
    _Pragma("unroll")
    for (int c = 0; c < 12; ++c) {
        simdgroup_store(o_reg[c], myQ + c * 8, HD);
    }
    if (cg < n_win) sQRK[q_local * 9 + cg] = rp0;
    if (cg + 4 < n_win) sQRK[q_local * 9 + cg + 4] = rp1;
    if (cg + 8 < n_win) sQRK[q_local * 9 + cg + 8] = rp2;
    if (cg == 0) myS[row] = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int r = 0; r < 8; ++r) {
        int qr = q0 + int(sg) * 8 + r;
        if (qr >= p.T) break;
        float inv_l = myS[r];
        threadgroup const float* rpw = sQRK + (int(sg) * 8 + r) * 9;
        device float* oi = out_f32 + (size_t)qr * D + h_off;
        _Pragma("unroll")
        for (int k = 0; k < 3; ++k) {
            int d = k * 32 + int(lane);
            float ov = myQ[r * HD + d];
            for (int w = 0; w < n_win; ++w) {
                ov = fma(rpw[w], rel_v[w * HD + d], ov);
            }
            oi[d] = ov * inv_l;
        }
    }
}

// =========================================================================
// 2B. Fallback 1-SIMDGROUP Relative-Position Self-Attention (for T < 16 or hd != 96)
//     Pre-scaled inv_sqrt_d * LOG2E + fast::exp2 + conditional rescale!
//     Grid: (n_heads, T, 1), TG: (32, 1, 1)
// =========================================================================
kernel void pp_rel_attn_f32(
    device const float* qkv [[buffer(0)]],
    device const float* rel_k [[buffer(1)]],
    device const float* rel_v [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant RelAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int h = int(tgid.x);
    int i = int(tgid.y);
    if (h >= p.n_heads || i >= p.T) return;

    int D = p.D;
    int hd = p.head_dim;
    int h_off = h * hd;
    int stride = 3 * D;
    float scale_log2e = p.inv_sqrt_d * PP_LOG2E;

    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device const float* qi_ptr = qkv + (size_t)i * stride + h_off;
    _Pragma("unroll")
    for (int r = 0; r < 4; ++r) {
        int d = r * 32 + int(lane);
        if (d < hd) qv[r] = qi_ptr[d] * scale_log2e;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;

    for (int j = 0; j < p.T; ++j) {
        int rel = j - i;
        bool in_win = (rel >= -p.window_size && rel <= p.window_size);
        int rel_off = (rel + p.window_size) * hd;
        device const float* kj_ptr = qkv + (size_t)j * stride + D + h_off;
        device const float* vj_ptr = qkv + (size_t)j * stride + 2 * D + h_off;

        float prod = 0.0f;
        _Pragma("unroll")
        for (int r = 0; r < 4; ++r) {
            int d = r * 32 + int(lane);
            if (d < hd) {
                float kv = kj_ptr[d];
                if (in_win) kv += rel_k[rel_off + d];
                prod = fma(qv[r], kv, prod);
            }
        }
        float score = simd_sum(prod);

        if (score > m_val) {
            float alpha = (j == 0) ? 0.0f : fast::exp2(max(m_val - score, -115.0f));
            l_val = fma(l_val, alpha, 1.0f);
            m_val = score;
            _Pragma("unroll")
            for (int r = 0; r < 4; ++r) {
                int d = r * 32 + int(lane);
                if (d < hd) {
                    float vv = vj_ptr[d];
                    if (in_win) vv += rel_v[rel_off + d];
                    acc[r] = fma(acc[r], alpha, vv);
                }
            }
        } else {
            float beta = fast::exp2(max(score - m_val, -115.0f));
            l_val += beta;
            _Pragma("unroll")
            for (int r = 0; r < 4; ++r) {
                int d = r * 32 + int(lane);
                if (d < hd) {
                    float vv = vj_ptr[d];
                    if (in_win) vv += rel_v[rel_off + d];
                    acc[r] = fma(beta, vv, acc[r]);
                }
            }
        }
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    device float* oi_ptr = out_f32 + (size_t)i * D + h_off;
    _Pragma("unroll")
    for (int r = 0; r < 4; ++r) {
        int d = r * 32 + int(lane);
        if (d < hd) oi_ptr[d] = acc[r] * inv_l;
    }
}

// =========================================================================
// 3. Fused Residual Add + LayerNorm -> FP32 + FP16 (in-register float4 when D%4==0 & D<=4*tpg!)
// =========================================================================
struct AddLnParams {
    int T, D;
    float eps;
};

kernel void pp_add_layernorm_f32_f16(
    device float* x [[buffer(0)]],        // in/out [T, D] fp32
    device const float* y [[buffer(1)]],  // [T, D] fp32 to add
    device const float* w [[buffer(2)]],  // [D]
    device const float* b [[buffer(3)]],  // [D]
    device half* out_f16 [[buffer(4)]],   // [T, D] fp16
    constant AddLnParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.T) return;
    device float* xr = x + (size_t)row * p.D;
    device const float* yr = y + (size_t)row * p.D;
    device half* hr = out_f16 + (size_t)row * p.D;

    threadgroup float s_sum[32], s_sum2[32];
    threadgroup float s_mean_inv[2]; // separate array -> zero WAR race!
    uint sg = tid >> 5;
    uint nsg = tpg >> 5;

    if ((p.D & 3) == 0 && (p.D >> 2) <= int(tpg)) {
        // Fast single-pass in-register float4 path (Piper D=192 -> 48 float4s in 64t = 2 SGs!)
        int D4 = p.D >> 2;
        device float4* xr4 = (device float4*)xr;
        device const float4* yr4 = (device const float4*)yr;
        device const float4* w4 = (device const float4*)w;
        device const float4* b4 = (device const float4*)b;
        device half4* hr4 = (device half4*)hr;

        float4 v = (int(tid) < D4) ? (xr4[tid] + yr4[tid]) : float4(0.0f);
        float sum = simd_sum(v.x + v.y + v.z + v.w);
        float sum2 = simd_sum(dot(v, v));
        if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float ts = 0.0f, ts2 = 0.0f;
            for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
            float mean = ts / float(p.D);
            float var = max(ts2 / float(p.D) - mean * mean, 0.0f);
            s_mean_inv[0] = mean;
            s_mean_inv[1] = rsqrt(var + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (int(tid) < D4) {
            float4 outv = fma((v - s_mean_inv[0]) * s_mean_inv[1], w4[tid], b4[tid]);
            xr4[tid] = outv;
            hr4[tid] = half4(outv);
        }
        return;
    }

    float sum = 0.0f, sum2 = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = xr[i] + yr[i];
        xr[i] = v;
        sum += v;
        sum2 = fma(v, v, sum2);
    }
    sum = simd_sum(sum);
    sum2 = simd_sum(sum2);
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / float(p.D);
        float var = max(ts2 / float(p.D) - mean * mean, 0.0f);
        s_mean_inv[0] = mean;
        s_mean_inv[1] = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = s_mean_inv[0], inv = s_mean_inv[1];
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = (xr[i] - mean) * inv * w[i] + b[i];
        xr[i] = v;
        hr[i] = half(v);
    }
}

// Vectorized float4 FP32 Conv1d (for pure-FP32 enc_p FFN, optional fused ReLU on output!)
struct FfnConvParams {
    int T, C_in, C_out, K_sz, pad, apply_relu;
};

// Pure IEEE FP32 simdgroup_float8x8 Conv1d (K=3, pad=1) + fused bias + optional ReLU!
// Eliminates ALL compute-encoder breaks and 3-pass MPSMatrixMultiplication round-trips in enc_p FFN!
// Stages receptive-field sA[(BM+2) x 32] ONCE per BK=32 chunk across all 3 taps (< 12.6 KB SRAM -> 2 TGs/core!).
template <int BM, int BN, int BK, int SG_M, int SG_N>
kernel void pp_conv1d_k3_sg_f32(
    device const float* X [[buffer(0)]],    // [T, C_in] (C_in % 4 == 0)
    device const float* W [[buffer(1)]],    // [3, C_out, C_in]
    device const float* bias [[buffer(2)]], // [C_out]
    device float* out [[buffer(3)]],        // [T, C_out]
    constant FfnConvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    constexpr int TPG = SG_M * SG_N * 32;
    constexpr int TM = (BM / SG_M) / 8;
    constexpr int TN = (BN / SG_N) / 8;
    constexpr int STRIDE = BK;
    constexpr int A_F4 = (BM + 2) * (BK / 4);
    constexpr int B_F4 = BN * (BK / 4);

    alignas(16) threadgroup float sA[(BM + 2) * STRIDE];
    alignas(16) threadgroup float sB[BN * STRIDE];

    int t0 = int(tgid.y) * BM;
    int o0 = int(tgid.x) * BN;
    if (t0 >= p.T || o0 >= p.C_out) return;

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
    bool full_t = (t0 >= 1 && t0 + BM + 1 <= p.T);
    bool full_o = (o0 + BN <= p.C_out);

    for (int c0 = 0; c0 < p.C_in; c0 += BK) {
        bool full_k = (c0 + BK <= p.C_in);
        if (full_t && full_k) {
            device const float* Xb = X + (size_t)(t0 - 1) * p.C_in + c0;
            for (int idx = int(tid); idx < A_F4; idx += TPG) {
                int r = idx >> 3;
                int c4 = (idx & 7) << 2;
                *(threadgroup float4*)(sA + r * STRIDE + c4) =
                    *(device const float4*)(Xb + (size_t)r * p.C_in + c4);
            }
        } else {
            for (int idx = int(tid); idx < A_F4; idx += TPG) {
                int r = idx >> 3;
                int c4 = (idx & 7) << 2;
                int gt = t0 - 1 + r;
                *(threadgroup float4*)(sA + r * STRIDE + c4) =
                    (gt >= 0 && gt < p.T && (full_k || c0 + c4 < p.C_in))
                        ? *(device const float4*)(X + (size_t)gt * p.C_in + c0 + c4)
                        : float4(0.0f);
            }
        }

        _Pragma("unroll")
        for (int ki = 0; ki < 3; ++ki) {
            device const float* Wk = W + (size_t)ki * w_tap_stride + c0;
            for (int idx = int(tid); idx < B_F4; idx += TPG) {
                int r = idx >> 3;
                int c4 = (idx & 7) << 2;
                int go = o0 + r;
                *(threadgroup float4*)(sB + r * STRIDE + c4) =
                    ((full_o || go < p.C_out) && (full_k || c0 + c4 < p.C_in))
                        ? *(device const float4*)(Wk + (size_t)go * p.C_in + c4)
                        : float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            _Pragma("unroll")
            for (int kk = 0; kk < BK; kk += 8) {
                simdgroup_float8x8 bm_v[TN];
                _Pragma("unroll")
                for (int in = 0; in < TN; ++in)
                    simdgroup_load(bm_v[in], sB + ((sg_n * TN + in) * 8) * STRIDE + kk, STRIDE, 0, true);
                _Pragma("unroll")
                for (int im = 0; im < TM; ++im) {
                    simdgroup_float8x8 am_v;
                    simdgroup_load(am_v, sA + (ki + (sg_m * TM + im) * 8) * STRIDE + kk, STRIDE);
                    _Pragma("unroll")
                    for (int in = 0; in < TN; ++in)
                        simdgroup_multiply_accumulate(acc[im][in], am_v, bm_v[in], acc[im][in]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Coalesced epilogue reusing sB (fused bias + optional ReLU!)
    constexpr int SG_W = TN * 8;
    threadgroup float* myOut = sB + sgid * (8 * SG_W);
    if (TN == 4) {
        int go = o0 + sg_n * 32 + int(lane);
        bool go_ok = (go < p.C_out);
        float bv = go_ok ? bias[go] : 0.0f;
        for (int im = 0; im < TM; ++im) {
            int rm = t0 + (sg_m * TM + im) * 8;
            _Pragma("unroll")
            for (int in = 0; in < 4; ++in) simdgroup_store(acc[im][in], myOut + in * 8, 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int r_max = go_ok ? min(8, p.T - rm) : 0;
            for (int r = 0; r < r_max; ++r) {
                float y = myOut[r * 32 + lane] + bv;
                if (p.apply_relu) y = max(y, 0.0f);
                out[(size_t)(rm + r) * p.C_out + go] = y;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        int c16 = int(lane & 15);
        int r_sub = int(lane >> 4);
        int go = o0 + sg_n * 16 + c16;
        bool go_ok = (go < p.C_out);
        float bv = go_ok ? bias[go] : 0.0f;
        for (int im = 0; im < TM; ++im) {
            int rm = t0 + (sg_m * TM + im) * 8;
            _Pragma("unroll")
            for (int in = 0; in < TN; ++in) simdgroup_store(acc[im][in], myOut + in * 8, SG_W);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int r0 = 0; go_ok && r0 < 8; r0 += 2) {
                int r = r0 + r_sub;
                int gt = rm + r;
                if (gt < p.T) {
                    float y = myOut[r * SG_W + c16] + bv;
                    if (p.apply_relu) y = max(y, 0.0f);
                    out[(size_t)gt * p.C_out + go] = y;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("pp_conv1d_k3_sg_f32_32x64")]] kernel void pp_conv1d_k3_sg_f32<32, 64, 32, 2, 2>(device const float*, device const float*, device const float*, device float*, constant FfnConvParams&, uint2, uint, uint);
template [[host_name("pp_conv1d_k3_sg_f32_32x32")]] kernel void pp_conv1d_k3_sg_f32<32, 32, 32, 2, 2>(device const float*, device const float*, device const float*, device float*, constant FfnConvParams&, uint2, uint, uint);
template [[host_name("pp_conv1d_k3_sg_f32_16x32")]] kernel void pp_conv1d_k3_sg_f32<16, 32, 32, 1, 2>(device const float*, device const float*, device const float*, device float*, constant FfnConvParams&, uint2, uint, uint);

kernel void pp_conv1d_vec4_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],    // [K_sz, C_out, C_in]
    device const float* bias [[buffer(2)]], // [C_out]
    device float* out [[buffer(3)]],        // [T, C_out]
    constant FfnConvParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int co = int(gid.x), t = int(gid.y);
    if (co >= p.C_out || t >= p.T) return;
    float acc = bias[co];
    int C4 = p.C_in >> 2;
    size_t w_tap_stride = (size_t)p.C_out * p.C_in;
    for (int ki = 0; ki < p.K_sz; ++ki) {
        int ti = t - p.pad + ki;
        if (ti < 0 || ti >= p.T) continue;
        device const float4* x4 = (device const float4*)(X + (size_t)ti * p.C_in);
        device const float4* w4 = (device const float4*)(W + (size_t)ki * w_tap_stride + (size_t)co * p.C_in);
        for (int c4 = 0; c4 < C4; ++c4) acc += dot(x4[c4], w4[c4]);
    }
    if (p.apply_relu) acc = max(acc, 0.0f);
    out[(size_t)t * p.C_out + co] = acc;
}

kernel void pp_add_bias_relu_f32(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant int3& p [[buffer(2)]], // (T, D, apply_relu)
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), t = int(gid.y);
    if (c >= p.y || t >= p.x) return;
    size_t idx = (size_t)t * p.y + c;
    float v = x[idx] + bias[c];
    if (p.z != 0) v = max(v, 0.0f);
    x[idx] = v;
}

kernel void pp_add_bias_relu_vec4_f32(
    device float4* x4 [[buffer(0)]],
    device const float4* bias4 [[buffer(1)]],
    constant int3& p [[buffer(2)]], // (T, D, apply_relu)
    uint2 gid [[thread_position_in_grid]])
{
    int D4 = p.y >> 2;
    int c4 = int(gid.x), t = int(gid.y);
    if (c4 >= D4 || t >= p.x) return;
    size_t idx = (size_t)t * D4 + c4;
    float4 v = x4[idx] + bias4[c4];
    if (p.z != 0) v = max(v, float4(0.0f));
    x4[idx] = v;
}

kernel void pp_relu_f32_to_f16(
    device const float* x [[buffer(0)]],
    device half* y [[buffer(1)]],
    constant int& N [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) < N) y[gid] = half(max(x[gid], 0.0f));
}

kernel void pp_add_bias_f32(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant int2& dims [[buffer(2)]], // (T, D)
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), t = int(gid.y);
    if (c < dims.y && t < dims.x) x[(size_t)t * dims.y + c] += bias[c];
}

// =========================================================================
// 4. Stochastic Duration Predictor (DDSConv + ConvFlow + Inverse RQS Spline)
//    + Pure-FP32 simdgroup_float8x8 Linear GEMM (replaces naive pp_linear_f32!)
// =========================================================================
struct DdsDwParams {
    int T, D, dilation;
    float eps;
};

// Fused Depthwise Conv1d (k=3, dilated, pad=dilation) + LayerNorm + exact GELU -> FP32
// Grid: (T, 1, 1), TG: (256, 1, 1)
kernel void pp_dds_dwconv_ln_gelu_to_f16(
    device const float* x [[buffer(0)]],   // [T, D]
    device const float* dw_w [[buffer(1)]],// [D, 3]
    device const float* dw_b [[buffer(2)]],// [D]
    device const float* ln_w [[buffer(3)]],// [D]
    device const float* ln_b [[buffer(4)]],// [D]
    device float* out_f32 [[buffer(5)]],   // [T, D] pure FP32!
    constant DdsDwParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int t = int(row);
    if (t >= p.T) return;

    int D = p.D;
    int t_prev = t - p.dilation;
    int t_next = t + p.dilation;

    threadgroup float s_val[256]; // supports D <= 256
    float sum = 0.0f, sum2 = 0.0f;
    for (int c = int(tid); c < D; c += int(tpg)) {
        float acc = dw_b[c] + x[(size_t)t * D + c] * dw_w[c * 3 + 1];
        if (t_prev >= 0)   acc = fma(x[(size_t)t_prev * D + c], dw_w[c * 3 + 0], acc);
        if (t_next < p.T)  acc = fma(x[(size_t)t_next * D + c], dw_w[c * 3 + 2], acc);
        s_val[c] = acc;
        sum += acc;
        sum2 = fma(acc, acc, sum2);
    }

    threadgroup float s_sum[32], s_sum2[32];
    sum = simd_sum(sum);
    sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nsg = tpg >> 5;
    threadgroup float s_mean_inv[2];
    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / float(D);
        float var = max(ts2 / float(D) - mean * mean, 0.0f);
        s_mean_inv[0] = mean;
        s_mean_inv[1] = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = s_mean_inv[0], inv = s_mean_inv[1];
    for (int c = int(tid); c < D; c += int(tpg)) {
        float n = (s_val[c] - mean) * inv * ln_w[c] + ln_b[c];
        out_f32[(size_t)t * D + c] = tf_gelu_exact(n);
    }
}

// Fused LayerNorm + exact GELU + residual add into x[T, D] fp32 (and optionally fp16)
kernel void pp_dds_ln_gelu_res_f32(
    device float* x [[buffer(0)]],        // in/out [T, D] fp32
    device const float* y [[buffer(1)]],  // [T, D] fp32 (conv1x1 output, bias already added)
    device const float* ln_w [[buffer(2)]],
    device const float* ln_b [[buffer(3)]],
    device half* out_f16 [[buffer(4)]],   // [T, D] fp16 (for next proj if needed)
    constant AddLnParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.T) return;
    device float* xr = x + (size_t)row * p.D;
    device const float* yr = y + (size_t)row * p.D;
    device half* hr = out_f16 + (size_t)row * p.D;

    float sum = 0.0f, sum2 = 0.0f;
    for (int c = int(tid); c < p.D; c += int(tpg)) {
        float v = yr[c];
        sum += v;
        sum2 = fma(v, v, sum2);
    }
    threadgroup float s_sum[32], s_sum2[32];
    sum = simd_sum(sum);
    sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nsg = tpg >> 5;
    threadgroup float s_mean_inv[2];
    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / float(p.D);
        float var = max(ts2 / float(p.D) - mean * mean, 0.0f);
        s_mean_inv[0] = mean;
        s_mean_inv[1] = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = s_mean_inv[0], inv = s_mean_inv[1];
    for (int c = int(tid); c < p.D; c += int(tpg)) {
        float n = (yr[c] - mean) * inv * ln_w[c] + ln_b[c];
        float v = xr[c] + tf_gelu_exact(n);
        xr[c] = v;
        hr[c] = half(v);
    }
}

// ConvFlow.pre(z0) + g_dp -> h[T, D] (float4 vectorized when D % 4 == 0)
kernel void pp_dp_flow_pre_f32(
    device const float* z [[buffer(0)]],      // [2, T] (channel 0 = z0)
    device const float* pre_w [[buffer(1)]],  // [D]
    device const float* pre_b [[buffer(2)]],  // [D]
    device const float* g_dp [[buffer(3)]],   // [T, D]
    device float* h_out [[buffer(4)]],        // [T, D]
    constant int2& dims [[buffer(5)]],        // (T, D)
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), t = int(gid.y);
    if (c >= dims.y || t >= dims.x) return;
    h_out[(size_t)t * dims.y + c] = fma(z[t], pre_w[c], pre_b[c]) + g_dp[(size_t)t * dims.y + c];
}

// Pure IEEE FP32 simdgroup_float8x8 Linear GEMM [T, D] x [O, D]^T + bias -> [T, O]
// Zero encoder switch, 100% pure FP32 for exact enc_p & dp spline boundaries!
// 12.3 KB SRAM (< 16 KB -> 2 TGs/core!), 128-bit float4 coalesced loads, 128B coalesced stores!
struct MatVec1x1Params {
    int T, D, O;
};

template <int BM, int BN, int BK, int SG_M, int SG_N>
kernel void pp_linear_sg_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]], // [O, D] (D % 4 == 0)
    device const float* b [[buffer(2)]], // [O]
    device float* out [[buffer(3)]],     // [T, O]
    constant MatVec1x1Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    constexpr int TPG = SG_M * SG_N * 32;
    constexpr int TM = (BM / SG_M) / 8;
    constexpr int TN = (BN / SG_N) / 8;
    constexpr int STRIDE = BK;
    constexpr int A_F4 = BM * (BK / 4);
    constexpr int B_F4 = BN * (BK / 4);

    alignas(16) threadgroup float sA[BM * STRIDE];
    alignas(16) threadgroup float sB[BN * STRIDE];

    int t0 = int(tgid.y) * BM;
    int o0 = int(tgid.x) * BN;
    if (t0 >= p.T || o0 >= p.O) return;

    int sg_m = int(sgid) / SG_N;
    int sg_n = int(sgid) % SG_N;
    uint lane = tid & 31;

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll")
    for (int im = 0; im < TM; ++im)
        _Pragma("unroll")
        for (int in = 0; in < TN; ++in)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool full_t = (t0 + BM <= p.T);
    bool full_o = (o0 + BN <= p.O);

    for (int k0 = 0; k0 < p.D; k0 += BK) {
        bool full_k = (k0 + BK <= p.D);
        for (int idx = int(tid); idx < A_F4; idx += TPG) {
            int r = idx >> 3;
            int c4 = (idx & 7) << 2;
            int gt = t0 + r;
            *(threadgroup float4*)(sA + r * STRIDE + c4) =
                ((full_t || gt < p.T) && (full_k || k0 + c4 < p.D))
                    ? *(device const float4*)(X + (size_t)gt * p.D + k0 + c4)
                    : float4(0.0f);
        }
        for (int idx = int(tid); idx < B_F4; idx += TPG) {
            int r = idx >> 3;
            int c4 = (idx & 7) << 2;
            int go = o0 + r;
            *(threadgroup float4*)(sB + r * STRIDE + c4) =
                ((full_o || go < p.O) && (full_k || k0 + c4 < p.D))
                    ? *(device const float4*)(W + (size_t)go * p.D + k0 + c4)
                    : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 bm_v[TN];
            _Pragma("unroll")
            for (int in = 0; in < TN; ++in)
                simdgroup_load(bm_v[in], sB + ((sg_n * TN + in) * 8) * STRIDE + kk, STRIDE, 0, true);
            _Pragma("unroll")
            for (int im = 0; im < TM; ++im) {
                simdgroup_float8x8 am_v;
                simdgroup_load(am_v, sA + ((sg_m * TM + im) * 8) * STRIDE + kk, STRIDE);
                _Pragma("unroll")
                for (int in = 0; in < TN; ++in)
                    simdgroup_multiply_accumulate(acc[im][in], am_v, bm_v[in], acc[im][in]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Coalesced epilogue reusing sB
    constexpr int SG_W = TN * 8;
    threadgroup float* myOut = sB + sgid * (8 * SG_W);
    if (TN == 4) {
        int go = o0 + sg_n * 32 + int(lane);
        bool go_ok = (go < p.O);
        float bv = go_ok ? b[go] : 0.0f;
        for (int im = 0; im < TM; ++im) {
            int rm = t0 + (sg_m * TM + im) * 8;
            _Pragma("unroll")
            for (int in = 0; in < 4; ++in) simdgroup_store(acc[im][in], myOut + in * 8, 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int r_max = go_ok ? min(8, p.T - rm) : 0;
            for (int r = 0; r < r_max; ++r) {
                out[(size_t)(rm + r) * p.O + go] = myOut[r * 32 + lane] + bv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        int c16 = int(lane & 15);
        int r_sub = int(lane >> 4);
        int go = o0 + sg_n * 16 + c16;
        bool go_ok = (go < p.O);
        float bv = go_ok ? b[go] : 0.0f;
        for (int im = 0; im < TM; ++im) {
            int rm = t0 + (sg_m * TM + im) * 8;
            _Pragma("unroll")
            for (int in = 0; in < TN; ++in) simdgroup_store(acc[im][in], myOut + in * 8, SG_W);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int r0 = 0; go_ok && r0 < 8; r0 += 2) {
                int r = r0 + r_sub;
                int gt = rm + r;
                if (gt < p.T) out[(size_t)gt * p.O + go] = myOut[r * SG_W + c16] + bv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("pp_linear_sg_f32_32x64")]] kernel void pp_linear_sg_f32<32, 64, 32, 2, 2>(device const float*, device const float*, device const float*, device float*, constant MatVec1x1Params&, uint2, uint, uint);
template [[host_name("pp_linear_sg_f32_32x32")]] kernel void pp_linear_sg_f32<32, 32, 32, 2, 2>(device const float*, device const float*, device const float*, device float*, constant MatVec1x1Params&, uint2, uint, uint);

// Vectorized exact FP32 Linear fallback (for tiny T < 8 or non-multiple-of-4 D)
kernel void pp_linear_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]], // [O, D]
    device const float* b [[buffer(2)]], // [O]
    device float* out [[buffer(3)]],     // [T, O]
    constant MatVec1x1Params& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int o = int(gid.x), t = int(gid.y);
    if (o >= p.O || t >= p.T) return;
    device const float* xr = X + (size_t)t * p.D;
    device const float* wr = W + (size_t)o * p.D;
    float acc = b[o];
    if ((p.D & 3) == 0) {
        int D4 = p.D >> 2;
        device const float4* x4 = (device const float4*)xr;
        device const float4* w4 = (device const float4*)wr;
        for (int k = 0; k < D4; ++k) acc += dot(x4[k], w4[k]);
    } else {
        for (int k = 0; k < p.D; ++k) acc = fma(xr[k], wr[k], acc);
    }
    out[(size_t)t * p.O + o] = acc;
}

// Inverse Unconstrained Rational Quadratic Spline + Flip (swaps z[0] and z[1])
// z is [2, T]: reads z0=z[0,t], z1=z[1,t], transforms z1 -> y1, writes z_out[0,t]=y1, z_out[1,t]=z0!
struct SplineParams {
    int T, K;
    float tail_bound, inv_sqrt_D;
};

kernel void pp_dp_spline_inv_flip_f32(
    device const float* z_in [[buffer(0)]],   // [2, T]
    device const float* h_proj [[buffer(1)]], // [T, 3*K - 1]
    device float* z_out [[buffer(2)]],        // [2, T]
    constant SplineParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    int t = int(gid);
    if (t >= p.T) return;

    float z0 = z_in[t];
    float y = z_in[p.T + t];
    float tb = p.tail_bound;

    float y_out = y;
    if (y >= -tb && y <= tb) {
        int K = p.K; // 10
        int stride = 3 * K - 1;
        device const float* hp = h_proj + (size_t)t * stride;

        constexpr float min_w = 1e-3f;
        constexpr float min_h = 1e-3f;
        constexpr float min_d = 1e-3f;
        const float left = -tb, right = tb, bottom = -tb, top = tb;

        float w[16], cw[17];
        float h[16], ch[17];
        float d[17];

        float max_w = -INFINITY, max_h = -INFINITY;
        for (int k = 0; k < K; ++k) {
            w[k] = hp[k] * p.inv_sqrt_D;
            h[k] = hp[K + k] * p.inv_sqrt_D;
            max_w = max(max_w, w[k]);
            max_h = max(max_h, h[k]);
        }
        float sum_w = 0.0f, sum_h = 0.0f;
        for (int k = 0; k < K; ++k) {
            w[k] = pp_fast_exp(clamp(w[k] - max_w, -80.0f, 0.0f));
            h[k] = pp_fast_exp(clamp(h[k] - max_h, -80.0f, 0.0f));
            sum_w += w[k];
            sum_h += h[k];
        }
        cw[0] = left;
        ch[0] = bottom;
        float acc_w = 0.0f, acc_h = 0.0f;
        float inv_sw = 1.0f / sum_w, inv_sh = 1.0f / sum_h;
        float span_w = 1.0f - min_w * float(K);
        float span_h = 1.0f - min_h * float(K);
        for (int k = 0; k < K; ++k) {
            float wk = fma(span_w, w[k] * inv_sw, min_w);
            float hk = fma(span_h, h[k] * inv_sh, min_h);
            acc_w += wk;
            acc_h += hk;
            cw[k + 1] = left + acc_w * (right - left);
            ch[k + 1] = bottom + acc_h * (top - bottom);
        }
        cw[K] = right;
        ch[K] = top;
        for (int k = 0; k < K; ++k) {
            w[k] = cw[k + 1] - cw[k];
            h[k] = ch[k + 1] - ch[k];
        }

        // Boundary derivatives = 1.0
        d[0] = 1.0f;
        d[K] = 1.0f;
        for (int k = 0; k < K - 1; ++k) {
            float u = hp[2 * K + k];
            float sp = (u > 20.0f) ? u : log(1.0f + pp_fast_exp(clamp(u, -80.0f, 20.0f)));
            d[k + 1] = min_d + sp;
        }

        int bin = 0;
        for (int k = 0; k < K; ++k) {
            if (ch[k] <= y) bin = k;
        }
        float in_cw = cw[bin], in_w = w[bin];
        float in_ch = ch[bin], in_h = h[bin];
        float in_d = d[bin], in_dp1 = d[bin + 1];
        float delta = in_h / in_w;
        float dy = y - in_ch;
        float dd = in_d + in_dp1 - 2.0f * delta;

        float a = dy * dd + in_h * (delta - in_d);
        float b = in_h * in_d - dy * dd;
        float c = -delta * dy;
        float disc = max(b * b - 4.0f * a * c, 0.0f);
        float root = (2.0f * c) / (-b - sqrt(disc));
        y_out = root * in_w + in_cw;
    }

    // Flip: swap channels (0, 1) -> (y_out, z0)
    z_out[t] = y_out;
    z_out[p.T + t] = z0;
}

// ElementwiseAffine (flows.0) + ceil(exp2(logw * LOG2E) * length_scale) -> int32 durations[T]
struct DurOutParams {
    int T;
    float length_scale;
};

kernel void pp_dp_affine_dur(
    device const float* z_in [[buffer(0)]],      // [2, T]
    device const float* aff_m [[buffer(1)]],     // [2]
    device const float* aff_scale [[buffer(2)]], // [2]
    device int* out_dur [[buffer(3)]],           // [T]
    constant DurOutParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    int t = int(gid);
    if (t >= p.T) return;
    float logw = (z_in[t] - aff_m[0]) * aff_scale[0];
    float w = ceil(pp_fast_exp(clamp(logw, -20.0f, 10.0f)) * p.length_scale);
    out_dur[t] = max(0, int(w));
}

// =========================================================================
// 5. Alignment Expansion + Normalizing Flow (ResidualCouplingBlock, float4 vectorized!)
// =========================================================================
struct ExpandParams {
    int T_mel, D;
    float noise_scale;
};

kernel void pp_expand_z_p(
    device const float* stats [[buffer(0)]],  // [T_ph, 2*D] (m_p=[0..D), logs_p=[D..2D))
    device const int* aln_idx [[buffer(1)]],  // [T_mel]
    device const float* eps_z [[buffer(2)]],  // [T_mel, D] N(0,1)
    device float* z_p [[buffer(3)]],          // [T_mel, D]
    constant ExpandParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), t = int(gid.y);
    if (c >= p.D || t >= p.T_mel) return;
    int ph = aln_idx[t];
    device const float* st = stats + (size_t)ph * (2 * p.D);
    float m = st[c];
    float logs = st[p.D + c];
    size_t idx = (size_t)t * p.D + c;
    float z = m;
    if (p.noise_scale != 0.0f) {
        z += eps_z[idx] * pp_fast_exp(clamp(logs, -20.0f, 20.0f)) * p.noise_scale;
    }
    z_p[idx] = z;
}

kernel void pp_expand_z_p_vec4(
    device const float4* stats4 [[buffer(0)]],
    device const int* aln_idx [[buffer(1)]],
    device const float4* eps_z4 [[buffer(2)]],
    device float4* z_p4 [[buffer(3)]],
    constant ExpandParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int D4 = p.D >> 2;
    int c4 = int(gid.x), t = int(gid.y);
    if (c4 >= D4 || t >= p.T_mel) return;
    int ph = aln_idx[t];
    device const float4* st = stats4 + (size_t)ph * (2 * D4);
    float4 z = st[c4];
    size_t idx = (size_t)t * D4 + c4;
    if (p.noise_scale != 0.0f) {
        float4 logs = clamp(st[D4 + c4], float4(-20.0f), float4(20.0f));
        z = fma(eps_z4[idx], fast::exp2(logs * PP_LOG2E) * p.noise_scale, z);
    }
    z_p4[idx] = z;
}

// Reverse channels x[t, c] -> x[t, D-1-c], split into x0_f16[T, D/2] & x0_f32[T, D/2] & x1_f32[T, D/2]
kernel void pp_flow_flip_split(
    device const float* x [[buffer(0)]],    // [T, D]
    device half* x0_f16 [[buffer(1)]],      // [T, D/2]
    device float* x0_f32 [[buffer(2)]],     // [T, D/2]
    device float* x1_f32 [[buffer(3)]],     // [T, D/2]
    constant int2& dims [[buffer(4)]],      // (T, D)
    uint2 gid [[thread_position_in_grid]])
{
    int half_d = dims.y >> 1;
    int c = int(gid.x), t = int(gid.y);
    if (c >= half_d || t >= dims.x) return;
    device const float* xr = x + (size_t)t * dims.y;
    float v0 = xr[dims.y - 1 - c];
    float v1 = xr[dims.y - 1 - (half_d + c)];
    size_t oi = (size_t)t * half_d + c;
    x0_f16[oi] = half(v0);
    x0_f32[oi] = v0;
    x1_f32[oi] = v1;
}

// WaveNet gated activation: tanh(acts[0..D)) * sigmoid(acts[D..2D)) -> FP16 [T, D] (float4 vectorized!)
kernel void pp_flow_wn_gate(
    device const float* acts [[buffer(0)]],     // [T, 2*D]
    device const float* cond_row [[buffer(1)]], // optional [2*D] speaker cond (or dummy)
    device half* g_f16 [[buffer(2)]],           // [T, D]
    constant int3& p [[buffer(3)]],             // (T, D, has_cond)
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), t = int(gid.y);
    if (c >= p.y || t >= p.x) return;
    device const float* ar = acts + (size_t)t * (2 * p.y);
    float a = ar[c];
    float b = ar[p.y + c];
    if (p.z != 0) {
        a += cond_row[c];
        b += cond_row[p.y + c];
    }
    g_f16[(size_t)t * p.y + c] = half(tf_tanh(a) * pp_fast_sigmoid(b));
}

kernel void pp_flow_wn_gate_vec4(
    device const float4* acts4 [[buffer(0)]],
    device const float4* cond_row4 [[buffer(1)]],
    device half4* g_f16_4 [[buffer(2)]],
    constant int3& p [[buffer(3)]], // (T, D, has_cond)
    uint2 gid [[thread_position_in_grid]])
{
    int D4 = p.y >> 2;
    int c4 = int(gid.x), t = int(gid.y);
    if (c4 >= D4 || t >= p.x) return;
    device const float4* ar = acts4 + (size_t)t * (2 * D4);
    float4 a = ar[c4];
    float4 b = ar[D4 + c4];
    if (p.z != 0) {
        a += cond_row4[c4];
        b += cond_row4[D4 + c4];
    }
    float4 ta = tanh(clamp(a, float4(-15.0f), float4(15.0f)));
    float4 sb = 1.0f / (1.0f + fast::exp2(clamp(-b, float4(-80.0f), float4(80.0f)) * PP_LOG2E));
    g_f16_4[(size_t)t * D4 + c4] = half4(ta * sb);
}

// WaveNet res_skip update (float4 vectorized!)
kernel void pp_flow_wn_res_skip(
    device float* h_f32 [[buffer(0)]],
    device half* h_f16 [[buffer(1)]],
    device float* skip_f32 [[buffer(2)]],
    device half* skip_f16 [[buffer(3)]],
    device const float* rs [[buffer(4)]],
    constant int3& p [[buffer(5)]], // (T, D, is_last)
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), t = int(gid.y);
    if (c >= p.y || t >= p.x) return;
    size_t idx = (size_t)t * p.y + c;
    if (p.z == 0) {
        device const float* rsr = rs + (size_t)t * (2 * p.y);
        float hn = h_f32[idx] + rsr[c];
        h_f32[idx] = hn;
        h_f16[idx] = half(hn);
        skip_f32[idx] += rsr[p.y + c];
    } else {
        float sk = skip_f32[idx] + rs[idx];
        skip_f32[idx] = sk;
        skip_f16[idx] = half(sk);
    }
}

kernel void pp_flow_wn_res_skip_vec4(
    device float4* h_f32_4 [[buffer(0)]],
    device half4* h_f16_4 [[buffer(1)]],
    device float4* skip_f32_4 [[buffer(2)]],
    device half4* skip_f16_4 [[buffer(3)]],
    device const float4* rs4 [[buffer(4)]],
    constant int3& p [[buffer(5)]], // (T, D, is_last)
    uint2 gid [[thread_position_in_grid]])
{
    int D4 = p.y >> 2;
    int c4 = int(gid.x), t = int(gid.y);
    if (c4 >= D4 || t >= p.x) return;
    size_t idx = (size_t)t * D4 + c4;
    if (p.z == 0) {
        device const float4* rsr = rs4 + (size_t)t * (2 * D4);
        float4 hn = h_f32_4[idx] + rsr[c4];
        h_f32_4[idx] = hn;
        h_f16_4[idx] = half4(hn);
        skip_f32_4[idx] += rsr[D4 + c4];
    } else {
        float4 sk = skip_f32_4[idx] + rs4[idx];
        skip_f32_4[idx] = sk;
        skip_f16_4[idx] = half4(sk);
    }
}

// Final coupling merge: out[t, 0..D/2) = x0, out[t, D/2..D) = x1 - m (float4 vectorized!)
kernel void pp_flow_merge(
    device const float* x0 [[buffer(0)]],
    device const float* x1 [[buffer(1)]],
    device const float* m [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    device half* out_f16 [[buffer(4)]],
    constant int2& dims [[buffer(5)]], // (T, D)
    uint2 gid [[thread_position_in_grid]])
{
    int half_d = dims.y >> 1;
    int c = int(gid.x), t = int(gid.y);
    if (c >= half_d || t >= dims.x) return;
    size_t si = (size_t)t * half_d + c;
    size_t di0 = (size_t)t * dims.y + c;
    size_t di1 = di0 + half_d;
    float v0 = x0[si];
    float v1 = x1[si] - m[si];
    out_f32[di0] = v0;
    out_f32[di1] = v1;
    out_f16[di0] = half(v0);
    out_f16[di1] = half(v1);
}

kernel void pp_flow_merge_vec4(
    device const float4* x0_4 [[buffer(0)]],
    device const float4* x1_4 [[buffer(1)]],
    device const float4* m4 [[buffer(2)]],
    device float4* out_f32_4 [[buffer(3)]],
    device half4* out_f16_4 [[buffer(4)]],
    constant int2& dims [[buffer(5)]], // (T, D)
    uint2 gid [[thread_position_in_grid]])
{
    int hd4 = dims.y >> 3;
    int D4  = dims.y >> 2;
    int c4 = int(gid.x), t = int(gid.y);
    if (c4 >= hd4 || t >= dims.x) return;
    size_t si = (size_t)t * hd4 + c4;
    size_t di0 = (size_t)t * D4 + c4;
    size_t di1 = di0 + hd4;
    float4 v0 = x0_4[si];
    float4 v1 = x1_4[si] - m4[si];
    out_f32_4[di0] = v0;
    out_f32_4[di1] = v1;
    out_f16_4[di0] = half4(v0);
    out_f16_4[di1] = half4(v1);
}

// =========================================================================
// 6. HiFi-GAN Vocoder Utility & Fused Post-Conv Kernels (float4 vectorized!)
// =========================================================================
kernel void pp_zero_f32(
    device float* dst [[buffer(0)]],
    constant int& N [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    int i4 = int(gid) * 4;
    if (i4 + 4 <= N) *(device float4*)(dst + i4) = float4(0.0f);
    else for (int i = i4; i < N; ++i) dst[i] = 0.0f;
}

kernel void pp_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant int& N [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int i4 = int(gid) * 4;
    if (i4 + 4 <= N) *(device float4*)(dst + i4) = *(device const float4*)(src + i4);
    else for (int i = i4; i < N; ++i) dst[i] = src[i];
}

kernel void pp_add_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant int& N [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int i4 = int(gid) * 4;
    if (i4 + 4 <= N) *(device float4*)(dst + i4) += *(device const float4*)(src + i4);
    else for (int i = i4; i < N; ++i) dst[i] += src[i];
}

// Vectorized scale + LeakyReLU(slope) -> FP16 (float4 -> half4!)
struct ScaleLreluParams {
    int N;
    float inv_k, slope;
};

kernel void pp_scale_lrelu_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst_f16 [[buffer(1)]],
    constant ScaleLreluParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int i4 = int(gid) * 4;
    if (i4 + 4 <= p.N) {
        float4 v = (*(device const float4*)(src + i4)) * p.inv_k;
        v = select(v * p.slope, v, v >= float4(0.0f));
        *(device half4*)(dst_f16 + i4) = half4(v);
    } else {
        for (int i = i4; i < p.N; ++i) {
            float v = src[i] * p.inv_k;
            dst_f16[i] = half((v >= 0.0f) ? v : (v * p.slope));
        }
    }
}

// Fused final stage: Scale(1/n_k) + LeakyReLU(post_slope=0.01) + Conv1d(C_last -> 1, k=7, pad=3) + tf_tanh!
// Pins weights W[K, C4] in threadgroup SRAM (only 896 B for K=7, C=32!) and stages X tile in SRAM
// so each X[t] is read ONCE instead of K=7 times from DRAM!
struct ConvPostParams {
    int T, C, K, pad;
    float inv_k, post_slope;
};

kernel void pp_conv_post_tanh_f32(
    device const float* src [[buffer(0)]],   // [T, C] (unscaled MRF sum!)
    device const float* W [[buffer(1)]],     // [K, C]
    device const float* bias [[buffer(2)]],  // [1]
    device float* audio_out [[buffer(3)]],   // [T]
    constant ConvPostParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    // Fast SRAM-tiled path for standard Piper C == 32, K <= 11, tpg == 128:
    // sW[11 * 8] = 1,408 B; sX[(128 + 10) * 8] = 17,664 B? Use tpg = 64 -> sX[(64+10)*8] = 9,472 B (< 16 KB!)
    if (p.C == 32 && p.K <= 11 && tpg == 64) {
        constexpr int C4 = 8;
        threadgroup float4 sW[11 * C4];
        threadgroup float4 sX[74 * C4]; // 64 + 10 = 74 rows x 8 float4 = 9,472 B

        int t0 = int(tgid) * 64;
        int n_w4 = p.K * C4;
        for (int i = int(tid); i < n_w4; i += 64) {
            sW[i] = ((device const float4*)W)[i];
        }
        int span = 64 + (p.K - 1);
        int t_base = t0 - p.pad;
        int n_x4 = span * C4;
        float inv_k = p.inv_k;
        float slope = p.post_slope;
        device const float4* src4 = (device const float4*)src;
        for (int idx = int(tid); idx < n_x4; idx += 64) {
            int r = idx >> 3;
            int c4 = idx & 7;
            int gt = t_base + r;
            float4 v = (gt >= 0 && gt < p.T) ? (src4[(size_t)gt * C4 + c4] * inv_k) : float4(0.0f);
            sX[idx] = select(v * slope, v, v >= float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int t = t0 + int(tid);
        if (t >= p.T) return;
        float acc = bias[0];
        for (int ki = 0; ki < p.K; ++ki) {
            threadgroup const float4* xp = sX + (int(tid) + ki) * C4;
            threadgroup const float4* wp = sW + ki * C4;
            _Pragma("unroll")
            for (int c4 = 0; c4 < C4; ++c4) {
                acc += dot(xp[c4], wp[c4]);
            }
        }
        audio_out[t] = tf_tanh(acc);
        return;
    }

    int t = int(tgid) * int(tpg) + int(tid);
    if (t >= p.T) return;

    float acc = bias[0];
    int C = p.C;
    int t_base = t - p.pad;
    float inv_k = p.inv_k;
    float slope = p.post_slope;

    if ((C & 3) == 0) {
        int C4 = C >> 2;
        for (int ki = 0; ki < p.K; ++ki) {
            int ti = t_base + ki;
            if (ti < 0 || ti >= p.T) continue;
            device const float4* xp = (device const float4*)(src + (size_t)ti * C);
            device const float4* wp = (device const float4*)(W + (size_t)ki * C);
            for (int c4 = 0; c4 < C4; ++c4) {
                float4 v = xp[c4] * inv_k;
                v = select(v * slope, v, v >= float4(0.0f));
                acc += dot(v, wp[c4]);
            }
        }
    } else {
        for (int ki = 0; ki < p.K; ++ki) {
            int ti = t_base + ki;
            if (ti < 0 || ti >= p.T) continue;
            device const float* xp = src + (size_t)ti * C;
            device const float* wp = W + (size_t)ki * C;
            for (int c = 0; c < C; ++c) {
                float v = xp[c] * inv_k;
                v = (v >= 0.0f) ? v : (v * slope);
                acc = fma(v, wp[c], acc);
            }
        }
    }
    audio_out[t] = tf_tanh(acc);
}
