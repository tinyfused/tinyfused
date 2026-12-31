// SPDX-License-Identifier: MIT
// tinyfused Bare-Metal Extended Audio Kernels (tf_audio_ext.metal)
// Covers Package 13: ECAPA-TDNN (SE-Res2Net + ASP), AST (Spectrogram ViT), MusicGen (4-codebook KV-cached).

#include <metal_stdlib>
using namespace metal;

struct AudConv1dParams { int B, T, C_in, C_out, K, pad, dil, act, has_bias; };
struct AudAspParams    { int B, T, C; };
struct AudSliceParams  { int M, C_src, off_src, C_dst, off_dst, C_sub, add_to_dst; };
struct AudAstPrepParams{ int B, N_p, D, has_bias; };
struct AudAstPoolParams{ int B, S, D; };
struct AudMgEmbParams  { int B, K, V, D, step, has_pos; };
struct AudQkvParams    { int B, S, H, Dh, max_S, step_off, has_bias; };
struct AudMhaParams    { int B, Sq, Sk, max_Sk, step_off, H, Dh, is_causal; float scale; };
struct AudArgmaxParams { int B, K, V, V_pad, step, max_steps; };
struct AudBiasLnParams { int M, D, write_f32, write_f16; float eps; };
struct AudBiasGeluParams { int M, N, stride, do_gelu; };
struct AudAstInParams { int B, H, W, in_is_f16, transpose_tf; };

kernel void aud_conv1d_f32(
    device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device const float* b [[buffer(2)]],
    device float* out [[buffer(3)]], constant AudConv1dParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]])
{
    int co = int(gid.x), bt = int(gid.y);
    if (co >= p.C_out || bt >= p.B * p.T) return;
    int bn = bt / p.T, t = bt - bn * p.T;
    float acc = p.has_bias ? b[co] : 0.0f;
    device const float* wr = w + size_t(co) * p.C_in * p.K;
    for (int k = 0; k < p.K; ++k) {
        int ti = t - p.pad + k * p.dil;
        if (ti < 0 || ti >= p.T) continue;
        device const float* xr = x + (size_t(bn) * p.T + ti) * p.C_in;
        for (int ci = 0; ci < p.C_in; ++ci) acc = fma(xr[ci], wr[size_t(ci) * p.K + k], acc);
    }
    out[size_t(bt) * p.C_out + co] = cnn_act(acc, p.act);
}

kernel void aud_asp_pool_f32(
    device const float* h [[buffer(0)]], device const float* alpha [[buffer(1)]],
    device float* out [[buffer(2)]], constant AudAspParams& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), bn = int(gid.y);
    if (c >= p.C || bn >= p.B) return;
    device const float* hb = h + size_t(bn) * p.T * p.C + c;
    device const float* ab = alpha + size_t(bn) * p.T * p.C + c;
    float amax = -INFINITY;
    for (int t = 0; t < p.T; ++t) amax = max(amax, ab[size_t(t) * p.C]);
    float wsum = 0.0f;
    for (int t = 0; t < p.T; ++t) wsum += exp(ab[size_t(t) * p.C] - amax);
    float inv_w = 1.0f / max(wsum, 1e-20f);
    float mean = 0.0f, sq = 0.0f;
    for (int t = 0; t < p.T; ++t) {
        float w = exp(ab[size_t(t) * p.C] - amax) * inv_w;
        float v = hb[size_t(t) * p.C];
        mean = fma(w, v, mean); sq = fma(w, v * v, sq);
    }
    float std_v = sqrt(max(sq - mean * mean, 1e-12f));
    out[size_t(bn) * (2 * p.C) + c] = mean;
    out[size_t(bn) * (2 * p.C) + p.C + c] = std_v;
}

kernel void aud_copy_slice_f32(
    device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
    constant AudSliceParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), m = int(gid.y);
    if (c >= p.C_sub || m >= p.M) return;
    float v = src[size_t(m) * p.C_src + p.off_src + c];
    size_t di = size_t(m) * p.C_dst + p.off_dst + c;
    dst[di] = p.add_to_dst ? (dst[di] + v) : v;
}

kernel void aud_ast_prep_f32(
    device const float* patches [[buffer(0)]], device const float* patch_b [[buffer(1)]],
    device const float* cls_tok [[buffer(2)]], device const float* dst_tok [[buffer(3)]],
    device const float* pos_emb [[buffer(4)]], device float* out_f32 [[buffer(5)]],
    device half* out_f16 [[buffer(6)]], constant AudAstPrepParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    int S = p.N_p + 2, d = int(gid.x), bs = int(gid.y);
    if (d >= p.D || bs >= p.B * S) return;
    int bn = bs / S, s = bs - bn * S;
    float v;
    if (s == 0) v = cls_tok[d];
    else if (s == 1) v = dst_tok[d];
    else v = patches[(size_t(bn) * p.N_p + (s - 2)) * p.D + d] + (p.has_bias ? patch_b[d] : 0.0f);
    float o = v + pos_emb[size_t(s) * p.D + d];
    out_f32[size_t(bs) * p.D + d] = o;
    out_f16[size_t(bs) * p.D + d] = half(o);
}

kernel void aud_ast_pool_f32_to_f16(
    device const float* x [[buffer(0)]], device half* out [[buffer(1)]],
    constant AudAstPoolParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), bn = int(gid.y);
    if (d >= p.D || bn >= p.B) return;
    device const float* b0 = x + size_t(bn) * p.S * p.D;
    out[size_t(bn) * p.D + d] = half(0.5f * (b0[d] + b0[p.D + d]));
}

kernel void aud_ast_pool_f32(
    device const float* x [[buffer(0)]], device float* out_f32 [[buffer(1)]],
    device half* out_f16 [[buffer(2)]],
    constant AudAstPoolParams& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), bn = int(gid.y);
    if (d >= p.D || bn >= p.B) return;
    device const float* b0 = x + size_t(bn) * p.S * p.D;
    float v = 0.5f * (b0[d] + b0[p.D + d]);
    size_t idx = size_t(bn) * p.D + d;
    out_f32[idx] = v;
    out_f16[idx] = half(v);
}

kernel void aud_ast_in_f32(
    device const void* src [[buffer(0)]], device float* dst [[buffer(1)]],
    constant AudAstInParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int w = int(gid.x), bh = int(gid.y);
    if (w >= p.W || bh >= p.B * p.H) return;
    int b = bh / p.H, h = bh - b * p.H;
    size_t si = p.transpose_tf
        ? ((size_t(b) * p.W + w) * p.H + h)
        : ((size_t(b) * p.H + h) * p.W + w);
    float v = p.in_is_f16 ? float(((device const half*)src)[si])
                          : ((device const float*)src)[si];
    dst[size_t(bh) * p.W + w] = v;
}

kernel void aud_mg_embed_step_f32(
    device const int* codes [[buffer(0)]], device const half* tbl [[buffer(1)]],
    device const float* pos_emb [[buffer(2)]], device float* out [[buffer(3)]],
    constant AudMgEmbParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), b = int(gid.y);
    if (d >= p.D || b >= p.B) return;
    float sum = p.has_pos ? pos_emb[size_t(p.step) * p.D + d] : 0.0f;
    for (int k = 0; k < p.K; ++k) {
        int id = clamp(codes[b * p.K + k], 0, p.V - 1);
        sum += float(tbl[(size_t(k) * p.V + id) * p.D + d]);
    }
    out[size_t(b) * p.D + d] = sum;
}

kernel void aud_split_qkv_cache_f16(
    device const half* qkv [[buffer(0)]], device const float* bias [[buffer(1)]],
    device half* Q [[buffer(2)]], device half* k_cache [[buffer(3)]], device half* v_cache [[buffer(4)]],
    constant AudQkvParams& p [[buffer(5)]], uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), bs = int(gid.y), D = p.H * p.Dh;
    if (d >= D || bs >= p.B * p.S) return;
    int b = bs / p.S, s = bs - b * p.S, pos = p.step_off + s;
    size_t sb = size_t(bs) * (3 * D);
    Q[size_t(bs) * D + d] = half(float(qkv[sb + d]) + (p.has_bias ? bias[d] : 0.0f));
    size_t kd = (size_t(b) * p.max_S + pos) * D + d;
    k_cache[kd] = half(float(qkv[sb + D + d]) + (p.has_bias ? bias[D + d] : 0.0f));
    v_cache[kd] = half(float(qkv[sb + 2 * D + d]) + (p.has_bias ? bias[2 * D + d] : 0.0f));
}

kernel void aud_mha_f16(
    device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]], device const half* V [[buffer(2)]],
    device half* Out [[buffer(3)]], constant AudMhaParams& p [[buffer(4)]],
    uint3 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    int qi = int(bid.x), h = int(bid.y), b = int(bid.z);
    if (qi >= p.Sq || h >= p.H || b >= p.B) return;
    int D = p.H * p.Dh;
    device const half* qr = Q + (size_t(b) * p.Sq + qi) * D + h * p.Dh;
    device const half* kb = K + size_t(b) * p.max_Sk * D + h * p.Dh;
    device const half* vb = V + size_t(b) * p.max_Sk * D + h * p.Dh;
    threadgroup float s_q[256], s_acc[256];
    for (int d = int(tid); d < p.Dh; d += 32) { s_q[d] = float(qr[d]) * p.scale; s_acc[d] = 0.0f; }
    int k_end = p.is_causal ? min(p.Sk, p.step_off + qi + 1) : p.Sk;
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k = 0; k < k_end; ++k) {
        device const half* kr = kb + size_t(k) * D;
        float dp = 0.0f;
        for (int d = int(tid); d < p.Dh; d += 32) dp = fma(s_q[d], float(kr[d]), dp);
        float sc = simd_sum(dp);
        float m_new = max(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(max(m_i - m_new, -80.0f));
        float w = exp(max(sc - m_new, -80.0f));
        l_i = l_i * alpha + w; m_i = m_new;
        device const half* vr = vb + size_t(k) * D;
        for (int d = int(tid); d < p.Dh; d += 32) s_acc[d] = fma(w, float(vr[d]), s_acc[d] * alpha);
    }
    float inv = 1.0f / max(l_i, 1e-20f);
    device half* dst = Out + (size_t(b) * p.Sq + qi) * D + h * p.Dh;
    for (int d = int(tid); d < p.Dh; d += 32) dst[d] = half(s_acc[d] * inv);
}

kernel void aud_mg_argmax_f32(
    device const float* logits [[buffer(0)]], device int* cur_codes [[buffer(1)]], device int* hist [[buffer(2)]],
    constant AudArgmaxParams& p [[buffer(3)]],
    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]])
{
    int bk = int(bid);
    if (bk >= p.B * p.K) return;
    int b = bk / p.K, k = bk - b * p.K;
    device const float* row = logits + (size_t(b) * p.K + k) * p.V_pad;
    float bv = -INFINITY; int bi = 0;
    for (int i = int(tid); i < p.V; i += int(tpg)) if (row[i] > bv) { bv = row[i]; bi = i; }
    threadgroup float sv[256]; threadgroup int si[256];
    sv[tid] = bv; si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float m = sv[0]; int mi = si[0];
        for (uint j = 1; j < tpg; ++j) if (sv[j] > m || (sv[j] == m && si[j] < mi)) { m = sv[j]; mi = si[j]; }
        cur_codes[bk] = mi;
        hist[(size_t(b) * p.max_steps + p.step) * p.K + k] = mi;
    }
}

// Fused residual bias add (in-place on FP32 res, vectorized float4 + register-cached) + LayerNorm -> FP16/FP32.
kernel void aud_res_bias_ln_f32_to_f16(
    device float* res [[buffer(0)]],
    device const float* pre_bias [[buffer(1)]],
    device const float* ln_w [[buffer(2)]],
    device const float* ln_b [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    device half* out_f16 [[buffer(5)]],
    constant AudBiasLnParams& p [[buffer(6)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(bid);
    if (row >= p.M) return;
    int D4 = p.D >> 2;
    size_t base4 = (size_t(row) * p.D) >> 2;
    device float4* r4 = (device float4*)res + base4;
    device const float4* pb4 = (device const float4*)pre_bias;
    device const float4* w4 = (device const float4*)ln_w;
    device const float4* b4 = (device const float4*)ln_b;
    device float4* o32 = (device float4*)out_f32 + base4;
    device half4* o16 = (device half4*)out_f16 + base4;

    float4 loc[4];
    float s1 = 0.0f, s2 = 0.0f;
    int cnt = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = r4[i] + pb4[i];
        r4[i] = v;
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        s1 += v.x + v.y + v.z + v.w;
        s2 += dot(v, v);
    }
    threadgroup float sm1[8], sm2[8], s_mean, s_inv;
    s1 = simd_sum(s1); s2 = simd_sum(s2);
    uint wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
        float mean = ts1 / float(p.D);
        s_mean = mean; s_inv = rsqrt(max(ts2 / float(p.D) - mean * mean, 0.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean, inv = s_inv;
    int idx = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = (idx < 4) ? loc[idx] : r4[i];
        idx++;
        float4 o = (v - mean) * inv * w4[i] + b4[i];
        if (p.write_f32) o32[i] = o;
        if (p.write_f16) o16[i] = half4(o);
    }
}

// In-place vectorized half4 bias add (+ optional exact erf-GELU) on FP16 [M, N] with row stride `stride`.
kernel void aud_bias_gelu_f16_inplace(
    device half* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant AudBiasGeluParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int m = int(gid.y);
    if (m >= p.M) return;
    if ((p.N & 3) == 0 && (p.stride & 3) == 0) {
        int c4 = int(gid.x);
        int N4 = p.N >> 2;
        if (c4 >= N4) return;
        device half4* xr = (device half4*)(x + size_t(m) * p.stride);
        device const packed_float4* b4 = (device const packed_float4*)bias;
        float4 v = float4(xr[c4]) + float4(b4[c4]);
        xr[c4] = p.do_gelu ? half4(cnn_act(v.x, 3), cnn_act(v.y, 3), cnn_act(v.z, 3), cnn_act(v.w, 3)) : half4(v);
    } else {
        int c = int(gid.x);
        if (c >= p.N) return;
        size_t idx = size_t(m) * p.stride + c;
        float v = float(x[idx]) + bias[c];
        x[idx] = half(p.do_gelu ? cnn_act(v, 3) : v);
    }
}
