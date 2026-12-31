// SPDX-License-Identifier: MIT
// Bare-Metal Extended ASR Kernels (tf_asr_ext.metal) — appended to tf_metal_causal_core.metal.

struct AsrConv1dParams { int B, T_in, T_out, C_in, C_out, K, stride, pad, groups, has_bias, act_type; };
struct AsrGluParams    { int M, D, has_bias; };
struct AsrStackParams  { int B, T_in, T_out, D_in, k; };
struct AsrResAddParams { int M, D; float scale; int has_bias; };
struct AsrPosParams    { int B, T, D, max_pos; };
struct AsrCtcParams    { int B, T, V; };
struct AsrSliceParams  { int M, N, N_pad, has_bias; };
struct AsrMelInParams  { int B, C, T, in_is_f16; };
struct AsrDecEmbParams { int B, S, D, V, max_pos, step_offset; float emb_scale; };
struct AsrCrossKvParams{ int B, S, H, Dh, max_S, has_bias; };
struct AsrBiasF16Params{ int M, D; };
struct AsrAttnParams   { int B, S_q, S_k, H, Dh, kv_max, step_offset, is_causal, q_stride, has_mask; float scale; };
struct AsrGemvParams   { int N, K, out_f32, accum, has_bias, act_type; };
struct AsrArgmaxPartParams { int B, V, V_stride, n_parts, use_begin; };
struct AsrStepUpdParams{ int B, step, prompt_len, total_steps, eos_id, pad_id; };
struct AsrMeanPoolParams { int B, T, D; };
struct AsrSliceOutParams { int M, N, N_pad, has_bias, out_f16; };

kernel void asr_conv1d_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AsrConv1dParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int co = int(gid.x), bt = int(gid.y);
    if (co >= p.C_out || bt >= p.B * p.T_out) return;
    int bn = bt / p.T_out, t = bt - bn * p.T_out;
    int cin_g = p.C_in / p.groups;
    int g = co / (p.C_out / p.groups);
    int c0 = g * cin_g;
    float acc = p.has_bias ? b[co] : 0.0f;
    device const float* wr = w + size_t(co) * cin_g * p.K;
    for (int k = 0; k < p.K; ++k) {
        int ti = t * p.stride - p.pad + k;
        if (ti < 0 || ti >= p.T_in) continue;
        device const float* xr = x + (size_t(bn) * p.T_in + ti) * p.C_in + c0;
        int ci = 0;
        for (; ci + 4 <= cin_g; ci += 4) {
            float4 xv = float4(xr[ci], xr[ci + 1], xr[ci + 2], xr[ci + 3]);
            float4 wv = float4(
                wr[size_t(ci) * p.K + k],
                wr[size_t(ci + 1) * p.K + k],
                wr[size_t(ci + 2) * p.K + k],
                wr[size_t(ci + 3) * p.K + k]);
            acc += dot(xv, wv);
        }
        for (; ci < cin_g; ++ci) acc = fma(xr[ci], wr[size_t(ci) * p.K + k], acc);
    }
    if (p.act_type == 0) acc = acc * clm_sigmoid(acc);
    else if (p.act_type == 1) acc = clm_gelu(acc);
    else if (p.act_type == 3) acc = max(acc, 0.0f);
    out[size_t(bt) * p.C_out + co] = acc;
}

kernel void asr_glu_f16_to_f32(
    device const half* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant AsrGluParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= p.D || m >= p.M) return;
    size_t base = size_t(m) * (2 * p.D);
    float a = float(x[base + d]) + (p.has_bias ? bias[d] : 0.0f);
    float g = float(x[base + p.D + d]) + (p.has_bias ? bias[p.D + d] : 0.0f);
    out[size_t(m) * p.D + d] = a * clm_sigmoid(g);
}

kernel void asr_scaled_res_f32(
    device float* res [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    constant AsrResAddParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= p.D || m >= p.M) return;
    size_t idx = size_t(m) * p.D + d;
    res[idx] += p.scale * (delta[idx] + (p.has_bias ? bias[d] : 0.0f));
}

kernel void asr_stack_frames_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant AsrStackParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int out_d = int(gid.x), bt = int(gid.y);
    int D_out = p.k * p.D_in;
    if (out_d >= D_out || bt >= p.B * p.T_out) return;
    int bn = bt / p.T_out, t = bt - bn * p.T_out;
    int j = out_d / p.D_in, d = out_d - j * p.D_in;
    int ti = t * p.k + j;
    float v = (ti < p.T_in) ? src[(size_t(bn) * p.T_in + ti) * p.D_in + d] : 0.0f;
    dst[size_t(bt) * D_out + out_d] = half(v);
}

kernel void asr_add_pos_f32(
    device float* x [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    constant AsrPosParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), bt = int(gid.y);
    if (d >= p.D || bt >= p.B * p.T) return;
    int tp = min(bt % p.T, p.max_pos - 1);
    x[size_t(bt) * p.D + d] += pos[size_t(tp) * p.D + d];
}

kernel void asr_ctc_argmax_f32(
    device const float* logits [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    constant AsrCtcParams& p [[buffer(2)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int bt = int(bid);
    if (bt >= p.B * p.T) return;
    device const float* row = logits + size_t(bt) * p.V;
    float bv = -INFINITY; int bi = 0;
    for (int i = int(tid); i < p.V; i += int(tpg)) if (row[i] > bv) { bv = row[i]; bi = i; }
    threadgroup float sv[256]; threadgroup int si[256];
    sv[tid] = bv; si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid]))) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_ids[bt] = si[0];
}

kernel void asr_f32_to_f16(device const float* s [[buffer(0)]], device half* d [[buffer(1)]], constant int& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (int(gid) < n) d[gid] = half(s[gid]);
}

kernel void asr_slice_bias_f32(
    device const float* src [[buffer(0)]], device const float* bias [[buffer(1)]], device float* dst [[buffer(2)]],
    constant AsrSliceParams& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]])
{
    int n = int(gid.x), m = int(gid.y);
    if (n >= p.N || m >= p.M) return;
    dst[size_t(m) * p.N + n] = src[size_t(m) * p.N_pad + n] + (p.has_bias ? bias[n] : 0.0f);
}

kernel void asr_f16_to_f32(
    device const half* s [[buffer(0)]], device float* d [[buffer(1)]],
    constant int& n [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if (int(gid) < n) d[gid] = float(s[gid]);
}

kernel void asr_mel_ncl_to_ntc(
    device const void* src [[buffer(0)]], device float* dst [[buffer(1)]],
    constant AsrMelInParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), bt = int(gid.y);
    if (c >= p.C || bt >= p.B * p.T) return;
    int b = bt / p.T, t = bt - b * p.T;
    size_t si = (size_t(b) * p.C + c) * p.T + t;
    float v = p.in_is_f16 ? float(((device const half*)src)[si]) : ((device const float*)src)[si];
    dst[size_t(bt) * p.C + c] = v;
}

kernel void asr_whisper_dec_embed(
    device const int* ids [[buffer(0)]],
    device const half* tok_emb [[buffer(1)]],
    device const float* pos_emb [[buffer(2)]],
    device float* out_res [[buffer(3)]],
    constant AsrDecEmbParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), bs = int(gid.y);
    if (d >= p.D || bs >= p.B * p.S) return;
    int s = bs % p.S;
    int tok = clamp(ids[bs], 0, p.V - 1);
    int pos = clamp(p.step_offset + s, 0, p.max_pos - 1);
    out_res[size_t(bs) * p.D + d] =
        float(tok_emb[size_t(tok) * p.D + d]) * p.emb_scale + pos_emb[size_t(pos) * p.D + d];
}

kernel void asr_whisper_cross_kv_scatter(
    device const half* kv [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* k_cache [[buffer(2)]],
    device half* v_cache [[buffer(3)]],
    constant AsrCrossKvParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), bs = int(gid.y);
    int D = p.H * p.Dh;
    if (d >= D || bs >= p.B * p.S) return;
    int b = bs / p.S, s = bs - b * p.S;
    int h = d / p.Dh, hd = d - h * p.Dh;
    size_t src_b = size_t(bs) * (2 * D);
    size_t dst_i = ((size_t(b) * p.H + h) * p.max_S + s) * p.Dh + hd;
    float kv0 = float(kv[src_b + d]) + (p.has_bias ? bias[d] : 0.0f);
    float vv0 = float(kv[src_b + D + d]) + (p.has_bias ? bias[D + d] : 0.0f);
    k_cache[dst_i] = half(kv0);
    v_cache[dst_i] = half(vv0);
}

kernel void asr_add_bias_f16(
    device half* x [[buffer(0)]], device const float* bias [[buffer(1)]],
    constant AsrBiasF16Params& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= p.D || m >= p.M) return;
    size_t idx = size_t(m) * p.D + d;
    x[idx] = half(float(x[idx]) + bias[d]);
}

kernel void asr_whisper_attn_f16(
    device const half* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device const int* mask [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant AsrAttnParams& p [[buffer(5)]],
    uint3 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int qi = int(bid.x), h = int(bid.y), b = int(bid.z);
    if (qi >= p.S_q || h >= p.H || b >= p.B) return;
    int D = p.H * p.Dh, ho = h * p.Dh;
    size_t q_off = (size_t(b) * p.S_q + qi) * p.q_stride + ho;
    size_t kv_base = (size_t(b) * p.H + h) * p.kv_max * p.Dh;
    device const int* m_row = p.has_mask ? (mask + size_t(b) * p.S_k) : nullptr;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
    int n_el = (p.Dh + 31) >> 5;
    for (int e = 0; e < n_el; ++e) {
        int d = int(tid) + (e << 5);
        if (d < p.Dh) q_reg[e] = float(Q[q_off + d]) * p.scale;
    }
    int k_end = p.is_causal ? min(p.S_k, p.step_offset + qi + 1) : p.S_k;
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k = 0; k < k_end; ++k) {
        if (p.has_mask && m_row[k] == 0) continue;
        size_t ko = kv_base + size_t(k) * p.Dh;
        float dp = 0.0f;
        for (int e = 0; e < n_el; ++e) {
            int d = int(tid) + (e << 5);
            if (d < p.Dh) dp = fma(q_reg[e], float(K_cache[ko + d]), dp);
        }
        float sc = simd_sum(dp);
        float m_new = max(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(max(m_i - m_new, -80.0f));
        float w = exp(max(sc - m_new, -80.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        for (int e = 0; e < n_el; ++e) {
            int d = int(tid) + (e << 5);
            if (d < p.Dh) acc[e] = fma(w, float(V_cache[ko + d]), acc[e] * alpha);
        }
    }
    float inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    size_t o_off = (size_t(b) * p.S_q + qi) * D + ho;
    for (int e = 0; e < n_el; ++e) {
        int d = int(tid) + (e << 5);
        if (d < p.Dh) Out[o_off + d] = half(acc[e] * inv);
    }
}

struct asr_half8_t { half4 a; half4 b; };

kernel void asr_gemv_m1_nt_f16(
    device const half* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device void* out [[buffer(3)]],
    constant AsrGemvParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int n0 = (int(tgid) * 2 + int(sgid)) * 2;
    if (n0 >= p.N) return;
    int n1 = n0 + 1;
    bool has1 = (n1 < p.N);
    int K = p.K, k8_end = K >> 3, k4_tail = (K >> 2) & 1;
    device const asr_half8_t* x8 = (device const asr_half8_t*)X;
    device const asr_half8_t* w0 = (device const asr_half8_t*)(W + size_t(n0) * size_t(K));
    device const asr_half8_t* w1 = has1 ? (device const asr_half8_t*)(W + size_t(n1) * size_t(K)) : w0;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = int(lane); k < k8_end; k += 32) {
        asr_half8_t xv = x8[k];
        float4 xa = float4(xv.a), xb = float4(xv.b);
        asr_half8_t w0v = w0[k];
        a0 += dot(xa, float4(w0v.a)) + dot(xb, float4(w0v.b));
        if (has1) {
            asr_half8_t w1v = w1[k];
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
        float y0 = a0 + (p.has_bias ? bias[n0] : 0.0f);
        if (p.act_type == 1) y0 = clm_gelu(y0);
        if (p.out_f32) {
            device float* op = (device float*)out;
            op[n0] = p.accum ? (op[n0] + y0) : y0;
        } else {
            ((device half*)out)[n0] = half(clamp(y0, -65504.0f, 65504.0f));
        }
        if (has1) {
            float y1 = a1 + (p.has_bias ? bias[n1] : 0.0f);
            if (p.act_type == 1) y1 = clm_gelu(y1);
            if (p.out_f32) {
                device float* op = (device float*)out;
                op[n1] = p.accum ? (op[n1] + y1) : y1;
            } else {
                ((device half*)out)[n1] = half(clamp(y1, -65504.0f, 65504.0f));
            }
        }
    }
}

kernel void asr_argmax_part_f32(
    device const float* logits [[buffer(0)]],
    device const uint8_t* sup_mask [[buffer(1)]],
    device const uint8_t* bsup_mask [[buffer(2)]],
    device float* part_val [[buffer(3)]],
    device int* part_idx [[buffer(4)]],
    constant AsrArgmaxPartParams& p [[buffer(5)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int part = int(bid.x), b = int(bid.y);
    if (part >= p.n_parts || b >= p.B) return;
    int chunk = (p.V + p.n_parts - 1) / p.n_parts;
    int v0 = part * chunk, v1 = min(v0 + chunk, p.V);
    device const float* row = logits + size_t(b) * p.V_stride;
    float bv = -INFINITY; int bi = 0;
    for (int i = v0 + int(tid); i < v1; i += 128) {
        if (sup_mask[i] != 0 || (p.use_begin && bsup_mask[i] != 0)) continue;
        float v = row[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    threadgroup float sv[128]; threadgroup int si[128];
    sv[tid] = bv; si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64; s > 0; s >>= 1) {
        if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid]))) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        part_val[size_t(b) * p.n_parts + part] = sv[0];
        part_idx[size_t(b) * p.n_parts + part] = si[0];
    }
}

kernel void asr_argmax_final_f32(
    device const float* part_val [[buffer(0)]],
    device const int* part_idx [[buffer(1)]],
    device int* out_id [[buffer(2)]],
    constant AsrArgmaxPartParams& p [[buffer(3)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int b = int(bid);
    if (b >= p.B) return;
    float bv = (int(tid) < p.n_parts) ? part_val[size_t(b) * p.n_parts + tid] : -INFINITY;
    int bi = (int(tid) < p.n_parts) ? part_idx[size_t(b) * p.n_parts + tid] : 0;
    threadgroup float sv[64]; threadgroup int si[64];
    sv[tid] = bv; si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32; s > 0; s >>= 1) {
        if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid]))) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_id[b] = si[0];
}

kernel void asr_whisper_step_update(
    device const int* argmax_in [[buffer(0)]],
    device int* dec_ids [[buffer(1)]],
    device int* finished [[buffer(2)]],
    device int* gen_out [[buffer(3)]],
    constant AsrStepUpdParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    int b = int(gid);
    if (b >= p.B) return;
    int tok = finished[b] ? p.pad_id : argmax_in[b];
    if (tok == p.eos_id) finished[b] = 1;
    dec_ids[b] = tok;
    gen_out[size_t(b) * p.total_steps + p.prompt_len + p.step] = tok;
}

kernel void asr_mean_pool_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant AsrMeanPoolParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), b = int(gid.y);
    if (d >= p.D || b >= p.B) return;
    device const float* base = src + size_t(b) * p.T * p.D + d;
    float acc = 0.0f;
    for (int t = 0; t < p.T; ++t) acc += base[size_t(t) * p.D];
    dst[size_t(b) * p.D + d] = half(acc / float(p.T));
}

kernel void asr_slice_out(
    device const float* src [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device void* dst [[buffer(2)]],
    constant AsrSliceOutParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int n = int(gid.x), m = int(gid.y);
    if (n >= p.N || m >= p.M) return;
    float v = src[size_t(m) * p.N_pad + n] + (p.has_bias ? bias[n] : 0.0f);
    size_t di = size_t(m) * p.N + n;
    if (p.out_f16) ((device half*)dst)[di] = half(clamp(v, -65504.0f, 65504.0f));
    else ((device float*)dst)[di] = v;
}

struct AsrGatherLastParams { int B, S, D; };
kernel void asr_gather_last_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant AsrGatherLastParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), b = int(gid.y);
    if (d >= p.D || b >= p.B) return;
    dst[size_t(b) * p.D + d] = src[(size_t(b) * p.S + (p.S - 1)) * p.D + d];
}

struct AsrIm2Col1dParams { int B, T_in, T_out, C_in, stride, pad, src_is_f16; };
kernel void asr_conv1d_im2col_f16(
    device const void* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant AsrIm2Col1dParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int k3 = int(gid.x), bt = int(gid.y);
    int K_tot = 3 * p.C_in;
    if (k3 >= K_tot || bt >= p.B * p.T_out) return;
    int b = bt / p.T_out, t = bt - b * p.T_out;
    int k = k3 / p.C_in, c = k3 - k * p.C_in;
    int ti = t * p.stride - p.pad + k;
    half v = half(0.0h);
    if (ti >= 0 && ti < p.T_in) {
        size_t si = (size_t(b) * p.T_in + ti) * p.C_in + c;
        v = p.src_is_f16 ? ((device const half*)src)[si] : half(((device const float*)src)[si]);
    }
    dst[size_t(bt) * K_tot + k3] = v;
}

struct AsrStemActParams { int B, T, D, max_pos, add_pos; };
kernel void asr_stem_bias_gelu_f32(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* pos [[buffer(2)]],
    device half* out_f16 [[buffer(3)]],
    constant AsrStemActParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), bt = int(gid.y);
    if (d >= p.D || bt >= p.B * p.T) return;
    size_t idx = size_t(bt) * p.D + d;
    float v = clm_gelu(x[idx] + bias[d]);
    if (p.add_pos) {
        int tp = min(bt % p.T, p.max_pos - 1);
        v += pos[size_t(tp) * p.D + d];
        x[idx] = v;
    } else {
        out_f16[idx] = half(v);
    }
}

