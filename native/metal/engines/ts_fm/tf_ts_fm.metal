// SPDX-License-Identifier: MIT
// Bare-Metal Time-Series Foundation Model Kernels (tf_ts_fm.metal)
// Appended to tf_metal_causal_core.metal.

struct TsResActParams    { int M, N, act_type, has_bias; };
struct TsAddParams       { int M, N, has_bias; };
struct TsTransposeParams { int B, R, C; };
struct TsEmbedParams     { int B, S, D, V; };
struct TsBiasResParams   { int M, N, has_bias, add_res; };
struct TsSliceBiasParams { int M, N, N_pad, has_bias; };

kernel void ts_bias_act_f16(
    device half* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant TsResActParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x) * 4, m = int(gid.y);
    if (c4 >= p.N || m >= p.M) return;
    device half4* ptr = reinterpret_cast<device half4*>(x + size_t(m) * p.N + c4);
    float4 v = float4(*ptr);
    if (p.has_bias) v += *reinterpret_cast<device const float4*>(bias + c4);
    *ptr = half4(clm_act_fn(v.x, p.act_type), clm_act_fn(v.y, p.act_type),
                 clm_act_fn(v.z, p.act_type), clm_act_fn(v.w, p.act_type));
}

kernel void ts_res_block_merge_f32(
    device const float* main_br [[buffer(0)]],
    device const float* skip_br [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant TsAddParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int n = int(gid.x), m = int(gid.y);
    if (n >= p.N || m >= p.M) return;
    size_t idx = size_t(m) * p.N + n;
    out_f32[idx] = main_br[idx] + skip_br[idx] + (p.has_bias ? bias[n] : 0.0f);
}

kernel void ts_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant int& total [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) < total) dst[gid] = half(src[gid]);
}

kernel void ts_tok_embed_f32(
    device const int* ids [[buffer(0)]],
    device const half* table [[buffer(1)]],
    device float* out_res [[buffer(2)]],
    constant TsEmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), row = int(gid.y);
    if (d >= p.D || row >= p.B * p.S) return;
    int tid = clamp(ids[row], 0, p.V - 1);
    out_res[size_t(row) * p.D + d] = float(table[size_t(tid) * p.D + d]);
}

kernel void ts_transpose_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant TsTransposeParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), r = int(gid.y), b = int(gid.z);
    if (c >= p.C || r >= p.R || b >= p.B) return;
    dst[(size_t(b) * p.C + c) * p.R + r] = src[(size_t(b) * p.R + r) * p.C + c];
}

kernel void ts_add_bias_res_f32(
    device float* dst [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    constant TsBiasResParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int n = int(gid.x), m = int(gid.y);
    if (n >= p.N || m >= p.M) return;
    size_t idx = size_t(m) * p.N + n;
    float v = delta[idx] + (p.has_bias ? bias[n] : 0.0f);
    dst[idx] = p.add_res ? (dst[idx] + v) : v;
}

kernel void ts_slice_bias_f32(
    device const float* src [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant TsSliceBiasParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int n = int(gid.x), m = int(gid.y);
    if (n >= p.N || m >= p.M) return;
    dst[size_t(m) * p.N + n] = src[size_t(m) * p.N_pad + n] + (p.has_bias ? bias[n] : 0.0f);
}
