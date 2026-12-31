// SPDX-License-Identifier: MIT
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Rows { int count, width, mode, start; };
struct Norm { int rows, dim, layer_norm, half_output; float eps; };
struct Project { int rows, dim, heads, kv_heads, rope, base, dynamic; };
struct Attend { int rows, heads, kv_heads, dim, window, base, dynamic; };
struct Gemv { int n, k, format, epi; };
struct Sample { int slot, greedy, top_k, teacher; float temperature, top_p; };

kernel void vt_cast(device const float* x, device half* out, constant Rows& p,
                    uint index [[thread_position_in_grid]]) {
    if (index < uint(p.count)) out[index] = half(x[index]);
}

kernel void vt_embed(device const half* text, device const uchar* weights,
                     device const ulong* offsets, device const int* ids,
                     device const float* speaker, device float* out, constant Rows& p,
                     uint index [[thread_position_in_grid]]) {
    if (index >= uint(p.count * p.width)) return;
    int row = index / p.width, col = index % p.width;
    device const int* tokens = ids + row * 17;
    int id = p.mode ? p.start : tokens[0];
    float sum = float(text[id * p.width + col]);
    for (int c = 0; c < 16; ++c) {
        id = p.mode ? ids[c] : tokens[c + 1];
        if (id < 1024) {
            device const half* emb = (device const half*)(weights + offsets[c]);
            sum += float(emb[id * p.width + col]);
        }
    }
    out[index] = sum + speaker[col];
}

kernel void vt_slot(device const float* hidden, device const half* embed,
                     device const float* positions, device const int* previous,
                     device const int* text, device float* out, constant Rows& p,
                     uint col [[thread_position_in_grid]]) {
    if (col >= uint(p.width)) return;
    float x = 0;
    if (p.mode == 0) x = hidden[col];
    else if (p.mode == 1) {
        if (*text >= 0) x = float(embed[*text * p.width + col]);
    } else x = float(embed[previous[p.mode - 2] * p.width + col]);
    out[col] = x + positions[p.mode * p.width + col];
}

kernel void vt_norm(device const float* x, device const float* w,
                     device const float* bias, device void* out, constant Norm& p,
                     uint row [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float mean[4], square[4];
    x += row * p.dim;
    float m = 0, v = 0;
    for (int i = int(tid); i < p.dim; i += 128) {
        float a = x[i];
        m += a;
        v = fma(a, a, v);
    }
    m = simd_sum(m);
    v = simd_sum(v);
    if (!lane) { mean[tid / 32] = m; square[tid / 32] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = p.layer_norm ? (mean[0] + mean[1] + mean[2] + mean[3]) / p.dim : 0.0f;
    v = max((square[0] + square[1] + square[2] + square[3]) / p.dim - m * m, 0.0f);
    float inv = rsqrt(v + p.eps);
    for (int i = int(tid); i < p.dim; i += 128) {
        float y = (x[i] - m) * inv * w[i] + (p.layer_norm ? bias[i] : 0.0f);
        if (p.half_output) ((device half*)out)[row * p.dim + i] = half(y);
        else ((device float*)out)[row * p.dim + i] = y;
    }
}

kernel void vt_qkv(device const float* x, device half* q, device half* k, device half* v,
                    device const float* qnorm, device const float* knorm,
                    device const float* rope, device const int* position, constant Project& p,
                    uint index [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    int heads = p.heads + 2 * p.kv_heads;
    int row = index / heads, head = index % heads;
    int pos = row + (p.dynamic ? *position : p.base);
    bool query = head < p.heads, key = head < p.heads + p.kv_heads;
    device const float* src = x + index * p.dim;
    device half* dst = query ? q + (row * p.heads + head) * p.dim
                     : key ? k + (pos * p.kv_heads + head - p.heads) * p.dim
                           : v + (pos * p.kv_heads + head - p.heads - p.kv_heads) * p.dim;
    float inv = 1.0f;
    if (key && p.rope != 2) {
        float sum = 0.0f;
        for (int i = int(tid); i < p.dim; i += 32) sum = fma(src[i], src[i], sum);
        inv = rsqrt(simd_sum(sum) / p.dim + 1e-6f);
    }
    device const float* norm = query ? qnorm : knorm;
    if (key && p.rope) {
        int i = p.rope == 1 ? int(tid) : 2 * int(tid);
        int j = p.rope == 1 ? i + 32 : i + 1;
        float a = src[i], b = src[j];
        if (p.rope == 1) { a *= inv * norm[i]; b *= inv * norm[j]; }
        float c = rope[pos * 64 + tid * 2], s = rope[pos * 64 + tid * 2 + 1];
        dst[i] = half(fma(-b, s, a * c));
        dst[j] = half(fma(a, s, b * c));
    } else {
        for (int i = int(tid); i < p.dim; i += 32)
            dst[i] = half(key ? src[i] * inv * norm[i] : src[i]);
    }
}

kernel void vt_residual(device float* x, device const float* add, device const float* scale,
                         constant Rows& p, uint i [[thread_position_in_grid]]) {
    if (i < uint(p.count * p.width))
        x[i] += p.mode ? add[i] * scale[i % p.width] : add[i];
}

inline float vt_silu(float x) { return x / (1.0f + exp(-x)); }

// Exact GELU against the reference's erf form on CUDA. The Metal erf
// approximation below has maximum absolute error below 2e-7.
inline float vt_gelu(float x) {
    float a = fabs(x) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float e = 1.0f - (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                        - 0.284496736f) * t + 0.254829592f) * t) * exp(-a * a);
    return 0.5f * x * (1.0f + copysign(e, x));
}

kernel void vt_act(device const float* x, device half* y, constant Rows& p,
                    uint i [[thread_position_in_grid]]) {
    if (i >= uint(p.count * p.width)) return;
    if (p.mode) y[i] = half(vt_gelu(x[i]));
    else {
        int offset = (i / p.width) * p.width + i;
        y[i] = half(vt_silu(x[offset]) * x[offset + p.width]);
    }
}

kernel void vt_dequant(device const int* ids, device const float* tables,
                         device const float* weights, device const float* bias,
                         device float* out, constant Rows& p, uint index [[thread_position_in_grid]]) {
    if (index >= uint(p.count * 512)) return;
    int row = index / 512, col = index % 512;
    float acc = 0.0f;
    for (int b = 0; b < 16; ++b) {
        int entry = b * 1024 + ids[row * 16 + b];
        int w = b * 512 + col;
        float x = dot(*(device const float4*)(weights + w * 8), *(device const float4*)(tables + entry * 8));
        x += dot(*(device const float4*)(weights + w * 8 + 4), *(device const float4*)(tables + entry * 8 + 4));
        acc += x + bias[w];
    }
    out[index] = acc;
}

kernel void vt_patch(device const float* x, device float* y, constant Rows& p,
                      uint i [[thread_position_in_grid]]) {
    if (i >= uint(p.count * p.mode * p.width)) return;
    int row = i / p.width, ch = i % p.width;
    y[i] = x[(row / p.mode * p.width + ch) * p.mode + row % p.mode];
}

kernel void vt_mono(device const float* x, device float* y, constant Rows& p,
                     uint i [[thread_position_in_grid]]) {
    if (i < uint(p.count)) y[i] = (x[2 * i] + x[2 * i + 1]) * 0.5f;
}

kernel void vt_bias(device float* out, device const float* bias, constant Rows& p,
                     uint i [[thread_position_in_grid]]) {
    if (i < uint(p.count * p.width)) out[i] += bias[i % p.width];
}

kernel void vt_advance(device int* position, constant Rows&) { ++*position; }

constant int vt_format [[function_constant(40)]];
constant int vt_epilogue [[function_constant(41)]];

inline float4 vt_bf4(uint hi, ushort lo) {
    ushort4 h = ushort4(as_type<uchar4>(hi));
    ushort4 l = ushort4(lo, lo >> 4, lo >> 8, lo >> 12) & 15;
    return float4(as_type<half4>(ushort4(((h & 128) << 8) | ((h & 127) << 7) | (l << 3))));
}

inline float vt_dot(device const half* x, device const uchar* w, device const uchar* aux,
                    int row, int k, int c) {
    size_t i = size_t(row) * k + c;
    float4 a = float4(*(device const half4*)(x + c));
    float4 b = float4(*(device const half4*)(x + c + 4));
    if (vt_format == 0) {
        device const half4* h = (device const half4*)(w + i * 2);
        return dot(a, float4(h[0])) + dot(b, float4(h[1]));
    }
    uint2 h = *(device const uint2*)(w + i);
    if (vt_format == 1) {
        float s = float(((device const half*)aux)[i / 32]);
        return s * (dot(a, float4(as_type<char4>(h.x))) + dot(b, float4(as_type<char4>(h.y))));
    }
    uint l = *(device const uint*)(aux + i / 2);
    return dot(a, vt_bf4(h.x, ushort(l))) + dot(b, vt_bf4(h.y, ushort(l >> 16)));
}

kernel void vt_gemv(device const half* x, device const uchar* w, device const uchar* aux,
                     device const int* ep, device const ushort* ec, device const half* ev,
                     device void* out, constant Gemv& p, uint group [[threadgroup_position_in_grid]],
                     uint sid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    int row = group * 4 + sid;
    if (row >= p.n) return;
    float a = 0.0f, b = 0.0f;
    for (int c = int(lane) * 8; c < p.k; c += 256) {
        a += vt_dot(x, w, aux, row, p.k, c);
        if (vt_epilogue) b += vt_dot(x, w, aux, row + p.n, p.k, c);
    }
    if (vt_format == 2) {
        for (int e = ep[row] + lane; e < ep[row + 1]; e += 32)
            a = fma(float(ev[e]), float(x[ec[e]]), a);
        if (vt_epilogue)
            for (int e = ep[row + p.n] + lane; e < ep[row + p.n + 1]; e += 32)
                b = fma(float(ev[e]), float(x[ec[e]]), b);
    }
    a = simd_sum(a);
    if (vt_epilogue) b = simd_sum(b);
    if (!lane) {
        if (vt_epilogue) ((device half*)out)[row] = half(vt_silu(a) * b);
        else ((device float*)out)[row] = a;
    }
}

// One warp per subset of cache rows. The block reduces the four independently
// normalized partial outputs with their online softmax normalizers.
kernel void vt_attend_decode(device const half* q, device const half* k, device const half* v,
                              device half* out, device const int* position, constant Attend& p,
                              uint h [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float peaks[4], counts[4], values[4 * 96];
    int lane = tid % 32, warp = tid / 32;
    int pos = p.dynamic ? *position : p.base;
    int g = h / (p.heads / p.kv_heads), d = p.dim;
    float a = float(q[h * d + lane]), b = float(q[h * d + lane + 32]);
    float c = d == 96 ? float(q[h * d + lane + 64]) : 0.0f;
    float m = -INFINITY, sum = 0.0f, x = 0.0f, y = 0.0f, z = 0.0f;
    for (int i = warp; i <= pos; i += 4) {
        int j = (i * p.kv_heads + g) * d + lane;
        float dp = a * float(k[j]) + b * float(k[j + 32]);
        if (d == 96) dp += c * float(k[j + 64]);
        dp = simd_sum(dp) * rsqrt(float(d));
        float next = max(m, dp), u = exp(m - next), w = exp(dp - next);
        m = next;
        sum = fma(sum, u, w);
        x = fma(x, u, w * float(v[j]));
        y = fma(y, u, w * float(v[j + 32]));
        if (d == 96) z = fma(z, u, w * float(v[j + 64]));
    }
    if (!lane) { peaks[warp] = m; counts[warp] = sum; }
    values[warp * 96 + lane] = x;
    values[warp * 96 + lane + 32] = y;
    values[warp * 96 + lane + 64] = z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) >= d) return;
    m = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
    x = 0; sum = 0;
    for (int i = 0; i < 4; ++i) {
        float w = exp(peaks[i] - m);
        x = fma(w, values[i * 96 + tid], x);
        sum = fma(w, counts[i], sum);
    }
    out[h * d + tid] = half(x / sum);
}

kernel void vt_sample(device const float* logits, device const int* teacher,
                       device const float* draws, device const Sample* opts,
                       device int* out, constant Rows& p, uint tid [[thread_index_in_threadgroup]]) {
    int slot = p.start;
    if (opts->teacher) {
        if (tid == 0) out[slot] = teacher[slot];
        return;
    }
    threadgroup float value[1024];
    threadgroup int id[1024];
    for (uint j = tid; j < 1024; j += 256) {
        value[j] = isfinite(logits[j]) ? logits[j] : -INFINITY;
        id[j] = int(j);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (opts->greedy) {
        for (uint stride = 512; stride > 0; stride >>= 1) {
            for (uint j = tid; j < stride; j += 256) {
                if (value[j + stride] > value[j] || (value[j + stride] == value[j] && id[j + stride] < id[j])) {
                    value[j] = value[j + stride];
                    id[j] = id[j + stride];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) out[slot] = id[0];
        return;
    }
    for (uint size = 2; size <= 1024; size <<= 1) {
        for (uint stride = size >> 1; stride; stride >>= 1) {
            for (uint j = tid; j < 512; j += 256) {
                uint left = (j / stride) * (2 * stride) + j % stride, right = left + stride;
                float a = value[left], b = value[right];
                int ia = id[left], ib = id[right];
                bool descending = (left & size) == 0;
                bool less = (a < b) || (a == b && ia > ib);
                if (less == descending) {
                    value[left] = b; value[right] = a;
                    id[left] = ib; id[right] = ia;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    int top = opts->top_k ? opts->top_k : 1024;
    float peak = value[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!isfinite(peak)) {
        if (tid == 0) out[slot] = 0;
        return;
    }
    int i = int(tid) * 4;
    float a = i < top ? exp((value[i] - peak) / opts->temperature) : 0.0f;
    float b = i + 1 < top ? exp((value[i + 1] - peak) / opts->temperature) : 0.0f;
    float c = i + 2 < top ? exp((value[i + 2] - peak) / opts->temperature) : 0.0f;
    float d = i + 3 < top ? exp((value[i + 3] - peak) / opts->temperature) : 0.0f;
    float subtotal = (a + b) + (c + d);
    int lane = tid % 32, warp = tid / 32;
    float prefix = simd_prefix_inclusive_sum(subtotal);
    threadgroup float totals[8];
    if (lane == 31) totals[warp] = prefix;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float base = prefix - subtotal;
    for (int j = 0; j < warp; ++j) base += totals[j];
    value[i] = base + a;
    value[i + 1] = base + (a + b);
    value[i + 2] = base + ((a + b) + c);
    value[i + 3] = base + subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float cutoff = opts->top_p * value[top - 1];
        int low = 0, upper = top - 1;
        if (opts->top_p < 1.0f) {
            while (low < upper) {
                int mid = (low + upper) / 2;
                if (value[mid] >= cutoff) upper = mid;
                else low = mid + 1;
            }
        }
        float threshold = draws[slot] * value[upper];
        low = 0;
        while (low < upper) {
            int mid = (low + upper) / 2;
            if (value[mid] > threshold) upper = mid;
            else low = mid + 1;
        }
        out[slot] = id[low];
    }
}

// Causal tiled attention with an optional sliding window. Shared storage is 14 KB.
kernel void vt_attend_prefill(
    device const half* Q [[buffer(0)]],       // [T, H*64], rotated
    device const half* Kc [[buffer(1)]],      // [position, KVH, 64]
    device const half* Vc [[buffer(2)]],
    device half* Out [[buffer(3)]],           // [T, H*64]
    constant Attend& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], // x = q block of 32, y = head
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int h = int(tgid.y);
    int q0 = int(tgid.x) * 32;
    if (h >= p.heads || q0 >= p.rows) return;
    int g = h / (p.heads / p.kv_heads);
    int D = p.heads * 64;
    int kv_len = p.base + p.rows;
    device const half* Kg = Kc + g * 64;
    device const half* Vg = Vc + g * 64;

    constexpr int KS = 72;
    threadgroup half  sK[32 * KS];
    threadgroup half  sV[32 * KS];
    threadgroup float sS[4 * 8 * 32];
    threadgroup float sDiag[4 * 64];
    sDiag[tid] = 0.0f;
    sDiag[tid + 128] = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    float qs = 0.125f * LOG2E;
    int c4 = (int(tid) & 15) << 2;
    int row_base = int(tid) >> 4;

    for (int step = 0; step < 4; ++step) {
        int r = row_base + step * 8;
        int gq = q0 + r;
        half4 qv = half4(0.0h);
        if (gq < p.rows) qv = half4(float4(*(device const half4*)(Q + (size_t)gq * D + h * 64 + c4)) * qs);
        *(threadgroup half4*)(sK + r * KS + c4) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 q_reg[8];
    int sg_q = int(sgid) * 8;
    for (int kk = 0; kk < 8; ++kk) simdgroup_load(q_reg[kk], sK + sg_q * KS + kk * 8, KS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* myS = sS + sgid * 256;
    threadgroup half*  myP = (threadgroup half*)myS;
    threadgroup float* myDiag = sDiag + sgid * 64;
    simdgroup_float8x8 o_acc[8];
    for (int j = 0; j < 8; ++j) o_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_i[8], l_i[8];
    for (int r = 0; r < 8; ++r) { m_i[r] = -INFINITY; l_i[r] = 0.0f; }

    int q_abs0 = p.base + q0 + sg_q;               // absolute position of this SG's row 0
    int k_end = min(kv_len, p.base + min(q0 + 32, p.rows));
    int first_key = p.window ? max(0, p.base + q0 - p.window + 1) : 0;
    for (int k0 = (first_key / 32) * 32; k0 < k_end; k0 += 32) {
        for (int step = 0; step < 4; ++step) {
            int r = row_base + step * 8;
            int gk = k0 + r;
            half4 kv = half4(0.0h), vv = half4(0.0h);
            if (gk < kv_len) {
                kv = *(device const half4*)(Kg + (size_t)gk * p.kv_heads * 64 + c4);
                vv = *(device const half4*)(Vg + (size_t)gk * p.kv_heads * 64 + c4);
            }
            *(threadgroup half4*)(sK + r * KS + c4) = kv;
            *(threadgroup half4*)(sV + r * KS + c4) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc[4];
        {
            simdgroup_half8x8 kb[4];
            for (int n = 0; n < 4; ++n) simdgroup_load(kb[n], sK + (n * 8) * KS, KS, 0, true);
            for (int n = 0; n < 4; ++n) simdgroup_multiply(s_acc[n], q_reg[0], kb[n]);
        }
        for (int kk = 1; kk < 8; ++kk) {
            simdgroup_half8x8 kb[4];
            for (int n = 0; n < 4; ++n) simdgroup_load(kb[n], sK + (n * 8) * KS + kk * 8, KS, 0, true);
            for (int n = 0; n < 4; ++n) simdgroup_multiply_accumulate(s_acc[n], q_reg[kk], kb[n], s_acc[n]);
        }
        for (int n = 0; n < 4; ++n) simdgroup_store(s_acc[n], myS + n * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rescale_r[8];
        bool any_rescale = false;
        int key = k0 + int(lane);
        for (int r = 0; r < 8; ++r) {
            bool valid = key < kv_len && key <= q_abs0 + r &&
                         (!p.window || q_abs0 + r - key < p.window);
            float val = valid ? myS[r * 32 + lane] : -INFINITY;
            float m_blk = simd_max(val);
            float m_old = m_i[r];
            float m_new = max(m_old, m_blk);
            float alpha = 1.0f;
            if (m_old == -INFINITY) {
                alpha = 0.0f;
            } else if (m_new > m_old) {
                alpha = fast::exp2(clamp(m_old - m_new, -115.0f, 0.0f));
                any_rescale = true;
            }
            float prob = (valid && m_new > -INFINITY) ? fast::exp2(clamp(val - m_new, -115.0f, 0.0f)) : 0.0f;
            l_i[r] = fma(l_i[r], alpha, simd_sum(prob));
            m_i[r] = m_new;
            rescale_r[r] = alpha;
            myP[r * 32 + lane] = half(prob);
        }
        any_rescale = simd_any(any_rescale);
        if (any_rescale && lane == 0) {
            for (int r = 0; r < 8; ++r) myDiag[r * 9] = rescale_r[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (any_rescale) {
            simdgroup_float8x8 diag_mat;
            simdgroup_load(diag_mat, myDiag, 8);
            for (int j = 0; j < 8; ++j) simdgroup_multiply(o_acc[j], diag_mat, o_acc[j]);
        }
        simdgroup_half8x8 p_reg[4];
        for (int kk = 0; kk < 4; ++kk) simdgroup_load(p_reg[kk], myP + kk * 8, 32);
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 vb[8];
            for (int j = 0; j < 8; ++j) simdgroup_load(vb[j], sV + (kk * 8) * KS + j * 8, KS);
            for (int j = 0; j < 8; ++j) simdgroup_multiply_accumulate(o_acc[j], p_reg[kk], vb[j], o_acc[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0) {
        for (int r = 0; r < 8; ++r) myDiag[r * 9] = 1.0f / max(l_i[r], 1e-20f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv_diag;
    simdgroup_load(inv_diag, myDiag, 8);
    for (int j = 0; j < 8; ++j) simdgroup_multiply(o_acc[j], inv_diag, o_acc[j]);
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        for (int j = 0; j < 4; ++j) simdgroup_store(o_acc[half_idx * 4 + j], myS + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            int q_row = q0 + sg_q + r;
            if (q_row < p.rows) Out[(size_t)q_row * D + h * 64 + half_idx * 32 + int(lane)] = half(myS[r * 32 + lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// FP32 codec attention with 16 query and 16 key rows per threadgroup.
kernel void vt_codec_attend(
    device const float* Q [[buffer(0)]],       // [T, H*64], rotated
    device const float* Kc [[buffer(1)]],      // [position, KVH, 64]
    device const float* Vc [[buffer(2)]],
    device float* Out [[buffer(3)]],           // [T, H*64]
    constant Attend& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], // x = q block of 16, y = head
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int h = int(tgid.y);
    int q0 = int(tgid.x) * 16;
    if (h >= p.heads || q0 >= p.rows) return;
    int g = h / (p.heads / p.kv_heads);
    int D = p.heads * 64;
    int kv_len = p.base + p.rows;
    device const float* Kg = Kc + g * 64;
    device const float* Vg = Vc + g * 64;

    constexpr int KS = 72;
    threadgroup float  sK[16 * KS];
    threadgroup float  sV[16 * KS];
    threadgroup float sS[2 * 8 * 16];
    threadgroup float sDiag[2 * 64];
    sDiag[tid] = 0.0f;
    sDiag[tid + 64] = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    float qs = 0.125f * LOG2E;
    int c4 = (int(tid) & 15) << 2;
    int row_base = int(tid) >> 4;

    for (int step = 0; step < 4; ++step) {
        int r = row_base + step * 4;
        int gq = q0 + r;
        float4 qv = float4(0.0f);
        if (gq < p.rows) qv = *(device const float4*)(Q + (size_t)gq * D + h * 64 + c4) * qs;
        *(threadgroup float4*)(sK + r * KS + c4) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 q_reg[8];
    int sg_q = int(sgid) * 8;
    for (int kk = 0; kk < 8; ++kk) simdgroup_load(q_reg[kk], sK + sg_q * KS + kk * 8, KS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* myS = sS + sgid * 128;
    threadgroup float* myDiag = sDiag + sgid * 64;
    simdgroup_float8x8 o_acc[8];
    for (int j = 0; j < 8; ++j) o_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_i[8], l_i[8];
    for (int r = 0; r < 8; ++r) { m_i[r] = -INFINITY; l_i[r] = 0.0f; }

    int q_abs0 = p.base + q0 + sg_q;               // absolute position of this SG's row 0
    int k_end = min(kv_len, p.base + min(q0 + 16, p.rows));
    int first_key = p.window ? max(0, p.base + q0 - p.window + 1) : 0;
    for (int k0 = (first_key / 16) * 16; k0 < k_end; k0 += 16) {
        for (int step = 0; step < 4; ++step) {
            int r = row_base + step * 4;
            int gk = k0 + r;
            float4 kv = float4(0.0f), vv = float4(0.0f);
            if (gk < kv_len) {
                kv = *(device const float4*)(Kg + (size_t)gk * p.kv_heads * 64 + c4);
                vv = *(device const float4*)(Vg + (size_t)gk * p.kv_heads * 64 + c4);
            }
            *(threadgroup float4*)(sK + r * KS + c4) = kv;
            *(threadgroup float4*)(sV + r * KS + c4) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc[2];
        {
            simdgroup_float8x8 kb[2];
            for (int n = 0; n < 2; ++n) simdgroup_load(kb[n], sK + (n * 8) * KS, KS, 0, true);
            for (int n = 0; n < 2; ++n) simdgroup_multiply(s_acc[n], q_reg[0], kb[n]);
        }
        for (int kk = 1; kk < 8; ++kk) {
            simdgroup_float8x8 kb[2];
            for (int n = 0; n < 2; ++n) simdgroup_load(kb[n], sK + (n * 8) * KS + kk * 8, KS, 0, true);
            for (int n = 0; n < 2; ++n) simdgroup_multiply_accumulate(s_acc[n], q_reg[kk], kb[n], s_acc[n]);
        }
        for (int n = 0; n < 2; ++n) simdgroup_store(s_acc[n], myS + n * 8, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rescale_r[8];
        bool any_rescale = false;
        int key = k0 + int(lane & 15);
        for (int r = 0; r < 8; ++r) {
            bool valid = key < kv_len && key <= q_abs0 + r &&
                         (!p.window || q_abs0 + r - key < p.window);
            float val = valid ? myS[r * 16 + (lane & 15)] : -INFINITY;
            float m_blk = simd_max(val);
            float m_old = m_i[r];
            float m_new = max(m_old, m_blk);
            float alpha = 1.0f;
            if (m_old == -INFINITY) {
                alpha = 0.0f;
            } else if (m_new > m_old) {
                alpha = fast::exp2(clamp(m_old - m_new, -115.0f, 0.0f));
                any_rescale = true;
            }
            float prob = (valid && m_new > -INFINITY) ? fast::exp2(clamp(val - m_new, -115.0f, 0.0f)) : 0.0f;
            l_i[r] = fma(l_i[r], alpha, 0.5f * simd_sum(prob));
            m_i[r] = m_new;
            rescale_r[r] = alpha;
            if (lane < 16) myS[r * 16 + lane] = prob;
        }
        any_rescale = simd_any(any_rescale);
        if (any_rescale && lane == 0) {
            for (int r = 0; r < 8; ++r) myDiag[r * 9] = rescale_r[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (any_rescale) {
            simdgroup_float8x8 diag_mat;
            simdgroup_load(diag_mat, myDiag, 8);
            for (int j = 0; j < 8; ++j) simdgroup_multiply(o_acc[j], diag_mat, o_acc[j]);
        }
        simdgroup_float8x8 p_reg[2];
        for (int kk = 0; kk < 2; ++kk) simdgroup_load(p_reg[kk], myS + kk * 8, 16);
        for (int kk = 0; kk < 2; ++kk) {
            simdgroup_float8x8 vb[8];
            for (int j = 0; j < 8; ++j) simdgroup_load(vb[j], sV + (kk * 8) * KS + j * 8, KS);
            for (int j = 0; j < 8; ++j) simdgroup_multiply_accumulate(o_acc[j], p_reg[kk], vb[j], o_acc[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0) {
        for (int r = 0; r < 8; ++r) myDiag[r * 9] = 1.0f / max(l_i[r], 1e-20f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv_diag;
    simdgroup_load(inv_diag, myDiag, 8);
    for (int j = 0; j < 8; ++j) simdgroup_multiply(o_acc[j], inv_diag, o_acc[j]);
    for (int float_idx = 0; float_idx < 4; ++float_idx) {
        for (int j = 0; j < 2; ++j) simdgroup_store(o_acc[float_idx * 2 + j], myS + j * 8, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            int q_row = q0 + sg_q + r;
            if (q_row < p.rows && lane < 16)
                Out[(size_t)q_row * D + h * 64 + float_idx * 16 + int(lane)] = myS[r * 16 + lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <int BM, int BN, int BK, int SG_M, int SG_N>
kernel void vt_codec_gemm(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device void* out [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    constexpr int TPG = SG_M * SG_N * 32;
    constexpr int TM = (BM / SG_M) / 8;
    constexpr int TN = (BN / SG_N) / 8;
    constexpr int STRIDE = BK + 8;

    threadgroup float sA[BM * STRIDE];
    threadgroup float sB[BN * STRIDE];

    int m0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    if (m0 >= p.M || n0 >= p.N) return;

    int sg_m = int(sgid) / SG_N;
    int sg_n = int(sgid) % SG_N;
    uint lane = tid & 31;
    int K = p.K;

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll")
    for (int im = 0; im < TM; ++im)
        _Pragma("unroll")
        for (int in = 0; in < TN; ++in)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    constexpr int A_VECS = BM * (BK / 4);
    constexpr int B_VECS = BN * (BK / 4);

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int idx = int(tid); idx < A_VECS; idx += TPG) {
            int r = idx >> 3;
            int c4 = (idx & 7) << 2;
            int gm = m0 + r;
            *(threadgroup float4*)(sA + r * STRIDE + c4) =
                (gm < p.M && k0 + c4 < K) ? *(device const float4*)(X + gm * K + k0 + c4) : float4(0.0f);
        }
        for (int idx = int(tid); idx < B_VECS; idx += TPG) {
            int r = idx >> 3;
            int c4 = (idx & 7) << 2;
            int gn = n0 + r;
            *(threadgroup float4*)(sB + r * STRIDE + c4) =
                (gn < p.N && k0 + c4 < K) ? *(device const float4*)(W + gn * K + k0 + c4) : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[TM];
            simdgroup_float8x8 b[TN];
            _Pragma("unroll")
            for (int im = 0; im < TM; ++im)
                simdgroup_load(a[im], sA + ((sg_m * TM + im) * 8) * STRIDE + kk, STRIDE);
            _Pragma("unroll")
            for (int in = 0; in < TN; ++in)
                simdgroup_load(b[in], sB + ((sg_n * TN + in) * 8) * STRIDE + kk, STRIDE, 0, true);
            _Pragma("unroll")
            for (int im = 0; im < TM; ++im)
                _Pragma("unroll")
                for (int in = 0; in < TN; ++in)
                    simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[SG_M * SG_N * 64];
    threadgroup float* myOut = sOut + sgid * 64;
    for (int im = 0; im < TM; ++im) {
        int rm = m0 + (sg_m * TM + im) * 8;
        for (int in = 0; in < TN; ++in) {
            int cn = n0 + (sg_n * TN + in) * 8;
            simdgroup_store(acc[im][in], myOut, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            store_tile_single(myOut, bias, out, rm, cn, p.M, p.N, p.scale, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("vt_codec_gemm_tile")]] kernel void vt_codec_gemm<16, 32, 32, 1, 2>(device const float*, device const float*, device const float*, device void*, constant GemmParams&, uint2, uint, uint);

kernel void vt_codec_qkv(device const float* x, device float* q, device float* k,
                         device float* v, device const float* rope, constant Project& p,
                         uint index [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
    int heads = 3 * p.heads;
    int row = index / heads, head = index % heads;
    device const float* src = x + index * 64 + lane * 2;
    device float* dst = head < p.heads ? q : head < 2 * p.heads ? k : v;
    dst += (row * p.heads + head % p.heads) * 64 + lane * 2;
    float a = src[0], b = src[1];
    if (head < 2 * p.heads) {
        float c = rope[row * 64 + lane * 2], s = rope[row * 64 + lane * 2 + 1];
        dst[0] = fma(-b, s, a * c);
        dst[1] = fma(a, s, b * c);
    } else {
        dst[0] = a;
        dst[1] = b;
    }
}

kernel void vt_codec_gelu(device const float* x, device float* y, constant Rows& p,
                           uint i [[thread_position_in_grid]]) {
    if (i < uint(p.count * p.width)) y[i] = vt_gelu(x[i]);
}
