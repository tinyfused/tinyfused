// SPDX-License-Identifier: MIT
// The decoder of Florence-2 for several texts at once. A kernel of tf_transformer_dec_cuda.cuh decodes one text with
// its beams. This module compiles that file a second time, with its kernels as plain functions of one block, and calls
// them for the text that the z coordinate of the block names. So every text keeps its own state, keys, values and end.
// The products with the weights take the beams of all texts together and read the weights once for up to 24 of them.
#pragma once

// In front of tf_transformer_dec_cuda.cuh. No raw string, because test_kernel_names.py applies every definition that starts
// a line here to the other shaders of the engine too.
constexpr char kFlRowsHead[] =
    "#include \"tf_cuda_common.cuh\"\n"
    "__device__ __forceinline__ uint3 fl_block_of_text() { return make_uint3(blockIdx.x, blockIdx.y, 0u); }\n"
    "#undef __global__\n"
    "#define __global__ __device__ __forceinline__\n"
    "#define blockIdx fl_block_of_text()\n";

// Behind it. Beam b of text r has row r * beams + b in every buffer; `M` of the parameters is the number of beams.
constexpr char kFlRowsKernels[] =
    "#undef blockIdx\n"
    "#undef __global__\n"
    "#define __global__ __attribute__((global))\n"
    R"CUDA(
extern "C" __global__ void fl_rows_embed(const DecState* st, const __half* tokens, const float* positions, const float* ln_w, const float* ln_b,
                                         float* res, DecEmbedLnParams p) {
    tf_dec_embed_ln(st + blockIdx.z, nullptr, tokens, positions, ln_w, ln_b, res + (size_t)blockIdx.z * p.M * p.D, p);
}

// qkv [row, 3 D]: the query goes to Q, key and value to the current place in the cache of the beam. D / 4 threads.
extern "C" __global__ void fl_rows_split(const DecState* st, const float* qkv, float* Q, __half* K, __half* V, SelfAttnParams p) {
    const int beam = (int)blockIdx.y, d = (int)threadIdx.x * 4, h = d / p.Dh;
    st += blockIdx.z;
    if (st->done || beam >= st->active_beams || d >= p.D) return;
    const size_t row = (size_t)blockIdx.z * p.M + beam, at = ((row * p.H + h) * p.max_ctx + st->pos) * p.Dh + (d - h * p.Dh);
    const float* y = qkv + row * 3 * p.D + d;
    *reinterpret_cast<float4*>(Q + row * p.D + d) = *reinterpret_cast<const float4*>(y);
    *reinterpret_cast<uint2*>(K + at) = tf_pack_float4_u2(*reinterpret_cast<const float4*>(y + p.D));
    *reinterpret_cast<uint2*>(V + at) = tf_pack_float4_u2(*reinterpret_cast<const float4*>(y + 2 * p.D));
}

extern "C" __global__ void fl_rows_self_attn(const DecState* st, const float* Q, const __half* K, const __half* V, float* out, SelfAttnParams p) {
    const size_t row = (size_t)blockIdx.z * p.M, kv = row * p.H * p.max_ctx * p.Dh;
    tf_dec_self_attn(st + blockIdx.z, Q + row * p.D, K + kv, V + kv, out + row * p.D, p);
}

// `text_kv`: values between the encoder keys of two texts
template <int CAP>
__device__ __forceinline__ void fl_rows_xattn(const DecState* st, const float* Q, const __half* K, const __half* V, float* parts, CrossAttnParams p, size_t text_kv) {
    const size_t row = (size_t)blockIdx.z * p.M, kv = blockIdx.z * text_kv;
    tf_dec_cross_attn_split_impl<CAP>(st + blockIdx.z, Q + row * p.D, K + kv, nullptr, V + kv, nullptr, parts + row * p.H * XATTN_SPLIT * 66, p);
}
extern "C" __global__ void fl_rows_xattn_b1(const DecState* st, const float* Q, const __half* K, const __half* V, float* parts,
                                            CrossAttnParams p, size_t text_kv) {
    fl_rows_xattn<1>(st, Q, K, V, parts, p, text_kv);
}
extern "C" __global__ void fl_rows_xattn_b3(const DecState* st, const float* Q, const __half* K, const __half* V, float* parts,
                                            CrossAttnParams p, size_t text_kv) {
    fl_rows_xattn<3>(st, Q, K, V, parts, p, text_kv);
}
extern "C" __global__ void fl_rows_xattn_b5(const DecState* st, const float* Q, const __half* K, const __half* V, float* parts,
                                            CrossAttnParams p, size_t text_kv) {
    fl_rows_xattn<5>(st, Q, K, V, parts, p, text_kv);
}
extern "C" __global__ void fl_rows_xattn_b8(const DecState* st, const float* Q, const __half* K, const __half* V, float* parts,
                                            CrossAttnParams p, size_t text_kv) {
    fl_rows_xattn<8>(st, Q, K, V, parts, p, text_kv);
}

extern "C" __global__ void fl_rows_xattn_reduce(const DecState* st, const float* parts, float* out, CrossAttnParams p) {
    const size_t row = (size_t)blockIdx.z * p.M;
    tf_dec_cross_attn_reduce(st + blockIdx.z, parts + row * p.H * XATTN_SPLIT * 66, out + row * p.D, p);
}

// The products of a batch. A block reads its 16 rows of the weights once for all beams, and the inputs once for these rows:
// 256 numbers of every beam at a time go through the shared memory, because the inputs of 24 beams are larger than the L1 cache
// of some cards. A warp forms four results of every beam. Every sum has the additions of the kernels for one text in the same
// order, so it has the same bits. K is a multiple of 256.

// Half of the values stays in this lane, half goes to the lane HALF away: one step of 32 sums over a warp at a time.
template <int HALF>
__device__ __forceinline__ void fl_fold(float* v, int lane) {
    const bool up = (lane & HALF) != 0;
    #pragma unroll
    for (int i = 0; i < HALF; ++i) v[i] = (up ? v[i + HALF] : v[i]) + __shfl_xor_sync(0xffffffffu, up ? v[i] : v[i + HALF], HALF);
}
// The sum of v[lane] over the warp with the additions of tf_warp_sum(), but 31 exchanges for 32 of them instead of 160, and
// every lane has results to finish instead of one lane all of them.
__device__ __forceinline__ float fl_warp_sums(float* v, int lane) {
    fl_fold<16>(v, lane); fl_fold<8>(v, lane); fl_fold<4>(v, lane); fl_fold<2>(v, lane); fl_fold<1>(v, lane);
    return v[0];
}

template <int CAP>
__device__ __forceinline__ void fl_rows_product(const float* X, const __half* W, const float* bias, float* Y, DecGemvParams p) {
    __shared__ float4 s_x[CAP * 64];
    const int tid = (int)threadIdx.x, lane = tid & 31, n0 = ((int)blockIdx.x * 4 + (tid >> 5)) * 4, B = min(CAP, p.M - p.b_off);
    float sum[CAP * 4];
    #pragma unroll
    for (int i = 0; i < CAP * 4; ++i) sum[i] = 0.0f;
    for (int at = 0; at < p.K; at += 256) {
        uint4 u[4];
        float4 x[CAP / 2];
        #pragma unroll
        for (int r = 0; r < 4; ++r) u[r] = n0 + r < p.N ? tf_ld_cs_u4(W + (size_t)(n0 + r) * p.K + at + lane * 8) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int i = 0; i < CAP / 2; ++i)
            x[i] = *reinterpret_cast<const float4*>(X + (size_t)(p.b_off + min(i * 2 + (tid >> 6), B - 1)) * p.K + at + (tid & 63) * 4);
        __syncthreads();  // the sums of the 256 numbers before are done
        #pragma unroll
        for (int i = 0; i < CAP / 2; ++i) s_x[i * 128 + tid] = x[i];
        __syncthreads();
        float4 w[4][2];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            w[r][0] = half4_u2_to_float4(make_uint2(u[r].x, u[r].y));
            w[r][1] = half4_u2_to_float4(make_uint2(u[r].z, u[r].w));
        }
        #pragma unroll
        for (int b = 0; b < CAP; ++b) {
            const float4 x0 = s_x[b * 64 + lane * 2], x1 = s_x[b * 64 + lane * 2 + 1];
            #pragma unroll
            for (int r = 0; r < 4; ++r) sum[b * 4 + r] += dot4(w[r][0], x0) + dot4(w[r][1], x1);
        }
    }
    #pragma unroll
    for (int i = 0; i < CAP * 4; i += 32) {
        float y = fl_warp_sums(sum + i, lane);
        const int n = n0 + (lane & 3), b = (i + lane) >> 2;
        if (n >= p.N || b >= B) continue;
        float* to = Y + (size_t)(p.b_off + b) * p.N + n;
        if (bias) y += bias[n];
        *to = p.epi == 1 ? *to + y : p.epi == 2 ? dec_gelu_exact(y) : y;
    }
}

extern "C" __global__ void fl_rows_product_b8(const float* X, const __half* W, const float* bias, float* Y, DecGemvParams p) {
    fl_rows_product<8>(X, W, bias, Y, p);
}
extern "C" __global__ void fl_rows_product_b16(const float* X, const __half* W, const float* bias, float* Y, DecGemvParams p) {
    fl_rows_product<16>(X, W, bias, Y, p);
}
extern "C" __global__ void fl_rows_product_b24(const float* X, const __half* W, const float* bias, float* Y, DecGemvParams p) {
    fl_rows_product<24>(X, W, bias, Y, p);
}

extern "C" __global__ void fl_rows_filter(const DecState* st, float* logits, float* cand_lp, int* cand_tok, FilterParams p, int beams) {
    const size_t row = (size_t)blockIdx.z * beams;
    tf_fl_logits_filter_topk(st + blockIdx.z, logits + row * p.vocab, cand_lp + row * 16, cand_tok + row * 16, p);
}

extern "C" __global__ void fl_rows_commit(DecState* st, const float* cand_lp, const int* cand_tok, int beams) {
    const size_t row = (size_t)blockIdx.z * beams;
    tf_fl_beam_commit(st + blockIdx.z, cand_lp + row * 16, cand_tok + row * 16);
}
)CUDA";
