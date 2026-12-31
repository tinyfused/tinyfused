// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA Vision Transformer + DPT Kernel Suite (tf_vit_cuda.cuh)
// Runtime-compiled via NVRTC -> CUBIN (ZERO PyTorch / ONNX / cuDNN!).
//
// Highlights on Ampere SM 8.6 (RTX 3090):
//   - NCHW float32 & raw uint8 RGB fused resize+normalize+patch extraction
//   - Exact PyTorch-compatible 2D Keys bicubic (a=-0.75, align_corners=False) pos_embed interpolation
//   - Register-resident Ampere `mma.sync.m16n8k16` FlashAttention-2 (head widths in steps of 8 up to 128,
//     no S*S tensor in DRAM) + generic fallback for other widths and older GPUs
//   - Vectorized float4/half4 register-cached Fused Residual [+ LayerScale] + Bias + Next LayerNorm
//   - Exact A&S 7.1.26 GELU / QuickGELU / Tanh-GELU (0 NaNs)
//   - Parallel online-softmax SigLIP MAP head cross-attention
//   - 100% Bare-CUDA NHWC DPT Neck & Head using `mma.sync.m16n8k16` Tensor Cores:
//       * Direct tiled 8x8 Conv3x3 (12.4 KB SRAM, ZERO im2col, 2 barriers/ci16, fused ReLU & dual residual!)
//       * Fused Bilinear Upsample + 1x1 Conv (64->64) + Bias
//       * Fused Head Conv2 (3x3, 32->32, ReLU) + Conv3 (1x1, 32->1) with ZERO [B, 518, 518, 32] DRAM!

#include "tf_cuda_common.cuh"

// Local compatibility aliases pointing to unified tf_cuda_common.cuh
__device__ __forceinline__ float warp_sum(float v) { return tf_warp_sum(v); }
__device__ __forceinline__ float warp_max(float v) { return tf_warp_max(v); }
__device__ __forceinline__ float clampf(float x, float lo, float hi) { return tf_clampf(x, lo, hi); }
__device__ __forceinline__ float vit_sigmoid_safe(float x) { return tf_sigmoidf(x); }

template <int ACT_TYPE>
__device__ __forceinline__ float vit_act_t(float x) {
    if constexpr (ACT_TYPE == 1) return tf_gelu_quickf(x);
    else if constexpr (ACT_TYPE == 2) return tf_gelu_tanhf(x);
    else return tf_geluf(x);
}

__device__ __forceinline__ uint32_t pack_f2_h2(float a, float b) { return tf_pack_f32x2_to_f16x2(a, b); }
__device__ __forceinline__ uint32_t pack_h_h(__half a, __half b) { return tf_pack_h2_u32(a, b); }
__device__ __forceinline__ uint2 float4_to_half4_u2(float4 v) { return tf_pack_float4_u2(v); }
__device__ __forceinline__ float4 half4_u2_to_float4(uint2 u) { return tf_unpack_half4_u2(u); }

__device__ __forceinline__ uint2 max_half4_zero_u2(uint2 u) {
    __half2 z = __float2half2_rn(0.0f);
    __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
    __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
#if TF_HAS_MMA_SM80
    h0 = __hmax2(h0, z);
    h1 = __hmax2(h1, z);
#else
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    h0 = __floats2half2_rn(fmaxf(f0.x, 0.0f), fmaxf(f0.y, 0.0f));
    h1 = __floats2half2_rn(fmaxf(f1.x, 0.0f), fmaxf(f1.y, 0.0f));
#endif
    uint2 r;
    r.x = *reinterpret_cast<const uint32_t*>(&h0);
    r.y = *reinterpret_cast<const uint32_t*>(&h1);
    return r;
}

#if TF_HAS_MMA_SM75
__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& b0, uint32_t& b1, const void* smem_ptr) {
    tf_ldmatrix_x2_trans(b0, b1, smem_ptr);
}
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    tf_mma_m16n8k16_f16_f32_compat(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}
#endif

// =========================================================================
// Parameter Structs (match host C++ structs byte-for-byte)
// =========================================================================
struct NormParams         { int M, D; float eps; };
struct PatchExtractParams {
    int B, H, W, P;
    int H_p, W_p, K_raw, K_pad;
    int H_in, W_in;
    float mean0, mean1, mean2;
    float inv_std0, inv_std1, inv_std2;
    int pad;  // zero padding on every image side before patching (ViTPose: 2)
};
struct PosInterpParams    { int base_h, base_w, dst_h, dst_w, D, has_cls; };
struct EmbedAssembleParams{ int B, S, N_p, D, has_cls, has_patch_bias, num_regs, has_pos_embed; };
struct ViTAttnParams      { int B, S, H, Dh; float scale; int is_causal; };
struct TextEmbedParams    { int B, S, D, vocab_size, max_pos; float eps; int stride; };
struct Rope2DParams       { int B, S, N_p, num_prefix, H, Dh; };
struct SwiGLUParams       { int M, N; };
struct SliceBiasParams    { int B, N, N_pad, has_bias; };
struct PoolLnParams       { int B, S, D, pool_mode, eos_token_id; float eps; };
struct ResLnParams        { int M, D; float eps; };
struct ResPartsParams     { int M, D, parts; float eps; int dead_a_row, dead_b_row; };
struct BiasActParams      { int M, N; };
struct ClsLnParams        { int B, S, D; float eps; };
struct UnshuffleParams    { int B, H, W, C, S; };
struct Im2ColS2Params     { int B, H, W, H_out, W_out, C; };
struct Conv3x3Params      { int B, H, W, C_in, C_out; };
struct BilinearProjParams { int B, H_in, W_in, H_out, W_out, C; };
struct HeadConv23Params   { int B, H, W, is_metric; float max_depth; };
struct UpsampleParams     { int B, H_in, W_in, H_out, W_out, C; };
struct DepthHead3Params   { int B, H, W, C, is_metric; float max_depth; };
struct PoseHeadParams     { int B, H_p, W_p, K, rows, scale; };

#if defined(VIT_EVEN_GEMM)
// =========================================================================
// Products with even tiles, a module of their own because only they are built with fast math (FC1 ends in GELU)
// =========================================================================
// A library kernel cuts a product into equal tiles, so one image leaves a third of the cores without work or starts a
// second round for a few tiles. Here the rows are cut into tiles of two heights, each with its own width, and K into parts,
// so that one round fills the cores. The host picks the cut from the number of cores (even_plan in tf_vit_engine.cpp).
// Needs the FP16 tensor cores of sm_80, so older cards compile an empty module and keep the library kernels.
#if TF_HAS_MMA_SM80
struct EvenParams { int M, N, K, parts, rows1, shape1, rows2, shape2, out; };  // rows1 rows of tiles of shape1, then rows2 of shape2
// What to write: the FP32 sums of each part of K, or FP16 with the bias, or that after the activation. This is an argument and not a
// template, because the instruction cache holds about two such kernels: with one function for every product of a layer the
// loops stay there, and with three functions each launch fetched its code again, 3 to 8 us of a 22 us product on an A10G.
enum { EVEN_PARTS = 0, EVEN_BIAS = 1, EVEN_ACT = 2 };

// The branch in tf_geluf stops the compiler from overlapping neighbouring values, which costs 2 us per FC1 on an A10G.
template <int ACT>
__device__ __forceinline__ float even_act(float x) {
#if !(defined(TF_CUDA_STRICT_IEEE) && TF_CUDA_STRICT_IEEE)
    if constexpr (ACT == 0) {
        const float ax = fminf(fabsf(x) * 0.7071067811865475244f, 6.0f), t = 1.0f / (1.0f + 0.3275911f * ax);
        const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
        return 0.5f * (x + fabsf(x) * (1.0f - poly * __expf(-ax * ax)));
    } else
#endif
    return vit_act_t<ACT>(x);
}

// One tile of 16 * RU rows by 32 * CU columns over columns [k0, k1) of K, for 128 threads. Every warp multiplies RU x CU fragments
// of 16 x 8 and takes 8 * CU of the columns.
template <int RU, int CU>
__device__ __forceinline__ void even_tile(
    __half* sm, const __half* __restrict__ A, const __half* __restrict__ W, const float* __restrict__ bias, void* __restrict__ C,
    int M, int N, int K, int m0, int n0, int k0, int k1, int out)
{
    constexpr int BK = 32, STAGES = 6, STEP = 16;  // K per stage, stages in shared memory, K per multiplication
    constexpr int BM = 16 * RU, BN = 32 * CU, STAGE = (BM + BN) * BK, PIECES = (BM + BN) * (BK / 8);
    constexpr int COPIES = (PIECES + 127) / 128, KP = BK / STEP, PRODUCTS = KP * RU * CU;
    const int tid = (int)threadIdx.x, lane = tid & 31, wc = (tid >> 5) * CU * 8, steps = (k1 - k0) / BK;
    const uint32_t base = tf_smem_u32(sm);
    // Rows that one ldmatrix reads together start in different banks.
    auto place = [&](int piece, int row) { return row * BK + ((piece ^ ((row >> 1) & 3)) << 3); };

    // All addresses are worked out before the loop: one late instruction inside it leaves the tensor cores idle.
    const char* from[COPIES]; uint32_t to[COPIES]; int bytes[COPIES];
    #pragma unroll
    for (int n = 0; n < COPIES; ++n) {
        const int i = n * 128 + tid;
        const int r = i / (BK / 8), c = i % (BK / 8);
        const bool act = r < BM, in = act ? m0 + r < M : n0 + r - BM < N;
        bytes[n] = in ? 16 : 0;  // zeros outside the matrix
        from[n] = (const char*)(act ? A + (size_t)(in ? m0 + r : 0) * K + k0 + c * 8 : W + (size_t)(in ? n0 + r - BM : 0) * K + k0 + c * 8);
        to[n] = base + 2 * (r < BM ? place(c, r) : BM * BK + place(c, r - BM));
    }
    // An odd RU leaves pieces for 64 threads only in the last copy. A predicate keeps the others away without a branch in the loop.
    const int has_last = tid < PIECES - (COPIES - 1) * 128;
    auto copy = [&](int s, int n) {
        if (s >= steps) return;
        const uint32_t d = to[n] + (uint32_t)(s % STAGES) * STAGE * 2;
        const char* q = from[n] + s * BK * 2;
        if (PIECES % 128 != 0 && n == COPIES - 1)
            asm volatile("{ .reg .pred go; setp.ne.s32 go, %3, 0; @go cp.async.cg.shared.global [%0], [%1], 16, %2; }\n"
                         :: "r"(d), "l"(q), "r"(bytes[n]), "r"(has_last));
        else
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(q), "r"(bytes[n]));
    };
    uint32_t at_a[KP][RU], at_w[KP][(CU + 1) / 2];
    #pragma unroll
    for (int k = 0; k < KP; ++k) {
        #pragma unroll
        for (int i = 0; i < RU; ++i) at_a[k][i] = base + 2 * place(2 * k + (lane >> 4), i * 16 + (lane & 15));
        #pragma unroll
        for (int j = 0; j < (CU + 1) / 2; ++j) {
            const bool pair = 2 * j + 1 < CU;
            at_w[k][j] = base + 2 * (BM * BK + place(2 * k + ((lane >> 3) & 1), wc + j * 16 + (pair ? (lane >> 4) * 8 : 0) + (lane & 7)));
        }
    }

    // The sums start at the bias, so the end reads nothing from memory.
    const int col = n0 + wc + (lane & 3) * 2, row = m0 + (lane >> 2);
    float acc[RU][CU][4];
    #pragma unroll
    for (int j = 0; j < CU; ++j) {
        const float2 add = out != EVEN_PARTS && col + j * 8 < N ? *reinterpret_cast<const float2*>(bias + col + j * 8) : make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int i = 0; i < RU; ++i) { acc[i][j][0] = acc[i][j][2] = add.x; acc[i][j][1] = acc[i][j][3] = add.y; }
    }
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        #pragma unroll
        for (int n = 0; n < COPIES; ++n) copy(s, n);
        tf_cp_async_commit();
    }
    for (int s = 0; s < steps; ++s) {
        tf_cp_async_wait_group<STAGES - 2>();
        __syncthreads();
        const uint32_t stage = (uint32_t)(s % STAGES) * STAGE * 2;
        uint32_t a[2][RU][4], w[2][CU + 1][2];
        auto take = [&](int k) {
            #pragma unroll
            for (int i = 0; i < RU; ++i)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[k & 1][i][0]), "=r"(a[k & 1][i][1]), "=r"(a[k & 1][i][2]), "=r"(a[k & 1][i][3]) : "r"(at_a[k][i] + stage));
            #pragma unroll
            for (int j = 0; j < CU / 2; ++j)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(w[k & 1][2 * j][0]), "=r"(w[k & 1][2 * j][1]), "=r"(w[k & 1][2 * j + 1][0]), "=r"(w[k & 1][2 * j + 1][1])
                             : "r"(at_w[k][j] + stage));
            if constexpr ((CU & 1) != 0)
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(w[k & 1][CU - 1][0]), "=r"(w[k & 1][CU - 1][1]) : "r"(at_w[k][CU / 2] + stage));
        };
        take(0);
        #pragma unroll
        for (int k = 0; k < KP; ++k) {
            if (k + 1 < KP) take(k + 1);
            #pragma unroll
            for (int i = 0; i < RU; ++i)
                #pragma unroll
                for (int j = 0; j < CU; ++j) {
                    float* c = acc[i][j];
                    tf_mma_m16n8k16_f16_f32(c[0], c[1], c[2], c[3], a[k & 1][i][0], a[k & 1][i][1], a[k & 1][i][2], a[k & 1][i][3],
                                            w[k & 1][j][0], w[k & 1][j][1], c[0], c[1], c[2], c[3]);
                    // The copies of a later stage go out between the products, so they never fill the load queue at once.
                    const int m = k * RU * CU + i * CU + j;
                    if ((m + 1) * COPIES / PRODUCTS != m * COPIES / PRODUCTS) copy(s + STAGES - 1, m * COPIES / PRODUCTS);
                }
        }
        tf_cp_async_commit();
    }
    // One group of 16 rows per pass, and the sums move down through the registers, so the activation is in the code once and not RU times.
    for (int i = 0; i < RU; ++i) {
        if (out == EVEN_ACT) {
            #pragma unroll
            for (int z = 0; z < CU * 4; ++z) ((float*)acc)[z] = even_act<VIT_EVEN_GEMM>(((float*)acc)[z]);
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = row + i * 16 + h * 8;
            if (r >= M) continue;
            const size_t at = (size_t)r * N + col;
            #pragma unroll
            for (int j = 0; j < CU; ++j) {
                if (col + j * 8 >= N) continue;
                const float x = acc[0][j][2 * h], y = acc[0][j][2 * h + 1];
                if (out == EVEN_PARTS) *reinterpret_cast<float2*>((float*)C + at + j * 8) = make_float2(x, y);
                else *reinterpret_cast<uint32_t*>((__half*)C + at + j * 8) = pack_f2_h2(x, y);
            }
        }
        #pragma unroll
        for (int z = 0; z < (RU - 1) * CU * 4; ++z) ((float*)acc)[z] = ((float*)acc)[z + CU * 4];
    }
}

// Two functions, because one more large shape makes the compiler spend the registers differently and slows the small ones by 5%.
#define EVEN_SHAPE(RU, CU) case RU * 16 + CU: even_tile<RU, CU>(sm, A, W, bias, to, p.M, p.N, p.K, m0, n0, k0, k0 + len, p.out); break;
#define EVEN_KERNEL(NAME, SHAPES) \
extern "C" __global__ __launch_bounds__(128, 1) void NAME( \
    const __half* __restrict__ A, const __half* __restrict__ W, const float* __restrict__ bias, void* __restrict__ C, EvenParams p) \
{ \
    extern __shared__ __align__(16) __half sm[]; \
    const int h1 = p.shape1 >> 4, w1 = (p.shape1 & 15) * 32, h2 = p.shape2 >> 4, w2 = (p.shape2 & 15) * 32; \
    const int cols1 = (p.N + w1 - 1) / w1, cols2 = (p.N + w2 - 1) / w2, tiles1 = p.rows1 * cols1, tiles = tiles1 + p.rows2 * cols2; \
    const int part = (int)blockIdx.x / tiles, len = p.K / p.parts, k0 = part * len; \
    int b = (int)blockIdx.x % tiles; \
    const bool first = b < tiles1; \
    if (!first) b -= tiles1; \
    const int m0 = 16 * (first ? b / cols1 * h1 : p.rows1 * h1 + b / cols2 * h2), n0 = first ? b % cols1 * w1 : b % cols2 * w2; \
    void* to = part ? (void*)((float*)C + (size_t)part * p.M * p.N) : C; \
    switch (first ? p.shape1 : p.shape2) { SHAPES } \
}
EVEN_KERNEL(vit_even_gemm, EVEN_SHAPE(4, 4) EVEN_SHAPE(5, 3) EVEN_SHAPE(4, 3) EVEN_SHAPE(4, 2) EVEN_SHAPE(3, 4) EVEN_SHAPE(3, 2) EVEN_SHAPE(2, 4))
EVEN_KERNEL(vit_even_gemm_tall, EVEN_SHAPE(6, 5) EVEN_SHAPE(5, 5) EVEN_SHAPE(6, 4) EVEN_SHAPE(5, 4) EVEN_SHAPE(6, 3))
#undef EVEN_KERNEL
#undef EVEN_SHAPE

// Products with many more tiles than cores, 64 x 64 each. The stages are short, so three blocks fit on a core and more warps are
// ready while others wait for their operands. Bands of rows follow each other in z: blocks start with x first, so every group of
// columns would otherwise read activations that do not fit in L2 from DRAM again.
extern "C" __global__ __launch_bounds__(128, 3) void vit_even_gemm_fine(
    const __half* __restrict__ A, const __half* __restrict__ W, const float* __restrict__ bias, __half* __restrict__ C, EvenParams p)
{
    constexpr int T = 64, BK = 32, STAGES = 3, STAGE = 2 * T * BK;  // rows and columns of a tile, K per stage
    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31, steps = p.K / BK;
    const int m0 = ((int)blockIdx.z * (int)gridDim.x + (int)blockIdx.x) * T, n0 = (int)blockIdx.y * T;
    if (m0 >= p.M) return;
    const int turn = (int)blockIdx.y % steps;  // neighbours start at other columns of K, so they do not all wait for the same lines
    // The stages, later the sums of the finished tile. Behind them the bias, which comes in while the sums are formed.
    __shared__ __align__(16) __half stages[STAGES * STAGE + 2 * T];
    static_assert(T * T * 4 <= STAGES * STAGE * 2, "sums");
    const uint32_t base = tf_smem_u32(stages);
    auto copy = [&](uint32_t to, const void* from, bool in) {  // zeros outside the matrix
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(to), "l"(from), "r"(in ? 16 : 0) : "memory");
    };
    // Eight rows that one ldmatrix reads together lie in different banks.
    auto place = [](int piece, int r) { return r * BK + ((piece ^ ((r >> 1) & 3)) << 3); };
    auto load = [&](int s) {
        if (s < steps) {
            const uint32_t to = base + 2 * (s % STAGES) * STAGE;
            const int at = (s + turn < steps ? s + turn : s + turn - steps) * BK + (tid & 3) * 8;
            #pragma unroll
            for (int i = 0; i < 2 * T / 32; ++i) {
                const int r = (tid >> 2) + (i & 1) * 32;
                const bool act = i < 2, in = act ? m0 + r < p.M : n0 + r < p.N;
                copy(to + 2 * ((act ? 0 : T * BK) + place(tid & 3, r)), (act ? A + (size_t)(in ? m0 + r : 0) * p.K : W + (size_t)(in ? n0 + r : 0) * p.K) + at, in);
            }
        }
        tf_cp_async_commit();
    };
    if (tid < T / 4) copy(base + 2 * STAGES * STAGE + tid * 16, bias + (n0 + tid * 4 < p.N ? n0 + tid * 4 : 0), n0 + tid * 4 < p.N);

    const int wm = (wid >> 1) * 32, wn = (wid & 1) * 32;  // each warp has 32 rows and 32 columns
    float acc[2][4][4];
    #pragma unroll
    for (int z = 0; z < 32; ++z) ((float*)acc)[z] = 0.0f;
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) load(s);
    for (int s = 0; s < steps; ++s) {
        tf_cp_async_wait_group<STAGES - 2>();
        __syncthreads();
        load(s + STAGES - 1);
        const uint32_t stage = base + 2 * (s % STAGES) * STAGE;
        #pragma unroll
        for (int k = 0; k < BK / 16; ++k) {
            uint32_t a[2][4], w[4];
            auto take = [&](uint32_t* x, int row, int piece) {
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(stage + 2 * (row / T * T * BK + place(piece, row % T))) : "memory");
            };
            #pragma unroll
            for (int i = 0; i < 2; ++i) take(a[i], wm + i * 16 + (lane & 15), 2 * k + (lane >> 4));
            #pragma unroll
            for (int j = 0; j < 4; j += 2) {
                take(w, T + wn + (j + (lane >> 4)) * 8 + (lane & 7), 2 * k + ((lane >> 3) & 1));
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float* c = acc[i][j + h];
                        tf_mma_m16n8k16_f16_f32(c[0], c[1], c[2], c[3], a[i][0], a[i][1], a[i][2], a[i][3], w[2 * h], w[2 * h + 1], c[0], c[1], c[2], c[3]);
                    }
            }
        }
    }
    // The sums go through shared memory, so the activation is in the code once.
    tf_cp_async_wait_group<0>();
    __syncthreads();
    float* sums = reinterpret_cast<float*>(stages);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            *reinterpret_cast<float2*>(sums + (wm + i * 8 + (lane >> 2)) * T + wn + j * 8 + (lane & 3) * 2) = make_float2(acc[i >> 1][j][(i & 1) * 2], acc[i >> 1][j][(i & 1) * 2 + 1]);
    __syncthreads();
    const float4* add = reinterpret_cast<const float4*>(stages + STAGES * STAGE);
    for (int e = tid; e < T * T / 4; e += 128) {
        const int r = m0 + (e >> 4), c = n0 + (e & 15) * 4;
        if (r >= p.M || c >= p.N) continue;
        float4 v = reinterpret_cast<const float4*>(sums)[e];
        const float4 b = add[e & 15];
        v = make_float4(v.x + b.x, v.y + b.y, v.z + b.z, v.w + b.w);
        if (p.out == EVEN_ACT) v = make_float4(even_act<VIT_EVEN_GEMM>(v.x), even_act<VIT_EVEN_GEMM>(v.y), even_act<VIT_EVEN_GEMM>(v.z), even_act<VIT_EVEN_GEMM>(v.w));
        *reinterpret_cast<uint2*>(C + (size_t)r * p.N + c) = make_uint2(pack_f2_h2(v.x, v.y), pack_f2_h2(v.z, v.w));
    }
}
#endif
#else  // VIT_EVEN_GEMM

// =========================================================================
// 0. Standard FP32 LayerNorm (-> FP16 and In-Place FP32)
// =========================================================================
extern "C" __global__ void layernorm_f32_to_f16(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ y,
    NormParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    int D4 = p.D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)row * p.D);
    uint2* y4 = reinterpret_cast<uint2*>(y + (size_t)row * p.D);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = reinterpret_cast<const float4*>(b);

    const float shift = x4[0].x;
    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = x4[i];
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        float4 z = make_float4(v.x - shift, v.y - shift, v.z - shift, v.w - shift);
        sum += z.x + z.y + z.z + z.w;
        sum2 += z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
    }
    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / (float)p.D;
        float var = fmaxf(ts2 / (float)p.D - mean * mean, 0.0f);
        s_mean = mean;
        s_inv = rsqrtf(var + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    float neg_mean_inv = -mean * inv;
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : x4[i];
        idx++;
        float4 ww = w4[i], bb = b4[i];
        float4 o = make_float4(
            fmaf(v.x - shift, inv, neg_mean_inv) * ww.x + bb.x,
            fmaf(v.y - shift, inv, neg_mean_inv) * ww.y + bb.y,
            fmaf(v.z - shift, inv, neg_mean_inv) * ww.z + bb.z,
            fmaf(v.w - shift, inv, neg_mean_inv) * ww.w + bb.w);
        y4[i] = float4_to_half4_u2(o);
    }
}

extern "C" __global__ void layernorm_f32_inplace(
    float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    NormParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    int D4 = p.D >> 2;
    float4* x4 = reinterpret_cast<float4*>(x + (size_t)row * p.D);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = reinterpret_cast<const float4*>(b);

    const float shift = x4[0].x;
    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = x4[i];
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        float4 z = make_float4(v.x - shift, v.y - shift, v.z - shift, v.w - shift);
        sum += z.x + z.y + z.z + z.w;
        sum2 += z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
    }
    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / (float)p.D;
        float var = fmaxf(ts2 / (float)p.D - mean * mean, 0.0f);
        s_mean = mean;
        s_inv = rsqrtf(var + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    float neg_mean_inv = -mean * inv;
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : x4[i];
        idx++;
        float4 ww = w4[i], bb = b4[i];
        x4[i] = make_float4(
            fmaf(v.x - shift, inv, neg_mean_inv) * ww.x + bb.x,
            fmaf(v.y - shift, inv, neg_mean_inv) * ww.y + bb.y,
            fmaf(v.z - shift, inv, neg_mean_inv) * ww.z + bb.z,
            fmaf(v.w - shift, inv, neg_mean_inv) * ww.w + bb.w);
    }
}

extern "C" __global__ void layernorm_f32_inp_and_f16(
    float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ y,
    NormParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    int D4 = p.D >> 2;
    float4* x4 = reinterpret_cast<float4*>(x + (size_t)row * p.D);
    uint2* y4 = reinterpret_cast<uint2*>(y + (size_t)row * p.D);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = reinterpret_cast<const float4*>(b);

    const float shift = x4[0].x;
    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = x4[i];
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        float4 z = make_float4(v.x - shift, v.y - shift, v.z - shift, v.w - shift);
        sum += z.x + z.y + z.z + z.w;
        sum2 += z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
    }
    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / (float)p.D;
        float var = fmaxf(ts2 / (float)p.D - mean * mean, 0.0f);
        s_mean = mean;
        s_inv = rsqrtf(var + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    float neg_mean_inv = -mean * inv;
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : x4[i];
        idx++;
        float4 ww = w4[i], bb = b4[i];
        float4 o = make_float4(
            fmaf(v.x - shift, inv, neg_mean_inv) * ww.x + bb.x,
            fmaf(v.y - shift, inv, neg_mean_inv) * ww.y + bb.y,
            fmaf(v.z - shift, inv, neg_mean_inv) * ww.z + bb.z,
            fmaf(v.w - shift, inv, neg_mean_inv) * ww.w + bb.w);
        x4[i] = o;
        y4[i] = float4_to_half4_u2(o);
    }
}

// =========================================================================
// 1. Patch Extraction Kernels
//    The ViT engine keeps its pixels in FP32: later blocks can amplify a rounding of the input.
// =========================================================================
template <typename SrcT, typename DstT>
__device__ __forceinline__ void vit_nchw_to_patches(
    const SrcT* __restrict__ pixels,
    DstT* __restrict__ patches,
    PatchExtractParams p)
{
    int k = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int np = p.H_p * p.W_p;
    if (k >= p.K_pad || row >= p.B * np) return;
    if (k >= p.K_raw) {
        patches[(size_t)row * p.K_pad + k] = DstT(0.0f);
        return;
    }
    int b = row / np;
    int rem_p = row - b * np;
    int py = rem_p / p.W_p;
    int px = rem_p - py * p.W_p;

    int pp = p.P * p.P;
    int c = k / pp;
    int rem_k = k - c * pp;
    int ky = rem_k / p.P;
    int kx = rem_k - ky * p.P;

    int y = py * p.P + ky - p.pad;
    int x = px * p.P + kx - p.pad;
    bool inside = y >= 0 && y < p.H && x >= 0 && x < p.W;
    patches[(size_t)row * p.K_pad + k] = inside
        ? static_cast<DstT>(pixels[(((size_t)b * 3 + c) * p.H + y) * p.W + x])
        : DstT(0.0f);
}

extern "C" __global__ void vit_nchw_to_patches_f32(const float* px, float* out, PatchExtractParams p) { vit_nchw_to_patches<float, float>(px, out, p); }
extern "C" __global__ void vit_nchw_f16_to_patches_f32(const __half* px, float* out, PatchExtractParams p) { vit_nchw_to_patches<__half, float>(px, out, p); }
// The vision tower of Idefics3 loads this one.
extern "C" __global__ void vit_nchw_to_patches_f16(const float* px, __half* out, PatchExtractParams p) { vit_nchw_to_patches<float, __half>(px, out, p); }
extern "C" __global__ void vit_nchw_f16_to_patches_f16(const __half* px, __half* out, PatchExtractParams p) { vit_nchw_to_patches<__half, __half>(px, out, p); }

extern "C" __global__ void vit_rgb_u8_to_patches_f32(
    const uint8_t* __restrict__ rgb,
    float* __restrict__ patches,
    PatchExtractParams p)
{
    int k = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int np = p.H_p * p.W_p;
    if (k >= p.K_pad || row >= p.B * np) return;
    if (k >= p.K_raw) {
        patches[(size_t)row * p.K_pad + k] = 0.0f;
        return;
    }
    int b = row / np;
    int rem_p = row - b * np;
    int py = rem_p / p.W_p;
    int px = rem_p - py * p.W_p;

    int pp = p.P * p.P;
    int c = k / pp;
    int rem_k = k - c * pp;
    int ky = rem_k / p.P;
    int kx = rem_k - ky * p.P;

    int y = py * p.P + ky - p.pad;
    int x = px * p.P + kx - p.pad;
    if (y < 0 || y >= p.H || x < 0 || x >= p.W) {  // zero padding of the normalized image
        patches[(size_t)row * p.K_pad + k] = 0.0f;
        return;
    }

    float v;
    const uint8_t* img = rgb + (size_t)b * (size_t)p.H_in * (size_t)p.W_in * 3;
    if (p.H_in == p.H && p.W_in == p.W) {
        v = (float)img[((size_t)y * p.W + x) * 3 + c] * (1.0f / 255.0f);
    } else {
        float sy = ((float)y + 0.5f) * ((float)p.H_in / (float)p.H) - 0.5f;
        float sx = ((float)x + 0.5f) * ((float)p.W_in / (float)p.W) - 0.5f;
        int y0 = max(0, min((int)floorf(sy), p.H_in - 1));
        int x0 = max(0, min((int)floorf(sx), p.W_in - 1));
        int y1 = min(y0 + 1, p.H_in - 1);
        int x1 = min(x0 + 1, p.W_in - 1);
        float wy = clampf(sy - (float)y0, 0.0f, 1.0f);
        float wx = clampf(sx - (float)x0, 0.0f, 1.0f);
        float v00 = (float)img[((size_t)y0 * p.W_in + x0) * 3 + c];
        float v01 = (float)img[((size_t)y0 * p.W_in + x1) * 3 + c];
        float v10 = (float)img[((size_t)y1 * p.W_in + x0) * 3 + c];
        float v11 = (float)img[((size_t)y1 * p.W_in + x1) * 3 + c];
        float top = v00 + wx * (v01 - v00);
        float bot = v10 + wx * (v11 - v10);
        v = (top + wy * (bot - top)) * (1.0f / 255.0f);
    }
    float mean = (c == 0) ? p.mean0 : ((c == 1) ? p.mean1 : p.mean2);
    float invs = (c == 0) ? p.inv_std0 : ((c == 1) ? p.inv_std1 : p.inv_std2);
    patches[(size_t)row * p.K_pad + k] = (v - mean) * invs;
}

// =========================================================================
// 2. Exact PyTorch Bicubic Position Embedding Interpolation (a = -0.75)
// =========================================================================
__device__ __forceinline__ float keys_cubic(float x) {
    float ax = fabsf(x);
    constexpr float a = -0.75f;
    if (ax <= 1.0f) {
        return ((a + 2.0f) * ax - (a + 3.0f)) * ax * ax + 1.0f;
    } else if (ax < 2.0f) {
        return (((a * ax - 5.0f * a) * ax + 8.0f * a) * ax - 4.0f * a);
    }
    return 0.0f;
}

extern "C" __global__ void vit_interp_pos_embed_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    PosInterpParams p)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int tok = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int total_tok = p.has_cls + p.dst_h * p.dst_w;
    if (d >= p.D || tok >= total_tok) return;

    if (p.has_cls && tok == 0) {
        dst[d] = src[d];
        return;
    }
    int p_idx = tok - p.has_cls;
    int oy = p_idx / p.dst_w;
    int ox = p_idx - oy * p.dst_w;

    float iy = ((float)oy + 0.5f) * ((float)p.base_h / (float)p.dst_h) - 0.5f;
    float ix = ((float)ox + 0.5f) * ((float)p.base_w / (float)p.dst_w) - 0.5f;
    int y0 = (int)floorf(iy);
    int x0 = (int)floorf(ix);

    float wy[4], wx[4];
    int ys[4], xs[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int off = k - 1;
        wy[k] = keys_cubic(iy - (float)(y0 + off));
        wx[k] = keys_cubic(ix - (float)(x0 + off));
        ys[k] = max(0, min(y0 + off, p.base_h - 1));
        xs[k] = max(0, min(x0 + off, p.base_w - 1));
    }

    const float* patch_src = src + (size_t)p.has_cls * p.D;
    float acc = 0.0f;
    #pragma unroll
    for (int ky = 0; ky < 4; ++ky) {
        float row_acc = 0.0f;
        int row_off = ys[ky] * p.base_w;
        #pragma unroll
        for (int kx = 0; kx < 4; ++kx) {
            row_acc += wx[kx] * patch_src[(size_t)(row_off + xs[kx]) * p.D + d];
        }
        acc += wy[ky] * row_acc;
    }
    dst[(size_t)tok * p.D + d] = acc;
}

// =========================================================================
// 3. Embed Assembly: [CLS?] + [REGISTERS?] + (patch_proj + patch_bias?) + pos_embed? -> b_res
// =========================================================================
// `patch_proj` holds the FP32 sums of that many parts of K.
__device__ __forceinline__ void vit_embed_assemble_impl(
    const float* __restrict__ patch_proj,
    const float* __restrict__ patch_bias,
    const float* __restrict__ cls_token,
    const float* __restrict__ reg_tokens,
    const float* __restrict__ pos_embed,
    float* __restrict__ out_res,
    EmbedAssembleParams p, int parts)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d >= p.D || row >= p.B * p.S) return;

    int b = row / p.S;
    int s = row - b * p.S;
    int num_prefix = p.has_cls + p.num_regs;
    float v;
    if (p.has_cls && s == 0) {
        v = cls_token[d];
    } else if (s < num_prefix) {
        v = reg_tokens[(size_t)(s - p.has_cls) * p.D + d];
    } else {
        int pidx = b * p.N_p + (s - num_prefix);
        v = patch_proj[(size_t)pidx * p.D + d];
        for (int k = 1; k < parts; ++k) v += patch_proj[((size_t)k * p.B * p.N_p + pidx) * p.D + d];
        if (p.has_patch_bias) v += patch_bias[d];
    }
    if (p.has_pos_embed) v += pos_embed[(size_t)s * p.D + d];
    out_res[(size_t)row * p.D + d] = v;
}
extern "C" __global__ void vit_embed_assemble_f32(const float* x, const float* xb, const float* cls, const float* reg, const float* pos, float* out,
                                                  EmbedAssembleParams p) { vit_embed_assemble_impl(x, xb, cls, reg, pos, out, p, 1); }
extern "C" __global__ void vit_embed_assemble_parts(const float* x, const float* xb, const float* cls, const float* reg, const float* pos, float* out,
                                                    EmbedAssembleParams p, int parts) { vit_embed_assemble_impl(x, xb, cls, reg, pos, out, p, parts); }

// =========================================================================
// 4. Tensor-core FlashAttention-2 for one head width, a multiple of 8 up to 128
//    The engine compiles this file with the head width of its model.
// =========================================================================
#if TF_HAS_MMA_SM75 && defined(VIT_HEAD_DIM)
// Four warps take 16 queries each and share one tile of 32 keys and values. The queries, scores,
// probabilities and results stay in registers. QKV already contains its bias.
// With `lens`, sequence b has only lens[b] keys: the tokens after them are padding that no token looks at.
template <bool CAUSAL>
__device__ __forceinline__ void vit_flash_attn_impl(
    const __half* __restrict__ QKV,
    __half* __restrict__ Out,
    ViTAttnParams p,
    const int* __restrict__ lens = nullptr)
{
    constexpr int DH = VIT_HEAD_DIM;
    constexpr int KC = (DH + 15) / 16;       // MMA steps over the channels of Q and K
    constexpr int VC = DH / 8;               // result fragments of 16 x 8
#ifdef VIT_FA_BK
    constexpr int BK = VIT_FA_BK;
#elif TF_HAS_MMA_SM80
    // BK=32 with 2-stage cp.async uses 18 KB SMEM (vs 36 KB for BK=64), quadrupling
    // SM occupancy on Ampere/Ada (sm_86/sm_89) and halving score register pressure.
    constexpr int BK = 32;
#else
    constexpr int BK = (DH == 64) ? 64 : 32;
#endif
    constexpr int NT = BK / 8;
    constexpr int STRIDE = KC * 16 + 8;      // eight spare values per row avoid ldmatrix bank conflicts
    const int b = (int)blockIdx.z, h = (int)blockIdx.y;
    const int tid = (int)threadIdx.x, lane = tid & 31;
    const int D = p.H * DH, pitch = 3 * D;
    const int row = (int)blockIdx.x * 64 + (tid >> 5) * 16;
    const int keys = lens ? min(p.S, lens[b]) : p.S;
    const int k_limit = CAUSAL ? min(keys, (int)blockIdx.x * 64 + 64) : keys;
    const __half* q = QKV + (size_t)b * p.S * pitch + h * DH;
    const __half* k = q + D;
    const __half* v = k + D;

    // One A fragment covers rows r and r + 8 and two channels per thread.
    const int rows[2] = { row + (lane >> 2), row + (lane >> 2) + 8 };
    const int pair = (lane & 3) * 2;
    uint32_t qf[KC][4];
    #pragma unroll
    for (int d = 0; d < KC; ++d) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = rows[i & 1], c = d * 16 + (i >> 1) * 8 + pair;
            qf[d][i] = (r < p.S && c < DH) ? *reinterpret_cast<const uint32_t*>(q + (size_t)r * pitch + c) : 0u;
        }
    }

    // Ampere+ overlaps the next K/V tile via 2-stage cp.async; Turing (sm_75) uses single-buffered SMEM
    // to double SM occupancy (18 KB for BK=64, Dh=64) since cp.async is synchronous on sm_75.
#if TF_HAS_MMA_SM80
    constexpr int STAGES = 2;
#else
    constexpr int STAGES = 1;
#endif
    __shared__ __align__(16) __half tiles[STAGES][2][BK * STRIDE];
    if constexpr (DH % 16 != 0) {
        // The last K step reads eight columns past the head. Zeros keep NaN bit patterns out of the scores.
        for (int i = 0; i < STAGES; ++i) {
            for (int r = (tid >> 2); r < BK; r += 32)
                *reinterpret_cast<uint32_t*>(tiles[i][0] + r * STRIDE + DH + pair) = 0u;
        }
    }
    const auto fetch = [&](int k0) {
        const int slot = (STAGES == 2) ? ((k0 / BK) & 1) : 0;
        #pragma unroll
        for (int i = tid; i < BK * VC; i += 128) {
            const int r = i / VC, c = (i % VC) * 8;
            const size_t src = (size_t)(k0 + r) * pitch + c;
            tf_cp_async_16_zero(tiles[slot][0] + r * STRIDE + c, k + src, k0 + r < k_limit);
            tf_cp_async_16_zero(tiles[slot][1] + r * STRIDE + c, v + src, k0 + r < k_limit);
        }
        tf_cp_async_commit();
    };
#if TF_HAS_MMA_SM80
    fetch(0);
#endif
    const int k4_at = ((lane & 7) + ((lane >> 4) * 8)) * STRIDE + ((lane >> 3) & 1) * 8;
    const int v_at = (lane & 15) * STRIDE;
    const int v4_at = (lane & 15) * STRIDE + (lane >> 4) * 8;
    const float scale = p.scale * 1.4426950408889634f;  // the softmax works in base two
    float acc[VC][4] = {};
    float top[2] = { -INFINITY, -INFINITY }, denom[2] = { 0.0f, 0.0f };

    for (int k0 = 0; k0 < k_limit; k0 += BK) {
        const int count = min(BK, k_limit - k0);
        const bool full_tile = !CAUSAL && (count == BK);
#if TF_HAS_MMA_SM80
        const __half *sK = tiles[(k0 / BK) & 1][0], *sV = tiles[(k0 / BK) & 1][1];
        if (k0 + BK < k_limit) {
            fetch(k0 + BK);
            tf_cp_async_wait_group<1>();
        } else {
            tf_cp_async_wait_all();
        }
#else
        const __half *sK = tiles[0][0], *sV = tiles[0][1];
        fetch(k0);
#endif
        __syncthreads();

        float s[NT][4] = {};
        #pragma unroll
        for (int d = 0; d < KC; ++d) {
            #pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                uint32_t b0, b1, b2, b3;
                tf_ldmatrix_x4(b0, b1, b2, b3, sK + np * 16 * STRIDE + d * 16 + k4_at);
                mma_m16n8k16_f32_f16(s[2 * np][0], s[2 * np][1], s[2 * np][2], s[2 * np][3],
                                     qf[d][0], qf[d][1], qf[d][2], qf[d][3], b0, b1,
                                     s[2 * np][0], s[2 * np][1], s[2 * np][2], s[2 * np][3]);
                mma_m16n8k16_f32_f16(s[2 * np + 1][0], s[2 * np + 1][1], s[2 * np + 1][2], s[2 * np + 1][3],
                                     qf[d][0], qf[d][1], qf[d][2], qf[d][3], b2, b3,
                                     s[2 * np + 1][0], s[2 * np + 1][1], s[2 * np + 1][2], s[2 * np + 1][3]);
            }
        }
        if (!full_tile) {
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int k_local = n * 8 + pair + (i & 1);
                    bool ok = (k_local < count);
                    if constexpr (CAUSAL) ok = ok && (k0 + k_local <= rows[i >> 1]);
                    if (!ok) s[n][i] = -INFINITY;
                }
            }
        }

        // Update row maxes and rescale running accumulators once per BK tile (scale stays in FP32).
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m_raw = -INFINITY;
            #pragma unroll
            for (int n = 0; n < NT; ++n) m_raw = fmaxf(m_raw, fmaxf(s[n][2 * r], s[n][2 * r + 1]));
            m_raw = fmaxf(m_raw, __shfl_xor_sync(0xffffffffu, m_raw, 1));
            m_raw = fmaxf(m_raw, __shfl_xor_sync(0xffffffffu, m_raw, 2));
            const float m = (m_raw > -INFINITY) ? (m_raw * scale) : -INFINITY;
            if (m > top[r]) {
                const float shrink = (top[r] > -INFINITY) ? tf_ex2_ftz(top[r] - m) : 0.0f;
                #pragma unroll
                for (int j = 0; j < VC; ++j) { acc[j][2 * r] *= shrink; acc[j][2 * r + 1] *= shrink; }
                denom[r] *= shrink;
                top[r] = m;
            }
        }

        // Compute probabilities and P@V in chunks of 32 keys (overlaps SFU ex2 with MMA and bounds register pressure).
        constexpr int CHUNKS = BK / 32;
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma unroll
        for (int ch = 0; ch < CHUNKS; ++ch) {
            uint32_t prob[2][4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int ni = ch * 4 + n;
                const float s0 = s[ni][0], s1 = s[ni][1], s2 = s[ni][2], s3 = s[ni][3];
                const float p0 = (s0 > -INFINITY) ? tf_ex2_ftz(fmaf(s0, scale, -top[0])) : 0.0f;
                const float p1 = (s1 > -INFINITY) ? tf_ex2_ftz(fmaf(s1, scale, -top[0])) : 0.0f;
                const float p2 = (s2 > -INFINITY) ? tf_ex2_ftz(fmaf(s2, scale, -top[1])) : 0.0f;
                const float p3 = (s3 > -INFINITY) ? tf_ex2_ftz(fmaf(s3, scale, -top[1])) : 0.0f;
                sum0 += p0 + p1;
                sum1 += p2 + p3;
                prob[n >> 1][(n & 1) * 2 + 0] = pack_f2_h2(p0, p1);
                prob[n >> 1][(n & 1) * 2 + 1] = pack_f2_h2(p2, p3);
            }
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int v_row_base = (ch * 2 + t) * 16;
                if constexpr ((VC & 1) == 0) {
                    #pragma unroll
                    for (int jp = 0; jp < VC / 2; ++jp) {
                        uint32_t b0, b1, b2, b3;
                        tf_ldmatrix_x4_trans(b0, b1, b2, b3, sV + v_row_base * STRIDE + jp * 16 + v4_at);
                        mma_m16n8k16_f32_f16(acc[2 * jp][0], acc[2 * jp][1], acc[2 * jp][2], acc[2 * jp][3],
                                             prob[t][0], prob[t][1], prob[t][2], prob[t][3], b0, b1,
                                             acc[2 * jp][0], acc[2 * jp][1], acc[2 * jp][2], acc[2 * jp][3]);
                        mma_m16n8k16_f32_f16(acc[2 * jp + 1][0], acc[2 * jp + 1][1], acc[2 * jp + 1][2], acc[2 * jp + 1][3],
                                             prob[t][0], prob[t][1], prob[t][2], prob[t][3], b2, b3,
                                             acc[2 * jp + 1][0], acc[2 * jp + 1][1], acc[2 * jp + 1][2], acc[2 * jp + 1][3]);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < VC; ++j) {
                        uint32_t b0, b1;
                        ldmatrix_x2_trans(b0, b1, sV + v_row_base * STRIDE + j * 8 + v_at);
                        mma_m16n8k16_f32_f16(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                             prob[t][0], prob[t][1], prob[t][2], prob[t][3], b0, b1,
                                             acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
                    }
                }
            }
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        denom[0] += sum0;
        denom[1] += sum1;
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (rows[r] >= p.S) continue;
        __half* dst = Out + ((size_t)b * p.S + rows[r]) * D + h * DH + pair;
        const float inv = 1.0f / fmaxf(denom[r], 1e-20f);
        #pragma unroll
        for (int j = 0; j < VC; ++j)
            *reinterpret_cast<uint32_t*>(dst + j * 8) = pack_f2_h2(acc[j][2 * r] * inv, acc[j][2 * r + 1] * inv);
    }
}

#if TF_HAS_MMA_SM80
#define VIT_FA_MIN_BLOCKS 4
#else
#define VIT_FA_MIN_BLOCKS 3
#endif
extern "C" __global__ __launch_bounds__(128, VIT_FA_MIN_BLOCKS) void vit_flash_attn(const __half* __restrict__ QKV, __half* __restrict__ Out, ViTAttnParams p) {
    vit_flash_attn_impl<false>(QKV, Out, p);
}

extern "C" __global__ __launch_bounds__(128, VIT_FA_MIN_BLOCKS) void vit_flash_attn_causal(const __half* __restrict__ QKV, __half* __restrict__ Out, ViTAttnParams p) {
    vit_flash_attn_impl<true>(QKV, Out, p);
}

extern "C" __global__ __launch_bounds__(128, VIT_FA_MIN_BLOCKS) void vit_flash_attn_causal_lens(const __half* __restrict__ QKV, __half* __restrict__ Out, ViTAttnParams p, const int* __restrict__ lens) {
    vit_flash_attn_impl<true>(QKV, Out, p, lens);
}
#elif TF_HAS_MMA_SM75
// Idefics3 compiles this file without a head width. Its tower has 64-wide heads and this kernel adds the bias.
extern "C" __global__ void vit_flash_attn2_hd64(
    const __half* __restrict__ QKV,
    const float* __restrict__ qkv_bias,
    __half* __restrict__ Out,
    ViTAttnParams p)
{
    int b  = (int)blockIdx.z;
    int h  = (int)blockIdx.y;
    int q0 = (int)blockIdx.x * 64;
    if (b >= p.B || h >= p.H || q0 >= p.S) return;

    int tid    = (int)threadIdx.x; // 0..127 (4 warps)
    int warp   = tid >> 5;         // 0..3 (each warp owns 16 query rows!)
    int lane   = tid & 31;
    int grp    = lane >> 2;        // 0..7
    int t_grp  = lane & 3;         // 0..3

    int S = p.S;
    int D = p.H * 64;
    int stride_qkv = 3 * D;
    int h_off = h * 64;
    size_t b_qkv_base = (size_t)b * (size_t)S * (size_t)stride_qkv;
    size_t b_out_base = (size_t)b * (size_t)S * (size_t)D;

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale = p.scale * LOG2E;

    // 1. Load Q directly into MMA A-fragments q_reg[4][4] (ZERO smem, ZERO barrier!)
    int gq0 = q0 + warp * 16 + grp;
    int gq1 = gq0 + 8;
    uint32_t q_reg[4][4];
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        int c_lo = kk * 16 + t_grp * 2;
        int c_hi = c_lo + 8;
        float2 bq_lo = *reinterpret_cast<const float2*>(qkv_bias + h_off + c_lo);
        float2 bq_hi = *reinterpret_cast<const float2*>(qkv_bias + h_off + c_hi);
        if (gq0 < S) {
            size_t ro = b_qkv_base + (size_t)gq0 * stride_qkv + h_off;
            float2 q0_lo = __half22float2(*reinterpret_cast<const __half2*>(QKV + ro + c_lo));
            float2 q0_hi = __half22float2(*reinterpret_cast<const __half2*>(QKV + ro + c_hi));
            q_reg[kk][0] = pack_f2_h2((q0_lo.x + bq_lo.x) * q_scale, (q0_lo.y + bq_lo.y) * q_scale);
            q_reg[kk][2] = pack_f2_h2((q0_hi.x + bq_hi.x) * q_scale, (q0_hi.y + bq_hi.y) * q_scale);
        } else {
            q_reg[kk][0] = 0u; q_reg[kk][2] = 0u;
        }
        if (gq1 < S) {
            size_t ro = b_qkv_base + (size_t)gq1 * stride_qkv + h_off;
            float2 q1_lo = __half22float2(*reinterpret_cast<const __half2*>(QKV + ro + c_lo));
            float2 q1_hi = __half22float2(*reinterpret_cast<const __half2*>(QKV + ro + c_hi));
            q_reg[kk][1] = pack_f2_h2((q1_lo.x + bq_lo.x) * q_scale, (q1_lo.y + bq_lo.y) * q_scale);
            q_reg[kk][3] = pack_f2_h2((q1_hi.x + bq_hi.x) * q_scale, (q1_hi.y + bq_hi.y) * q_scale);
        } else {
            q_reg[kk][1] = 0u; q_reg[kk][3] = 0u;
        }
    }

    // Cache K/V bias slice per thread for cooperative loading of sK/sV
    int my_c4 = (tid & 15) << 2;
    int my_r0 = tid >> 4; // 0..7
    float4 bk_loc = *reinterpret_cast<const float4*>(qkv_bias + D + h_off + my_c4);
    float4 bv_loc = *reinterpret_cast<const float4*>(qkv_bias + 2 * D + h_off + my_c4);

    constexpr int K_STRIDE = 72; // +8 half padding -> 16B aligned & bank-conflict-free!
    __shared__ __align__(16) __half sK[32 * K_STRIDE];
    __shared__ __align__(16) __half sV[32 * K_STRIDE];

    float o_acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;
    int k_full_end = (S & ~31);

    // Phase 1 & 2: Mask-free interior tiles (k0 + 32 <= S) — ldmatrix_x2 + ldmatrix_x2_trans + ex2.ftz!
    for (int k0 = 0; k0 < k_full_end; k0 += 32) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int r = my_r0 + step * 8;
            size_t ro = b_qkv_base + (size_t)(k0 + r) * stride_qkv + h_off + my_c4;
            float4 kf = half4_u2_to_float4(tf_ld_cs_u2(QKV + ro + D));
            float4 vf = half4_u2_to_float4(tf_ld_cs_u2(QKV + ro + 2 * D));
            kf.x += bk_loc.x; kf.y += bk_loc.y; kf.z += bk_loc.z; kf.w += bk_loc.w;
            vf.x += bv_loc.x; vf.y += bv_loc.y; vf.z += bv_loc.z; vf.w += bv_loc.w;
            *reinterpret_cast<uint2*>(sK + r * K_STRIDE + my_c4) = float4_to_half4_u2(kf);
            *reinterpret_cast<uint2*>(sV + r * K_STRIDE + my_c4) = float4_to_half4_u2(vf);
        }
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK + (nt * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                mma_m16n8k16_f32_f16(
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
                for (int j = 0; j < 8; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
                l0 *= a0; m0 = mb0;
            }
            if (mb1 > m1) {
                float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
                #pragma unroll
                for (int j = 0; j < 8; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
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
            p_reg[nt >> 1][(nt & 1) * 2 + 0] = pack_f2_h2(p0, p1);
            p_reg[nt >> 1][(nt & 1) * 2 + 1] = pack_f2_h2(p2, p3);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int row_ld = kk * 16 + v_ld_row;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t vb0, vb1;
                ldmatrix_x2_trans(vb0, vb1, sV + row_ld * K_STRIDE + j * 8);
                mma_m16n8k16_f32_f16(
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
            }
        }
        __syncthreads();
    }

    // Phase 3: Boundary tail tile (k_full_end .. S - 1)
    if (k_full_end < S) {
        int k0 = k_full_end;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int r = my_r0 + step * 8;
            int gk = k0 + r;
            uint2 ku = make_uint2(0u, 0u), vu = make_uint2(0u, 0u);
            if (gk < S) {
                size_t ro = b_qkv_base + (size_t)gk * stride_qkv + h_off + my_c4;
                float4 kf = half4_u2_to_float4(tf_ld_cs_u2(QKV + ro + D));
                float4 vf = half4_u2_to_float4(tf_ld_cs_u2(QKV + ro + 2 * D));
                kf.x += bk_loc.x; kf.y += bk_loc.y; kf.z += bk_loc.z; kf.w += bk_loc.w;
                vf.x += bv_loc.x; vf.y += bv_loc.y; vf.z += bv_loc.z; vf.w += bv_loc.w;
                ku = float4_to_half4_u2(kf);
                vu = float4_to_half4_u2(vf);
            }
            *reinterpret_cast<uint2*>(sK + r * K_STRIDE + my_c4) = ku;
            *reinterpret_cast<uint2*>(sV + r * K_STRIDE + my_c4) = vu;
        }
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK + (nt * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                mma_m16n8k16_f32_f16(
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                    q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                    b0, b1,
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
            }
        }

        float mb0 = -INFINITY, mb1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int gk_c0 = k0 + nt * 8 + t_grp * 2;
            if (gk_c0 >= S)     { s_acc[nt][0] = -INFINITY; s_acc[nt][2] = -INFINITY; }
            if (gk_c0 + 1 >= S) { s_acc[nt][1] = -INFINITY; s_acc[nt][3] = -INFINITY; }
            mb0 = fmaxf(mb0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            mb1 = fmaxf(mb1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1)); mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1)); mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        if (m0 == -INFINITY) { m0 = mb0; l0 = 0.0f; }
        else if (mb0 > m0) {
            float a0 = tf_ex2_ftz(fmaxf(m0 - mb0, -115.0f));
            #pragma unroll
            for (int j = 0; j < 8; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
            l0 *= a0; m0 = mb0;
        }
        if (m1 == -INFINITY) { m1 = mb1; l1 = 0.0f; }
        else if (mb1 > m1) {
            float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
            #pragma unroll
            for (int j = 0; j < 8; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
            l1 *= a1; m1 = mb1;
        }

        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int gk_c0 = k0 + nt * 8 + t_grp * 2;
            bool ok0 = (gk_c0 < S), ok1 = (gk_c0 + 1 < S);
            float p0 = (ok0 && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f)) : 0.0f;
            float p1 = (ok1 && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f)) : 0.0f;
            float p2 = (ok0 && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f)) : 0.0f;
            float p3 = (ok1 && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f)) : 0.0f;
            lb0 += p0 + p1; lb1 += p2 + p3;
            p_reg[nt >> 1][(nt & 1) * 2 + 0] = pack_f2_h2(p0, p1);
            p_reg[nt >> 1][(nt & 1) * 2 + 1] = pack_f2_h2(p2, p3);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int row_ld = kk * 16 + v_ld_row;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t vb0, vb1;
                ldmatrix_x2_trans(vb0, vb1, sV + row_ld * K_STRIDE + j * 8);
                mma_m16n8k16_f32_f16(
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
            }
        }
    }

    // 3. Final row normalize in registers & direct half2 store to Out (ZERO smem!)
    float inv_l0 = 1.0f / fmaxf(l0, 1e-20f);
    float inv_l1 = 1.0f / fmaxf(l1, 1e-20f);
    if (gq0 < S) {
        size_t oo = b_out_base + (size_t)gq0 * D + h_off;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            *reinterpret_cast<uint32_t*>(Out + oo + j * 8 + t_grp * 2) =
                pack_f2_h2(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
        }
    }
    if (gq1 < S) {
        size_t oo = b_out_base + (size_t)gq1 * D + h_off;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            *reinterpret_cast<uint32_t*>(Out + oo + j * 8 + t_grp * 2) =
                pack_f2_h2(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
        }
    }
}
#endif

// Generic FlashAttention-2 fallback (arbitrary Dh or pre-Turing SM < 75)
extern "C" __global__ void vit_flash_attn2_generic(
    const __half* __restrict__ QKV,
    const float* __restrict__ qkv_bias,
    __half* __restrict__ Out,
    ViTAttnParams p)
{
    int b = (int)blockIdx.z, h = (int)blockIdx.y, q_row = (int)blockIdx.x;
    if (b >= p.B || h >= p.H || q_row >= p.S) return;
    int lane = (int)threadIdx.x;
    int D = p.H * p.Dh;
    int stride_qkv = 3 * D;
    int h_off = h * p.Dh;
    size_t b_qkv_base = (size_t)b * (size_t)p.S * stride_qkv;

    // Zero-stack shared memory staging (0 B local frame for arbitrary Dh <= 256!)
    __shared__ float s_q[256];
    __shared__ float s_acc[256];
    for (int d = lane; d < p.Dh; d += 32) {
        s_q[d] = (__half2float(QKV[b_qkv_base + (size_t)q_row * stride_qkv + h_off + d]) + qkv_bias[h_off + d]) * p.scale;
        s_acc[d] = 0.0f;
    }

    float m_i = -INFINITY, l_i = 0.0f;
    int j_end = p.is_causal ? (q_row + 1) : p.S;
    for (int j = 0; j < j_end; ++j) {
        size_t row_off = b_qkv_base + (size_t)j * stride_qkv + h_off;
        float dp = 0.0f;
        for (int d = lane; d < p.Dh; d += 32) {
            float kv = __half2float(QKV[row_off + D + d]) + qkv_bias[D + h_off + d];
            dp += s_q[d] * kv;
        }
        float sc = warp_sum(dp);
        float m_new = fmaxf(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : __expf(clampf(m_i - m_new, -80.0f, 0.0f));
        float w = __expf(clampf(sc - m_new, -80.0f, 0.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        for (int d = lane; d < p.Dh; d += 32) {
            float vv = __half2float(QKV[row_off + 2 * D + d]) + qkv_bias[2 * D + h_off + d];
            s_acc[d] = s_acc[d] * alpha + w * vv;
        }
    }
    float inv_l = 1.0f / fmaxf(l_i, 1e-20f);
    for (int d = lane; d < p.Dh; d += 32) {
        Out[((size_t)b * p.S + q_row) * D + h_off + d] = __float2half(s_acc[d] * inv_l);
    }
}

// =========================================================================
// 5. Fused Residual (+ optional LayerScale) + Bias + Next LayerNorm
// =========================================================================
__device__ __forceinline__ float4 read_delta(const __half* delta, size_t i) {
    return half4_u2_to_float4(reinterpret_cast<const uint2*>(delta)[i]);
}

__device__ __forceinline__ float4 read_delta(const float* delta, size_t i) {
    return reinterpret_cast<const float4*>(delta)[i];
}

// A product of FP16 values without the rounding of its input x and of its weights W: both have twice the columns, in two parts.
// The input is x, and x a + what FP16 took from x. The weights are W (1 - a), and W + what FP16 took from that / a.
constexpr float VIT_PART = 1.0f / 64.0f;  // a: what is left are some 2^-18 of the product
__device__ __forceinline__ uint2 vit_second_part(float4 x, uint2 first) {
    const float4 h = half4_u2_to_float4(first);
    return float4_to_half4_u2(make_float4(x.x - h.x + VIT_PART * h.x, x.y - h.y + VIT_PART * h.y,
                                          x.z - h.z + VIT_PART * h.z, x.w - h.w + VIT_PART * h.w));
}
// `lost` is what FP16 took from the weights, or null.
extern "C" __global__ void vit_weights_in_parts(const __half* __restrict__ w, const __half* __restrict__ lost, __half* __restrict__ out, int rows, int cols) {
    const size_t n = (size_t)rows * cols;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float v = __half2float(w[i]) + (lost ? __half2float(lost[i]) : 0.0f), first = v * (1.0f - VIT_PART);
        const __half h = __float2half(first);
        const size_t at = i + i / cols * cols;
        out[at] = h;
        out[at + cols] = __float2half(v + (first - __half2float(h)) / VIT_PART);
    }
}

// SPLIT stores each normalized row in two parts.
template <bool HAS_LS, bool DO_LN, bool SPLIT = false, bool ADD_DELTA = false, typename Delta = __half>
__device__ __forceinline__ void vit_res_bias_ln_impl(
    float* __restrict__ res,
    const Delta* __restrict__ delta,
    const float* __restrict__ bias,
    const float* __restrict__ ls,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ xnorm,
    ResLnParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;

    int D4 = p.D >> 2;
    size_t base4 = ((size_t)row * p.D) >> 2;
    float4* r4 = reinterpret_cast<float4*>(res) + base4;
    const float4* b4 = reinterpret_cast<const float4*>(bias);
    const float4* ls4 = reinterpret_cast<const float4*>(ls);

    float shift = 0.0f;
    if constexpr (DO_LN) {
        if constexpr (HAS_LS) {
            float d0 = read_delta(delta, base4).x;
            shift = r4[0].x + ls[0] * (d0 + bias[0]);
        } else if constexpr (ADD_DELTA) {
            float d0 = read_delta(delta, base4).x;
            shift = r4[0].x + d0 + bias[0];
        } else {
            shift = r4[0].x + bias[0];
        }
        if (D4 > 4 * tpg) __syncthreads();
    }
    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 rv = r4[i];
        float4 bv = b4[i];
        float4 v;
        if constexpr (HAS_LS) {
            float4 dv = read_delta(delta, base4 + i);
            float4 lsv = ls4[i];
            v = make_float4(
                rv.x + lsv.x * (dv.x + bv.x),
                rv.y + lsv.y * (dv.y + bv.y),
                rv.z + lsv.z * (dv.z + bv.z),
                rv.w + lsv.w * (dv.w + bv.w));
        } else if constexpr (ADD_DELTA) {
            float4 dv = read_delta(delta, base4 + i);
            v = make_float4(rv.x + dv.x + bv.x, rv.y + dv.y + bv.y, rv.z + dv.z + bv.z, rv.w + dv.w + bv.w);
        } else {
            v = make_float4(rv.x + bv.x, rv.y + bv.y, rv.z + bv.z, rv.w + bv.w);
        }
        if constexpr (!DO_LN) {
            r4[i] = v;
        } else {
            if (cnt < 4) loc[cnt] = v;
            else r4[i] = v;
            cnt++;
            float4 z = make_float4(v.x - shift, v.y - shift, v.z - shift, v.w - shift);
            sum += z.x + z.y + z.z + z.w;
            sum2 += z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
        }
    }
    if constexpr (!DO_LN) return;

    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / (float)p.D;
        float var = fmaxf(ts2 / (float)p.D - mean * mean, 0.0f);
        s_mean = mean;
        s_inv = rsqrtf(var + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    float neg_mean_inv = -mean * inv;
    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + (SPLIT ? 2 * base4 : base4);
    const float4* w4 = reinterpret_cast<const float4*>(ln_w);
    const float4* lnb4 = reinterpret_cast<const float4*>(ln_b);
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v;
        if (idx < 4) {
            v = loc[idx];
            r4[i] = v;
        } else {
            v = r4[i];
        }
        idx++;
        float4 ww = w4[i], lb = lnb4[i];
        float4 o = make_float4(
            fmaf(v.x - shift, inv, neg_mean_inv) * ww.x + lb.x,
            fmaf(v.y - shift, inv, neg_mean_inv) * ww.y + lb.y,
            fmaf(v.z - shift, inv, neg_mean_inv) * ww.z + lb.z,
            fmaf(v.w - shift, inv, neg_mean_inv) * ww.w + lb.w);
        const uint2 h = float4_to_half4_u2(o);
        y4[i] = h;
        if constexpr (SPLIT) y4[D4 + i] = vit_second_part(o, h);
    }
}

// 1-warp-per-row (4 rows/block, ZERO SMEM, ZERO __syncthreads()) LayerScale + Bias + LN for D <= 512 (e.g. DINOv2-small D=384).
template <bool DO_LN>
__device__ __forceinline__ void vit_res_ls_w1_impl(
    float* __restrict__ res,
    const __half* __restrict__ delta,
    const float* __restrict__ bias,
    const float* __restrict__ ls,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ xnorm,
    ResLnParams p)
{
    const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (row >= p.M) return;
    const int lane = (int)threadIdx.x & 31;
    const int D4 = p.D >> 2;
    const size_t base4 = ((size_t)row * p.D) >> 2;
    float4* r4 = reinterpret_cast<float4*>(res) + base4;
    const uint2* d4 = reinterpret_cast<const uint2*>(delta) + base4;
    const float4* b4 = reinterpret_cast<const float4*>(bias);
    const float4* ls4 = reinterpret_cast<const float4*>(ls);

    float4 loc[4];
    int cnt = 0;
    for (int i = lane; i < D4; i += 32) {
        float4 rv = r4[i];
        float4 dv = half4_u2_to_float4(d4[i]);
        float4 bv = b4[i];
        float4 lsv = ls4[i];
        float4 v = make_float4(
            rv.x + lsv.x * (dv.x + bv.x),
            rv.y + lsv.y * (dv.y + bv.y),
            rv.z + lsv.z * (dv.z + bv.z),
            rv.w + lsv.w * (dv.w + bv.w));
        r4[i] = v;
        if constexpr (DO_LN) loc[cnt++] = v;
    }
    if constexpr (!DO_LN) return;

    const float shift = __shfl_sync(0xffffffffu, loc[0].x, 0);
    float sum = 0.0f, sum2 = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        float4 z = make_float4(loc[k].x - shift, loc[k].y - shift, loc[k].z - shift, loc[k].w - shift);
        sum += z.x + z.y + z.z + z.w;
        sum2 += z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
    }
    sum = warp_sum(sum);
    sum2 = warp_sum(sum2);
    const float inv_d = 1.0f / (float)p.D;
    const float mean = sum * inv_d;
    const float inv = rsqrtf(fmaxf(sum2 * inv_d - mean * mean, 0.0f) + p.eps);
    const float neg_mean_inv = -mean * inv;

    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + base4;
    const float4* w4 = reinterpret_cast<const float4*>(ln_w);
    const float4* lnb4 = reinterpret_cast<const float4*>(ln_b);
    int k = 0;
    for (int i = lane; i < D4; i += 32) {
        float4 v = loc[k++];
        float4 ww = w4[i], lb = lnb4[i];
        float4 o = make_float4(
            fmaf(v.x - shift, inv, neg_mean_inv) * ww.x + lb.x,
            fmaf(v.y - shift, inv, neg_mean_inv) * ww.y + lb.y,
            fmaf(v.z - shift, inv, neg_mean_inv) * ww.z + lb.z,
            fmaf(v.w - shift, inv, neg_mean_inv) * ww.w + lb.w);
        y4[i] = float4_to_half4_u2(o);
    }
}

extern "C" __global__ void vit_res_bias_ln_nols_doln(float* r, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_bias_ln_impl<false, true>(r,d,b,ls,lw,lb,xn,p); }
extern "C" __global__ void vit_res_bias_ln_nols_doln_split(float* r, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_bias_ln_impl<false, true, true>(r,d,b,ls,lw,lb,xn,p); }
extern "C" __global__ void vit_res_bias_ln_nols_noln(float* r, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_bias_ln_impl<false, false>(r,d,b,ls,lw,lb,xn,p); }
extern "C" __global__ void vit_res_add_f16_doln      (float* r, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_bias_ln_impl<false, true, false, true>(r,d,b,ls,lw,lb,xn,p); }
extern "C" __global__ void vit_res_add_f16_doln_split(float* r, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_bias_ln_impl<false, true, true,  true>(r,d,b,ls,lw,lb,xn,p); }
extern "C" __global__ void vit_res_add_f16_noln      (float* r, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_bias_ln_impl<false, false, false, true>(r,d,b,ls,lw,lb,xn,p); }
extern "C" __global__ void vit_res_bias_ln_ls_doln  (float* r, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_bias_ln_impl<true,  true>(r,d,b,ls,lw,lb,xn,p); }
extern "C" __global__ void vit_res_bias_ln_ls_noln  (float* r, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_bias_ln_impl<true,  false>(r,d,b,ls,lw,lb,xn,p); }
extern "C" __global__ __launch_bounds__(128, 6) void vit_res_ls_w1_doln       (float* r, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_ls_w1_impl<true>(r,d,b,ls,lw,lb,xn,p); }
extern "C" __global__ __launch_bounds__(128, 6) void vit_res_ls_w1_noln       (float* r, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_ls_w1_impl<false>(r,d,b,ls,lw,lb,xn,p); }

// FP16-residual LayerScale + Bias + LN for safe layers L>=2 (cuts DRAM traffic 33%: 8B vs 12B/elem on L4!).
template <bool IN_F32, bool DO_LN>
__device__ __forceinline__ void vit_res_ls_h16_impl(
    const void* __restrict__ res_in,
    __half* __restrict__ res_out,
    const __half* __restrict__ delta,
    const float* __restrict__ bias,
    const float* __restrict__ ls,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ xnorm,
    ResLnParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    int D4 = p.D >> 2;
    size_t base4 = ((size_t)row * p.D) >> 2;
    uint2* ro4 = reinterpret_cast<uint2*>(res_out) + base4;
    const uint2* d4 = reinterpret_cast<const uint2*>(delta) + base4;
    const float4* b4 = reinterpret_cast<const float4*>(bias);
    const float4* ls4 = reinterpret_cast<const float4*>(ls);

    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    float shift = 0.0f;
    if constexpr (DO_LN) {
        float r0 = IN_F32 ? reinterpret_cast<const float4*>(res_in)[base4].x
                          : half4_u2_to_float4(reinterpret_cast<const uint2*>(res_in)[base4]).x;
        float d0 = half4_u2_to_float4(d4[0]).x;
        shift = r0 + ls[0] * (d0 + bias[0]);
        if (D4 > 4 * tpg) __syncthreads();
    }
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 rv = IN_F32 ? reinterpret_cast<const float4*>(res_in)[base4 + i]
                           : half4_u2_to_float4(reinterpret_cast<const uint2*>(res_in)[base4 + i]);
        float4 dv = half4_u2_to_float4(d4[i]);
        float4 bv = b4[i];
        float4 lsv = ls4[i];
        float4 v = make_float4(
            rv.x + lsv.x * (dv.x + bv.x),
            rv.y + lsv.y * (dv.y + bv.y),
            rv.z + lsv.z * (dv.z + bv.z),
            rv.w + lsv.w * (dv.w + bv.w));
        uint2 vh = float4_to_half4_u2(v);
        ro4[i] = vh;
        if constexpr (DO_LN) {
            float4 vf = half4_u2_to_float4(vh);
            if (cnt < 4) loc[cnt] = vf;
            cnt++;
            float4 z = make_float4(vf.x - shift, vf.y - shift, vf.z - shift, vf.w - shift);
            sum += z.x + z.y + z.z + z.w;
            sum2 += z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
        }
    }
    if constexpr (!DO_LN) return;
    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / (float)p.D;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)p.D - mean * mean, 0.0f) + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv, neg_mean_inv = -mean * inv;
    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + base4;
    const float4* w4 = reinterpret_cast<const float4*>(ln_w);
    const float4* lnb4 = reinterpret_cast<const float4*>(ln_b);
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : half4_u2_to_float4(ro4[i]);
        idx++;
        float4 ww = w4[i], lb = lnb4[i];
        y4[i] = float4_to_half4_u2(make_float4(
            fmaf(v.x - shift, inv, neg_mean_inv) * ww.x + lb.x,
            fmaf(v.y - shift, inv, neg_mean_inv) * ww.y + lb.y,
            fmaf(v.z - shift, inv, neg_mean_inv) * ww.z + lb.z,
            fmaf(v.w - shift, inv, neg_mean_inv) * ww.w + lb.w));
    }
}

// 1-warp-per-row (4 rows/block, ZERO SMEM, ZERO __syncthreads()) FP16-residual LayerScale + LN for D <= 768.
template <bool IN_F32, bool DO_LN, int MAX_C = 4>
__device__ __forceinline__ void vit_res_ls_h16_w1_impl(
    const void* __restrict__ res_in,
    __half* __restrict__ res_out,
    const __half* __restrict__ delta,
    const float* __restrict__ bias,
    const float* __restrict__ ls,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ xnorm,
    ResLnParams p)
{
    const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (row >= p.M) return;
    const int lane = (int)threadIdx.x & 31;
    const int D4 = p.D >> 2;
    const size_t base4 = ((size_t)row * p.D) >> 2;
    uint2* ro4 = reinterpret_cast<uint2*>(res_out) + base4;
    const uint2* d4 = reinterpret_cast<const uint2*>(delta) + base4;
    const float4* b4 = reinterpret_cast<const float4*>(bias);
    const float4* ls4 = reinterpret_cast<const float4*>(ls);

    float4 loc[MAX_C];
    int cnt = 0;
    for (int i = lane; i < D4; i += 32) {
        float4 rv = IN_F32 ? reinterpret_cast<const float4*>(res_in)[base4 + i]
                           : half4_u2_to_float4(reinterpret_cast<const uint2*>(res_in)[base4 + i]);
        float4 dv = half4_u2_to_float4(d4[i]);
        float4 bv = b4[i];
        float4 lsv = ls4[i];
        float4 v = make_float4(
            rv.x + lsv.x * (dv.x + bv.x),
            rv.y + lsv.y * (dv.y + bv.y),
            rv.z + lsv.z * (dv.z + bv.z),
            rv.w + lsv.w * (dv.w + bv.w));
        uint2 vh = float4_to_half4_u2(v);
        ro4[i] = vh;
        if constexpr (DO_LN) loc[cnt++] = half4_u2_to_float4(vh);
    }
    if constexpr (!DO_LN) return;
    const float shift = __shfl_sync(0xffffffffu, loc[0].x, 0);
    float sum = 0.0f, sum2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < MAX_C; ++k) {
        if (k < cnt) {
            float4 z = make_float4(loc[k].x - shift, loc[k].y - shift, loc[k].z - shift, loc[k].w - shift);
            sum += z.x + z.y + z.z + z.w;
            sum2 += z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
        }
    }
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    const float inv_d = 1.0f / (float)p.D;
    const float mean = sum * inv_d;
    const float inv = rsqrtf(fmaxf(sum2 * inv_d - mean * mean, 0.0f) + p.eps);
    const float neg_mean_inv = -mean * inv;
    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + base4;
    const float4* w4 = reinterpret_cast<const float4*>(ln_w);
    const float4* lnb4 = reinterpret_cast<const float4*>(ln_b);
    int k = 0;
    for (int i = lane; i < D4; i += 32) {
        float4 v = loc[k++];
        float4 ww = w4[i], lb = lnb4[i];
        y4[i] = float4_to_half4_u2(make_float4(
            fmaf(v.x - shift, inv, neg_mean_inv) * ww.x + lb.x,
            fmaf(v.y - shift, inv, neg_mean_inv) * ww.y + lb.y,
            fmaf(v.z - shift, inv, neg_mean_inv) * ww.z + lb.z,
            fmaf(v.w - shift, inv, neg_mean_inv) * ww.w + lb.w));
    }
}

extern "C" __global__ void vit_res_ls_f32_to_h16_doln(const float* ri, __half* ro, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_ls_h16_impl<true,  true>(ri,ro,d,b,ls,lw,lb,xn,p); }
extern "C" __global__ void vit_res_ls_h16_doln       (const __half* ri, __half* ro, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_ls_h16_impl<false, true>(ri,ro,d,b,ls,lw,lb,xn,p); }
extern "C" __global__ void vit_res_ls_h16_noln       (const __half* ri, __half* ro, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_ls_h16_impl<false, false>(ri,ro,d,b,ls,lw,lb,xn,p); }
extern "C" __global__ __launch_bounds__(128, 6) void vit_res_ls_w1_f32_to_h16_doln(const float* ri, __half* ro, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_ls_h16_w1_impl<true,  true,  4>(ri,ro,d,b,ls,lw,lb,xn,p); }
extern "C" __global__ __launch_bounds__(128, 6) void vit_res_ls_h16_w1_doln       (const __half* ri, __half* ro, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_ls_h16_w1_impl<false, true,  4>(ri,ro,d,b,ls,lw,lb,xn,p); }
extern "C" __global__ __launch_bounds__(128, 6) void vit_res_ls_h16_w1_noln       (const __half* ri, __half* ro, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_ls_h16_w1_impl<false, false, 4>(ri,ro,d,b,ls,lw,lb,xn,p); }
extern "C" __global__ void vit_res_ls_w1_768_f32_to_h16_doln(const float* ri, __half* ro, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_ls_h16_w1_impl<true,  true,  6>(ri,ro,d,b,ls,lw,lb,xn,p); }
extern "C" __global__ void vit_res_ls_h16_w1_768_doln       (const __half* ri, __half* ro, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_ls_h16_w1_impl<false, true,  6>(ri,ro,d,b,ls,lw,lb,xn,p); }
extern "C" __global__ void vit_res_ls_h16_w1_768_noln       (const __half* ri, __half* ro, const __half* d, const float* b, const float* ls, const float* lw, const float* lb, __half* xn, ResLnParams p) { vit_res_ls_h16_w1_impl<false, false, 6>(ri,ro,d,b,ls,lw,lb,xn,p); }

extern "C" __global__ void dpt_tap_ln_nocls_h16_to_f16(
    const __half* __restrict__ res,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ dst,
    ClsLnParams p)
{
    int np = p.S - 1;
    int row = (int)blockIdx.x;
    if (row >= p.B * np) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    int batch = row / np;
    int pidx = row - batch * np;
    int D4 = p.D >> 2;
    const uint2* x4 = reinterpret_cast<const uint2*>(res + ((size_t)batch * p.S + pidx + 1) * p.D);
    uint2* y4 = reinterpret_cast<uint2*>(dst + (size_t)row * p.D);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    const float shift = half4_u2_to_float4(x4[0]).x;
    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = half4_u2_to_float4(x4[i]);
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        float4 z = make_float4(v.x - shift, v.y - shift, v.z - shift, v.w - shift);
        sum += z.x + z.y + z.z + z.w;
        sum2 += z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
    }
    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / (float)p.D;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)p.D - mean * mean, 0.0f) + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv, neg_mean_inv = -mean * inv;
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : half4_u2_to_float4(x4[i]);
        idx++;
        float4 ww = w4[i], bb = b4[i];
        y4[i] = float4_to_half4_u2(make_float4(
            fmaf(v.x - shift, inv, neg_mean_inv) * ww.x + bb.x,
            fmaf(v.y - shift, inv, neg_mean_inv) * ww.y + bb.y,
            fmaf(v.z - shift, inv, neg_mean_inv) * ww.z + bb.z,
            fmaf(v.w - shift, inv, neg_mean_inv) * ww.w + bb.w));
    }
}

// Drops lines from L2 whose data nobody reads again. Otherwise L2 writes them back to DRAM when the next weights push them out.
// Address and size are multiples of 128, so no line holds data of another row.
__device__ __forceinline__ void vit_drop_lines(const void* p, int bytes) {
#if TF_HAS_MMA_SM80
    // With a 32-bit counter here NVRTC 12.8 and 12.9 crash for sm_120, and the program with them.
    for (long long at = (long long)threadIdx.x * 128; at < bytes; at += (long long)blockDim.x * 128)
        asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(reinterpret_cast<const char*>(p) + at) : "memory");
#endif
}

// Residual + bias (+ LayerScale) + next LayerNorm behind vit_even_gemm: it also adds the FP32 parts of K, so the product needs
// no kernel that only sums them. One row per block and D / 4 threads, so every thread keeps its four values in registers.
// `Part` is FP16 for a whole product of the library.
template <bool HAS_LS, bool DO_LN, typename In, typename Out, typename Part>
__device__ __forceinline__ void vit_res_parts_impl(
    const In* __restrict__ res_in, Out* __restrict__ res_out, const Part* __restrict__ parts, const float* __restrict__ bias,
    const float* __restrict__ ls, const float* __restrict__ ln_w, const float* __restrict__ ln_b, __half* __restrict__ xnorm, ResPartsParams p,
    const void* dead_a, const void* dead_b)
{
    __shared__ float s_sum[8], s_sum2[8], s_shift;
    const int i = (int)threadIdx.x, warps = (int)blockDim.x >> 5;
    const size_t at = (size_t)blockIdx.x * (p.D >> 2) + i;
    float4 d = reinterpret_cast<const float4*>(bias)[i];
    for (int k = 0; k < p.parts; ++k) {
        const float4 x = read_delta(parts, (size_t)k * p.M * (p.D >> 2) + at);
        d = make_float4(d.x + x.x, d.y + x.y, d.z + x.z, d.w + x.w);
    }
    float4 v = read_delta(res_in, at);
    if constexpr (HAS_LS) {
        const float4 g = reinterpret_cast<const float4*>(ls)[i];
        v = make_float4(v.x + g.x * d.x, v.y + g.y * d.y, v.z + g.z * d.z, v.w + g.w * d.w);
    } else {
        v = make_float4(v.x + d.x, v.y + d.y, v.z + d.z, v.w + d.w);
    }
    if constexpr (sizeof(Out) == 2) {
        const uint2 h = float4_to_half4_u2(v);
        reinterpret_cast<uint2*>(res_out)[at] = h;
        v = half4_u2_to_float4(h);  // the norm sees the residual that the next layer reads
    } else {
        reinterpret_cast<float4*>(res_out)[at] = v;
    }
    if (i == 0) s_shift = v.x;
    __syncthreads();
    // Every thread has read its sums. The other two are the inputs of the kernels before this one.
    for (int k = 0; k < p.parts; ++k)
        vit_drop_lines(parts + ((size_t)k * p.M + blockIdx.x) * p.D, p.D * (int)sizeof(Part));
    vit_drop_lines((const char*)dead_a + (size_t)blockIdx.x * p.dead_a_row, p.dead_a_row);
    vit_drop_lines((const char*)dead_b + (size_t)blockIdx.x * p.dead_b_row, p.dead_b_row);
    if constexpr (!DO_LN) return;
    const float shift = s_shift;
    const float4 z = make_float4(v.x - shift, v.y - shift, v.z - shift, v.w - shift);
    const float sum = warp_sum(z.x + z.y + z.z + z.w), sum2 = warp_sum(z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w);
    if ((i & 31) == 0) { s_sum[i >> 5] = sum; s_sum2[i >> 5] = sum2; }
    __syncthreads();
    float total = 0.0f, total2 = 0.0f;
    for (int k = 0; k < warps; ++k) { total += s_sum[k]; total2 += s_sum2[k]; }
    const float inv_d = 1.0f / (float)p.D, mean = total * inv_d;
    const float inv = rsqrtf(fmaxf(total2 * inv_d - mean * mean, 0.0f) + p.eps), off = -mean * inv;
    const float4 w = reinterpret_cast<const float4*>(ln_w)[i], b = reinterpret_cast<const float4*>(ln_b)[i];
    reinterpret_cast<uint2*>(xnorm)[at] = float4_to_half4_u2(make_float4(
        fmaf(z.x, inv, off) * w.x + b.x, fmaf(z.y, inv, off) * w.y + b.y,
        fmaf(z.z, inv, off) * w.z + b.z, fmaf(z.w, inv, off) * w.w + b.w));
}

#define VIT_RES_PARTS(NAME, LS, LN, IN, OUT) VIT_RES_SUM(NAME, LS, LN, IN, OUT, float)
#define VIT_RES_SUM(NAME, LS, LN, IN, OUT, PART) \
    extern "C" __global__ void NAME(const IN* ri, OUT* ro, const PART* x, const float* b, const float* ls, \
                                    const float* lw, const float* lb, __half* xn, ResPartsParams p, const void* da, const void* db) \
    { vit_res_parts_impl<LS, LN>(ri, ro, x, b, ls, lw, lb, xn, p, da, db); }
VIT_RES_PARTS(vit_res_parts_doln, false, true, float, float)
VIT_RES_PARTS(vit_res_parts_noln, false, false, float, float)
VIT_RES_PARTS(vit_res_parts_ls_doln, true, true, float, float)
VIT_RES_PARTS(vit_res_parts_ls_noln, true, false, float, float)
VIT_RES_PARTS(vit_res_parts_ls_f32_to_h16_doln, true, true, float, __half)
VIT_RES_PARTS(vit_res_parts_ls_h16_doln, true, true, __half, __half)
VIT_RES_PARTS(vit_res_parts_ls_h16_noln, true, false, __half, __half)
// Large batches of CLIP: the residual is FP16 between the second layer and the end. ff, fh, hh, hf: type before and after.
VIT_RES_PARTS(vit_res_parts_fh, false, true, float, __half)
VIT_RES_PARTS(vit_res_parts_hh, false, true, __half, __half)
VIT_RES_PARTS(vit_res_parts_hf, false, true, __half, float)
VIT_RES_PARTS(vit_res_parts_hf_noln, false, false, __half, float)
VIT_RES_SUM(vit_res_whole_ff, false, true, float, float, __half)
VIT_RES_SUM(vit_res_whole_fh, false, true, float, __half, __half)
VIT_RES_SUM(vit_res_whole_hh, false, true, __half, __half, __half)
VIT_RES_SUM(vit_res_whole_hf, false, true, __half, float, __half)
VIT_RES_SUM(vit_res_whole_hf_noln, false, false, __half, float, __half)
#undef VIT_RES_PARTS
#undef VIT_RES_SUM

extern "C" __global__ void vit_res_ls_f32_doln(
    float* r, const float* d, const float* b, const float* ls,
    const float* lw, const float* lb, __half* xn, ResLnParams p) {
    vit_res_bias_ln_impl<true, true>(r, d, b, ls, lw, lb, xn, p);
}

extern "C" __global__ void vit_res_ls_f32_doln_split(
    float* r, const float* d, const float* b, const float* ls,
    const float* lw, const float* lb, __half* xn, ResLnParams p) {
    vit_res_bias_ln_impl<true, true, true>(r, d, b, ls, lw, lb, xn, p);
}

extern "C" __global__ void vit_res_ls_f32_noln(
    float* r, const float* d, const float* b, const float* ls,
    const float* lw, const float* lb, __half* xn, ResLnParams p) {
    vit_res_bias_ln_impl<true, false>(r, d, b, ls, lw, lb, xn, p);
}

// =========================================================================
// 6. Fused Bias + Activation & Add Bias
// =========================================================================
template <int ACT_TYPE>
__device__ __forceinline__ void vit_bias_act_impl(__half* x, const float* b, BiasActParams p) {
    int m = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (m >= p.M) return;
    if ((p.N & 7) == 0) {
        int c8 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 8;
        if (c8 >= p.N) return;
        uint4* ptr = reinterpret_cast<uint4*>(x + (size_t)m * p.N + c8);
        uint4 raw = *ptr;
        float4 v0 = half4_u2_to_float4(make_uint2(raw.x, raw.y));
        float4 v1 = half4_u2_to_float4(make_uint2(raw.z, raw.w));
        float4 b0 = *reinterpret_cast<const float4*>(b + c8);
        float4 b1 = *reinterpret_cast<const float4*>(b + c8 + 4);
        v0.x = vit_act_t<ACT_TYPE>(v0.x + b0.x); v0.y = vit_act_t<ACT_TYPE>(v0.y + b0.y);
        v0.z = vit_act_t<ACT_TYPE>(v0.z + b0.z); v0.w = vit_act_t<ACT_TYPE>(v0.w + b0.w);
        v1.x = vit_act_t<ACT_TYPE>(v1.x + b1.x); v1.y = vit_act_t<ACT_TYPE>(v1.y + b1.y);
        v1.z = vit_act_t<ACT_TYPE>(v1.z + b1.z); v1.w = vit_act_t<ACT_TYPE>(v1.w + b1.w);
        uint2 o0 = float4_to_half4_u2(v0);
        uint2 o1 = float4_to_half4_u2(v1);
        *ptr = make_uint4(o0.x, o0.y, o1.x, o1.y);
        return;
    }
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c4 >= p.N) return;
    uint2* ptr = reinterpret_cast<uint2*>(x + (size_t)m * p.N + c4);
    float4 v = half4_u2_to_float4(*ptr);
    float4 bv = *reinterpret_cast<const float4*>(b + c4);
    v.x = vit_act_t<ACT_TYPE>(v.x + bv.x);
    v.y = vit_act_t<ACT_TYPE>(v.y + bv.y);
    v.z = vit_act_t<ACT_TYPE>(v.z + bv.z);
    v.w = vit_act_t<ACT_TYPE>(v.w + bv.w);
    *ptr = float4_to_half4_u2(v);
}

extern "C" __global__ void vit_bias_act_exact(__half* x, const float* b, BiasActParams p) { vit_bias_act_impl<0>(x, b, p); }
extern "C" __global__ void vit_bias_act_quick(__half* x, const float* b, BiasActParams p) { vit_bias_act_impl<1>(x, b, p); }
extern "C" __global__ void vit_bias_act_tanh (__half* x, const float* b, BiasActParams p) { vit_bias_act_impl<2>(x, b, p); }

// The FP32 product keeps the detail that a large bias cancels.
template <int ACT_TYPE>
__device__ __forceinline__ void vit_bias_act_f32_impl(
    const float* __restrict__ x,
    const float* __restrict__ b,
    __half* __restrict__ out,
    BiasActParams p)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int m  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 * 4 >= p.N || m >= p.M) return;
    size_t i = (size_t)m * (p.N / 4) + c4;
    float4 v = reinterpret_cast<const float4*>(x)[i];
    float4 bv = reinterpret_cast<const float4*>(b)[c4];
    reinterpret_cast<uint2*>(out)[i] = float4_to_half4_u2(make_float4(
        vit_act_t<ACT_TYPE>(v.x + bv.x), vit_act_t<ACT_TYPE>(v.y + bv.y),
        vit_act_t<ACT_TYPE>(v.z + bv.z), vit_act_t<ACT_TYPE>(v.w + bv.w)));
}

extern "C" __global__ void vit_bias_act_exact_f32(const float* __restrict__ x, const float* __restrict__ b, __half* __restrict__ out, BiasActParams p) {
    vit_bias_act_f32_impl<0>(x, b, out, p);
}
extern "C" __global__ void vit_bias_act_tanh_f32(const float* __restrict__ x, const float* __restrict__ b, __half* __restrict__ out, BiasActParams p) {
    vit_bias_act_f32_impl<2>(x, b, out, p);
}

// Each activated row in two parts, see vit_second_part.
extern "C" __global__ void vit_bias_act_tanh_f32_split(
    const float* __restrict__ x,
    const float* __restrict__ b,
    __half* __restrict__ out,
    BiasActParams p)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int m  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int N4 = p.N >> 2;
    if (c4 >= N4 || m >= p.M) return;
    size_t i = (size_t)m * N4 + c4;
    float4 v = reinterpret_cast<const float4*>(x)[i];
    float4 bv = reinterpret_cast<const float4*>(b)[c4];
    float4 o = make_float4(
        vit_act_t<2>(v.x + bv.x), vit_act_t<2>(v.y + bv.y),
        vit_act_t<2>(v.z + bv.z), vit_act_t<2>(v.w + bv.w));
    uint2* y4 = reinterpret_cast<uint2*>(out) + (size_t)m * (2 * N4);
    const uint2 h = float4_to_half4_u2(o);
    y4[c4] = h;
    y4[N4 + c4] = vit_second_part(o, h);
}

extern "C" __global__ void vit_add_bias_f16(__half* __restrict__ x, const float* __restrict__ b, BiasActParams p) {
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int m  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= p.N || m >= p.M) return;
    uint2* ptr = reinterpret_cast<uint2*>(x + (size_t)m * p.N + c4);
    float4 v = half4_u2_to_float4(*ptr);
    float4 bv = *reinterpret_cast<const float4*>(b + c4);
    *ptr = float4_to_half4_u2(make_float4(v.x + bv.x, v.y + bv.y, v.z + bv.z, v.w + bv.w));
}

extern "C" __global__ void vit_add_bias_f32_to_f16(
    const float* __restrict__ x,
    const float* __restrict__ b,
    __half* __restrict__ out,
    BiasActParams p)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int m  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int N4 = p.N >> 2;
    if (c4 >= N4 || m >= p.M) return;
    size_t i = (size_t)m * N4 + c4;
    float4 v = reinterpret_cast<const float4*>(x)[i];
    float4 bv = reinterpret_cast<const float4*>(b)[c4];
    reinterpret_cast<uint2*>(out)[i] = float4_to_half4_u2(
        make_float4(v.x + bv.x, v.y + bv.y, v.z + bv.z, v.w + bv.w));
}

// =========================================================================
// 7. Model Head Kernels (CLIP, DINOv2, SigLIP MAP)
// =========================================================================
extern "C" __global__ void vit_cls_ln_f32_to_f16(
    const float* __restrict__ res,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ out_f16,
    float* __restrict__ out_f32,
    ClsLnParams p)
{
    int batch = (int)blockIdx.x;
    if (batch >= p.B) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const float* xr = res + (size_t)batch * p.S * p.D;
    float sum = 0.0f, sum2 = 0.0f;
    for (int i = tid; i < p.D; i += tpg) {
        float v = xr[i]; sum += v; sum2 += v * v;
    }
    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / (float)p.D;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)p.D - mean * mean, 0.0f) + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    __half* yf16 = out_f16 + (size_t)batch * p.D;
    float* yf32  = out_f32 + (size_t)batch * p.D;
    for (int i = tid; i < p.D; i += tpg) {
        float y = (xr[i] - mean) * inv * w[i] + b[i];
        yf16[i] = __float2half(y);
        yf32[i] = y;
    }
}

extern "C" __global__ void vit_l2_norm_f32(float* __restrict__ x, ClsLnParams p) {
    int batch = (int)blockIdx.x;
    if (batch >= p.B) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    float* xr = x + (size_t)batch * p.D;
    float s2 = 0.0f;
    for (int i = tid; i < p.D; i += tpg) { float v = xr[i]; s2 += v * v; }
    __shared__ float s_sum[32], s_inv;
    s2 = warp_sum(s2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) s_sum[wid] = s2;
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float t = 0.0f;
        for (int j = 0; j < nw; ++j) t += s_sum[j];
        s_inv = rsqrtf(fmaxf(t, 1e-12f));
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < p.D; i += tpg) xr[i] *= inv;
}

extern "C" __global__ void vit_gather_cls_f32(
    const float* __restrict__ seq,
    float* __restrict__ cls_out,
    ClsLnParams p)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int b = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d < p.D && b < p.B) cls_out[(size_t)b * p.D + d] = seq[(size_t)b * p.S * p.D + d];
}

// Gather token 0 of both xnorm (FP16) and res (FP32) for CLS-only last-layer execution.
extern "C" __global__ void vit_gather_cls_pair(
    const __half* __restrict__ xnorm,
    const float* __restrict__ res,
    __half* __restrict__ cls_f16,
    float* __restrict__ cls_f32,
    ClsLnParams p)
{
    int b = (int)blockIdx.x;
    if (b >= p.B) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    int D4 = p.D >> 2;
    size_t src4 = ((size_t)b * p.S * p.D) >> 2;
    size_t dst4 = ((size_t)b * p.D) >> 2;
    const uint2* xn4 = reinterpret_cast<const uint2*>(xnorm) + src4;
    const float4* r4 = reinterpret_cast<const float4*>(res) + src4;
    uint2* out16 = reinterpret_cast<uint2*>(cls_f16) + dst4;
    float4* out32 = reinterpret_cast<float4*>(cls_f32) + dst4;
    for (int i = tid; i < D4; i += tpg) {
        out16[i] = xn4[i];
        out32[i] = r4[i];
    }
}

// Single-query CLS attention for last layer (Q_cls [B, D] and KV [B, S, 2*D] already include bias).
extern "C" __global__ void vit_cls_attn_f16(
    const __half* __restrict__ Q_cls,
    const __half* __restrict__ KV,
    __half* __restrict__ out,
    ViTAttnParams p)
{
    int h = (int)blockIdx.x, b = (int)blockIdx.y;
    if (h >= p.H || b >= p.B) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int D = p.H * p.Dh;
    int h_off = h * p.Dh;
    int stride_kv = 2 * D;
    size_t b_base = (size_t)b * (size_t)p.S * stride_kv;
    const __half* qr = Q_cls + (size_t)b * D + h_off;

    int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;
    float q0 = (d0 < p.Dh) ? (__half2float(qr[d0]) * p.scale) : 0.0f;
    float q1 = (d1 < p.Dh) ? (__half2float(qr[d1]) * p.scale) : 0.0f;
    float q2 = (d2 < p.Dh) ? (__half2float(qr[d2]) * p.scale) : 0.0f;
    float q3 = (d3 < p.Dh) ? (__half2float(qr[d3]) * p.scale) : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    float m_sg = -INFINITY, l_sg = 0.0f;
    for (int s = wid; s < p.S; s += 4) {
        size_t ro = b_base + (size_t)s * stride_kv + h_off;
        float dp = 0.0f;
        if (d0 < p.Dh) dp = fmaf(q0, __half2float(KV[ro + d0]), dp);
        if (d1 < p.Dh) dp = fmaf(q1, __half2float(KV[ro + d1]), dp);
        if (d2 < p.Dh) dp = fmaf(q2, __half2float(KV[ro + d2]), dp);
        if (d3 < p.Dh) dp = fmaf(q3, __half2float(KV[ro + d3]), dp);
        float sc = warp_sum(dp);
        float m_new = fmaxf(m_sg, sc);
        float alpha = (m_sg == -INFINITY) ? 0.0f : __expf(clampf(m_sg - m_new, -80.0f, 0.0f));
        float w = __expf(clampf(sc - m_new, -80.0f, 0.0f));
        l_sg = l_sg * alpha + w;
        m_sg = m_new;
        if (d0 < p.Dh) a0 = fmaf(a0, alpha, w * __half2float(KV[ro + D + d0]));
        if (d1 < p.Dh) a1 = fmaf(a1, alpha, w * __half2float(KV[ro + D + d1]));
        if (d2 < p.Dh) a2 = fmaf(a2, alpha, w * __half2float(KV[ro + D + d2]));
        if (d3 < p.Dh) a3 = fmaf(a3, alpha, w * __half2float(KV[ro + D + d3]));
    }

    __shared__ float s_m[4], s_l[4], s_acc[4 * 128];
    if (lane == 0) { s_m[wid] = m_sg; s_l[wid] = l_sg; }
    if (d0 < p.Dh) s_acc[wid * 128 + d0] = a0;
    if (d1 < p.Dh) s_acc[wid * 128 + d1] = a1;
    if (d2 < p.Dh) s_acc[wid * 128 + d2] = a2;
    if (d3 < p.Dh) s_acc[wid * 128 + d3] = a3;
    __syncthreads();

    if (wid == 0) {
        float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float w0 = (s_m[0] == -INFINITY) ? 0.0f : __expf(clampf(s_m[0] - m_all, -80.0f, 0.0f));
        float w1 = (s_m[1] == -INFINITY) ? 0.0f : __expf(clampf(s_m[1] - m_all, -80.0f, 0.0f));
        float w2 = (s_m[2] == -INFINITY) ? 0.0f : __expf(clampf(s_m[2] - m_all, -80.0f, 0.0f));
        float w3 = (s_m[3] == -INFINITY) ? 0.0f : __expf(clampf(s_m[3] - m_all, -80.0f, 0.0f));
        float l_all = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
        float inv_l = 1.0f / fmaxf(l_all, 1e-20f);
        auto emit_d = [&](int d) {
            if (d < p.Dh) {
                float v = (s_acc[0 * 128 + d] * w0 + s_acc[1 * 128 + d] * w1 +
                           s_acc[2 * 128 + d] * w2 + s_acc[3 * 128 + d] * w3) * inv_l;
                out[(size_t)b * D + h_off + d] = __float2half_rn(v);
            }
        };
        emit_d(d0); emit_d(d1); emit_d(d2); emit_d(d3);
    }
}

extern "C" __global__ void vit_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int N)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int n4 = N >> 2;
    if (i < n4) {
        float4 v = reinterpret_cast<const float4*>(src)[i];
        reinterpret_cast<uint2*>(dst)[i] = float4_to_half4_u2(v);
        return;
    }
    int idx = (n4 << 2) + (i - n4);
    if (idx < N) dst[idx] = __float2half_rn(src[idx]);
}

extern "C" __global__ void vit_siglip_map_attn_f16(
    const float* __restrict__ q_probe,
    const __half* __restrict__ KV,
    const float* __restrict__ kv_bias,
    __half* __restrict__ out,
    ViTAttnParams p)
{
    int h = (int)blockIdx.x, b = (int)blockIdx.y;
    if (h >= p.H || b >= p.B) return;
    int tid = (int)threadIdx.x;

    int D = p.H * p.Dh;
    int h_off = h * p.Dh;
    int stride_kv = 2 * D;
    size_t b_base = (size_t)b * (size_t)p.S * stride_kv;

    if (p.Dh == 64 && blockDim.x == 256) {
        // 16 half-warps x 16 threads x 4 channels (uint2 vectorized loads, hoisted bias, base-2 exp).
        constexpr float LOG2E = 1.4426950408889634f;
        const int hw_id = tid >> 4;
        const int lane16 = tid & 15;
        const int d4 = lane16 << 2;
        const unsigned hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

        float4 q4 = *reinterpret_cast<const float4*>(q_probe + h_off + d4);
        const float sc2 = p.scale * LOG2E;
        q4.x *= sc2; q4.y *= sc2; q4.z *= sc2; q4.w *= sc2;
        const float4 bk4 = *reinterpret_cast<const float4*>(kv_bias + h_off + d4);
        const float4 bv4 = *reinterpret_cast<const float4*>(kv_bias + D + h_off + d4);

        float4 a4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float m_sg = -INFINITY, l_sg = 0.0f;
        for (int s = hw_id; s < p.S; s += 16) {
            size_t ro = b_base + (size_t)s * stride_kv + h_off + d4;
            float4 kv = half4_u2_to_float4(*reinterpret_cast<const uint2*>(KV + ro));
            float dp = fmaf(q4.x, kv.x + bk4.x,
                       fmaf(q4.y, kv.y + bk4.y,
                       fmaf(q4.z, kv.z + bk4.z, q4.w * (kv.w + bk4.w))));
            dp += __shfl_xor_sync(hw_mask, dp, 8);
            dp += __shfl_xor_sync(hw_mask, dp, 4);
            dp += __shfl_xor_sync(hw_mask, dp, 2);
            dp += __shfl_xor_sync(hw_mask, dp, 1);

            float m_new = fmaxf(m_sg, dp);
            float alpha = (m_sg == -INFINITY) ? 0.0f : tf_ex2_ftz(fmaxf(m_sg - m_new, -115.0f));
            float w = tf_ex2_ftz(fmaxf(dp - m_new, -115.0f));
            l_sg = l_sg * alpha + w;
            m_sg = m_new;

            float4 vv = half4_u2_to_float4(*reinterpret_cast<const uint2*>(KV + ro + D));
            a4.x = fmaf(a4.x, alpha, w * (vv.x + bv4.x));
            a4.y = fmaf(a4.y, alpha, w * (vv.y + bv4.y));
            a4.z = fmaf(a4.z, alpha, w * (vv.z + bv4.z));
            a4.w = fmaf(a4.w, alpha, w * (vv.w + bv4.w));
        }

        __shared__ float s_m[16], s_l[16];
        __shared__ float4 s_acc[16][16];
        if (lane16 == 0) { s_m[hw_id] = m_sg; s_l[hw_id] = l_sg; }
        s_acc[hw_id][lane16] = a4;
        __syncthreads();

        if (hw_id == 0) {
            float m_all = -INFINITY;
            #pragma unroll
            for (int k = 0; k < 16; ++k) m_all = fmaxf(m_all, s_m[k]);
            float l_all = 0.0f;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float wk = (s_m[k] == -INFINITY) ? 0.0f : tf_ex2_ftz(fmaxf(s_m[k] - m_all, -115.0f));
                l_all += s_l[k] * wk;
                float4 ak = s_acc[k][lane16];
                acc.x = fmaf(ak.x, wk, acc.x);
                acc.y = fmaf(ak.y, wk, acc.y);
                acc.z = fmaf(ak.z, wk, acc.z);
                acc.w = fmaf(ak.w, wk, acc.w);
            }
            float inv_l = 1.0f / fmaxf(l_all, 1e-20f);
            acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
            *reinterpret_cast<uint2*>(out + (size_t)b * D + h_off + d4) = float4_to_half4_u2(acc);
        }
        return;
    }

    int wid = tid >> 5;
    int lane = tid & 31;

    // Explicit scalar registers for Dh <= 128 (0 B local stack frame!)
    int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;
    float q0 = (d0 < p.Dh) ? (q_probe[h_off + d0] * p.scale) : 0.0f;
    float q1 = (d1 < p.Dh) ? (q_probe[h_off + d1] * p.scale) : 0.0f;
    float q2 = (d2 < p.Dh) ? (q_probe[h_off + d2] * p.scale) : 0.0f;
    float q3 = (d3 < p.Dh) ? (q_probe[h_off + d3] * p.scale) : 0.0f;
    float bk0 = (d0 < p.Dh) ? kv_bias[h_off + d0] : 0.0f;
    float bk1 = (d1 < p.Dh) ? kv_bias[h_off + d1] : 0.0f;
    float bk2 = (d2 < p.Dh) ? kv_bias[h_off + d2] : 0.0f;
    float bk3 = (d3 < p.Dh) ? kv_bias[h_off + d3] : 0.0f;
    float bv0 = (d0 < p.Dh) ? kv_bias[D + h_off + d0] : 0.0f;
    float bv1 = (d1 < p.Dh) ? kv_bias[D + h_off + d1] : 0.0f;
    float bv2 = (d2 < p.Dh) ? kv_bias[D + h_off + d2] : 0.0f;
    float bv3 = (d3 < p.Dh) ? kv_bias[D + h_off + d3] : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    float m_sg = -INFINITY, l_sg = 0.0f;
    for (int s = wid; s < p.S; s += 4) {
        size_t ro = b_base + (size_t)s * stride_kv + h_off;
        float dp = 0.0f;
        if (d0 < p.Dh) dp = fmaf(q0, __half2float(KV[ro + d0]) + bk0, dp);
        if (d1 < p.Dh) dp = fmaf(q1, __half2float(KV[ro + d1]) + bk1, dp);
        if (d2 < p.Dh) dp = fmaf(q2, __half2float(KV[ro + d2]) + bk2, dp);
        if (d3 < p.Dh) dp = fmaf(q3, __half2float(KV[ro + d3]) + bk3, dp);
        float sc = warp_sum(dp);
        float m_new = fmaxf(m_sg, sc);
        float alpha = (m_sg == -INFINITY) ? 0.0f : __expf(clampf(m_sg - m_new, -80.0f, 0.0f));
        float w = __expf(clampf(sc - m_new, -80.0f, 0.0f));
        l_sg = l_sg * alpha + w;
        m_sg = m_new;
        if (d0 < p.Dh) a0 = fmaf(a0, alpha, w * (__half2float(KV[ro + D + d0]) + bv0));
        if (d1 < p.Dh) a1 = fmaf(a1, alpha, w * (__half2float(KV[ro + D + d1]) + bv1));
        if (d2 < p.Dh) a2 = fmaf(a2, alpha, w * (__half2float(KV[ro + D + d2]) + bv2));
        if (d3 < p.Dh) a3 = fmaf(a3, alpha, w * (__half2float(KV[ro + D + d3]) + bv3));
    }

    __shared__ float s_m[4], s_l[4], s_acc[4 * 128];
    if (lane == 0) { s_m[wid] = m_sg; s_l[wid] = l_sg; }
    if (d0 < p.Dh) s_acc[wid * 128 + d0] = a0;
    if (d1 < p.Dh) s_acc[wid * 128 + d1] = a1;
    if (d2 < p.Dh) s_acc[wid * 128 + d2] = a2;
    if (d3 < p.Dh) s_acc[wid * 128 + d3] = a3;
    __syncthreads();

    if (wid == 0) {
        float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float w0 = (s_m[0] == -INFINITY) ? 0.0f : __expf(clampf(s_m[0] - m_all, -80.0f, 0.0f));
        float w1 = (s_m[1] == -INFINITY) ? 0.0f : __expf(clampf(s_m[1] - m_all, -80.0f, 0.0f));
        float w2 = (s_m[2] == -INFINITY) ? 0.0f : __expf(clampf(s_m[2] - m_all, -80.0f, 0.0f));
        float w3 = (s_m[3] == -INFINITY) ? 0.0f : __expf(clampf(s_m[3] - m_all, -80.0f, 0.0f));
        float l_all = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
        float inv_l = 1.0f / fmaxf(l_all, 1e-20f);
        auto emit_d = [&](int d) {
            if (d < p.Dh) {
                float v = (s_acc[0 * 128 + d] * w0 + s_acc[1 * 128 + d] * w1 +
                           s_acc[2 * 128 + d] * w2 + s_acc[3 * 128 + d] * w3) * inv_l;
                out[(size_t)b * D + h_off + d] = __float2half(v);
            }
        };
        emit_d(d0); emit_d(d1); emit_d(d2); emit_d(d3);
    }
}

// =========================================================================
// 8. Depth-Anything-V2 DPT Neck & Head Kernels (100% Bare-CUDA NHWC!)
// =========================================================================
extern "C" __global__ void dpt_tap_ln_nocls_f32_to_f16(
    const float* __restrict__ res,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ dst,
    ClsLnParams p)
{
    int np = p.S - 1;
    int row = (int)blockIdx.x;
    if (row >= p.B * np) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    int batch = row / np;
    int pidx = row - batch * np;
    const float* xr = res + ((size_t)batch * p.S + pidx + 1) * p.D;
    __half* yr = dst + (size_t)row * p.D;

    float sum = 0.0f, sum2 = 0.0f;
    for (int i = tid; i < p.D; i += tpg) { float v = xr[i]; sum += v; sum2 += v * v; }
    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / (float)p.D;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)p.D - mean * mean, 0.0f) + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    for (int i = tid; i < p.D; i += tpg) {
        yr[i] = __float2half((xr[i] - mean) * inv * w[i] + b[i]);
    }
}

extern "C" __global__ void dpt_pixel_unshuffle_bias_f16(
    const __half* __restrict__ src,
    const float* __restrict__ bias,
    __half* __restrict__ dst,
    UnshuffleParams p)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int ox = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int z  = (int)(blockIdx.z * blockDim.z + threadIdx.z);
    int H_out = p.H * p.S;
    int W_out = p.W * p.S;
    if (c4 >= p.C || ox >= W_out || z >= p.B * H_out) return;

    int b = z / H_out;
    int oy = z - b * H_out;
    int iy = oy / p.S;
    int ky = oy - iy * p.S;
    int ix = ox / p.S;
    int kx = ox - ix * p.S;

    size_t src_row = ((size_t)b * p.H + iy) * p.W + ix;
    int src_col = (ky * p.S + kx) * p.C + c4;
    float4 v = half4_u2_to_float4(*reinterpret_cast<const uint2*>(src + src_row * (p.S * p.S * p.C) + src_col));
    float4 bv = *reinterpret_cast<const float4*>(bias + c4);
    v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
    *reinterpret_cast<uint2*>(dst + ((size_t)z * W_out + ox) * p.C + c4) = float4_to_half4_u2(v);
}

extern "C" __global__ void dpt_im2col_s2_f16(
    const __half* __restrict__ src,
    __half* __restrict__ col,
    Im2ColS2Params p)
{
    int k4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int ox = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int z  = (int)(blockIdx.z * blockDim.z + threadIdx.z);
    if (k4 >= 9 * p.C || ox >= p.W_out || z >= p.B * p.H_out) return;

    int b = z / p.H_out;
    int oy = z - b * p.H_out;
    int tap = k4 / p.C;
    int c4 = k4 - tap * p.C;
    int ky = tap / 3;
    int kx = tap - ky * 3;
    int iy = oy * 2 + ky - 1;
    int ix = ox * 2 + kx - 1;

    uint2 v = make_uint2(0u, 0u);
    if (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W) {
        v = *reinterpret_cast<const uint2*>(src + (((size_t)b * p.H + iy) * p.W + ix) * p.C + c4);
    }
    *reinterpret_cast<uint2*>(col + ((size_t)z * p.W_out + ox) * (9 * p.C) + k4) = v;
}

// Direct Tiled Ampere Tensor Core NHWC 3x3 Conv2d (stride=1, pad=1)
// 8x8 spatial tile (64 pixels), 32 out channels, 4 warps (each warp = 16 pixels x 32 out channels!)
// 12.4 KB SRAM, ZERO im2col DRAM, ZERO epilogue smem, fused pre/post ReLU + bias + Res1/Res2!
template <bool PRE_RELU, bool HAS_BIAS, bool POST_RELU, int RES_MODE>
__device__ __forceinline__ void dpt_conv3x3_mma_impl(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const float* __restrict__ bias,
    const __half* __restrict__ Res1,
    const __half* __restrict__ Res2,
    __half* __restrict__ Out,
    Conv3x3Params p)
{
    int n_ctiles = (p.C_out + 31) / 32;
    int b  = (int)blockIdx.z / n_ctiles;
    int ct = (int)blockIdx.z - b * n_ctiles;
    int n0 = ct * 32;
    int x0 = (int)blockIdx.x * 8;
    int y0 = (int)blockIdx.y * 8;
    if (b >= p.B || n0 >= p.C_out || y0 >= p.H || x0 >= p.W) return;

    int tid = (int)threadIdx.x; // 0..127
    int warp = tid >> 5;        // 0..3 (owns rows warp*2 and warp*2 + 1)
    int lane = tid & 31;
    int grp = lane >> 2;        // 0..7 (spatial col ox 0..7 for A, or n_off 0..7 for B)
    int t_grp = lane & 3;       // 0..3

#if TF_SM_ARCH >= 75
    // One slice of 16 input channels is computed while the next one arrives.
    __shared__ __align__(16) __half pixels[2][10 * 10 * 16]; // 6,400 B
    __shared__ __align__(16) __half kernels[2][9 * 32 * 16]; // 18,432 B

    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    size_t img_in_base = (size_t)b * (size_t)p.H * (size_t)p.W * (size_t)p.C_in;
    size_t tap_stride  = (size_t)p.C_out * (size_t)p.C_in;
    const auto fetch = [&](int ci0) {
        const int slot = (ci0 / 16) & 1;
        for (int i = tid; i < 10 * 10 * 2; i += 128) {
            const int pix = i >> 1, gy = y0 + pix / 10 - 1, gx = x0 + pix % 10 - 1;
            const bool inside = gy >= 0 && gy < p.H && gx >= 0 && gx < p.W;
            const __half* from = X + img_in_base + ((ptrdiff_t)gy * p.W + gx) * p.C_in + ci0 + (i & 1) * 8;
            tf_cp_async_16_zero(pixels[slot] + i * 8, from, inside);
        }
        for (int i = tid; i < 9 * 32 * 2; i += 128) {
            const int t = i / 64, n = n0 + ((i >> 1) & 31);
            const __half* from = W + (size_t)t * tap_stride + (size_t)n * p.C_in + ci0 + (i & 1) * 8;
            tf_cp_async_16_zero(kernels[slot] + i * 8, from, n < p.C_out);
        }
        tf_cp_async_commit();
    };
    fetch(0);

    for (int ci0 = 0; ci0 < p.C_in; ci0 += 16) {
        const __half *sIn = pixels[(ci0 / 16) & 1], *sW = kernels[(ci0 / 16) & 1];
        if (ci0 + 16 < p.C_in) {
            fetch(ci0 + 16);
            tf_cp_async_wait_group<1>();
        } else {
            tf_cp_async_wait_all();
        }
        __syncthreads();

        int oy0 = warp * 2;
        int oy1 = oy0 + 1;
        int w_ld_row = lane & 7;
        int w_ld_col = ((lane >> 3) & 1) * 8;
        #pragma unroll
        for (int t = 0; t < 9; ++t) {
            int ky = t / 3;
            int kx = t - ky * 3;
            int pix0 = (oy0 + ky) * 10 + (grp + kx);
            int pix1 = (oy1 + ky) * 10 + (grp + kx);
            const auto two = [&](int pix) {
                const uint32_t* v = reinterpret_cast<const uint32_t*>(sIn + pix * 16 + t_grp * 2);
                const uint2 u = make_uint2(v[0], v[4]);
                return PRE_RELU ? max_half4_zero_u2(u) : u;
            };
            const uint2 upper = two(pix0), lower = two(pix1);
            const __half* wt = sW + t * 512;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, wt + (nt * 8 + w_ld_row) * 16 + w_ld_col);
                mma_m16n8k16_f32_f16(
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                    upper.x, lower.x, upper.y, lower.y, b0, b1,
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
            }
        }
        __syncthreads();
    }

    // Direct register epilogue (ZERO smem!)
    size_t img_out_base = (size_t)b * (size_t)p.H * (size_t)p.W * (size_t)p.C_out;
    int gx = x0 + grp;
    if (gx >= p.W) return;
    int gy0 = y0 + warp * 2;
    int gy1 = gy0 + 1;

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int cn = n0 + nt * 8 + t_grp * 2;
        if (cn >= p.C_out) continue;
        float b0 = HAS_BIAS ? bias[cn] : 0.0f;
        float b1 = HAS_BIAS ? bias[cn + 1] : 0.0f;
        if (gy0 < p.H) {
            size_t oi = img_out_base + ((size_t)gy0 * p.W + gx) * p.C_out + cn;
            float y0v = acc[nt][0] + b0;
            float y1v = acc[nt][1] + b1;
            if constexpr (RES_MODE >= 1) {
                float2 r1 = __half22float2(*reinterpret_cast<const __half2*>(Res1 + oi));
                y0v += r1.x; y1v += r1.y;
            }
            if constexpr (RES_MODE == 2) {
                float2 r2 = __half22float2(*reinterpret_cast<const __half2*>(Res2 + oi));
                y0v += r2.x; y1v += r2.y;
            }
            if constexpr (POST_RELU) { y0v = fmaxf(y0v, 0.0f); y1v = fmaxf(y1v, 0.0f); }
            *reinterpret_cast<uint32_t*>(Out + oi) = pack_f2_h2(y0v, y1v);
        }
        if (gy1 < p.H) {
            size_t oi = img_out_base + ((size_t)gy1 * p.W + gx) * p.C_out + cn;
            float y0v = acc[nt][2] + b0;
            float y1v = acc[nt][3] + b1;
            if constexpr (RES_MODE >= 1) {
                float2 r1 = __half22float2(*reinterpret_cast<const __half2*>(Res1 + oi));
                y0v += r1.x; y1v += r1.y;
            }
            if constexpr (RES_MODE == 2) {
                float2 r2 = __half22float2(*reinterpret_cast<const __half2*>(Res2 + oi));
                y0v += r2.x; y1v += r2.y;
            }
            if constexpr (POST_RELU) { y0v = fmaxf(y0v, 0.0f); y1v = fmaxf(y1v, 0.0f); }
            *reinterpret_cast<uint32_t*>(Out + oi) = pack_f2_h2(y0v, y1v);
        }
    }
#endif
}

extern "C" __global__ void dpt_conv3x3_plain    (const __half* X, const __half* W, const float* b, const __half* R1, const __half* R2, __half* O, Conv3x3Params p) { dpt_conv3x3_mma_impl<false, false, false, 0>(X,W,b,R1,R2,O,p); }
extern "C" __global__ void dpt_conv3x3_bias     (const __half* X, const __half* W, const float* b, const __half* R1, const __half* R2, __half* O, Conv3x3Params p) { dpt_conv3x3_mma_impl<false, true,  false, 0>(X,W,b,R1,R2,O,p); }
extern "C" __global__ void dpt_conv3x3_bias_relu(const __half* X, const __half* W, const float* b, const __half* R1, const __half* R2, __half* O, Conv3x3Params p) { dpt_conv3x3_mma_impl<false, true,  true,  0>(X,W,b,R1,R2,O,p); }
extern "C" __global__ void dpt_conv3x3_pre      (const __half* X, const __half* W, const float* b, const __half* R1, const __half* R2, __half* O, Conv3x3Params p) { dpt_conv3x3_mma_impl<true,  true,  false, 0>(X,W,b,R1,R2,O,p); }
extern "C" __global__ void dpt_conv3x3_pre_r1   (const __half* X, const __half* W, const float* b, const __half* R1, const __half* R2, __half* O, Conv3x3Params p) { dpt_conv3x3_mma_impl<true,  true,  false, 1>(X,W,b,R1,R2,O,p); }
extern "C" __global__ void dpt_conv3x3_pre_r2   (const __half* X, const __half* W, const float* b, const __half* R1, const __half* R2, __half* O, Conv3x3Params p) { dpt_conv3x3_mma_impl<true,  true,  false, 2>(X,W,b,R1,R2,O,p); }

// Fused Bilinear Upsample (align_corners=True) + 1x1 Conv (64->64) + Bias!
// 8x8 spatial tile (64 pixels), 4 warps (each warp = 16 pixels x 64 out channels)
extern "C" __global__ void dpt_bilinear_proj1x1_mma_f16(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const float* __restrict__ bias,
    __half* __restrict__ Out,
    BilinearProjParams p)
{
#if TF_SM_ARCH >= 75
    int b  = (int)blockIdx.z;
    int x0 = (int)blockIdx.x * 8;
    int y0 = (int)blockIdx.y * 8;
    if (b >= p.B || y0 >= p.H_out || x0 >= p.W_out) return;

    int tid = (int)threadIdx.x; // 0..127
    int warp = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int t_grp = lane & 3;

    constexpr int S_STRIDE = 72;
    __shared__ __half sA[64 * S_STRIDE]; // 9,216 B
    __shared__ __half sW[64 * S_STRIDE]; // 9,216 B

    size_t b_in_base = (size_t)b * (size_t)p.H_in * (size_t)p.W_in * 64;
    float sy_scale = (p.H_out > 1) ? ((float)(p.H_in - 1) / (float)(p.H_out - 1)) : 0.0f;
    float sx_scale = (p.W_out > 1) ? ((float)(p.W_in - 1) / (float)(p.W_out - 1)) : 0.0f;

    // 1. Bilinear-upsample 64 pixels x 64 channels directly into sA (1024 half4s -> 8/thread)
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int pix = idx >> 4;
        int c4  = (idx & 15) << 2;
        int oy_loc = pix >> 3;
        int ox_loc = pix & 7;
        int oy = min(y0 + oy_loc, p.H_out - 1);
        int ox = min(x0 + ox_loc, p.W_out - 1);
        float fy = (float)oy * sy_scale;
        float fx = (float)ox * sx_scale;
        int iy0 = (int)floorf(fy), ix0 = (int)floorf(fx);
        int iy1 = min(iy0 + 1, p.H_in - 1), ix1 = min(ix0 + 1, p.W_in - 1);
        float wy = fy - (float)iy0, wx = fx - (float)ix0;
        float4 v00 = half4_u2_to_float4(*reinterpret_cast<const uint2*>(X + b_in_base + ((size_t)iy0 * p.W_in + ix0) * 64 + c4));
        float4 v01 = half4_u2_to_float4(*reinterpret_cast<const uint2*>(X + b_in_base + ((size_t)iy0 * p.W_in + ix1) * 64 + c4));
        float4 v10 = half4_u2_to_float4(*reinterpret_cast<const uint2*>(X + b_in_base + ((size_t)iy1 * p.W_in + ix0) * 64 + c4));
        float4 v11 = half4_u2_to_float4(*reinterpret_cast<const uint2*>(X + b_in_base + ((size_t)iy1 * p.W_in + ix1) * 64 + c4));
        float4 out4 = make_float4(
            (v00.x + wx * (v01.x - v00.x)) + wy * ((v10.x + wx * (v11.x - v10.x)) - (v00.x + wx * (v01.x - v00.x))),
            (v00.y + wx * (v01.y - v00.y)) + wy * ((v10.y + wx * (v11.y - v10.y)) - (v00.y + wx * (v01.y - v00.y))),
            (v00.z + wx * (v01.z - v00.z)) + wy * ((v10.z + wx * (v11.z - v10.z)) - (v00.z + wx * (v01.z - v00.z))),
            (v00.w + wx * (v01.w - v00.w)) + wy * ((v10.w + wx * (v11.w - v10.w)) - (v00.w + wx * (v01.w - v00.w))));
        *reinterpret_cast<uint2*>(sA + pix * S_STRIDE + c4) = float4_to_half4_u2(out4);
    }
    // 2. Load W[64 x 64] into sW
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int r = idx >> 4;
        int c4 = (idx & 15) << 2;
        *reinterpret_cast<uint2*>(sW + r * S_STRIDE + c4) = *reinterpret_cast<const uint2*>(W + r * 64 + c4);
    }
    __syncthreads();

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    int pix0 = warp * 16 + grp;
    int pix1 = pix0 + 8;
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        int kb = kk * 16;
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(sA + pix0 * S_STRIDE + kb + t_grp * 2);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(sA + pix1 * S_STRIDE + kb + t_grp * 2);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(sA + pix0 * S_STRIDE + kb + t_grp * 2 + 8);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(sA + pix1 * S_STRIDE + kb + t_grp * 2 + 8);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int wrow = nt * 8 + grp;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(sW + wrow * S_STRIDE + kb + t_grp * 2);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(sW + wrow * S_STRIDE + kb + t_grp * 2 + 8);
            mma_m16n8k16_f32_f16(
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                a0, a1, a2, a3, b0, b1,
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
        }
    }

    size_t b_out_base = (size_t)b * (size_t)p.H_out * (size_t)p.W_out * 64;
    int gx = x0 + grp;
    if (gx >= p.W_out) return;
    int gy0 = y0 + warp * 2;
    int gy1 = gy0 + 1;

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int cn = nt * 8 + t_grp * 2;
        float b0 = bias[cn], b1 = bias[cn + 1];
        if (gy0 < p.H_out) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + ((size_t)gy0 * p.W_out + gx) * 64 + cn) =
                pack_f2_h2(acc[nt][0] + b0, acc[nt][1] + b1);
        }
        if (gy1 < p.H_out) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + ((size_t)gy1 * p.W_out + gx) * 64 + cn) =
                pack_f2_h2(acc[nt][2] + b0, acc[nt][3] + b1);
        }
    }
#endif
}

// Fused Depth Head Conv2 (3x3, 32->32, +bias, ReLU) + Conv3 (1x1, 32->1, +bias, ReLU/Sigmoid * max_depth)!
// Eliminates the ENTIRE [B, 518, 518, 32] intermediate tensor from DRAM!
// 100% register reduction for Conv3 via 2-step warp shuffle (ZERO epilogue smem!)
extern "C" __global__ void dpt_head_conv23_mma_f32(
    const __half* __restrict__ X,
    const __half* __restrict__ W2,
    const float* __restrict__ b2,
    const float* __restrict__ w3,
    const float* __restrict__ b3,
    float* __restrict__ dst,
    HeadConv23Params p)
{
#if TF_SM_ARCH >= 75
    int b  = (int)blockIdx.z;
    int x0 = (int)blockIdx.x * 8;
    int y0 = (int)blockIdx.y * 8;
    if (b >= p.B || y0 >= p.H || x0 >= p.W) return;

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int t_grp = lane & 3;

    __shared__ __align__(16) __half sIn[10 * 10 * 16]; // 3,200 B
    __shared__ __align__(16) __half sW[9 * 32 * 16];   // 9,216 B

    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    size_t img_in_base = (size_t)b * (size_t)p.H * (size_t)p.W * 32;
    int wr  = tid >> 2;
    int wc4 = (tid & 3) << 2;

    for (int ci0 = 0; ci0 < 32; ci0 += 16) {
        for (int idx = tid; idx < 400; idx += 128) {
            int pix = idx >> 2;
            int c4  = (idx & 3) << 2;
            int iy  = pix / 10;
            int ix  = pix - iy * 10;
            int gy  = y0 + iy - 1;
            int gx  = x0 + ix - 1;
            uint2 v = (gy >= 0 && gy < p.H && gx >= 0 && gx < p.W)
                ? *reinterpret_cast<const uint2*>(X + img_in_base + ((size_t)gy * p.W + gx) * 32 + ci0 + c4)
                : make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(sIn + pix * 16 + c4) = v;
        }
        #pragma unroll
        for (int t = 0; t < 9; ++t) {
            *reinterpret_cast<uint2*>(sW + (t * 32 + wr) * 16 + wc4) =
                *reinterpret_cast<const uint2*>(W2 + (size_t)t * 1024 + (size_t)wr * 32 + ci0 + wc4);
        }
        __syncthreads();

        int oy0 = warp * 2;
        int oy1 = oy0 + 1;
        int w_ld_row = lane & 7;
        int w_ld_col = ((lane >> 3) & 1) * 8;
        #pragma unroll
        for (int t = 0; t < 9; ++t) {
            int ky = t / 3;
            int kx = t - ky * 3;
            int pix0 = (oy0 + ky) * 10 + (grp + kx);
            int pix1 = (oy1 + ky) * 10 + (grp + kx);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(sIn + pix0 * 16 + t_grp * 2);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(sIn + pix1 * 16 + t_grp * 2);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(sIn + pix0 * 16 + t_grp * 2 + 8);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(sIn + pix1 * 16 + t_grp * 2 + 8);
            const __half* wt = sW + t * 512;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, wt + (nt * 8 + w_ld_row) * 16 + w_ld_col);
                mma_m16n8k16_f32_f16(
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
            }
        }
        __syncthreads();
    }

    // Fused Conv2 bias + ReLU + Conv3 dot(w3) + b3 + ReLU/Sigmoid * max_depth IN REGISTERS!
    float d0 = 0.0f, d1 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int c0 = nt * 8 + t_grp * 2;
        int c1 = c0 + 1;
        float b2_0 = b2[c0], b2_1 = b2[c1];
        float w3_0 = w3[c0], w3_1 = w3[c1];
        d0 += fmaxf(acc[nt][0] + b2_0, 0.0f) * w3_0 + fmaxf(acc[nt][1] + b2_1, 0.0f) * w3_1;
        d1 += fmaxf(acc[nt][2] + b2_0, 0.0f) * w3_0 + fmaxf(acc[nt][3] + b2_1, 0.0f) * w3_1;
    }
    d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
    d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 2);

    int gx = x0 + grp;
    if (t_grp == 0 && gx < p.W) {
        float bias3 = b3[0];
        int gy0 = y0 + warp * 2;
        int gy1 = gy0 + 1;
        if (gy0 < p.H) {
            float v = d0 + bias3;
            v = p.is_metric ? (vit_sigmoid_safe(v) * p.max_depth) : (fmaxf(v, 0.0f) * p.max_depth);
            dst[((size_t)b * p.H + gy0) * p.W + gx] = v;
        }
        if (gy1 < p.H) {
            float v = d1 + bias3;
            v = p.is_metric ? (vit_sigmoid_safe(v) * p.max_depth) : (fmaxf(v, 0.0f) * p.max_depth);
            dst[((size_t)b * p.H + gy1) * p.W + gx] = v;
        }
    }
#endif
}

extern "C" __global__ void dpt_bilinear_ac_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    UpsampleParams p)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int ox = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int z  = (int)(blockIdx.z * blockDim.z + threadIdx.z);
    if (c4 >= p.C || ox >= p.W_out || z >= p.B * p.H_out) return;

    int b = z / p.H_out;
    int oy = z - b * p.H_out;

    float fy = (p.H_out > 1) ? ((float)oy * (float)(p.H_in - 1) / (float)(p.H_out - 1)) : 0.0f;
    float fx = (p.W_out > 1) ? ((float)ox * (float)(p.W_in - 1) / (float)(p.W_out - 1)) : 0.0f;
    int y0 = (int)floorf(fy);
    int x0 = (int)floorf(fx);
    int y1 = min(y0 + 1, p.H_in - 1);
    int x1 = min(x0 + 1, p.W_in - 1);
    float wy = fy - (float)y0;
    float wx = fx - (float)x0;

    size_t b_base = (size_t)b * (size_t)p.H_in * (size_t)p.W_in * (size_t)p.C;
    float4 v00 = half4_u2_to_float4(*reinterpret_cast<const uint2*>(src + b_base + ((size_t)y0 * p.W_in + x0) * p.C + c4));
    float4 v01 = half4_u2_to_float4(*reinterpret_cast<const uint2*>(src + b_base + ((size_t)y0 * p.W_in + x1) * p.C + c4));
    float4 v10 = half4_u2_to_float4(*reinterpret_cast<const uint2*>(src + b_base + ((size_t)y1 * p.W_in + x0) * p.C + c4));
    float4 v11 = half4_u2_to_float4(*reinterpret_cast<const uint2*>(src + b_base + ((size_t)y1 * p.W_in + x1) * p.C + c4));

    float4 top = make_float4(v00.x + wx * (v01.x - v00.x), v00.y + wx * (v01.y - v00.y),
                             v00.z + wx * (v01.z - v00.z), v00.w + wx * (v01.w - v00.w));
    float4 bot = make_float4(v10.x + wx * (v11.x - v10.x), v10.y + wx * (v11.y - v10.y),
                             v10.z + wx * (v11.z - v10.z), v10.w + wx * (v11.w - v10.w));
    float4 out = make_float4(top.x + wy * (bot.x - top.x), top.y + wy * (bot.y - top.y),
                             top.z + wy * (bot.z - top.z), top.w + wy * (bot.w - top.w));
    *reinterpret_cast<uint2*>(dst + ((size_t)z * p.W_out + ox) * p.C + c4) = float4_to_half4_u2(out);
}

extern "C" __global__ void dpt_head_conv3_f32(
    const __half* __restrict__ src,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ dst,
    DepthHead3Params p)
{
    int ox = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int y  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (ox >= p.W || y >= p.B * p.H) return;

    const __half* ptr = src + ((size_t)y * p.W + ox) * p.C;
    float acc = bias[0];
    for (int c = 0; c < p.C; c += 4) {
        float4 xv = half4_u2_to_float4(*reinterpret_cast<const uint2*>(ptr + c));
        float4 wv = *reinterpret_cast<const float4*>(w + c);
        acc += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
    }
    acc = p.is_metric ? (vit_sigmoid_safe(acc) * p.max_depth) : (fmaxf(acc, 0.0f) * p.max_depth);
    dst[(size_t)y * p.W + ox] = acc;
}

// =========================================================================
// 9. ViTPose simple decoder (ReLU -> 4x bilinear -> 3x3 conv), commuted
// =========================================================================

// Final backbone LayerNorm + ReLU per token -> fp16 GEMM input [B * S, D]
extern "C" __global__ void vitpose_ln_relu_f32_to_f16(
    const float* __restrict__ res,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ dst,
    NormParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const float* xr = res + (size_t)row * p.D;
    __half* yr = dst + (size_t)row * p.D;
    __shared__ float s_part[32], s_mean, s_inv;
    int wid = tid >> 5, nw = tpg >> 5;

    float sum = 0.0f;
    for (int i = tid; i < p.D; i += tpg) sum += xr[i];
    sum = warp_sum(sum);
    if ((tid & 31) == 0) s_part[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int j = 0; j < nw; ++j) t += s_part[j];
        s_mean = t / (float)p.D;
    }
    __syncthreads();
    float mean = s_mean;
    float sq = 0.0f;  // two-pass variance: the ViTPose residual stream has a large mean
    for (int i = tid; i < p.D; i += tpg) { float d = xr[i] - mean; sq += d * d; }
    sq = warp_sum(sq);
    __syncthreads();
    if ((tid & 31) == 0) s_part[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int j = 0; j < nw; ++j) t += s_part[j];
        s_inv = rsqrtf(t / (float)p.D + p.eps);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < p.D; i += tpg) {
        yr[i] = __float2half(fmaxf((xr[i] - mean) * inv * w[i] + b[i], 0.0f));
    }
}

// proj [B * H_p * W_p, rows] holds tap t = 3 * dy + dx of joint k in column t * K + k.
// Heatmap (y, x) = bias + sum over taps of the bilinearly upsampled (align_corners=False)
// tap channel read at (y + dy - 1, x + dx - 1), zero outside: the 3x3 conv's padding.
extern "C" __global__ void vitpose_tap_upsample_f32(
    const float* __restrict__ proj,
    const float* __restrict__ bias,
    float* __restrict__ out,   // [B, K, H_p * s, W_p * s]
    PoseHeadParams p)
{
    int Ho = p.H_p * p.scale, Wo = p.W_p * p.scale;
    int ox = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int oy = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int bk = (int)blockIdx.z;
    if (ox >= Wo || oy >= Ho || bk >= p.B * p.K) return;
    int b = bk / p.K, k = bk - b * p.K;
    float inv = 1.0f / (float)p.scale;
    const float* src = proj + (size_t)b * p.H_p * p.W_p * p.rows + k;
    float acc = bias[k];
    for (int dy = 0; dy < 3; ++dy) {
        int y = oy + dy - 1;
        if (y < 0 || y >= Ho) continue;
        float sy = fmaxf(((float)y + 0.5f) * inv - 0.5f, 0.0f);
        int y0 = min((int)sy, p.H_p - 1);
        int y1 = min(y0 + 1, p.H_p - 1);
        float ly = sy - (float)y0;
        for (int dx = 0; dx < 3; ++dx) {
            int x = ox + dx - 1;
            if (x < 0 || x >= Wo) continue;
            float sx = fmaxf(((float)x + 0.5f) * inv - 0.5f, 0.0f);
            int x0 = min((int)sx, p.W_p - 1);
            int x1 = min(x0 + 1, p.W_p - 1);
            float lx = sx - (float)x0;
            int c = (dy * 3 + dx) * p.K;
            float v00 = src[(size_t)(y0 * p.W_p + x0) * p.rows + c];
            float v01 = src[(size_t)(y0 * p.W_p + x1) * p.rows + c];
            float v10 = src[(size_t)(y1 * p.W_p + x0) * p.rows + c];
            float v11 = src[(size_t)(y1 * p.W_p + x1) * p.rows + c];
            acc += (1.0f - ly) * ((1.0f - lx) * v00 + lx * v01) + ly * ((1.0f - lx) * v10 + lx * v11);
        }
    }
    out[((size_t)bk * Ho + oy) * Wo + ox] = acc;
}

// =========================================================================
// 9. Package 1 Extensions: CLIP/SigLIP Text Tower, DINOv3 2D RoPE + SwiGLU, ViT Classifier
// =========================================================================

// Fused token_embedding[id] + pos_embedding[s] -> d_res (FP32) AND LayerNorm0 -> d_xnorm (FP16).
// `out_low`, unless it is null, gets what the rounding to FP16 left out.
extern "C" __global__ void vit_text_embed_ln_f32_to_f16(
    const int* __restrict__ input_ids,
    const __half* __restrict__ tok_embed,
    const float* __restrict__ pos_embed,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float* __restrict__ out_res,
    __half* __restrict__ out_xnorm,
    __half* __restrict__ out_low,
    TextEmbedParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.B * p.S) return;
    int s = row % p.S;
    int tok_id = input_ids[(row / p.S) * p.stride + s];
    if (tok_id < 0) tok_id = 0;
    if (tok_id >= p.vocab_size) tok_id = p.vocab_size - 1;
    int pos_id = (s < p.max_pos) ? s : (p.max_pos - 1);

    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    int D4 = p.D >> 2;
    const uint2* te4 = reinterpret_cast<const uint2*>(tok_embed + (size_t)tok_id * p.D);
    const float4* pe4 = reinterpret_cast<const float4*>(pos_embed + (size_t)pos_id * p.D);
    float4* r4 = reinterpret_cast<float4*>(out_res + (size_t)row * p.D);
    uint2* y4 = reinterpret_cast<uint2*>(out_xnorm + (size_t)row * p.D);
    const float4* w4 = reinterpret_cast<const float4*>(ln_w);
    const float4* b4 = reinterpret_cast<const float4*>(ln_b);

    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 tv = half4_u2_to_float4(te4[i]);
        float4 pv = pe4[i];
        float4 v = make_float4(tv.x + pv.x, tv.y + pv.y, tv.z + pv.z, tv.w + pv.w);
        r4[i] = v;
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        sum += v.x + v.y + v.z + v.w;
        sum2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / (float)p.D;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)p.D - mean * mean, 0.0f) + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : r4[i];
        idx++;
        float4 ww = w4[i], bb = b4[i];
        float4 o = make_float4(
            (v.x - mean) * inv * ww.x + bb.x,
            (v.y - mean) * inv * ww.y + bb.y,
            (v.z - mean) * inv * ww.z + bb.z,
            (v.w - mean) * inv * ww.w + bb.w);
        y4[i] = float4_to_half4_u2(o);
        if (out_low) {
            float4 h = half4_u2_to_float4(y4[i]);
            reinterpret_cast<uint2*>(out_low + (size_t)row * p.D)[i] =
                float4_to_half4_u2(make_float4(o.x - h.x, o.y - h.y, o.z - h.z, o.w - h.w));
        }
    }
}

// DINOv3 2D RoPE applied in-place to Q and K in packed QKV [B, S, 3*D] (FP16), skipping prefix tokens!
// rope_cos / rope_sin have shape [N_p, Dh/2] (FP32); angles are tiled identically across both halves.
extern "C" __global__ void vit_apply_rope2d_qkv_f16(
    __half* __restrict__ QKV,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    Rope2DParams p)
{
    int half_dh = p.Dh >> 1;
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total_hd = p.H * half_dh;
    int row_p = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (idx >= total_hd || row_p >= p.B * p.N_p) return;

    int b = row_p / p.N_p;
    int patch = row_p - b * p.N_p;
    int s = p.num_prefix + patch;
    int h = idx / half_dh;
    int d = idx - h * half_dh;

    float c = rope_cos[(size_t)patch * half_dh + d];
    float sn = rope_sin[(size_t)patch * half_dh + d];

    int D = p.H * p.Dh;
    size_t base = ((size_t)b * p.S + s) * (3 * D) + h * p.Dh + d;

    // Rotate Q
    float q0 = __half2float(QKV[base]);
    float q1 = __half2float(QKV[base + half_dh]);
    QKV[base]           = __float2half(q0 * c - q1 * sn);
    QKV[base + half_dh] = __float2half(q1 * c + q0 * sn);

    // Rotate K
    size_t kbase = base + D;
    float k0 = __half2float(QKV[kbase]);
    float k1 = __half2float(QKV[kbase + half_dh]);
    QKV[kbase]           = __float2half(k0 * c - k1 * sn);
    QKV[kbase + half_dh] = __float2half(k1 * c + k0 * sn);
}

// Fused SwiGLU for DINOv3 gated MLP: input [M, 2*N] = [gate, up], bias [2*N] -> out [M, N]
extern "C" __global__ void vit_bias_swiglu_f16(
    const __half* __restrict__ x,
    const float* __restrict__ bias,
    __half* __restrict__ out,
    SwiGLUParams p)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int m  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= p.N || m >= p.M) return;
    size_t row_in = (size_t)m * (2 * p.N);
    float4 g = half4_u2_to_float4(*reinterpret_cast<const uint2*>(x + row_in + c4));
    float4 u = half4_u2_to_float4(*reinterpret_cast<const uint2*>(x + row_in + p.N + c4));
    float4 bg = *reinterpret_cast<const float4*>(bias + c4);
    float4 bu = *reinterpret_cast<const float4*>(bias + p.N + c4);
    float gx = g.x + bg.x, gy = g.y + bg.y, gz = g.z + bg.z, gw = g.w + bg.w;
    float4 o = make_float4(
        (gx * vit_sigmoid_safe(gx)) * (u.x + bu.x),
        (gy * vit_sigmoid_safe(gy)) * (u.y + bu.y),
        (gz * vit_sigmoid_safe(gz)) * (u.z + bu.z),
        (gw * vit_sigmoid_safe(gw)) * (u.w + bu.w));
    *reinterpret_cast<uint2*>(out + (size_t)m * p.N + c4) = float4_to_half4_u2(o);
}

// Pool arbitrary per-batch token (explicit pool_idx, or CLIP argmax(input_ids), or SigLIP last token S-1)
// and apply post_ln -> FP16 + FP32
extern "C" __global__ void vit_pool_ln_f32_to_f16(
    const float* __restrict__ res,
    const int* __restrict__ input_ids,
    const int* __restrict__ pool_indices,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ out_f16,
    float* __restrict__ out_f32,
    PoolLnParams p)
{
    int batch = (int)blockIdx.x;
    if (batch >= p.B) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    __shared__ int s_idx;
    if (tid == 0) {
        int idx = 0;
        if (pool_indices != nullptr) {
            idx = pool_indices[batch];
        } else if (p.pool_mode == 1) {
            idx = p.S - 1;  // SigLIP text: last token
        } else if (p.eos_token_id == 2 || p.eos_token_id < 0) {
            // Legacy OpenAI CLIP text: argmax of input_ids
            const int* ids = input_ids + (size_t)batch * p.S;
            int best_v = ids[0], best_i = 0;
            for (int s = 1; s < p.S; ++s) {
                if (ids[s] > best_v) { best_v = ids[s]; best_i = s; }
            }
            idx = best_i;
        } else {
            // Modern HF CLIP text: first index matching eos_token_id (matches (ids == eos).int().argmax(-1))
            const int* ids = input_ids + (size_t)batch * p.S;
            idx = 0;
            for (int s = 0; s < p.S; ++s) {
                if (ids[s] == p.eos_token_id) { idx = s; break; }
            }
        }
        if (idx < 0) idx = 0;
        if (idx >= p.S) idx = p.S - 1;
        s_idx = idx;
    }
    __syncthreads();
    const float* xr = res + ((size_t)batch * p.S + s_idx) * p.D;
    float sum = 0.0f, sum2 = 0.0f;
    for (int i = tid; i < p.D; i += tpg) {
        float v = xr[i]; sum += v; sum2 += v * v;
    }
    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / (float)p.D;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)p.D - mean * mean, 0.0f) + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    __half* yf16 = out_f16 + (size_t)batch * p.D;
    float* yf32  = out_f32 + (size_t)batch * p.D;
    for (int i = tid; i < p.D; i += tpg) {
        float y = (xr[i] - mean) * inv * w[i] + b[i];
        yf16[i] = __float2half(y);
        yf32[i] = y;
    }
}

// Copy [B, N_pad] -> [B, N] FP32 with optional bias (supports arbitrary num_labels / proj_dim)
extern "C" __global__ void vit_slice_bias_f32(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    float* __restrict__ dst,
    SliceBiasParams p)
{
    int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int b = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (n >= p.N || b >= p.B) return;
    float v = src[(size_t)b * p.N_pad + n];
    if (p.has_bias) v += bias[n];
    dst[(size_t)b * p.N + n] = v;
}

// The token ids and the attention mask of a caller. Mirrored in tf_vit_engine.cpp.
struct TextRowsParams {
    const void* ids;             // [B, S], int32 or int64
    const void* mask;            // [B, S] of mask_bytes wide elements, or null
    long long* facts;            // host memory: for each row the ticket (high half) and the fact (low half)
    unsigned long long mask_one; // the bit pattern of a one in the type of the mask
    int B, S, eos, ids_i64, mask_bytes, ticket, vocab_size;
};

__device__ __forceinline__ unsigned long long vit_load_bits(const void* p, int bytes, size_t i) {
    if (bytes == 8) return reinterpret_cast<const unsigned long long*>(p)[i];
    if (bytes == 4) return reinterpret_cast<const unsigned int*>(p)[i];
    if (bytes == 2) return reinterpret_cast<const unsigned short*>(p)[i];
    return reinterpret_cast<const unsigned char*>(p)[i];
}

// The first kernel of a pass over texts, one block per row. It copies the ids, finds the token that stands for the text
// (the first highest id, or the first `eos` where one is given) and counts the ones of the mask. The host learns the
// position of that token, with bit 30 set where the mask ends before S, or -1 for a mask that is not ones followed by
// zeros. Each fact is one 8-byte store with the ticket of this pass, so the card needs no fence. Rows after B are padding.
extern "C" __global__ void vit_text_rows(
    TextRowsParams p, int* __restrict__ ids, int* __restrict__ pool, int* __restrict__ lens)
{
    __shared__ long long s_best;
    __shared__ int s_ones, s_last, s_odd;
    const int b = (int)blockIdx.x, tid = (int)threadIdx.x, S = p.S;
    const size_t row = (size_t)b * S;
    if (b >= p.B) {
        for (int s = tid; s < S; s += (int)blockDim.x) ids[row + s] = 0;
        if (tid == 0) { pool[b] = 0; lens[b] = S; }
        return;
    }
    if (tid == 0) { s_best = -0x7fffffffffffffffLL; s_ones = 0; s_last = -1; s_odd = 0; }
    __syncthreads();
    long long best = -0x7fffffffffffffffLL;
    int ones = 0, last = -1, odd = 0;
    for (int s = tid; s < S; s += (int)blockDim.x) {
        long long raw_id = p.ids_i64 ? reinterpret_cast<const long long*>(p.ids)[row + s]
                                     : (long long)reinterpret_cast<const int*>(p.ids)[row + s];
        if (raw_id < 0 || raw_id >= (long long)p.vocab_size) { odd = 1; raw_id = 0; }
        const int id = (int)raw_id;
        ids[row + s] = id;
        const long long key = p.eos >= 0 ? (long long)(id == p.eos) : (long long)id;
        const long long at = key * 0x100000000LL + (0x7fffffff - s);  // of equal keys the first token wins
        if (at > best) best = at;
        if (p.mask != nullptr) {
            const unsigned long long v = vit_load_bits(p.mask, p.mask_bytes, row + s);
            if (v == p.mask_one) { ++ones; last = s; }
            else if (v != 0ull) odd = 1;
        }
    }
    atomicMax(&s_best, best);
    if (p.mask != nullptr) {
        if (ones) { atomicAdd(&s_ones, ones); atomicMax(&s_last, last); }
    }
    if (odd) atomicOr(&s_odd, 1);
    __syncthreads();
    if (tid == 0) {
        const int at = 0x7fffffff - (int)(s_best & 0xffffffffLL);
        const int len = p.mask != nullptr ? s_ones : S;
        const bool refused = s_odd || len == 0 || (p.mask != nullptr && s_last + 1 != s_ones);
        pool[b] = at;
        lens[b] = max(len, 1);
        const int fact = refused ? -1 : (at | (len < S ? 1 << 30 : 0));
        *(volatile long long*)&p.facts[b] = ((long long)p.ticket << 32) | (unsigned int)fact;
    }
}

// logits[t, i] = exp(scale) * <text t, image i> of rows that are normalized already, one block per text.
extern "C" __global__ void vit_pair_logits(
    const float* __restrict__ text, const float* __restrict__ image, const void* __restrict__ scale,
    void* __restrict__ out, int texts, int images, int D, int scale_f16, int out_f16)
{
    __shared__ float s_sum[8];
    const int t = (int)blockIdx.x, tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    if (t >= texts) return;
    const float s = expf(scale_f16 ? __half2float(*reinterpret_cast<const __half*>(scale)) : *reinterpret_cast<const float*>(scale));
    for (int i = 0; i < images; ++i) {
        float sum = 0.0f;
        for (int d = tid; d < D; d += tpg) sum += text[(size_t)t * D + d] * image[(size_t)i * D + d];
        sum = warp_sum(sum);
        if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
        __syncthreads();
        if (tid == 0) {
            float all = 0.0f;
            for (int w = 0; w < (tpg >> 5); ++w) all += s_sum[w];
            const size_t at = (size_t)t * images + i;
            if (out_f16) reinterpret_cast<__half*>(out)[at] = __float2half(all * s);
            else reinterpret_cast<float*>(out)[at] = all * s;
        }
        __syncthreads();
    }
}

extern "C" __global__ void vit_i64_to_i32(
    const long long* __restrict__ src,
    int* __restrict__ dst,
    int N)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < N) dst[i] = (int)src[i];
}
#endif  // VIT_EVEN_GEMM
