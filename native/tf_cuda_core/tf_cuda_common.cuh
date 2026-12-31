// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA Device Common Library (NVRTC-compatible, ZERO PyTorch/nvcc CLI).
// Shared by all 12 Bare-CUDA engines:
//   parakeet, kokoro, cohere2, piper, whisper, moonshine,
//   sam, birefnet, florence2, vit, chronos2, text_enc.
//
// Provides:
//   - Standard fixed-width integer typedefs (safe under NVRTC without system libc headers)
//   - Fast-math-safe exact A&S 7.1.26 erf GELU, QuickGELU, Tanh-GELU, SiLU, clamped exp/exp2/sigmoid,
//     SFU tanh.approx.f32 tanh on SM >= 75 (strict IEEE expf/exp2f/tanhf via -DTF_CUDA_STRICT_IEEE=1 for Kokoro/Piper)
//   - Opt-in (-DTF_CUDA_CORE_FUSED_NORM=1) register-cached residual + LayerNorm / RMSNorm + FP16 cast kernels
//   - Warp-shuffle & block-level reductions (zero WAR races)
//   - Vectorized half4 <-> float4 & half2 packing helpers
//   - Zero-I2F vectorized __half2 Q8_g32, Q4_g32, and BF12 2-plane dequantization helpers
//   - Ampere SM >= 80 PTX primitives (guarded by __CUDA_ARCH__ >= 800):
//       * mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
//       * ldmatrix.sync.aligned.m8n8.{x2,x4,x2.trans,x4.trans}.shared.b16
//       * cp.async.cg.shared.global (16B L1-bypass async copy + commit/wait_group)
//       * ld.global.cs (L2::evict_first streaming load hint for streamed weights/KV)
//       * ex2.approx.ftz.f32 (single-instruction hardware SFU exp2)
//   - Turing SM 75 Tensor Core compatibility wrapper (dual mma.sync.aligned.m16n8k8)
#pragma once
#ifndef TF_CUDA_COMMON_CUH
#define TF_CUDA_COMMON_CUH

#include <cuda_fp16.h>
#if defined(TF_CUDA_HAS_BF16) && TF_CUDA_HAS_BF16
#include <cuda_bf16.h>
#endif

#ifndef TF_CUDA_STDINT_TYPEDEFS
#define TF_CUDA_STDINT_TYPEDEFS 1
typedef unsigned char      uint8_t;
typedef signed char        int8_t;
typedef unsigned short     uint16_t;
typedef short              int16_t;
typedef unsigned int       uint32_t;
typedef int                int32_t;
typedef unsigned long long uint64_t;
typedef long long          int64_t;
#endif

#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

// ---------------------------------------------------------------------------
// Scalar / Vector / Activation Helpers
// ---------------------------------------------------------------------------
struct __align__(8) half4 {
    __half x, y, z, w;
};

__device__ __forceinline__ float tf_clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float tf_expf(float x) {
#if defined(TF_CUDA_STRICT_IEEE) && TF_CUDA_STRICT_IEEE
    return expf(tf_clampf(x, -80.0f, 80.0f));
#else
    return __expf(tf_clampf(x, -80.0f, 80.0f));
#endif
}

// Single-instruction hardware SFU exp2 (ex2.approx.ftz.f32) on SM >= 70
__device__ __forceinline__ float tf_ex2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float tf_exp2f(float x) {
#if defined(TF_CUDA_STRICT_IEEE) && TF_CUDA_STRICT_IEEE
    return exp2f(tf_clampf(x, -120.0f, 120.0f));
#else
    return tf_ex2_ftz(tf_clampf(x, -120.0f, 120.0f));
#endif
}

// Fast mode (default) on SM >= 75: single-instruction hardware SFU tanh.approx.f32 (max relative error
// ~2^-10.7). The input keeps the legacy [-15, 15] clamp: it is free next to the SFU op and preserves the
// baseline's nonfinite behaviour exactly (fmaxf(NaN, -15) = -15, so NaN -> -1, +-Inf -> +-1, as before; a bare
// tanh.approx would propagate NaN into consumers such as recurrent gates). Strict IEEE (-DTF_CUDA_STRICT_IEEE=1),
// host passes and older SMs keep the libdevice tanhf. Same macro test as every other strict switch here:
// TF_CUDA_STRICT_IEEE defined to 0 means fast.
__device__ __forceinline__ float tf_tanhf(float x) {
#if !(defined(TF_CUDA_STRICT_IEEE) && TF_CUDA_STRICT_IEEE) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(tf_clampf(x, -15.0f, 15.0f)));
    return y;
#else
    return tanhf(tf_clampf(x, -15.0f, 15.0f));
#endif
}

__device__ __forceinline__ float tf_sigmoidf(float x) {
#if defined(TF_CUDA_STRICT_IEEE) && TF_CUDA_STRICT_IEEE
    return 1.0f / (1.0f + expf(tf_clampf(-x, -80.0f, 80.0f)));
#else
    return 1.0f / (1.0f + __expf(tf_clampf(-x, -80.0f, 80.0f)));
#endif
}

__device__ __forceinline__ float tf_siluf(float x) {
    return x * tf_sigmoidf(x);
}

// Abramowitz & Stegun 7.1.26 exact erf (max err 1.5e-7, 0 NaNs under --use_fast_math)
__device__ __forceinline__ float tf_erff(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabsf(x);
    if (ax >= 6.0f) return s;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
#if defined(TF_CUDA_STRICT_IEEE) && TF_CUDA_STRICT_IEEE
    return s * (1.0f - poly * expf(-ax * ax));
#else
    return s * (1.0f - poly * __expf(-ax * ax));
#endif
}

__device__ __forceinline__ float tf_geluf(float x) {
    return 0.5f * x * (1.0f + tf_erff(x * 0.7071067811865475244f));
}

__device__ __forceinline__ float tf_gelu_tanhf(float x) {
    float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tf_tanhf(inner));
}

__device__ __forceinline__ float tf_gelu_quickf(float x) {
    return x * tf_sigmoidf(1.702f * x);
}

// Vectorized half2 / half4 <-> float4 packing helpers
__device__ __forceinline__ uint32_t tf_pack_f32x2_to_f16x2(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t tf_pack_h2_u32(__half lo, __half hi) {
    __half2 h2 = __halves2half2(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ float4 tf_unpack_half4_u2(uint2 raw) {
    __half2 lo = *reinterpret_cast<const __half2*>(&raw.x);
    __half2 hi = *reinterpret_cast<const __half2*>(&raw.y);
    float2 f0 = __half22float2(lo);
    float2 f1 = __half22float2(hi);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float4 tf_half4_u2_to_float4(uint2 raw) {
    return tf_unpack_half4_u2(raw);
}

__device__ __forceinline__ uint2 tf_pack_float4_u2(float4 v) {
    uint2 raw;
    raw.x = tf_pack_f32x2_to_f16x2(v.x, v.y);
    raw.y = tf_pack_f32x2_to_f16x2(v.z, v.w);
    return raw;
}

__device__ __forceinline__ float4 tf_load_half4_as_float4(const __half* ptr) {
    return tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(ptr));
}

__device__ __forceinline__ void tf_store_float4_as_half4(__half* ptr, float4 v) {
    *reinterpret_cast<uint2*>(ptr) = tf_pack_float4_u2(v);
}

__device__ __forceinline__ float tf_dot4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

// ---------------------------------------------------------------------------
// Zero-I2F Vectorized __half2 Q8_g32 / Q4_g32 / BF12 Dequant
// ---------------------------------------------------------------------------
// Shifts signed int8 [-128..127] by ^0x80 -> uint8 [0..255], packs into FP16
// exponent 2^10 (0x6400 | u), subtracts 1152.0h (0x6480) via __hsub2 ->
// exact signed integer in [-128..127] with ZERO XU/I2F stalls!
__device__ __forceinline__ float4 tf_q8x4_to_float4(uint32_t packed) {
    uint32_t ux = packed ^ 0x80808080u;
    uint32_t h01_u = __byte_perm(ux, 0x00006464u, 0x4140u);
    uint32_t h23_u = __byte_perm(ux, 0x00006464u, 0x4342u);
    const uint32_t bias_u = 0x64806480u; // __half2(1152.0h, 1152.0h)
    const __half2 bias_h = *reinterpret_cast<const __half2*>(&bias_u);
    __half2 h01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias_h);
    __half2 h23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias_h);
    float2 f01 = __half22float2(h01);
    float2 f23 = __half22float2(h23);
    return make_float4(f01.x, f01.y, f23.x, f23.y);
}

// Zero-I2F Vectorized __half2 Q4_g32 Dequant (4 nibbles packed in 16 bits, +8 offset)
__device__ __forceinline__ float4 tf_q4x4_to_float4(uint32_t packed16) {
    uint32_t b0 =  packed16        & 0x0Fu;
    uint32_t b1 = (packed16 >> 4)  & 0x0Fu;
    uint32_t b2 = (packed16 >> 8)  & 0x0Fu;
    uint32_t b3 = (packed16 >> 12) & 0x0Fu;
    uint32_t h01_u = 0x64006400u | b0 | (b1 << 16);
    uint32_t h23_u = 0x64006400u | b2 | (b3 << 16);
    const uint32_t bias_u = 0x64086408u; // __half2(1032.0h, 1032.0h) = 1024 + 8
    const __half2 bias_h = *reinterpret_cast<const __half2*>(&bias_u);
    __half2 h01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias_h);
    __half2 h23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias_h);
    float2 f01 = __half22float2(h01);
    float2 f23 = __half22float2(h23);
    return make_float4(f01.x, f01.y, f23.x, f23.y);
}

// Per-row e_base BF12 2-plane dequant (Parakeet / Cohere2):
//   Plane 0 (p0): uint8 = (sign << 7) | mant7
//   Plane 1 (p1): uint4 = e_code (0 = exact 0 or CSR-escaped; 1..15 = rel exp)
__device__ __forceinline__ float tf_bf12_scalar(uint32_t p0, uint32_t ec, uint32_t eb_m1) {
    uint32_t f32 = ((p0 & 0x80u) << 24) | ((ec + eb_m1) << 23) | ((p0 & 0x7Fu) << 16);
    return ec ? __uint_as_float(f32) : 0.0f;
}

__device__ __forceinline__ float4 tf_bf12x4_to_float4(uint32_t p0_4, uint32_t p1_16, uint32_t eb_m1) {
    float w0 = tf_bf12_scalar( p0_4        & 0xFFu,  p1_16        & 0x0Fu, eb_m1);
    float w1 = tf_bf12_scalar((p0_4 >>  8) & 0xFFu, (p1_16 >>  4) & 0x0Fu, eb_m1);
    float w2 = tf_bf12_scalar((p0_4 >> 16) & 0xFFu, (p1_16 >>  8) & 0x0Fu, eb_m1);
    float w3 = tf_bf12_scalar((p0_4 >> 24) & 0xFFu, (p1_16 >> 12) & 0x0Fu, eb_m1);
    return make_float4(w0, w1, w2, w3);
}

// Fixed-exponent 2-plane BF12 unpack into __half2 -> float4 (Whisper / Moonshine)
__device__ __forceinline__ float4 tf_bf12x4_fixed_to_float4(uint32_t hi32, uint32_t lo16) {
    uint32_t h01 = __byte_perm(hi32, 0u, 0x4140u);
    uint32_t h23 = __byte_perm(hi32, 0u, 0x4342u);
    uint32_t b01 = ((h01 & 0x00800080u) << 8) | ((h01 & 0x007F007Fu) << 7)
                 | ((lo16 & 0x000Fu) << 3)    | ((lo16 & 0x00F0u) << 15);
    uint32_t b23 = ((h23 & 0x00800080u) << 8) | ((h23 & 0x007F007Fu) << 7)
                 | ((lo16 & 0x0F00u) >> 5)    | ((lo16 & 0xF000u) << 7);
    float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&b01));
    float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&b23));
    return make_float4(f01.x, f01.y, f23.x, f23.y);
}

// ---------------------------------------------------------------------------
// Streaming Global Load Hints (ld.global.cs -> L2::evict_first on Ampere+)
// Avoids thrashing L2 cache with streamed weights / KV tiles!
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint4 tf_ld_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 tf_ld_cs_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t tf_ld_cs_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 tf_ld_cs_f4(const void* ptr) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t tf_ld_cs_u16(const void* ptr) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
    return v;
}

// L2-sticky 16B float4 load for recurrent state tensors (e.g. Gated DeltaNet state S) on sm_80+.
__device__ __forceinline__ float4 tf_ld_evict_last_f4(const void* ptr) {
#if __CUDA_ARCH__ >= 800
    unsigned long long policy;
    float4 v;
    asm volatile(
        "createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n"
        "ld.global.L2::cache_hint.v4.f32 {%1, %2, %3, %4}, [%5], %0;\n"
        : "=l"(policy), "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const float4*>(ptr);
#endif
}

// L2-coherent (L1-bypass) global load for lock-free cross-CTA split-K reductions!
__device__ __forceinline__ float tf_ld_cg_f32(const void* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

// ---------------------------------------------------------------------------
// Warp-Shuffle & Block Reductions
// ---------------------------------------------------------------------------
__device__ __forceinline__ float tf_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// One warp's part of a matrix row of up to 256 * L FP16 weights, eight per lane and load. load() only asks for them, so
// they travel together with whatever else the kernel asks for before its first use of any of it.
template <int L>
struct TfF16Row {
    uint4 bits[L];
    __device__ __forceinline__ void load(const __half* w, int K) {
        const int first = (int)(threadIdx.x & 31) * 8;
        #pragma unroll
        for (int i = 0; i < L; ++i)
            if (first + 256 * i < K) bits[i] = *reinterpret_cast<const uint4*>(w + first + 256 * i);
    }
    __device__ __forceinline__ float dot(int i, float4 x0, float4 x1) const {
        return tf_dot4(tf_unpack_half4_u2(make_uint2(bits[i].x, bits[i].y)), x0) + tf_dot4(tf_unpack_half4_u2(make_uint2(bits[i].z, bits[i].w)), x1);
    }
    // The whole row times x, in every lane
    __device__ __forceinline__ float dot(const float* x, int K) const {
        const int first = (int)(threadIdx.x & 31) * 8;
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < L; ++i) {
            const float4* at = reinterpret_cast<const float4*>(x + first + 256 * i);
            if (first + 256 * i < K) sum += dot(i, at[0], at[1]);
        }
        return tf_warp_sum(sum);
    }
};

__device__ __forceinline__ unsigned int tf_warp_sum_u32(unsigned int v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    unsigned int r;
    asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
#else
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
#endif
}

// Order-preserving bijection IEEE-754 f32 <-> u32 for 1-instruction SM >= 80 redux.sync.{max,min}.u32
__device__ __forceinline__ uint32_t tf_f32_to_order(float x) {
    uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float tf_order_to_f32(uint32_t o) {
    return __uint_as_float((o & 0x80000000u) ? (o & 0x7fffffffu) : ~o);
}

__device__ __forceinline__ float tf_warp_max(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(tf_f32_to_order(v)));
    return tf_order_to_f32(r);
#else
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
#endif
}

__device__ __forceinline__ float tf_warp_min(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(tf_f32_to_order(v)));
    return tf_order_to_f32(r);
#else
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
#endif
}

__device__ __forceinline__ int tf_warp_min_i(int v) {
#if __CUDA_ARCH__ >= 800
    int r;
    asm volatile("redux.sync.min.s32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
#else
    v = min(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = min(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = min(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = min(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = min(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
#endif
}

// Block reductions using caller-provided shared float s_buf[32] (supports up to 1024 threads)
__device__ __forceinline__ float tf_block_sum(float v, float* s_buf) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = tf_warp_sum(v);
    if (lane == 0) s_buf[wid] = v;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int i = 0; i < nwarps; ++i) total += s_buf[i];
        s_buf[0] = total;
    }
    __syncthreads();
    return s_buf[0];
}

__device__ __forceinline__ float tf_block_max(float v, float* s_buf) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = tf_warp_max(v);
    if (lane == 0) s_buf[wid] = v;
    __syncthreads();
    if (tid == 0) {
        float total = s_buf[0];
        for (int i = 1; i < nwarps; ++i) total = fmaxf(total, s_buf[i]);
        s_buf[0] = total;
    }
    __syncthreads();
    return s_buf[0];
}

__device__ __forceinline__ float tf_block_min(float v, float* s_buf) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = tf_warp_min(v);
    if (lane == 0) s_buf[wid] = v;
    __syncthreads();
    if (tid == 0) {
        float total = s_buf[0];
        for (int i = 1; i < nwarps; ++i) total = fminf(total, s_buf[i]);
        s_buf[0] = total;
    }
    __syncthreads();
    return s_buf[0];
}

// Barrier between the one-dimensional blocks of a cooperative launch, for step `step` of `steps` (from 1).
// cooperative_groups.h has one, but it needs headers that a pip install of CUDA leaves out.
// `*arrived` must be zero before the launch, and is zero again after the last step. An ordinary launch may
// start only some of the blocks and then spin here for ever, so use cuLaunchCooperativeKernel.
static __device__ __forceinline__ void tf_grid_sync(unsigned* arrived, unsigned step, unsigned steps) {
    const unsigned blocks = gridDim.x * gridDim.y * gridDim.z;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned before = atomicAdd(arrived, 1u);
        if (step < steps)
            while (*static_cast<volatile unsigned*>(arrived) < step * blocks) {}
        else if (before + 1 == steps * blocks)
            *arrived = 0;
        __threadfence();
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------
// Ampere SM >= 80 Tensor Core + Async Copy PTX Primitives
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define TF_HAS_MMA_SM80 1
#define TF_HAS_MMA_SM75 1

__device__ __forceinline__ unsigned int tf_smem_u32(const void* ptr) {
    return static_cast<unsigned int>(__cvta_generic_to_shared(ptr));
}

// 16B L1-bypass async copy global -> shared (cp.async.cg.shared.global)
__device__ __forceinline__ void tf_cp_async_cg_16(void* smem_dst, const void* gmem_src) {
    unsigned int saddr = tf_smem_u32(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
}

// Predicated 16B async copy with hardware zero-fill when src_bytes == 0!
__device__ __forceinline__ void tf_cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
    unsigned int saddr = tf_smem_u32(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void tf_cp_async_16_zero(void* smem_dst, const void* gmem_src, bool valid) {
    tf_cp_async_cg_16_pred(smem_dst, gmem_src, valid ? 16 : 0);
}

__device__ __forceinline__ void tf_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void tf_cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void tf_cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
}

__device__ __forceinline__ void tf_ldmatrix_x4(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    const void* smem_ptr)
{
    unsigned int addr = tf_smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void tf_ldmatrix_x2(
    unsigned int& r0, unsigned int& r1, const void* smem_ptr)
{
    unsigned int addr = tf_smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void tf_ldmatrix_x2_trans(
    unsigned int& r0, unsigned int& r1, const void* smem_ptr)
{
    unsigned int addr = tf_smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void tf_ldmatrix_x4_trans(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    const void* smem_ptr)
{
    unsigned int addr = tf_smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void tf_mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ void tf_mma_m16n8k16_f16_f32_compat(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3)
{
    tf_mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}

#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
#define TF_HAS_MMA_SM80 0
#define TF_HAS_MMA_SM75 1

__device__ __forceinline__ unsigned int tf_smem_u32(const void* ptr) {
    return static_cast<unsigned int>(__cvta_generic_to_shared(ptr));
}

// Synchronous 16B global->shared fallbacks on Turing sm_75 (no cp.async hardware;
// safe for double-buffered SMEM loops that synchronize with __syncthreads()).
__device__ __forceinline__ void tf_cp_async_cg_16(void* smem_dst, const void* gmem_src) {
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
}

__device__ __forceinline__ void tf_cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
    *reinterpret_cast<uint4*>(smem_dst) = (src_bytes > 0)
        ? *reinterpret_cast<const uint4*>(gmem_src)
        : make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ void tf_cp_async_16_zero(void* smem_dst, const void* gmem_src, bool valid) {
    *reinterpret_cast<uint4*>(smem_dst) = valid
        ? *reinterpret_cast<const uint4*>(gmem_src)
        : make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ void tf_cp_async_commit() {}

template <int N>
__device__ __forceinline__ void tf_cp_async_wait_group() {}

__device__ __forceinline__ void tf_cp_async_wait_all() {}

// Native Turing sm_75 ldmatrix instructions (identical PTX ISA to Ampere+)
__device__ __forceinline__ void tf_ldmatrix_x4(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    const void* smem_ptr)
{
    unsigned int addr = tf_smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void tf_ldmatrix_x2(
    unsigned int& r0, unsigned int& r1, const void* smem_ptr)
{
    unsigned int addr = tf_smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void tf_ldmatrix_x2_trans(
    unsigned int& r0, unsigned int& r1, const void* smem_ptr)
{
    unsigned int addr = tf_smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void tf_ldmatrix_x4_trans(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    const void* smem_ptr)
{
    unsigned int addr = tf_smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

// Turing sm_75 native Tensor Core mma.sync.m16n8k8 (identical fragment layout split across k=0..7 and k=8..15!)
__device__ __forceinline__ void tf_mma_m16n8k16_f16_f32_compat(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3)
{
    float t0, t1, t2, t3;
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
        : "r"(a0), "r"(a1), "r"(b0),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a2), "r"(a3), "r"(b1),
          "f"(t0), "f"(t1), "f"(t2), "f"(t3)
    );
}

#else
#define TF_HAS_MMA_SM80 0
#define TF_HAS_MMA_SM75 0

// Without tensor cores: the same product with the same fragments, each pair of values fetched from the lane that holds it.
__device__ __forceinline__ void tf_mma_m16n8k16_f16_f32_compat(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3)
{
    const int lane = (int)threadIdx.x & 31, row = lane >> 2, column = (lane & 3) * 2;
    const unsigned a[4] = { a0, a1, a2, a3 }, b[2] = { b0, b1 };
    auto from = [](unsigned v, int source) {
        const unsigned pair = __shfl_sync(0xffffffffu, v, source);
        return __half22float2(*reinterpret_cast<const __half2*>(&pair));
    };
    float d[4] = { c0, c1, c2, c3 };
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 v[2] = { from(a[i / 4 * 2], 4 * row + i % 4), from(a[i / 4 * 2 + 1], 4 * row + i % 4) };
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float2 x = from(b[i / 4], 4 * (column + j) + i % 4);
            d[j] = fmaf(v[0].x, x.x, fmaf(v[0].y, x.y, d[j]));
            d[2 + j] = fmaf(v[1].x, x.x, fmaf(v[1].y, x.y, d[2 + j]));
        }
    }
    d0 = d[0]; d1 = d[1]; d2 = d[2]; d3 = d[3];
}
#endif

// =========================================================================
// Decoder steps: few rows, so a kernel asks for all its memory before it looks at any of it
// =========================================================================
// FP16 matrices as tf_project_tiles reads them: 16 rows at a time, 16 columns after 16 columns, and those 256 values as
// sixteen bytes for each lane of a warp. Rows left over when 16 does not divide their number are in a buffer of their own,
// `tail`, which has room for all 16. Returns where columns col and col + 1 of a row are, col even.
__device__ __forceinline__ const unsigned* tf_tile_at(const void* w, const void* tail, int N, int K, int row, int col) {
    const int whole = N & ~15, in_tail = row >= whole;
    if (in_tail) row -= whole;
    return reinterpret_cast<const unsigned*>(in_tail ? tail : w) + (size_t)(row >> 4) * 8 * K + (col >> 4) * 128
        + ((row & 7) * 4 + ((col & 7) >> 1)) * 4 + ((row >> 3) & 1) + ((col >> 3) & 1) * 2;
}

// Copies a matrix from rows to that layout or back, two values per thread.
__device__ __forceinline__ void tf_retile(const unsigned* src, unsigned* dst, unsigned* tail, int N, int K, int to_tiles) {
    const int at = (int)(blockIdx.x * blockDim.x + threadIdx.x), pairs = K / 2;
    if (at >= N * pairs) return;
    const int row = at / pairs, col = at % pairs * 2;
    if (to_tiles) *const_cast<unsigned*>(tf_tile_at(dst, tail, N, K, row, col)) = src[at];
    else dst[at] = *tf_tile_at(src, tail, N, K, row, col);
}

// Weights that were BF16 have 7 bits of fraction, so after a power of two that brings a matrix below 2 they fit in 12 bits:
// the sign, the low 4 bits of the exponent and the fraction of an FP16 number. Exact from 2^-14 on, within 2^-22 below.
// Four tiles of a lane take 48 bytes: the pairs p < 3 of tile j < 3 are word p of j, its fourth pair is in their spare bits,
// and tile 3 has the last words. N must be a multiple of 16, K of 64. scale: what multiplies the products to undo the power.
__device__ __forceinline__ unsigned tf_unpack12(unsigned pair) { return (pair & 0x80008000u) | ((pair >> 1) & 0x3ff83ff8u); }
__device__ __forceinline__ uint4 tf_unpack12(unsigned x, unsigned y, unsigned z) {
    const unsigned last = ((x & 0x000f000fu) << 12) | ((y & 0x000f000fu) << 8) | ((z & 0x000f000fu) << 4);
    return make_uint4(tf_unpack12(x), tf_unpack12(y), tf_unpack12(z), tf_unpack12(last));
}

// The largest magnitude, as FP16 bits, and how many values of 2^-14 and more need more than 7 bits of fraction.
__device__ __forceinline__ void tf_survey12(const unsigned* src, int pairs, unsigned* top, unsigned* finer) {
    const int at = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    unsigned most = 0, count = 0;
    if (at < pairs) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned m = (src[at] >> 16 * i) & 0x7fffu;
            most = max(most, m);
            count += m >= 0x400u && (m & 7u);
        }
    }
    atomicMax(top, most);
    if (count) atomicAdd(finer, count);
}

// Packs rows of FP16 times `power`, a power of two. source(n): the row of src that is row n.
template <class Source>
__device__ __forceinline__ void tf_pack12(const __half* src, uint4* dst, int N, int K, float power, Source source) {
    const int at = (int)(blockIdx.x * blockDim.x + threadIdx.x), lane = at & 31, fours = K / 64, four = at / 32 % fours, tile = at / 32 / fours;
    if (tile >= N / 16) return;
    unsigned word[4][3];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned pair[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const __half* from = src + (size_t)source(tile * 16 + (lane >> 2) + 8 * (p & 1)) * K + four * 64 + j * 16 + (lane & 3) * 2 + 8 * (p >> 1);
            pair[p] = 0;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const __half h = __float2half(__half2float(from[i]) * power);
                const unsigned bits = *reinterpret_cast<const unsigned short*>(&h);
                pair[p] |= (((bits & 0x8000u) >> 4) | min(((bits & 0x7fffu) + 4u) >> 3, 0x7ffu)) << (16 * i);
            }
        }
        #pragma unroll
        for (int p = 0; p < 3; ++p) word[j][p] = pair[p] << 4 | ((pair[3] >> (8 - 4 * p)) & 0x000f000fu);
    }
    #pragma unroll
    for (int j = 0; j < 3; ++j) dst[((size_t)tile * fours + four) * 96 + 32 * j + lane] = make_uint4(word[j][0], word[j][1], word[j][2], word[3][j]);
}

// The row of a SwiGLU matrix, N / 2 rows of the gate before those it multiplies, that is row n when the two take turns of
// eight, so that a tile has both factors of eight outputs.
__device__ __forceinline__ int tf_swiglu_row(int n, int N) { return (n >> 4) * 8 + (n & 7) + ((n >> 3) & 1) * (N / 2); }

// Columns col and col + 1 of a row, col even.
__device__ __forceinline__ float2 tf_pair12(const void* w, int K, int row, int col, float scale) {
    const int lane = (row & 7) * 4 + ((col & 7) >> 1), p = ((row >> 3) & 1) + ((col >> 3) & 1) * 2, j = (col >> 4) & 3;
    const unsigned* at = reinterpret_cast<const unsigned*>(reinterpret_cast<const uint4*>(w) + ((size_t)(row >> 4) * (K / 64) + (col >> 6)) * 96 + lane);
    unsigned word[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) word[i] = j < 3 ? at[j * 128 + i] : at[i * 128 + 3];
    const uint4 all = tf_unpack12(word[0], word[1], word[2]);
    const unsigned pair = p < 2 ? (p == 0 ? all.x : all.y) : (p == 2 ? all.z : all.w);
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&pair));
    return make_float2(v.x * scale, v.y * scale);
}

// Two FP32 numbers as two pairs of FP16: the nearest ones, and what those leave out.
__device__ __forceinline__ uint2 tf_split_pair(float2 v) {
    const __half2 near = __floats2half2_rn(v.x, v.y);
    const float2 of = __half22float2(near);
    const __half2 rest = __floats2half2_rn(v.x - of.x, v.y - of.y);
    return make_uint2(*reinterpret_cast<const unsigned*>(&near), *reinterpret_cast<const unsigned*>(&rest));
}

// store(n, b, y) for the rows n = blockIdx.x * 16 ... of W and each of up to eight inputs b: y = W[n] . X[b] + bias[n] +
// add[b, n]. bias, add: null for none. X is multiplied in two parts of 16 bits, see tf_split_pair: the second product is
// free, as the weights take longer to arrive. BITS: 12 for weights from tf_pack12. A warp takes 16 * TILES columns, so the
// block has 32 threads for every 16 * TILES of K. `inputs` of them may be read and live() of them are wanted. It is called
// when everything is on its way, so it may look at what the caller has just loaded.
template <int TILES, int BITS = 16, class Live, class Store>
__device__ __forceinline__ void tf_project_tiles(const float* X, const uint4* W, const uint4* tail, const float* bias, const float* add,
                                                 int N, int K, int inputs, Live live, Store store, float scale = 1.0f) {
    constexpr int AHEAD = TILES < 12 ? TILES : 12; // tiles a warp has on their way at once
    static_assert(BITS == 16 || (BITS == 12 && TILES % 4 == 0), "weights of 16 bits, or of 12 in fours of tiles");
    __shared__ float4 parts[16][32];
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = (int)blockDim.x >> 5;
    const int row = lane >> 2, pair = (lane & 3) * 2, k0 = warp * 16 * TILES + pair;
    const int n[2] = { (int)blockIdx.x * 16 + row, (int)blockIdx.x * 16 + row + 8 };
    const float2* x = reinterpret_cast<const float2*>(X + (size_t)row * K + k0);
    const uint4* w = ((int)blockIdx.x + 1) * 16 <= N ? W + (size_t)blockIdx.x * (K * BITS / 8) : tail;
    w += warp * (TILES * BITS / 16) * 32 + lane;

    uint4 a[AHEAD];
    unsigned rest[3]; // of 12 bits: the words of a fourth tile
    float2 in[AHEAD][2];
    auto load = [&](int i) {
        if (BITS == 16) a[i % AHEAD] = w[32 * i];
        else if (i % 4 < 3) a[i % AHEAD] = w[32 * (i / 4 * 3 + i % 4)];
        #pragma unroll
        for (int j = 0; j < 2; ++j) in[i % AHEAD][j] = row < inputs ? x[8 * i + 4 * j] : make_float2(0.0f, 0.0f);
    };
    float own[4] = {}; // what is added to the products: (n[0], pair), (n[0], pair + 1), (n[1], pair), (n[1], pair + 1)
    #pragma unroll
    for (int i = 0; i < AHEAD; ++i) load(i);
    if (warp == 0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int to = n[i >> 1], b = pair + (i & 1);
            if (to < N && bias) own[i] = bias[to];
            if (to < N && add && b < inputs) own[i] += add[(size_t)b * N + to];
        }
    }
    const int rows = live();
    if (rows <= 0) return;

    float4 d = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < TILES; ++i) {
        uint4 ai = a[i % AHEAD];
        if (BITS == 12 && i % 4 < 3) {
            rest[i % 4] = ai.w;
            ai = tf_unpack12(ai.x, ai.y, ai.z);
        } else if (BITS == 12) {
            ai = tf_unpack12(rest[0], rest[1], rest[2]);
        }
        const uint2 x0 = tf_split_pair(in[i % AHEAD][0]), x1 = tf_split_pair(in[i % AHEAD][1]);
        if (i + AHEAD < TILES) load(i + AHEAD);
        tf_mma_m16n8k16_f16_f32_compat(d.x, d.y, d.z, d.w, ai.x, ai.y, ai.z, ai.w, x0.x, x1.x, d.x, d.y, d.z, d.w);
        tf_mma_m16n8k16_f16_f32_compat(d.x, d.y, d.z, d.w, ai.x, ai.y, ai.z, ai.w, x0.y, x1.y, d.x, d.y, d.z, d.w);
    }
    parts[warp][lane] = d;
    __syncthreads();
    if (warp != 0) return;
    float sum[4] = {};
    for (int j = 0; j < warps; ++j) {
        const float4 part = parts[j][lane];
        sum[0] += part.x;
        sum[1] += part.y;
        sum[2] += part.z;
        sum[3] += part.w;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) own[i] += sum[i] * scale;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int to = n[i >> 1], b = pair + (i & 1);
        if (to < N && b < rows) store(to, b, own[i]);
    }
}

// One head of attention for up to ROWS queries of DH values (64 or 128), in blocks of 256 threads with up to 256 keys each:
// this one has the keys at(0) ... at(keys - 1), offsets into K and V. A thread scores one key for every row, then a warp
// adds up the values, so no key costs a shuffle. The last of the `splits` blocks of a head merges them in `partials`,
// [ROWS, splits, DH + 2], and counts them in *arrivals, zero between launches. store(b, d, y) for each row b.
// inputs, live(): as above.
template <int ROWS, int DH, class At, class Live, class Store>
__device__ __forceinline__ void tf_attend(const float* Q, int stride, const __half* K, const __half* V, At at, int keys, int split, int splits,
                                          float* partials, unsigned* arrivals, int inputs, Live live, float scale, Store store) {
    constexpr int KEYS = 32, PAIRS = DH / 64, SPAN = DH + 2; // KEYS: of a warp in the second pass
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) float q[ROWS][DH];
    __shared__ float weight[ROWS][256], sums[8][ROWS][DH];
    __shared__ float2 peaks[8][ROWS]; // of a warp: the largest score, the sum of the weights
    __shared__ unsigned arrival;

    uint4 key[DH / 8];
    unsigned value[KEYS][PAIRS];
    float mine[4] = {};
    if (tid < keys) {
        const uint4* k = reinterpret_cast<const uint4*>(K + at(tid));
        #pragma unroll
        for (int i = 0; i < DH / 8; ++i) key[i] = k[i];
    }
    #pragma unroll
    for (int i = 0; i < KEYS; ++i) {
        if (warp + 8 * i >= keys) continue;
        const __half* v = V + at(warp + 8 * i);
        if (PAIRS == 1) value[i][0] = reinterpret_cast<const unsigned*>(v)[lane];
        else {
            const uint2 two = reinterpret_cast<const uint2*>(v)[lane];
            value[i][0] = two.x;
            value[i][PAIRS - 1] = two.y;
        }
    }
    #pragma unroll
    for (int i = 0; i < (ROWS * DH + 255) / 256; ++i) {
        const int to = tid + 256 * i, b = to / DH;
        if (b < inputs && b < ROWS) mine[i] = Q[(size_t)b * stride + to % DH];
    }
    const int rows = live();
    if (rows <= 0) return;
    #pragma unroll
    for (int i = 0; i < (ROWS * DH + 255) / 256; ++i) if (tid + 256 * i < ROWS * DH) q[0][tid + 256 * i] = mine[i] * scale;
    __syncthreads();

    float score[ROWS];
    #pragma unroll
    for (int b = 0; b < ROWS; ++b) {
        score[b] = -INFINITY;
        if (tid < keys) {
            const float4* qb = reinterpret_cast<const float4*>(q[b]);
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < DH / 8; ++i)
                sum += tf_dot4(tf_unpack_half4_u2(make_uint2(key[i].x, key[i].y)), qb[2 * i]) + tf_dot4(tf_unpack_half4_u2(make_uint2(key[i].z, key[i].w)), qb[2 * i + 1]);
            score[b] = sum;
        }
        const float top = tf_warp_max(score[b]);
        if (lane == 0) peaks[warp][b].x = top;
    }
    __syncthreads();
    #pragma unroll
    for (int b = 0; b < ROWS; ++b) {
        float top = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 8; ++j) top = fmaxf(top, peaks[j][b].x);
        const float w = tid < keys ? __expf(tf_clampf(score[b] - top, -80.0f, 0.0f)) : 0.0f, sum = tf_warp_sum(w);
        weight[b][tid] = w;
        if (lane == 0) peaks[warp][b].y = sum;
    }
    __syncthreads();

    float2 out[ROWS][PAIRS];
    #pragma unroll
    for (int i = 0; i < ROWS * PAIRS; ++i) out[i / PAIRS][i % PAIRS] = make_float2(0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < KEYS; ++i) {
        const int t = warp + 8 * i;
        if (t >= keys) break;
        #pragma unroll
        for (int j = 0; j < PAIRS; ++j) {
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&value[i][j]));
            #pragma unroll
            for (int b = 0; b < ROWS; ++b) {
                const float w = weight[b][t];
                out[b][j].x = fmaf(w, v.x, out[b][j].x);
                out[b][j].y = fmaf(w, v.y, out[b][j].y);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < ROWS; ++b)
        #pragma unroll
        for (int j = 0; j < PAIRS; ++j) reinterpret_cast<float2*>(sums[warp][b])[lane * PAIRS + j] = out[b][j];
    __syncthreads();

    auto total = [&](int b) { // of the block: the largest score, the sum of the weights
        float2 of = make_float2(-INFINITY, 0.0f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) of = make_float2(fmaxf(of.x, peaks[j][b].x), of.y + peaks[j][b].y);
        return of;
    };
    auto sum = [&](int to) {
        float of = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) of += sums[j][0][to];
        return of;
    };
    if (splits == 1) {
        for (int to = tid; to < rows * DH; to += 256) store(to / DH, to % DH, sum(to) / total(to / DH).y);
        return;
    }
    volatile float* shared = partials;
    for (int to = tid; to < rows * DH; to += 256) shared[((to / DH) * splits + split) * SPAN + to % DH] = sum(to);
    if (tid < rows) {
        const float2 of = total(tid);
        shared[(tid * splits + split) * SPAN + DH] = of.x;
        shared[(tid * splits + split) * SPAN + DH + 1] = of.y;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) arrival = atomicInc(arrivals, splits - 1);
    __syncthreads();
    if (arrival != (unsigned)splits - 1) return;
    __threadfence();
    for (int to = tid; to < rows * DH; to += 256) {
        volatile float* row = shared + (to / DH) * splits * SPAN;
        float top = -INFINITY, all = 0.0f, y = 0.0f;
        for (int first = 0; first < splits; first += 8) {
            float peak[8], weights[8], part[8], next = top;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                volatile float* at_split = row + (first + j) * SPAN;
                const bool there = first + j < splits;
                peak[j] = there ? at_split[DH] : -INFINITY;
                weights[j] = there ? at_split[DH + 1] : 0.0f;
                part[j] = there ? at_split[to % DH] : 0.0f;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) next = fmaxf(next, peak[j]);
            const float old = __expf(tf_clampf(top - next, -80.0f, 0.0f));
            all *= old;
            y *= old;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float w = __expf(tf_clampf(peak[j] - next, -80.0f, 0.0f));
                all = fmaf(weights[j], w, all);
                y = fmaf(part[j], w, y);
            }
            top = next;
        }
        store(to / DH, to % DH, y / all);
    }
}

// ---------------------------------------------------------------------------
// Opt-in fused residual + LayerNorm / RMSNorm + FP16 cast (-DTF_CUDA_CORE_FUSED_NORM=1)
// ---------------------------------------------------------------------------
// Not compiled into engine modules unless requested (no extra NVRTC time / cubin size for the engines).
//   h[r, :] = x[r, :] + residual[r, :]                      (f32, the residual stream; may alias x or residual)
//   y[r, :] = half(norm(h[r, :]) * w (+ b))                 (LayerNorm: centred; RMSNorm: h / rms(h))
// One block per row; blockDim.x a multiple of 32 in [32, 1024] (launch through tfcuda::launch_fused_residual_norm,
// which checks it; 128 recommended). The row is read from DRAM once:
//   - D % 4 == 0 and 16 B aligned x / residual / h / w / b (8 B y): ld.global.cs float4 loads of x / residual
//     (streamed, evict-first; w / b go through __ldg), cached in NV float4 registers per thread (D <= 16 * T);
//   - any other D (odd widths, unaligned rows): scalar loads cached in NS floats per thread (D <= 16 * T);
//   - wider rows: one streaming pass (h stored, moments) + one output pass re-reading this thread's own h.
// LayerNorm moments are shifted by s = h[0] (one value of the row, so |mean - s| ~ std): one reduction of
// (sum z, sum z^2), z = h - s, and y = fma(h - s, rstd, -mean_z * rstd) is evaluated in shifted coordinates, so
// mean = s + mean_z is never rounded to f32 (x = [2^24, 2^24 + 2] gives [-1, 1], not [0, 2]).
#if defined(TF_CUDA_CORE_FUSED_NORM) && TF_CUDA_CORE_FUSED_NORM
struct TfFusedNormParams { int M, D; float eps; int has_bias; };

// (sum a.x, sum a.y) over the block, returned to every thread; one barrier. sbuf: 64 floats, one use per row.
__device__ __forceinline__ float2 tf_fn_block_sum2(float2 a, float* sbuf) {
    a.x = tf_warp_sum(a.x);
    a.y = tf_warp_sum(a.y);
    if ((threadIdx.x & 31) == 0) { sbuf[threadIdx.x >> 5] = a.x; sbuf[32 + (threadIdx.x >> 5)] = a.y; }
    __syncthreads();
    float2 t = make_float2(0.0f, 0.0f);
    const int nw = (int)((blockDim.x + 31) >> 5);
    for (int i = 0; i < nw; ++i) { t.x += sbuf[i]; t.y += sbuf[32 + i]; }
    return t;
}

// (rstd, -mean_z * rstd) from the block moments of z = h - shift (RMS: z = h, no centring).
template <bool RMS>
__device__ __forceinline__ float2 tf_fn_scale(float2 a, float* sbuf, int D, float eps) {
    const float invD = 1.0f / (float)D;
    if (RMS) {
        a.y = tf_fn_block_sum2(make_float2(0.0f, a.y), sbuf).y * invD;
        return make_float2(rsqrtf(a.y + eps), 0.0f);
    }
    a = tf_fn_block_sum2(a, sbuf);
    const float mz = a.x * invD, rstd = rsqrtf(fmaxf(a.y * invD - mz * mz, 0.0f) + eps);
    return make_float2(rstd, -mz * rstd);
}

__device__ __forceinline__ float4 tf_fn_ldg4(const float* p) { return __ldg(reinterpret_cast<const float4*>(p)); }

template <int NV, bool RMS>
__device__ __forceinline__ void tf_fused_norm_row_v4(
    const float* xr, const float* rr, const float* w, const float* b, bool has_b,
    float* hr, __half* yr, int D, float eps, float sh, float* sbuf)
{
    const int D4 = D >> 2, T = (int)blockDim.x, it = (int)threadIdx.x;
    float4 c[NV];
    float2 a = make_float2(0.0f, 0.0f);
    #pragma unroll
    for (int k = 0; k < NV; ++k) {
        const int i = it + k * T;
        float4 v = make_float4(sh, sh, sh, sh);   // padded lanes contribute z = 0
        if (i < D4) {
            const float4 xv = tf_ld_cs_f4(xr + 4 * i), rv = tf_ld_cs_f4(rr + 4 * i);
            v = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
        }
        c[k] = v;
        const float4 z = make_float4(v.x - sh, v.y - sh, v.z - sh, v.w - sh);
        a.x += (z.x + z.y) + (z.z + z.w);
        a.y += tf_dot4(z, z);
    }
    const float2 sc = tf_fn_scale<RMS>(a, sbuf, D, eps);
    #pragma unroll
    for (int k = 0; k < NV; ++k) {
        const int i = it + k * T;
        if (i < D4) {
            *reinterpret_cast<float4*>(hr + 4 * i) = c[k];   // after the barrier: safe when h aliases x / r
            const float4 wv = tf_fn_ldg4(w + 4 * i);
            float4 o = make_float4(fmaf(c[k].x - sh, sc.x, sc.y) * wv.x, fmaf(c[k].y - sh, sc.x, sc.y) * wv.y,
                                   fmaf(c[k].z - sh, sc.x, sc.y) * wv.z, fmaf(c[k].w - sh, sc.x, sc.y) * wv.w);
            if (has_b) {
                const float4 bv = tf_fn_ldg4(b + 4 * i);
                o = make_float4(o.x + bv.x, o.y + bv.y, o.z + bv.z, o.w + bv.w);
            }
            *reinterpret_cast<uint2*>(yr + 4 * i) = tf_pack_float4_u2(o);
        }
    }
}

// Any D / alignment, row cached as NS scalars per thread (element i = tid + k * T: coalesced).
template <int NS, bool RMS>
__device__ __forceinline__ void tf_fused_norm_row_s(
    const float* xr, const float* rr, const float* w, const float* b, bool has_b,
    float* hr, __half* yr, int D, float eps, float sh, float* sbuf)
{
    const int T = (int)blockDim.x, it = (int)threadIdx.x;
    float c[NS];
    float2 a = make_float2(0.0f, 0.0f);
    #pragma unroll
    for (int k = 0; k < NS; ++k) {
        const int i = it + k * T;
        const float v = (i < D) ? xr[i] + rr[i] : sh;
        c[k] = v;
        const float z = v - sh;
        a.x += z;
        a.y = fmaf(z, z, a.y);
    }
    const float2 sc = tf_fn_scale<RMS>(a, sbuf, D, eps);
    #pragma unroll
    for (int k = 0; k < NS; ++k) {
        const int i = it + k * T;
        if (i < D) {
            hr[i] = c[k];
            float o = fmaf(c[k] - sh, sc.x, sc.y) * __ldg(w + i);
            if (has_b) o += __ldg(b + i);
            yr[i] = __float2half_rn(o);
        }
    }
}

// Rows wider than the register cache: pass 1 forms h (stored) and the moments, pass 2 re-reads this thread's own
// h elements (no cross-thread dependency). Vector loads when vec.
template <bool RMS>
__device__ __forceinline__ void tf_fused_norm_row_wide(
    const float* xr, const float* rr, const float* w, const float* b, bool has_b,
    float* hr, __half* yr, int D, float eps, float sh, bool vec, float* sbuf)
{
    const int T = (int)blockDim.x, it = (int)threadIdx.x;
    float2 a = make_float2(0.0f, 0.0f);
    if (vec) {
        for (int i = it; i < (D >> 2); i += T) {
            const float4 xv = tf_ld_cs_f4(xr + 4 * i), rv = tf_ld_cs_f4(rr + 4 * i);
            const float4 v = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
            *reinterpret_cast<float4*>(hr + 4 * i) = v;
            const float4 z = make_float4(v.x - sh, v.y - sh, v.z - sh, v.w - sh);
            a.x += (z.x + z.y) + (z.z + z.w);
            a.y += tf_dot4(z, z);
        }
    } else {
        for (int i = it; i < D; i += T) {
            const float v = xr[i] + rr[i];
            hr[i] = v;
            const float z = v - sh;
            a.x += z;
            a.y = fmaf(z, z, a.y);
        }
    }
    const float2 sc = tf_fn_scale<RMS>(a, sbuf, D, eps);
    if (vec) {
        for (int i = it; i < (D >> 2); i += T) {
            const float4 v = *reinterpret_cast<const float4*>(hr + 4 * i), wv = tf_fn_ldg4(w + 4 * i);
            float4 o = make_float4(fmaf(v.x - sh, sc.x, sc.y) * wv.x, fmaf(v.y - sh, sc.x, sc.y) * wv.y,
                                   fmaf(v.z - sh, sc.x, sc.y) * wv.z, fmaf(v.w - sh, sc.x, sc.y) * wv.w);
            if (has_b) {
                const float4 bv = tf_fn_ldg4(b + 4 * i);
                o = make_float4(o.x + bv.x, o.y + bv.y, o.z + bv.z, o.w + bv.w);
            }
            *reinterpret_cast<uint2*>(yr + 4 * i) = tf_pack_float4_u2(o);
        }
    } else {
        for (int i = it; i < D; i += T) {
            float o = fmaf(hr[i] - sh, sc.x, sc.y) * __ldg(w + i);
            if (has_b) o += __ldg(b + i);
            yr[i] = __float2half_rn(o);
        }
    }
}

template <bool RMS>
__device__ __forceinline__ void tf_fused_residual_norm_impl(
    const float* x, const float* residual, const float* w, const float* b,
    float* h, __half* y, const TfFusedNormParams& p)
{
    const int row = (int)blockIdx.x;
    if (row >= p.M || p.D <= 0) return;   // uniform per block, ahead of every barrier
    __shared__ float sbuf[64];
    const size_t off = (size_t)row * (size_t)p.D;
    const float* xr = x + off; const float* rr = residual + off;
    float* hr = h + off; __half* yr = y + off;
    const bool has_b = p.has_bias != 0;
    const int D = p.D, T = (int)blockDim.x;
    const bool vec = (D & 3) == 0 &&
        ((((size_t)xr | (size_t)rr | (size_t)hr | (size_t)w | (size_t)(has_b ? b : w)) & 15) == 0) &&
        (((size_t)yr & 7) == 0);
    // Shift: h[0] = x[0] + residual[0], read by every thread before any h store. The cached paths store h only
    // after their reduction barrier; the wide path stores in pass 1, so a barrier orders the shift read first.
    // RMSNorm reads the same row head and turns it into an exact +0 (fminf(|h0|, 0) is 0 for every h0, NaN and
    // Inf included, so no value of h0 reaches y). Both kernels therefore issue the same memory instructions:
    // without this plain (normal-priority) row-head load the RMS kernel ran 512x1024 at 7.6 us vs LayerNorm's
    // 5.6 us on an RTX 3090 (its evict-first-only stream lost the L2 residency LayerNorm keeps at a footprint
    // just above the 6 MB L2); with it RMS <= LN on every benchmarked shape (bench_core_fusion --only rmsln).
    // In the RMS wide path h[0] may be written while another thread reads x[0]; the value is discarded.
    const float h0 = xr[0] + rr[0];
    const float sh = RMS ? fminf(fabsf(h0), 0.0f) : h0;
    const int D4 = D >> 2;
    if (vec && D4 <= T)            tf_fused_norm_row_v4<1, RMS>(xr, rr, w, b, has_b, hr, yr, D, p.eps, sh, sbuf);
    else if (vec && D4 <= 4 * T)   tf_fused_norm_row_v4<4, RMS>(xr, rr, w, b, has_b, hr, yr, D, p.eps, sh, sbuf);
    else if (!vec && D <= 4 * T)   tf_fused_norm_row_s<4, RMS>(xr, rr, w, b, has_b, hr, yr, D, p.eps, sh, sbuf);
    else if (!vec && D <= 16 * T)  tf_fused_norm_row_s<16, RMS>(xr, rr, w, b, has_b, hr, yr, D, p.eps, sh, sbuf);
    else {
        if (!RMS) __syncthreads();
        tf_fused_norm_row_wide<RMS>(xr, rr, w, b, has_b, hr, yr, D, p.eps, sh, vec, sbuf);
    }
}

extern "C" __global__ void tf_core_fused_residual_layernorm_f16(
    const float* x, const float* residual, const float* w, const float* b, float* h, __half* y, TfFusedNormParams p)
{
    tf_fused_residual_norm_impl<false>(x, residual, w, b, h, y, p);
}

extern "C" __global__ void tf_core_fused_residual_rmsnorm_f16(
    const float* x, const float* residual, const float* w, const float* b, float* h, __half* y, TfFusedNormParams p)
{
    tf_fused_residual_norm_impl<true>(x, residual, w, b, h, y, p);
}
#endif // TF_CUDA_CORE_FUSED_NORM

// =========================================================================
// Shared Q4_g32 (4-bit symmetric [-7..+7] biased by +8, group-32 FP16 scale)
// Uses Zero-I2F vectorized __half2 tf_q4x4_to_float4() defined above.
// =========================================================================

// Vectorized 16-byte uint4 Q8_g32 dot (16 int8 weights per lane, 1 FP16 scale load)
__device__ __forceinline__ float tf_dot16_q8_g32(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
    int row, int K, int k, float4 x0, float4 x1, float4 x2, float4 x3)
{
    const size_t e = (size_t)row * (size_t)K + (size_t)k;
    const uint4 u = tf_ld_cs_u4(W0 + e);
    const uint16_t sb = tf_ld_cs_u16(W1 + ((size_t)row * (size_t)(K >> 5) + (size_t)(k >> 5)) * 2);
    const float s = __half2float(__ushort_as_half(sb));
    return s * ((tf_dot4(tf_q8x4_to_float4(u.x), x0) + tf_dot4(tf_q8x4_to_float4(u.y), x1)) +
                (tf_dot4(tf_q8x4_to_float4(u.z), x2) + tf_dot4(tf_q8x4_to_float4(u.w), x3)));
}

// Vectorized 8-byte uint2 Q4_g32 dot (16 weights per lane -> HALF the DRAM bytes of Q8!)
__device__ __forceinline__ float tf_dot16_q4_g32(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
    int row, int K, int k, float4 x0, float4 x1, float4 x2, float4 x3)
{
    const size_t e = (size_t)row * (size_t)K + (size_t)k;
    const uint2 u = tf_ld_cs_u2(W0 + (e >> 1));
    const uint16_t sb = tf_ld_cs_u16(W1 + ((size_t)row * (size_t)(K >> 5) + (size_t)(k >> 5)) * 2);
    const float s = __half2float(__ushort_as_half(sb));
    return s * ((tf_dot4(tf_q4x4_to_float4(u.x), x0) + tf_dot4(tf_q4x4_to_float4(u.x >> 16), x1)) +
                (tf_dot4(tf_q4x4_to_float4(u.y), x2) + tf_dot4(tf_q4x4_to_float4(u.y >> 16), x3)));
}

// In-register int16 quantized activation chunk for multi-row Q4_g32 dp2a.lo/hi.s32.u32 GEMV.
// Amortizes 16-element activation quantization across 4-8 output rows per warp with zero extra
// launches or shared memory, cutting Q4 unpack ALU by ~5.5x (rel_l2 ~1.4e-5 vs FP32 dot).
struct TfXq16Q4 {
    uint32_t p[8];
    int neg8_sum;
    float sx;
};

__device__ __forceinline__ uint32_t tf_pack_i16x2(int a, int b) {
    return ((uint32_t)(a & 0xFFFF)) | (((uint32_t)(b & 0xFFFF)) << 16);
}

__device__ __forceinline__ int tf_dp2a_lo_s32_u32(int a, unsigned int b, int c) {
    int d;
    asm("dp2a.lo.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ int tf_dp2a_hi_s32_u32(int a, unsigned int b, int c) {
    int d;
    asm("dp2a.hi.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ TfXq16Q4 tf_quant_x16_q4_dp2a(float4 x0, float4 x1, float4 x2, float4 x3) {
    float amax = fmaxf(fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w))),
                       fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
    amax = fmaxf(amax, fmaxf(fmaxf(fmaxf(fabsf(x2.x), fabsf(x2.y)), fmaxf(fabsf(x2.z), fabsf(x2.w))),
                             fmaxf(fmaxf(fabsf(x3.x), fabsf(x3.y)), fmaxf(fabsf(x3.z), fabsf(x3.w)))));
    TfXq16Q4 q;
    q.sx = amax * (1.0f / 32767.0f);
    const float inv = amax > 0.0f ? (32767.0f / amax) : 0.0f;
    const int i0 = __float2int_rn(x0.x * inv), i1 = __float2int_rn(x0.y * inv);
    const int i2 = __float2int_rn(x0.z * inv), i3 = __float2int_rn(x0.w * inv);
    const int i4 = __float2int_rn(x1.x * inv), i5 = __float2int_rn(x1.y * inv);
    const int i6 = __float2int_rn(x1.z * inv), i7 = __float2int_rn(x1.w * inv);
    const int i8 = __float2int_rn(x2.x * inv), i9 = __float2int_rn(x2.y * inv);
    const int i10 = __float2int_rn(x2.z * inv), i11 = __float2int_rn(x2.w * inv);
    const int i12 = __float2int_rn(x3.x * inv), i13 = __float2int_rn(x3.y * inv);
    const int i14 = __float2int_rn(x3.z * inv), i15 = __float2int_rn(x3.w * inv);
    q.neg8_sum = -8 * ((i0 + i1 + i2 + i3) + (i4 + i5 + i6 + i7) + (i8 + i9 + i10 + i11) + (i12 + i13 + i14 + i15));
    q.p[0] = tf_pack_i16x2(i0, i2);   q.p[1] = tf_pack_i16x2(i4, i6);
    q.p[2] = tf_pack_i16x2(i1, i3);   q.p[3] = tf_pack_i16x2(i5, i7);
    q.p[4] = tf_pack_i16x2(i8, i10);  q.p[5] = tf_pack_i16x2(i12, i14);
    q.p[6] = tf_pack_i16x2(i9, i11);  q.p[7] = tf_pack_i16x2(i13, i15);
    return q;
}

__device__ __forceinline__ float tf_dot16_q4_g32_dp2a(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
    int row, int K, int k, const TfXq16Q4& xq)
{
    const size_t e = (size_t)row * (size_t)K + (size_t)k;
    const uint2 u = tf_ld_cs_u2(W0 + (e >> 1));
    const uint16_t sb = tf_ld_cs_u16(W1 + ((size_t)row * (size_t)(K >> 5) + (size_t)(k >> 5)) * 2);
    const float s = __half2float(__ushort_as_half(sb));
    const uint32_t lo0 = u.x & 0x0F0F0F0Fu, hi0 = (u.x >> 4) & 0x0F0F0F0Fu;
    const uint32_t lo1 = u.y & 0x0F0F0F0Fu, hi1 = (u.y >> 4) & 0x0F0F0F0Fu;
    int d = xq.neg8_sum;
    d = tf_dp2a_lo_s32_u32((int)xq.p[0], lo0, d);
    d = tf_dp2a_hi_s32_u32((int)xq.p[1], lo0, d);
    d = tf_dp2a_lo_s32_u32((int)xq.p[2], hi0, d);
    d = tf_dp2a_hi_s32_u32((int)xq.p[3], hi0, d);
    d = tf_dp2a_lo_s32_u32((int)xq.p[4], lo1, d);
    d = tf_dp2a_hi_s32_u32((int)xq.p[5], lo1, d);
    d = tf_dp2a_lo_s32_u32((int)xq.p[6], hi1, d);
    d = tf_dp2a_hi_s32_u32((int)xq.p[7], hi1, d);
    return (float)d * (s * xq.sx);
}

// One thread per 32-weight group: re-quantizes Q8_g32 -> packed Q4_g32 (16B nibbles + 2B FP16 scale).
__device__ __forceinline__ void tf_pack_q8_to_q4_g32_body(
    const int8_t* __restrict__ src_q8, const __half* __restrict__ src_s8,
    uint8_t* __restrict__ dst_q4, __half* __restrict__ dst_s4, int num_groups)
{
    const int g = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= num_groups) return;
    const int8_t* in = src_q8 + (size_t)g * 32;
    uint8_t* out = dst_q4 + (size_t)g * 16;
    int max_q = 0;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int a = (int)in[i];
        if (a < 0) a = -a;
        if (a > max_q) max_q = a;
    }
    if (max_q == 0) {
        dst_s4[g] = __float2half(0.0f);
        #pragma unroll
        for (int j = 0; j < 16; ++j) out[j] = 0x88u;
        return;
    }
    const float inv = 7.0f / (float)max_q;
    dst_s4[g] = __float2half(__half2float(src_s8[g]) * ((float)max_q * (1.0f / 7.0f)));
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int q0 = __float2int_rn((float)in[2 * j] * inv);
        int q1 = __float2int_rn((float)in[2 * j + 1] * inv);
        q0 = max(-7, min(7, q0)) + 8;
        q1 = max(-7, min(7, q1)) + 8;
        out[j] = (uint8_t)(((unsigned)q0 & 0xFu) | (((unsigned)q1 & 0xFu) << 4));
    }
}

// ---------------------------------------------------------------------------
// High-Bandwidth FP16 NT GEMV (M <= 4): Y[M, N] = act(X[M, K] @ W[N, K]^T + bias) + beta * Y
// 1 output row per warp x 4 warps = 4 rows per 128-thread block (2x SM occupancy!)
// + 2x K-unrolled 128-bit ld.global.cs streaming loads for full GDDR6X MLP saturation!
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
// act: 0=none, 1=ReLU, 2=SiLU, 3=GELU
// ---------------------------------------------------------------------------
__device__ __forceinline__ float tf_gemv_act(float v, int act) {
    if (act == 0) return v;
    if (act == 1) return fmaxf(v, 0.0f);
    if (act == 2) return tf_siluf(v);
    if (act == 3) return tf_geluf(v);
    return v;
}

template <bool OUT_F32>
__device__ __forceinline__ void tf_gemv_f16_nt_impl(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const float* __restrict__ bias,
    void* __restrict__ Y,
    int M, int N, int K, int has_beta, int act)
{
    int tid  = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n    = (int)blockIdx.x * 4 + warp;
    if (n >= N) return;

    const __half* w = W + (size_t)n * K;
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if ((K & 7) == 0) {
        if (M == 1) {
            float s0 = 0.0f, s1 = 0.0f;
            int gk = lane * 8;
            // 2x unrolled 16B streaming loads -> 1 KB in flight per warp!
            for (; gk + 256 < K; gk += 512) {
                uint4 xu0 = *reinterpret_cast<const uint4*>(X + gk);
                uint4 xu1 = *reinterpret_cast<const uint4*>(X + gk + 256);
                uint4 wu0 = tf_ld_cs_u4(w + gk);
                uint4 wu1 = tf_ld_cs_u4(w + gk + 256);
                s0 += tf_dot4(tf_unpack_half4_u2(make_uint2(wu0.x, wu0.y)), tf_unpack_half4_u2(make_uint2(xu0.x, xu0.y)))
                    + tf_dot4(tf_unpack_half4_u2(make_uint2(wu0.z, wu0.w)), tf_unpack_half4_u2(make_uint2(xu0.z, xu0.w)));
                s1 += tf_dot4(tf_unpack_half4_u2(make_uint2(wu1.x, wu1.y)), tf_unpack_half4_u2(make_uint2(xu1.x, xu1.y)))
                    + tf_dot4(tf_unpack_half4_u2(make_uint2(wu1.z, wu1.w)), tf_unpack_half4_u2(make_uint2(xu1.z, xu1.w)));
            }
            if (gk < K) {
                uint4 xu0 = *reinterpret_cast<const uint4*>(X + gk);
                uint4 wu0 = tf_ld_cs_u4(w + gk);
                s0 += tf_dot4(tf_unpack_half4_u2(make_uint2(wu0.x, wu0.y)), tf_unpack_half4_u2(make_uint2(xu0.x, xu0.y)))
                    + tf_dot4(tf_unpack_half4_u2(make_uint2(wu0.z, wu0.w)), tf_unpack_half4_u2(make_uint2(xu0.z, xu0.w)));
            }
            a[0] = s0 + s1;
        } else {
            for (int gk = lane * 8; gk < K; gk += 256) {
                uint4 wu = tf_ld_cs_u4(w + gk);
                float4 wa = tf_unpack_half4_u2(make_uint2(wu.x, wu.y));
                float4 wb = tf_unpack_half4_u2(make_uint2(wu.z, wu.w));
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < M) {
                        uint4 xu = *reinterpret_cast<const uint4*>(X + (size_t)m * K + gk);
                        a[m] += tf_dot4(wa, tf_unpack_half4_u2(make_uint2(xu.x, xu.y)))
                              + tf_dot4(wb, tf_unpack_half4_u2(make_uint2(xu.z, xu.w)));
                    }
                }
            }
        }
    } else {
        for (int gk = lane; gk < K; gk += 32) {
            float fw = __half2float(w[gk]);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < M) a[m] = fmaf(fw, __half2float(X[(size_t)m * K + gk]), a[m]);
            }
        }
    }

    float bv = bias ? bias[n] : 0.0f;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < M) {
            float v = tf_warp_sum(a[m]) + bv;
            if (lane == 0) {
                v = tf_gemv_act(v, act);
                size_t idx = (size_t)m * N + n;
                if (OUT_F32) {
                    float* yf = static_cast<float*>(Y);
                    yf[idx] = has_beta ? (yf[idx] + v) : v;
                } else {
                    __half* yh = static_cast<__half*>(Y);
                    yh[idx] = has_beta ? __float2half(__half2float(yh[idx]) + v) : __float2half(v);
                }
            }
        }
    }
}

// Fused SwiGLU FP16 GEMV (M <= 4): Y[M, N] = SiLU(X @ W_gate^T) * (X @ W_up^T)
// W is stacked [2*N, K] ([W_gate; W_up]). Reads X once, eliminates intermediate d_mlp_in & ffn_act kernel!
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
__device__ __forceinline__ void tf_gemv_swiglu_f16_nt_impl(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    int M, int N, int K)
{
    int tid  = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n    = (int)blockIdx.x * 4 + warp;
    if (n >= N) return;

    const __half* wg = W + (size_t)n * K;
    const __half* wu = W + (size_t)(n + N) * K;
    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if ((K & 7) == 0) {
        if (M == 1) {
            float sg = 0.0f, su = 0.0f;
            for (int gk = lane * 8; gk < K; gk += 256) {
                uint4 xu = *reinterpret_cast<const uint4*>(X + gk);
                uint4 ug = tf_ld_cs_u4(wg + gk);
                uint4 uu = tf_ld_cs_u4(wu + gk);
                float4 x0 = tf_unpack_half4_u2(make_uint2(xu.x, xu.y));
                float4 x1 = tf_unpack_half4_u2(make_uint2(xu.z, xu.w));
                sg += tf_dot4(tf_unpack_half4_u2(make_uint2(ug.x, ug.y)), x0)
                    + tf_dot4(tf_unpack_half4_u2(make_uint2(ug.z, ug.w)), x1);
                su += tf_dot4(tf_unpack_half4_u2(make_uint2(uu.x, uu.y)), x0)
                    + tf_dot4(tf_unpack_half4_u2(make_uint2(uu.z, uu.w)), x1);
            }
            ag[0] = sg; au[0] = su;
        } else {
            for (int gk = lane * 8; gk < K; gk += 256) {
                uint4 ug = tf_ld_cs_u4(wg + gk);
                uint4 uu = tf_ld_cs_u4(wu + gk);
                float4 g0 = tf_unpack_half4_u2(make_uint2(ug.x, ug.y));
                float4 g1 = tf_unpack_half4_u2(make_uint2(ug.z, ug.w));
                float4 u0 = tf_unpack_half4_u2(make_uint2(uu.x, uu.y));
                float4 u1 = tf_unpack_half4_u2(make_uint2(uu.z, uu.w));
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < M) {
                        uint4 xu = *reinterpret_cast<const uint4*>(X + (size_t)m * K + gk);
                        float4 x0 = tf_unpack_half4_u2(make_uint2(xu.x, xu.y));
                        float4 x1 = tf_unpack_half4_u2(make_uint2(xu.z, xu.w));
                        ag[m] += tf_dot4(g0, x0) + tf_dot4(g1, x1);
                        au[m] += tf_dot4(u0, x0) + tf_dot4(u1, x1);
                    }
                }
            }
        }
    } else {
        for (int gk = lane; gk < K; gk += 32) {
            float fg = __half2float(wg[gk]), fu = __half2float(wu[gk]);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < M) {
                    float fx = __half2float(X[(size_t)m * K + gk]);
                    ag[m] = fmaf(fg, fx, ag[m]);
                    au[m] = fmaf(fu, fx, au[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < M) {
            float g = tf_warp_sum(ag[m]);
            float u = tf_warp_sum(au[m]);
            if (lane == 0) Y[(size_t)m * N + n] = __float2half(tf_siluf(g) * u);
        }
    }
}

#endif // TF_CUDA_COMMON_CUH
