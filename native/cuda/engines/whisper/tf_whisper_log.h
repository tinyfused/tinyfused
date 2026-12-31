// SPDX-License-Identifier: MIT
// The end of the log-mel of faster-whisper on the processor, in the bits of NumPy.
#pragma once

#include <cstddef>
#include <cstring>
#include <limits>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace tfwhisper {

#if defined(__x86_64__)
#define WH_AVX2 __attribute__((target("avx2,fma"))) inline

// Without AVX-512, NumPy takes each log10 from glibc, 6 ns a value. These are the steps of glibc for several values at once, so
// the bits are the same. Its logf works in FP64 with fused products, and the log10f around it in FP32 without them.
//
// The table and the polynomial of logf are from Arm's Optimized Routines: Copyright (c) 2017-2018, Arm Limited, MIT.
// The steps and the constants of log10f are from fdlibm: Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
// Developed at SunPro, a Sun Microsystems, Inc. business. Permission to use, copy, modify, and distribute this software is
// freely granted, provided that this notice is preserved.
WH_AVX2 __m128 log_from_half_to_two(__m128i x) {
    alignas(32) static const double inverse[16] = {
        0x1.661ec79f8f3bep+0, 0x1.571ed4aaf883dp+0, 0x1.49539f0f010bp+0,  0x1.3c995b0b80385p+0,
        0x1.30d190c8864a5p+0, 0x1.25e227b0b8eap+0,  0x1.1bb4a4a1a343fp+0, 0x1.12358f08ae5bap+0,
        0x1.0953f419900a7p+0, 0x1p+0,               0x1.e608cfd9a47acp-1, 0x1.ca4b31f026aap-1,
        0x1.b2036576afce6p-1, 0x1.9c2d163a1aa2dp-1, 0x1.886e6037841edp-1, 0x1.767dcf5534862p-1 };
    alignas(32) static const double log[16] = {
        -0x1.57bf7808caadep-2, -0x1.2bef0a7c06ddbp-2, -0x1.01eae7f513a67p-2, -0x1.b31d8a68224e9p-3,
        -0x1.6574f0ac07758p-3, -0x1.1aa2bc79c81p-3,   -0x1.a4e76ce8c0e5ep-4, -0x1.1973c5a611cccp-4,
        -0x1.252f438e10c1ep-5, 0x0p+0,                0x1.aa5aa5df25984p-5,  0x1.c5e53aa362eb4p-4,
        0x1.526e57720db08p-3,  0x1.bc2860d22477p-3,   0x1.1058bc8a07ee1p-2,  0x1.4043057b6ee09p-2 };
    const __m128i t = _mm_sub_epi32(x, _mm_set1_epi32(0x3f330000)), part = _mm_and_si128(_mm_srli_epi32(t, 19), _mm_set1_epi32(15));
    const __m256d k = _mm256_cvtepi32_pd(_mm_srai_epi32(t, 23));
    const __m256d z = _mm256_cvtps_pd(_mm_castsi128_ps(_mm_sub_epi32(x, _mm_and_si128(t, _mm_set1_epi32(-0x800000)))));
    const __m256d r = _mm256_fmsub_pd(z, _mm256_i32gather_pd(inverse, part, 8), _mm256_set1_pd(1.0)), r2 = _mm256_mul_pd(r, r);
    const __m256d base = _mm256_fmadd_pd(k, _mm256_set1_pd(0x1.62e42fefa39efp-1), _mm256_i32gather_pd(log, part, 8));
    __m256d y = _mm256_fmadd_pd(_mm256_set1_pd(0x1.5575b0be00b6ap-2), r, _mm256_set1_pd(-0x1.ffffef20a4123p-2));
    y = _mm256_fmadd_pd(_mm256_set1_pd(-0x1.00ea348b88334p-2), r2, y);
    return _mm256_cvtpd_ps(_mm256_fmadd_pd(y, r2, _mm256_add_pd(base, r)));
}

// For normal values above 0: value = 2^y * rest, where the rest is from 1 to 2, or from 0.5 to 1 for a value below 1.
WH_AVX2 __m256 log10_of_glibc(__m256 value) {
    const __m256i x = _mm256_castps_si256(value), k = _mm256_sub_epi32(_mm256_srli_epi32(x, 23), _mm256_set1_epi32(127));
    const __m256i below = _mm256_srli_epi32(k, 31), power = _mm256_slli_epi32(_mm256_sub_epi32(_mm256_set1_epi32(127), below), 23);
    const __m256i rest = _mm256_or_si256(_mm256_and_si256(x, _mm256_set1_epi32(0x7fffff)), power);
    const __m256 y = _mm256_cvtepi32_ps(_mm256_add_epi32(k, below));
    const __m256 log = _mm256_set_m128(log_from_half_to_two(_mm256_extracti128_si256(rest, 1)), log_from_half_to_two(_mm256_castsi256_si128(rest)));
    __m256 low = _mm256_mul_ps(y, _mm256_set1_ps(7.9034151668e-07f)), high = _mm256_mul_ps(y, _mm256_set1_ps(3.0102920532e-01f));
    __m256 part = _mm256_mul_ps(_mm256_set1_ps(4.3429449201e-01f), log);
    asm("" : "+x"(low), "+x"(high), "+x"(part)); // or the compiler fuses these products with the sums
    return _mm256_add_ps(_mm256_add_ps(low, part), high);
}

WH_AVX2 bool log_scale_avx2(float* mel, size_t n) {
    alignas(32) float last[8] = {}; // the values after the last whole vector, then zeros
    const size_t whole = n / 8 * 8;
    std::memcpy(last, mel + whole, (n - whole) * sizeof(float));
    const auto at = [&](size_t i) { return i < whole ? mel + i : last; };
    __m256 strange = _mm256_setzero_ps(), peak = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    for (size_t i = 0; i < n; i += 8)
        strange = _mm256_or_ps(strange, _mm256_cmp_ps(_mm256_loadu_ps(at(i)), _mm256_set1_ps(std::numeric_limits<float>::infinity()), _CMP_NLT_UQ));
    if (_mm256_movemask_ps(strange)) return false;
    for (size_t i = 0; i < n; i += 8) {
        const __m256 y = log10_of_glibc(_mm256_max_ps(_mm256_loadu_ps(at(i)), _mm256_set1_ps(1e-10f)));
        _mm256_storeu_ps(at(i), y);
        peak = _mm256_max_ps(peak, y);
    }
    alignas(32) float peaks[8];
    _mm256_store_ps(peaks, peak);
    for (float p : peaks) peaks[0] = p > peaks[0] ? p : peaks[0];
    const __m256 floor = _mm256_set1_ps(peaks[0] - 8.0f), four = _mm256_set1_ps(4.0f);
    for (size_t i = 0; i < n; i += 8)
        _mm256_storeu_ps(at(i), _mm256_div_ps(_mm256_add_ps(_mm256_max_ps(_mm256_loadu_ps(at(i)), floor), four), four));
    std::memcpy(mel + whole, last, (n - whole) * sizeof(float));
    return true;
}
#undef WH_AVX2
#endif

// log10 of at least 1e-10, no more than 8 below the peak, as (x + 4) / 4. False if nothing was changed: the processor has no AVX2
// and FMA, or a value is not finite.
inline bool log_scale(float* mel, size_t n) {
#if defined(__x86_64__)
    static const bool able = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (able) return log_scale_avx2(mel, n);
#endif
    return false;
}

} // namespace tfwhisper
