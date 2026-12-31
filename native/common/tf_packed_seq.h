// SPDX-License-Identifier: MIT
// Validation of caller-supplied packed-sequence offsets (cu_seqlens).
//
// Packed (unpadded) encoders take B sequences concatenated into one token
// stream, delimited by cu_seqlens[0..B]. The engines size their token buffers
// from cu_seqlens[B] and write per-token state at cu_seqlens[b] + p, so every
// entry must be checked before any buffer is sized or written.
#pragma once

#include <climits>
#include <cstdint>
#include <string>

namespace tfcommon {

// Returns true when cu_seqlens[0..B] starts at 0, never decreases, ends at a
// positive total that fits int32 byte offsets, and has no segment longer than
// max_segment (> 0). On failure, sets err and returns false.
inline bool check_cu_seqlens(const int32_t* cu_seqlens, int B, int max_segment,
                             std::string& err) {
    if (B <= 0 || cu_seqlens == nullptr) {
        err = "cu_seqlens: need B >= 1 and a non-null array";
        return false;
    }
    if (cu_seqlens[0] != 0) {
        err = "cu_seqlens[0] must be 0, got " + std::to_string(cu_seqlens[0]);
        return false;
    }
    for (int b = 0; b < B; ++b) {
        const int64_t len = (int64_t)cu_seqlens[b + 1] - (int64_t)cu_seqlens[b];
        if (len < 0) {
            err = "cu_seqlens must not decrease (index " + std::to_string(b + 1) + ")";
            return false;
        }
        if (max_segment > 0 && len > max_segment) {
            err = "sequence " + std::to_string(b) + " has " + std::to_string(len) +
                  " tokens, more than max_seq_len " + std::to_string(max_segment);
            return false;
        }
    }
    if (cu_seqlens[B] <= 0 || cu_seqlens[B] > INT_MAX / 4) {
        err = "cu_seqlens[B] (total tokens) must be in [1, INT_MAX/4], got " +
              std::to_string(cu_seqlens[B]);
        return false;
    }
    return true;
}

}  // namespace tfcommon
