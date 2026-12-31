// How vit_even_gemm (tf_vit_cuda.cuh, VIT_EVEN_GEMM) cuts a product. Used by the engines that launch that kernel.
#pragma once
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <string>
#include "tf_cuda_core.h"

namespace tfeven {

struct EvenParams { int M, N, K, parts, rows1, shape1, rows2, shape2, out; };  // must match tf_vit_cuda.cuh
enum { EVEN_PARTS = 0, EVEN_BIAS = 1, EVEN_ACT = 2 };                           // EvenParams::out

constexpr int kSmem = (6 + 2 * 5) * 16 * 32 * 6 * 2;  // the largest tile, 96 + 160 lines of 32 halves in 6 stages
// FP32 sums of one split product: one round has at most one tile per core, and the largest tile has 96 x 160 sums.
inline size_t parts_bytes(int cores) { return (size_t)cores * 96 * 160 * 4; }

inline bool tall_shape(int rows, int cols) { return rows > 5 || rows * cols > 16; }
inline bool is_tall(const EvenParams& p) { return tall_shape(p.shape1 >> 4, p.shape1 & 15); }  // vit_even_gemm_tall

// Cuts an M x N x K product into tiles, so that one round of blocks gives every core about the same work. Returns the number of
// blocks, or 0 when no cut fits one round: then the library kernel stays. A larger tile costs its number of multiplications, and
// every block starts with a wait for its first operands. The order that this cost gives agreed with the measured order for all
// products of ViT-B/16 and DINOv2 on an A10G.
inline int plan(int cores, int M, int N, int K, bool may_split, EvenParams& best) {
    static const int shapes[][2] = {{4, 4}, {5, 3}, {4, 3}, {4, 2}, {3, 4}, {3, 2}, {2, 4},  // 16 rows, 32 columns: vit_even_gemm
                                     {6, 5}, {5, 5}, {6, 4}, {5, 4}, {6, 3}};                 // vit_even_gemm_tall
    if (M > 1024 || N % 32 || K % 32) return 0;
    const int units = (M + 15) / 16;
    int64_t best_cost = INT64_MAX;
    int best_blocks = 0;
    for (int parts = 1; parts <= (may_split ? 8 : 1); ++parts) {
        if (K % (32 * parts)) continue;
        for (const auto& a : shapes) for (const auto& b : shapes) for (int r1 = 0; r1 * a[0] <= units; ++r1) {
            if (tall_shape(a[0], a[1]) != tall_shape(b[0], b[1])) continue;  // one function has to know both
            const int r2 = (units - r1 * a[0] + b[0] - 1) / b[0];
            const auto cols = [&](int w) { return (N + 32 * w - 1) / (32 * w); };
            const int blocks = parts * (r1 * cols(a[1]) + r2 * cols(b[1]));
            if (blocks > cores || blocks * 2 < cores) continue;
            const int work = std::max(r1 ? a[0] * a[1] : 0, r2 ? b[0] * b[1] : 0);
            const int64_t cost = 2000 + (int64_t)work * (K / parts);
            if (cost > best_cost || (cost == best_cost && blocks >= best_blocks)) continue;
            best_cost = cost; best_blocks = blocks;
            best = EvenParams { M, N, K, parts, r1, a[0] * 16 + a[1], r2, b[0] * 16 + b[1], EVEN_PARTS };
        }
    }
    return best_blocks;
}

// Products of many tiles for vit_even_gemm_fine, whose cores never run out of blocks. `rows1` holds the rows of tiles in one band and
// `rows2` the bands, each at most half of L2. Returns whether the product is large enough: two blocks for each core. Only for more
// columns than K, as in FC1 and QKV: the library cuts the other products as well as this on an A10G.
inline bool fine_plan(int cores, int l2_bytes, int M, int N, int K, EvenParams& best) {
    const int tiles = (M + 63) / 64;
    if (N <= K || N % 32 || K % 32 || tiles * ((N + 63) / 64) < 2 * cores) return false;
    const int fit = std::max(1, l2_bytes / 2 / (64 * K * 2)), bands = l2_bytes > 0 ? (tiles + fit - 1) / fit : 1;
    best = EvenParams { M, N, K, 1, (tiles + bands - 1) / bands, 0, bands, 0, EVEN_BIAS };
    return true;
}
inline bool is_fine(const EvenParams& p) { return p.shape1 == 0; }

struct Kernels {
    CUfunction fn = nullptr, fn_tall = nullptr, fn_fine = nullptr;
    void* parts = nullptr;     // FP32 parts of one product; null when the kernels are not available
    bool slow_mma = false;     // 32 clocks for one m16n8k16 instead of 16, see load()
};

// Compiles the kernels from the text of tf_vit_cuda.cuh with activation `act`. Optional: on a card without FP16 tensor cores, or after a
// failure, `parts` stays null and every product stays with the library.
//
// No attribute tells the rate of the tensor cores. The A10G is the one card of its generation that was measured at 32 clocks for
// one multiplication: there the arithmetic limits these products and filling all cores wins for each of them. At 16 clocks (RTX 3090)
// the loads from L2 limit them, and the library is faster except for a large product that ends in GELU.
inline void load(tfcuda::Context& ctx, const std::string& src, int act, Kernels& k) {
    if (src.empty() || ctx.sm_arch < 80 || ctx.max_smem_optin < kSmem) return;
    CUmodule mod = tfcuda::compile_or_load_module(ctx, "tf_vit_even", src, {"-DVIT_EVEN_GEMM=" + std::to_string(act)}, true);
    if (!mod) return;
    k.fn = tfcuda::get_kernel(ctx, mod, "vit_even_gemm");
    k.fn_tall = tfcuda::get_kernel(ctx, mod, "vit_even_gemm_tall");
    k.fn_fine = tfcuda::get_kernel(ctx, mod, "vit_even_gemm_fine");
    if (!tfcuda::set_kernel_max_smem(ctx, k.fn, kSmem) || !tfcuda::set_kernel_max_smem(ctx, k.fn_tall, kSmem)) return;  // false for null
    if (cudaMalloc(&k.parts, parts_bytes(ctx.sm_count)) != cudaSuccess) { k.parts = nullptr; return; }
    k.slow_mma = ctx.device_name.find("A10G") != std::string::npos;
}

}  // namespace tfeven
