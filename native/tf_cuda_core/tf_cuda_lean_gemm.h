// SPDX-License-Identifier: MIT
// Host side of tf_cuda_lean_gemm.cuh: C[M, N] = A[M, K] * W[N, K]^T for weights W that never change, on GPUs where the power
// limit and not the tensor cores sets the speed of a large FP16 product. It takes only shapes where it was measured to win.
// Turing cards always take it. A caller that has timed its products on a newer card asks for it there with `newer`.
// The caller runs everything else, and everything for which a call here returns false, through cuBLASLt.
#pragma once

#include "tf_cuda_core.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

namespace tfcuda {

class LeanGemm {
public:
    // C = A W^T + bias (or null), C = act(A W^T + bias), C += A W^T with C in FP32, and only in run_cut() C = max(A W^T + bias, 0) or silu(A W^T + bias)
    enum Out { TO_F16, TO_F16_GELU, ADD_F32, TO_F16_RELU, TO_F16_SILU };
    enum Act { GELU = 0, QUICK_GELU = 1 };  // act: exact GELU, or x * sigmoid(1.702 x)
    Act act = GELU;                         // for all products of this object. Set it before the first prepare()
    // A matrix [M, K] in the blocked layout of tf_cuda_lean_gemm.cuh has room for M rounded up to kRows.
    struct Matrix { const void* p; bool blocked = false; };
    static constexpr int kRows = 256;

    // Set before prepare_cut(). An engine that sets neither gets what it always got.
    bool newer_gpus = false;  // take GPUs from sm_80 on too, where the caller has measured that run_cut() pays
    bool by_cores = false;    // run_cut() deals its tiles by the number of cores, see cut_shape_by_cores()

    // Compiles the kernels for K and keeps a packed copy of W (as large as W). Call it before any graph capture: it
    // allocates and waits. False: this GPU, this shape or the free memory rule the kernel out, and cuBLASLt stays.
    bool prepare(Context& ctx, const void* W, int N, int K, bool newer = false) {
        if (packed_.count(W)) return true;
        if (!wanted(ctx, newer) || !W || N < kMinN || N % kTileN || K < kMinK || K % 32) return false;
        const Kernels* k = kernels(ctx, K);
        if (!k) return false;
        return pack(ctx, k->pack, W, N, K);
    }

    // True when run() takes products of M rows with W.
    bool takes(int M, const void* W) const { return M >= kMinM && packed_.count(W); }

    // True when the kernel ran. Safe inside a graph capture. The bias has N FP32 values. TO_F16_GELU needs one and writes blocked only,
    // ADD_F32 adds a product with a blocked A to rows. With A in rows and C blocked, A too has room for M rounded up to kRows.
    bool run(Context& ctx, Out out, int M, Matrix A, const void* W, Matrix C, const void* bias = nullptr) {
        const auto it = packed_.find(W);
        if (it == packed_.end() || M < kMinM || out == TO_F16_SILU) return false;
        const Packed& w = it->second;
        const Kernels& k = kernels_.at(w.K);
        const CUfunction fn = k.fn[out][A.blocked][C.blocked];
        if (!fn) return false;
        const int group = tiles_per_part(ctx, w), rows = (M + kRows - 1) / kRows;
        // A W that runs in parts: as many tiles of rows are under way at a time as the cores take next to each other, and each starts
        // at its own place. A W that runs whole is read once if all start at the same place.
        const int turn = group * kTileN < w.N ? std::max(1, (ctx.sm_count + group / 2) / group) : 1;
        struct { const void *A, *W, *C, *bias; int M, N, group, turn; } p{A.p, w.p, C.p, bias, M, w.N, group, turn};
        void* args[] = { &p };
        return launch_kernel(ctx, fn, (unsigned)rows * (unsigned)(w.N / kTileN), 1, 1, kThreads, 1, 1, 0, args);
    }

    // The kernels for a few to some thousand rows: M is read on the card when they run and cut in tiles of 64 rows. Call it as
    // prepare(), and then run_cut() takes W. N may be any multiple of 64, and there is no smallest N or K.
    bool prepare_cut(Context& ctx, const void* W, int N, int K) {
        if (packed_.count(W)) return cut_kernels(ctx, K) != nullptr;
        if (!wanted(ctx, newer_gpus) || !W || N % 64 || K % 32) return false;
        const CutKernels* k = cut_kernels(ctx, K);
        return k && pack(ctx, k->pack, W, N, K);
    }

    // C = A W^T + bias (bias null or N FP32 values), its gelu, relu or silu, or C += A W^T, for the first *rows of at most M_max rows. A blocked
    // matrix has room for M_max rounded up to 64 rows. A in rows has room for M_max rounded up to 16: up to 15 rows after M are read too.
    // Safe inside a graph capture, and the captured kernel follows *rows. False: nothing was launched.
    bool run_cut(Context& ctx, Out out, int M_max, const int* rows, Matrix A, const void* W, Matrix C, const void* bias = nullptr) {
        const auto it = packed_.find(W);
        if (it == packed_.end() || M_max < 1) return false;
        const Packed& w = it->second;
        const auto k = cut_.find(w.K);
        const CUfunction fn = k == cut_.end() ? nullptr : k->second.fn[out][A.blocked][C.blocked];
        if (!fn) return false;
        const int high = (M_max + 63) / 64, cols = w.N / 64;
        const CutShape s = by_cores ? cut_shape_by_cores(high, cols, w.K, ctx.sm_count) : cut_shape(high, cols);
        const unsigned tiles = (unsigned)high * (unsigned)cols, of_block = (unsigned)(s.warps / s.parts);
        struct { const void *A, *W, *C, *bias; const int* rows; int M, N, band, side, parts; } p{
            A.p, w.p, C.p, bias, rows, M_max, w.N, s.band, s.side, s.parts};
        void* args[] = { &p };
        return launch_kernel(ctx, fn, (tiles + of_block - 1) / of_block, 1, 1, 32u * s.warps, 1, 1, s.parts > 1 ? 4096u * s.warps : 0u, args);
    }

    // The kernels that give every core the same share of the work, for GPUs from Ampere on. Call prepare_even() as prepare(), and then
    // run_even() takes W: C = A W^T + bias, its gelu, or C += A W^T for M rows, or for the first *rows of them. N is a multiple of 64.
    // A blocked matrix has tiles of 8 rows here, and only run_even() reads what run_even() wrote. Matrices have room for M rounded up to 8.
    // They pay on a card at its power limit whose L2 holds the matrices of a layer: many cores for its memory, and 512 KB of L2 for each.
    // `memory` in GB/s. Measured on an L4 (58 cores, 48 MB, 300 GB/s). A card with more than 6 GB/s for a core keeps what it has.
    static bool even_card(int arch, int cores, int l2_bytes, double memory) {
        return arch >= 80 && cores > 0 && l2_bytes / cores >= 512 << 10 && memory / cores <= 6.0;
    }
    // Whoever asked for FP8 or INT8 products gets those: they are in lt_gemm().
    static bool even_pays(const Context& ctx) {
        if (ctx.fp8_auto_enabled || ctx.int8_auto_enabled) return false;
        int bits = 0, clock = 0;  // width of the memory, and its kHz with two transfers each
        return cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, ctx.device_id) == cudaSuccess &&
               cudaDeviceGetAttribute(&clock, cudaDevAttrMemoryClockRate, ctx.device_id) == cudaSuccess &&
               even_card(ctx.sm_arch, ctx.sm_count, ctx.l2_bytes, bits / 8.0 * clock * 2e-6);
    }
    // Whether M rows are enough on such a card. The smallest share of a warp is 8 rows of 64 columns over all of K, so with a long K and three or
    // fewer shares for each warp, one more or less is a wait that kernels which also cut K do not have. Below nine rows for each core the
    // tuned kernels of cuBLASLt stay: with one image of ViT-B they are as fast inside a pass, with two of CLIP-L no less exact.
    static bool even_fills(const Context& ctx, int M, int N, int K) {
        return M >= 9 * ctx.sm_count && (K <= 1024 || (int64_t)((M + 7) / 8) * (N / 64) >= 32ll * ctx.sm_count);
    }
    // Rows of a band for run_even_pair(), a multiple of 8: both weights (D -> F -> D), H, and the rows of A and C fit in L2.
    static int even_band(const Context& ctx, int M, int D, int F) {
        const int64_t room = (int64_t)ctx.l2_bytes / 8 * 7 - 4ll * D * F, row = 4ll * D + 2ll * F;
        const int64_t fits = std::max<int64_t>(room / row, 16ll * ctx.sm_count), bands = (M + fits - 1) / fits;
        return (int)((M + 8 * bands - 1) / (8 * bands) * 8);
    }
    bool prepare_even(Context& ctx, const void* W, int N, int K) {
        if (packed_.count(W)) return even_kernels(ctx, K) != nullptr;
        if (ctx.sm_arch < 80 || !wanted(ctx, true) || !W || N % 64 || K % 32) return false;
        const EvenKernels* k = even_kernels(ctx, K);
        return k && pack(ctx, k->pack, W, N, K);
    }
    // `skip` counts the rows of the matrix before the first one of A and C, for *rows.
    bool run_even(Context& ctx, Out out, int M, Matrix A, const void* W, Matrix C, const void* bias = nullptr, const int* rows = nullptr, int skip = 0) {
        const auto it = packed_.find(W);
        if (it == packed_.end() || M < 1) return false;
        const Packed& w = it->second;
        const auto k = even_.find(w.K);
        const CUfunction fn = k == even_.end() ? nullptr : k->second.fn[out][A.blocked][C.blocked];
        if (!fn) return false;
        struct { const void *A, *W, *C, *bias; const int* rows; int M, N, skip; } p{A.p, w.p, C.p, bias, rows, M, w.N, skip};
        void* args[] = { &p };
        return launch_kernel(ctx, fn, (unsigned)ctx.sm_count, 1, 1, 256, 1, 1, 0, args);
    }
    // The feed-forward block H = act(A V^T + bias), C = H W^T (out TO_F16) or C += H W^T (ADD_F32). The two products take turns band by band,
    // so that H never leaves L2. H has room for one band, or for M rows.
    bool run_even_pair(Context& ctx, Out out, int M, const void* A, const void* V, const void* bias, void* H, const void* W, void* C, const int* rows = nullptr) {
        const auto v = packed_.find(V);
        if (v == packed_.end() || out == TO_F16_GELU) return false;
        const int D = v->second.K, band = even_band(ctx, M, D, v->second.N);
        for (int at = 0; at < M; at += band) {
            const int m = std::min(band, M - at);
            const Matrix a{static_cast<const char*>(A) + (size_t)at * D * 2}, c{static_cast<char*>(C) + (size_t)at * D * (out == ADD_F32 ? 4 : 2)};
            if (!run_even(ctx, TO_F16_GELU, m, a, V, {H, true}, bias, rows, at) || !run_even(ctx, out, m, {H, true}, W, c, nullptr, rows, at)) return false;
        }
        return true;
    }

    bool holds(const void* W) const { return packed_.count(W) != 0; }

    size_t bytes() const {
        size_t sum = 0;
        for (const auto& w : packed_) sum += (size_t)w.second.N * w.second.K * 2;
        return sum;
    }

    // Frees the packed copies. The engine calls it with its other device memory, after its stream has finished.
    void release() {
        for (auto& w : packed_) cudaFree(w.second.p);
        packed_.clear();
    }

private:
    static constexpr int kTileN = 128, kThreads = 256;
    static constexpr int kMinM = 1500, kMinN = 768, kMinK = 768;  // N and K: the smallest that were timed. M: one window of Whisper
    struct Packed { void* p; int N, K; };
    struct Kernels { CUfunction pack = nullptr, fn[5][2][2] = {}; };  // [out][A blocked][C blocked]
    struct CutKernels { CUfunction pack = nullptr, fn[5][2][2] = {}; };
    struct EvenKernels { CUfunction pack = nullptr, fn[5][2][2] = {}; };
    struct CutShape { int warps, band, side, parts; };  // warps of a block, and CutArgs
    std::unordered_map<const void*, Packed> packed_;
    std::unordered_map<int, Kernels> kernels_;
    std::unordered_map<int, CutKernels> cut_;
    std::unordered_map<int, EvenKernels> even_;

    // For `high` tiles of 64 rows (at the largest M of the launch) and `cols` of 64 columns. Timed inside the passes of encoders
    // with 1024 columns: few tiles gain up to 14% when warps share them. From some 200 tiles the power limit sets the speed, and
    // the shapes are within 2%.
    static CutShape cut_shape(int high, int cols) {
        const int tiles = high * cols;
        if (tiles <= 32) return {8, 1, 1, 8};
        if (tiles <= 160) return {4, 1, 1, 2};
        return {8, 4, cols % 2 ? 1 : 2, 1};
    }

    // The same by the tiles that a core gets. The slowest core ends the product, so all cores should get as many tiles. Few tiles are
    // shared by the warps of a block, and a long K pays for more of them. Eight warps fill the registers of a core and read a tile
    // from L2 once for all, so one block of eight for each core is best if it leaves few cores without work. Otherwise blocks of
    // four are dealt more evenly. Timed on a T4 and an L4 in the passes of a model with 768 columns and 37 to 1184 rows.
    static CutShape cut_shape_by_cores(int high, int cols, int K, int cores) {
        const int tiles = high * cols, side = cols % 2 ? 1 : 2;
        if (tiles <= cores) return K >= 2048 ? CutShape{8, 1, 1, 8} : CutShape{4, 1, 1, 4};
        if (tiles <= 2 * cores) return {8, 1, 1, 4};
        if (tiles <= 3 * cores) return {4, 1, 1, 2};
        if (tiles <= 4 * cores) return {8, 1, 1, 2};
        if (tiles <= 6 * cores) return {4, 1, 1, 1};
        if (tiles <= 8 * cores) return cols % 4 ? CutShape{8, 1, 1, 1} : CutShape{8, 2, 4, 1};
        if (2 * tiles <= 17 * cores) return {8, 1, 1, 1};
        if (tiles <= 20 * cores) return {4, side, side, 1};
        return {8, 4, side, 1};
    }

    bool pack(Context& ctx, CUfunction fn, const void* W, int N, int K) {
        size_t free = 0, total = 0;
        const size_t bytes = (size_t)N * K * 2;
        if (cudaMemGetInfo(&free, &total) != cudaSuccess || free < bytes + total / 8) return false;
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return false;
        void* args[] = { &W, &p, &N };
        if (!launch_kernel(ctx, fn, 1024, 1, 1, 32, 1, 1, 0, args) || synchronize(ctx) != cudaSuccess) {
            cudaFree(p);
            return false;
        }
        packed_.emplace(W, Packed{p, N, K});
        return true;
    }

    // TF_CUDA_LEAN_GEMM=0 leaves every product to cuBLASLt.
    static bool wanted(const Context& ctx, bool newer = false) {
        const char* env = std::getenv("TF_CUDA_LEAN_GEMM");
        return (ctx.sm_arch == 75 || (newer && ctx.sm_arch >= 80)) && !(env && env[0] == '0');
    }
    // Tiles of N per pass over A. A part of W that stays in L2 is read from DRAM once and not once per few tiles of rows, but
    // every part reads A again, so only a W with more rows than columns is split.
    static int tiles_per_part(const Context& ctx, const Packed& w) {
        const int all = w.N / kTileN;
        const int64_t fits = (int64_t)(ctx.l2_bytes > 0 ? ctx.l2_bytes : 4 << 20) / 2, bytes = (int64_t)w.N * w.K * 2;
        const int parts = w.N > w.K ? (int)((bytes + fits - 1) / fits) : 1;
        return (all + parts - 1) / parts;
    }
    std::vector<std::string> options(int K, bool cut = false, bool even = false) const {
        std::vector<std::string> o;
        if (cut) o.push_back("-DTF_LEAN_CUT=1");
        if (even) o.push_back("-DTF_LEAN_EVEN=1");
        o.push_back("-DTF_LEAN_K=" + std::to_string(K));
        if (act != GELU) o.push_back("-DTF_LEAN_ACT=" + std::to_string((int)act));
        return o;
    }
    const Kernels* kernels(Context& ctx, int K) {
        const auto it = kernels_.find(K);
        if (it != kernels_.end()) return it->second.pack ? &it->second : nullptr;
        Kernels& k = kernels_[K];
        const std::string path = resolve_shader_path("tf_cuda_lean_gemm.cuh");
        if (path.empty()) return nullptr;
        const CUmodule mod = compile_or_load_module(ctx, "tf_cuda_lean_gemm", read_text_file_str(path), options(K));
        if (!mod) return nullptr;
        Kernels f;
        const auto get = [&](CUfunction& to, const char* name) { return cuModuleGetFunction(&to, mod, name) == CUDA_SUCCESS; };
        if (!get(f.pack, "tf_lean_pack") || !get(f.fn[TO_F16][0][0], "tf_lean_f16_rr") ||
            !get(f.fn[TO_F16][1][0], "tf_lean_f16_br") || !get(f.fn[TO_F16][1][1], "tf_lean_f16_bb") ||
            !get(f.fn[TO_F16_GELU][0][1], "tf_lean_gelu_f16_rb") || !get(f.fn[TO_F16_GELU][1][1], "tf_lean_gelu_f16_bb") ||
            !get(f.fn[ADD_F32][1][0], "tf_lean_add_f32_br")) return nullptr;
        k = f;
        return &k;
    }
    const CutKernels* cut_kernels(Context& ctx, int K) {
        const auto it = cut_.find(K);
        if (it != cut_.end()) return it->second.pack ? &it->second : nullptr;
        CutKernels& k = cut_[K];
        const std::string path = resolve_shader_path("tf_cuda_lean_gemm.cuh");
        if (path.empty()) return nullptr;
        const CUmodule mod = compile_or_load_module(ctx, "tf_cuda_lean_cut", read_text_file_str(path), options(K, true));
        if (!mod) return nullptr;
        CutKernels f;
        const auto get = [&](CUfunction& to, const char* name) { return cuModuleGetFunction(&to, mod, name) == CUDA_SUCCESS; };
        if (!get(f.pack, "tf_lean_pack") || !get(f.fn[TO_F16][0][0], "tf_lean_cut_f16_rr") || !get(f.fn[TO_F16][1][0], "tf_lean_cut_f16_br") ||
            !get(f.fn[TO_F16_GELU][0][1], "tf_lean_cut_gelu_f16_rb") || !get(f.fn[TO_F16_RELU][0][1], "tf_lean_cut_relu_f16_rb") ||
            !get(f.fn[TO_F16_SILU][0][1], "tf_lean_cut_silu_f16_rb") || !get(f.fn[ADD_F32][0][0], "tf_lean_cut_add_f32_rr") ||
            !get(f.fn[ADD_F32][1][0], "tf_lean_cut_add_f32_br")) return nullptr;
        k = f;
        return &k;
    }
    const EvenKernels* even_kernels(Context& ctx, int K) {
        const auto it = even_.find(K);
        if (it != even_.end()) return it->second.pack ? &it->second : nullptr;
        EvenKernels& k = even_[K];
        const std::string path = resolve_shader_path("tf_cuda_lean_gemm.cuh");
        if (path.empty()) return nullptr;
        const CUmodule mod = compile_or_load_module(ctx, "tf_cuda_lean_even", read_text_file_str(path), options(K, false, true));
        if (!mod) return nullptr;
        EvenKernels f;
        const auto get = [&](CUfunction& to, const char* name) { return cuModuleGetFunction(&to, mod, name) == CUDA_SUCCESS; };
        if (!get(f.pack, "tf_lean_pack") || !get(f.fn[TO_F16][0][0], "tf_lean_even_f16_rr") || !get(f.fn[TO_F16][1][0], "tf_lean_even_f16_br") ||
            !get(f.fn[TO_F16_GELU][0][0], "tf_lean_even_gelu_f16_rr") || !get(f.fn[TO_F16_GELU][0][1], "tf_lean_even_gelu_f16_rb") ||
            !get(f.fn[ADD_F32][0][0], "tf_lean_even_add_f32_rr") || !get(f.fn[ADD_F32][1][0], "tf_lean_even_add_f32_br")) return nullptr;
        k = f;
        return &k;
    }
};

}  // namespace tfcuda
