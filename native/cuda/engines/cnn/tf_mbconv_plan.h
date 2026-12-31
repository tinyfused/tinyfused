// SPDX-License-Identifier: MIT
// Which kernels of tf_cnn_mbconv_cuda.cuh run a block of EfficientNetV2 or ResNet, and how they cut it into tiles.
#pragma once
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#include <cuda_fp16.h>
#include "tf_cuda_core.h"

namespace tfmb {

constexpr int kMaxPixels = 576;    // of one tile of MB_EXPAND and MB_HEAD
constexpr int kMmaPerClock = 512;  // multiplications of one core

inline int up(int a, int b) { return (a + b - 1) / b; }

// smem is the shared memory of one core, for all of its blocks. A card without asynchronous copies holds the next chunk of operands in registers.
struct Card {
    int cores, smem;
    bool async;
    int held(int units, int threads) const { return async ? 0 : 4 * up(units, threads); }  // registers of a thread for so many units of 16 bytes
};
inline Card card_of(const tfcuda::Context& ctx) { return { std::max(ctx.sm_count, 1), std::min(96 * 1024, ctx.max_smem_optin), ctx.sm_arch >= 80 }; }

// Warps and fragments of 16 rows for each of them that hold this many pixels.
struct Rows { int warps, mw; int pixels() const { return warps * mw * 16; } };
inline Rows rows_for(int pixels) {
    const int units = up(pixels, 16), mw = units <= 10 ? 1 : units <= 16 ? 2 : 3;
    return { std::max(up(units, mw), 4), mw };
}

// Each function below lists the ways to cut one step into blocks, the cheapest first by an estimate in clocks. The constants are
// fitted to 361 plans that were timed on an RTX 3090. `share` is the number of blocks for a core and `at` how many of them it has at once.

// Clocks of a core at its best for `share` blocks of M x N sums over K products, more when `warps` of them do not keep it busy.
inline double matmul(int share, int M, int N, int K, int warps, int enough) {
    return (double)share * M * N * K / kMmaPerClock * 4 / std::min(warps, enough);
}

template <class Plan>
std::vector<Plan> cheapest_first(std::vector<Plan> plans) {
    std::stable_sort(plans.begin(), plans.end(), [](const Plan& a, const Plan& b) { return a.cost < b.cost; });
    return plans;
}

// The operands of a matmul come in chunks of 8 * u * q columns of K, u units of 16 bytes from q lines per row.
struct Chunk { int u, q; int columns() const { return 8 * u * q; } int bytes() const { return 16 * u * q; } };
inline const std::vector<Chunk>& chunk_shapes() { static const std::vector<Chunk> all = { { 4, 1 }, { 8, 1 }, { 8, 2 } }; return all; }

struct ExpandPlan {
    double cost;
    int n, rows, parts, per_sm, stages;
    Rows tile;
    Chunk chunk;
    // Behind the operands: the depthwise weights, their shifts and a slice of the first matrix of squeeze-and-excite (`cr` rows).
    int smem(int cr) const { return std::max(stages * (tile.pixels() + n) * chunk.bytes(), tile.pixels() * n * 2) + n * 40 + cr * n * 2 + 16; }
};
inline std::vector<ExpandPlan> expand_plans(const Card& card, int B, int H, int W, int Ho, int S, int Ci, int Cm, int Cr, int max_parts = 16) {
    std::vector<ExpandPlan> plans;
    for (int parts = 1; parts <= std::min(Ho, max_parts); ++parts) {
        const int rows = up(Ho, parts), pixels = std::min((rows - 1) * S + 3, H) * W;
        if (pixels > kMaxPixels || (parts > 1 && up(Ho, rows) != parts)) continue;
        for (int n : {64, 32, 16}) for (const Chunk& c : chunk_shapes()) {
            if (Cm % n) continue;
            ExpandPlan p { 0.0, n, rows, parts, 1, card.async ? 2 : 1, rows_for(pixels), c };
            const int smem = p.smem(Cr), sums = p.tile.mw * (n / 8) * 4, threads = p.tile.warps * 32, units = c.u * c.q;
            const int regs = 60 + (sums <= 32 ? 2 : 1) * sums + card.held(p.tile.pixels() * units, threads) + card.held(n * units, threads);
            if (smem > card.smem) continue;
            p.per_sm = std::max(1, std::min({ 3, card.smem / smem, 65536 / (p.tile.warps * 32 * regs) }));
            const int share = up(B * parts * (Cm / n), card.cores), rounds = up(share, p.per_sm), at = std::min(share, p.per_sm), M = p.tile.pixels();
            p.cost = 6.14 * matmul(share, M, n, Ci, at * p.tile.warps, 16) + rounds * up(Ci, c.columns()) * (782 + 0.0654 * at * (M + n) * c.bytes())
                   + 0.183 * share * M * n + 9855;
            plans.push_back(p);
        }
    }
    return cheapest_first(plans);
}

struct ProjectPlan {
    double cost;
    int m16, n8, wm, wn, stages, per_sm;
    Chunk chunk;
    int smem(int Cm) const { return stages * (m16 * 16 + n8 * 8) * chunk.bytes() + Cm * 2; }
};
inline std::vector<ProjectPlan> project_plans(const Card& card, int B, int HW, int Cm, int Co) {
    std::vector<ProjectPlan> plans;
    for (int m16 : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12}) for (int n8 : {4, 5, 8, 10, 16, 20, 32}) {
        if (Co % (n8 * 8)) continue;
        int wm = 0, wn = 0, off = INT_MAX;
        for (int a = 1; a <= m16; ++a) for (int b = 1; b <= n8; ++b) {
            if (m16 % a || n8 % b || (m16 / a) * (n8 / b) > 24 || a * b > 12 || m16 / a > 2) continue;
            const int d = std::abs(a * b - 8);
            if (d < off) { off = d; wm = a; wn = b; }
        }
        if (!wm) continue;
        for (const Chunk& c : chunk_shapes()) for (int per_sm : {1, 2, 3}) {
            ProjectPlan p { 0.0, m16, n8, wm, wn, 0, per_sm, c };
            const int M = m16 * 16, N = n8 * 8, stage = (M + N) * c.bytes(), chunks = up(Cm, c.columns()), share = up(B * up(HW, M) * (Co / N), card.cores);
            const int sums = (m16 / wm) * (n8 / wn) * 4, threads = wm * wn * 32, units = c.u * c.q;
            const int regs = 50 + (sums <= 32 ? 2 : 1) * sums + card.held(M * units, threads) + card.held(N * units, threads), rounds = up(share, per_sm), at = std::min(share, per_sm);
            p.stages = std::min(card.async ? 6 : 1, (card.smem / per_sm - Cm * 2 - 128) / stage);
            if (p.stages < (card.async ? 2 : 1) || per_sm * wm * wn * 32 * regs > 65536) continue;
            p.cost = 2.29 * matmul(share, M, N, Cm, at * wm * wn, 24) + rounds * chunks * (591 + 0.0404 * at * stage) + 0.77 * share * M * N + 3174;
            plans.push_back(p);
        }
    }
    return cheapest_first(plans);
}

struct FusedPlan { double cost; int th, tw, wn, stages, per_sm, smem; Chunk chunk; };
inline std::vector<FusedPlan> fused_plans(const Card& card, int B, int Ho, int Wo, int Ci, int Cm, int Co, int S) {
    std::vector<FusedPlan> plans;
    for (int th = 4; th <= 12; ++th) for (int tw = 4; tw <= 20; ++tw) for (int wn : {1, 2, 3, 4}) for (const Chunk& c : chunk_shapes()) {
        if (th * tw % 16 || Cm % (8 * wn) || Co % (8 * wn) || c.q > 1) continue;
        const int m16 = th * tw / 16, tile = ((((th - 1) * S + 3) * ((tw - 1) * S + 3) * (Ci / 8 | 1) * 16 + 16) + 127) & ~127;
        const int smem = tile + std::max(2 * Cm * c.bytes(), Co ? m16 * 16 * (Cm / 8 | 1) * 16 : 0), sums = Cm / 8 / wn * 4;
        if (sums > 64 || m16 * wn > 12 || smem > card.smem || (Co && tile / (Co * c.bytes()) < 2)) continue;
        const int regs = 45 + (sums <= 32 ? 2 : 1) * sums + card.held(Cm * c.u, m16 * wn * 32), per_sm = std::min({ 3, card.smem / smem, 65536 / (m16 * wn * 32 * regs) });
        if (per_sm < 1) continue;
        const int share = up(B * up(Ho, th) * up(Wo, tw), card.cores), at = std::min(share, per_sm), chunks = up(9 * Ci, c.columns()) + up(Co ? Cm : 0, c.columns());
        const double cost = 2.26 * matmul(share, m16 * 16, Cm, 9 * Ci + Co, at * m16 * wn, 16) + 0.95 * matmul(share, m16 * 16, Cm, 9 * Ci + Co, 4, 4)
                          + up(share, per_sm) * (8780 + chunks * 350.0) + 1275 * share;
        plans.push_back({ cost, th, tw, wn, card.async ? 2 : 1, per_sm, smem, c });
    }
    return cheapest_first(plans);
}

// The second half of a ResNet bottleneck on a card without asynchronous copies: 60 plans were timed on a T4. A step of the pipeline takes as long as
// its products, or the transfer of `N` rows of weights from L2, or the wait for the ones that were asked for `stages` steps before.
inline std::vector<FusedPlan> bottleneck_plans(const Card& card, int B, int Ho, int Wo, int Ci, int Cm, int Co, int S) {
    std::vector<FusedPlan> plans;
    for (int th = 4; th <= 12; ++th) for (int tw = 4; tw <= 20; ++tw) for (int wn : {1, 2, 3, 4}) for (const Chunk& c : chunk_shapes()) for (int stages : {1, 2}) {
        if (th * tw % 16 || Cm % (8 * wn) || Co % (8 * wn) || c.q > 1) continue;
        const int M = th * tw, warps = M / 16 * wn, tile = ((((th - 1) * S + 3) * ((tw - 1) * S + 3) * (Ci / 8 | 1) * 16 + 16) + 127) & ~127;
        const int mid = M * (Cm / 8 | 1) * 16, smem = tile + std::max(Cm * c.bytes(), mid), sums = Cm / 8 / wn * 4, top = Co / 8 / wn * 4;
        if (warps > 12 || smem > card.smem || smem - mid < Co * c.bytes()) continue;
        const int regs = 65 + std::max((sums <= 32 ? 2 : 1) * sums + stages * card.held(Cm * c.u, warps * 32), (top <= 32 ? 2 : 1) * top + stages * card.held(Co * c.u, warps * 32));
        const int per_sm = std::min({ 3, card.smem / smem, 65536 / (warps * 32 * regs) });
        if (per_sm < 1) continue;
        const int share = up(B * up(Ho, th) * up(Wo, tw), card.cores), at = std::min(share, per_sm);
        const auto step = [&](int N) {
            const double bytes = (double)N * c.bytes(), products = 1.2 * at * M * N * c.columns() / kMmaPerClock * (1.0 + 4.0 / (at * warps));
            return std::max({ products, at * bytes / 48.0, (800.0 + bytes / 48.0) / stages }) + 80.0;
        };
        plans.push_back({ up(share, per_sm) * (6000 + up(9 * Ci, c.columns()) * step(Cm) + up(Cm, c.columns()) * step(Co)), th, tw, wn, stages, per_sm, smem, c });
    }
    return cheapest_first(plans);
}

// The weights of one convolution on the card: FP16 rows, and the scale and shift of its BatchNorm as FP32. The depthwise weights are FP32
// and have the scale in them.
struct Layer { const void *w = nullptr, *scale = nullptr, *shift = nullptr; };

// FUSED has `a` (3x3) and, when co is not 0, `b` (1x1). MBCONV has `a` (1x1), `d` (depthwise), `r` and `e` (squeeze-and-excite) and `b`.
struct Block {
    bool fused = false, residual = false;
    int ci = 0, cm = 0, co = 0, cr = 0, stride = 1;
    Layer a, d, r, e, b;
};

struct Launch {
    CUfunction fn = nullptr;
    unsigned gx = 1, gy = 1, gz = 1, threads = 0, smem = 0;
    std::vector<const void*> pointers;
    std::vector<int> sizes;  // the parameter block of the kernel, member by member
};

// An EfficientNetV2 up to the mean over the image. The engine fills in the first group of members and makes the logits from `pooled`.
class Net {
public:
    Layer stem, head;
    int stem_channels = 0, head_in = 0, head_out = 0;
    std::vector<Block> blocks;
    std::string source;

    void* pooled = nullptr;  // FP16 [B, head_out]

    bool ready() const { return !blocks.empty() && !source.empty(); }

    // Builds the launches for a shape. False: this shape is not for these kernels, or one of them does not compile.
    // `moved` tells that buffers have a new address, so recorded graphs are void.
    bool prepare(tfcuda::Context& ctx, int B, int H, int W, bool& moved) {
        const Key key { B, H, W };
        if (refused_.count(key)) return false;
        if (plans_.count(key)) return true;
        if (reserve(ctx, B, H, W, moved)) {
            Options missing;
            missing_ = &missing;
            const bool whole = build(ctx, B, H, W, plans_[key]);
            missing_ = nullptr;
            if (whole) load_together(ctx, missing);
            if (whole && build(ctx, B, H, W, plans_[key])) return true;
        }
        plans_.erase(key);
        refused_[key] = true;
        return false;
    }

    // The image is not part of a recorded graph because its address changes with every call.
    void run_stem(tfcuda::Context& ctx, const void* image, bool is_f16, int B, int H, int W) const {
        int Ho = up(H, 2), Wo = up(W, 2), ph = before(H, 2), pw = before(W, 2), half = is_f16;
        void* const out = trunk_[0];
        void* args[] = { &image, const_cast<void**>(&out), &B, &H, &W, &Ho, &Wo, &ph, &pw, &half };
        tfcuda::launch_kernel(ctx, stem_, (unsigned)up(B * Ho * Wo, 256), 1, 1, 256, 1, 1, 0, args);
    }

    void run_blocks(tfcuda::Context& ctx, int B, int H, int W) const {
        for (const Launch& l : plans_.at(Key { B, H, W })) run(ctx, l);
    }

    // The second half of a ResNet bottleneck: 3x3 convolution, 1x1 convolution, and the residual in `before`. fn is null when nothing fits.
    Launch bottleneck(tfcuda::Context& ctx, const Block& b, int B, int H, int W, const void* in, const void* before, void* out) {
        const int Ho = up(H, b.stride), Wo = up(W, b.stride);
        const std::vector<int> key { B, H, W, b.ci, b.cm, b.co, b.stride };
        auto found = bottlenecks_.find(key);
        if (found == bottlenecks_.end()) {
            const auto plans = bottleneck_plans(card_of(ctx), B, Ho, Wo, b.ci, b.cm, b.co, b.stride);
            Launch l {};
            if (!plans.empty()) {
                const FusedPlan& p = plans[0];
                l = { fused_kernel(ctx, b, p, true), (unsigned)(up(Ho, p.th) * up(Wo, p.tw)), (unsigned)B, 1u, (unsigned)(p.th * p.tw / 16 * p.wn * 32), (unsigned)p.smem, {}, { B, H, W, Ho, Wo, 1, 1, 1 } };
            }
            found = bottlenecks_.emplace(key, l).first;
        }
        Launch l = found->second;
        l.pointers = { in, b.a.w, b.a.scale, b.a.shift, b.b.w, b.b.scale, b.b.shift, before, out };
        return l;
    }

    static void run(tfcuda::Context& ctx, const Launch& l) {
        std::vector<void*> args;
        for (const auto& p : l.pointers) args.push_back(const_cast<void*>(static_cast<const void*>(&p)));
        args.push_back(const_cast<int*>(l.sizes.data()));
        tfcuda::launch_kernel(ctx, l.fn, l.gx, l.gy, l.gz, l.threads, 1, 1, l.smem, args.data());
    }

    void release() {
        for (void** p : { &trunk_[0], &trunk_[1], &wide_, &gates_, &squeezed_, &done_, &pooled }) {
            if (*p) cudaFree(*p);
            *p = nullptr;
        }
        std::fill(std::begin(sizes_), std::end(sizes_), (size_t)0);
    }

private:
    using Key = std::vector<int>;
    std::map<Key, std::vector<Launch>> plans_;
    std::map<Key, bool> refused_;
    std::map<std::string, CUfunction> functions_;
    std::map<std::string, CUmodule> modules_;
    using Options = std::map<std::string, std::vector<std::string>>;  // of the compiler, by the key of a kernel
    Options* missing_ = nullptr;  // when it is set, kernel() writes down what it does not have
    std::map<std::vector<int>, Launch> bottlenecks_;
    CUfunction stem_ = nullptr;
    void *trunk_[2] = { nullptr, nullptr }, *wide_ = nullptr, *gates_ = nullptr, *squeezed_ = nullptr, *done_ = nullptr;
    size_t sizes_[7] = {};

    static int before(int size, int stride) { return std::max((up(size, stride) - 1) * stride + 3 - size, 0) / 2; }

    bool reserve(tfcuda::Context& ctx, int B, int H, int W, bool& moved) {
        size_t need[7] = { 0, 0, 0, 0, 0, (size_t)B * 4, (size_t)B * head_out * 2 };
        int h = up(H, 2), w = up(W, 2);
        need[0] = (size_t)B * h * w * stem_channels * 2;
        for (const Block& b : blocks) {
            h = up(h, b.stride); w = up(w, b.stride);
            const size_t pixels = (size_t)B * h * w * 2;
            for (int i = 0; i < 2; ++i) need[i] = std::max(need[i], pixels * (b.co ? b.co : b.cm));
            if (b.fused) continue;
            need[2] = std::max(need[2], pixels * b.cm);
            need[3] = std::max(need[3], (size_t)B * b.cm * 2);
            need[4] = std::max(need[4], (size_t)B * (b.cm / 16) * 16 * b.cr * 4);
        }
        bool fits = true;
        for (int i = 0; i < 7; ++i) fits &= need[i] <= sizes_[i];
        if (fits) return true;
        for (int i = 0; i < 7; ++i) need[i] = std::max(need[i], sizes_[i]);
        moved = true;
        plans_.clear();
        release();
        void** const buffers[7] = { &trunk_[0], &trunk_[1], &wide_, &gates_, &squeezed_, &done_, &pooled };
        for (int i = 0; i < 7; ++i) {
            if (need[i] && cudaMalloc(buffers[i], need[i]) != cudaSuccess) { release(); return false; }
            sizes_[i] = need[i];
        }
        return cudaMemsetAsync(done_, 0, sizes_[5], ctx.stream) == cudaSuccess;
    }

    CUfunction kernel(tfcuda::Context& ctx, const char* kind, const char* name, const std::vector<std::pair<const char*, int>>& sizes, CUmodule* module = nullptr) {
        std::string key = kind;
        std::vector<std::string> options { std::string("-D") + kind + "=1" };
        for (const auto& s : sizes) {
            options.push_back(std::string("-D") + s.first + "=" + std::to_string(s.second));
            key += "_" + std::to_string(s.second);
        }
        const auto found = functions_.find(key);
        if (found != functions_.end()) return found->second;
        if (missing_) { (*missing_)[key] = options; return nullptr; }
        CUmodule& m = modules_[key];
        if (!m) m = tfcuda::compile_or_load_module(ctx, "tf_" + key, source, options, true);
        CUfunction fn = m ? tfcuda::get_kernel(ctx, m, name) : nullptr;
        if (fn && !tfcuda::set_kernel_max_smem(ctx, fn, card_of(ctx).smem)) fn = nullptr;
        if (!fn) std::fprintf(stderr, "[tf_cnn] %s is not available: %s\n", key.c_str(), ctx.last_error.c_str());
        if (module) *module = m;
        return functions_[key] = fn;
    }

    // A new shape needs up to 14 kernels, and NVRTC takes 0.3 to 0.7 s for each that is not in the disk cache. It works on several at once.
    // One that fails stays away from modules_, and kernel() tries it again and tells why.
    void load_together(tfcuda::Context& ctx, const Options& kernels) {
        std::vector<Options::const_pointer> todo;
        for (const auto& k : kernels) todo.push_back(&k);
        std::vector<CUmodule> modules(todo.size());
        std::vector<tfcuda::Context> own(std::min<size_t>({ todo.size(), std::max(1u, std::thread::hardware_concurrency()), 8 }));
        std::atomic<size_t> next{0};
        const auto work = [&](tfcuda::Context& c) {
            c.sm_arch = ctx.sm_arch;
            c.cache_dir = ctx.cache_dir;
            c.nvrtc_include_dirs = ctx.nvrtc_include_dirs;
            if (cuCtxSetCurrent(ctx.cu_ctx) != CUDA_SUCCESS) return;
            for (size_t i; (i = next++) < todo.size();) modules[i] = tfcuda::compile_or_load_module(c, "tf_" + todo[i]->first, source, todo[i]->second, true);
        };
        std::vector<std::thread> threads;
        try {
            for (tfcuda::Context& c : own) threads.emplace_back(work, std::ref(c));
        } catch (const std::system_error&) {}  // the system gives no more threads
        for (std::thread& t : threads) t.join();
        for (const tfcuda::Context& c : own) ctx.loaded_modules.insert(ctx.loaded_modules.end(), c.loaded_modules.begin(), c.loaded_modules.end());
        for (size_t i = 0; i < todo.size(); ++i) if (modules[i]) modules_[todo[i]->first] = modules[i];
    }

    // The stem reads its weights from constant memory, in FP32 with the scale of the BatchNorm in them.
    bool load_stem(tfcuda::Context& ctx) {
        if (stem_) return true;
        CUmodule module = nullptr;
        CUfunction fn = kernel(ctx, "MB_STEM", "mb_stem", {}, &module);
        if (!fn) return false;
        std::vector<__half> w((size_t)stem_channels * 27);
        std::vector<float> scale((size_t)stem_channels), shift((size_t)stem_channels), table(w.size());
        if (cudaMemcpy(w.data(), stem.w, w.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(scale.data(), stem.scale, scale.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(shift.data(), stem.shift, shift.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        for (size_t i = 0; i < w.size(); ++i) table[i] = __half2float(w[i]) * scale[i / 27];
        CUdeviceptr to_w = 0, to_b = 0;
        size_t bytes_w = 0, bytes_b = 0;
        if (cuModuleGetGlobal(&to_w, &bytes_w, module, "mb_stem_w") != CUDA_SUCCESS || bytes_w != table.size() * 4 ||
            cuModuleGetGlobal(&to_b, &bytes_b, module, "mb_stem_b") != CUDA_SUCCESS || bytes_b != shift.size() * 4 ||
            cuMemcpyHtoD(to_w, table.data(), bytes_w) != CUDA_SUCCESS || cuMemcpyHtoD(to_b, shift.data(), bytes_b) != CUDA_SUCCESS) return false;
        stem_ = fn;
        return true;
    }

    // One place in the network: the block, its input and output size, and the buffer that holds the activation.
    struct Place { const Block* b; int B, h, w, ho, wo, now; };

    CUfunction fused_kernel(tfcuda::Context& ctx, const Block& b, const FusedPlan& p, bool relu) {
        return kernel(ctx, "MB_FUSED", "mb_fused", { { "MB_CI", b.ci }, { "MB_CM", b.cm }, { "MB_CO", b.co }, { "MB_S", b.stride }, { "MB_TH", p.th },
            { "MB_TW", p.tw }, { "MB_WN", p.wn }, { "MB_STAGES", p.stages }, { "MB_U", p.chunk.u }, { "MB_PER_SM", p.per_sm }, { "MB_RELU", relu } });
    }

    Launch fused(tfcuda::Context& ctx, const Place& at, const FusedPlan& p) {
        const Block& b = *at.b;
        return { fused_kernel(ctx, b, p, false), (unsigned)(up(at.ho, p.th) * up(at.wo, p.tw)), (unsigned)at.B, 1u, (unsigned)(p.th * p.tw / 16 * p.wn * 32), (unsigned)p.smem,
                 { trunk_[at.now], b.a.w, b.a.scale, b.a.shift, b.b.w, b.b.scale, b.b.shift, trunk_[at.now], trunk_[1 - at.now] },
                 { at.B, at.h, at.w, at.ho, at.wo, before(at.h, b.stride), before(at.w, b.stride), b.residual } };
    }

    Launch expand(tfcuda::Context& ctx, const Place& at, const ExpandPlan& p) {
        const Block& b = *at.b;
        const CUfunction fn = kernel(ctx, "MB_EXPAND", "mb_expand", { { "MB_N", p.n }, { "MB_WARPS", p.tile.warps }, { "MB_MW", p.tile.mw },
            { "MB_S", b.stride }, { "MB_STAGES", p.stages }, { "MB_U", p.chunk.u }, { "MB_Q", p.chunk.q }, { "MB_PER_SM", p.per_sm } });
        return { fn, (unsigned)(b.cm / p.n), (unsigned)p.parts, (unsigned)at.B, (unsigned)p.tile.warps * 32, (unsigned)p.smem(b.cr),
                 { trunk_[at.now], b.a.w, b.a.scale, b.a.shift, b.d.w, b.d.shift, b.r.w, b.r.shift, b.e.w, b.e.shift, wide_, gates_, squeezed_, done_ },
                 { at.B, at.h, at.w, at.ho, at.wo, before(at.h, b.stride), before(at.w, b.stride), b.ci, b.cm, b.cr, p.rows, p.parts } };
    }

    // In place: nothing reads the activation before this block any more, and the thread that writes a value reads its residual.
    Launch project(tfcuda::Context& ctx, const Place& at, const ProjectPlan& p) {
        const Block& b = *at.b;
        const CUfunction fn = kernel(ctx, "MB_PROJECT", "mb_project", { { "MB_M16", p.m16 }, { "MB_N8", p.n8 }, { "MB_WM", p.wm }, { "MB_WN", p.wn },
            { "MB_STAGES", p.stages }, { "MB_U", p.chunk.u }, { "MB_Q", p.chunk.q }, { "MB_PER_SM", p.per_sm } });
        return { fn, (unsigned)(b.co / (p.n8 * 8)), (unsigned)up(at.ho * at.wo, p.m16 * 16), (unsigned)at.B, (unsigned)(p.wm * p.wn * 32), (unsigned)p.smem(b.cm),
                 { wide_, gates_, b.b.w, b.b.scale, b.b.shift, trunk_[at.now], trunk_[at.now] }, { at.B, at.ho * at.wo, b.cm, b.co, b.residual } };
    }

    Launch last(tfcuda::Context& ctx, const Place& at, const ExpandPlan& p) {
        const CUfunction fn = kernel(ctx, "MB_HEAD", "mb_head", { { "MB_N", p.n }, { "MB_WARPS", p.tile.warps }, { "MB_MW", p.tile.mw },
            { "MB_STAGES", p.stages }, { "MB_U", p.chunk.u }, { "MB_Q", p.chunk.q }, { "MB_PER_SM", p.per_sm } });
        return { fn, (unsigned)(head_out / p.n), (unsigned)at.B, 1u, (unsigned)p.tile.warps * 32, (unsigned)p.smem(0),
                 { trunk_[at.now], head.w, head.scale, head.shift, pooled }, { at.B, at.h * at.w, head_in, head_out } };
    }

    // Calls take(kind, place) for every step. False: a step has no plan for this size.
    template <class Take>
    bool walk(int B, int H, int W, Take take) const {
        Place at { nullptr, B, up(H, 2), up(W, 2), 0, 0, 0 };
        for (const Block& b : blocks) {
            at.b = &b;
            at.ho = up(at.h, b.stride);
            at.wo = up(at.w, b.stride);
            if (!take(at)) return false;
            if (b.fused) at.now = 1 - at.now;
            at.h = at.ho;
            at.w = at.wo;
        }
        at.b = nullptr;
        return take(at);
    }

    // With missing_ it only says whether every step has a plan.
    bool build(tfcuda::Context& ctx, int B, int H, int W, std::vector<Launch>& plan) {
        if (!load_stem(ctx) && !missing_) return false;
        plan.clear();
        const Card card = card_of(ctx);
        const bool whole = walk(B, H, W, [&](const Place& at) {
            if (!at.b) {
                const auto p = expand_plans(card, B, at.h, at.w, at.h, 1, head_in, head_out, 0, 1);
                if (!p.empty()) plan.push_back(last(ctx, at, p[0]));
                return !p.empty();
            }
            const Block& b = *at.b;
            if (b.fused) {
                const auto p = fused_plans(card, B, at.ho, at.wo, b.ci, b.cm, b.co, b.stride);
                if (!p.empty()) plan.push_back(fused(ctx, at, p[0]));
                return !p.empty();
            }
            const auto p = expand_plans(card, B, at.h, at.w, at.ho, b.stride, b.ci, b.cm, b.cr);
            const auto q = project_plans(card, B, at.ho * at.wo, b.cm, b.co);
            if (p.empty() || q.empty()) return false;
            plan.push_back(expand(ctx, at, p[0]));
            plan.push_back(project(ctx, at, q[0]));
            return true;
        });
        return whole && (missing_ || std::all_of(plan.begin(), plan.end(), [&](const Launch& l) { return l.fn && (int)l.smem <= ctx.max_smem_optin; }));
    }
};

}  // namespace tfmb
