// SPDX-License-Identifier: MIT
// tinyfused reusable bare-Metal core (single source of truth C++/ObjC++ header).
// Zero PyTorch / MLX / CoreML / ONNX Runtime dependencies — macOS Metal.framework + Foundation only.
//
// Features:
//   - Runtime MSL compilation (Metal 4 on macOS 26+, Metal 3 fallback on macOS 13-15)
//   - Apple9 native BF16 detection (MTLGPUFamilyApple9 -> TF_HAS_BF16 preprocessor macro)
//   - Persistent MTLBinaryArchive disk cache (cold startup < 50 ms after first run)
//   - Zero-copy page-aligned mmap -> MTLBuffer (newBufferWithBytesNoCopy, demand-paged by default)
//   - Relocatable shader path resolution relative to the loaded .dylib via dladdr()
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

namespace tfmetal {

// Launch argument layouts mirrored byte-for-byte in tf_metal_common.metal.
struct FusedNormParams {
    int32_t M, D;
    float eps;
    int32_t has_bias;   // 1: y += b after the scale; 0: b is never read
};
struct QkvRopeParams {
    int32_t B, S, Hq, Hkv, D, rope_dims, max_seq, pos_offset, interleaved;
    float log2_theta;
};
static_assert(sizeof(FusedNormParams) == 16, "FusedNormParams must match the MSL struct");
static_assert(sizeof(QkvRopeParams) == 40, "QkvRopeParams must match the MSL struct");

struct MappedWeights {
    void* ptr = nullptr;
    size_t size = 0;      // page-aligned mapping length
    size_t raw_size = 0;  // exact .tfw file size in bytes (bound for every tensor range)
    int fd = -1;
#ifdef __OBJC__
    id<MTLBuffer> buf = nil;
#else
    void* buf = nullptr;
#endif
};

struct Context {
#ifdef __OBJC__
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    id<MTLBinaryArchive> archive = nil;
#else
    void* device = nullptr;
    void* queue = nullptr;
    void* lib = nullptr;
    void* archive = nullptr;
#endif
    bool has_metal4 = false;
    bool has_bf16 = false;
    bool archive_dirty = false;
    std::string archive_path;
    std::string device_name;
    std::string last_error;
};

bool init_context(Context& ctx, const std::string& msl_source, const std::string& archive_path = "");
enum class MathMode { Fast, Precise };
bool init_context(Context& ctx, const std::string& msl_source, const std::string& archive_path, MathMode math);
void save_archive(Context& ctx);
void destroy_context(Context& ctx);

// Maps <path> and validates its <path>.json manifest against the file size (see
// validate_tfw_manifest). Fails closed on any out-of-bounds or malformed tensor entry.
bool mmap_weights(Context& ctx, const std::string& path, MappedWeights& out, bool prefetch = false);
void unmap_weights(MappedWeights& w);

// Validates a .tfw.json manifest against the byte size of its .tfw file:
//   - "total_bytes" (if present) is a non-negative integer <= file_size
//   - every "offsets"/"tensors" entry is a non-negative integer offset (or an object with
//     integer "offset" and optional integer "nbytes") with offset + nbytes <= file_size
//     (overflow-safe) and offset < file_size.
// Returns false and sets err on the first violation.
bool validate_tfw_manifest(const std::string& json_path, size_t file_size, std::string& err);

// True when [off, off + nbytes) lies inside the mapped .tfw file (overflow-safe).
inline bool tfw_range_ok(const MappedWeights& w, size_t off, size_t nbytes) {
    return off <= w.raw_size && nbytes <= w.raw_size - off;
}

// Required manifest lookup: returns the offset for key, or 0 and records the first missing
// key in `missing` so the caller fails init instead of silently reading the file header.
template <class OffsetMap>
inline size_t tfw_require(const OffsetMap& offsets, const std::string& key, std::string& missing) {
    auto it = offsets.find(key);
    if (it != offsets.end()) return (size_t)it->second;
    if (missing.empty()) missing = key;
    return 0;
}

// Optional manifest lookup (quantization variants, optional biases): 0 when absent.
template <class OffsetMap>
inline size_t tfw_optional(const OffsetMap& offsets, const std::string& key) {
    auto it = offsets.find(key);
    return it != offsets.end() ? (size_t)it->second : 0;
}

#ifdef __OBJC__
// Rows of a tile of TF_FLOAT_BLOCKS (tf_metal_conv1d.metal).
inline int float_tile_rows(const Context& ctx) { return ctx.has_bf16 ? 8 : 24; }

// Weights in the order in which tf_products (tf_metal_conv1d.metal) reads them.
class WeightStream {
public:
    // Appends the given taps of W[tap][C_out][row], padded with zeros to 32 columns, and returns
    // their offset. A negative tap stands for zeros.
    template <typename T>
    size_t add(const MappedWeights& weights, size_t off, const std::vector<int>& taps, int C_out, int C_in, int row) {
        const size_t start = bytes.size(), plane = (size_t)C_out * row;
        for (int tap : taps) in_range &= tap < 0 || tfw_range_ok(weights, off, (tap + 1) * plane * sizeof(T));
        if (!in_range) return 0;
        const T* w = (const T*)((const char*)weights.ptr + off);
        const auto padded = [](int c) { return (size_t)((c + 31) / 32 * 32); };
        bytes.resize(start + taps.size() * padded(C_out) * padded(C_in) * sizeof(T));
        T* out = (T*)(bytes.data() + start);
        for (int n0 = 0; n0 < C_out; n0 += 32)
            for (int c0 = 0; c0 < C_in; c0 += 32)
                for (int tap : taps)
                    for (int block = 0; block < 16; ++block)
                        for (int c = c0 + block / 4 * 8, c_end = c + 8; c < c_end; ++c)
                            for (int n = n0 + block % 4 * 8, n_end = n + 8; n < n_end; ++n)
                                *out++ = (tap >= 0 && n < C_out && c < C_in) ? w[tap * plane + (size_t)n * row + c] : T(0);
        return start;
    }

    // All K taps in order.
    template <typename T>
    size_t add(const MappedWeights& weights, size_t off, int K, int C_out, int C_in, int row) {
        std::vector<int> taps(K);
        for (int k = 0; k < K; ++k) taps[k] = k;
        return add<T>(weights, off, taps, C_out, C_in, row);
    }

    size_t size() const { return bytes.size(); }

    // Moves the stream into a buffer; nil when a tensor was outside the .tfw file or memory ran out.
    id<MTLBuffer> upload(id<MTLDevice> device) {
        std::vector<char> data;
        data.swap(bytes);
        if (!in_range || data.empty()) return nil;
        return [device newBufferWithBytes:data.data() length:data.size() options:MTLResourceStorageModeShared];
    }

private:
    std::vector<char> bytes;
    bool in_range = true;
};
#endif

// Per-user MTLBinaryArchive cache path: $HOME/.cache/tinyfused/metal_cache/<file_name>.
// The cache directory is created with mode 0700 and must be a real directory owned by the
// current user. Returns "" (archive disabled, never a shared /tmp fallback) when unavailable, and under Metal's shader validation.
std::string archive_cache_path(const std::string& file_name);

// Resolve a .metal shader file path: uses provided_path if non-empty and readable,
// otherwise searches relative to the loaded .dylib (wheel _shaders/, sibling shaders/,
// flat dylib dir, TF_METAL_SHADER_DIR, or repository native/ layout).
std::string dylib_dir();
std::string resolve_shader_path(
    const char* provided_path,
    const char* filename,
    const char* engine_subdir = nullptr
);
bool read_text_file(const std::string& path, std::string& out, std::string& err);
// Puts shared shaders, in this order, before the source of an engine that builds its library itself. `first` is the path of a shader that
// the engine has found already: it comes before them, and they are looked for beside it.
bool add_shaders(std::string& source, std::initializer_list<const char*> shared, std::string& err, const std::string& first = "");

// Threads for each of M rows of D channels in the kernels that add a residual and normalise with one barrier (t5b_res_norm,
// clm_res_norm_f32_to_f16, tsf_res_add_rmsnorm_f16, te_res_norm_f16, vit_res_bias_ln). A few rows are done first with a
// thread for every 4 channels.
inline int norm_threads(int M, int D) { return (D / (M > 64 ? 8 : 4) + 31) / 32 * 32; }

// After how many layers an engine sends its work off when the caller leaves that to it: every commit costs 25 to 45 us, but the windows of
// the system wait for the piece that the GPU is at. `layer` is the number of multiply-adds in a layer. 0: all layers in one piece.
inline int layers_per_commit(double layer, int layers) {
    const int some = std::max(1, (int)(25e9 / std::max(layer, 1.0)));  // 25 ms on an M1
    return some >= layers ? 0 : some;
}

#ifdef __OBJC__
// waitUntilCompleted for the thread that called the engine, which stays awake. As soon as all threads of a process sleep, the clock of
// the CPU falls, and what the host does after the GPU and before the next call takes up to four times as long.
// `last`: the call has sent the GPU everything, so this is the time for tf_metal_core_while_waiting.
void wait_until_done(id<MTLCommandBuffer> cb, bool last = true);
// Metal refuses a buffer above maxBufferLength, and nil in a pass gives a wrong answer without an error. An engine passes what it
// makes through kept() and asks has_room() after the last one, before it writes to any of them.
struct Room {
    bool refused = false;
    id<MTLBuffer> kept(id<MTLBuffer> made) { refused |= !made; return made; }
    bool has_room(std::string& err) {
        if (!refused) return true;
        refused = false;
        err = "No memory for the buffers of this call";
        return false;
    }
    // After a refusal: what could be made would stay in memory while something else runs the call.
    static void drop(std::initializer_list<__strong id<MTLBuffer>*> all) {
        for (__strong id<MTLBuffer>* buf : all) *buf = nil;
    }
};

// True when the committed+waited command buffer failed; writes a readable reason to err.
bool cb_failed(id<MTLCommandBuffer> cb, std::string& err);
// Same, for `last` plus every buffer committed before it on the same serial queue (all complete
// once `last` has completed). Reports the earliest failure; always clears `earlier`.
bool cb_chain_failed(id<MTLCommandBuffer> last, std::vector<id<MTLCommandBuffer>>& earlier, std::string& err);

id<MTLComputePipelineState> make_pipeline(
    Context& ctx,
    NSString* fn_name,
    const int* int_consts = nullptr,
    int n_int_consts = 0,
    const bool* bool_consts = nullptr,
    int n_bool_consts = 0,
    int bool_base_idx = 0,
    int int_base_idx = 0
);

// h = x + residual (f32, stored; h may alias x or residual), y = half(norm(h) * w (+ b)) with the pipeline of
// fused_residual_layernorm_f32_to_f16 or fused_residual_rmsnorm_f32_to_f16. b may be nil when has_bias == 0.
// One threadgroup per row (256 threads for D >= 768, else 128). Returns false, encoding nothing, for a
// non-positive shape, a missing buffer or a buffer shorter than the shape needs.
bool encode_residual_norm(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                          id<MTLBuffer> x, id<MTLBuffer> residual, id<MTLBuffer> w, id<MTLBuffer> b,
                          id<MTLBuffer> h, id<MTLBuffer> y, const FusedNormParams& p);

// fused_qkv_rope_kv_scatter_f16: qkv [B, S, (Hq + 2 Hkv) D] -> q [B, Hq, S, D], K / V caches [B, Hkv, max_seq, D]
// at slot pos_offset + s (K rotated). Any D >= 1 and even rope_dims <= D: D % 4 == rope_dims % 4 == 0 takes the
// half4 path, anything else the scalar one. Returns false, encoding nothing, for an invalid shape, 64-bit /
// 32-bit grid overflow, or a buffer shorter than the shape needs; B * S == 0 returns true without encoding.
bool encode_qkv_rope_scatter(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                             id<MTLBuffer> qkv, id<MTLBuffer> q, id<MTLBuffer> k_cache, id<MTLBuffer> v_cache,
                             const QkvRopeParams& p);

// BF12: 12-bit weights, 25% smaller than FP16. Sign, 4 exponent bits and the upper 7 mantissa bits,
// plus a CSR list of escapes that keep their FP16 value. Packed on the GPU from the mapped FP16 weights.
//
// The planes hold every normal BF16 weight below 2.0. They cannot hold 2.0 and more, any weight that uses
// the lower 3 of the 10 mantissa bits (most weights of an FP16 or FP32 checkpoint), and most BF16 weights
// below 2^-14, because those are FP16 subnormals.
enum class Bf12Policy {
    // For `fp16` and `auto`. Unpacking gives back every FP16 bit: what the planes cannot hold is an escape,
    // and a matrix with more than 4096 escapes stays invalid, so the engine runs it in FP16.
    Exact,
    // For an explicit `bf12`. Mantissas are rounded to 7 bits, and only 2.0 and more are escapes.
    Rounded,
};

struct Bf12Spec {
    NSUInteger src_off = 0;
    int N = 0;
    int K = 0;
};

struct Bf12Matrix {
    NSUInteger hi8_off = 0;
    NSUInteger lo4_off = 0;
    NSUInteger esc_ptr_off = 0;
    NSUInteger esc_col_off = 0;
    NSUInteger esc_val_off = 0;
    int N = 0;
    int K = 0;
    int n_esc = 0;
    bool valid = false;
};

struct Bf12Pool {
    id<MTLBuffer> b_hi8 = nil;
    id<MTLBuffer> b_lo4 = nil;
    id<MTLBuffer> b_esc_ptr = nil;
    id<MTLBuffer> b_esc_col = nil;
    id<MTLBuffer> b_esc_val = nil;
    std::vector<Bf12Matrix> mats;
    bool ready = false;
};

bool pack_bf12_pool(
    Context& ctx,
    id<MTLComputePipelineState> pso_pack,
    id<MTLBuffer> src_weights,
    const std::vector<Bf12Spec>& specs,
    Bf12Policy policy,
    Bf12Pool& out
);
// out[0]: matrices held in BF12, out[1]: matrices offered, out[2]: escapes.
void bf12_pool_stats(const Bf12Pool& pool, int* out);
void destroy_bf12_pool(Bf12Pool& pool);

// A tile of tf_metal_blocks.metal: blocks of 8 rows, of 8 outputs and of 8 channels that load together, and the SIMD groups that
// share its channels. down: the tiles of all rows for the same outputs come one after the other. No rows: another product is faster.
struct BlockTile { int rows, outputs, unit, parts; bool down; };

// The fastest on average over 27 shapes of weights and 9 to 3136 rows, on an M1 and on an M3 Pro, when every product has other weights
// than the one before. In FP32 over 13 shapes and 197 to 4112 rows (M3 Pro: 2056). paired: W has 2 * N rows, for a gate.
BlockTile block_tile(bool apple9, int M, int N, int K, bool paired = false, bool fp32 = false);

// Starts a kernel made for the tile, its buffers being set. False, with nothing started, where the GPU cannot run it.
bool dispatch_blocks(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, const BlockTile& t, int M, int N, bool paired = false);

// Shared Metal 4 (macOS 26+) mpp::tensor_ops::matmul2d fused-epilogue GEMM dispatcher.
// Zero-overhead opt-in for any engine: init() compiles tf_metal4_gemm.metal once into a
// dedicated MTLLibrary + MTLBinaryArchive and returns false cleanly on macOS < 26 or when
// TF_METAL_DISABLE_M4=1 is set, letting callers fall back to Metal 3 MPS / simdgroup_matrix.
enum M4Epi : int {
    M4_EPI_STORE        = 0,
    M4_EPI_SILU         = 1,
    M4_EPI_GLU          = 2,
    M4_EPI_SWIGLU       = 3,
    M4_EPI_RESIDUAL     = 4,
    M4_EPI_FLOAT        = 5,
    M4_EPI_RELU         = 6,
    M4_EPI_GELU_EXACT   = 7,
    M4_EPI_GELU_TANH    = 8,
    M4_EPI_GEGLU_TANH   = 9,
    M4_EPI_GEGLU_EXACT  = 10,
    M4_EPI_RESIDUAL_F16 = 11,
    M4_EPI_QUICK_GELU   = 12,
};

struct M4Gemm {
    Context m4_ctx;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pso_cache;
    id<MTLBuffer> splitk_scratch = nil;
    NSUInteger splitk_cap_bytes = 0;
    bool ready = false;
    bool blocks = true; // false: only the tiles of matmul2d, which add in another order
    bool fp32 = false;  // X, W, the bias and out are in FP32. Then encode is true only where block_tile has a tile.

    bool init(const Context& parent_ctx);
    void save_archive();
    void destroy();

    // Encodes Y[M, N] = X[M, K] * W[N, K]^T (or paired [2N, K]) with fused epilogue inside `enc`.
    // Returns false if Metal 4 is unavailable or PSO creation fails (caller may fall back).
    bool encode(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> X, NSUInteger x_off,
        id<MTLBuffer> W, NSUInteger w_off,
        id<MTLBuffer> bias, NSUInteger b_off, bool has_bias,
        id<MTLBuffer> out, NSUInteger out_off,
        int M, int N, int K,
        int epi,
        float scale = 1.0f,
        bool bias_f16 = false,
        bool allow_splitk = true
    );
};
#endif

#ifdef __OBJC__
// Host side of the convolutions with streamed FP32 weights in tf_metal_conv1d.metal.
struct TfConvParams { int T, C_in, C_out, K, dilation, stride, pad, skip, add, end; float slope; int groups = 0, plane = 0, zeros = 0; };
enum { TF_END_STORE = 0, TF_END_SNAKE = 1, TF_END_MEAN = 2, TF_END_ACT = 3, TF_END_STATS = 4 };

// out[T, C] = conv(in) + (skip ? x : 0) + (add ? out : 0), then one of TF_END_* into `act`.
// 7 and more taps take tf_toom_conv_f32, others tf_residual_conv_f32. Without `in`, `points` already holds the
// transformed input. `act` is used from act_off on.
struct ResidualConv {
    static constexpr int kZeroRows = 64;                          // TF_ZERO_ROWS
    static constexpr NSUInteger kStart = kZeroRows * 256 * 4;      // row 0 of an input, behind rows of zeros
    static size_t input_bytes(size_t values) { return kStart + values + (kZeroRows + 24) * 256 * 4; }
    static size_t points_bytes(size_t values) { return 7 * (values / 4 + (kZeroRows + 24) * 256 * 4); } // plane <= T / 4 + 64
    static int groups(int K) { return K >= 7 ? (K + 3) / 4 : 0; } // for TfConvParams

    // Rows that a convolution writes, and for tf_toom_conv_f32 the rows of a tile, those of its output before the
    // inverse transform, those of its input behind the transform, and their distance from one point to the next.
    static int output_rows(const TfConvParams& p) {
        return p.T + (p.end == TF_END_STORE || p.end == TF_END_STATS ? 0 : kZeroRows);
    }
    static int toom_tile(const TfConvParams& p) { return p.C_out > 128 ? 24 : 16; }
    static int toom_rows(const TfConvParams& p) {
        const int span = 4 * p.dilation; // output rows of p.dilation transformed rows
        return (output_rows(p) + span - 1) / span * p.dilation;
    }
    static int input_rows(const TfConvParams& p) { return toom_rows(p) + (p.groups - 1) * p.dilation; }
    static int plane(const TfConvParams& p) { return input_rows(p) + 24; } // the last tile reads behind them

    id<MTLComputePipelineState> direct = nil, toom_input = nil, toom[2] = {nil}; // toom: 2 and 3 blocks of rows
    id<MTLBuffer> points = nil; // [7, plane, C]

    bool init(Context& ctx) {
        direct = make_pipeline(ctx, @"tf_residual_conv_f32");
        toom_input = make_pipeline(ctx, @"tf_toom_input_f32");
        toom[0] = make_pipeline(ctx, @"tf_toom_conv_f32_2");
        toom[1] = make_pipeline(ctx, @"tf_toom_conv_f32_3");
        return direct && toom_input && toom[0] && toom[1];
    }

    void encode(const Context& ctx, id<MTLComputeCommandEncoder> enc, TfConvParams p, id<MTLBuffer> weights,
                id<MTLBuffer> in, NSUInteger in_off, NSUInteger w_off, NSUInteger bias_off, NSUInteger alpha_off,
                id<MTLBuffer> act, id<MTLBuffer> x, id<MTLBuffer> out, NSUInteger act_off = kStart) const {
        const int rows = p.groups ? toom_rows(p) : output_rows(p);
        p.plane = plane(p);
        if (p.groups && in) {
            const NSUInteger columns = (NSUInteger)p.C_in / 4;
            [enc setComputePipelineState:toom_input];
            [enc setBuffer:in offset:in_off atIndex:0];
            [enc setBuffer:points offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(columns, (NSUInteger)input_rows(p), 1) threadsPerThreadgroup:MTLSizeMake(columns, 256 / columns, 1)];
        }
        const int tile = p.groups ? toom_tile(p) : float_tile_rows(ctx);
        [enc setComputePipelineState:p.groups ? toom[tile / 8 - 2] : direct];
        [enc setBuffer:p.groups ? points : in offset:p.groups ? 0 : in_off atIndex:0];
        [enc setBuffer:weights offset:w_off atIndex:1];
        [enc setBuffer:weights offset:bias_off atIndex:2];
        [enc setBuffer:weights offset:alpha_off atIndex:3];
        [enc setBuffer:act offset:act_off atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc setBuffer:x offset:0 atIndex:6];
        [enc setBuffer:out offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(p.C_out + 31) / 32, (NSUInteger)(rows + tile - 1) / tile, 1)
            threadsPerThreadgroup:MTLSizeMake(p.groups ? 7 * 32 : 32, 1, 1)];
    }
};
#endif

} // namespace tfmetal

// Universal C ABI introspection & health probe exported by every bare-Metal dylib.
extern "C" {
// Directory for compiled shader archives (absolute; "" restores the default,
// which follows TINYFUSED_CACHE_DIR / XDG_CACHE_HOME like Python's
// default_cache_dir("metal_cache")).
void tf_metal_core_set_archive_dir(const char* dir);
const char* tf_metal_core_device_name();
int tf_metal_core_has_bf16();
int tf_metal_core_has_metal4();
int tf_metal_core_probe_metal();
const char* tf_metal_core_resolve_shader(const char* filename, const char* engine_subdir);
int tf_metal_core_compile_msl_files(const char* const* paths, int n_paths, char* err_buf, int err_cap);
// Validates <tfw_path>.json against the size of <tfw_path>. Returns 1 when valid, else 0
// with the reason in err_buf.
int tf_metal_core_validate_tfw(const char* tfw_path, char* err_buf, int err_cap);
}
