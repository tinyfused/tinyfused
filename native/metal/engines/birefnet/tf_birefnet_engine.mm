// SPDX-License-Identifier: MIT
// tinyfused bare-Metal BiRefNet-general Engine (Objective-C++ + Metal + MPS, v2 Optimized)
// ZERO PyTorch / MLX / ONNX Runtime / CoreML at inference time!
//
// Highlights:
//   - Apple MPSMatrixMultiplication for FP16 GEMMs (direct fp16*fp16->fp32 beta=1.0 residual!)
//     with zero-overhead bias fusion into FlashAttention, LayerNorm2, and Resize!
//   - Native Metal bfloat16 (simdgroup_bfloat8x8) path on Apple9 / M3+
//   - 64x64 swizzled Fused Implicit-GEMM DCNv2 (0 bytes cols DRAM, 16x less bilinear ALU!)
//   - Swizzled Fused Implicit-GEMM Conv2d (0 bytes im2col DRAM!)
//   - SRAM-resident Swin-L ws=12 Window FlashAttention-2 (0 bytes N x N attn matrix!)
//   - Tiled SRAM ipt_blk1.conv1 (64x less DRAM) + Algebraic bilinear-dot final head (905 MB saved!)
//   - Fine-grained row-strip command-buffer pipelining (lpc) for < 4 ms 60 Hz UI guardrail!

#import "tf_metal_core.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static thread_local std::string g_last_error;

struct BfGemmParams { int M, N, K, out_stride, out_col_off, m_off, m_end; };
struct BfConvParams { int H, W, C_in, C_out, kh, kw, pad, out_stride, out_col_off, n_off_ch, m_off, m_end; };
struct BfDcnParams  { int H, W, k, pad, out_stride, out_col_off, m_off, m_end; };
struct BfSwinLnParams { int H, W, Hp, Wp, C, shift; };
struct BfWinAttnParams { int nW, nW_x, Hp, Wp, heads, C, shift; };
struct BfPatchMergeParams { int H, W, C; };
struct BfResizeParams { int H, W, OH, OW, C, in_stride, in_col_off, out_stride, out_col_off; };
struct BfToPatchesParams { int H, W, h, w, hg, wg; };
struct BfNormOutParams { int M, C, out_stride, out_col_off; };
struct BfGapParams { int M, out_stride, out_col_off; };
struct BfGateParams { int M, C; };
struct BfPreParams { int H, W; float inv_max; };
struct BfBiasActParams { int M, N, m_off, m_end; };

enum BfEpi : int {
    EPI_STORE_T      = 0,
    EPI_GELU_T       = 1,
    EPI_RELU_T       = 2,
    EPI_RESIDUAL_F32 = 3,
    EPI_STORE_F32    = 4,
    EPI_ADD_T        = 5,
    EPI_OFF_MOD      = 7,
};

struct SwinBlockOffs {
    NSUInteger norm1_w, norm1_b;
    NSUInteger qkv_w, qkv_b, rpb;
    NSUInteger proj_w, proj_b;
    NSUInteger norm2_w, norm2_b;
    NSUInteger fc1_w, fc1_b, fc2_w, fc2_b;
};

struct DcnBranchOffs {
    NSUInteger off_mod_w, off_mod_b;
    NSUInteger reg_w, reg_b;
    int k;
};

struct BasicDecBlkOffs {
    NSUInteger conv_in_w, conv_in_b;
    DcnBranchOffs branches[4];
    NSUInteger gap_w, gap_b;
    NSUInteger conv1_w, conv1_b;
    NSUInteger conv_out_w, conv_out_b;
    int c_in, c_out;
};

struct IptBlkOffs {
    NSUInteger conv1_w, conv1_b;
    NSUInteger conv_out_w, conv_out_b;
    int c_in, c_out;
};

static uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

static bool parse_tfw_json(
    const std::string& json_path,
    std::string& precision_out,
    std::unordered_map<std::string, NSUInteger>& offsets_out)
{
    std::ifstream ifs(json_path);
    if (!ifs) return false;
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string txt = ss.str();

    {
        auto pos = txt.find("\"precision\"");
        if (pos != std::string::npos) {
            auto c = txt.find(':', pos);
            auto q1 = txt.find('"', c + 1);
            auto q2 = txt.find('"', q1 + 1);
            if (q1 != std::string::npos && q2 != std::string::npos)
                precision_out = txt.substr(q1 + 1, q2 - q1 - 1);
        }
    }

    auto pos = txt.find("\"offsets\"");
    if (pos == std::string::npos) return false;
    auto b1 = txt.find('{', pos);
    auto b2 = txt.find('}', b1);
    if (b1 == std::string::npos || b2 == std::string::npos) return false;

    size_t i = b1 + 1;
    while (i < b2) {
        auto q1 = txt.find('"', i);
        if (q1 == std::string::npos || q1 >= b2) break;
        auto q2 = txt.find('"', q1 + 1);
        if (q2 == std::string::npos || q2 >= b2) break;
        std::string key = txt.substr(q1 + 1, q2 - q1 - 1);
        auto colon = txt.find(':', q2 + 1);
        if (colon == std::string::npos || colon >= b2) break;
        size_t ns = colon + 1;
        while (ns < b2 && (txt[ns] == ' ' || txt[ns] == '\t' || txt[ns] == '\n' || txt[ns] == '\r')) ++ns;
        size_t ne = ns;
        while (ne < b2 && txt[ne] >= '0' && txt[ne] <= '9') ++ne;
        if (ne > ns) offsets_out[key] = (NSUInteger)std::stoull(txt.substr(ns, ne - ns));
        i = ne + 1;
    }
    return !offsets_out.empty();
}

struct PsoKey {
    int kind, epi;
    bool bias;
    bool operator==(const PsoKey& o) const { return kind == o.kind && epi == o.epi && bias == o.bias; }
};
struct PsoKeyHash {
    size_t operator()(const PsoKey& k) const { return ((size_t)k.kind * 31 + k.epi) * 2 + (k.bias ? 1 : 0); }
};

struct MpsMmKey {
    int M, N, K, beta_int; // beta_int: 0 or 1
    bool operator==(const MpsMmKey& o) const { return M == o.M && N == o.N && K == o.K && beta_int == o.beta_int; }
};
struct MpsMmKeyHash {
    size_t operator()(const MpsMmKey& k) const {
        return (((size_t)k.M * 1000003ULL ^ (size_t)k.N) * 1000003ULL ^ (size_t)k.K) * 2 + (size_t)k.beta_int;
    }
};

struct BiRefNetEngine {
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    id<MTLBuffer> m4_weights = nil;
    std::unordered_map<NSUInteger, NSUInteger> m4_weight_offsets;

    ~BiRefNetEngine() { m4.destroy(); }
    tfmetal::MappedWeights weights;
    std::unordered_map<std::string, NSUInteger> offsets;
    std::string precision; // "fp16" (default, MPS+sg) or "bf16" (Apple9 native)
    bool use_bf16 = false;
    bool use_mps = false;  // true for fp16 mode (MPSMatrixMultiplication!)
    std::string device_info_str;

    // Weight offsets
    NSUInteger pe_proj_w, pe_proj_b, pe_norm_w, pe_norm_b;
    SwinBlockOffs swin_blocks[4][18];
    NSUInteger bb_norm_w[4], bb_norm_b[4];
    NSUInteger ds_norm_w[3], ds_norm_b[3], ds_red_w[3];

    BasicDecBlkOffs blk_squeeze, blk_dec4, blk_dec3, blk_dec2, blk_dec1;
    NSUInteger lat_w[3], lat_b[3];
    NSUInteger gdt_conv_w[3], gdt_conv_b[3], gdt_attn_w[3], gdt_attn_b[3];
    IptBlkOffs ipt_blks[5];
    NSUInteger out_w_p1, out_w_ipt1, out_b;

    // Cached MPSMatrixMultiplication kernels & weight MPSMatrix wrappers
    std::unordered_map<MpsMmKey, MPSMatrixMultiplication*, MpsMmKeyHash> mps_mm_cache;
    std::unordered_map<NSUInteger, MPSMatrix*> mps_w_cache;

    // Compute PSOs
    std::unordered_map<PsoKey, id<MTLComputePipelineState>, PsoKeyHash> mat_psos;
    id<MTLComputePipelineState> pso_dcnv2 = nil;
    id<MTLComputePipelineState> pso_win_attn = nil;
    id<MTLComputePipelineState> pso_swin_ln1 = nil;
    id<MTLComputePipelineState> pso_swin_unroll_ln2 = nil;
    id<MTLComputePipelineState> pso_patch_merge = nil;
    id<MTLComputePipelineState> pso_ln_out = nil;
    id<MTLComputePipelineState> pso_resize_f32 = nil;
    id<MTLComputePipelineState> pso_resize_t = nil;
    id<MTLComputePipelineState> pso_resize_t_bias = nil;
    id<MTLComputePipelineState> pso_to_patches = nil;
    id<MTLComputePipelineState> pso_offmod_k1 = nil;
    id<MTLComputePipelineState> pso_gap_mean = nil;
    id<MTLComputePipelineState> pso_gap_proj = nil;
    id<MTLComputePipelineState> pso_gap_bcast = nil;
    id<MTLComputePipelineState> pso_gdt_gate = nil;
    id<MTLComputePipelineState> pso_ipt1_conv1 = nil;
    id<MTLComputePipelineState> pso_final_p1 = nil;
    id<MTLComputePipelineState> pso_final_comb = nil;
    id<MTLComputePipelineState> pso_pre_u8 = nil;
    id<MTLComputePipelineState> pso_nchw_nhwc = nil;
    id<MTLComputePipelineState> pso_patch_embed = nil;
    id<MTLComputePipelineState> pso_sig_p1 = nil;
    id<MTLComputePipelineState> pso_sig_p2 = nil;
    id<MTLComputePipelineState> pso_probs_u8 = nil;
    id<MTLComputePipelineState> pso_bias_gelu_f32_f16 = nil;
    id<MTLComputePipelineState> pso_bias_relu_f32_f16 = nil;
    id<MTLComputePipelineState> pso_resize_add_f32_f16 = nil;

    // Static GPU buffers
    id<MTLBuffer> b_io_nchw = nil, b_io_u8 = nil, b_io_logits = nil, b_io_mask_u8 = nil;
    id<MTLBuffer> b_img_f32 = nil, b_img_half = nil;
    id<MTLBuffer> b_x1 = nil, b_x2 = nil, b_x3 = nil, b_x4 = nil;
    id<MTLBuffer> b_res = nil, b_work_a = nil, b_work_b = nil, b_aspp = nil, b_g_tmp = nil;
    id<MTLBuffer> b_mid = nil, b_mid2 = nil, b_off = nil, b_mod = nil;
    id<MTLBuffer> b_gap_mean = nil, b_gap_vec = nil, b_p1_1ch = nil;
    id<MTLBuffer> b_probs = nil, b_tg_min = nil, b_tg_max = nil, b_mm = nil;

    // Pacing state
    id<MTLCommandBuffer> cur_cb = nil;
    id<MTLComputeCommandEncoder> cur_enc = nil;
    id<MTLCommandBuffer> prev_cb = nil;
    int active_lpc = 0;

    // Required tensor: a missing key is recorded and fails init (never silent offset 0).
    mutable std::string missing_key;
    NSUInteger off(const std::string& k) const { return (NSUInteger)tfmetal::tfw_require(offsets, k, missing_key); }
    NSUInteger off_opt(const std::string& k) const { return (NSUInteger)tfmetal::tfw_optional(offsets, k); }

    NSString* tname(const char* base) const {
        return [NSString stringWithFormat:@"%s_%s", base, use_bf16 ? "bf16" : "f16"];
    }

    id<MTLComputePipelineState> get_mat_pso(int kind, int epi, bool bias) {
        PsoKey key{kind, epi, bias};
        auto it = mat_psos.find(key);
        if (it != mat_psos.end()) return it->second;
        const char* bases[4] = {
            use_bf16 ? "bf_gemm_bf16_32x64"   : "bf_gemm_f16_32x64",
            use_bf16 ? "bf_gemm_bf16_64x64"   : "bf_gemm_f16_64x64",
            use_bf16 ? "bf_conv2d_bf16_32x64" : "bf_conv2d_f16_32x64",
            use_bf16 ? "bf_conv2d_bf16_64x64" : "bf_conv2d_f16_64x64",
        };
        int ic = epi;
        bool bc = bias;
        id<MTLComputePipelineState> pso = tfmetal::make_pipeline(
            ctx, [NSString stringWithUTF8String:bases[kind]],
            &ic, 1, &bc, 1, 11, 10);
        mat_psos[key] = pso;
        return pso;
    }

    MPSMatrix* get_mps_w(NSUInteger w_off, int rows, int cols) {
        auto it = mps_w_cache.find(w_off);
        if (it != mps_w_cache.end()) return it->second;
        NSUInteger rb = [MPSMatrixDescriptor rowBytesForColumns:cols dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols rowBytes:rb dataType:MPSDataTypeFloat16];
        MPSMatrix* m = [[MPSMatrix alloc] initWithBuffer:weights.buf offset:w_off descriptor:d];
        mps_w_cache[w_off] = m;
        return m;
    }

    MPSMatrixMultiplication* get_mps_mm(int M, int N, int K, int beta_int) {
        MpsMmKey key{M, N, K, beta_int};
        auto it = mps_mm_cache.find(key);
        if (it != mps_mm_cache.end()) return it->second;
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:ctx.device
             transposeLeft:NO
            transposeRight:NO
                resultRows:M
             resultColumns:N
           interiorColumns:K
                     alpha:1.0
                      beta:(double)beta_int];
        mps_mm_cache[key] = mm;
        return mm;
    }

    void ensure_cb() {
        if (!cur_cb) cur_cb = [ctx.queue commandBuffer];
    }

    void ensure_enc() {
        ensure_cb();
        if (!cur_enc) cur_enc = [cur_cb computeCommandEncoder];
    }

    void end_enc_only() {
        if (cur_enc) {
            [cur_enc endEncoding];
            cur_enc = nil;
        }
    }

    // Every CB committed during the current forward; all are complete after the final wait
    // (single serial queue), so checking them there costs no extra synchronization.
    std::vector<id<MTLCommandBuffer>> committed_cbs;

    void flush_cb(bool wait_prev = false, bool wait_cur = false) {
        end_enc_only();
        if (cur_cb) {
            committed_cbs.push_back(cur_cb);
            [cur_cb commit];
            if (wait_cur) {
                tfmetal::wait_until_done(cur_cb);
                prev_cb = nil;
            } else {
                if (wait_prev && prev_cb) tfmetal::wait_until_done(prev_cb);
                prev_cb = cur_cb;
            }
            cur_cb = nil;
        }
    }

    double max_gf_per_slice() const {
        if (active_lpc <= 0) return 1e9;
        if (active_lpc == 1) return 22.0; // ~4.5 ms on M3 Pro
        if (active_lpc == 2) return 6.5;  // ~1.6 ms/CB -> passes BOTH standard & heavy 60 Hz UI guard < 4 ms!
        return 5.0;                       // ~1.2 ms/CB sync ultra-interactive
    }

    void maybe_commit_after_op(double op_gf) {
        if (active_lpc <= 0) return;
        if (active_lpc >= 2 && op_gf >= 1.8) {
            flush_cb(/*wait_prev=*/true, /*wait_cur=*/(active_lpc >= 3));
        }
    }

    // Fast MPSMatrixMultiplication NN FP16->FP32 GEMM (4.1-4.2 TFLOPS, 100% FP32 accumulation!)
    void enc_mps_gemm_f32(
        id<MTLBuffer> A, NSUInteger a_off,
        NSUInteger w_off, NSUInteger b_off,
        id<MTLBuffer> C, NSUInteger c_off,
        id<MTLBuffer> tmp_f32, size_t tmp_f32_bytes,
        int M, int N, int K,
        int out_stride, int out_col_off,
        int epi)
    {
        bool need_act_cast = (epi == EPI_GELU_T || epi == EPI_RELU_T);
        int beta_int = (epi == EPI_RESIDUAL_F32) ? 1 : 0;
        // Weight stored [K, N] (NN layout!)
        MPSMatrix* mW = get_mps_w(w_off, K, N);

        double total_gf = 2.0 * (double)M * (double)N * (double)K / 1e9;
        double limit_gf = max_gf_per_slice();
        int n_slices = (active_lpc > 0 && total_gf > limit_gf) ? (int)ceil(total_gf / limit_gf) : 1;
        int rows_per = ((M + n_slices - 1) / n_slices + 63) / 64 * 64;
        if (need_act_cast) {
            int max_tmp_rows = (int)((tmp_f32_bytes / ((size_t)N * 4)) & ~(size_t)63);
            if (max_tmp_rows < 64) max_tmp_rows = 64;
            if (rows_per > max_tmp_rows) rows_per = max_tmp_rows;
        }
        if (rows_per < 64) rows_per = 64;
        bool multi_cb = (active_lpc > 0 && rows_per < M);

        for (int mo = 0; mo < M; mo += rows_per) {
            int me = std::min(M, mo + rows_per);
            int mc = me - mo;
            end_enc_only();
            ensure_cb();

            MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:mc columns:K rowBytes:(NSUInteger)K * 2 dataType:MPSDataTypeFloat16];
            MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:A offset:(a_off + (size_t)mo * K * 2) descriptor:dA];

            MPSMatrix* mC = nil;
            if (need_act_cast) {
                MPSMatrixDescriptor* dT = [MPSMatrixDescriptor matrixDescriptorWithRows:mc columns:N rowBytes:(NSUInteger)N * 4 dataType:MPSDataTypeFloat32];
                mC = [[MPSMatrix alloc] initWithBuffer:tmp_f32 offset:0 descriptor:dT];
            } else {
                MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:mc columns:N rowBytes:(NSUInteger)out_stride * 4 dataType:MPSDataTypeFloat32];
                mC = [[MPSMatrix alloc] initWithBuffer:C offset:(c_off + ((size_t)mo * out_stride + out_col_off) * 4) descriptor:dC];
            }

            MPSMatrixMultiplication* mm = get_mps_mm(mc, N, K, beta_int);
            [mm encodeToCommandBuffer:cur_cb leftMatrix:mA rightMatrix:mW resultMatrix:mC];

            if (need_act_cast) {
                ensure_enc();
                BfBiasActParams bp{M, N, mo, me};
                [cur_enc setComputePipelineState:(epi == EPI_GELU_T ? pso_bias_gelu_f32_f16 : pso_bias_relu_f32_f16)];
                [cur_enc setBuffer:tmp_f32 offset:0 atIndex:0];
                [cur_enc setBuffer:weights.buf offset:b_off atIndex:1];
                [cur_enc setBuffer:C offset:c_off atIndex:2];
                [cur_enc setBytes:&bp length:sizeof(bp) atIndex:3];
                int n4 = N / 4;
                int tx = std::min(n4, 64);
                int ty = std::min(mc, std::max(1, 256 / tx));
                [cur_enc dispatchThreads:MTLSizeMake(n4, mc, 1) threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
            }

            if (multi_cb) flush_cb(/*wait_prev=*/true, /*wait_cur=*/(active_lpc >= 3));
        }
        if (!multi_cb) maybe_commit_after_op(total_gf);
    }

    void prepare_m4_weights() {
        if (use_bf16 || !m4.init(ctx)) return;
        id<MTLComputePipelineState> transpose = tfmetal::make_pipeline(ctx, @"bf_transpose_gemm_weights");
        if (!transpose) return;

        struct Projection { NSUInteger src, dst; int N, K; };
        std::vector<Projection> projections;
        NSUInteger bytes = 0;
        auto add = [&](NSUInteger src, int n, int k) {
            NSUInteger size = (NSUInteger)n * k * sizeof(uint16_t);
            if (src > weights.buf.length || size > weights.buf.length - src) return;
            projections.push_back({src, bytes, n, k});
            bytes += size;
        };
        const int depths[] = {2, 2, 18, 2};
        for (int stage = 0; stage < 4; ++stage) {
            int c = 192 << stage;
            for (int i = 0; i < depths[stage]; ++i) {
                const auto& b = swin_blocks[stage][i];
                add(b.qkv_w, 3 * c, c);
                add(b.proj_w, c, c);
                add(b.fc1_w, 4 * c, c);
                add(b.fc2_w, c, 4 * c);
            }
            if (stage < 3) add(ds_red_w[stage], 2 * c, 4 * c);
        }
        for (const auto* b : {&blk_squeeze, &blk_dec4, &blk_dec3, &blk_dec2, &blk_dec1}) {
            add(b->conv1_w, 64, 1280);
        }

        id<MTLBuffer> packed = [ctx.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!packed) return;
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:transpose];
        for (const auto& p : projections) {
            int dims[] = {p.N, p.K};
            [enc setBuffer:weights.buf offset:p.src atIndex:0];
            [enc setBuffer:packed offset:p.dst atIndex:1];
            [enc setBytes:dims length:sizeof(dims) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(p.N, p.K, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }
        [enc endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        if (cb.status != MTLCommandBufferStatusCompleted) return;
        m4_weights = packed;
        for (const auto& p : projections) m4_weight_offsets.emplace(p.src, p.dst);
    }

    // Unified GEMM dispatcher (MPS NN f32 in fp16 mode, swizzled simdgroup_bfloat8x8 in bf16 mode)
    void enc_gemm(
        id<MTLBuffer> A, NSUInteger a_off,
        NSUInteger w_off, NSUInteger b_off, bool has_bias,
        id<MTLBuffer> C, NSUInteger c_off,
        int M, int N, int K,
        int out_stride, int out_col_off,
        int epi,
        id<MTLBuffer> tmp_f32 = nil, size_t tmp_f32_bytes = 0)
    {
        if (use_mps) {
            enc_mps_gemm_f32(A, a_off, w_off, b_off, C, c_off, tmp_f32, tmp_f32_bytes, M, N, K, out_stride, out_col_off, epi);
            return;
        }
        bool use64 = (M >= 2048 && N >= 64);
        int bm = use64 ? 64 : 32;
        int bn = 64;
        id<MTLComputePipelineState> pso = nil;
        auto packed = m4_weight_offsets.find(w_off);
        const bool use_m4 = m4_weights && packed != m4_weight_offsets.end() &&
                            out_stride == N && out_col_off == 0 && epi != EPI_ADD_T;
        auto m4_epi = tfmetal::M4_EPI_STORE;
        if (epi == EPI_GELU_T) m4_epi = tfmetal::M4_EPI_GELU_EXACT;
        if (epi == EPI_RELU_T) m4_epi = tfmetal::M4_EPI_RELU;
        if (epi == EPI_STORE_F32) m4_epi = tfmetal::M4_EPI_FLOAT;
        if (epi == EPI_RESIDUAL_F32) m4_epi = tfmetal::M4_EPI_RESIDUAL;
        double total_gf = 2.0 * (double)M * (double)N * (double)K / 1e9;
        double limit_gf = max_gf_per_slice();
        int n_slices = (active_lpc > 0 && total_gf > limit_gf) ? (int)ceil(total_gf / limit_gf) : 1;
        int rows_per = ((M + n_slices - 1) / n_slices + bm - 1) / bm * bm;
        if (rows_per < bm) rows_per = bm;

        for (int mo = 0; mo < M; mo += rows_per) {
            int me = std::min(M, mo + rows_per);
            ensure_enc();
            const size_t out_elem = (epi == EPI_STORE_F32 || epi == EPI_RESIDUAL_F32) ? 4 : 2;
            if (!use_m4 || !m4.encode(cur_enc, A, a_off + (size_t)mo * K * 2,
                                      m4_weights, packed->second, weights.buf, b_off, has_bias,
                                      C, c_off + (size_t)mo * N * out_elem,
                                      me - mo, N, K, m4_epi, 1.0f, false, false)) {
                if (!pso) pso = get_mat_pso(use64 ? 1 : 0, epi, has_bias);
                BfGemmParams p{M, N, K, out_stride, out_col_off, mo, me};
                [cur_enc setComputePipelineState:pso];
                [cur_enc setBuffer:A offset:a_off atIndex:0];
                [cur_enc setBuffer:weights.buf offset:w_off atIndex:1];
                [cur_enc setBuffer:weights.buf offset:(has_bias ? b_off : 0) atIndex:2];
                [cur_enc setBuffer:C offset:c_off atIndex:3];
                [cur_enc setBytes:&p length:sizeof(p) atIndex:4];
                [cur_enc dispatchThreadgroups:MTLSizeMake((N + bn - 1) / bn, (me - mo + bm - 1) / bm, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            if (n_slices > 1) flush_cb(/*wait_prev=*/true, /*wait_cur=*/(active_lpc >= 3));
        }
        if (n_slices == 1) maybe_commit_after_op(total_gf);
    }

    void enc_conv2d(
        id<MTLBuffer> X, NSUInteger x_off,
        NSUInteger w_off, NSUInteger b_off, bool has_bias,
        id<MTLBuffer> out, NSUInteger out_off,
        id<MTLBuffer> out2, NSUInteger out2_off,
        int H, int W, int C_in, int C_out, int kh, int kw, int pad,
        int out_stride, int out_col_off, int epi, int n_off_ch = 0)
    {
        int M = H * W;
        bool use64 = (M >= 4096 && C_out >= 48);
        int bm = use64 ? 64 : 32;
        int bn = 64;
        id<MTLComputePipelineState> pso = get_mat_pso(use64 ? 3 : 2, epi, has_bias);
        double total_gf = 2.0 * (double)M * (double)kh * kw * C_in * C_out / 1e9;
        double limit_gf = max_gf_per_slice();
        int n_slices = (active_lpc > 0 && total_gf > limit_gf) ? (int)ceil(total_gf / limit_gf) : 1;
        int rows_per = ((M + n_slices - 1) / n_slices + bm - 1) / bm * bm;
        if (rows_per < bm) rows_per = bm;

        for (int mo = 0; mo < M; mo += rows_per) {
            int me = std::min(M, mo + rows_per);
            ensure_enc();
            BfConvParams p{H, W, C_in, C_out, kh, kw, pad, out_stride, out_col_off, n_off_ch, mo, me};
            [cur_enc setComputePipelineState:pso];
            [cur_enc setBuffer:X offset:x_off atIndex:0];
            [cur_enc setBuffer:weights.buf offset:w_off atIndex:1];
            [cur_enc setBuffer:weights.buf offset:(has_bias ? b_off : 0) atIndex:2];
            [cur_enc setBuffer:out offset:out_off atIndex:3];
            [cur_enc setBuffer:(out2 ? out2 : out) offset:(out2 ? out2_off : out_off) atIndex:4];
            [cur_enc setBytes:&p length:sizeof(p) atIndex:5];
            [cur_enc dispatchThreadgroups:MTLSizeMake((C_out + bn - 1) / bn, (me - mo + bm - 1) / bm, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (n_slices > 1) flush_cb(/*wait_prev=*/true, /*wait_cur=*/(active_lpc >= 3));
        }
        if (n_slices == 1) maybe_commit_after_op(total_gf);
    }

    // 64x64 swizzled Fused Implicit-GEMM DCNv2 (C_in=64, C_out=256)
    void enc_dcnv2(
        id<MTLBuffer> X, id<MTLBuffer> off_buf, id<MTLBuffer> mod_buf,
        NSUInteger w_off, NSUInteger b_off,
        id<MTLBuffer> out, int H, int W, int k, int out_stride, int out_col_off)
    {
        int M = H * W;
        int pad = k / 2;
        double total_gf = 2.0 * (double)M * (double)(k * k) * 64.0 * 256.0 / 1e9;
        double limit_gf = max_gf_per_slice();
        int n_slices = (active_lpc > 0 && total_gf > limit_gf) ? (int)ceil(total_gf / limit_gf) : 1;
        int rows_per = ((M + n_slices - 1) / n_slices + 63) / 64 * 64;
        if (rows_per < 64) rows_per = 64;

        for (int mo = 0; mo < M; mo += rows_per) {
            int me = std::min(M, mo + rows_per);
            ensure_enc();
            BfDcnParams p{H, W, k, pad, out_stride, out_col_off, mo, me};
            [cur_enc setComputePipelineState:pso_dcnv2];
            [cur_enc setBuffer:X offset:0 atIndex:0];
            [cur_enc setBuffer:off_buf offset:0 atIndex:1];
            [cur_enc setBuffer:mod_buf offset:0 atIndex:2];
            [cur_enc setBuffer:weights.buf offset:w_off atIndex:3];
            [cur_enc setBuffer:weights.buf offset:b_off atIndex:4];
            [cur_enc setBuffer:out offset:0 atIndex:5];
            [cur_enc setBytes:&p length:sizeof(p) atIndex:6];
            [cur_enc dispatchThreadgroups:MTLSizeMake(256 / 64, (me - mo + 63) / 64, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (n_slices > 1) flush_cb(/*wait_prev=*/true, /*wait_cur=*/(active_lpc >= 3));
        }
        if (n_slices == 1) maybe_commit_after_op(total_gf);
    }

    void enc_resize(
        bool is_f32,
        id<MTLBuffer> src, id<MTLBuffer> dst,
        int H, int W, int OH, int OW, int C,
        int in_stride, int in_col_off, int out_stride, int out_col_off,
        bool add_bias = false, NSUInteger bias_off = 0)
    {
        ensure_enc();
        BfResizeParams p{H, W, OH, OW, C, in_stride, in_col_off, out_stride, out_col_off};
        id<MTLComputePipelineState> pso = is_f32 ? pso_resize_f32 : (add_bias ? pso_resize_t_bias : pso_resize_t);
        [cur_enc setComputePipelineState:pso];
        [cur_enc setBuffer:src offset:0 atIndex:0];
        [cur_enc setBuffer:dst offset:0 atIndex:1];
        [cur_enc setBuffer:weights.buf offset:(add_bias ? bias_off : 0) atIndex:2];
        [cur_enc setBytes:&p length:sizeof(p) atIndex:3];
        int tx = std::min(C, 64);
        int ty = std::min(OW, std::max(1, 256 / tx));
        [cur_enc dispatchThreads:MTLSizeMake(C, OW, OH) threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
    }

    void enc_swin(id<MTLBuffer> img_f32, int H_in, int W_in, bool is_full_scale) {
        int Wh = H_in / 4, Ww = W_in / 4;
        ensure_enc();
        int hw[2] = {H_in, W_in};
        [cur_enc setComputePipelineState:pso_patch_embed];
        [cur_enc setBuffer:img_f32 offset:0 atIndex:0];
        [cur_enc setBuffer:weights.buf offset:pe_proj_w atIndex:1];
        [cur_enc setBuffer:weights.buf offset:pe_proj_b atIndex:2];
        [cur_enc setBuffer:weights.buf offset:pe_norm_w atIndex:3];
        [cur_enc setBuffer:weights.buf offset:pe_norm_b atIndex:4];
        [cur_enc setBuffer:b_res offset:0 atIndex:5];
        [cur_enc setBytes:hw length:sizeof(hw) atIndex:6];
        [cur_enc dispatchThreadgroups:MTLSizeMake(Wh * Ww, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];

        const int depths[4] = {2, 2, 18, 2};
        const int heads[4]  = {6, 12, 24, 48};
        const int chans[4]  = {192, 384, 768, 1536};
        id<MTLBuffer> x_dst[4] = {b_x1, b_x2, b_x3, b_x4};
        const int full_hw[4] = {256, 128, 64, 32};

        for (int i = 0; i < 4; ++i) {
            int C = chans[i];
            int H_heads = heads[i];
            int Hp = ((Wh + 11) / 12) * 12;
            int Wp = ((Ww + 11) / 12) * 12;
            int nW_x = Wp / 12;
            int nW = (Hp / 12) * nW_x;
            int nw_tok = nW * 144;
            int tpg_ln = (C >= 768) ? 256 : 128;

            for (int j = 0; j < depths[i]; ++j) {
                const auto& blk = swin_blocks[i][j];
                int shift = (j % 2 == 0) ? 0 : 6;

                // (1) LayerNorm1 + ZeroPad + Roll(-shift) + WindowPartition -> b_work_b
                ensure_enc();
                BfSwinLnParams lnp{Wh, Ww, Hp, Wp, C, shift};
                [cur_enc setComputePipelineState:pso_swin_ln1];
                [cur_enc setBuffer:b_res offset:0 atIndex:0];
                [cur_enc setBuffer:weights.buf offset:blk.norm1_w atIndex:1];
                [cur_enc setBuffer:weights.buf offset:blk.norm1_b atIndex:2];
                [cur_enc setBuffer:b_work_b offset:0 atIndex:3];
                [cur_enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
                [cur_enc dispatchThreadgroups:MTLSizeMake(nw_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg_ln, 1, 1)];

                // (2) QKV GEMM -> qkv_buf (f32 in b_aspp for st0 or b_work_a for st1..3 when use_mps!)
                id<MTLBuffer> qkv_buf = (use_mps && (size_t)nw_tok * 3 * C * 4 > 104ULL * 1024 * 1024) ? b_aspp : b_work_a;
                enc_gemm(b_work_b, 0, blk.qkv_w, blk.qkv_b, true, qkv_buf, 0,
                         nw_tok, 3 * C, C, 3 * C, 0, use_mps ? EPI_STORE_F32 : EPI_STORE_T);

                // (3) SRAM-Resident Window FlashAttention-2 -> b_work_b
                ensure_enc();
                BfWinAttnParams wap{nW, nW_x, Hp, Wp, H_heads, C, shift};
                [cur_enc setComputePipelineState:pso_win_attn];
                [cur_enc setBuffer:qkv_buf offset:0 atIndex:0];
                [cur_enc setBuffer:weights.buf offset:blk.rpb atIndex:1];
                [cur_enc setBuffer:b_work_b offset:0 atIndex:2];
                [cur_enc setBuffer:weights.buf offset:blk.qkv_b atIndex:3];
                [cur_enc setBytes:&wap length:sizeof(wap) atIndex:4];
                [cur_enc dispatchThreadgroups:MTLSizeMake(nW * H_heads, 3, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];

                // (4) Attn Proj GEMM: b_work_b -> b_work_a (f32 when use_mps!)
                enc_gemm(b_work_b, 0, blk.proj_w, blk.proj_b, true, b_work_a, 0,
                         nw_tok, C, C, C, 0, use_mps ? EPI_STORE_F32 : EPI_STORE_T);

                // (5) WindowReverse + Roll(+shift) + Unpad + ResAdd (+proj_b/+fc2_b) + LN2 -> b_work_b
                ensure_enc();
                [cur_enc setComputePipelineState:pso_swin_unroll_ln2];
                [cur_enc setBuffer:b_res offset:0 atIndex:0];
                [cur_enc setBuffer:b_work_a offset:0 atIndex:1];
                [cur_enc setBuffer:weights.buf offset:blk.norm2_w atIndex:2];
                [cur_enc setBuffer:weights.buf offset:blk.norm2_b atIndex:3];
                [cur_enc setBuffer:b_work_b offset:0 atIndex:4];
                [cur_enc setBuffer:weights.buf offset:blk.proj_b atIndex:5];
                [cur_enc setBuffer:weights.buf offset:blk.fc2_b atIndex:6];
                [cur_enc setBytes:&lnp length:sizeof(lnp) atIndex:7];
                [cur_enc dispatchThreadgroups:MTLSizeMake(Wh * Ww, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg_ln, 1, 1)];

                // (6) MLP FC1 + Exact erf GELU -> mlp_buf (b_aspp when use_mps, using b_work_a as f32 scratch!)
                id<MTLBuffer> mlp_buf = use_mps ? b_aspp : b_work_a;
                enc_gemm(b_work_b, 0, blk.fc1_w, blk.fc1_b, true, mlp_buf, 0,
                         Wh * Ww, 4 * C, C, 4 * C, 0, EPI_GELU_T, b_work_a, (size_t)104 * 1024 * 1024);

                // (7) MLP FC2 + Residual Add -> b_res (f32)
                enc_gemm(mlp_buf, 0, blk.fc2_w, blk.fc2_b, true, b_res, 0,
                         Wh * Ww, C, 4 * C, C, 0, EPI_RESIDUAL_F32);

                if (active_lpc == 1) flush_cb(/*wait_prev=*/true, /*wait_cur=*/false);
            }

            ensure_enc();
            if (is_full_scale) {
                BfNormOutParams np{Wh * Ww, C, 2 * C, 0};
                [cur_enc setComputePipelineState:pso_ln_out];
                [cur_enc setBuffer:b_res offset:0 atIndex:0];
                [cur_enc setBuffer:weights.buf offset:bb_norm_w[i] atIndex:1];
                [cur_enc setBuffer:weights.buf offset:bb_norm_b[i] atIndex:2];
                [cur_enc setBuffer:x_dst[i] offset:0 atIndex:3];
                [cur_enc setBytes:&np length:sizeof(np) atIndex:4];
                [cur_enc dispatchThreadgroups:MTLSizeMake(Wh * Ww, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg_ln, 1, 1)];
            } else {
                BfNormOutParams np{Wh * Ww, C, C, 0};
                [cur_enc setComputePipelineState:pso_ln_out];
                [cur_enc setBuffer:b_res offset:0 atIndex:0];
                [cur_enc setBuffer:weights.buf offset:bb_norm_w[i] atIndex:1];
                [cur_enc setBuffer:weights.buf offset:bb_norm_b[i] atIndex:2];
                [cur_enc setBuffer:b_g_tmp offset:0 atIndex:3];
                [cur_enc setBytes:&np length:sizeof(np) atIndex:4];
                [cur_enc dispatchThreadgroups:MTLSizeMake(Wh * Ww, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg_ln, 1, 1)];
                enc_resize(false, b_g_tmp, x_dst[i], Wh, Ww, full_hw[i], full_hw[i], C, C, 0, 2 * C, C);
            }

            if (i < 3) {
                int oh = (Wh + 1) / 2, ow = (Ww + 1) / 2;
                ensure_enc();
                BfPatchMergeParams pmp{Wh, Ww, C};
                [cur_enc setComputePipelineState:pso_patch_merge];
                [cur_enc setBuffer:b_res offset:0 atIndex:0];
                [cur_enc setBuffer:weights.buf offset:ds_norm_w[i] atIndex:1];
                [cur_enc setBuffer:weights.buf offset:ds_norm_b[i] atIndex:2];
                [cur_enc setBuffer:b_work_a offset:0 atIndex:3];
                [cur_enc setBytes:&pmp length:sizeof(pmp) atIndex:4];
                [cur_enc dispatchThreadgroups:MTLSizeMake(oh * ow, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_gemm(b_work_a, 0, ds_red_w[i], 0, false, b_res, 0,
                         oh * ow, 2 * C, 4 * C, 2 * C, 0, EPI_STORE_F32);
                Wh = oh; Ww = ow;
            }
        }
    }

    void enc_basic_dec_blk(
        const BasicDecBlkOffs& blk,
        id<MTLBuffer> in_buf, id<MTLBuffer> out_buf,
        int H, int W, int out_stride, int out_col_off)
    {
        int M = H * W;
        enc_conv2d(in_buf, 0, blk.conv_in_w, blk.conv_in_b, true,
                   b_mid, 0, nil, 0, H, W, blk.c_in, 64, 3, 3, 1, 64, 0, EPI_RELU_T);

        for (int bi = 0; bi < 4; ++bi) {
            const auto& br = blk.branches[bi];
            int k = br.k;
            int K = k * k;
            if (k == 1) {
                ensure_enc();
                [cur_enc setComputePipelineState:pso_offmod_k1];
                [cur_enc setBuffer:b_mid offset:0 atIndex:0];
                [cur_enc setBuffer:weights.buf offset:br.off_mod_w atIndex:1];
                [cur_enc setBuffer:weights.buf offset:br.off_mod_b atIndex:2];
                [cur_enc setBuffer:b_off offset:0 atIndex:3];
                [cur_enc setBuffer:b_mod offset:0 atIndex:4];
                [cur_enc setBytes:&M length:sizeof(M) atIndex:5];
                [cur_enc dispatchThreads:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                enc_conv2d(b_mid, 0, br.off_mod_w, br.off_mod_b, true,
                           b_off, 0, b_mod, 0, H, W, 64, 3 * K, k, k, k / 2, 0, 0, EPI_OFF_MOD, 2 * K);
            }
            enc_dcnv2(b_mid, b_off, b_mod, br.reg_w, br.reg_b, b_aspp, H, W, k, 1280, bi * 256);
        }

        ensure_enc();
        [cur_enc setComputePipelineState:pso_gap_mean];
        [cur_enc setBuffer:b_mid offset:0 atIndex:0];
        [cur_enc setBuffer:b_gap_mean offset:0 atIndex:1];
        [cur_enc setBytes:&M length:sizeof(M) atIndex:2];
        [cur_enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [cur_enc setComputePipelineState:pso_gap_proj];
        [cur_enc setBuffer:b_gap_mean offset:0 atIndex:0];
        [cur_enc setBuffer:weights.buf offset:blk.gap_w atIndex:1];
        [cur_enc setBuffer:weights.buf offset:blk.gap_b atIndex:2];
        [cur_enc setBuffer:b_gap_vec offset:0 atIndex:3];
        [cur_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        BfGapParams gp{M, 1280, 1024};
        [cur_enc setComputePipelineState:pso_gap_bcast];
        [cur_enc setBuffer:b_gap_vec offset:0 atIndex:0];
        [cur_enc setBuffer:b_aspp offset:0 atIndex:1];
        [cur_enc setBytes:&gp length:sizeof(gp) atIndex:2];
        [cur_enc dispatchThreads:MTLSizeMake(64, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

        enc_gemm(b_aspp, 0, blk.conv1_w, blk.conv1_b, true,
                 b_mid2, 0, M, 64, 1280, 64, 0, EPI_RELU_T, b_res, (size_t)256 * 256 * 192 * 4);

        enc_conv2d(b_mid2, 0, blk.conv_out_w, blk.conv_out_b, true,
                   out_buf, 0, nil, 0, H, W, 64, blk.c_out, 3, 3, 1, out_stride, out_col_off, EPI_STORE_T);
    }

    void enc_gdt_gate(int idx, id<MTLBuffer> feat, int H, int W, int C) {
        int M = H * W;
        enc_conv2d(feat, 0, gdt_conv_w[idx], gdt_conv_b[idx], true,
                   b_mid, 0, nil, 0, H, W, C, 16, 3, 3, 1, 16, 0, EPI_RELU_T);
        ensure_enc();
        BfGateParams gp{M, C};
        [cur_enc setComputePipelineState:pso_gdt_gate];
        [cur_enc setBuffer:b_mid offset:0 atIndex:0];
        [cur_enc setBuffer:weights.buf offset:gdt_attn_w[idx] atIndex:1];
        [cur_enc setBuffer:weights.buf offset:gdt_attn_b[idx] atIndex:2];
        [cur_enc setBuffer:feat offset:0 atIndex:3];
        [cur_enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [cur_enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_ipt_blk(int idx, id<MTLBuffer> tmp_patch_buf, id<MTLBuffer> dst_buf,
                     int h, int w, int dst_stride, int dst_col_off)
    {
        const auto& ib = ipt_blks[idx];
        int hg = 1024 / h, wg = 1024 / w;
        ensure_enc();
        BfToPatchesParams tp{1024, 1024, h, w, hg, wg};
        [cur_enc setComputePipelineState:pso_to_patches];
        [cur_enc setBuffer:b_img_f32 offset:0 atIndex:0];
        [cur_enc setBuffer:tmp_patch_buf offset:0 atIndex:1];
        [cur_enc setBytes:&tp length:sizeof(tp) atIndex:2];
        int tx = std::min(ib.c_in, 64);
        int ty = std::min(w, std::max(1, 256 / tx));
        [cur_enc dispatchThreads:MTLSizeMake(ib.c_in, w, h) threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];

        enc_conv2d(tmp_patch_buf, 0, ib.conv1_w, ib.conv1_b, true,
                   b_mid, 0, nil, 0, h, w, ib.c_in, 64, 3, 3, 1, 64, 0, EPI_STORE_T);
        enc_conv2d(b_mid, 0, ib.conv_out_w, ib.conv_out_b, true,
                   dst_buf, 0, nil, 0, h, w, 64, ib.c_out, 3, 3, 1, dst_stride, dst_col_off, EPI_STORE_T);
    }

    // Returns false (with g_last_error set) when any command buffer of the forward failed.
    bool run_forward_common(int lpc, bool produce_mask_u8, double* ms_swin1, double* ms_swin2, double* ms_dec) {
        committed_cbs.clear();
        active_lpc = lpc;
        using clk = std::chrono::steady_clock;
        bool want_split_timing = (ms_swin1 != nullptr || ms_swin2 != nullptr || ms_dec != nullptr);

        auto t0 = clk::now();
        enc_swin(b_img_f32, 1024, 1024, true);
        if (want_split_timing) flush_cb(false, true);
        auto t1 = clk::now();

        enc_resize(true, b_img_f32, b_img_half, 1024, 1024, 512, 512, 3, 3, 0, 3, 0);
        enc_swin(b_img_half, 512, 512, false);
        if (want_split_timing) flush_cb(false, true);
        auto t2 = clk::now();

        enc_resize(false, b_x1, b_work_b, 256, 256, 32, 32, 384,  384,  0, 5760, 0);
        enc_resize(false, b_x2, b_work_b, 128, 128, 32, 32, 768,  768,  0, 5760, 384);
        enc_resize(false, b_x3, b_work_b,  64,  64, 32, 32, 1536, 1536, 0, 5760, 1152);
        enc_resize(false, b_x4, b_work_b,  32,  32, 32, 32, 3072, 3072, 0, 5760, 2688);

        enc_basic_dec_blk(blk_squeeze, b_work_b, b_work_a, 32, 32, 3456, 0);
        enc_ipt_blk(0, b_work_b, b_work_a, 32, 32, 3456, 3072);

        enc_basic_dec_blk(blk_dec4, b_work_a, b_work_b, 32, 32, 1536, 0);
        enc_gdt_gate(0, b_work_b, 32, 32, 1536);

        auto enc_up_plus_lat = [&](id<MTLBuffer> p_buf, id<MTLBuffer> x_buf, int lat_i,
                                   int h_in, int w_in, int h_out, int w_out, int C, int dst_stride) {
            if (use_mps) {
                // MPS NN f32: x_buf -> b_aspp (f32), then fused resize(p) + lat_f32 + lat_b -> b_work_a (half)
                enc_gemm(x_buf, 0, lat_w[lat_i], lat_b[lat_i], false, b_aspp, 0, h_out * w_out, C, C, C, 0, EPI_STORE_F32);
                ensure_enc();
                BfResizeParams rp{h_in, w_in, h_out, w_out, C, C, 0, dst_stride, 0};
                [cur_enc setComputePipelineState:pso_resize_add_f32_f16];
                [cur_enc setBuffer:p_buf offset:0 atIndex:0];
                [cur_enc setBuffer:b_aspp offset:0 atIndex:1];
                [cur_enc setBuffer:weights.buf offset:lat_b[lat_i] atIndex:2];
                [cur_enc setBuffer:b_work_a offset:0 atIndex:3];
                [cur_enc setBytes:&rp length:sizeof(rp) atIndex:4];
                int tx = std::min(C, 64);
                int ty = std::min(w_out, std::max(1, 256 / tx));
                [cur_enc dispatchThreads:MTLSizeMake(C, w_out, h_out) threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
            } else {
                enc_resize(false, p_buf, b_work_a, h_in, w_in, h_out, w_out, C, C, 0, dst_stride, 0);
                enc_gemm(x_buf, 0, lat_w[lat_i], lat_b[lat_i], true, b_work_a, 0, h_out * w_out, C, C, dst_stride, 0, EPI_ADD_T);
            }
        };

        // _p3: resize(p4,64) + lat4(x3) + ipt_blk4
        enc_up_plus_lat(b_work_b, b_x3, 0, 32, 32, 64, 64, 1536, 1920);
        enc_ipt_blk(1, b_work_b, b_work_a, 64, 64, 1920, 1536);

        enc_basic_dec_blk(blk_dec3, b_work_a, b_work_b, 64, 64, 768, 0);
        enc_gdt_gate(1, b_work_b, 64, 64, 768);

        // _p2: resize(p3,128) + lat3(x2) + ipt_blk3
        enc_up_plus_lat(b_work_b, b_x2, 1, 64, 64, 128, 128, 768, 960);
        enc_ipt_blk(2, b_work_b, b_work_a, 128, 128, 960, 768);

        enc_basic_dec_blk(blk_dec2, b_work_a, b_work_b, 128, 128, 384, 0);
        enc_gdt_gate(2, b_work_b, 128, 128, 384);

        // _p1: resize(p2,256) + lat2(x1) + ipt_blk2
        enc_up_plus_lat(b_work_b, b_x1, 2, 128, 128, 256, 256, 384, 480);
        enc_ipt_blk(3, b_work_b, b_work_a, 256, 256, 480, 384);

        enc_basic_dec_blk(blk_dec1, b_work_a, b_work_b, 256, 256, 192, 0);

        // Algebraic final head
        ensure_enc();
        int m256 = 256 * 256;
        [cur_enc setComputePipelineState:pso_final_p1];
        [cur_enc setBuffer:b_work_b offset:0 atIndex:0];
        [cur_enc setBuffer:weights.buf offset:out_w_p1 atIndex:1];
        [cur_enc setBuffer:b_p1_1ch offset:0 atIndex:2];
        [cur_enc setBytes:&m256 length:sizeof(m256) atIndex:3];
        [cur_enc dispatchThreads:MTLSizeMake(m256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Tiled SRAM ipt_blk1.conv1 (1024^2, 3->64) -> b_aspp (row-sliced in interactive mode!)
        int y_step = (active_lpc >= 2) ? 256 : 1024;
        for (int yo = 0; yo < 1024; yo += y_step) {
            int ye = std::min(1024, yo + y_step);
            ensure_enc();
            int tile_cfg[4] = {1024, 1024, yo, ye};
            [cur_enc setComputePipelineState:pso_ipt1_conv1];
            [cur_enc setBuffer:b_img_f32 offset:0 atIndex:0];
            [cur_enc setBuffer:weights.buf offset:ipt_blks[4].conv1_w atIndex:1];
            [cur_enc setBuffer:weights.buf offset:ipt_blks[4].conv1_b atIndex:2];
            [cur_enc setBuffer:b_aspp offset:0 atIndex:3];
            [cur_enc setBytes:tile_cfg length:sizeof(tile_cfg) atIndex:4];
            [cur_enc dispatchThreadgroups:MTLSizeMake(1024 / 16, (ye - yo) / 16, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (y_step < 1024) flush_cb(/*wait_prev=*/true, /*wait_cur=*/(active_lpc >= 3));
        }

        // ipt_blk1.conv_out (1024^2, 64->48) -> b_work_a
        enc_conv2d(b_aspp, 0, ipt_blks[4].conv_out_w, ipt_blks[4].conv_out_b, true,
                   b_work_a, 0, nil, 0, 1024, 1024, 64, 48, 3, 3, 1, 48, 0, EPI_STORE_T);

        // Combine -> b_io_logits
        ensure_enc();
        [cur_enc setComputePipelineState:pso_final_comb];
        [cur_enc setBuffer:b_p1_1ch offset:0 atIndex:0];
        [cur_enc setBuffer:b_work_a offset:0 atIndex:1];
        [cur_enc setBuffer:weights.buf offset:out_w_ipt1 atIndex:2];
        [cur_enc setBuffer:weights.buf offset:out_b atIndex:3];
        [cur_enc setBuffer:b_io_logits offset:0 atIndex:4];
        [cur_enc dispatchThreads:MTLSizeMake(1024, 1024, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        if (produce_mask_u8) {
            int n_pix = 1024 * 1024;
            int ntg = 256;
            [cur_enc setComputePipelineState:pso_sig_p1];
            [cur_enc setBuffer:b_io_logits offset:0 atIndex:0];
            [cur_enc setBuffer:b_probs offset:0 atIndex:1];
            [cur_enc setBuffer:b_tg_min offset:0 atIndex:2];
            [cur_enc setBuffer:b_tg_max offset:0 atIndex:3];
            [cur_enc setBytes:&n_pix length:sizeof(n_pix) atIndex:4];
            [cur_enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [cur_enc setComputePipelineState:pso_sig_p2];
            [cur_enc setBuffer:b_tg_min offset:0 atIndex:0];
            [cur_enc setBuffer:b_tg_max offset:0 atIndex:1];
            [cur_enc setBuffer:b_mm offset:0 atIndex:2];
            [cur_enc setBytes:&ntg length:sizeof(ntg) atIndex:3];
            [cur_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [cur_enc setComputePipelineState:pso_probs_u8];
            [cur_enc setBuffer:b_probs offset:0 atIndex:0];
            [cur_enc setBuffer:b_mm offset:0 atIndex:1];
            [cur_enc setBuffer:b_io_mask_u8 offset:0 atIndex:2];
            [cur_enc setBytes:&n_pix length:sizeof(n_pix) atIndex:3];
            [cur_enc dispatchThreads:MTLSizeMake(n_pix, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        flush_cb(/*wait_prev=*/false, /*wait_cur=*/true);
        auto t3 = clk::now();

        if (ms_swin1) *ms_swin1 = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (ms_swin2) *ms_swin2 = std::chrono::duration<double, std::milli>(t2 - t1).count();
        if (ms_dec)   *ms_dec   = std::chrono::duration<double, std::milli>(t3 - t2).count();
        bool ok = true;
        for (id<MTLCommandBuffer> c : committed_cbs) {
            if (tfmetal::cb_failed(c, g_last_error)) { ok = false; break; }
        }
        committed_cbs.clear();
        return ok;
    }
};

} // namespace

extern "C" {

int tf_bf_has_bf16() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 0;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
        if (@available(macOS 14.0, *)) return [dev supportsFamily:MTLGPUFamilyApple9] ? 1 : 0;
#endif
        return 0;
    }
}

const char* tf_bf_last_error() { return g_last_error.c_str(); }
const char* tf_bf_device_info(void* handle) { return handle ? ((BiRefNetEngine*)handle)->device_info_str.c_str() : ""; }

void tf_bf_destroy(void* handle);
void* tf_bf_create(const char* birefnet_msl_path, const char* tfw_path) {
    @autoreleasepool {
        g_last_error.clear();
        if (!tfw_path || tfw_path[0] == '\0') {
            g_last_error = "Invalid .tfw path";
            return nullptr;
        }
        auto* eng = new BiRefNetEngine();

        std::string idx_path = std::string(tfw_path) + ".json";
        if (!parse_tfw_json(idx_path, eng->precision, eng->offsets)) {
            g_last_error = "Failed to parse .tfw.json: " + idx_path;
            delete eng;
            return nullptr;
        }
        eng->use_bf16 = (eng->precision == "bf16");
        eng->use_mps  = false; // v8 128-bit double-buffered NN simdgroup GEMM beats MPS + 100% FP32 accum + fused epilogues!

        std::string p_bf = tfmetal::resolve_shader_path(birefnet_msl_path, "tf_birefnet.metal", "birefnet");
        std::ifstream msl_in(p_bf);
        if (!msl_in) {
            g_last_error = "Failed to read MSL file: " + p_bf;
            delete eng;
            return nullptr;
        }
        std::stringstream msl_ss;
        msl_ss << msl_in.rdbuf();
        std::string msl_src = msl_ss.str();

        char hbuf[32];
        snprintf(hbuf, sizeof(hbuf), "%016llx", (unsigned long long)fnv1a64(msl_src));
        std::string arch_path = tfmetal::archive_cache_path("birefnet_" + eng->precision + "_" + hbuf + ".metallib");

        if (!tfmetal::init_context(eng->ctx, msl_src, arch_path)) {
            g_last_error = eng->ctx.last_error;
            delete eng;
            return nullptr;
        }
        if (eng->use_bf16 && !eng->ctx.has_bf16) {
            g_last_error = "bf16 .tfw requested on non-Apple9 GPU; use fp16 .tfw on M1/M2";
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }
        eng->device_info_str = eng->ctx.device_name + " (" + eng->precision +
            (eng->use_bf16 ? "+v8_sg_bf16" : "+v8_sg_f16") +
            (eng->ctx.has_bf16 ? ", Apple9" : ", Apple7/8") +
            (eng->ctx.has_metal4 ? ", Metal4" : ", Metal3") + ")";

        if (!tfmetal::mmap_weights(eng->ctx, tfw_path, eng->weights)) {
            g_last_error = eng->ctx.last_error;
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }

        eng->pe_proj_w = eng->off("bb.patch_embed.proj.w");
        eng->pe_proj_b = eng->off("bb.patch_embed.proj.b");
        eng->pe_norm_w = eng->off("bb.patch_embed.norm.w");
        eng->pe_norm_b = eng->off("bb.patch_embed.norm.b");

        const int depths[4] = {2, 2, 18, 2};
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < depths[i]; ++j) {
                std::string p = "bb.layers." + std::to_string(i) + ".blocks." + std::to_string(j);
                auto& b = eng->swin_blocks[i][j];
                b.norm1_w = eng->off(p + ".norm1.w"); b.norm1_b = eng->off(p + ".norm1.b");
                b.qkv_w   = eng->off(p + ".qkv.w");   b.qkv_b   = eng->off(p + ".qkv.b");
                b.rpb     = eng->off(p + ".rpb");
                b.proj_w  = eng->off(p + ".proj.w");  b.proj_b  = eng->off(p + ".proj.b");
                b.norm2_w = eng->off(p + ".norm2.w"); b.norm2_b = eng->off(p + ".norm2.b");
                b.fc1_w   = eng->off(p + ".fc1.w");   b.fc1_b   = eng->off(p + ".fc1.b");
                b.fc2_w   = eng->off(p + ".fc2.w");   b.fc2_b   = eng->off(p + ".fc2.b");
            }
            eng->bb_norm_w[i] = eng->off("bb.norm" + std::to_string(i) + ".w");
            eng->bb_norm_b[i] = eng->off("bb.norm" + std::to_string(i) + ".b");
            if (i < 3) {
                std::string ds = "bb.layers." + std::to_string(i) + ".downsample";
                eng->ds_norm_w[i] = eng->off(ds + ".norm.w");
                eng->ds_norm_b[i] = eng->off(ds + ".norm.b");
                eng->ds_red_w[i]  = eng->off(ds + ".red.w");
            }
        }

        auto bind_dec = [&](BasicDecBlkOffs& dst, const std::string& name, int cin, int cout) {
            dst.c_in = cin; dst.c_out = cout;
            dst.conv_in_w = eng->off(name + ".conv_in.w");
            dst.conv_in_b = eng->off(name + ".conv_in.b");
            const char* bnames[4] = {"aspp1", "aspp_deforms.0", "aspp_deforms.1", "aspp_deforms.2"};
            const int bks[4] = {1, 1, 3, 7};
            for (int bi = 0; bi < 4; ++bi) {
                std::string bp = name + ".dec_att." + bnames[bi] + ".atrous_conv";
                dst.branches[bi].k = bks[bi];
                dst.branches[bi].off_mod_w = eng->off(bp + ".off_mod.w");
                dst.branches[bi].off_mod_b = eng->off(bp + ".off_mod.b");
                dst.branches[bi].reg_w     = eng->off(bp + ".reg.w");
                dst.branches[bi].reg_b     = eng->off(bp + ".reg.b");
            }
            dst.gap_w      = eng->off(name + ".dec_att.gap.w");
            dst.gap_b      = eng->off(name + ".dec_att.gap.b");
            dst.conv1_w    = eng->off(name + ".dec_att.conv1.w");
            dst.conv1_b    = eng->off(name + ".dec_att.conv1.b");
            dst.conv_out_w = eng->off(name + ".conv_out.w");
            dst.conv_out_b = eng->off(name + ".conv_out.b");
        };
        bind_dec(eng->blk_squeeze, "squeeze_module.0",       5760, 3072);
        bind_dec(eng->blk_dec4,    "decoder.decoder_block4", 3456, 1536);
        bind_dec(eng->blk_dec3,    "decoder.decoder_block3", 1920,  768);
        bind_dec(eng->blk_dec2,    "decoder.decoder_block2",  960,  384);
        bind_dec(eng->blk_dec1,    "decoder.decoder_block1",  480,  192);

        const int lidx[3] = {4, 3, 2};
        for (int i = 0; i < 3; ++i) {
            std::string lp = "decoder.lateral_block" + std::to_string(lidx[i]) + ".conv";
            eng->lat_w[i] = eng->off(lp + ".w"); eng->lat_b[i] = eng->off(lp + ".b");
            std::string gp = "decoder.gdt_convs_" + std::to_string(lidx[i]) + ".0";
            eng->gdt_conv_w[i] = eng->off(gp + ".w"); eng->gdt_conv_b[i] = eng->off(gp + ".b");
            std::string ap = "decoder.gdt_convs_attn_" + std::to_string(lidx[i]) + ".0";
            eng->gdt_attn_w[i] = eng->off(ap + ".w"); eng->gdt_attn_b[i] = eng->off(ap + ".b");
        }

        const int ipt_id[5]   = {5, 4, 3, 2, 1};
        const int ipt_cin[5]  = {3072, 768, 192, 48, 3};
        const int ipt_cout[5] = {384,  384, 192, 96, 48};
        for (int i = 0; i < 5; ++i) {
            std::string ip = "decoder.ipt_blk" + std::to_string(ipt_id[i]);
            eng->ipt_blks[i].c_in       = ipt_cin[i];
            eng->ipt_blks[i].c_out      = ipt_cout[i];
            eng->ipt_blks[i].conv1_w    = eng->off(ip + ".conv1.w");
            eng->ipt_blks[i].conv1_b    = eng->off(ip + ".conv1.b");
            eng->ipt_blks[i].conv_out_w = eng->off(ip + ".conv_out.w");
            eng->ipt_blks[i].conv_out_b = eng->off(ip + ".conv_out.b");
        }
        eng->out_w_p1   = eng->off("decoder.conv_out1.w_p1");
        eng->out_w_ipt1 = eng->off("decoder.conv_out1.w_ipt1");
        eng->out_b      = eng->off("decoder.conv_out1.b");

        auto mk = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLComputePipelineState> p = tfmetal::make_pipeline(eng->ctx, name);
            if (!p) g_last_error = eng->ctx.last_error;
            return p;
        };
        auto mk_b = [&](NSString* name, bool bval, int bidx) -> id<MTLComputePipelineState> {
            id<MTLComputePipelineState> p = tfmetal::make_pipeline(eng->ctx, name, nullptr, 0, &bval, 1, bidx);
            if (!p) g_last_error = eng->ctx.last_error;
            return p;
        };

        eng->pso_dcnv2           = mk(eng->tname("bf_dcnv2"));
        eng->pso_win_attn        = mk_b(eng->tname("bf_win_attn"), eng->use_mps, 12);
        eng->pso_swin_ln1        = mk(eng->tname("bf_swin_ln1"));
        eng->pso_swin_unroll_ln2 = mk_b(eng->tname("bf_swin_unroll_ln2"), eng->use_mps, 13);
        eng->pso_patch_merge     = mk(eng->tname("bf_patch_merge"));
        eng->pso_ln_out          = mk(eng->tname("bf_ln_out"));
        eng->pso_resize_f32      = mk_b(@"bf_resize_f32", false, 14);
        eng->pso_resize_t        = mk_b(eng->tname("bf_resize"), false, 14);
        eng->pso_resize_t_bias   = mk_b(eng->tname("bf_resize"), true, 14);
        eng->pso_to_patches      = mk(eng->tname("bf_to_patches"));
        eng->pso_offmod_k1       = mk(eng->tname("bf_dcn_offmod_k1"));
        eng->pso_gap_mean        = mk(eng->tname("bf_aspp_gap_mean"));
        eng->pso_gap_proj        = mk(eng->tname("bf_aspp_gap_proj"));
        eng->pso_gap_bcast       = mk(eng->tname("bf_aspp_gap_bcast"));
        eng->pso_gdt_gate        = mk(eng->tname("bf_gdt_gate"));
        eng->pso_ipt1_conv1      = mk(eng->tname("bf_ipt1_conv1"));
        eng->pso_final_p1        = mk(eng->tname("bf_final_p1_dot"));
        eng->pso_final_comb      = mk(eng->tname("bf_final_combine"));
        eng->pso_pre_u8          = mk(@"bf_preprocess_u8_to_f32");
        eng->pso_nchw_nhwc       = mk(@"bf_nchw_to_nhwc_f32");
        eng->pso_patch_embed     = mk(@"bf_patch_embed_ln");
        eng->pso_sig_p1          = mk(@"bf_sigmoid_minmax_p1");
        eng->pso_sig_p2          = mk(@"bf_sigmoid_minmax_p2");
        eng->pso_probs_u8        = mk(@"bf_probs_to_u8");
        eng->pso_bias_gelu_f32_f16  = mk(@"bf_bias_gelu_f32_to_f16");
        eng->pso_bias_relu_f32_f16  = mk(@"bf_bias_relu_f32_to_f16");
        eng->pso_resize_add_f32_f16 = mk(@"bf_resize_add_f32_to_f16");

        if (!eng->use_mps) {
            const int gemm_epis[] = {EPI_STORE_T, EPI_GELU_T, EPI_RELU_T, EPI_RESIDUAL_F32, EPI_ADD_T};
            for (int k : {0, 1}) {
                for (int e : gemm_epis) eng->get_mat_pso(k, e, true);
                eng->get_mat_pso(k, EPI_STORE_F32, false);
            }
        }
        const int conv_epis[] = {EPI_STORE_T, EPI_RELU_T, EPI_OFF_MOD};
        for (int k : {2, 3}) {
            for (int e : conv_epis) eng->get_mat_pso(k, e, true);
        }

        if (!g_last_error.empty() || !eng->pso_dcnv2 || !eng->pso_win_attn) {
            if (g_last_error.empty()) g_last_error = eng->ctx.last_error;
            tfmetal::unmap_weights(eng->weights);
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }
        tfmetal::save_archive(eng->ctx);

        id<MTLDevice> dev = eng->ctx.device;
        bool full = false;
        auto kept = [&](id<MTLBuffer> made) { full = full || !made; return made; };
        auto mkS = [&](size_t bytes) { return kept([dev newBufferWithLength:bytes options:MTLResourceStorageModeShared]); };
        auto mkP = [&](size_t bytes) { return kept([dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate]); };

        eng->b_io_nchw    = mkS((size_t)3 * 1024 * 1024 * 4);
        eng->b_io_u8      = mkS((size_t)3 * 1024 * 1024);
        eng->b_io_logits  = mkS((size_t)1024 * 1024 * 4);
        eng->b_io_mask_u8 = mkS((size_t)1024 * 1024);

        eng->b_img_f32    = mkP((size_t)3 * 1024 * 1024 * 4);
        eng->b_img_half   = mkP((size_t)3 * 512 * 512 * 4);
        eng->b_x1         = mkP((size_t)256 * 256 * 384 * 2);
        eng->b_x2         = mkP((size_t)128 * 128 * 768 * 2);
        eng->b_x3         = mkP((size_t)64 * 64 * 1536 * 2);
        eng->b_x4         = mkP((size_t)32 * 32 * 3072 * 2);
        eng->b_res        = mkP((size_t)256 * 256 * 192 * 4);
        eng->b_work_a     = mkP((size_t)104 * 1024 * 1024);
        eng->b_work_b     = mkP((size_t)64 * 1024 * 1024);
        eng->b_aspp       = mkP((size_t)168 * 1024 * 1024);
        eng->b_g_tmp      = mkP((size_t)128 * 128 * 192 * 2);
        eng->b_mid        = mkP((size_t)256 * 256 * 64 * 2);
        eng->b_mid2       = mkP((size_t)256 * 256 * 64 * 2);
        eng->b_off        = mkP((size_t)256 * 256 * 98 * 4);
        eng->b_mod        = mkP((size_t)256 * 256 * 49 * 4);
        eng->b_gap_mean   = mkP(64 * 4);
        eng->b_gap_vec    = mkP(256 * 2);
        eng->b_p1_1ch     = mkP((size_t)256 * 256 * 4);
        eng->b_probs      = mkP((size_t)1024 * 1024 * 4);
        eng->b_tg_min     = mkP(256 * 4);
        eng->b_tg_max     = mkP(256 * 4);
        eng->b_mm         = mkP(16);
        if (full) {
            g_last_error = "No memory for the buffers of BiRefNet";
            tf_bf_destroy(eng);
            return nullptr;
        }

        if (!eng->missing_key.empty()) {

            g_last_error = "Missing required tensor in .tfw.json: " + eng->missing_key;

            tf_bf_destroy(eng);

            return nullptr;

        }

        eng->prepare_m4_weights();
        return eng;
    }
}

void tf_bf_destroy(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        auto* eng = (BiRefNetEngine*)handle;
        tfmetal::unmap_weights(eng->weights);
        tfmetal::destroy_context(eng->ctx);
        delete eng;
    }
}

int tf_bf_forward_nchw(
    void* handle,
    const float* x_nchw,
    float* out_logits,
    int lpc,
    double* out_ms_swin1,
    double* out_ms_swin2,
    double* out_ms_dec)
{
    if (!handle || !x_nchw || !out_logits) return -1;
    @autoreleasepool {
        auto* eng = (BiRefNetEngine*)handle;
        memcpy([eng->b_io_nchw contents], x_nchw, (size_t)3 * 1024 * 1024 * sizeof(float));

        eng->ensure_enc();
        int hw = 1024 * 1024;
        [eng->cur_enc setComputePipelineState:eng->pso_nchw_nhwc];
        [eng->cur_enc setBuffer:eng->b_io_nchw offset:0 atIndex:0];
        [eng->cur_enc setBuffer:eng->b_img_f32 offset:0 atIndex:1];
        [eng->cur_enc setBytes:&hw length:sizeof(hw) atIndex:2];
        [eng->cur_enc dispatchThreads:MTLSizeMake(hw, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (!eng->run_forward_common(lpc, false, out_ms_swin1, out_ms_swin2, out_ms_dec)) return -1;
        memcpy(out_logits, [eng->b_io_logits contents], (size_t)1024 * 1024 * sizeof(float));
        return 0;
    }
}

int tf_bf_run_u8_to_mask_u8(
    void* handle,
    const uint8_t* rgb_1024_u8,
    uint8_t* out_mask_1024_u8,
    int lpc,
    double* out_ms_total)
{
    if (!handle || !rgb_1024_u8 || !out_mask_1024_u8) return -1;
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        auto* eng = (BiRefNetEngine*)handle;
        const size_t n_bytes = (size_t)3 * 1024 * 1024;

        uint8_t max_px = 0;
        for (size_t i = 0; i < n_bytes; ++i) {
            if (rgb_1024_u8[i] > max_px) {
                max_px = rgb_1024_u8[i];
                if (max_px == 255) break;
            }
        }
        float inv_max = (max_px > 0) ? (1.0f / (float)max_px) : (1.0f / 1e-6f);
        memcpy([eng->b_io_u8 contents], rgb_1024_u8, n_bytes);

        eng->ensure_enc();
        BfPreParams pp{1024, 1024, inv_max};
        [eng->cur_enc setComputePipelineState:eng->pso_pre_u8];
        [eng->cur_enc setBuffer:eng->b_io_u8 offset:0 atIndex:0];
        [eng->cur_enc setBuffer:eng->b_img_f32 offset:0 atIndex:1];
        [eng->cur_enc setBytes:&pp length:sizeof(pp) atIndex:2];
        [eng->cur_enc dispatchThreads:MTLSizeMake(1024 * 1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (!eng->run_forward_common(lpc, true, nullptr, nullptr, nullptr)) return -1;
        memcpy(out_mask_1024_u8, [eng->b_io_mask_u8 contents], (size_t)1024 * 1024);

        if (out_ms_total) {
            *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        return 0;
    }
}

int tf_bf_test_dcnv2(
    void* handle,
    int H, int W, int k,
    const float* x_f32,
    const float* off_f32,
    const float* mod_f32,
    const float* w_tap_f32,
    const float* bias_f32,
    float* out_f32)
{
    if (!handle) return -1;
    @autoreleasepool {
        auto* eng = (BiRefNetEngine*)handle;
        id<MTLDevice> dev = eng->ctx.device;
        int M = H * W;
        int K = k * k;

        auto f32_to_bf16 = [](float v) -> uint16_t {
            uint32_t u; memcpy(&u, &v, 4);
            u += 0x7FFF + ((u >> 16) & 1);
            return (uint16_t)(u >> 16);
        };
        auto bf16_to_f32 = [](uint16_t b) -> float {
            uint32_t u = ((uint32_t)b) << 16;
            float f; memcpy(&f, &u, 4);
            return f;
        };

        id<MTLBuffer> bx = [dev newBufferWithLength:(size_t)M * 64 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [dev newBufferWithLength:(size_t)M * 2 * K * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bm = [dev newBufferWithLength:(size_t)M * K * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [dev newBufferWithLength:(size_t)K * 256 * 64 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithLength:256 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:(size_t)M * 256 * 2 options:MTLResourceStorageModeShared];

        if (!bx || !bo || !bm || !bw || !bb || !by) { g_last_error = "No memory for the deformable convolution"; return -1; }
        memcpy([bo contents], off_f32, (size_t)M * 2 * K * 4);
        memcpy([bm contents], mod_f32, (size_t)M * K * 4);
        memcpy([bb contents], bias_f32, 256 * 4);

        if (eng->use_bf16) {
            uint16_t* px = (uint16_t*)[bx contents];
            uint16_t* pw = (uint16_t*)[bw contents];
            for (size_t i = 0; i < (size_t)M * 64; ++i) px[i] = f32_to_bf16(x_f32[i]);
            for (size_t i = 0; i < (size_t)K * 256 * 64; ++i) pw[i] = f32_to_bf16(w_tap_f32[i]);
        } else {
            __fp16* px = (__fp16*)[bx contents];
            __fp16* pw = (__fp16*)[bw contents];
            for (size_t i = 0; i < (size_t)M * 64; ++i) px[i] = (__fp16)x_f32[i];
            for (size_t i = 0; i < (size_t)K * 256 * 64; ++i) pw[i] = (__fp16)w_tap_f32[i];
        }

        id<MTLCommandBuffer> cb = [eng->ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        BfDcnParams p{H, W, k, k / 2, 256, 0, 0, M};
        [enc setComputePipelineState:eng->pso_dcnv2];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bo offset:0 atIndex:1];
        [enc setBuffer:bm offset:0 atIndex:2];
        [enc setBuffer:bw offset:0 atIndex:3];
        [enc setBuffer:bb offset:0 atIndex:4];
        [enc setBuffer:by offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(256 / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        if (tfmetal::cb_failed(cb, g_last_error)) return -1;

        if (eng->use_bf16) {
            uint16_t* py = (uint16_t*)[by contents];
            for (size_t i = 0; i < (size_t)M * 256; ++i) out_f32[i] = bf16_to_f32(py[i]);
        } else {
            __fp16* py = (__fp16*)[by contents];
            for (size_t i = 0; i < (size_t)M * 256; ++i) out_f32[i] = (float)py[i];
        }
        return 0;
    }
}

} // extern "C"
