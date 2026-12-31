// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Cohere Transcribe 2.0 Nano C-ABI Engine (ObjC++)
// Zero PyTorch / MLX / CoreML dependencies — macOS Metal + MetalPerformanceShaders + Foundation only.
//
// Architecture:
//   - GPU Mel STFT (exact CohereAsrFeatureExtractor) + direct pre-extracted features entry point
//   - GPU 8x DwStridingSubsampling (SiLU)
//   - 24-layer Macaron Conformer Encoder (D=768, H=8, Dh=96, SwiGLU FFN=2304):
//       * Metal 4 fused GEMM epilogues with an MPS fallback for FP16 weights
//       * Fused add-bias + RMSNorm (eliminates 96 residual passes!)
//       * Precomputed RoPE, SIMD QK normalization, and tiled FlashAttention
//       * Layer-scoped command-buffer commits in interactive mode
//   - 4-layer Transformer Decoder (D=1024, NH=8, NKV=4 GQA, Dh=128, SwiGLU FFN=3072, V=16384):
//       * Folded encoder_bridge cross-KV precomputation
//       * Batched quantized prompt prefill and GPU autoregressive decode
//       * Fused projections, direct KV cache updates, and GPU argmax
//   - Persistent auto-hashed MTLBinaryArchive disk cache + zero-copy 16 KB page-aligned mmap.

#import "tf_metal_core.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct GemmParams       { int M, N, K; float scale; };
struct NormParams       { int M, D; float eps; };
struct C2EncNormParams   { int rows; float eps; int add_bias, write_f32; };
struct C2MelParams      { int n_samples, n_frames, win_len, hop_len, n_mels; float preemph; };
struct C2SubConvParams  { int T_in, F_in, T_out, F_out, C; };
struct C2ActParams      { int T, D; };
struct C2EncAttnParams  { int T, H, Dh; float scale, eps; int s_stride; };
struct C2BatchedGemmParams { int M, N, K, a_stride, b_stride, c_stride; float alpha; };
struct C2CrossKVParams  { int S, layer_idx; float eps; };
struct C2GemvParams     { int N, K, add_residual, only_last_pref; };
struct C2QuantParams    { int out_dim, tokens; };
struct C2DecAttnDispatch { int layer, prefill; };
enum class QuantOp { Projection, Residual, SwiGLU, Head };
constexpr int kPrefillTile = 8;
struct C2QuantPipeline {
    id<MTLComputePipelineState> pso = nil;
    int rows_per_group, threads, cache_bytes;
};
struct C2Bf12GemvParams { int N, n_esc; };

struct C2DecState {
    int pos;
    int n_prefix;
    int max_pos;
    int enc_len;
    int cur_token;
    int eos_id;
    int n_emitted;
    int done;
    int quant_mode;
    int max_cache_len;
    int stop_after_first_logits;
    float eps;
};

struct EncLayerOffsets {
    NSUInteger n_ff1, n_att, n_conv, n_ff2;
    NSUInteger ff1_gu_w, ff1_gu_w_s, ff1_gu_b, ff1_d_w, ff1_d_w_s, ff1_d_b;
    NSUInteger att_qkv, att_qkv_s, att_qn, att_kn, att_o_w, att_o_w_s, att_o_b;
    NSUInteger conv_pw1_w, conv_pw1_w_s, conv_pw1_b, conv_dw_w, conv_dw_b, conv_pw2_w, conv_pw2_w_s, conv_pw2_b;
    NSUInteger ff2_gu_w, ff2_gu_w_s, ff2_gu_b, ff2_d_w, ff2_d_w_s, ff2_d_b;
};

struct DecMatOffsets {
    NSUInteger f16, q8, s8, q4, s4;
    NSUInteger w_for(int qm) const { return (qm == 0) ? f16 : (qm == 1 ? q8 : q4); }
    NSUInteger s_for(int qm) const { return (qm == 1) ? s8 : s4; }
};

struct DecLayerOffsets {
    NSUInteger n_in, n_x, n_ff;
    NSUInteger sqn, skn, xqn, xkn;
    NSUInteger xkv; // [2048, 768] FP16 (folded with encoder_bridge)
    DecMatOffsets sqkv, so, xq, xo, gu, d;
};

struct GemmTileKey {
    int bm, bn, epi, qkind;
    bool bias;
    bool operator==(const GemmTileKey& o) const {
        return bm == o.bm && bn == o.bn && epi == o.epi && qkind == o.qkind && bias == o.bias;
    }
};

struct GemmTileHash {
    size_t operator()(const GemmTileKey& k) const {
        return (((((size_t)k.bm * 31 + k.bn) * 17 + k.epi) * 4 + k.qkind) * 2) + (k.bias ? 1 : 0);
    }
};

constexpr int kEncLayers = 24;
constexpr int kEncD      = 768;
constexpr int kEncH      = 8;
constexpr int kEncDh     = 96;
constexpr int kEncFfn    = 2304;
constexpr int kDecLayers = 4;
constexpr int kDecD      = 1024;
constexpr int kDecNH     = 8;
constexpr int kDecNKV    = 4;
constexpr int kDecDh     = 128;
constexpr int kDecFfn    = 3072;
constexpr int kVocab     = 16384;
constexpr int kMaxBatchedAttnT = 0; // Always use compact <16 KB simdgroup_matrix FlashAttention-2 (ZERO O(T^2) DRAM!)

static uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

struct Cohere2Engine {
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    std::vector<id<MTLCommandBuffer>> sent_cbs;  // committed earlier in the current call (same queue)
    tfmetal::MappedWeights weights;
    std::unordered_map<std::string, NSUInteger> offsets;
    std::string gpu_error;  // first GPU command-buffer failure of the current call
    int enc_qkind = 0; // 0=FP16, 1=Q8
    float enc_eps = 2.44140625e-10f;
    float dec_eps = 2.44140625e-10f;
    int eos_token_id = 3;

    // Weight offsets
    NSUInteger mel_fb, hann_win, enc_inv_freq, dec_inv_freq;
    NSUInteger pre_c0_w, pre_c0_b, pre_c2_w, pre_c2_b, pre_c3_w, pre_c3_b;
    NSUInteger pre_c5_w, pre_c5_b, pre_c6_w, pre_c6_b, pre_out_w, pre_out_b;
    EncLayerOffsets enc_layers[kEncLayers];
    NSUInteger enc_final_norm;
    DecMatOffsets dec_embed;
    NSUInteger dec_final_norm;
    DecLayerOffsets dec_layers[kDecLayers];

    id<MTLBuffer> b_mel_twiddles = nil;
    id<MTLBuffer> b_mel_ranges = nil;
    id<MTLBuffer> b_conv_weights = nil;

    // Pipelines
    std::unordered_map<GemmTileKey, id<MTLComputePipelineState>, GemmTileHash> gemm_psos;
    id<MTLComputePipelineState> pso_mel_stft = nil;
    id<MTLComputePipelineState> pso_mel_norm = nil;
    id<MTLComputePipelineState> pso_sub_c0 = nil;
    id<MTLComputePipelineState> pso_sub_dw = nil;
    id<MTLComputePipelineState> pso_sub_tr = nil;
    id<MTLComputePipelineState> pso_rms_f16 = nil;
    id<MTLComputePipelineState> pso_enc_norm = nil;
    id<MTLComputePipelineState> pso_add_rms_f16 = nil;
    id<MTLComputePipelineState> pso_add_rms_both = nil;
    id<MTLComputePipelineState> pso_swiglu_b = nil;
    id<MTLComputePipelineState> pso_glu_b = nil;
    id<MTLComputePipelineState> pso_dwconv = nil;
    id<MTLComputePipelineState> pso_enc_rope_table = nil;
    id<MTLComputePipelineState> pso_enc_qkv_rope = nil;
    id<MTLComputePipelineState> pso_bgemm_nt = nil;
    id<MTLComputePipelineState> pso_softmax = nil;
    id<MTLComputePipelineState> pso_bgemm_nn96 = nil;
    id<MTLComputePipelineState> pso_flash_attn96 = nil;
    id<MTLComputePipelineState> pso_cross_kv_prep = nil;
    id<MTLComputePipelineState> pso_dec_init_embed = nil;
    id<MTLComputePipelineState> pso_dec_gemv_rms1024 = nil;
    id<MTLComputePipelineState> pso_dec_gemv_res1024 = nil;
    id<MTLComputePipelineState> pso_dec_gemv_res3072 = nil;
    id<MTLComputePipelineState> pso_dec_gemv_rms_swiglu = nil;
    id<MTLComputePipelineState> pso_dec_lm_head_max = nil;
    std::unordered_map<int, C2QuantPipeline> quant_psos;
    id<MTLComputePipelineState> pso_dec_prefill_kv = nil;
    id<MTLComputePipelineState> pso_dec_self_attn = nil;
    id<MTLComputePipelineState> pso_dec_cross_attn = nil;
    id<MTLComputePipelineState> pso_dec_argmax_embed = nil;
    id<MTLComputePipelineState> pso_pack_bf12 = nil;
    id<MTLComputePipelineState> pso_dec_gemv_rms1024_bf12 = nil;
    id<MTLComputePipelineState> pso_dec_gemv_res1024_bf12 = nil;
    id<MTLComputePipelineState> pso_dec_gemv_res3072_bf12 = nil;
    id<MTLComputePipelineState> pso_dec_gemv_rms_swiglu_bf12 = nil;
    id<MTLComputePipelineState> pso_dec_lm_head_max_bf12 = nil;

    // Lazy BF12 decoder weight pool. It holds only matrices that lose no FP16 bit, the others run in FP16.
    // TF_METAL_DISABLE_BF12=1 runs all of them in FP16.
    tfmetal::Bf12Pool bf12_pool;
    std::unordered_map<NSUInteger, size_t> bf12_index;

    // Pre-built MPSMatrix wrappers for static FP16 weight matrices
    MPSMatrix* m_ff1_gu[kEncLayers];
    MPSMatrix* m_ff1_d[kEncLayers];
    MPSMatrix* m_att_qkv[kEncLayers];
    MPSMatrix* m_att_o[kEncLayers];
    MPSMatrix* m_conv_pw1[kEncLayers];
    MPSMatrix* m_conv_pw2[kEncLayers];
    MPSMatrix* m_ff2_gu[kEncLayers];
    MPSMatrix* m_ff2_d[kEncLayers];
    MPSMatrix* m_dec_xkv[kDecLayers];

    // Dynamic Encoder & Cross-KV Private GPU Buffers
    int cap_samples = 0, cap_t_mel = 0, cap_t_enc = 0, cap_attn_s_t = 0;
    id<MTLBuffer> b_audio = nil;     // Shared
    id<MTLBuffer> b_mel_in = nil;    // Shared (for direct feature input)
    id<MTLBuffer> b_mel_raw = nil;   // Private
    id<MTLBuffer> b_mel_norm = nil;  // Private
    id<MTLBuffer> b_sub_a = nil, b_sub_b = nil; // Private
    id<MTLBuffer> b_res = nil;       // Private [T, 768] f32
    id<MTLBuffer> b_xnorm = nil;     // Private [T, 768] f16
    id<MTLBuffer> b_ff = nil;        // Private f16 scratch for subsampler output, QKV and legacy gate/up
    id<MTLBuffer> b_ff_act = nil;    // Private [T, 2304] f16
    id<MTLBuffer> b_attn_out = nil;  // Private [T, 768] f16
    id<MTLBuffer> b_conv_dw = nil;   // Private [T, 768] f16
    id<MTLBuffer> b_enc_rope = nil;   // Private [T, 48, 2] f32
    id<MTLBuffer> b_qh = nil, b_kh = nil, b_vh = nil; // Private [8, T, 96] f16
    id<MTLBuffer> b_attn_s = nil;    // Private [8, T, s_stride] f16 (up to kMaxBatchedAttnT)
    id<MTLBuffer> b_enc_f16 = nil;   // Private [T, 768] f16 (final normalized encoder output)
    id<MTLBuffer> b_enc_f32 = nil;   // Private [T, 768] f32 (for debug parity export)
    id<MTLBuffer> b_cross_k = nil;   // Private [4, 8, T, 128] f16
    id<MTLBuffer> b_cross_v = nil;   // Private [4, 8, T, 128] f16

    // Decoder GPU Buffers
    int cap_dec_len = 0;
    int cap_dec_rows = 1;
    id<MTLBuffer> b_dec_state = nil;  // Shared
    id<MTLBuffer> b_prefix_ids = nil; // Shared [512]
    id<MTLBuffer> b_out_tok = nil;    // Shared [2048]
    id<MTLBuffer> b_self_k = nil;     // Private [4, 4, cap_dec_len, 128] f16
    id<MTLBuffer> b_self_v = nil;     // Private [4, 4, cap_dec_len, 128] f16
    id<MTLBuffer> b_dec_x = nil;      // Private [cap_dec_rows, 1024] f32
    id<MTLBuffer> b_dec_qkv = nil;    // Private [cap_dec_rows, 2048] f32
    id<MTLBuffer> b_dec_attn = nil;   // Private [cap_dec_rows, 1024] f32
    id<MTLBuffer> b_dec_ff = nil;     // Private [cap_dec_rows, 3072] f32
    id<MTLBuffer> b_dec_logits = nil; // Private [16384] f32
    id<MTLBuffer> b_tg_mval = nil;    // Private [512] f32
    id<MTLBuffer> b_tg_midx = nil;    // Private [512] i32

    // Required tensor: a missing key is recorded and fails init (never silent offset 0).
    mutable std::string missing_key;
    NSUInteger off(const std::string& k) const { return (NSUInteger)tfmetal::tfw_require(offsets, k, missing_key); }
    NSUInteger off_opt(const std::string& k) const { return (NSUInteger)tfmetal::tfw_optional(offsets, k); }
    // Encoder quantization scales: required exactly when the manifest declares enc_quant.
    NSUInteger off_q(const std::string& k) const { return enc_qkind ? off(k) : off_opt(k); }

    DecMatOffsets dec_mat(const std::string& base) const {
        return DecMatOffsets {
            off_opt(base + ".f16"), off_opt(base + ".q8"), off_opt(base + ".s8"),
            off_opt(base + ".q4"), off_opt(base + ".s4")
        };
    }

    MPSMatrix* wrap_w_f16(NSUInteger offset, int rows, int cols) {
        MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)rows
                                                                       columns:(NSUInteger)cols
                                                                      rowBytes:(NSUInteger)cols * 2
                                                                      dataType:MPSDataTypeFloat16];
        return [[MPSMatrix alloc] initWithBuffer:weights.buf offset:offset descriptor:d];
    }

    static void pick_sg_tile(int M, int N, int& bm, int& bn, int& tpg) {
        if (M <= 48 && N <= 1024) { bm = 16; bn = 32; tpg = 64; }
        else if (M <= 160 && N <= 1024) { bm = 32; bn = 32; tpg = 128; }
        else if (M <= 192) { bm = 32; bn = 64; tpg = 128; }
        else { bm = 64; bn = 64; tpg = 128; }
    }

    id<MTLComputePipelineState> get_gemm_pso(int bm, int bn, int epi, bool bias, int qkind) {
        GemmTileKey key { bm, bn, epi, qkind, bias };
        auto it = gemm_psos.find(key);
        if (it != gemm_psos.end()) return it->second;
        bool paired = (epi == 2 || epi == 3);
        const char* qstr = (qkind == 0) ? "f16" : (qkind == 1 ? "q8" : "q4");
        NSString* fn = paired
            ? [NSString stringWithFormat:@"gemm_sg_glu_%s_%dx%d", qstr, bm, bn]
            : [NSString stringWithFormat:@"gemm_sg_%s_%dx%d", qstr, bm, bn];
        auto pso = tfmetal::make_pipeline(ctx, fn, &epi, 1, &bias, 1, 1);
        if (pso) gemm_psos[key] = pso;
        return pso;
    }

    void encode_gemm_f16(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> bX, NSUInteger x_off,
        NSUInteger w_off, NSUInteger bias_off, bool has_bias,
        id<MTLBuffer> bOut, NSUInteger out_off,
        int M, int N, int K, int epi, float scale = 1.0f)
    {
        int bm, bn, tpg;
        pick_sg_tile(M, N, bm, bn, tpg);
        auto pso = get_gemm_pso(bm, bn, epi, has_bias, 0);
        GemmParams gp { M, N, K, scale };
        [enc setComputePipelineState:pso];
        [enc setBuffer:bX offset:x_off atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:weights.buf offset:(has_bias ? bias_off : 0) atIndex:2];
        [enc setBuffer:bOut offset:out_off atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + bn - 1) / bn), (NSUInteger)((M + bm - 1) / bm), 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)tpg, 1, 1)];
    }

    void encode_fp16(
        id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, NSUInteger w_off,
        NSUInteger bias_off, bool has_bias, id<MTLBuffer> y,
        int M, int N, int K, tfmetal::M4Epi epi, float scale = 1.0f)
    {
        if (m4.ready && m4.encode(enc, x, 0, weights.buf, w_off, weights.buf,
                                  bias_off, has_bias, y, 0, M, N, K, epi, scale)) {
            return;
        }
        // A Metal 4 pipeline can fail to specialize for an individual shape.
        encode_gemm_f16(enc, x, 0, w_off, bias_off, has_bias, y, 0, M, N, K, epi, scale);
    }

    void encode_gemm_q8(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> bX, NSUInteger x_off,
        NSUInteger w_off, NSUInteger s_off, NSUInteger bias_off, bool has_bias,
        id<MTLBuffer> bOut, NSUInteger out_off,
        int M, int N, int K, int epi, float scale = 1.0f)
    {
        int bm, bn, tpg;
        pick_sg_tile(M, N, bm, bn, tpg);
        auto pso = get_gemm_pso(bm, bn, epi, has_bias, 1);
        GemmParams gp { M, N, K, scale };
        [enc setComputePipelineState:pso];
        [enc setBuffer:bX offset:x_off atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:weights.buf offset:s_off atIndex:2];
        [enc setBuffer:weights.buf offset:(has_bias ? bias_off : 0) atIndex:3];
        [enc setBuffer:bOut offset:out_off atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + bn - 1) / bn), (NSUInteger)((M + bm - 1) / bm), 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)tpg, 1, 1)];
    }

    bool prepare_frontend_weights() {
        auto dev = ctx.device;
        constexpr int sub_channels = 256;
        constexpr int mel_bins = 128, fft_bins = 257;
        auto valid_f32 = [&](NSUInteger offset, size_t count) {
            return offset % alignof(float) == 0 && tfmetal::tfw_range_ok(weights, offset, count * sizeof(float));
        };
        bool valid = valid_f32(mel_fb, mel_bins * fft_bins) &&
                     valid_f32(pre_c0_w, sub_channels * 9) &&
                     valid_f32(pre_c2_w, sub_channels * 9) &&
                     valid_f32(pre_c5_w, sub_channels * 9);
        for (const auto& layer : enc_layers) valid = valid && valid_f32(layer.conv_dw_w, kEncD * 9);
        if (!valid) {
            ctx.last_error = "Invalid mel or convolution weights in .tfw";
            return false;
        }
        const auto* data = static_cast<const uint8_t*>(weights.buf.contents);
        b_mel_twiddles = [dev newBufferWithLength:256 * 2 * sizeof(float) options:MTLResourceStorageModeShared];
        b_mel_ranges = [dev newBufferWithLength:mel_bins * 2 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        b_conv_weights = [dev newBufferWithLength:(3 * sub_channels + kEncLayers * kEncD) * 9 * sizeof(float)
                                      options:MTLResourceStorageModeShared];
        if (!b_mel_twiddles || !b_mel_ranges || !b_conv_weights) {
            ctx.last_error = "Could not allocate frontend weights";
            return false;
        }

        auto* twiddles = static_cast<float*>(b_mel_twiddles.contents);
        for (int k = 0; k < 256; ++k) {
            double angle = -6.2831853071795864769 * k / 512;
            twiddles[2 * k] = std::cos(angle);
            twiddles[2 * k + 1] = std::sin(angle);
        }
        auto* ranges = static_cast<uint16_t*>(b_mel_ranges.contents);
        const auto* filters = reinterpret_cast<const float*>(data + mel_fb);
        for (int m = 0; m < mel_bins; ++m) {
            const float* row = filters + m * fft_bins;
            int first = 0, last = fft_bins;
            while (first < last && row[first] == 0.0f) ++first;
            while (last > first && row[last - 1] == 0.0f) --last;
            ranges[2 * m] = first;
            ranges[2 * m + 1] = last;
        }

        auto* dst = static_cast<float*>(b_conv_weights.contents);
        auto transpose_conv = [&](NSUInteger src_offset, int channels) {
            const auto* src = reinterpret_cast<const float*>(data + src_offset);
            for (int k = 0; k < 9; ++k) {
                for (int c = 0; c < channels; ++c) dst[k * channels + c] = src[c * 9 + k];
            }
            NSUInteger offset = reinterpret_cast<uint8_t*>(dst) - static_cast<uint8_t*>(b_conv_weights.contents);
            dst += channels * 9;
            return offset;
        };
        pre_c0_w = transpose_conv(pre_c0_w, sub_channels);
        pre_c2_w = transpose_conv(pre_c2_w, sub_channels);
        pre_c5_w = transpose_conv(pre_c5_w, sub_channels);
        for (auto& layer : enc_layers) layer.conv_dw_w = transpose_conv(layer.conv_dw_w, kEncD);
        return true;
    }

    bool allocate(id<MTLBuffer> __strong& target, NSUInteger bytes,
                  MTLResourceOptions storage = MTLResourceStorageModePrivate) {
        id<MTLBuffer> next = [ctx.device newBufferWithLength:bytes options:storage];
        if (!next) {
            gpu_error = "Could not allocate Cohere Metal workspace";
            return false;
        }
        target = next;
        return true;
    }

    bool allocate_decoder_buffers() {
        return allocate(b_dec_state, sizeof(C2DecState), MTLResourceStorageModeShared) &&
               allocate(b_prefix_ids, 512 * sizeof(int), MTLResourceStorageModeShared) &&
               allocate(b_out_tok, 4096 * sizeof(int), MTLResourceStorageModeShared) &&
               allocate(b_dec_x, kDecD * sizeof(float)) &&
               allocate(b_dec_qkv, 2048 * sizeof(float)) &&
               allocate(b_dec_attn, kDecD * sizeof(float)) &&
               allocate(b_dec_ff, kDecFfn * sizeof(float)) &&
               allocate(b_dec_logits, kVocab * sizeof(float)) &&
               allocate(b_tg_mval, 512 * sizeof(float)) &&
               allocate(b_tg_midx, 512 * sizeof(int));
    }

    bool ensure_capacity(int n_samples, int t_mel, int t_enc, int need_dec_len = 0) {
        // Each group remains usable at its old capacity until all replacements succeed.
        if (n_samples > cap_samples) {
            const int samples = std::max(n_samples, cap_samples * 2);
            if (!allocate(b_audio, (NSUInteger)samples * 4, MTLResourceStorageModeShared)) return false;
            cap_samples = samples;
        }
        if (t_mel > cap_t_mel) {
            const int frames = std::max(t_mel, cap_t_mel * 2);
            int t1 = (frames - 1) / 2 + 1;
            if (!allocate(b_mel_in, (NSUInteger)frames * 128 * 4, MTLResourceStorageModeShared)) return false;
            if (!allocate(b_mel_raw, (NSUInteger)frames * 128 * 4)) return false;
            if (!allocate(b_mel_norm, (NSUInteger)frames * 128 * 4)) return false;
            if (!allocate(b_sub_a, (NSUInteger)t1 * 64 * 256 * 2)) return false;
            if (!allocate(b_sub_b, (NSUInteger)t1 * 32 * 256 * 2)) return false;
            cap_t_mel = frames;
        }
        if (t_enc > cap_t_enc) {
            const int encoded = std::max(t_enc, std::max(256, cap_t_enc * 2));
            size_t T = (size_t)encoded;
            if (!allocate(b_res, T * kEncD * 4)) return false;
            if (!allocate(b_xnorm, T * kEncD * 2)) return false;
            // Only MPS needs the full gate/up projection as a separate tensor.
            int ff_scratch_width = (enc_qkind == 0 && !m4.ready) ? 2 * kEncFfn : 4096;
            if (!allocate(b_ff, T * ff_scratch_width * 2)) return false;
            if (!allocate(b_ff_act, T * kEncFfn * 2)) return false;
            if (!allocate(b_attn_out, T * kEncD * 2)) return false;
            if (!allocate(b_conv_dw, T * kEncD * 2)) return false;
            if (!allocate(b_enc_rope, T * kEncDh * sizeof(float))) return false;
            if (!allocate(b_qh, kEncH * T * kEncDh * 2)) return false;
            if (!allocate(b_kh, kEncH * T * kEncDh * 2)) return false;
            if (!allocate(b_vh, kEncH * T * kEncDh * 2)) return false;
            if (!allocate(b_enc_f16, T * kEncD * 2)) return false;
            if (!allocate(b_enc_f32, T * kEncD * 4)) return false;
            if (!allocate(b_cross_k, (size_t)kDecLayers * kDecNH * T * kDecDh * 2)) return false;
            if (!allocate(b_cross_v, (size_t)kDecLayers * kDecNH * T * kDecDh * 2)) return false;
            cap_t_enc = encoded;
        }
        int need_s_t = (t_enc <= kMaxBatchedAttnT) ? t_enc : 0;
        if (need_s_t > cap_attn_s_t) {
            const int attention = std::min(kMaxBatchedAttnT, std::max(need_s_t, std::max(256, cap_attn_s_t * 2)));
            size_t Tm = (size_t)attention;
            size_t s_stride = (Tm + 3) & ~3ULL;
            if (!allocate(b_attn_s, (size_t)kEncH * Tm * s_stride * 2)) return false;
            cap_attn_s_t = attention;
        }
        if (need_dec_len > cap_dec_len) {
            const int tokens = std::min(4096, std::max(need_dec_len, cap_dec_len * 2));
            if (!allocate(b_self_k, (size_t)kDecLayers * kDecNKV * tokens * kDecDh * 2)) return false;
            if (!allocate(b_self_v, (size_t)kDecLayers * kDecNKV * tokens * kDecDh * 2)) return false;
            cap_dec_len = tokens;
        }
        return true;
    }

    // Core encoder execution from either raw PCM (audio != nullptr) or pre-extracted mel features (mel_in != nullptr)
    void run_encoder(
        const float* audio, int n_samples,
        const float* mel_in, int t_mel_in,
        int& out_t_mel, int& out_t_enc,
        int max_layer, int layers_per_commit,
        bool run_cross_kv, bool write_f32_out,
        double* ms_enc = nullptr)
    {
        sent_cbs.clear();  // intermediate commits of this call, checked by cb_chain_failed
        auto t0 = std::chrono::steady_clock::now();
        int t_mel = (audio != nullptr) ? (n_samples / 160) : t_mel_in;
        if (t_mel < 1) t_mel = 1;
        int t1 = (t_mel - 1) / 2 + 1;
        int t2 = (t1 - 1) / 2 + 1;
        int t3 = (t2 - 1) / 2 + 1;
        out_t_mel = t_mel;
        out_t_enc = t3;

        if (!ensure_capacity(audio ? n_samples : 0, t_mel, t3)) return;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        const bool use_m4 = enc_qkind == 0 && m4.ready;
        id<MTLComputeCommandEncoder> m4_enc = use_m4 ? [cb computeCommandEncoder] : nil;
        auto commit_encoder_chunk = [&]() {
            if (m4_enc) [m4_enc endEncoding];
            sent_cbs.push_back(cb);
            [cb commit];
            cb = [ctx.queue commandBuffer];
            if (use_m4) m4_enc = [cb computeCommandEncoder];
        };

        id<MTLBuffer> mel_src_buf = b_mel_norm;

        if (audio != nullptr) {
            memcpy(b_audio.contents, audio, (size_t)n_samples * sizeof(float));
            id<MTLComputeCommandEncoder> enc = m4_enc ?: [cb computeCommandEncoder];
            C2MelParams mp { n_samples, t_mel, 400, 160, 128, 0.97f };
            [enc setComputePipelineState:pso_mel_stft];
            [enc setBuffer:b_audio offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:hann_win atIndex:1];
            [enc setBuffer:weights.buf offset:mel_fb atIndex:2];
            [enc setBuffer:b_mel_raw offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc setBuffer:b_mel_twiddles offset:0 atIndex:5];
            [enc setBuffer:b_mel_ranges offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t_mel, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_mel_norm];
            [enc setBuffer:b_mel_raw offset:0 atIndex:0];
            [enc setBuffer:b_mel_norm offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (!use_m4) [enc endEncoding];
        } else {
            memcpy(b_mel_in.contents, mel_in, (size_t)t_mel * 128 * sizeof(float));
            mel_src_buf = b_mel_in;
        }

        // Subsampling 8x (all 7 steps in ONE compute encoder!)
        {
            id<MTLComputeCommandEncoder> enc = m4_enc ?: [cb computeCommandEncoder];
            C2SubConvParams sp0 { t_mel, 128, t1, 64, 256 };
            [enc setComputePipelineState:pso_sub_c0];
            [enc setBuffer:mel_src_buf offset:0 atIndex:0];
            [enc setBuffer:b_conv_weights offset:pre_c0_w atIndex:1];
            [enc setBuffer:weights.buf offset:pre_c0_b atIndex:2];
            [enc setBuffer:b_sub_a offset:0 atIndex:3];
            [enc setBytes:&sp0 length:sizeof(sp0) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(256 / 4, 64, (NSUInteger)t1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            C2SubConvParams sp1 { t1, 64, t2, 32, 256 };
            [enc setComputePipelineState:pso_sub_dw];
            [enc setBuffer:b_sub_a offset:0 atIndex:0];
            [enc setBuffer:b_conv_weights offset:pre_c2_w atIndex:1];
            [enc setBuffer:weights.buf offset:pre_c2_b atIndex:2];
            [enc setBuffer:b_sub_b offset:0 atIndex:3];
            [enc setBytes:&sp1 length:sizeof(sp1) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(256 / 4, 32, (NSUInteger)t2) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            // PW conv3 + SiLU (EPI_SILU = 1, bias = true)
            encode_fp16(enc, b_sub_b, pre_c3_w, pre_c3_b, true, b_sub_a,
                        t2 * 32, 256, 256, tfmetal::M4_EPI_SILU);

            C2SubConvParams sp2 { t2, 32, t3, 16, 256 };
            [enc setComputePipelineState:pso_sub_dw];
            [enc setBuffer:b_sub_a offset:0 atIndex:0];
            [enc setBuffer:b_conv_weights offset:pre_c5_w atIndex:1];
            [enc setBuffer:weights.buf offset:pre_c5_b atIndex:2];
            [enc setBuffer:b_sub_b offset:0 atIndex:3];
            [enc setBytes:&sp2 length:sizeof(sp2) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(256 / 4, 16, (NSUInteger)t3) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            // PW conv6 + SiLU (EPI_SILU = 1, bias = true)
            encode_fp16(enc, b_sub_b, pre_c6_w, pre_c6_b, true, b_sub_a,
                        t3 * 16, 256, 256, tfmetal::M4_EPI_SILU);

            [enc setComputePipelineState:pso_sub_tr];
            [enc setBuffer:b_sub_a offset:0 atIndex:0];
            [enc setBuffer:b_ff offset:0 atIndex:1];
            [enc setBytes:&sp2 length:sizeof(sp2) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(256, 16, (NSUInteger)t3) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            // pre.out [t3, 4096] @ [768, 4096]^T + bias -> b_res[t3, 768] f32 (EPI_FLOAT = 5, bias = true)
            encode_fp16(enc, b_ff, pre_out_w, pre_out_b, true, b_res,
                        t3, kEncD, 4096, tfmetal::M4_EPI_FLOAT);
            if (max_layer > 0) {
                [enc setComputePipelineState:pso_enc_rope_table];
                [enc setBuffer:weights.buf offset:enc_inv_freq atIndex:0];
                [enc setBuffer:b_enc_rope offset:0 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(kEncDh / 2, t3, 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
            }
            if (!use_m4) [enc endEncoding];
        }

        int n_run = std::min(max_layer, kEncLayers);
        if (n_run <= 0) {
            if (m4_enc) [m4_enc endEncoding];
            [cb commit];
            tfmetal::wait_until_done(cb);
            tfmetal::cb_chain_failed(cb, sent_cbs, gpu_error);
            if (ms_enc) *ms_enc = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return;
        }

        if (layers_per_commit > 0) commit_encoder_chunk();

        NormParams np { t3, kEncD, enc_eps };
        C2ActParams ap_ffn { t3, kEncFfn };
        C2ActParams ap_conv { t3, kEncD };
        int s_stride = (t3 + 3) & ~3;
        float attn_scale = 1.0f / sqrtf((float)kEncDh);
        C2EncAttnParams attp { t3, kEncH, kEncDh, attn_scale, enc_eps, s_stride };
        bool use_sg_attn = t3 <= kMaxBatchedAttnT;

        // Helper to encode the RoPE + QK-Norm + SDPA (single compute encoder!)
        auto encode_sdpa = [&](id<MTLComputeCommandEncoder> enc, const EncLayerOffsets& L) {
            [enc setComputePipelineState:pso_enc_qkv_rope];
            [enc setBuffer:b_ff offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:L.att_qn atIndex:1];
            [enc setBuffer:weights.buf offset:L.att_kn atIndex:2];
            [enc setBuffer:b_enc_rope offset:0 atIndex:3];
            [enc setBuffer:b_qh offset:0 atIndex:4];
            [enc setBuffer:b_kh offset:0 atIndex:5];
            [enc setBuffer:b_vh offset:0 atIndex:6];
            [enc setBytes:&attp length:sizeof(attp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((t3 + 3) / 4, kEncH, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            if (use_sg_attn) {
                C2BatchedGemmParams gp_s { t3, t3, kEncDh, kEncDh, kEncDh, s_stride, attn_scale };
                [enc setComputePipelineState:pso_bgemm_nt];
                [enc setBuffer:b_qh offset:0 atIndex:0];
                [enc setBuffer:b_kh offset:0 atIndex:1];
                [enc setBuffer:b_attn_s offset:0 atIndex:2];
                [enc setBytes:&gp_s length:sizeof(gp_s) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((t3 + 31) / 32), (NSUInteger)((t3 + 31) / 32), kEncH)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_softmax];
                [enc setBuffer:b_attn_s offset:0 atIndex:0];
                [enc setBytes:&attp length:sizeof(attp) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, kEncH, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                C2BatchedGemmParams gp_av { t3, kEncDh, t3, s_stride, kEncDh, kEncD, 1.0f };
                [enc setComputePipelineState:pso_bgemm_nn96];
                [enc setBuffer:b_attn_s offset:0 atIndex:0];
                [enc setBuffer:b_vh offset:0 atIndex:1];
                [enc setBuffer:b_attn_out offset:0 atIndex:2];
                [enc setBytes:&gp_av length:sizeof(gp_av) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(3, (NSUInteger)((t3 + 31) / 32), kEncH)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_flash_attn96];
                [enc setBuffer:b_qh offset:0 atIndex:0];
                [enc setBuffer:b_kh offset:0 atIndex:1];
                [enc setBuffer:b_vh offset:0 atIndex:2];
                [enc setBuffer:b_attn_out offset:0 atIndex:3];
                [enc setBytes:&attp length:sizeof(attp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((t3 + 15) / 16), kEncH, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        };

        auto dev = ctx.device;
        if (use_m4 || enc_qkind == 1) {
            id<MTLComputeCommandEncoder> enc = m4_enc ?: [cb computeCommandEncoder];
            auto norm = [&](NSUInteger gain, NSUInteger bias, bool add_bias,
                            id<MTLBuffer> dst, bool write_debug = false) {
                if (use_m4) {
                    C2EncNormParams params {t3, enc_eps, add_bias, write_debug};
                    [enc setComputePipelineState:pso_enc_norm];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:gain atIndex:1];
                    [enc setBuffer:weights.buf offset:bias atIndex:2];
                    [enc setBuffer:dst offset:0 atIndex:3];
                    [enc setBuffer:b_enc_f32 offset:0 atIndex:4];
                    [enc setBytes:&params length:sizeof(params) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((t3 + 3) / 4, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return;
                }
                if (add_bias) {
                    [enc setComputePipelineState:write_debug ? pso_add_rms_both : pso_add_rms_f16];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:bias atIndex:1];
                    [enc setBuffer:weights.buf offset:gain atIndex:2];
                    [enc setBuffer:dst offset:0 atIndex:3];
                    if (write_debug) [enc setBuffer:b_enc_f32 offset:0 atIndex:4];
                    [enc setBytes:&np length:sizeof(np) atIndex:write_debug ? 5 : 4];
                } else {
                    [enc setComputePipelineState:pso_rms_f16];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:gain atIndex:1];
                    [enc setBuffer:dst offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                }
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            auto gemm = [&](id<MTLBuffer> x, NSUInteger w, NSUInteger scales, NSUInteger bias,
                            bool has_bias, id<MTLBuffer> y, int N, int K, tfmetal::M4Epi epi,
                            float scale = 1.0f) {
                if (use_m4) {
                    encode_fp16(enc, x, w, bias, has_bias, y, t3, N, K, epi, scale);
                } else {
                    encode_gemm_q8(enc, x, 0, w, scales, bias, has_bias, y, 0, t3, N, K, epi, scale);
                }
            };
            for (int i = 0; i < n_run; ++i) {
                const auto& L = enc_layers[i];
                norm(L.n_ff1, i > 0 ? enc_layers[i - 1].ff2_d_b : 0,
                     i > 0, b_xnorm);

                // TFW stores the down-projection bias at the 0.5 residual scale.
                gemm(b_xnorm, L.ff1_gu_w, L.ff1_gu_w_s, L.ff1_gu_b, true, b_ff_act, kEncFfn, kEncD, tfmetal::M4_EPI_SWIGLU);
                gemm(b_ff_act, L.ff1_d_w, L.ff1_d_w_s, 0, false, b_res,
                     kEncD, kEncFfn, tfmetal::M4_EPI_RESIDUAL, 0.5f);

                norm(L.n_att, L.ff1_d_b, true, b_xnorm);

                gemm(b_xnorm, L.att_qkv, L.att_qkv_s, 0, false, b_ff, 3 * kEncD, kEncD, tfmetal::M4_EPI_STORE);
                encode_sdpa(enc, L);
                gemm(b_attn_out, L.att_o_w, L.att_o_w_s, 0, false, b_res, kEncD, kEncD, tfmetal::M4_EPI_RESIDUAL, 1.0f);

                norm(L.n_conv, L.att_o_b, true, b_xnorm);

                gemm(b_xnorm, L.conv_pw1_w, L.conv_pw1_w_s, L.conv_pw1_b, true, b_attn_out, kEncD, kEncD, tfmetal::M4_EPI_GLU);
                [enc setComputePipelineState:pso_dwconv];
                [enc setBuffer:b_attn_out offset:0 atIndex:0];
                [enc setBuffer:b_conv_weights offset:L.conv_dw_w atIndex:1];
                [enc setBuffer:weights.buf offset:L.conv_dw_b atIndex:2];
                [enc setBuffer:b_conv_dw offset:0 atIndex:3];
                [enc setBytes:&ap_conv length:sizeof(ap_conv) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(kEncD / 4, (NSUInteger)t3, 1) threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];
                gemm(b_conv_dw, L.conv_pw2_w, L.conv_pw2_w_s, 0, false, b_res, kEncD, kEncD, tfmetal::M4_EPI_RESIDUAL, 1.0f);

                norm(L.n_ff2, L.conv_pw2_b, true, b_xnorm);

                gemm(b_xnorm, L.ff2_gu_w, L.ff2_gu_w_s, L.ff2_gu_b, true, b_ff_act, kEncFfn, kEncD, tfmetal::M4_EPI_SWIGLU);
                gemm(b_ff_act, L.ff2_d_w, L.ff2_d_w_s, 0, false, b_res,
                     kEncD, kEncFfn, tfmetal::M4_EPI_RESIDUAL, 0.5f);

                if (layers_per_commit > 0 && ((i + 1) % layers_per_commit == 0) && (i + 1 < n_run)) {
                    if (!use_m4) [enc endEncoding];
                    commit_encoder_chunk();
                    enc = m4_enc ?: [cb computeCommandEncoder];
                }
            }
            norm(enc_final_norm, enc_layers[n_run - 1].ff2_d_b, true, b_enc_f16, write_f32_out);
            if (!use_m4) [enc endEncoding];
        } else {
            // === FP16 MPSMatrixMultiplication + 1-ENCODER SDPA FAST PATH ===
            MPSMatrix* mXnorm  = [[MPSMatrix alloc] initWithBuffer:b_xnorm    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:kEncD        rowBytes:kEncD*2        dataType:MPSDataTypeFloat16]];
            MPSMatrix* mFFGU   = [[MPSMatrix alloc] initWithBuffer:b_ff       descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:2*kEncFfn    rowBytes:2*kEncFfn*2    dataType:MPSDataTypeFloat16]];
            MPSMatrix* mFFAct  = [[MPSMatrix alloc] initWithBuffer:b_ff_act   descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:kEncFfn      rowBytes:kEncFfn*2      dataType:MPSDataTypeFloat16]];
            MPSMatrix* mQKV    = [[MPSMatrix alloc] initWithBuffer:b_ff       descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:3*kEncD      rowBytes:3*kEncD*2      dataType:MPSDataTypeFloat16]];
            MPSMatrix* mPW1    = [[MPSMatrix alloc] initWithBuffer:b_ff       descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:2*kEncD      rowBytes:2*kEncD*2      dataType:MPSDataTypeFloat16]];
            MPSMatrix* mAttnO  = [[MPSMatrix alloc] initWithBuffer:b_attn_out descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:kEncD        rowBytes:kEncD*2        dataType:MPSDataTypeFloat16]];
            MPSMatrix* mConvDW = [[MPSMatrix alloc] initWithBuffer:b_conv_dw  descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:kEncD        rowBytes:kEncD*2        dataType:MPSDataTypeFloat16]];
            MPSMatrix* mRes    = [[MPSMatrix alloc] initWithBuffer:b_res      descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:kEncD        rowBytes:kEncD*4        dataType:MPSDataTypeFloat32]];

            MPSMatrixMultiplication* mmFFGU = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:2*kEncFfn interiorColumns:kEncD   alpha:1.0 beta:0.0];
            MPSMatrixMultiplication* mmFFD  = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:kEncD     interiorColumns:kEncFfn alpha:0.5 beta:1.0];
            MPSMatrixMultiplication* mmQKV  = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:3*kEncD   interiorColumns:kEncD   alpha:1.0 beta:0.0];
            MPSMatrixMultiplication* mmPW1  = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:2*kEncD   interiorColumns:kEncD   alpha:1.0 beta:0.0];
            MPSMatrixMultiplication* mmRes1 = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:kEncD     interiorColumns:kEncD   alpha:1.0 beta:1.0];

            for (int i = 0; i < n_run; ++i) {
                const auto& L = enc_layers[i];

                // --- FFN 1 ---
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    if (i == 0) {
                        [enc setComputePipelineState:pso_rms_f16];
                        [enc setBuffer:b_res offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:L.n_ff1 atIndex:1];
                        [enc setBuffer:b_xnorm offset:0 atIndex:2];
                        [enc setBytes:&np length:sizeof(np) atIndex:3];
                    } else {
                        const auto& Lp = enc_layers[i - 1];
                        [enc setComputePipelineState:pso_add_rms_f16];
                        [enc setBuffer:b_res offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:Lp.ff2_d_b atIndex:1];
                        [enc setBuffer:weights.buf offset:L.n_ff1 atIndex:2];
                        [enc setBuffer:b_xnorm offset:0 atIndex:3];
                        [enc setBytes:&np length:sizeof(np) atIndex:4];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                [mmFFGU encodeToCommandBuffer:cb leftMatrix:mXnorm rightMatrix:m_ff1_gu[i] resultMatrix:mFFGU];
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_swiglu_b];
                    [enc setBuffer:b_ff offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.ff1_gu_b atIndex:1];
                    [enc setBuffer:b_ff_act offset:0 atIndex:2];
                    [enc setBytes:&ap_ffn length:sizeof(ap_ffn) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(kEncFfn / 4, (NSUInteger)t3, 1) threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];
                    [enc endEncoding];
                }
                [mmFFD encodeToCommandBuffer:cb leftMatrix:mFFAct rightMatrix:m_ff1_d[i] resultMatrix:mRes];

                // --- Self-Attention ---
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_add_rms_f16];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.ff1_d_b atIndex:1];
                    [enc setBuffer:weights.buf offset:L.n_att atIndex:2];
                    [enc setBuffer:b_xnorm offset:0 atIndex:3];
                    [enc setBytes:&np length:sizeof(np) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                [mmQKV encodeToCommandBuffer:cb leftMatrix:mXnorm rightMatrix:m_att_qkv[i] resultMatrix:mQKV];
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_sdpa(enc, L);
                    [enc endEncoding];
                }
                [mmRes1 encodeToCommandBuffer:cb leftMatrix:mAttnO rightMatrix:m_att_o[i] resultMatrix:mRes];

                // --- Convolution Module ---
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_add_rms_f16];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.att_o_b atIndex:1];
                    [enc setBuffer:weights.buf offset:L.n_conv atIndex:2];
                    [enc setBuffer:b_xnorm offset:0 atIndex:3];
                    [enc setBytes:&np length:sizeof(np) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                [mmPW1 encodeToCommandBuffer:cb leftMatrix:mXnorm rightMatrix:m_conv_pw1[i] resultMatrix:mPW1];
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_glu_b];
                    [enc setBuffer:b_ff offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.conv_pw1_b atIndex:1];
                    [enc setBuffer:b_attn_out offset:0 atIndex:2];
                    [enc setBytes:&ap_conv length:sizeof(ap_conv) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(kEncD / 4, (NSUInteger)t3, 1) threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];

                    [enc setComputePipelineState:pso_dwconv];
                    [enc setBuffer:b_attn_out offset:0 atIndex:0];
                    [enc setBuffer:b_conv_weights offset:L.conv_dw_w atIndex:1];
                    [enc setBuffer:weights.buf offset:L.conv_dw_b atIndex:2];
                    [enc setBuffer:b_conv_dw offset:0 atIndex:3];
                    [enc setBytes:&ap_conv length:sizeof(ap_conv) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(kEncD / 4, (NSUInteger)t3, 1) threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];
                    [enc endEncoding];
                }
                [mmRes1 encodeToCommandBuffer:cb leftMatrix:mConvDW rightMatrix:m_conv_pw2[i] resultMatrix:mRes];

                // --- FFN 2 ---
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_add_rms_f16];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.conv_pw2_b atIndex:1];
                    [enc setBuffer:weights.buf offset:L.n_ff2 atIndex:2];
                    [enc setBuffer:b_xnorm offset:0 atIndex:3];
                    [enc setBytes:&np length:sizeof(np) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                [mmFFGU encodeToCommandBuffer:cb leftMatrix:mXnorm rightMatrix:m_ff2_gu[i] resultMatrix:mFFGU];
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_swiglu_b];
                    [enc setBuffer:b_ff offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.ff2_gu_b atIndex:1];
                    [enc setBuffer:b_ff_act offset:0 atIndex:2];
                    [enc setBytes:&ap_ffn length:sizeof(ap_ffn) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(kEncFfn / 4, (NSUInteger)t3, 1) threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];
                    [enc endEncoding];
                }
                [mmFFD encodeToCommandBuffer:cb leftMatrix:mFFAct rightMatrix:m_ff2_d[i] resultMatrix:mRes];

                if (layers_per_commit > 0 && ((i + 1) % layers_per_commit == 0) && (i + 1 < n_run)) {
                    sent_cbs.push_back(cb); [cb commit];
                    cb = [ctx.queue commandBuffer];
                }
            }

            // Final bias + encoder final RMSNorm
            {
                const auto& Llast = enc_layers[n_run - 1];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (write_f32_out) {
                    [enc setComputePipelineState:pso_add_rms_both];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:Llast.ff2_d_b atIndex:1];
                    [enc setBuffer:weights.buf offset:enc_final_norm atIndex:2];
                    [enc setBuffer:b_enc_f16 offset:0 atIndex:3];
                    [enc setBuffer:b_enc_f32 offset:0 atIndex:4];
                    [enc setBytes:&np length:sizeof(np) atIndex:5];
                } else {
                    [enc setComputePipelineState:pso_add_rms_f16];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:Llast.ff2_d_b atIndex:1];
                    [enc setBuffer:weights.buf offset:enc_final_norm atIndex:2];
                    [enc setBuffer:b_enc_f16 offset:0 atIndex:3];
                    [enc setBytes:&np length:sizeof(np) atIndex:4];
                }
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
        }

        if (run_cross_kv && n_run == kEncLayers) {
            if (layers_per_commit > 0) commit_encoder_chunk();

            MPSMatrix* mEncOut = nil;
            MPSMatrix* mXKV = nil;
            MPSMatrixMultiplication* mmXKV = nil;
            if (!use_m4) {
                mEncOut = [[MPSMatrix alloc] initWithBuffer:b_enc_f16
                    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3
                        columns:kEncD rowBytes:kEncD*2 dataType:MPSDataTypeFloat16]];
                mXKV = [[MPSMatrix alloc] initWithBuffer:b_ff
                    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3
                        columns:2048 rowBytes:2048*2 dataType:MPSDataTypeFloat16]];
                mmXKV = [[MPSMatrixMultiplication alloc] initWithDevice:dev
                    transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3
                    resultColumns:2048 interiorColumns:kEncD alpha:1.0 beta:0.0];
            }
            for (int l = 0; l < kDecLayers; ++l) {
                if (mmXKV) {
                    [mmXKV encodeToCommandBuffer:cb leftMatrix:mEncOut rightMatrix:m_dec_xkv[l] resultMatrix:mXKV];
                }
                id<MTLComputeCommandEncoder> enc = m4_enc ?: [cb computeCommandEncoder];
                if (use_m4) {
                    encode_fp16(enc, b_enc_f16, dec_layers[l].xkv, 0, false, b_ff,
                                t3, 2048, kEncD, tfmetal::M4_EPI_STORE);
                }
                C2CrossKVParams cp { t3, l, dec_eps };
                [enc setComputePipelineState:pso_cross_kv_prep];
                [enc setBuffer:b_ff offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:dec_layers[l].xkn atIndex:1];
                [enc setBuffer:b_cross_k offset:0 atIndex:2];
                [enc setBuffer:b_cross_v offset:0 atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, kDecNH, 1)
                    threadsPerThreadgroup:MTLSizeMake(kDecDh, 1, 1)];
                if (!use_m4) [enc endEncoding];
            }
        }

        if (m4_enc) [m4_enc endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        tfmetal::cb_chain_failed(cb, sent_cbs, gpu_error);
        if (ms_enc) {
            *ms_enc = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    }

    void ensure_bf12_packed() {
        if (bf12_pool.ready) return;
        std::vector<tfmetal::Bf12Spec> specs;
        specs.reserve((size_t)kDecLayers * 6 + 1);
        auto add = [&](NSUInteger src_off, int N, int K) {
            if (src_off == 0 || bf12_index.count(src_off)) return;
            bf12_index[src_off] = specs.size();
            specs.push_back({ src_off, N, K });
        };
        add(dec_embed.f16, kVocab, kDecD);
        for (int l = 0; l < kDecLayers; ++l) {
            const auto& DL = dec_layers[l];
            add(DL.sqkv.f16, 2048,        kDecD);
            add(DL.so.f16,   kDecD,       kDecD);
            add(DL.xq.f16,   kDecD,       kDecD);
            add(DL.xo.f16,   kDecD,       kDecD);
            add(DL.gu.f16,   2 * kDecFfn, kDecD);
            add(DL.d.f16,    kDecD,       kDecFfn);
        }
        if (!tfmetal::pack_bf12_pool(ctx, pso_pack_bf12, weights.buf, specs, tfmetal::Bf12Policy::Exact, bf12_pool)) {
            bf12_index.clear();
            bf12_pool.ready = true;
        }
    }

    const tfmetal::Bf12Matrix* lookup_bf12(NSUInteger f16_off) const {
        auto it = bf12_index.find(f16_off);
        if (it != bf12_index.end() && it->second < bf12_pool.mats.size() && bf12_pool.mats[it->second].valid) {
            return &bf12_pool.mats[it->second];
        }
        return nullptr;
    }

    C2QuantPipeline quant_pipeline(int quant, QuantOp op, int K, int N, bool prefill) {
        const int threads = op == QuantOp::Head ? 256 : 128;
        const int lanes = K == kDecFfn ? 32 : (N == 2048 || (quant == 1 && N == kDecD) ? 16 : 8);
        const int key = (quant << 11) | (int(op) << 9) | ((K == kDecFfn) << 8) |
                        (lanes << 1) | int(prefill);
        auto it = quant_psos.find(key);
        if (it != quant_psos.end()) return it->second;

        const int tile = prefill ? kPrefillTile : 1;
        const int slice = prefill ? (quant == 2 ? 1024 : 512) : K;
        int constants[] = {quant, K, int(op), lanes, tile};
        auto pso = tfmetal::make_pipeline(ctx, @"c2_dec_quant_project", constants, 5, nullptr, 0, 0, 2);
        C2QuantPipeline result {pso, threads / lanes, threads, tile * slice * (quant == 2 ? 2 : 4)};
        quant_psos.emplace(key, result);
        return result;
    }

    bool prepare_quant_decoder(int quant, int rows) {
        if (rows > cap_dec_rows) {
            auto dev = ctx.device;
            auto alloc = [&](int width) {
                return [dev newBufferWithLength:(NSUInteger)rows * width * sizeof(float)
                                        options:MTLResourceStorageModePrivate];
            };
            auto x = alloc(kDecD), qkv = alloc(2048), attn = alloc(kDecD), ff = alloc(kDecFfn);
            if (!x || !qkv || !attn || !ff) return false;
            b_dec_x = x;
            b_dec_qkv = qkv;
            b_dec_attn = attn;
            b_dec_ff = ff;
            cap_dec_rows = rows;
        }
        for (bool prefill : {false, true}) {
            if (!prefill && quant == 1) continue;
            if (!quant_pipeline(quant, QuantOp::Projection, kDecD, 2048, prefill).pso ||
                !quant_pipeline(quant, QuantOp::Projection, kDecD, kDecD, prefill).pso ||
                !quant_pipeline(quant, QuantOp::Residual, kDecD, kDecD, prefill).pso ||
                !quant_pipeline(quant, QuantOp::SwiGLU, kDecD, kDecFfn, prefill).pso ||
                !quant_pipeline(quant, QuantOp::Residual, kDecFfn, kDecD, prefill).pso) return false;
        }
        return quant == 1 || quant_pipeline(quant, QuantOp::Head, kDecD, kVocab, false).pso != nil;
    }

    void encode_quant_proj(id<MTLComputeCommandEncoder> enc, int quant, QuantOp op,
                           id<MTLBuffer> x, NSUInteger x_offset, NSUInteger gain, DecMatOffsets mat,
                           id<MTLBuffer> y, int K, int N, int rows)
    {
        const bool prefill = rows > 1;
        auto spec = quant_pipeline(quant, op, K, N, prefill);
        C2QuantParams params {N, rows};
        [enc setComputePipelineState:spec.pso];
        [enc setBuffer:b_dec_state offset:0 atIndex:0];
        [enc setBuffer:x offset:x_offset atIndex:1];
        [enc setBuffer:weights.buf offset:gain atIndex:2];
        [enc setBuffer:weights.buf offset:mat.w_for(quant) atIndex:3];
        [enc setBuffer:weights.buf offset:mat.s_for(quant) atIndex:4];
        [enc setBuffer:y offset:0 atIndex:5];
        [enc setBuffer:b_tg_midx offset:0 atIndex:6];
        [enc setBytes:&params length:sizeof(params) atIndex:7];
        [enc setThreadgroupMemoryLength:(NSUInteger)spec.cache_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(N / spec.rows_per_group, (rows + kPrefillTile - 1) / kPrefillTile, 1)
            threadsPerThreadgroup:MTLSizeMake(spec.threads, 1, 1)];
    }

    void encode_self_attention(id<MTLComputeCommandEncoder> enc, int layer, int rows) {
        const auto& dl = dec_layers[layer];
        if (rows > 1) {
            [enc setComputePipelineState:pso_dec_prefill_kv];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_qkv offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:dl.skn atIndex:2];
            [enc setBuffer:weights.buf offset:dec_inv_freq atIndex:3];
            [enc setBuffer:b_self_k offset:0 atIndex:4];
            [enc setBuffer:b_self_v offset:0 atIndex:5];
            [enc setBytes:&layer length:sizeof(layer) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(kDecNKV, rows, 1)
                threadsPerThreadgroup:MTLSizeMake(kDecDh, 1, 1)];
        }
        C2DecAttnDispatch dispatch {layer, rows > 1};
        [enc setComputePipelineState:pso_dec_self_attn];
        [enc setBuffer:b_dec_state offset:0 atIndex:0];
        [enc setBuffer:b_dec_qkv offset:0 atIndex:1];
        [enc setBuffer:weights.buf offset:dl.sqn atIndex:2];
        [enc setBuffer:weights.buf offset:dl.skn atIndex:3];
        [enc setBuffer:weights.buf offset:dec_inv_freq atIndex:4];
        [enc setBuffer:b_self_k offset:0 atIndex:5];
        [enc setBuffer:b_self_v offset:0 atIndex:6];
        [enc setBuffer:b_dec_attn offset:0 atIndex:7];
        [enc setBytes:&dispatch length:sizeof(dispatch) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(kDecNH, rows, 1) threadsPerThreadgroup:MTLSizeMake(kDecDh, 1, 1)];
    }

    void encode_cross_attention(id<MTLComputeCommandEncoder> enc, int layer, int rows) {
        [enc setComputePipelineState:pso_dec_cross_attn];
        [enc setBuffer:b_dec_state offset:0 atIndex:0];
        [enc setBuffer:b_dec_qkv offset:0 atIndex:1];
        [enc setBuffer:weights.buf offset:dec_layers[layer].xqn atIndex:2];
        [enc setBuffer:b_cross_k offset:0 atIndex:3];
        [enc setBuffer:b_cross_v offset:0 atIndex:4];
        [enc setBuffer:b_dec_attn offset:0 atIndex:5];
        [enc setBytes:&layer length:sizeof(layer) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(kDecNH, rows, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    }

    void encode_quant_layer(id<MTLComputeCommandEncoder> enc, int quant, int l, int rows) {
        const auto& dl = dec_layers[l];
        using Op = QuantOp;
        encode_quant_proj(enc, quant, Op::Projection, b_dec_x, 0, dl.n_in, dl.sqkv,
                          b_dec_qkv, kDecD, 2048, rows);
        encode_self_attention(enc, l, rows);
        encode_quant_proj(enc, quant, Op::Residual, b_dec_attn, 0, 0, dl.so,
                          b_dec_x, kDecD, kDecD, rows);
        encode_quant_proj(enc, quant, Op::Projection, b_dec_x, 0, dl.n_x, dl.xq,
                          b_dec_qkv, kDecD, kDecD, rows);
        encode_cross_attention(enc, l, rows);
        encode_quant_proj(enc, quant, Op::Residual, b_dec_attn, 0, 0, dl.xo,
                          b_dec_x, kDecD, kDecD, rows);
        encode_quant_proj(enc, quant, Op::SwiGLU, b_dec_x, 0, dl.n_ff, dl.gu,
                          b_dec_ff, kDecD, kDecFfn, rows);
        encode_quant_proj(enc, quant, Op::Residual, b_dec_ff, 0, 0, dl.d,
                          b_dec_x, kDecFfn, kDecD, rows);
    }

    void encode_legacy_layer(id<MTLComputeCommandEncoder> enc, int quant_mode, int l) {
        const C2GemvParams gp_sqkv {2048, 1024, 0, 0};
        const C2GemvParams gp_xq {1024, 1024, 0, 0};
        const auto& DL = dec_layers[l];

        // Fused RMSNorm + Self-Attn QKV [2048, 1024] (256 TGs x 128t)
        if (const auto* bm = (quant_mode == 0) ? lookup_bf12(DL.sqkv.f16) : nullptr) {
            C2Bf12GemvParams bp { 2048, bm->n_esc };
            [enc setComputePipelineState:pso_dec_gemv_rms1024_bf12];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_x offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:DL.n_in atIndex:2];
            [enc setBuffer:bf12_pool.b_hi8 offset:bm->hi8_off atIndex:3];
            [enc setBuffer:bf12_pool.b_lo4 offset:bm->lo4_off atIndex:4];
            [enc setBuffer:bf12_pool.b_esc_ptr offset:bm->esc_ptr_off atIndex:5];
            [enc setBuffer:bf12_pool.b_esc_col offset:bm->esc_col_off atIndex:6];
            [enc setBuffer:bf12_pool.b_esc_val offset:bm->esc_val_off atIndex:7];
            [enc setBuffer:b_dec_qkv offset:0 atIndex:8];
            [enc setBytes:&bp length:sizeof(bp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(2048 / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_dec_gemv_rms1024];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_x offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:DL.n_in atIndex:2];
            [enc setBuffer:weights.buf offset:DL.sqkv.w_for(quant_mode) atIndex:3];
            [enc setBuffer:weights.buf offset:DL.sqkv.s_for(quant_mode) atIndex:4];
            [enc setBuffer:b_dec_qkv offset:0 atIndex:5];
            [enc setBytes:&gp_sqkv length:sizeof(gp_sqkv) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(2048 / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        encode_self_attention(enc, l, 1);

        // Self-Attn O-proj + residual -> dec_x (128 TGs x 128t, 0 SRAM)
        if (const auto* bm = (quant_mode == 0) ? lookup_bf12(DL.so.f16) : nullptr) {
            C2Bf12GemvParams bp { 1024, bm->n_esc };
            [enc setComputePipelineState:pso_dec_gemv_res1024_bf12];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_attn offset:0 atIndex:1];
            [enc setBuffer:bf12_pool.b_hi8 offset:bm->hi8_off atIndex:2];
            [enc setBuffer:bf12_pool.b_lo4 offset:bm->lo4_off atIndex:3];
            [enc setBuffer:bf12_pool.b_esc_ptr offset:bm->esc_ptr_off atIndex:4];
            [enc setBuffer:bf12_pool.b_esc_col offset:bm->esc_col_off atIndex:5];
            [enc setBuffer:bf12_pool.b_esc_val offset:bm->esc_val_off atIndex:6];
            [enc setBuffer:b_dec_x offset:0 atIndex:7];
            [enc setBytes:&bp length:sizeof(bp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1024 / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_dec_gemv_res1024];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_attn offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:DL.so.w_for(quant_mode) atIndex:2];
            [enc setBuffer:weights.buf offset:DL.so.s_for(quant_mode) atIndex:3];
            [enc setBuffer:b_dec_x offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1024 / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // Fused RMSNorm + Cross-Attn Q-proj [1024, 1024] (128 TGs x 128t)
        if (const auto* bm = (quant_mode == 0) ? lookup_bf12(DL.xq.f16) : nullptr) {
            C2Bf12GemvParams bp { 1024, bm->n_esc };
            [enc setComputePipelineState:pso_dec_gemv_rms1024_bf12];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_x offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:DL.n_x atIndex:2];
            [enc setBuffer:bf12_pool.b_hi8 offset:bm->hi8_off atIndex:3];
            [enc setBuffer:bf12_pool.b_lo4 offset:bm->lo4_off atIndex:4];
            [enc setBuffer:bf12_pool.b_esc_ptr offset:bm->esc_ptr_off atIndex:5];
            [enc setBuffer:bf12_pool.b_esc_col offset:bm->esc_col_off atIndex:6];
            [enc setBuffer:bf12_pool.b_esc_val offset:bm->esc_val_off atIndex:7];
            [enc setBuffer:b_dec_qkv offset:0 atIndex:8];
            [enc setBytes:&bp length:sizeof(bp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(1024 / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_dec_gemv_rms1024];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_x offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:DL.n_x atIndex:2];
            [enc setBuffer:weights.buf offset:DL.xq.w_for(quant_mode) atIndex:3];
            [enc setBuffer:weights.buf offset:DL.xq.s_for(quant_mode) atIndex:4];
            [enc setBuffer:b_dec_qkv offset:0 atIndex:5];
            [enc setBytes:&gp_xq length:sizeof(gp_xq) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1024 / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        encode_cross_attention(enc, l, 1);

        // Cross-Attn O-proj + residual -> dec_x (128 TGs x 128t, 0 SRAM)
        if (const auto* bm = (quant_mode == 0) ? lookup_bf12(DL.xo.f16) : nullptr) {
            C2Bf12GemvParams bp { 1024, bm->n_esc };
            [enc setComputePipelineState:pso_dec_gemv_res1024_bf12];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_attn offset:0 atIndex:1];
            [enc setBuffer:bf12_pool.b_hi8 offset:bm->hi8_off atIndex:2];
            [enc setBuffer:bf12_pool.b_lo4 offset:bm->lo4_off atIndex:3];
            [enc setBuffer:bf12_pool.b_esc_ptr offset:bm->esc_ptr_off atIndex:4];
            [enc setBuffer:bf12_pool.b_esc_col offset:bm->esc_col_off atIndex:5];
            [enc setBuffer:bf12_pool.b_esc_val offset:bm->esc_val_off atIndex:6];
            [enc setBuffer:b_dec_x offset:0 atIndex:7];
            [enc setBytes:&bp length:sizeof(bp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1024 / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_dec_gemv_res1024];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_attn offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:DL.xo.w_for(quant_mode) atIndex:2];
            [enc setBuffer:weights.buf offset:DL.xo.s_for(quant_mode) atIndex:3];
            [enc setBuffer:b_dec_x offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1024 / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // Fused RMSNorm + FFN Gate+Up + SwiGLU [3072, 1024] (384 TGs x 128t)
        if (const auto* bm = (quant_mode == 0) ? lookup_bf12(DL.gu.f16) : nullptr) {
            C2Bf12GemvParams bp { 3072, bm->n_esc };
            [enc setComputePipelineState:pso_dec_gemv_rms_swiglu_bf12];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_x offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:DL.n_ff atIndex:2];
            [enc setBuffer:bf12_pool.b_hi8 offset:bm->hi8_off atIndex:3];
            [enc setBuffer:bf12_pool.b_lo4 offset:bm->lo4_off atIndex:4];
            [enc setBuffer:bf12_pool.b_esc_ptr offset:bm->esc_ptr_off atIndex:5];
            [enc setBuffer:bf12_pool.b_esc_col offset:bm->esc_col_off atIndex:6];
            [enc setBuffer:bf12_pool.b_esc_val offset:bm->esc_val_off atIndex:7];
            [enc setBuffer:b_dec_ff offset:0 atIndex:8];
            [enc setBytes:&bp length:sizeof(bp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(3072 / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_dec_gemv_rms_swiglu];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_x offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:DL.n_ff atIndex:2];
            [enc setBuffer:weights.buf offset:DL.gu.w_for(quant_mode) atIndex:3];
            [enc setBuffer:weights.buf offset:DL.gu.s_for(quant_mode) atIndex:4];
            [enc setBuffer:b_dec_ff offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(3072 / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // FFN Down-proj [1024, 3072] + residual -> dec_x (128 TGs x 128t, 0 SRAM L2-direct!)
        if (const auto* bm = (quant_mode == 0) ? lookup_bf12(DL.d.f16) : nullptr) {
            C2Bf12GemvParams bp { 1024, bm->n_esc };
            [enc setComputePipelineState:pso_dec_gemv_res3072_bf12];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_ff offset:0 atIndex:1];
            [enc setBuffer:bf12_pool.b_hi8 offset:bm->hi8_off atIndex:2];
            [enc setBuffer:bf12_pool.b_lo4 offset:bm->lo4_off atIndex:3];
            [enc setBuffer:bf12_pool.b_esc_ptr offset:bm->esc_ptr_off atIndex:4];
            [enc setBuffer:bf12_pool.b_esc_col offset:bm->esc_col_off atIndex:5];
            [enc setBuffer:bf12_pool.b_esc_val offset:bm->esc_val_off atIndex:6];
            [enc setBuffer:b_dec_x offset:0 atIndex:7];
            [enc setBytes:&bp length:sizeof(bp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1024 / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_dec_gemv_res3072];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_ff offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:DL.d.w_for(quant_mode) atIndex:2];
            [enc setBuffer:weights.buf offset:DL.d.s_for(quant_mode) atIndex:3];
            [enc setBuffer:b_dec_x offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1024 / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_legacy_head(id<MTLComputeCommandEncoder> enc, int quant_mode, NSUInteger x_offset = 0) {
        // Fused Final RMSNorm + Tied LM Head [16384, 1024] + Per-TG Max (512 TGs x 256t)
        if (const auto* bm = (quant_mode == 0) ? lookup_bf12(dec_embed.f16) : nullptr) {
            C2Bf12GemvParams bp { kVocab, bm->n_esc };
            [enc setComputePipelineState:pso_dec_lm_head_max_bf12];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_x offset:x_offset atIndex:1];
            [enc setBuffer:weights.buf offset:dec_final_norm atIndex:2];
            [enc setBuffer:bf12_pool.b_hi8 offset:bm->hi8_off atIndex:3];
            [enc setBuffer:bf12_pool.b_lo4 offset:bm->lo4_off atIndex:4];
            [enc setBuffer:bf12_pool.b_esc_ptr offset:bm->esc_ptr_off atIndex:5];
            [enc setBuffer:bf12_pool.b_esc_col offset:bm->esc_col_off atIndex:6];
            [enc setBuffer:bf12_pool.b_esc_val offset:bm->esc_val_off atIndex:7];
            [enc setBuffer:b_tg_mval offset:0 atIndex:8];
            [enc setBuffer:b_tg_midx offset:0 atIndex:9];
            [enc setBuffer:b_dec_logits offset:0 atIndex:10];
            [enc setBytes:&bp length:sizeof(bp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(kVocab / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_dec_lm_head_max];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_x offset:x_offset atIndex:1];
            [enc setBuffer:weights.buf offset:dec_final_norm atIndex:2];
            [enc setBuffer:weights.buf offset:dec_embed.w_for(quant_mode) atIndex:3];
            [enc setBuffer:weights.buf offset:dec_embed.s_for(quant_mode) atIndex:4];
            [enc setBuffer:b_tg_mval offset:0 atIndex:5];
            [enc setBuffer:b_tg_midx offset:0 atIndex:6];
            [enc setBuffer:b_dec_logits offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(kVocab / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // Zero-sync GPU autoregressive decoder!
    int run_decoder(
        int enc_len,
        const int* prefix_ids, int n_prefix,
        int max_new, int quant_mode, int steps_per_batch,
        bool stop_after_first_logits,
        int* out_tok, int max_out,
        float* out_first_logits,
        double* ms_dec = nullptr)
    {
        if (quant_mode == 0) ensure_bf12_packed();
        auto t0 = std::chrono::steady_clock::now();
        if (n_prefix < 1 || n_prefix > 512) {  // b_prefix_ids holds 512 ids
            gpu_error = "prompt length " + std::to_string(n_prefix) + " is outside the decoder's 1..512 tokens";
            return -1;
        }
        if (!prefix_ids) { gpu_error = "Null prefix_ids"; return -1; }
        for (int i = 0; i < n_prefix; ++i) {
            if (prefix_ids[i] < 0 || prefix_ids[i] >= kVocab) {
                gpu_error = "Prefix token id " + std::to_string(prefix_ids[i]) +
                            " out of range [0, " + std::to_string(kVocab) + ")";
                return -1;
            }
        }
        // With a single prompt row, start through the original step decoder.
        const bool turbo = n_prefix > 1 && (quant_mode == 1 || quant_mode == 2) && !stop_after_first_logits &&
                           pso_dec_prefill_kv && prepare_quant_decoder(quant_mode, n_prefix);
        // Batched prefill includes the last prompt row. The first generation step
        // reads that row directly, then the argmax kernel embeds new tokens in row 0.
        const int prefilled = turbo ? n_prefix - 1 : 0;
        int eff_max_new = std::min(max_new, std::min(max_out, 4096));
        if (!stop_after_first_logits && eff_max_new <= 0) return 0;
        int need_len = n_prefix + eff_max_new + 2;
        if (need_len > 4096) need_len = 4096;
        if (!ensure_capacity(0, 0, 0, need_len)) return -1;

        memcpy(b_prefix_ids.contents, prefix_ids, (size_t)n_prefix * sizeof(int));

        C2DecState st {};
        st.pos = prefilled;
        st.n_prefix = n_prefix;
        // The last prompt step already emits the first new token.
        st.max_pos = std::min(n_prefix - 1 + eff_max_new, cap_dec_len - 1);
        st.enc_len = enc_len;
        st.cur_token = prefix_ids[0];
        st.eos_id = eos_token_id;
        st.n_emitted = 0;
        st.done = 0;
        st.quant_mode = quant_mode;
        st.max_cache_len = cap_dec_len;
        st.stop_after_first_logits = stop_after_first_logits ? 1 : 0;
        st.eps = dec_eps;
        memcpy(b_dec_state.contents, &st, sizeof(C2DecState));

        int total_steps_cap = stop_after_first_logits ? n_prefix : st.max_pos - prefilled;
        // Keep decode steps in one encoder per batch and check EOS between batches.
        int batch = (steps_per_batch > 0) ? steps_per_batch : 16;
        if (stop_after_first_logits) batch = n_prefix;

        int executed = 0;
        bool need_init_embed = true;
        while (executed < total_steps_cap) {
            const C2DecState* st_ptr = (const C2DecState*)b_dec_state.contents;
            if (st_ptr->done) break;
            int chunk = std::min(batch, total_steps_cap - executed);

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            if (need_init_embed) {
                [enc setComputePipelineState:pso_dec_init_embed];
                [enc setBuffer:b_prefix_ids offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:dec_embed.f16 atIndex:1];
                [enc setBuffer:b_dec_x offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(turbo ? n_prefix : 1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                if (prefilled) {
                    for (int l = 0; l < kDecLayers; ++l) {
                        encode_quant_layer(enc, quant_mode, l, n_prefix);
                        if (steps_per_batch > 0 && steps_per_batch <= 2 &&
                            n_prefix > kPrefillTile && l + 1 < kDecLayers) {
                            [enc endEncoding];
                            sent_cbs.push_back(cb);
                            [cb commit];
                            cb = [ctx.queue commandBuffer];
                            enc = [cb computeCommandEncoder];
                        }
                    }
                }
                need_init_embed = false;
            }

            for (int s = 0; s < chunk; ++s) {
                if (turbo) {
                    const bool first = prefilled && executed == 0 && s == 0;
                    if (!first) {
                        for (int l = 0; l < kDecLayers; ++l) {
                            if (quant_mode == 2) encode_quant_layer(enc, quant_mode, l, 1);
                            else encode_legacy_layer(enc, quant_mode, l);
                        }
                    }
                    NSUInteger x_offset = first ? (NSUInteger)prefilled * kDecD * sizeof(float) : 0;
                    if (quant_mode == 2) {
                        encode_quant_proj(enc, quant_mode, QuantOp::Head, b_dec_x, x_offset, dec_final_norm,
                                          dec_embed, b_tg_mval, kDecD, kVocab, 1);
                    } else {
                        encode_legacy_head(enc, quant_mode, x_offset);
                    }
                } else {
                    for (int l = 0; l < kDecLayers; ++l) encode_legacy_layer(enc, quant_mode, l);
                    encode_legacy_head(enc, quant_mode);
                }

                // 512-element Argmax + State Update + Fused Next-Token Embed -> dec_x (1 TG x 512t)
                [enc setComputePipelineState:pso_dec_argmax_embed];
                [enc setBuffer:b_dec_state offset:0 atIndex:0];
                [enc setBuffer:b_tg_mval offset:0 atIndex:1];
                [enc setBuffer:b_tg_midx offset:0 atIndex:2];
                [enc setBuffer:b_prefix_ids offset:0 atIndex:3];
                [enc setBuffer:weights.buf offset:dec_embed.f16 atIndex:4];
                [enc setBuffer:b_dec_x offset:0 atIndex:5];
                [enc setBuffer:b_out_tok offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            tfmetal::wait_until_done(cb);
            if (tfmetal::cb_chain_failed(cb, sent_cbs, gpu_error)) return -1;
            executed += chunk;
        }

        const C2DecState* final_st = (const C2DecState*)b_dec_state.contents;
        if (final_st->done < 0) {
            gpu_error = "invalid decoder token from Cohere ASR";
            return -1;
        }
        if (out_first_logits != nullptr) {
            id<MTLBuffer> tmp = [ctx.device newBufferWithLength:kVocab * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            if (!tmp || !bl) {
                [bl endEncoding];
                gpu_error = "Could not read back Cohere Metal logits";
                return -1;
            }
            [bl copyFromBuffer:b_dec_logits sourceOffset:0 toBuffer:tmp destinationOffset:0 size:kVocab * sizeof(float)];
            [bl endEncoding];
            [cb commit];
            tfmetal::wait_until_done(cb);
            if (tfmetal::cb_failed(cb, gpu_error)) return -1;
            memcpy(out_first_logits, tmp.contents, kVocab * sizeof(float));
        }

        int n = std::min(final_st->n_emitted, max_out);
        if (n > 0 && out_tok != nullptr) {
            memcpy(out_tok, b_out_tok.contents, (size_t)n * sizeof(int));
        }
        if (ms_dec) {
            *ms_dec = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        return n;
    }
};

static thread_local std::string g_last_err;

} // namespace

extern "C" {

const char* tf_c2_last_error() { return g_last_err.c_str(); }

void tf_c2_destroy(void* handle);
void* tf_c2_create(const char* common_msl_path, const char* cohere2_msl_path, const char* tfw_path) {
    @autoreleasepool {
        if (!tfw_path || tfw_path[0] == '\0') { g_last_err = "Invalid .tfw path"; return nullptr; }
        auto* eng = new Cohere2Engine();
        std::string p_common = tfmetal::resolve_shader_path(common_msl_path, "tf_metal_common.metal", "cohere2");
        std::string p_c2     = tfmetal::resolve_shader_path(cohere2_msl_path, "tf_cohere2.metal", "cohere2");
        std::ifstream f1(p_common), f2(p_c2);
        if (!f1 || !f2) { g_last_err = "Failed to open MSL files"; delete eng; return nullptr; }
        std::stringstream ss;
        ss << f1.rdbuf() << "\n" << f2.rdbuf();
        std::string msl = ss.str();

        char hbuf[32];
        snprintf(hbuf, sizeof(hbuf), "%016llx", (unsigned long long)fnv1a64(msl));
        std::string archive_path = tfmetal::archive_cache_path(std::string("cohere2_") + hbuf + ".metallib");

        if (!tfmetal::init_context(eng->ctx, msl, archive_path)) {
            g_last_err = eng->ctx.last_error; delete eng; return nullptr;
        }
        if (!tfmetal::mmap_weights(eng->ctx, tfw_path, eng->weights)) {
            g_last_err = eng->ctx.last_error; tfmetal::destroy_context(eng->ctx); delete eng; return nullptr;
        }

        NSString* jsonPath = [NSString stringWithFormat:@"%s.json", tfw_path];
        NSData* data = [NSData dataWithContentsOfFile:jsonPath];
        if (!data) {
            g_last_err = "Failed to read .tfw.json";
            tfmetal::unmap_weights(eng->weights); tfmetal::destroy_context(eng->ctx); delete eng; return nullptr;
        }
        NSDictionary* root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        NSString* eq = root[@"enc_quant"];
        eng->enc_qkind = (eq && [eq isEqualToString:@"q8"]) ? 1 : 0;
        NSDictionary* cfg = root[@"config"];
        if (cfg[@"enc_rms_eps"]) eng->enc_eps = [cfg[@"enc_rms_eps"] floatValue];
        if (cfg[@"dec_rms_eps"]) eng->dec_eps = [cfg[@"dec_rms_eps"] floatValue];
        if (cfg[@"eos_token_id"]) eng->eos_token_id = [cfg[@"eos_token_id"] intValue];

        NSDictionary* tensors = root[@"tensors"];
        for (NSString* key in tensors) {
            eng->offsets[std::string([key UTF8String])] = [tensors[key][@"offset"] unsignedLongValue];
        }

        eng->mel_fb       = eng->off("mel_fb");
        eng->hann_win     = eng->off("hann_win");
        eng->enc_inv_freq = eng->off("enc.inv_freq");
        eng->dec_inv_freq = eng->off("dec.inv_freq");

        eng->pre_c0_w  = eng->off("pre.conv0.w"); eng->pre_c0_b  = eng->off("pre.conv0.b");
        eng->pre_c2_w  = eng->off("pre.conv2.w"); eng->pre_c2_b  = eng->off("pre.conv2.b");
        eng->pre_c3_w  = eng->off("pre.conv3.w"); eng->pre_c3_b  = eng->off("pre.conv3.b");
        eng->pre_c5_w  = eng->off("pre.conv5.w"); eng->pre_c5_b  = eng->off("pre.conv5.b");
        eng->pre_c6_w  = eng->off("pre.conv6.w"); eng->pre_c6_b  = eng->off("pre.conv6.b");
        eng->pre_out_w = eng->off("pre.out.w");   eng->pre_out_b = eng->off("pre.out.b");

        for (int i = 0; i < kEncLayers; ++i) {
            std::string p = "E" + std::to_string(i) + ".";
            auto& L = eng->enc_layers[i];
            L.n_ff1  = eng->off(p + "n_ff1");
            L.n_att  = eng->off(p + "n_att");
            L.n_conv = eng->off(p + "n_conv");
            L.n_ff2  = eng->off(p + "n_ff2");
            L.ff1_gu_w = eng->off(p + "ff1.gu_w"); L.ff1_gu_w_s = eng->off_q(p + "ff1.gu_w.s"); L.ff1_gu_b = eng->off(p + "ff1.gu_b");
            L.ff1_d_w  = eng->off(p + "ff1.d_w");  L.ff1_d_w_s  = eng->off_q(p + "ff1.d_w.s");  L.ff1_d_b  = eng->off(p + "ff1.d_b");
            L.att_qkv  = eng->off(p + "att.qkv");  L.att_qkv_s  = eng->off_q(p + "att.qkv.s");
            L.att_qn   = eng->off(p + "att.qn");   L.att_kn     = eng->off(p + "att.kn");
            L.att_o_w  = eng->off(p + "att.o_w");  L.att_o_w_s  = eng->off_q(p + "att.o_w.s");  L.att_o_b  = eng->off(p + "att.o_b");
            L.conv_pw1_w = eng->off(p + "conv.pw1_w"); L.conv_pw1_w_s = eng->off_q(p + "conv.pw1_w.s"); L.conv_pw1_b = eng->off(p + "conv.pw1_b");
            L.conv_dw_w  = eng->off(p + "conv.dw_w");  L.conv_dw_b    = eng->off(p + "conv.dw_b");
            L.conv_pw2_w = eng->off(p + "conv.pw2_w"); L.conv_pw2_w_s = eng->off_q(p + "conv.pw2_w.s"); L.conv_pw2_b = eng->off(p + "conv.pw2_b");
            L.ff2_gu_w = eng->off(p + "ff2.gu_w"); L.ff2_gu_w_s = eng->off_q(p + "ff2.gu_w.s"); L.ff2_gu_b = eng->off(p + "ff2.gu_b");
            L.ff2_d_w  = eng->off(p + "ff2.d_w");  L.ff2_d_w_s  = eng->off_q(p + "ff2.d_w.s");  L.ff2_d_b  = eng->off(p + "ff2.d_b");

            if (eng->enc_qkind == 0) {
                eng->m_ff1_gu[i]   = eng->wrap_w_f16(L.ff1_gu_w,   2 * kEncFfn, kEncD);
                eng->m_ff1_d[i]    = eng->wrap_w_f16(L.ff1_d_w,    kEncD,       kEncFfn);
                eng->m_att_qkv[i]  = eng->wrap_w_f16(L.att_qkv,    3 * kEncD,   kEncD);
                eng->m_att_o[i]    = eng->wrap_w_f16(L.att_o_w,    kEncD,       kEncD);
                eng->m_conv_pw1[i] = eng->wrap_w_f16(L.conv_pw1_w, 2 * kEncD,   kEncD);
                eng->m_conv_pw2[i] = eng->wrap_w_f16(L.conv_pw2_w, kEncD,       kEncD);
                eng->m_ff2_gu[i]   = eng->wrap_w_f16(L.ff2_gu_w,   2 * kEncFfn, kEncD);
                eng->m_ff2_d[i]    = eng->wrap_w_f16(L.ff2_d_w,    kEncD,       kEncFfn);
            }
        }
        eng->enc_final_norm = eng->off("enc.final_norm");
        eng->dec_embed      = eng->dec_mat("dec.embed");
        eng->dec_final_norm = eng->off("dec.final_norm");

        for (int i = 0; i < kDecLayers; ++i) {
            std::string p = "D" + std::to_string(i) + ".";
            auto& DL = eng->dec_layers[i];
            DL.n_in = eng->off(p + "n_in");
            DL.n_x  = eng->off(p + "n_x");
            DL.n_ff = eng->off(p + "n_ff");
            DL.sqn  = eng->off(p + "sqn");
            DL.skn  = eng->off(p + "skn");
            DL.xqn  = eng->off(p + "xqn");
            DL.xkn  = eng->off(p + "xkn");
            DL.xkv  = eng->off(p + "xkv");
            DL.sqkv = eng->dec_mat(p + "sqkv");
            DL.so   = eng->dec_mat(p + "so");
            DL.xq   = eng->dec_mat(p + "xq");
            DL.xo   = eng->dec_mat(p + "xo");
            DL.gu   = eng->dec_mat(p + "gu");
            DL.d    = eng->dec_mat(p + "d");
            eng->m_dec_xkv[i] = eng->wrap_w_f16(DL.xkv, 2048, kEncD);
        }

        auto mk = [&](NSString* fn) -> id<MTLComputePipelineState> {
            auto pso = tfmetal::make_pipeline(eng->ctx, fn);
            if (!pso) g_last_err = eng->ctx.last_error;
            return pso;
        };
        eng->pso_mel_stft        = mk(@"c2_mel_stft");
        eng->pso_mel_norm        = mk(@"c2_mel_norm");
        eng->pso_sub_c0          = mk(@"c2_sub_conv0_silu");
        eng->pso_sub_dw          = mk(@"c2_sub_dw");
        eng->pso_sub_tr          = mk(@"c2_sub_transpose");
        eng->pso_enc_norm        = mk(@"c2_enc_norm");
        eng->pso_rms_f16         = mk(@"c2_rmsnorm_f32_to_f16");
        eng->pso_add_rms_f16     = mk(@"c2_add_bias_rmsnorm_f32_to_f16");
        eng->pso_add_rms_both    = mk(@"c2_add_bias_rmsnorm_f32_both");
        eng->pso_swiglu_b        = mk(@"c2_swiglu_bias_f16");
        eng->pso_glu_b           = mk(@"c2_glu_bias_f16");
        eng->pso_dwconv          = mk(@"c2_dwconv1d_k9_silu");
        eng->pso_enc_rope_table  = mk(@"c2_enc_rope_table");
        eng->pso_enc_qkv_rope    = mk(@"c2_enc_qkv_qknorm_rope");
        eng->pso_bgemm_nt        = mk(@"c2_batched_gemm_nt");
        eng->pso_softmax         = mk(@"c2_softmax_inplace");
        eng->pso_bgemm_nn96      = mk(@"c2_batched_gemm_nn_flat_96");
        eng->pso_flash_attn96    = mk(@"c2_enc_flash_attn_96");
        eng->pso_cross_kv_prep       = mk(@"c2_cross_kv_prep");
        eng->pso_dec_init_embed      = mk(@"c2_dec_init_embed");
        eng->pso_dec_gemv_rms1024    = mk(@"c2_dec_gemv_rms_k1024");
        eng->pso_dec_gemv_res1024    = mk(@"c2_dec_gemv_res_k1024");
        eng->pso_dec_gemv_res3072    = mk(@"c2_dec_gemv_res_k3072");
        eng->pso_dec_gemv_rms_swiglu = mk(@"c2_dec_gemv_rms_swiglu");
        eng->pso_dec_lm_head_max     = mk(@"c2_dec_lm_head_max");
        eng->pso_dec_prefill_kv = mk(@"c2_dec_prefill_kv");
        eng->pso_dec_self_attn            = mk(@"c2_dec_self_attn");
        eng->pso_dec_cross_attn           = mk(@"c2_dec_cross_attn");
        eng->pso_dec_argmax_embed         = mk(@"c2_dec_argmax_embed_step");
        eng->pso_pack_bf12                = mk(@"c2_pack_bf12");
        eng->pso_dec_gemv_rms1024_bf12    = mk(@"c2_dec_gemv_rms_k1024_bf12");
        eng->pso_dec_gemv_res1024_bf12    = mk(@"c2_dec_gemv_res_k1024_bf12");
        eng->pso_dec_gemv_res3072_bf12    = mk(@"c2_dec_gemv_res_k3072_bf12");
        eng->pso_dec_gemv_rms_swiglu_bf12 = mk(@"c2_dec_gemv_rms_swiglu_bf12");
        eng->pso_dec_lm_head_max_bf12     = mk(@"c2_dec_lm_head_max_bf12");

        if (!eng->pso_mel_stft || !eng->pso_enc_rope_table || !eng->pso_enc_qkv_rope ||
            !eng->pso_enc_norm || !eng->pso_dec_argmax_embed || !eng->pso_dec_lm_head_max ||
            !eng->pso_pack_bf12 || !eng->pso_dec_gemv_rms1024_bf12 || !eng->pso_dec_lm_head_max_bf12) {
            tfmetal::unmap_weights(eng->weights);
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }

        // Pre-warm subsampling & encoder GEMM PSOs into persistent MTLBinaryArchive
        struct TileSz { int bm, bn; };
        TileSz tsz[] = {{16, 32}, {32, 32}, {32, 64}, {64, 64}};
        for (auto ts : tsz) {
            eng->get_gemm_pso(ts.bm, ts.bn, 1, true, 0); // EPI_SILU + bias (subsampling PW)
            eng->get_gemm_pso(ts.bm, ts.bn, 5, true, 0); // EPI_FLOAT + bias (subsampling out)
            if (eng->enc_qkind == 1) {
                eng->get_gemm_pso(ts.bm, ts.bn, 0, false, 1);
                eng->get_gemm_pso(ts.bm, ts.bn, 2, true, 1);
                eng->get_gemm_pso(ts.bm, ts.bn, 3, true, 1);
                eng->get_gemm_pso(ts.bm, ts.bn, 4, false, 1);
            }
        }
        tfmetal::save_archive(eng->ctx);
        if (eng->enc_qkind == 0) eng->m4.init(eng->ctx);

        // Pre-allocate standard 35 s chunk workspace and release partial allocations on failure.
        if (!eng->allocate_decoder_buffers() || !eng->ensure_capacity(16000 * 35, 3500, 440, 1024)) {
            g_last_err = eng->gpu_error;
            tf_c2_destroy(eng);
            return nullptr;
        }
        if (!eng->missing_key.empty()) {
            g_last_err = "Missing required tensor in .tfw.json: " + eng->missing_key;
            tf_c2_destroy(eng);
            return nullptr;
        }
        if (!eng->prepare_frontend_weights()) {
            g_last_err = eng->ctx.last_error;
            tf_c2_destroy(eng);
            return nullptr;
        }
        return eng;
    }
}

void tf_c2_destroy(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        auto* eng = (Cohere2Engine*)handle;
        eng->m4.destroy();
        tfmetal::destroy_bf12_pool(eng->bf12_pool);
        tfmetal::unmap_weights(eng->weights);
        tfmetal::destroy_context(eng->ctx);
        delete eng;
    }
}

const char* tf_c2_device_name(void* handle) {
    return handle ? ((Cohere2Engine*)handle)->ctx.device_name.c_str() : "";
}

int tf_c2_bf12_stats(void* handle, int* out) {
    if (!handle || !out) return -1;
    auto* e = (Cohere2Engine*)handle;
    e->ensure_bf12_packed();
    tfmetal::bf12_pool_stats(e->bf12_pool, out);
    return 0;
}

int tf_c2_transcribe(
    void* handle,
    const float* audio, int n_samples,
    const int* prefix_ids, int n_prefix,
    int max_new, int dec_quant_mode, int layers_per_commit, int steps_per_batch,
    int* out_tok, int max_out,
    double* out_ms_enc, double* out_ms_dec)
{
    @autoreleasepool {
        if (!handle) { g_last_err = "null handle"; return -1; }
        auto* eng = (Cohere2Engine*)handle;
        eng->gpu_error.clear();
        int t_mel = 0, t_enc = 0;
        eng->run_encoder(audio, n_samples, nullptr, 0, t_mel, t_enc, kEncLayers, layers_per_commit, true, false, out_ms_enc);
        if (!eng->gpu_error.empty()) { g_last_err = eng->gpu_error; return -1; }
        int rc = eng->run_decoder(t_enc, prefix_ids, n_prefix, max_new, dec_quant_mode, steps_per_batch, false, out_tok, max_out, nullptr, out_ms_dec);
        if (rc < 0 && !eng->gpu_error.empty()) g_last_err = eng->gpu_error;
        return rc;
    }
}

int tf_c2_transcribe_features(
    void* handle,
    const float* mel_features, int t_mel,
    const int* prefix_ids, int n_prefix,
    int max_new, int dec_quant_mode, int layers_per_commit, int steps_per_batch,
    int* out_tok, int max_out,
    double* out_ms_enc, double* out_ms_dec)
{
    @autoreleasepool {
        if (!handle) { g_last_err = "null handle"; return -1; }
        auto* eng = (Cohere2Engine*)handle;
        eng->gpu_error.clear();
        int tm = 0, t_enc = 0;
        eng->run_encoder(nullptr, 0, mel_features, t_mel, tm, t_enc, kEncLayers, layers_per_commit, true, false, out_ms_enc);
        if (!eng->gpu_error.empty()) { g_last_err = eng->gpu_error; return -1; }
        int rc = eng->run_decoder(t_enc, prefix_ids, n_prefix, max_new, dec_quant_mode, steps_per_batch, false, out_tok, max_out, nullptr, out_ms_dec);
        if (rc < 0 && !eng->gpu_error.empty()) g_last_err = eng->gpu_error;
        return rc;
    }
}

// Debug API for stage-by-stage parity verification (mel, subsampling, encoder, first-step decoder logits)
void tf_c2_debug_stages(
    void* handle,
    const float* audio, int n_samples,
    const int* prefix_ids, int n_prefix,
    int max_layer, int dec_quant_mode,
    float* out_mel, int* out_t_mel,
    float* out_enc, int* out_t_enc,
    float* out_first_logits)
{
    @autoreleasepool {
        g_last_err.clear();
        if (out_t_mel) *out_t_mel = 0;
        if (out_t_enc) *out_t_enc = 0;
        if (!handle) { g_last_err = "null handle"; return; }
        auto* eng = (Cohere2Engine*)handle;
        eng->gpu_error.clear();
        int t_mel = 0, t_enc = 0;
        bool need_dec = (out_first_logits != nullptr && max_layer == kEncLayers);
        eng->run_encoder(audio, n_samples, nullptr, 0, t_mel, t_enc, max_layer, 0, need_dec, true, nullptr);
        if (!eng->gpu_error.empty()) { g_last_err = eng->gpu_error; return; }

        if (out_mel || out_enc) {
            id<MTLCommandBuffer> cb = [eng->ctx.queue commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            id<MTLBuffer> tmp_mel = nil, tmp_enc = nil;
            size_t mel_bytes = (size_t)t_mel * 128 * sizeof(float);
            size_t enc_bytes = (size_t)t_enc * kEncD * sizeof(float);
            if (out_mel) tmp_mel = [eng->ctx.device newBufferWithLength:mel_bytes options:MTLResourceStorageModeShared];
            if (out_enc) tmp_enc = [eng->ctx.device newBufferWithLength:enc_bytes options:MTLResourceStorageModeShared];
            if (!bl || (out_mel && !tmp_mel) || (out_enc && !tmp_enc)) {
                [bl endEncoding];
                g_last_err = "Could not read back Cohere Metal debug stages";
                return;
            }
            if (out_mel) {
                [bl copyFromBuffer:eng->b_mel_norm sourceOffset:0 toBuffer:tmp_mel destinationOffset:0 size:mel_bytes];
            }
            if (out_enc) {
                id<MTLBuffer> src_enc = (max_layer == kEncLayers) ? eng->b_enc_f32 : eng->b_res;
                [bl copyFromBuffer:src_enc sourceOffset:0 toBuffer:tmp_enc destinationOffset:0 size:enc_bytes];
            }
            [bl endEncoding];
            [cb commit];
            tfmetal::wait_until_done(cb);
            if (tfmetal::cb_failed(cb, g_last_err)) return;
            if (out_mel) memcpy(out_mel, tmp_mel.contents, mel_bytes);
            if (out_enc) memcpy(out_enc, tmp_enc.contents, enc_bytes);
        }

        if (need_dec && eng->run_decoder(t_enc, prefix_ids, n_prefix, 1, dec_quant_mode, n_prefix, true,
                                         nullptr, 0, out_first_logits, nullptr) < 0) {
            g_last_err = eng->gpu_error;
            return;
        }
        if (out_t_mel) *out_t_mel = t_mel;
        if (out_t_enc) *out_t_enc = t_enc;
    }
}

} // extern "C"
