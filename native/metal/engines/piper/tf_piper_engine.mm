// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Apple Silicon Piper TTS (VITS HiFi-GAN) C-ABI Engine.
// Zero PyTorch / MLX / ONNX Runtime / CoreML dependencies at inference time:
// macOS Metal.framework + MetalPerformanceShaders.framework + Foundation.framework ONLY.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#import "tf_metal_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static thread_local std::string g_last_error;

static std::string read_text_file(const char* path) {
    std::ifstream ifs(path);
    if (!ifs) return "";
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static uint64_t fnv1a_64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

static int pad32(int c) { return ((c + 31) / 32) * 32; }

// Mirror structs from tf_metal_common.metal / tf_metal_conv1d.metal / tf_piper.metal
struct GemmParams { int M, N, K; float scale; };
struct Conv1dParams { int T, C_in_pad, C_out, K_sz, dilation, pad; float scale; };
struct ConvTransposeSgParams { int T_in, T_out_raw, T_out_final, C_in, C_out, stride, pad, reflect_left_1, add_src, write_lrelu_f16; float lrelu_slope; };
struct StridedConvParams { int T_in, T_out, C_in, C_out, K_sz, stride, pad, dilation; };
struct Col2ImParams { int T_in, T_out_raw, T_out_final, C_out, K_sz, stride, pad, reflect_left_1, add_src; };
struct InormParams { int T, C, C_pad, n_blocks; float eps, slope; };

struct EmbedParams { int T, D; float scale; };
struct RelAttnParams { int T, D, n_heads, head_dim, window_size; float inv_sqrt_d; };
struct AddLnParams { int T, D; float eps; };
struct FfnConvParams { int T, C_in, C_out, K_sz, pad, apply_relu; };
struct DdsDwParams { int T, D, dilation; float eps; };
struct MatVec1x1Params { int T, D, O; };
struct SplineParams { int T, K; float tail_bound, inv_sqrt_D; };
struct DurOutParams { int T; float length_scale; };
struct ExpandParams { int T_mel, D; float noise_scale; };
struct ScaleLreluParams { int N; float inv_k, slope; };
struct ConvPostParams { int T, C, K, pad; float inv_k, post_slope; };

struct EncLayerOff {
    NSUInteger qkv_w, qkv_b, o_w, o_b, rel_k, rel_v;
    NSUInteger ln1_w, ln1_b, ln2_w, ln2_b;
    NSUInteger ffn1_w, ffn1_b, ffn2_w, ffn2_b;
};

struct DdsLayerOff {
    NSUInteger sep_w, sep_b, ln1_w, ln1_b, c1_w, c1_b, ln2_w, ln2_b;
};

struct DpFlowOff {
    NSUInteger pre_w, pre_b;
    std::vector<DdsLayerOff> dds;
    NSUInteger proj_w, proj_b;
};

struct WnLayerOff {
    NSUInteger in_w, in_b, rs_w, rs_b;
};

struct FlowBlockOff {
    NSUInteger pre_w, pre_b;
    std::vector<WnLayerOff> layers;
    NSUInteger cond_w = 0, cond_b = 0;
    NSUInteger post_w, post_b;
};

struct UpSpec {
    int c_in, c_out, k, stride, pad;
    NSUInteger w, b;
};

struct RbStepSpec {
    int k, d1, p1, d2, p2;
    bool has_c2;
    NSUInteger c1_w, c1_b, c2_w, c2_b;
};

struct ResBlockSpec {
    bool is_rb1;
    std::vector<RbStepSpec> steps;
};

struct MpsMmKey {
    int M, N, K, is_f32, beta_one;
    bool operator==(const MpsMmKey& o) const {
        return M == o.M && N == o.N && K == o.K && is_f32 == o.is_f32 && beta_one == o.beta_one;
    }
};
struct MpsMmHash {
    size_t operator()(const MpsMmKey& k) const {
        return ((size_t)k.M * 73856093u) ^ ((size_t)k.N * 19349663u) ^ ((size_t)k.K * 83492791u) ^ ((size_t)(k.is_f32 * 2 + k.beta_one) * 2654435761u);
    }
};

struct PiperEngine {
    tfmetal::Context ctx;
    std::vector<id<MTLCommandBuffer>> sent_cbs;  // committed earlier in the current call (same queue)
    tfmetal::MappedWeights weights;
    std::unordered_map<std::string, NSUInteger> offsets;

    // Architecture metadata
    int sample_rate = 22050;
    int vocab_size = 256;
    int D = 192;
    int n_enc_layers = 6;
    int n_heads = 2;
    int head_dim = 96;
    int window_size = 4;
    int ffn_ch = 768;
    int ffn_k = 3;
    int dp_dds_layers = 3;
    int dp_n_flows = 3;
    int dp_num_bins = 10;
    float dp_tail_bound = 5.0f;
    int flow_n_blocks = 4;
    int flow_wn_layers = 4;
    int flow_wn_k = 5;
    int dec_c_init = 256;
    int dec_conv_pre_k = 7;
    int dec_n_kernels = 3;
    int dec_c_last = 32;
    int dec_conv_post_k = 7;
    float dec_lrelu_slope = 0.1f;
    float dec_post_lrelu_slope = 0.01f;
    int hop_length = 256;
    bool has_speakers = false;
    int num_speakers = 1;
    int gin_channels = 0;

    // Weight offsets
    NSUInteger enc_emb = 0, enc_proj_w = 0, enc_proj_b = 0;
    std::vector<EncLayerOff> enc_layers;

    NSUInteger dp_pre_w = 0, dp_pre_b = 0, dp_proj_w = 0, dp_proj_b = 0;
    std::vector<DdsLayerOff> dp_dds;
    std::vector<DpFlowOff> dp_flows;
    NSUInteger dp_aff_m = 0, dp_aff_scale = 0;

    std::vector<FlowBlockOff> flow_blocks;

    NSUInteger dec_conv_pre_w = 0, dec_conv_pre_b = 0;
    std::vector<UpSpec> dec_ups;
    std::vector<ResBlockSpec> dec_rbs;
    NSUInteger dec_conv_post_w = 0, dec_conv_post_b = 0;

    // Optional multi-speaker
    NSUInteger emb_g = 0, dp_cond_w = 0, dp_cond_b = 0, dec_cond_w = 0, dec_cond_b = 0;

    // Pipelines
    // GEMM f16 with bias -> f32 (EPI_FLOAT=5) and f16 (EPI_STORE=0)
    id<MTLComputePipelineState> pso_gemm_f32_16x32 = nil;
    id<MTLComputePipelineState> pso_gemm_f32_32x32 = nil;
    id<MTLComputePipelineState> pso_gemm_f32_32x64 = nil;
    id<MTLComputePipelineState> pso_gemm_f32_64x64 = nil;
    id<MTLComputePipelineState> pso_gemm_f16_32x64 = nil;
    id<MTLComputePipelineState> pso_gemm_f16_64x64 = nil;

    // Conv1d sliding-window SG f16: [tile: 0=128x32, 1=64x64, 2=64x32, 3=32x64, 4=32x32][epi_slot: 0=store(0), 1=res(1), 2=rb_skip_lrelu(5), 3=rb_skip_acc(6), 4=rb_skip_store(7)]
    id<MTLComputePipelineState> pso_conv[5][5] = {{nil}};
    id<MTLComputePipelineState> pso_conv_t1d_64x64 = nil;
    id<MTLComputePipelineState> pso_conv_t1d_32x64 = nil;
    id<MTLComputePipelineState> pso_conv_t1d_128x32 = nil;
    id<MTLComputePipelineState> pso_conv1d_f32 = nil;
    id<MTLComputePipelineState> pso_col2im = nil;
    id<MTLComputePipelineState> pso_lrelu_f16 = nil;
    id<MTLComputePipelineState> pso_cast_f16 = nil;

    // Piper kernels
    id<MTLComputePipelineState> pso_embed = nil;
    id<MTLComputePipelineState> pso_embed_v4 = nil;
    id<MTLComputePipelineState> pso_rel_attn = nil;
    id<MTLComputePipelineState> pso_rel_attn_sg = nil;
    id<MTLComputePipelineState> pso_add_ln = nil;
    id<MTLComputePipelineState> pso_conv1d_vec4_f32 = nil;
    id<MTLComputePipelineState> pso_conv1d_k3_sg_32x64 = nil;
    id<MTLComputePipelineState> pso_conv1d_k3_sg_32x32 = nil;
    id<MTLComputePipelineState> pso_conv1d_k3_sg_16x32 = nil;
    id<MTLComputePipelineState> pso_add_bias_relu = nil;
    id<MTLComputePipelineState> pso_add_bias_relu_v4 = nil;
    id<MTLComputePipelineState> pso_relu_f16 = nil;
    id<MTLComputePipelineState> pso_dds_dw = nil;
    id<MTLComputePipelineState> pso_dds_res = nil;
    id<MTLComputePipelineState> pso_dp_pre = nil;
    id<MTLComputePipelineState> pso_linear_f32 = nil;
    id<MTLComputePipelineState> pso_linear_sg_32x64 = nil;
    id<MTLComputePipelineState> pso_linear_sg_32x32 = nil;
    id<MTLComputePipelineState> pso_spline_flip = nil;
    id<MTLComputePipelineState> pso_affine_dur = nil;
    id<MTLComputePipelineState> pso_expand_zp = nil;
    id<MTLComputePipelineState> pso_expand_zp_v4 = nil;
    id<MTLComputePipelineState> pso_flow_split = nil;
    id<MTLComputePipelineState> pso_flow_gate = nil;
    id<MTLComputePipelineState> pso_flow_gate_v4 = nil;
    id<MTLComputePipelineState> pso_flow_rs = nil;
    id<MTLComputePipelineState> pso_flow_rs_v4 = nil;
    id<MTLComputePipelineState> pso_flow_merge = nil;
    id<MTLComputePipelineState> pso_flow_merge_v4 = nil;
    id<MTLComputePipelineState> pso_zero = nil;
    id<MTLComputePipelineState> pso_copy = nil;
    id<MTLComputePipelineState> pso_add = nil;
    id<MTLComputePipelineState> pso_scale_lrelu_f16 = nil;
    id<MTLComputePipelineState> pso_conv_post_tanh = nil;

    std::unordered_map<MpsMmKey, MPSMatrixMultiplication*, MpsMmHash> mps_mm_cache;

    // Dynamic buffers — Stage 1/2 (T_ph)
    int cap_ph = 0;
    id<MTLBuffer> b_ids = nil;          // Shared [cap_ph] int32
    id<MTLBuffer> b_enc_x = nil;        // Private [cap_ph, D] f32
    id<MTLBuffer> b_enc_xf16 = nil;     // Private [cap_ph, D] f16
    id<MTLBuffer> b_enc_qkv = nil;      // Private [cap_ph, 3*D] f32
    id<MTLBuffer> b_enc_ctx = nil;      // Private [cap_ph, D] f16
    id<MTLBuffer> b_enc_proj = nil;     // Private [cap_ph, D] f32
    id<MTLBuffer> b_enc_ffn = nil;      // Private [cap_ph, ffn_ch] f32
    id<MTLBuffer> b_enc_ffn_h = nil;    // Private [cap_ph, ffn_ch] f16
    id<MTLBuffer> b_enc_stats = nil;    // Private [cap_ph, 2*D] f32 (m_p, logs_p)

    id<MTLBuffer> b_dp_x = nil;         // Private [cap_ph, D] f32
    id<MTLBuffer> b_dp_xf16 = nil;      // Private [cap_ph, D] f16
    id<MTLBuffer> b_dp_tmp = nil;       // Private [cap_ph, D] f32
    id<MTLBuffer> b_dp_g = nil;         // Private [cap_ph, D] f32
    id<MTLBuffer> b_dp_h = nil;         // Private [cap_ph, D] f32
    id<MTLBuffer> b_dp_proj = nil;      // Private [cap_ph, 32] f32 (29 spline params)
    id<MTLBuffer> b_dp_z0 = nil;        // Shared [2, cap_ph] f32
    id<MTLBuffer> b_dp_z1 = nil;        // Private [2, cap_ph] f32
    id<MTLBuffer> b_dp_dur = nil;       // Shared [cap_ph] int32

    // Dynamic buffers — Stage 3/4 (T_mel -> T_wav)
    int cap_mel = 0;
    id<MTLBuffer> b_aln_idx = nil;      // Shared [cap_mel] int32
    id<MTLBuffer> b_eps_z = nil;        // Shared [cap_mel, D] f32
    id<MTLBuffer> b_flow_x = nil;       // Private [cap_mel, D] f32
    id<MTLBuffer> b_flow_xf16 = nil;    // Private [cap_mel, D] f16
    id<MTLBuffer> b_flow_x0_h = nil;    // Private [cap_mel, D/2] f16
    id<MTLBuffer> b_flow_x0 = nil;      // Private [cap_mel, D/2] f32
    id<MTLBuffer> b_flow_x1 = nil;      // Private [cap_mel, D/2] f32
    id<MTLBuffer> b_flow_h = nil;       // Private [cap_mel, D] f32
    id<MTLBuffer> b_flow_h16 = nil;     // Private [cap_mel, D] f16
    id<MTLBuffer> b_flow_skip = nil;    // Private [cap_mel, D] f32
    id<MTLBuffer> b_flow_skip16 = nil;  // Private [cap_mel, D] f16
    id<MTLBuffer> b_flow_acts = nil;    // Private [cap_mel, 2*D] f32
    id<MTLBuffer> b_flow_g16 = nil;     // Private [cap_mel, D] f16
    id<MTLBuffer> b_flow_rs = nil;      // Private [cap_mel, 2*D] f32
    id<MTLBuffer> b_flow_m = nil;       // Private [cap_mel, D/2] f32

    // HiFi-GAN vocoder ping-pong buffers (sized for peak stage!)
    id<MTLBuffer> b_dec_a = nil;        // Private f32 (max over stages of T_u * C_u)
    id<MTLBuffer> b_dec_b = nil;        // Private f32 (MRF sum / ResBlock ping-pong)
    id<MTLBuffer> b_dec_rb = nil;       // Private f32 (active ResBlock accumulator)
    id<MTLBuffer> b_dec_h0 = nil;       // Private f16 (shared LeakyReLU(x) for all n_kernels!)
    id<MTLBuffer> b_dec_h1 = nil;       // Private f16 (working LeakyReLU(rb) input)
    id<MTLBuffer> b_dec_poly = nil;     // Private f32 (ConvTranspose1d GEMM output [T_in, K*C_out])
    id<MTLBuffer> b_audio_out = nil;    // Shared [cap_mel * hop_length] f32
    id<MTLBuffer> b_dummy = nil;        // Private 256 bytes

    int last_n_samples = 0;

    // Required tensor: a missing key is recorded and fails init (never silent offset 0).
    mutable std::string missing_key;
    NSUInteger off(const std::string& k) const { return (NSUInteger)tfmetal::tfw_require(offsets, k, missing_key); }
    NSUInteger off_opt(const std::string& k) const { return (NSUInteger)tfmetal::tfw_optional(offsets, k); }

    bool ensure_ph_buffers(int T_ph) {
        if (T_ph <= cap_ph) return true;
        int cap = std::max(256, ((T_ph + 127) / 128) * 128);
        cap_ph = cap;
        id<MTLDevice> dev = ctx.device;
        bool dbg = (getenv("TF_PP_DEBUG") != nullptr);
        bool full = false;
        auto kept = [&](id<MTLBuffer> made) { full = full || !made; return made; };
        auto mkP = [&](size_t bytes) { return kept([dev newBufferWithLength:std::max<size_t>(bytes, 256) options:(dbg ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate)]); };
        auto mkS = [&](size_t bytes) { return kept([dev newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModeShared]); };

        b_ids       = mkS((size_t)cap * sizeof(int));
        b_enc_x     = mkP((size_t)cap * D * 4);
        b_enc_xf16  = mkP((size_t)cap * D * 2);
        b_enc_qkv   = mkP((size_t)cap * 3 * D * 4);
        b_enc_ctx   = mkP((size_t)cap * D * 4); // Pure FP32 enc_p!
        b_enc_proj  = mkP((size_t)cap * D * 4);
        b_enc_ffn   = mkP((size_t)cap * ffn_ch * 4);
        b_enc_ffn_h = mkP((size_t)cap * ffn_ch * 2);
        b_enc_stats = mkP((size_t)cap * 2 * D * 4);

        b_dp_x      = mkP((size_t)cap * D * 4);
        b_dp_xf16   = mkP((size_t)cap * D * 4); // Pure FP32 staging for exact dp DDSConv!
        b_dp_tmp    = mkP((size_t)cap * D * 4);
        b_dp_g      = mkP((size_t)cap * D * 4);
        b_dp_h      = mkP((size_t)cap * D * 4);
        b_dp_proj   = mkP((size_t)cap * 32 * 4);
        b_dp_z0     = mkS((size_t)2 * cap * 4);
        b_dp_z1     = mkP((size_t)2 * cap * 4);
        b_dp_dur    = mkS((size_t)cap * sizeof(int));
        if (full) {
            cap_ph = 0;  // the next call starts again
            g_last_error = "No memory for the phonemes of Piper";
        }
        return !full;
    }

    bool ensure_mel_buffers(int T_mel) {
        if (T_mel <= cap_mel) return true;
        int cap = std::max(256, ((T_mel + 255) / 256) * 256);
        cap_mel = cap;
        id<MTLDevice> dev = ctx.device;
        bool dbg = (getenv("TF_PP_DEBUG") != nullptr);
        bool full = false;
        auto kept = [&](id<MTLBuffer> made) { full = full || !made; return made; };
        auto mkP = [&](size_t bytes) { return kept([dev newBufferWithLength:std::max<size_t>(bytes, 256) options:(dbg ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate)]); };
        auto mkS = [&](size_t bytes) { return kept([dev newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModeShared]); };

        b_aln_idx    = mkS((size_t)cap * sizeof(int));
        b_eps_z      = mkS((size_t)cap * D * 4);
        b_flow_x     = mkP((size_t)cap * D * 4);
        b_flow_xf16  = mkP((size_t)cap * D * 2);
        b_flow_x0_h  = mkP((size_t)cap * (D / 2) * 2);
        b_flow_x0    = mkP((size_t)cap * (D / 2) * 4);
        b_flow_x1    = mkP((size_t)cap * (D / 2) * 4);
        b_flow_h     = mkP((size_t)cap * D * 4);
        b_flow_h16   = mkP((size_t)cap * D * 2);
        b_flow_skip  = mkP((size_t)cap * D * 4);
        b_flow_skip16= mkP((size_t)cap * D * 2);
        b_flow_acts  = mkP((size_t)cap * 2 * D * 4);
        b_flow_g16   = mkP((size_t)cap * D * 2);
        b_flow_rs    = mkP((size_t)cap * 2 * D * 4);
        b_flow_m     = mkP((size_t)cap * (D / 2) * 4);

        // Compute exact peak HiFi-GAN buffer sizes across all upsample stages
        size_t max_stage_elems = (size_t)cap * std::max(dec_c_init, D);
        size_t max_poly_elems = 0;
        size_t cur_T = (size_t)cap;
        for (const auto& up : dec_ups) {
            max_poly_elems = std::max(max_poly_elems, cur_T * (size_t)up.k * (size_t)up.c_out);
            cur_T *= (size_t)up.stride;
            max_stage_elems = std::max(max_stage_elems, cur_T * (size_t)pad32(up.c_out));
        }
        b_dec_a     = mkP(max_stage_elems * 4);
        b_dec_b     = mkP(max_stage_elems * 4);
        b_dec_rb    = mkP(max_stage_elems * 4);
        b_dec_h0    = mkP(max_stage_elems * 2);
        b_dec_h1    = mkP(max_stage_elems * 2);
        b_dec_poly  = mkP(max_poly_elems * 4);
        b_audio_out = mkS((size_t)cap * (size_t)hop_length * 4);
        if (full) {
            cap_mel = 0;  // the next call starts again
            g_last_error = "No memory for the sound of Piper";
        }
        return !full;
    }

    MPSMatrixMultiplication* get_mps_mm(int M, int N, int K, bool is_f32 = false, bool beta_one = false) {
        MpsMmKey key{M, N, K, is_f32 ? 1 : 0, beta_one ? 1 : 0};
        auto it = mps_mm_cache.find(key);
        if (it != mps_mm_cache.end()) return it->second;
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:ctx.device
             transposeLeft:NO
            transposeRight:YES
                resultRows:(NSUInteger)M
             resultColumns:(NSUInteger)N
           interiorColumns:(NSUInteger)K
                     alpha:1.0
                      beta:(beta_one ? 1.0 : 0.0)];
        if (mps_mm_cache.size() > 512) mps_mm_cache.clear();
        mps_mm_cache[key] = mm;
        return mm;
    }

    // Pure FP32 Conv1d (k=3, pad=1) via 3 zero-im2col MPSMatrixMultiplication FP32 calls + fused bias/ReLU!
    void encode_conv1d_k3_mps_f32(
        id<MTLCommandBuffer> cb,
        __strong id<MTLComputeCommandEncoder>& enc,
        id<MTLBuffer> X, NSUInteger w_off, NSUInteger b_off,
        id<MTLBuffer> out, int T, int C_in, int C_out, bool apply_relu)
    {
        if (enc) { [enc endEncoding]; enc = nil; }
        NSUInteger rbX = (NSUInteger)C_in * 4;
        NSUInteger rbW = (NSUInteger)C_in * 4;
        NSUInteger rbO = (NSUInteger)C_out * 4;
        NSUInteger tap_bytes = (NSUInteger)C_out * (NSUInteger)C_in * 4;

        // Center tap ki = 1: out[0..T-1] = X[0..T-1] * W[1]^T (beta=0)
        {
            MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:X offset:0
                descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:T columns:C_in rowBytes:rbX dataType:MPSDataTypeFloat32]];
            MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:weights.buf offset:(w_off + tap_bytes)
                descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:C_out columns:C_in rowBytes:rbW dataType:MPSDataTypeFloat32]];
            MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:out offset:0
                descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:T columns:C_out rowBytes:rbO dataType:MPSDataTypeFloat32]];
            [get_mps_mm(T, C_out, C_in, true, false) encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        }
        if (T > 1) {
            int Tm1 = T - 1;
            MPSMatrixMultiplication* mm_acc = get_mps_mm(Tm1, C_out, C_in, true, true);
            // Left tap ki = 0: out[1..T-1] += X[0..T-2] * W[0]^T (beta=1)
            {
                MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:X offset:0
                    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:Tm1 columns:C_in rowBytes:rbX dataType:MPSDataTypeFloat32]];
                MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:weights.buf offset:w_off
                    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:C_out columns:C_in rowBytes:rbW dataType:MPSDataTypeFloat32]];
                MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:out offset:rbO
                    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:Tm1 columns:C_out rowBytes:rbO dataType:MPSDataTypeFloat32]];
                [mm_acc encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            }
            // Right tap ki = 2: out[0..T-2] += X[1..T-1] * W[2]^T (beta=1)
            {
                MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:X offset:rbX
                    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:Tm1 columns:C_in rowBytes:rbX dataType:MPSDataTypeFloat32]];
                MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:weights.buf offset:(w_off + 2 * tap_bytes)
                    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:C_out columns:C_in rowBytes:rbW dataType:MPSDataTypeFloat32]];
                MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:out offset:0
                    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:Tm1 columns:C_out rowBytes:rbO dataType:MPSDataTypeFloat32]];
                [mm_acc encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            }
        }
        enc = [cb computeCommandEncoder];
        int bp[3] = {T, C_out, apply_relu ? 1 : 0};
        if ((C_out & 3) == 0) {
            [enc setComputePipelineState:pso_add_bias_relu_v4];
            [enc setBuffer:out offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:b_off atIndex:1];
            [enc setBytes:bp length:sizeof(bp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(C_out >> 2, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        } else {
            [enc setComputePipelineState:pso_add_bias_relu];
            [enc setBuffer:out offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:b_off atIndex:1];
            [enc setBytes:bp length:sizeof(bp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(C_out, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
    }

    // Encode fused FP16 GEMM + bias -> FP32 (or FP16) inside an open compute encoder!
    void encode_gemm(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> X, NSUInteger x_off,
        NSUInteger w_off, NSUInteger b_off,
        id<MTLBuffer> out, NSUInteger out_off,
        int M, int N, int K, bool out_f16 = false)
    {
        id<MTLComputePipelineState> pso = nil;
        int bm = 64, bn = 64, tpg = 128;
        if (out_f16) {
            if (M <= 48) { pso = pso_gemm_f16_32x64; bm = 32; bn = 64; }
            else         { pso = pso_gemm_f16_64x64; bm = 64; bn = 64; }
        } else {
            if (M <= 64 && N <= 64)       { pso = pso_gemm_f32_16x32; bm = 16; bn = 32; tpg = 64; }
            else if (M <= 192 && N <= 384){ pso = pso_gemm_f32_32x32; bm = 32; bn = 32; }
            else if (M <= 320)            { pso = pso_gemm_f32_32x64; bm = 32; bn = 64; }
            else                          { pso = pso_gemm_f32_64x64; bm = 64; bn = 64; }
        }
        GemmParams gp{M, N, K, 1.0f};
        [enc setComputePipelineState:pso];
        [enc setBuffer:X offset:x_off atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:weights.buf offset:b_off atIndex:2];
        [enc setBuffer:out offset:out_off atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + bn - 1) / bn, (M + bm - 1) / bm, 1)
            threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    }

    // Encode sliding-window dilated Conv1d (FP16 -> FP32) inside open encoder!
    // epi_slot: 0=CEPI_STORE_F32, 1=CEPI_RESIDUAL_F32, 2=CEPI_RB_SKIP_LRELU(5), 3=CEPI_RB_SKIP_ACC(6), 4=CEPI_RB_SKIP_STORE(7)
    void encode_conv1d_ex(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> X_f16,
        NSUInteger w_off, NSUInteger b_off,
        id<MTLBuffer> out_f32,
        id<MTLBuffer> skip_f32,
        id<MTLBuffer> aux_f16,
        int T, int C_in, int C_out, int K_sz, int dilation, int pad,
        int epi_slot, float scale = 1.0f)
    {
        int C_in_pad = pad32(C_in);

        // Pick best tile that fits within Apple Silicon 32 KB threadgroup SRAM & saturates GPU cores
        // STRIDE = BK = 32 halfs (64 B/row): 64x64 and 128x32 stay < 16 KB -> 2 TGs/core!
        auto fits = [&](int bm, int bn) -> bool {
            int span = bm + (K_sz - 1) * dilation;
            return (span + bn) * 64 <= 30720;
        };

        int tile = 4; // default 32x32
        int bm = 32, bn = 32, tpg = 128;
        if (T <= 320 && C_out <= 384 && fits(32, 32)) {
            tile = 4; bm = 32; bn = 32; tpg = 128;
        } else if (C_out >= 64 && T >= 128 && fits(64, 64)) {
            tile = 1; bm = 64; bn = 64; tpg = 128;
        } else if (C_out <= 32 && T >= 256 && fits(128, 32)) {
            tile = 0; bm = 128; bn = 32; tpg = 128;
        } else if (C_out <= 32 && T >= 128 && fits(64, 32)) {
            tile = 2; bm = 64; bn = 32; tpg = 128;
        } else if (C_out >= 64 && fits(32, 64)) {
            tile = 3; bm = 32; bn = 64; tpg = 128;
        } else {
            tile = 4; bm = 32; bn = 32; tpg = 128;
        }

        int span = bm + (K_sz - 1) * dilation;
        size_t sA_bytes = ((size_t)span * 64 + 15) & ~(size_t)15;

        Conv1dParams cp{T, C_in_pad, C_out, K_sz, dilation, pad, scale};
        [enc setComputePipelineState:pso_conv[tile][epi_slot]];
        [enc setBuffer:X_f16 offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:weights.buf offset:b_off atIndex:2];
        [enc setBuffer:out_f32 offset:0 atIndex:3];
        [enc setBuffer:(skip_f32 ? skip_f32 : b_dummy) offset:0 atIndex:4];
        [enc setBytes:&cp length:sizeof(cp) atIndex:5];
        [enc setBuffer:(aux_f16 ? aux_f16 : b_dummy) offset:0 atIndex:6];
        [enc setThreadgroupMemoryLength:sA_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((C_out + bn - 1) / bn, (T + bm - 1) / bm, 1)
            threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    }

    void encode_conv1d(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> X_f16,
        NSUInteger w_off, NSUInteger b_off,
        id<MTLBuffer> out_f32,
        int T, int C_in, int C_out, int K_sz, int dilation, int pad,
        bool residual)
    {
        encode_conv1d_ex(enc, X_f16, w_off, b_off, out_f32, nil, nil,
                         T, C_in, C_out, K_sz, dilation, pad, residual ? 1 : 0, 1.0f);
    }

    void encode_linear_f32(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> X, NSUInteger w_off, NSUInteger b_off,
        id<MTLBuffer> out, int T, int D_in, int D_out)
    {
        MatVec1x1Params mp{T, D_in, D_out};
        // Only engage simdgroup_float8x8 when grid saturates Apple Silicon cores (avoid starving short T < 64 or narrow O < 64)
        if (T >= 64 && D_out >= 64 && (D_in & 3) == 0) {
            bool use_64 = (D_out >= 384 || T >= 256);
            int bn = use_64 ? 64 : 32;
            [enc setComputePipelineState:(use_64 ? pso_linear_sg_32x64 : pso_linear_sg_32x32)];
            [enc setBuffer:X offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:w_off atIndex:1];
            [enc setBuffer:weights.buf offset:b_off atIndex:2];
            [enc setBuffer:out offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((D_out + bn - 1) / bn, (T + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        [enc setComputePipelineState:pso_linear_f32];
        [enc setBuffer:X offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:weights.buf offset:b_off atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        [enc setBytes:&mp length:sizeof(mp) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(D_out, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    }

    // Zero-encoder-break pure IEEE FP32 simdgroup_float8x8 Conv1d (K=3, pad=1) + fused bias + optional ReLU!
    void encode_conv1d_k3_sg_f32(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> X, NSUInteger w_off, NSUInteger b_off,
        id<MTLBuffer> out, int T, int C_in, int C_out, bool apply_relu)
    {
        FfnConvParams fp{T, C_in, C_out, 3, 1, apply_relu ? 1 : 0};
        id<MTLComputePipelineState> pso = nil;
        int bm = 32, bn = 64, tpg = 128;
        if (T < 48) {
            pso = pso_conv1d_k3_sg_16x32; bm = 16; bn = 32; tpg = 64;
        } else if (C_out <= 256 && T < 256) {
            pso = pso_conv1d_k3_sg_32x32; bm = 32; bn = 32; tpg = 128;
        } else {
            pso = pso_conv1d_k3_sg_32x64; bm = 32; bn = 64; tpg = 128;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:X offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:weights.buf offset:b_off atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        [enc setBytes:&fp length:sizeof(fp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((C_out + bn - 1) / bn, (T + bm - 1) / bm, 1)
            threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    }

    void encode_dds(
        id<MTLComputeCommandEncoder> enc,
        const std::vector<DdsLayerOff>& dds,
        id<MTLBuffer> x_f32, id<MTLBuffer> mid_f32, id<MTLBuffer> tmp_f32,
        int T)
    {
        int dilation = 1;
        for (size_t l = 0; l < dds.size(); ++l) {
            const auto& dl = dds[l];
            // 1. Depthwise dilated Conv1d + LayerNorm + GELU -> mid_f32 (pure FP32!)
            DdsDwParams dwp{T, D, dilation, 1e-5f};
            [enc setComputePipelineState:pso_dds_dw];
            [enc setBuffer:x_f32 offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:dl.sep_w atIndex:1];
            [enc setBuffer:weights.buf offset:dl.sep_b atIndex:2];
            [enc setBuffer:weights.buf offset:dl.ln1_w atIndex:3];
            [enc setBuffer:weights.buf offset:dl.ln1_b atIndex:4];
            [enc setBuffer:mid_f32 offset:0 atIndex:5];
            [enc setBytes:&dwp length:sizeof(dwp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 2. Pointwise 1x1 Conv -> tmp_f32 (pure FP32!)
            encode_linear_f32(enc, mid_f32, dl.c1_w, dl.c1_b, tmp_f32, T, D, D);

            // 3. LayerNorm + GELU + residual add into x_f32
            AddLnParams alp{T, D, 1e-5f};
            [enc setComputePipelineState:pso_dds_res];
            [enc setBuffer:x_f32 offset:0 atIndex:0];
            [enc setBuffer:tmp_f32 offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:dl.ln2_w atIndex:2];
            [enc setBuffer:weights.buf offset:dl.ln2_b atIndex:3];
            [enc setBuffer:mid_f32 offset:0 atIndex:4];
            [enc setBytes:&alp length:sizeof(alp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            dilation *= 3;
        }
    }

    bool load_metadata(const std::string& json_path) {
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:json_path.c_str()]];
        if (!data) { g_last_error = "Cannot read metadata JSON: " + json_path; return false; }
        NSError* err = nil;
        NSDictionary* root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
        if (!root || ![root isKindOfClass:[NSDictionary class]]) {
            g_last_error = "Invalid metadata JSON";
            return false;
        }
        auto getInt = [&](NSString* k, int def) { NSNumber* v = root[k]; return v ? [v intValue] : def; };
        auto getFlt = [&](NSString* k, float def) { NSNumber* v = root[k]; return v ? [v floatValue] : def; };

        sample_rate          = getInt(@"sample_rate", 22050);
        vocab_size           = getInt(@"vocab_size", 256);
        D                    = getInt(@"hidden_dim", 192);
        n_enc_layers         = getInt(@"n_enc_layers", 6);
        n_heads              = getInt(@"n_heads", 2);
        head_dim             = getInt(@"head_dim", 96);
        window_size          = getInt(@"window_size", 4);
        ffn_ch               = getInt(@"ffn_ch", 768);
        ffn_k                = getInt(@"ffn_k", 3);
        dp_dds_layers        = getInt(@"dp_dds_layers", 3);
        dp_n_flows           = getInt(@"dp_n_flows", 3);
        dp_num_bins          = getInt(@"dp_num_bins", 10);
        dp_tail_bound        = getFlt(@"dp_tail_bound", 5.0f);
        flow_n_blocks        = getInt(@"flow_n_blocks", 4);
        flow_wn_layers       = getInt(@"flow_wn_layers", 4);
        flow_wn_k            = getInt(@"flow_wn_k", 5);
        dec_c_init           = getInt(@"dec_c_init", 256);
        dec_conv_pre_k       = getInt(@"dec_conv_pre_k", 7);
        dec_n_kernels        = getInt(@"dec_n_kernels", 3);
        dec_c_last           = getInt(@"dec_c_last", 32);
        dec_conv_post_k      = getInt(@"dec_conv_post_k", 7);
        dec_lrelu_slope      = getFlt(@"dec_lrelu_slope", 0.1f);
        dec_post_lrelu_slope = getFlt(@"dec_post_lrelu_slope", 0.01f);
        hop_length           = getInt(@"hop_length", 256);
        has_speakers         = [root[@"has_speakers"] boolValue];
        num_speakers         = getInt(@"num_speakers", 1);
        gin_channels         = getInt(@"gin_channels", 0);

        NSDictionary* offs = root[@"offsets"];
        if (!offs) { g_last_error = "Missing offsets dictionary"; return false; }
        for (NSString* k in offs) {
            offsets[std::string([k UTF8String])] = (NSUInteger)[offs[k] unsignedLongLongValue];
        }

        // Map all offsets
        enc_emb    = off("enc_p.emb");
        enc_proj_w = off("enc_p.proj_w");
        enc_proj_b = off("enc_p.proj_b");
        enc_layers.resize(n_enc_layers);
        for (int i = 0; i < n_enc_layers; ++i) {
            std::string p = "enc_p.l" + std::to_string(i) + ".";
            enc_layers[i] = {
                off(p + "qkv_w"), off(p + "qkv_b"), off(p + "o_w"), off(p + "o_b"),
                off(p + "rel_k"), off(p + "rel_v"),
                off(p + "ln1_w"), off(p + "ln1_b"), off(p + "ln2_w"), off(p + "ln2_b"),
                off(p + "ffn1_w"), off(p + "ffn1_b"), off(p + "ffn2_w"), off(p + "ffn2_b")
            };
        }

        auto load_dds_vec = [&](const std::string& pfx) {
            std::vector<DdsLayerOff> v(dp_dds_layers);
            for (int l = 0; l < dp_dds_layers; ++l) {
                std::string p = pfx + ".l" + std::to_string(l) + ".";
                v[l] = {
                    off(p + "sep_w"), off(p + "sep_b"), off(p + "ln1_w"), off(p + "ln1_b"),
                    off(p + "c1_w"), off(p + "c1_b"), off(p + "ln2_w"), off(p + "ln2_b")
                };
            }
            return v;
        };

        dp_pre_w  = off("dp.pre_w");
        dp_pre_b  = off("dp.pre_b");
        dp_dds    = load_dds_vec("dp.dds");
        dp_proj_w = off("dp.proj_w");
        dp_proj_b = off("dp.proj_b");
        dp_flows.resize(dp_n_flows);
        for (int f = 0; f < dp_n_flows; ++f) {
            std::string p = "dp.flow" + std::to_string(f);
            dp_flows[f].pre_w  = off(p + ".pre_w");
            dp_flows[f].pre_b  = off(p + ".pre_b");
            dp_flows[f].dds    = load_dds_vec(p + ".dds");
            dp_flows[f].proj_w = off(p + ".proj_w");
            dp_flows[f].proj_b = off(p + ".proj_b");
        }
        dp_aff_m     = off("dp.aff_m");
        dp_aff_scale = off("dp.aff_scale");

        flow_blocks.resize(flow_n_blocks);
        for (int f = 0; f < flow_n_blocks; ++f) {
            std::string p = "flow.f" + std::to_string(f) + ".";
            flow_blocks[f].pre_w  = off(p + "pre_w");
            flow_blocks[f].pre_b  = off(p + "pre_b");
            flow_blocks[f].post_w = off(p + "post_w");
            flow_blocks[f].post_b = off(p + "post_b");
            flow_blocks[f].layers.resize(flow_wn_layers);
            for (int l = 0; l < flow_wn_layers; ++l) {
                std::string lp = p + "l" + std::to_string(l) + ".";
                flow_blocks[f].layers[l] = {
                    off(lp + "in_w"), off(lp + "in_b"), off(lp + "rs_w"), off(lp + "rs_b")
                };
            }
            if (has_speakers && offsets.count(p + "cond_w")) {
                flow_blocks[f].cond_w = off(p + "cond_w");
                flow_blocks[f].cond_b = off(p + "cond_b");
            }
        }

        dec_conv_pre_w  = off("dec.conv_pre_w");
        dec_conv_pre_b  = off("dec.conv_pre_b");
        dec_conv_post_w = off("dec.conv_post_w");
        dec_conv_post_b = off("dec.conv_post_b");

        NSArray* ups_arr = root[@"dec_ups"];
        dec_ups.clear();
        for (NSUInteger u = 0; u < [ups_arr count]; ++u) {
            NSDictionary* d = ups_arr[u];
            std::string p = "dec.up" + std::to_string(u) + ".";
            dec_ups.push_back({
                [d[@"c_in"] intValue], [d[@"c_out"] intValue],
                [d[@"k"] intValue], [d[@"stride"] intValue], [d[@"pad"] intValue],
                off(p + "w"), off(p + "b")
            });
        }

        NSArray* rb_arr = root[@"dec_resblocks"];
        dec_rbs.clear();
        for (NSUInteger rb = 0; rb < [rb_arr count]; ++rb) {
            NSDictionary* rd = rb_arr[rb];
            ResBlockSpec spec;
            spec.is_rb1 = [rd[@"is_rb1"] boolValue];
            NSArray* st_arr = rd[@"steps"];
            for (NSUInteger j = 0; j < [st_arr count]; ++j) {
                NSDictionary* sd = st_arr[j];
                std::string p = "dec.rb" + std::to_string(rb) + ".";
                bool hc2 = [sd[@"has_c2"] boolValue];
                RbStepSpec s{};
                s.k  = [sd[@"k"] intValue];
                s.d1 = [sd[@"d1"] intValue]; s.p1 = [sd[@"p1"] intValue];
                s.d2 = [sd[@"d2"] intValue]; s.p2 = [sd[@"p2"] intValue];
                s.has_c2 = hc2;
                s.c1_w = off(p + "c1_" + std::to_string(j) + ".w");
                s.c1_b = off(p + "c1_" + std::to_string(j) + ".b");
                if (hc2) {
                    s.c2_w = off(p + "c2_" + std::to_string(j) + ".w");
                    s.c2_b = off(p + "c2_" + std::to_string(j) + ".b");
                }
                spec.steps.push_back(s);
            }
            dec_rbs.push_back(spec);
        }

        if (has_speakers) {
            emb_g      = off("emb_g");
            dp_cond_w  = off("dp.cond_w");
            dp_cond_b  = off("dp.cond_b");
            dec_cond_w = off("dec.cond_w");
            dec_cond_b = off("dec.cond_b");
        }
        return true;
    }

    bool init_pipelines() {
        auto mkG = [&](NSString* name, int epi, bool has_bias) -> id<MTLComputePipelineState> {
            return tfmetal::make_pipeline(ctx, name, &epi, 1, &has_bias, 1, 1);
        };
        pso_gemm_f32_16x32 = mkG(@"gemm_sg_f16_16x32", 5, true);
        pso_gemm_f32_32x32 = mkG(@"gemm_sg_f16_32x32", 5, true);
        pso_gemm_f32_32x64 = mkG(@"gemm_sg_f16_32x64", 5, true);
        pso_gemm_f32_64x64 = mkG(@"gemm_sg_f16_64x64", 5, true);
        pso_gemm_f16_32x64 = mkG(@"gemm_sg_f16_32x64", 0, true);
        pso_gemm_f16_64x64 = mkG(@"gemm_sg_f16_64x64", 0, true);

        NSString* conv_names[5] = {
            @"tf_conv1d_sg_f16_128x32",
            @"tf_conv1d_sg_f16_64x64",
            @"tf_conv1d_sg_f16_64x32",
            @"tf_conv1d_sg_f16_32x64",
            @"tf_conv1d_sg_f16_32x32"
        };
        const int conv_epis[5] = {0, 1, 5, 6, 7};
        for (int t = 0; t < 5; ++t) {
            for (int es = 0; es < 5; ++es) {
                int ev = conv_epis[es];
                pso_conv[t][es] = tfmetal::make_pipeline(ctx, conv_names[t], &ev, 1);
                if (!pso_conv[t][es]) { g_last_error = ctx.last_error; return false; }
            }
        }

        bool ok = true;
        auto mk = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLComputePipelineState> p = tfmetal::make_pipeline(ctx, name);
            if (!p) { g_last_error = ctx.last_error; ok = false; }
            return p;
        };
        pso_conv_t1d_64x64  = mk(@"tf_conv_transpose1d_sg_f16_64x64");
        pso_conv_t1d_32x64  = mk(@"tf_conv_transpose1d_sg_f16_32x64");
        pso_conv_t1d_128x32 = mk(@"tf_conv_transpose1d_sg_f16_128x32");
        pso_conv1d_f32    = mk(@"tf_conv1d_f32");
        pso_col2im        = mk(@"tf_col2im_transpose1d_f32");
        pso_lrelu_f16     = mk(@"tf_lrelu_f32_to_f16");
        pso_cast_f16      = mk(@"cast_f32_to_f16");

        pso_embed         = mk(@"pp_embed_f32");
        pso_embed_v4      = mk(@"pp_embed_vec4_f32");
        pso_rel_attn      = mk(@"pp_rel_attn_f32");
        pso_rel_attn_sg   = mk(@"pp_rel_attn_sg_f32");
        pso_add_ln        = mk(@"pp_add_layernorm_f32_f16");
        pso_conv1d_vec4_f32 = mk(@"pp_conv1d_vec4_f32");
        pso_conv1d_k3_sg_32x64 = mk(@"pp_conv1d_k3_sg_f32_32x64");
        pso_conv1d_k3_sg_32x32 = mk(@"pp_conv1d_k3_sg_f32_32x32");
        pso_conv1d_k3_sg_16x32 = mk(@"pp_conv1d_k3_sg_f32_16x32");
        pso_add_bias_relu = mk(@"pp_add_bias_relu_f32");
        pso_add_bias_relu_v4 = mk(@"pp_add_bias_relu_vec4_f32");
        pso_relu_f16      = mk(@"pp_relu_f32_to_f16");
        pso_dds_dw        = mk(@"pp_dds_dwconv_ln_gelu_to_f16");
        pso_dds_res       = mk(@"pp_dds_ln_gelu_res_f32");
        pso_dp_pre        = mk(@"pp_dp_flow_pre_f32");
        pso_linear_f32    = mk(@"pp_linear_f32");
        pso_linear_sg_32x64 = mk(@"pp_linear_sg_f32_32x64");
        pso_linear_sg_32x32 = mk(@"pp_linear_sg_f32_32x32");
        pso_spline_flip   = mk(@"pp_dp_spline_inv_flip_f32");
        pso_affine_dur    = mk(@"pp_dp_affine_dur");
        pso_expand_zp     = mk(@"pp_expand_z_p");
        pso_expand_zp_v4  = mk(@"pp_expand_z_p_vec4");
        pso_flow_split    = mk(@"pp_flow_flip_split");
        pso_flow_gate     = mk(@"pp_flow_wn_gate");
        pso_flow_gate_v4  = mk(@"pp_flow_wn_gate_vec4");
        pso_flow_rs       = mk(@"pp_flow_wn_res_skip");
        pso_flow_rs_v4    = mk(@"pp_flow_wn_res_skip_vec4");
        pso_flow_merge    = mk(@"pp_flow_merge");
        pso_flow_merge_v4 = mk(@"pp_flow_merge_vec4");
        pso_zero          = mk(@"pp_zero_f32");
        pso_copy          = mk(@"pp_copy_f32");
        pso_add           = mk(@"pp_add_f32");
        pso_scale_lrelu_f16 = mk(@"pp_scale_lrelu_f32_to_f16");
        pso_conv_post_tanh  = mk(@"pp_conv_post_tanh_f32");

        b_dummy = [ctx.device newBufferWithLength:256 options:MTLResourceStorageModePrivate];
        if (!b_dummy) {
            g_last_error = "No memory for the buffers of Piper";
            return false;
        }
        tfmetal::save_archive(ctx);
        return ok && pso_gemm_f16_64x64 != nil && pso_conv_post_tanh != nil;
    }

    int synthesize(
        const int* phoneme_ids, int n_ids,
        float noise_scale, float length_scale, float noise_w,
        int speaker_id, uint64_t seed, int lpc,
        const float* ext_dp_noise, const float* ext_z_noise,
        float* out_audio, int max_audio,
        int* out_durations,
        double* out_ms_enc_dp, double* out_ms_flow, double* out_ms_dec)
    {
        sent_cbs.clear();  // intermediate commits of this call, checked by cb_chain_failed
        @autoreleasepool {
            if (n_ids <= 0) { last_n_samples = 0; return 0; }
            using clk = std::chrono::steady_clock;

            if (!ensure_ph_buffers(n_ids)) return -1;
            memcpy([b_ids contents], phoneme_ids, (size_t)n_ids * sizeof(int));

            // Prepare dp initial noise z[2, T_ph] with dp.flows.8 Flip already applied:
            //   raw z = [z0_raw, z1_raw] * noise_w  -> flipped = [z1_raw * noise_w, z0_raw * noise_w]
            std::mt19937_64 rng(seed == 0 ? std::random_device{}() : seed);
            std::normal_distribution<float> norm(0.0f, 1.0f);
            float* z_ptr = (float*)[b_dp_z0 contents];
            if (ext_dp_noise) {
                for (int t = 0; t < n_ids; ++t) {
                    z_ptr[t]         = ext_dp_noise[n_ids + t] * noise_w;
                    z_ptr[n_ids + t] = ext_dp_noise[t]         * noise_w;
                }
            } else if (noise_w == 0.0f) {
                memset(z_ptr, 0, (size_t)2 * n_ids * sizeof(float));
            } else {
                for (int t = 0; t < n_ids; ++t) {
                    float r0 = norm(rng) * noise_w;
                    float r1 = norm(rng) * noise_w;
                    z_ptr[t]         = r1;
                    z_ptr[n_ids + t] = r0;
                }
            }

            bool prof = (getenv("TF_PP_PROFILE") != nullptr);
            bool prof_gpu_failed = false;  // profiling-only sync points; surfaced at the next checked wait
            auto prof_sync = [&](const char* tag, __strong id<MTLCommandBuffer>& cbuf, __strong id<MTLComputeCommandEncoder>& e) {
                if (!prof) return;
                if (e) { [e endEncoding]; e = nil; }
                [cbuf commit];
                tfmetal::wait_until_done(cbuf);
                if (tfmetal::cb_failed(cbuf, g_last_error)) prof_gpu_failed = true;
                double gpu_ms = ([cbuf GPUEndTime] - [cbuf GPUStartTime]) * 1000.0;
                fprintf(stderr, "  [prof] %-22s GPU=%.3f ms\n", tag, gpu_ms);
                cbuf = [ctx.queue commandBuffer];
                e = [cbuf computeCommandEncoder];
            };

            // =================================================================
            // STAGE 1 & 2: TextEncoder (enc_p) + Stochastic Duration Predictor (dp)
            // Entire Stage 1 + Stage 2 runs in ONE SINGLE compute encoder!
            // =================================================================
            auto t0 = clk::now();
            id<MTLCommandBuffer> cb1 = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];

            // 1a. Embedding * sqrt(D)
            {
                EmbedParams ep{n_ids, D, std::sqrt((float)D)};
                if ((D & 3) == 0) {
                    [enc setComputePipelineState:pso_embed_v4];
                    [enc setBuffer:b_ids offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:enc_emb atIndex:1];
                    [enc setBuffer:b_enc_x offset:0 atIndex:2];
                    [enc setBuffer:b_enc_xf16 offset:0 atIndex:3];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(D >> 2, n_ids, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                } else {
                    [enc setComputePipelineState:pso_embed];
                    [enc setBuffer:b_ids offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:enc_emb atIndex:1];
                    [enc setBuffer:b_enc_x offset:0 atIndex:2];
                    [enc setBuffer:b_enc_xf16 offset:0 atIndex:3];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(D, n_ids, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                }
            }

            // 1b. 6x Relative-Position Transformer layers (100% pure FP32 for exact dp spline boundaries!)
            int ln_tpg = ((D & 3) == 0 && (D >> 2) <= 64) ? 64 : 256;
            for (int l = 0; l < n_enc_layers; ++l) {
                const auto& ly = enc_layers[l];
                // QKV projection: [T_ph, D] -> [T_ph, 3*D] f32
                encode_linear_f32(enc, b_enc_x, ly.qkv_w, ly.qkv_b, b_enc_qkv, n_ids, D, 3 * D);

                // Relative-position self-attention -> b_enc_ctx [T_ph, D] f32
                {
                    RelAttnParams rp{n_ids, D, n_heads, head_dim, window_size, 1.0f / std::sqrt((float)head_dim)};
                    if (n_ids >= 64 && head_dim == 96 && window_size <= 4) {
                        [enc setComputePipelineState:pso_rel_attn_sg];
                        [enc setBuffer:b_enc_qkv offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:ly.rel_k atIndex:1];
                        [enc setBuffer:weights.buf offset:ly.rel_v atIndex:2];
                        [enc setBuffer:b_enc_ctx offset:0 atIndex:3];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(n_heads, (n_ids + 31) / 32, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_rel_attn];
                        [enc setBuffer:b_enc_qkv offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:ly.rel_k atIndex:1];
                        [enc setBuffer:weights.buf offset:ly.rel_v atIndex:2];
                        [enc setBuffer:b_enc_ctx offset:0 atIndex:3];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(n_heads, n_ids, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                }

                // Output projection -> b_enc_proj [T_ph, D] f32
                encode_linear_f32(enc, b_enc_ctx, ly.o_w, ly.o_b, b_enc_proj, n_ids, D, D);

                // x = LayerNorm_1(x + proj) -> b_enc_x (f32)
                {
                    AddLnParams alp{n_ids, D, 1e-5f};
                    [enc setComputePipelineState:pso_add_ln];
                    [enc setBuffer:b_enc_x offset:0 atIndex:0];
                    [enc setBuffer:b_enc_proj offset:0 atIndex:1];
                    [enc setBuffer:weights.buf offset:ly.ln1_w atIndex:2];
                    [enc setBuffer:weights.buf offset:ly.ln1_b atIndex:3];
                    [enc setBuffer:b_enc_xf16 offset:0 atIndex:4];
                    [enc setBytes:&alp length:sizeof(alp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(n_ids, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                }

                // Conv FFN (pure FP32): zero-encoder-break simdgroup_float8x8 Conv1d (k=3) for T < 320,
                // MPS FP32 zero-im2col for long sequences (T >= 320) where MPS 768-ch FP32 GEMM throughput peaks!
                if (ffn_k == 3 && n_ids < 320 && (D & 3) == 0 && (ffn_ch & 3) == 0) {
                    encode_conv1d_k3_sg_f32(enc, b_enc_x, ly.ffn1_w, ly.ffn1_b, b_enc_ffn, n_ids, D, ffn_ch, true);
                    encode_conv1d_k3_sg_f32(enc, b_enc_ffn, ly.ffn2_w, ly.ffn2_b, b_enc_proj, n_ids, ffn_ch, D, false);
                } else if (ffn_k == 3) {
                    encode_conv1d_k3_mps_f32(cb1, enc, b_enc_x, ly.ffn1_w, ly.ffn1_b, b_enc_ffn, n_ids, D, ffn_ch, true);
                    encode_conv1d_k3_mps_f32(cb1, enc, b_enc_ffn, ly.ffn2_w, ly.ffn2_b, b_enc_proj, n_ids, ffn_ch, D, false);
                } else {
                    int ffn_pad = ffn_k / 2;
                    FfnConvParams fp1{n_ids, D, ffn_ch, ffn_k, ffn_pad, 1};
                    [enc setComputePipelineState:pso_conv1d_vec4_f32];
                    [enc setBuffer:b_enc_x offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:ly.ffn1_w atIndex:1];
                    [enc setBuffer:weights.buf offset:ly.ffn1_b atIndex:2];
                    [enc setBuffer:b_enc_ffn offset:0 atIndex:3];
                    [enc setBytes:&fp1 length:sizeof(fp1) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(ffn_ch, n_ids, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

                    FfnConvParams fp2{n_ids, ffn_ch, D, ffn_k, ffn_pad, 0};
                    [enc setComputePipelineState:pso_conv1d_vec4_f32];
                    [enc setBuffer:b_enc_ffn offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:ly.ffn2_w atIndex:1];
                    [enc setBuffer:weights.buf offset:ly.ffn2_b atIndex:2];
                    [enc setBuffer:b_enc_proj offset:0 atIndex:3];
                    [enc setBytes:&fp2 length:sizeof(fp2) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(D, n_ids, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                }

                // x = LayerNorm_2(x + ffn_out) -> b_enc_x (f32)
                {
                    AddLnParams alp{n_ids, D, 1e-5f};
                    [enc setComputePipelineState:pso_add_ln];
                    [enc setBuffer:b_enc_x offset:0 atIndex:0];
                    [enc setBuffer:b_enc_proj offset:0 atIndex:1];
                    [enc setBuffer:weights.buf offset:ly.ln2_w atIndex:2];
                    [enc setBuffer:weights.buf offset:ly.ln2_b atIndex:3];
                    [enc setBuffer:b_enc_xf16 offset:0 atIndex:4];
                    [enc setBytes:&alp length:sizeof(alp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(n_ids, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                }
            }

            // 1c. enc_p.proj: [T_ph, D] -> [T_ph, 2*D] (m_p, logs_p) in pure FP32
            encode_linear_f32(enc, b_enc_x, enc_proj_w, enc_proj_b, b_enc_stats, n_ids, D, 2 * D);
            prof_sync("enc_p (6L+proj)", cb1, enc);

            // 2a. dp.pre + dp.convs (DDSConv) + dp.proj -> b_dp_g [T_ph, D] (PURE FP32!)
            encode_linear_f32(enc, b_enc_x, dp_pre_w, dp_pre_b, b_dp_x, n_ids, D, D);
            encode_dds(enc, dp_dds, b_dp_x, b_dp_xf16, b_dp_tmp, n_ids);
            encode_linear_f32(enc, b_dp_x, dp_proj_w, dp_proj_b, b_dp_g, n_ids, D, D);

            // 2b. 3x ConvFlow (reverse order) + Flip
            id<MTLBuffer> z_cur = b_dp_z0;
            id<MTLBuffer> z_nxt = b_dp_z1;
            int n_spline_out = 3 * dp_num_bins - 1;
            for (int f = 0; f < dp_n_flows; ++f) {
                const auto& fl = dp_flows[f];
                // h = pre(z0) + g_dp
                {
                    int dims[2] = {n_ids, D};
                    [enc setComputePipelineState:pso_dp_pre];
                    [enc setBuffer:z_cur offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:fl.pre_w atIndex:1];
                    [enc setBuffer:weights.buf offset:fl.pre_b atIndex:2];
                    [enc setBuffer:b_dp_g offset:0 atIndex:3];
                    [enc setBuffer:b_dp_h offset:0 atIndex:4];
                    [enc setBytes:dims length:sizeof(dims) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(D, n_ids, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                }
                // DDSConv on h
                encode_dds(enc, fl.dds, b_dp_h, b_dp_xf16, b_dp_tmp, n_ids);

                // proj: [T_ph, D] -> [T_ph, 29] fp32
                encode_linear_f32(enc, b_dp_h, fl.proj_w, fl.proj_b, b_dp_proj, n_ids, D, n_spline_out);

                // Inverse Rational Quadratic Spline + Flip -> z_nxt
                {
                    SplineParams sp{n_ids, dp_num_bins, dp_tail_bound, 1.0f / std::sqrt((float)D)};
                    [enc setComputePipelineState:pso_spline_flip];
                    [enc setBuffer:z_cur offset:0 atIndex:0];
                    [enc setBuffer:b_dp_proj offset:0 atIndex:1];
                    [enc setBuffer:z_nxt offset:0 atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(n_ids, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                std::swap(z_cur, z_nxt);
            }

            // 2c. ElementwiseAffine (flows.0) + ceil(exp(logw) * length_scale) -> b_dp_dur[n_ids]
            {
                DurOutParams dp{n_ids, length_scale};
                [enc setComputePipelineState:pso_affine_dur];
                [enc setBuffer:z_cur offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:dp_aff_m atIndex:1];
                [enc setBuffer:weights.buf offset:dp_aff_scale atIndex:2];
                [enc setBuffer:b_dp_dur offset:0 atIndex:3];
                [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(n_ids, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            [enc endEncoding];
            [cb1 commit];
            tfmetal::wait_until_done(cb1);
            if (prof_gpu_failed || tfmetal::cb_failed(cb1, g_last_error)) return -1;
            if (prof) fprintf(stderr, "  [prof] %-22s GPU=%.3f ms\n", "dp (dds+3flow+aff)", ([cb1 GPUEndTime] - [cb1 GPUStartTime]) * 1000.0);
            auto t1 = clk::now();

            // Read durations (tiny: n_ids * 4 bytes) and build monotonic alignment index
            const int* durs = (const int*)[b_dp_dur contents];
            int T_mel = 0;
            for (int i = 0; i < n_ids; ++i) {
                int d = durs[i];
                if (out_durations) out_durations[i] = d;
                T_mel += d;
            }
            if (T_mel < 1) T_mel = 1;
            if (!ensure_mel_buffers(T_mel)) return -1;

            int* aln_ptr = (int*)[b_aln_idx contents];
            int pos = 0;
            for (int i = 0; i < n_ids && pos < T_mel; ++i) {
                for (int k = 0; k < durs[i] && pos < T_mel; ++k) {
                    aln_ptr[pos++] = i;
                }
            }
            while (pos < T_mel) aln_ptr[pos++] = n_ids - 1;

            // Prepare z_p noise [T_mel, D]
            float* eps_ptr = (float*)[b_eps_z contents];
            if (ext_z_noise) {
                memcpy(eps_ptr, ext_z_noise, (size_t)T_mel * D * sizeof(float));
            } else if (noise_scale != 0.0f) {
                size_t tot = (size_t)T_mel * D;
                for (size_t i = 0; i < tot; ++i) eps_ptr[i] = norm(rng);
            }

            // =================================================================
            // STAGE 3: Alignment Expansion + Normalizing Flow (4x WaveNet blocks)
            // Entire Stage 3 runs in ONE SINGLE compute encoder!
            // =================================================================
            auto t2 = clk::now();
            id<MTLCommandBuffer> cb2 = [ctx.queue commandBuffer];
            enc = [cb2 computeCommandEncoder];

            // 3a. Expand m_p + eps_z * exp(logs_p) * noise_scale -> b_flow_x [T_mel, D]
            bool flow_vec4 = ((D & 7) == 0);
            {
                ExpandParams ep{T_mel, D, noise_scale};
                [enc setComputePipelineState:(flow_vec4 ? pso_expand_zp_v4 : pso_expand_zp)];
                [enc setBuffer:b_enc_stats offset:0 atIndex:0];
                [enc setBuffer:b_aln_idx offset:0 atIndex:1];
                [enc setBuffer:b_eps_z offset:0 atIndex:2];
                [enc setBuffer:b_flow_x offset:0 atIndex:3];
                [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(flow_vec4 ? (D >> 2) : D, T_mel, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }

            // 3b. 4x (Flip + ResidualCouplingLayer)
            int half_d = D / 2;
            int wn_pad = flow_wn_k / 2;
            for (int f = 0; f < flow_n_blocks; ++f) {
                const auto& fb = flow_blocks[f];
                // Reverse channels & split into x0_h, x0, x1
                {
                    int dims[2] = {T_mel, D};
                    [enc setComputePipelineState:pso_flow_split];
                    [enc setBuffer:b_flow_x offset:0 atIndex:0];
                    [enc setBuffer:b_flow_x0_h offset:0 atIndex:1];
                    [enc setBuffer:b_flow_x0 offset:0 atIndex:2];
                    [enc setBuffer:b_flow_x1 offset:0 atIndex:3];
                    [enc setBytes:dims length:sizeof(dims) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(half_d, T_mel, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                }
                // pre: [T_mel, D/2] -> h [T_mel, D] (f32 + f16)
                encode_gemm(enc, b_flow_x0_h, 0, fb.pre_w, fb.pre_b, b_flow_h, 0, T_mel, D, half_d, false);
                {
                    int n_el = T_mel * D;
                    [enc setComputePipelineState:pso_cast_f16];
                    [enc setBuffer:b_flow_h offset:0 atIndex:0];
                    [enc setBuffer:b_flow_h16 offset:0 atIndex:1];
                    [enc setBytes:&n_el length:sizeof(n_el) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(n_el, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_zero];
                    [enc setBuffer:b_flow_skip offset:0 atIndex:0];
                    [enc setBytes:&n_el length:sizeof(n_el) atIndex:1];
                    [enc dispatchThreads:MTLSizeMake((n_el + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 4x WaveNet layers
                for (int l = 0; l < flow_wn_layers; ++l) {
                    const auto& wl = fb.layers[l];
                    bool is_last = (l == flow_wn_layers - 1);
                    // in_layers: Conv1d(D -> 2*D, k=5, pad=2)
                    encode_conv1d(enc, b_flow_h16, wl.in_w, wl.in_b, b_flow_acts, T_mel, D, 2 * D, flow_wn_k, 1, wn_pad, false);
                    // gated activation: tanh * sigmoid -> b_flow_g16 [T_mel, D]
                    {
                        int gp[3] = {T_mel, D, 0};
                        [enc setComputePipelineState:(flow_vec4 ? pso_flow_gate_v4 : pso_flow_gate)];
                        [enc setBuffer:b_flow_acts offset:0 atIndex:0];
                        [enc setBuffer:b_dummy offset:0 atIndex:1];
                        [enc setBuffer:b_flow_g16 offset:0 atIndex:2];
                        [enc setBytes:gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(flow_vec4 ? (D >> 2) : D, T_mel, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                    }
                    // res_skip_layers: Conv1x1(D -> 2*D or D)
                    int rs_out_c = is_last ? D : (2 * D);
                    encode_gemm(enc, b_flow_g16, 0, wl.rs_w, wl.rs_b, b_flow_rs, 0, T_mel, rs_out_c, D, false);
                    // update h and skip_sum
                    {
                        int rsp[3] = {T_mel, D, is_last ? 1 : 0};
                        [enc setComputePipelineState:(flow_vec4 ? pso_flow_rs_v4 : pso_flow_rs)];
                        [enc setBuffer:b_flow_h offset:0 atIndex:0];
                        [enc setBuffer:b_flow_h16 offset:0 atIndex:1];
                        [enc setBuffer:b_flow_skip offset:0 atIndex:2];
                        [enc setBuffer:b_flow_skip16 offset:0 atIndex:3];
                        [enc setBuffer:b_flow_rs offset:0 atIndex:4];
                        [enc setBytes:rsp length:sizeof(rsp) atIndex:5];
                        [enc dispatchThreads:MTLSizeMake(flow_vec4 ? (D >> 2) : D, T_mel, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                    }
                }

                // post: [T_mel, D] -> m [T_mel, D/2]
                encode_gemm(enc, b_flow_skip16, 0, fb.post_w, fb.post_b, b_flow_m, 0, T_mel, half_d, D, false);

                // merge: out = [x0, x1 - m] (both f32 and f16 ready for dec.conv_pre!)
                {
                    int dims[2] = {T_mel, D};
                    [enc setComputePipelineState:(flow_vec4 ? pso_flow_merge_v4 : pso_flow_merge)];
                    [enc setBuffer:b_flow_x0 offset:0 atIndex:0];
                    [enc setBuffer:b_flow_x1 offset:0 atIndex:1];
                    [enc setBuffer:b_flow_m offset:0 atIndex:2];
                    [enc setBuffer:b_flow_x offset:0 atIndex:3];
                    [enc setBuffer:b_flow_xf16 offset:0 atIndex:4];
                    [enc setBytes:dims length:sizeof(dims) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(flow_vec4 ? (half_d >> 2) : half_d, T_mel, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                }
            }

            if (lpc > 0) {
                [enc endEncoding];
                sent_cbs.push_back(cb2); [cb2 commit];
                cb2 = nil;
                enc = nil;
            } else if (prof) {
                prof_sync("flow (4x WN)", cb2, enc);
            }
            auto t3 = clk::now();

            // =================================================================
            // STAGE 4: HiFi-GAN Vocoder (conv_pre + N upsample stages + conv_post + tanh)
            // Supports interactive 60 Hz chunking via lpc > 0 (1 commit per ResBlock / stage)!
            // =================================================================
            id<MTLCommandBuffer> cb = cb2 ? cb2 : [ctx.queue commandBuffer];
            auto ensure_enc = [&]() {
                if (!enc) enc = [cb computeCommandEncoder];
            };
            auto maybe_commit = [&]() {
                if (lpc > 0) {
                    if (enc) { [enc endEncoding]; enc = nil; }
                    sent_cbs.push_back(cb); [cb commit];
                    cb = [ctx.queue commandBuffer];
                }
            };

            // 4a. conv_pre: [T_mel, D] -> b_dec_a [T_mel, dec_c_init] -> LeakyReLU(0.1) -> b_dec_h0
            ensure_enc();
            encode_conv1d(enc, b_flow_xf16, dec_conv_pre_w, dec_conv_pre_b, b_dec_a,
                          T_mel, D, dec_c_init, dec_conv_pre_k, 1, dec_conv_pre_k / 2, false);
            {
                InormParams lp{T_mel, dec_c_init, dec_c_init, 1, 0.0f, dec_lrelu_slope};
                [enc setComputePipelineState:pso_lrelu_f16];
                [enc setBuffer:b_dec_a offset:0 atIndex:0];
                [enc setBuffer:b_dec_h0 offset:0 atIndex:1];
                [enc setBytes:&lp length:sizeof(lp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(dec_c_init, T_mel, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }

            // 4b. Upsample stages
            int cur_T = T_mel;
            for (size_t u = 0; u < dec_ups.size(); ++u) {
                const auto& up = dec_ups[u];
                int T_in = cur_T;
                int T_out = T_in * up.stride;
                int N_poly = up.k * up.c_out;

                // Zero-im2col fused polyphase ConvTranspose1d + bias + LeakyReLU(0.1)->f16 when K == 2*stride, pad == stride/2!
                // Writes f16 output into b_dec_h1 (distinct from input b_dec_h0 -> zero race!), then swaps b_dec_h0/b_dec_h1.
                if (up.k == 2 * up.stride && up.pad == up.stride / 2 && (up.c_in & 31) == 0 && (up.c_out & 31) == 0) {
                    ensure_enc();
                    id<MTLComputePipelineState> tpso = nil;
                    int bm = 64, bn = 64;
                    if (up.c_out == 32) {
                        tpso = pso_conv_t1d_128x32; bm = 128; bn = 32;
                    } else if (T_in >= 128) {
                        tpso = pso_conv_t1d_64x64;  bm = 64;  bn = 64;
                    } else {
                        tpso = pso_conv_t1d_32x64;  bm = 32;  bn = 64;
                    }
                    ConvTransposeSgParams tp{T_in, T_out, T_out, up.c_in, up.c_out, up.stride, up.pad,
                                             0 /*reflect_left_1*/, 0 /*add_src*/, 1 /*write_lrelu_f16*/, dec_lrelu_slope};
                    [enc setComputePipelineState:tpso];
                    [enc setBuffer:b_dec_h0 offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:up.w atIndex:1];
                    [enc setBuffer:weights.buf offset:up.b atIndex:2];
                    [enc setBuffer:b_dummy offset:0 atIndex:3];
                    [enc setBuffer:b_dec_a offset:0 atIndex:4];
                    [enc setBuffer:b_dec_h1 offset:0 atIndex:5];
                    [enc setBytes:&tp length:sizeof(tp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((up.c_out + bn - 1) / bn, (T_in + bm) / bm, up.stride)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    std::swap(b_dec_h0, b_dec_h1);
                } else {
                    // Fallback: ConvTranspose1d via MPSMatrixMultiplication + col2im + lrelu_f16
                    if (enc) { [enc endEncoding]; enc = nil; }
                    {
                        NSUInteger rbA = [MPSMatrixDescriptor rowBytesForColumns:up.c_in dataType:MPSDataTypeFloat16];
                        NSUInteger rbB = [MPSMatrixDescriptor rowBytesForColumns:up.c_in dataType:MPSDataTypeFloat16];
                        NSUInteger rbC = [MPSMatrixDescriptor rowBytesForColumns:N_poly dataType:MPSDataTypeFloat32];
                        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:b_dec_h0
                            descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:T_in columns:up.c_in rowBytes:rbA dataType:MPSDataTypeFloat16]];
                        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:weights.buf offset:up.w
                            descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:N_poly columns:up.c_in rowBytes:rbB dataType:MPSDataTypeFloat16]];
                        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:b_dec_poly
                            descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:T_in columns:N_poly rowBytes:rbC dataType:MPSDataTypeFloat32]];
                        MPSMatrixMultiplication* mm = get_mps_mm(T_in, N_poly, up.c_in);
                        [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
                    }

                    // Col2im -> b_dec_a [T_out, C_out] + shared LeakyReLU(0.1) -> b_dec_h0
                    ensure_enc();
                    {
                        Col2ImParams cp{T_in, T_out, T_out, up.c_out, up.k, up.stride, up.pad, 0, 0};
                        [enc setComputePipelineState:pso_col2im];
                        [enc setBuffer:b_dec_poly offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:up.b atIndex:1];
                        [enc setBuffer:b_dummy offset:0 atIndex:2];
                        [enc setBuffer:b_dec_a offset:0 atIndex:3];
                        [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(up.c_out, T_out, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

                        InormParams lp{T_out, up.c_out, pad32(up.c_out), 1, 0.0f, dec_lrelu_slope};
                        [enc setComputePipelineState:pso_lrelu_f16];
                        [enc setBuffer:b_dec_a offset:0 atIndex:0];
                        [enc setBuffer:b_dec_h0 offset:0 atIndex:1];
                        [enc setBytes:&lp length:sizeof(lp) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(pad32(up.c_out), T_out, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                    }
                }

                // Parallel MRF ResBlocks (summed into b_dec_b!)
                int C = up.c_out;
                int C_pad = pad32(C);
                int n_el = T_out * C;
                for (int k_idx = 0; k_idx < dec_n_kernels; ++k_idx) {
                    const auto& rb = dec_rbs[u * dec_n_kernels + k_idx];
                    ensure_enc();

                    if (!rb.is_rb1 && rb.steps.size() == 2 && !rb.steps[0].has_c2 && !rb.steps[1].has_c2) {
                        // FAST FUSED 2-DISPATCH RESBLOCK2: ZERO copy, ZERO lrelu, ZERO add, ZERO zero!
                        // Step 0: b_dec_rb = conv0(h0) + b_dec_a; b_dec_h1 = half(lrelu(b_dec_rb, 0.1))
                        const auto& s0 = rb.steps[0];
                        encode_conv1d_ex(enc, b_dec_h0, s0.c1_w, s0.c1_b, b_dec_rb, b_dec_a, b_dec_h1,
                                         T_out, C, C, s0.k, s0.d1, s0.p1, 2 /*CEPI_RB_SKIP_LRELU*/, dec_lrelu_slope);
                        // Step 1: b_dec_b =/+= conv1(h1) + b_dec_rb
                        const auto& s1 = rb.steps[1];
                        encode_conv1d_ex(enc, b_dec_h1, s1.c1_w, s1.c1_b, b_dec_b, b_dec_rb, nil,
                                         T_out, C, C, s1.k, s1.d1, s1.p1,
                                         (k_idx == 0) ? 4 /*CEPI_RB_SKIP_STORE*/ : 3 /*CEPI_RB_SKIP_ACC*/, 1.0f);
                    } else {
                        // General ResBlock1 / multi-step path
                        [enc setComputePipelineState:pso_copy];
                        [enc setBuffer:b_dec_a offset:0 atIndex:0];
                        [enc setBuffer:b_dec_rb offset:0 atIndex:1];
                        [enc setBytes:&n_el length:sizeof(n_el) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake((n_el + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        for (size_t s = 0; s < rb.steps.size(); ++s) {
                            const auto& st = rb.steps[s];
                            id<MTLBuffer> in_h = (s == 0) ? b_dec_h0 : b_dec_h1;
                            if (s > 0) {
                                InormParams lp{T_out, C, C_pad, 1, 0.0f, dec_lrelu_slope};
                                [enc setComputePipelineState:pso_lrelu_f16];
                                [enc setBuffer:b_dec_rb offset:0 atIndex:0];
                                [enc setBuffer:b_dec_h1 offset:0 atIndex:1];
                                [enc setBytes:&lp length:sizeof(lp) atIndex:2];
                                [enc dispatchThreads:MTLSizeMake(C_pad, T_out, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                            }
                            if (!st.has_c2) {
                                encode_conv1d(enc, in_h, st.c1_w, st.c1_b, b_dec_rb, T_out, C, C, st.k, st.d1, st.p1, true);
                            } else {
                                encode_conv1d(enc, in_h, st.c1_w, st.c1_b, b_dec_poly, T_out, C, C, st.k, st.d1, st.p1, false);
                                InormParams lp{T_out, C, C_pad, 1, 0.0f, dec_lrelu_slope};
                                [enc setComputePipelineState:pso_lrelu_f16];
                                [enc setBuffer:b_dec_poly offset:0 atIndex:0];
                                [enc setBuffer:b_dec_h1 offset:0 atIndex:1];
                                [enc setBytes:&lp length:sizeof(lp) atIndex:2];
                                [enc dispatchThreads:MTLSizeMake(C_pad, T_out, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                                encode_conv1d(enc, b_dec_h1, st.c2_w, st.c2_b, b_dec_rb, T_out, C, C, st.k, st.d2, st.p2, true);
                            }
                        }
                        [enc setComputePipelineState:(k_idx == 0 ? pso_copy : pso_add)];
                        [enc setBuffer:b_dec_rb offset:0 atIndex:0];
                        [enc setBuffer:b_dec_b offset:0 atIndex:1];
                        [enc setBytes:&n_el length:sizeof(n_el) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake((n_el + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }

                    if (lpc > 0 && u >= 1) maybe_commit();
                }

                cur_T = T_out;

                // Between upsample stages: scale(1/n_k) + LeakyReLU(0.1) -> b_dec_h0 for next ups[u+1]!
                if (prof) {
                    char tag[32]; snprintf(tag, sizeof(tag), "dec.stage_%zu (T=%d)", u, cur_T);
                    prof_sync(tag, cb, enc);
                }
                if (u + 1 < dec_ups.size()) {
                    ensure_enc();
                    ScaleLreluParams slp{n_el, 1.0f / (float)dec_n_kernels, dec_lrelu_slope};
                    [enc setComputePipelineState:pso_scale_lrelu_f16];
                    [enc setBuffer:b_dec_b offset:0 atIndex:0];
                    [enc setBuffer:b_dec_h0 offset:0 atIndex:1];
                    [enc setBytes:&slp length:sizeof(slp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((n_el + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (lpc > 0) maybe_commit();
                }
            }

            // 4c. Fused final stage: scale(1/n_k) + LeakyReLU(0.01) + conv_post(C_last->1, k=7) + tanh -> b_audio_out!
            ensure_enc();
            {
                ConvPostParams cpp{cur_T, dec_c_last, dec_conv_post_k, dec_conv_post_k / 2,
                                   1.0f / (float)dec_n_kernels, dec_post_lrelu_slope};
                [enc setComputePipelineState:pso_conv_post_tanh];
                [enc setBuffer:b_dec_b offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:dec_conv_post_w atIndex:1];
                [enc setBuffer:weights.buf offset:dec_conv_post_b atIndex:2];
                [enc setBuffer:b_audio_out offset:0 atIndex:3];
                [enc setBytes:&cpp length:sizeof(cpp) atIndex:4];
                if (dec_c_last == 32 && dec_conv_post_k <= 11) {
                    [enc dispatchThreadgroups:MTLSizeMake((cur_T + 63) / 64, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    [enc dispatchThreads:MTLSizeMake(cur_T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            [enc endEncoding];
            [cb commit];
            tfmetal::wait_until_done(cb);
            if (prof_gpu_failed || tfmetal::cb_chain_failed(cb, sent_cbs, g_last_error)) return -1;
            if (prof) fprintf(stderr, "  [prof] %-22s GPU=%.3f ms\n", "dec.conv_post_tanh", ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0);
            auto t4 = clk::now();

            last_n_samples = cur_T;
            if (out_audio && max_audio > 0) {
                int n_copy = std::min(cur_T, max_audio);
                memcpy(out_audio, [b_audio_out contents], (size_t)n_copy * sizeof(float));
            }
            if (out_ms_enc_dp) *out_ms_enc_dp = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (out_ms_flow)   *out_ms_flow   = std::chrono::duration<double, std::milli>(t3 - t2).count();
            if (out_ms_dec)    *out_ms_dec    = std::chrono::duration<double, std::milli>(t4 - t3).count();
            return cur_T;
        }
    }
};

} // namespace

extern "C" {

const char* tf_pp_last_error() {
    return g_last_error.c_str();
}

void tf_pp_destroy(void* handle);
void* tf_pp_create(const char* common_msl, const char* conv1d_msl, const char* piper_msl, const char* tfw_path) {
    @autoreleasepool {
        if (!tfw_path || tfw_path[0] == '\0') {
            g_last_error = "Invalid .tfw path";
            return nullptr;
        }
        auto* eng = new PiperEngine();
        std::string p_common = tfmetal::resolve_shader_path(common_msl, "tf_metal_common.metal", "piper");
        std::string p_conv1d = tfmetal::resolve_shader_path(conv1d_msl, "tf_metal_conv1d.metal", "piper");
        std::string p_piper  = tfmetal::resolve_shader_path(piper_msl, "tf_piper.metal", "piper");
        std::string s_common = read_text_file(p_common.c_str());
        std::string s_conv1d = read_text_file(p_conv1d.c_str());
        std::string s_piper  = read_text_file(p_piper.c_str());
        if (s_common.empty() || s_conv1d.empty() || s_piper.empty()) {
            g_last_error = "Failed to read Metal shader source files";
            delete eng;
            return nullptr;
        }
        std::string full_msl = s_common + "\n" + s_conv1d + "\n" + s_piper;
        uint64_t h = fnv1a_64(full_msl);
        char hex[32];
        snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)h);
        std::string archive_path = tfmetal::archive_cache_path(std::string("piper_") + hex + ".metallib");

        if (!tfmetal::init_context(eng->ctx, full_msl, archive_path)) {
            g_last_error = eng->ctx.last_error;
            delete eng;
            return nullptr;
        }
        if (!tfmetal::mmap_weights(eng->ctx, tfw_path, eng->weights)) {
            g_last_error = eng->ctx.last_error;
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }
        if (!eng->load_metadata(std::string(tfw_path) + ".json")) {
            tfmetal::unmap_weights(eng->weights);
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }
        if (!eng->init_pipelines()) {
            tfmetal::unmap_weights(eng->weights);
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }
        if (!eng->missing_key.empty()) {
            g_last_error = "Missing required tensor in .tfw.json: " + eng->missing_key;
            tf_pp_destroy(eng);
            return nullptr;
        }
        return eng;
    }
}

void tf_pp_destroy(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        auto* eng = (PiperEngine*)handle;
        eng->mps_mm_cache.clear();
        tfmetal::unmap_weights(eng->weights);
        tfmetal::destroy_context(eng->ctx);
        delete eng;
    }
}

int tf_pp_sample_rate(void* handle) { return handle ? ((PiperEngine*)handle)->sample_rate : 0; }
int tf_pp_hop_length(void* handle)  { return handle ? ((PiperEngine*)handle)->hop_length : 0; }
const float* tf_pp_audio_ptr(void* handle) {
    if (!handle) return nullptr;
    auto* eng = (PiperEngine*)handle;
    return eng->b_audio_out ? (const float*)[eng->b_audio_out contents] : nullptr;
}

int tf_pp_synthesize(
    void* handle,
    const int* phoneme_ids, int n_ids,
    float noise_scale, float length_scale, float noise_w,
    int speaker_id, uint64_t seed, int lpc,
    const float* ext_dp_noise, const float* ext_z_noise,
    float* out_audio, int max_audio,
    int* out_durations,
    double* out_ms_enc_dp, double* out_ms_flow, double* out_ms_dec)
{
    if (!handle) { g_last_error = "null handle"; return -1; }
    return ((PiperEngine*)handle)->synthesize(
        phoneme_ids, n_ids, noise_scale, length_scale, noise_w,
        speaker_id, seed, lpc, ext_dp_noise, ext_z_noise,
        out_audio, max_audio, out_durations,
        out_ms_enc_dp, out_ms_flow, out_ms_dec);
}

} // extern "C"
