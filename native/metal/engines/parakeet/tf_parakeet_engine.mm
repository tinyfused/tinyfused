// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Parakeet Ultra / TDT 0.6B v3 C-ABI Engine (ObjC++)
// Zero PyTorch / MLX / CoreML dependencies — macOS Metal + MetalPerformanceShaders + Foundation only.
// Architecture:
//   - Apple MPSMatrixMultiplication for FP16 encoder GEMMs (3.95+ TFLOPS, direct fp16*fp16->fp32 residual!)
//   - Batched 8-head MPS RelPos attention (T <= 1024) + O(T)-memory FlashAttention fallback (T > 1024, zero OOM!)
//   - Precomputed head-major P_cache[24][8, 1023, 128] (0.00 ms attn.pos for clips <= 41 s!)
//   - Hand-tuned simdgroup_matrix q8/q4 GEMM path when enc_quant is q8/w4ffn
//   - Vectorized char4 4-rows/SG blank-skipping GPU TDT decoder (6-8x faster than parakeet-mlx!)
//   - Persistent MTLBinaryArchive disk cache (cold startup < 100 ms)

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

struct GemmParams { int M, N, K; float scale; };
struct NormParams { int M, D; float eps; };
struct MelParams  { int n_samples, n_frames, win_len, hop_len, n_mels; float preemph; };
struct SubConvParams { int T_in, F_in, T_out, F_out, C; };
struct RelPosParams { int T, D; };
struct PosSliceParams { int Lpos, cache_len, row_off; };
struct AttnParams { int T, H, Dh; float scale; int ac_stride, bd_stride; };
struct BatchedGemmParams {
    int M, N, K;
    int a_stride, b_stride, b_mat_rows, b_row_off, c_stride;
    float alpha;
};
struct DwConvParams { int T, D; };

struct TdtState {
    int t, T, last_token, new_symbols, max_symbols, need_lstm, n_emitted, max_out, done, quant_mode;
};
struct PkTdtBf12Params {
    int layer_idx;
    int n_esc;
    float scale;
    int pad0;
};

struct LayerOffsets {
    NSUInteger norm_ff1_w, norm_ff1_b;
    NSUInteger ff1_w1, ff1_w1_s, ff1_w2, ff1_w2_s;
    NSUInteger norm_att_w, norm_att_b;
    NSUInteger attn_qkv, attn_qkv_s, attn_pos, attn_out, attn_out_s, attn_u, attn_v;
    NSUInteger norm_conv_w, norm_conv_b;
    NSUInteger conv_pw1, conv_pw1_s, conv_dw_w, conv_dw_b, conv_pw2, conv_pw2_s;
    NSUInteger norm_ff2_w, norm_ff2_b;
    NSUInteger ff2_w1, ff2_w1_s, ff2_w2, ff2_w2_s;
    NSUInteger norm_out_w, norm_out_b;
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

constexpr int kPrePosMaxT = 512;
constexpr int kPrePosLen  = 2 * kPrePosMaxT - 1; // 1023
constexpr int kMpsAttnMaxT = 1600;               // <= 128 s uses batched MPS attn; > 128 s uses O(T) FlashAttn

static uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

struct ParakeetEngine {
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;

    ~ParakeetEngine() { m4.destroy(); }
    std::vector<id<MTLCommandBuffer>> sent_cbs;  // committed earlier in the current call (same queue)
    tfmetal::MappedWeights weights;
    std::unordered_map<std::string, NSUInteger> offsets;
    std::string gpu_error;  // first GPU command-buffer failure of the current call
    int enc_qkind = 0; // 0=fp16 (MPS fast path!), 1=q8, 2=w4ffn

    NSUInteger mel_fb, hann_win;
    NSUInteger pre_c0_w, pre_c0_b, pre_c2_w, pre_c2_b, pre_c3_w, pre_c3_b;
    NSUInteger pre_c5_w, pre_c5_b, pre_c6_w, pre_c6_b, pre_out_w, pre_out_b;
    LayerOffsets layers[24];
    NSUInteger dec_embed;
    NSUInteger lstm_w_f16[2], lstm_w_q8[2], lstm_s8[2], lstm_w_q4[2], lstm_s4[2], lstm_b[2];
    NSUInteger joint_enc_w, joint_enc_b;
    NSUInteger joint_pred_f16, joint_pred_q8, joint_pred_s8, joint_pred_b;
    NSUInteger joint_out_f16, joint_out_q8, joint_out_s8, joint_out_q4, joint_out_s4, joint_out_b;

    std::unordered_map<GemmTileKey, id<MTLComputePipelineState>, GemmTileHash> gemm_psos;
    id<MTLComputePipelineState> pso_ln_f16 = nil;
    id<MTLComputePipelineState> pso_ln_inp = nil;
    id<MTLComputePipelineState> pso_cast_f16 = nil;
    id<MTLComputePipelineState> pso_mel_stft = nil;
    id<MTLComputePipelineState> pso_mel_norm = nil;
    id<MTLComputePipelineState> pso_sub_c0 = nil;
    id<MTLComputePipelineState> pso_sub_dw = nil;
    id<MTLComputePipelineState> pso_sub_tr = nil;
    id<MTLComputePipelineState> pso_rel_pos = nil;
    id<MTLComputePipelineState> pso_flash_attn = nil;
    id<MTLComputePipelineState> pso_dwconv = nil;
    id<MTLComputePipelineState> pso_silu_inp = nil;
    id<MTLComputePipelineState> pso_glu_f16 = nil;
    id<MTLComputePipelineState> pso_add_bias = nil;
    id<MTLComputePipelineState> pso_qkv_prep = nil;
    id<MTLComputePipelineState> pso_pos_heads = nil;
    id<MTLComputePipelineState> pso_pos_slice = nil;
    id<MTLComputePipelineState> pso_rel_soft = nil;
    id<MTLComputePipelineState> pso_heads_flat = nil;
    id<MTLComputePipelineState> pso_bgemm_nt = nil;
    id<MTLComputePipelineState> pso_bgemm_nn = nil;
    id<MTLComputePipelineState> pso_tdt_lstm = nil;
    id<MTLComputePipelineState> pso_tdt_lstm_bf12 = nil;
    id<MTLComputePipelineState> pso_tdt_pred = nil;
    id<MTLComputePipelineState> pso_tdt_pred_bf12 = nil;
    id<MTLComputePipelineState> pso_tdt_joint = nil;
    id<MTLComputePipelineState> pso_tdt_joint_bf12 = nil;
    id<MTLComputePipelineState> pso_tdt_sel = nil;
    id<MTLComputePipelineState> pso_pack_bf12 = nil;
    id<MTLComputePipelineState> pso_pack_bf12_s4 = nil;

    // Lazy 12-bit TDT decoder weight pools (-25% DRAM BW vs FP16, honors TF_METAL_DISABLE_BF12=1):
    //   bf12_pool    (scale=1.0):  lstm0, joint_pred (|w| < 2 with <250 CSR escapes)
    //   bf12_pool_s4 (scale=16.0): lstm1, joint_out  (|w| < 32 via exact 1/16 exponent shift -> 0 escapes!)
    tfmetal::Bf12Pool bf12_pool;
    tfmetal::Bf12Pool bf12_pool_s4;
    struct Bf12Ref { const tfmetal::Bf12Pool* pool; size_t idx; float scale; };
    std::unordered_map<NSUInteger, Bf12Ref> bf12_index;

    // Precomputed P_cache in head-major layout: [24][8, kPrePosLen, 128] (49 MB Private GPU)
    id<MTLBuffer> b_pos_cache_h = nil;

    // Pre-built MPSMatrix wrappers for static FP16 weight matrices (zero per-call alloc!)
    MPSMatrix* m_ff1_w1[24];
    MPSMatrix* m_ff1_w2[24];
    MPSMatrix* m_attn_qkv[24];
    MPSMatrix* m_attn_pos[24];
    MPSMatrix* m_attn_out[24];
    MPSMatrix* m_conv_pw1[24];
    MPSMatrix* m_conv_pw2[24];
    MPSMatrix* m_ff2_w1[24];
    MPSMatrix* m_ff2_w2[24];
    MPSMatrix* m_pre_out = nil;
    MPSMatrix* m_joint_enc = nil;

    int cap_samples = 0, cap_t_mel = 0, cap_t_enc = 0;
    id<MTLBuffer> b_audio = nil, b_mel_raw = nil, b_mel_norm = nil;
    id<MTLBuffer> b_sub_a = nil, b_sub_b = nil;
    id<MTLBuffer> b_res = nil, b_xnorm = nil, b_ff = nil;
    id<MTLBuffer> b_pos_emb = nil, b_pos_p = nil, b_pos_ph = nil;
    id<MTLBuffer> b_attn_out = nil, b_conv_dw = nil, b_enc_proj = nil;
    // Batched MPS attention workspace (only up to kMpsAttnMaxT = 1024 -> ~40 MB max!)
    int cap_mps_t = 0;
    id<MTLBuffer> b_qu = nil, b_qv = nil, b_kh = nil, b_vh = nil, b_oh = nil;
    id<MTLBuffer> b_ac = nil, b_bd = nil;

    id<MTLBuffer> b_state = nil;
    id<MTLBuffer> b_h0 = nil, b_c0 = nil, b_h1 = nil, b_c1 = nil;
    id<MTLBuffer> b_h0c = nil, b_c0c = nil, b_h1c = nil, b_c1c = nil;
    id<MTLBuffer> b_pred_proj = nil, b_logits = nil;
    id<MTLBuffer> b_out_tok = nil, b_out_frm = nil, b_out_dur = nil, b_out_conf = nil;
    int max_out_tokens = 16384;
    const char* last_decoder_precision = "unused";

    // Required tensor: a missing key is recorded and fails init (never silent offset 0).
    mutable std::string missing_key;
    NSUInteger off(const std::string& k) const { return (NSUInteger)tfmetal::tfw_require(offsets, k, missing_key); }
    NSUInteger off_opt(const std::string& k) const { return (NSUInteger)tfmetal::tfw_optional(offsets, k); }
    // Encoder quantization scales: required exactly when the manifest declares enc_quant.
    NSUInteger off_q(const std::string& k) const { return enc_qkind ? off(k) : off_opt(k); }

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
        // The simdgroup kernels and M4Gemm share these epilogue values and FP32 biases.
        if (m4.encode(enc, bX, x_off, weights.buf, w_off, weights.buf, bias_off, has_bias,
                      bOut, out_off, M, N, K, epi, scale)) return;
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

    void encode_gemm_enc(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> bX, NSUInteger x_off,
        NSUInteger w_off, NSUInteger s_off,
        id<MTLBuffer> bOut, NSUInteger out_off,
        int M, int N, int K, int epi, int qkind, float scale = 1.0f)
    {
        if (qkind == 0) {
            encode_gemm_f16(enc, bX, x_off, w_off, 0, false, bOut, out_off, M, N, K, epi, scale);
            return;
        }
        int bm, bn, tpg;
        pick_sg_tile(M, N, bm, bn, tpg);
        auto pso = get_gemm_pso(bm, bn, epi, false, qkind);
        GemmParams gp { M, N, K, scale };
        [enc setComputePipelineState:pso];
        [enc setBuffer:bX offset:x_off atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:weights.buf offset:s_off atIndex:2];
        [enc setBuffer:weights.buf offset:0 atIndex:3];
        [enc setBuffer:bOut offset:out_off atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + bn - 1) / bn), (NSUInteger)((M + bm - 1) / bm), 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)tpg, 1, 1)];
    }

    void precompute_pos_cache() {
        size_t layer_bytes = (size_t)kPrePosLen * 1024 * 2;
        // +1 layer padding so MPSMatrix offset+8*matrixBytes validation never exceeds length on layer 23
        b_pos_cache_h = [ctx.device newBufferWithLength:25 * layer_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> tmp_pe = [ctx.device newBufferWithLength:layer_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> tmp_p  = [ctx.device newBufferWithLength:layer_bytes options:MTLResourceStorageModePrivate];
        if (!b_pos_cache_h || !tmp_pe || !tmp_p) { gpu_error = "No memory for the relative positions"; return; }

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        RelPosParams rpp { kPrePosMaxT, 1024 };
        [enc setComputePipelineState:pso_rel_pos];
        [enc setBuffer:tmp_pe offset:0 atIndex:0];
        [enc setBytes:&rpp length:sizeof(rpp) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(512, (NSUInteger)kPrePosLen, 1) threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];
        MPSMatrix *mPE = nil, *mP = nil;
        MPSMatrixMultiplication* mmPos = nil;
        if (!m4.ready) {
            [enc endEncoding];
            mPE = [[MPSMatrix alloc] initWithBuffer:tmp_pe descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:kPrePosLen columns:1024 rowBytes:1024*2 dataType:MPSDataTypeFloat16]];
            mP = [[MPSMatrix alloc] initWithBuffer:tmp_p  descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:kPrePosLen columns:1024 rowBytes:1024*2 dataType:MPSDataTypeFloat16]];
            mmPos = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device transposeLeft:NO transposeRight:YES resultRows:kPrePosLen resultColumns:1024 interiorColumns:1024 alpha:1.0 beta:0.0];
        }

        RelPosParams ph_p { kPrePosLen, 1024 };
        for (int i = 0; i < 24; ++i) {
            if (m4.ready) {
                encode_gemm_f16(enc, tmp_pe, 0, layers[i].attn_pos, 0, false,
                                tmp_p, 0, kPrePosLen, 1024, 1024, tfmetal::M4_EPI_STORE);
            } else {
                [mmPos encodeToCommandBuffer:cb leftMatrix:mPE rightMatrix:m_attn_pos[i] resultMatrix:mP];
                enc = [cb computeCommandEncoder];
            }
            [enc setComputePipelineState:pso_pos_heads];
            [enc setBuffer:tmp_p offset:0 atIndex:0];
            [enc setBuffer:b_pos_cache_h offset:(NSUInteger)(i * layer_bytes) atIndex:1];
            [enc setBytes:&ph_p length:sizeof(ph_p) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(32, (NSUInteger)kPrePosLen, 8) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            if (!m4.ready) [enc endEncoding];
        }
        if (m4.ready) [enc endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        tfmetal::cb_failed(cb, gpu_error);
    }

    // False with the reason in gpu_error when one of the buffers could not be made; none of them is kept then.
    bool ensure_capacity(int n_samples, int t_mel, int t_enc) {
        tfmetal::Room room;
        if (n_samples > cap_samples) {
            cap_samples = std::max(n_samples, cap_samples * 2);
            b_audio = room.kept([ctx.device newBufferWithLength:(NSUInteger)cap_samples * 4 options:MTLResourceStorageModeShared]);
        }
        if (t_mel > cap_t_mel) {
            cap_t_mel = std::max(t_mel, cap_t_mel * 2);
            int t1 = (cap_t_mel - 1) / 2 + 1;
            b_mel_raw  = room.kept([ctx.device newBufferWithLength:(NSUInteger)cap_t_mel * 128 * 4 options:MTLResourceStorageModePrivate]);
            b_mel_norm = room.kept([ctx.device newBufferWithLength:(NSUInteger)cap_t_mel * 128 * 4 options:MTLResourceStorageModePrivate]);
            b_sub_a = room.kept([ctx.device newBufferWithLength:(NSUInteger)t1 * 64 * 256 * 2 options:MTLResourceStorageModePrivate]);
            b_sub_b = room.kept([ctx.device newBufferWithLength:(NSUInteger)t1 * 32 * 256 * 2 options:MTLResourceStorageModePrivate]);
        }
        if (t_enc > cap_t_enc) {
            cap_t_enc = std::max(t_enc, std::max(256, cap_t_enc * 2));
            size_t T = (size_t)cap_t_enc;
            size_t Lpos = 2 * T - 1;
            b_res      = room.kept([ctx.device newBufferWithLength:T * 1024 * 4 options:MTLResourceStorageModePrivate]);
            b_xnorm    = room.kept([ctx.device newBufferWithLength:T * 1024 * 2 options:MTLResourceStorageModePrivate]);
            b_ff       = room.kept([ctx.device newBufferWithLength:T * 4096 * 2 options:MTLResourceStorageModePrivate]);
            b_pos_emb  = room.kept([ctx.device newBufferWithLength:Lpos * 1024 * 2 options:MTLResourceStorageModePrivate]);
            b_pos_p    = room.kept([ctx.device newBufferWithLength:Lpos * 1024 * 2 options:MTLResourceStorageModePrivate]);
            b_pos_ph   = room.kept([ctx.device newBufferWithLength:Lpos * 1024 * 2 options:MTLResourceStorageModePrivate]);
            b_attn_out = room.kept([ctx.device newBufferWithLength:T * 1024 * 2 options:MTLResourceStorageModePrivate]);
            b_conv_dw  = room.kept([ctx.device newBufferWithLength:T * 1024 * 2 options:MTLResourceStorageModePrivate]);
            b_enc_proj = room.kept([ctx.device newBufferWithLength:T * 640 * 4 options:MTLResourceStorageModePrivate]);
        }
        int need_mps_t = (t_enc <= kMpsAttnMaxT) ? t_enc : 0;
        if (need_mps_t > cap_mps_t) {
            cap_mps_t = std::min(kMpsAttnMaxT, std::max(need_mps_t, std::max(256, cap_mps_t * 2)));
            size_t Tm = (size_t)cap_mps_t;
            NSUInteger ac_rb_max = [MPSMatrixDescriptor rowBytesForColumns:(NSUInteger)Tm dataType:MPSDataTypeFloat16];
            NSUInteger bd_rb_max = [MPSMatrixDescriptor rowBytesForColumns:(NSUInteger)(2 * Tm - 1) dataType:MPSDataTypeFloat16];
            b_qu = room.kept([ctx.device newBufferWithLength:8 * Tm * 128 * 2 options:MTLResourceStorageModePrivate]);
            b_qv = room.kept([ctx.device newBufferWithLength:8 * Tm * 128 * 2 options:MTLResourceStorageModePrivate]);
            b_kh = room.kept([ctx.device newBufferWithLength:8 * Tm * 128 * 2 options:MTLResourceStorageModePrivate]);
            b_vh = room.kept([ctx.device newBufferWithLength:8 * Tm * 128 * 2 options:MTLResourceStorageModePrivate]);
            b_oh = room.kept([ctx.device newBufferWithLength:8 * Tm * 128 * 2 options:MTLResourceStorageModePrivate]);
            b_ac = room.kept([ctx.device newBufferWithLength:8 * Tm * ac_rb_max options:MTLResourceStorageModePrivate]);
            b_bd = room.kept([ctx.device newBufferWithLength:8 * Tm * bd_rb_max options:MTLResourceStorageModePrivate]);
        }
        if (room.has_room(gpu_error)) return true;
        drop_call_buffers();
        return false;
    }

    // The next call makes them again.
    void drop_call_buffers() {
        cap_samples = cap_t_mel = cap_t_enc = cap_mps_t = 0;
        tfmetal::Room::drop({&b_audio, &b_mel_raw, &b_mel_norm, &b_sub_a, &b_sub_b, &b_res, &b_xnorm, &b_ff, &b_pos_emb, &b_pos_p, &b_pos_ph,
                             &b_attn_out, &b_conv_dw, &b_enc_proj, &b_qu, &b_qv, &b_kh, &b_vh, &b_oh, &b_ac, &b_bd});
    }

    void encode_mel_and_encoder(
        const float* audio, int n_samples,
        int& out_t_mel, int& out_t_enc,
        int max_layer, int layers_per_commit,
        double* ms_mel_enc = nullptr)
    {
        sent_cbs.clear();  // intermediate commits of this call, checked by cb_chain_failed
        auto t0 = std::chrono::steady_clock::now();
        int n_pad = n_samples + 512;
        int t_mel = (n_pad - 400 + 160) / 160;
        int t1 = (t_mel - 1) / 2 + 1;
        int t2 = (t1 - 1) / 2 + 1;
        int t3 = (t2 - 1) / 2 + 1;
        out_t_mel = t_mel;
        out_t_enc = t3;

        if (!ensure_capacity(n_samples, t_mel, t3)) return;
        memcpy(b_audio.contents, audio, (size_t)n_samples * sizeof(float));

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Mel
        MelParams mp { n_samples, t_mel, 400, 160, 128, 0.97f };
        [enc setComputePipelineState:pso_mel_stft];
        [enc setBuffer:b_audio offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:hann_win atIndex:1];
        [enc setBuffer:weights.buf offset:mel_fb atIndex:2];
        [enc setBuffer:b_mel_raw offset:0 atIndex:3];
        [enc setBytes:&mp length:sizeof(mp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t_mel, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_mel_norm];
        [enc setBuffer:b_mel_raw offset:0 atIndex:0];
        [enc setBuffer:b_mel_norm offset:0 atIndex:1];
        [enc setBytes:&mp length:sizeof(mp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 2. Subsampling 8x
        SubConvParams sp0 { t_mel, 128, t1, 64, 256 };
        [enc setComputePipelineState:pso_sub_c0];
        [enc setBuffer:b_mel_norm offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:pre_c0_w atIndex:1];
        [enc setBuffer:weights.buf offset:pre_c0_b atIndex:2];
        [enc setBuffer:b_sub_a offset:0 atIndex:3];
        [enc setBytes:&sp0 length:sizeof(sp0) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(256, 64, (NSUInteger)t1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        SubConvParams sp1 { t1, 64, t2, 32, 256 };
        [enc setComputePipelineState:pso_sub_dw];
        [enc setBuffer:b_sub_a offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:pre_c2_w atIndex:1];
        [enc setBuffer:weights.buf offset:pre_c2_b atIndex:2];
        [enc setBuffer:b_sub_b offset:0 atIndex:3];
        [enc setBytes:&sp1 length:sizeof(sp1) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(256, 32, (NSUInteger)t2) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        encode_gemm_f16(enc, b_sub_b, 0, pre_c3_w, pre_c3_b, true, b_sub_a, 0, t2 * 32, 256, 256, 6);

        SubConvParams sp2 { t2, 32, t3, 16, 256 };
        [enc setComputePipelineState:pso_sub_dw];
        [enc setBuffer:b_sub_a offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:pre_c5_w atIndex:1];
        [enc setBuffer:weights.buf offset:pre_c5_b atIndex:2];
        [enc setBuffer:b_sub_b offset:0 atIndex:3];
        [enc setBytes:&sp2 length:sizeof(sp2) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(256, 16, (NSUInteger)t3) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        encode_gemm_f16(enc, b_sub_b, 0, pre_c6_w, pre_c6_b, true, b_sub_a, 0, t3 * 16, 256, 256, 6);

        [enc setComputePipelineState:pso_sub_tr];
        [enc setBuffer:b_sub_a offset:0 atIndex:0];
        [enc setBuffer:b_ff offset:0 atIndex:1];
        [enc setBytes:&sp2 length:sizeof(sp2) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(256, 16, (NSUInteger)t3) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        encode_gemm_f16(enc, b_ff, 0, pre_out_w, pre_out_b, true, b_res, 0, t3, 1024, 4096, 5);

        bool use_pos_cache = (t3 <= kPrePosMaxT);
        bool use_mps_attn  = (t3 <= kMpsAttnMaxT);
        bool use_single_enc = m4.ready || enc_qkind != 0;
        int Lpos = 2 * t3 - 1;
        if (!use_pos_cache) {
            RelPosParams rpp { t3, 1024 };
            [enc setComputePipelineState:pso_rel_pos];
            [enc setBuffer:b_pos_emb offset:0 atIndex:0];
            [enc setBytes:&rpp length:sizeof(rpp) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(512, (NSUInteger)Lpos, 1) threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];
        }

        NormParams np { t3, 1024, 1e-5f };
        DwConvParams dcp { t3, 1024 };
        size_t pos_layer_bytes = (size_t)kPrePosLen * 1024 * 2;
        int n_run = std::min(max_layer, 24);

        if (use_single_enc) {
            // Single-encoder Metal 4 FP16 and simdgroup quantized projections.
            int q_ffn  = (enc_qkind == 2) ? 2 : enc_qkind;
            int q_attn = (enc_qkind == 0) ? 0 : 1;
            int ac_stride = (t3 + 3) & ~3;
            int bd_stride = Lpos;
            float attn_scale = 1.0f / sqrtf(128.0f);
            AttnParams ap { t3, 8, 128, attn_scale, ac_stride, bd_stride };

            id<MTLCommandBuffer> prev_cb = nil;
            auto commit_chunk = [&]() {
                [enc endEncoding];
                sent_cbs.push_back(cb);
                [cb commit];
                // Bound queued accelerator work in the interactive FP16 path.
                if (m4.ready && enc_qkind == 0 && prev_cb) tfmetal::wait_until_done(prev_cb);
                prev_cb = cb;
                cb = [ctx.queue commandBuffer];
                enc = [cb computeCommandEncoder];
            };
            if (m4.ready && enc_qkind == 0 && layers_per_commit > 0) commit_chunk();

            for (int i = 0; i < n_run; ++i) {
                const auto& L = layers[i];

                // FFN 1 (fused LN + SiLU + 0.5*res)
                [enc setComputePipelineState:pso_ln_f16];
                [enc setBuffer:b_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:L.norm_ff1_w atIndex:1];
                [enc setBuffer:weights.buf offset:L.norm_ff1_b atIndex:2];
                [enc setBuffer:b_xnorm offset:0 atIndex:3];
                [enc setBytes:&np length:sizeof(np) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_gemm_enc(enc, b_xnorm, 0, L.ff1_w1, L.ff1_w1_s, b_ff, 0, t3, 4096, 1024, 1, q_ffn);
                encode_gemm_enc(enc, b_ff, 0, L.ff1_w2, L.ff1_w2_s, b_res, 0, t3, 1024, 4096, 4, q_ffn, 0.5f);

                // Self-Attention (LN + QKV + 1-encoder Batched simdgroup_matrix RelPos Attn + Out residual)
                [enc setComputePipelineState:pso_ln_f16];
                [enc setBuffer:b_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:L.norm_att_w atIndex:1];
                [enc setBuffer:weights.buf offset:L.norm_att_b atIndex:2];
                [enc setBuffer:b_xnorm offset:0 atIndex:3];
                [enc setBytes:&np length:sizeof(np) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_gemm_enc(enc, b_xnorm, 0, L.attn_qkv, L.attn_qkv_s, b_ff, 0, t3, 3072, 1024, 0, q_attn);

                if (use_mps_attn) {
                    if (!use_pos_cache) {
                        encode_gemm_f16(enc, b_pos_emb, 0, L.attn_pos, 0, false, b_pos_p, 0, Lpos, 1024, 1024, 0);
                        RelPosParams ph_p { Lpos, 1024 };
                        [enc setComputePipelineState:pso_pos_heads];
                        [enc setBuffer:b_pos_p offset:0 atIndex:0];
                        [enc setBuffer:b_pos_ph offset:0 atIndex:1];
                        [enc setBytes:&ph_p length:sizeof(ph_p) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(32, (NSUInteger)Lpos, 8) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    }

                    [enc setComputePipelineState:pso_qkv_prep];
                    [enc setBuffer:b_ff offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.attn_u atIndex:1];
                    [enc setBuffer:weights.buf offset:L.attn_v atIndex:2];
                    [enc setBuffer:b_qu offset:0 atIndex:3];
                    [enc setBuffer:b_qv offset:0 atIndex:4];
                    [enc setBuffer:b_kh offset:0 atIndex:5];
                    [enc setBuffer:b_vh offset:0 atIndex:6];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                    [enc dispatchThreads:MTLSizeMake(32, (NSUInteger)t3, 8) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                    // AC = scale * Qu @ Kh^T
                    BatchedGemmParams gp_ac { t3, t3, 128, 128, 128, t3, 0, ac_stride, attn_scale };
                    [enc setComputePipelineState:pso_bgemm_nt];
                    [enc setBuffer:b_qu offset:0 atIndex:0];
                    [enc setBuffer:b_kh offset:0 atIndex:1];
                    [enc setBuffer:b_ac offset:0 atIndex:2];
                    [enc setBytes:&gp_ac length:sizeof(gp_ac) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((t3 + 31) / 32), (NSUInteger)((t3 + 31) / 32), 8)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    // BD = scale * Qv @ Ph^T (reads b_pos_cache_h DIRECTLY with zero copy!)
                    BatchedGemmParams gp_bd {
                        t3, Lpos, 128, 128, 128,
                        use_pos_cache ? kPrePosLen : Lpos,
                        use_pos_cache ? (kPrePosMaxT - t3) : 0,
                        bd_stride, attn_scale
                    };
                    [enc setBuffer:b_qv offset:0 atIndex:0];
                    if (use_pos_cache) [enc setBuffer:b_pos_cache_h offset:(NSUInteger)(i * pos_layer_bytes) atIndex:1];
                    else               [enc setBuffer:b_pos_ph offset:0 atIndex:1];
                    [enc setBuffer:b_bd offset:0 atIndex:2];
                    [enc setBytes:&gp_bd length:sizeof(gp_bd) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((Lpos + 31) / 32), (NSUInteger)((t3 + 31) / 32), 8)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    // Fused RelShift + Softmax + padding zero
                    [enc setComputePipelineState:pso_rel_soft];
                    [enc setBuffer:b_ac offset:0 atIndex:0];
                    [enc setBuffer:b_bd offset:0 atIndex:1];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    // AV -> flat b_attn_out[T, 1024] directly!
                    BatchedGemmParams gp_av { t3, 128, t3, ac_stride, 128, t3, 0, 1024, 1.0f };
                    [enc setComputePipelineState:pso_bgemm_nn];
                    [enc setBuffer:b_ac offset:0 atIndex:0];
                    [enc setBuffer:b_vh offset:0 atIndex:1];
                    [enc setBuffer:b_attn_out offset:0 atIndex:2];
                    [enc setBytes:&gp_av length:sizeof(gp_av) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(4, (NSUInteger)((t3 + 31) / 32), 8)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    encode_gemm_f16(enc, b_pos_emb, 0, L.attn_pos, 0, false, b_pos_p, 0, Lpos, 1024, 1024, 0);
                    [enc setComputePipelineState:pso_flash_attn];
                    [enc setBuffer:b_ff offset:0 atIndex:0];
                    [enc setBuffer:b_pos_p offset:0 atIndex:1];
                    [enc setBuffer:weights.buf offset:L.attn_u atIndex:2];
                    [enc setBuffer:weights.buf offset:L.attn_v atIndex:3];
                    [enc setBuffer:b_attn_out offset:0 atIndex:4];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((t3 + 31) / 32), 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                encode_gemm_enc(enc, b_attn_out, 0, L.attn_out, L.attn_out_s, b_res, 0, t3, 1024, 1024, 4, q_attn, 1.0f);

                // Convolution Module (fused LN + PW1-GLU + DWConv-BN-SiLU + PW2 residual)
                [enc setComputePipelineState:pso_ln_f16];
                [enc setBuffer:b_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:L.norm_conv_w atIndex:1];
                [enc setBuffer:weights.buf offset:L.norm_conv_b atIndex:2];
                [enc setBuffer:b_xnorm offset:0 atIndex:3];
                [enc setBytes:&np length:sizeof(np) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_gemm_enc(enc, b_xnorm, 0, L.conv_pw1, L.conv_pw1_s, b_attn_out, 0, t3, 1024, 1024, 2, q_attn);

                [enc setComputePipelineState:pso_dwconv];
                [enc setBuffer:b_attn_out offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:L.conv_dw_w atIndex:1];
                [enc setBuffer:weights.buf offset:L.conv_dw_b atIndex:2];
                [enc setBuffer:b_conv_dw offset:0 atIndex:3];
                [enc setBytes:&dcp length:sizeof(dcp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(1024, (NSUInteger)t3, 1) threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];

                encode_gemm_enc(enc, b_conv_dw, 0, L.conv_pw2, L.conv_pw2_s, b_res, 0, t3, 1024, 1024, 4, q_attn, 1.0f);

                // FFN 2 + norm_out (fused LN + SiLU + 0.5*res + LN_inplace)
                [enc setComputePipelineState:pso_ln_f16];
                [enc setBuffer:b_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:L.norm_ff2_w atIndex:1];
                [enc setBuffer:weights.buf offset:L.norm_ff2_b atIndex:2];
                [enc setBuffer:b_xnorm offset:0 atIndex:3];
                [enc setBytes:&np length:sizeof(np) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_gemm_enc(enc, b_xnorm, 0, L.ff2_w1, L.ff2_w1_s, b_ff, 0, t3, 4096, 1024, 1, q_ffn);
                encode_gemm_enc(enc, b_ff, 0, L.ff2_w2, L.ff2_w2_s, b_res, 0, t3, 1024, 4096, 4, q_ffn, 0.5f);

                [enc setComputePipelineState:pso_ln_inp];
                [enc setBuffer:b_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:L.norm_out_w atIndex:1];
                [enc setBuffer:weights.buf offset:L.norm_out_b atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (layers_per_commit > 0 && ((i + 1) % layers_per_commit == 0) && (i + 1 < n_run)) {
                    commit_chunk();
                }
            }

            if (n_run == 24) {
                int n_el = t3 * 1024;
                [enc setComputePipelineState:pso_cast_f16];
                [enc setBuffer:b_res offset:0 atIndex:0];
                [enc setBuffer:b_xnorm offset:0 atIndex:1];
                [enc setBytes:&n_el length:sizeof(n_el) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)n_el, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_gemm_f16(enc, b_xnorm, 0, joint_enc_w, joint_enc_b, true, b_enc_proj, 0, t3, 640, 1024, 5);
            }
            [enc endEncoding];
            [cb commit];
            tfmetal::wait_until_done(cb);
            tfmetal::cb_chain_failed(cb, sent_cbs, gpu_error);
            if (ms_mel_enc) {
                *ms_mel_enc = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            return;
        }
        [enc endEncoding];

        // Lightweight MPSMatrix wrappers & ops for this utterance's T = t3
        auto dev = ctx.device;
        MPSMatrix* mXnorm  = [[MPSMatrix alloc] initWithBuffer:b_xnorm descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:1024 rowBytes:1024*2 dataType:MPSDataTypeFloat16]];
        MPSMatrix* mFF     = [[MPSMatrix alloc] initWithBuffer:b_ff    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:4096 rowBytes:4096*2 dataType:MPSDataTypeFloat16]];
        MPSMatrix* mQKV    = [[MPSMatrix alloc] initWithBuffer:b_ff    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:3072 rowBytes:3072*2 dataType:MPSDataTypeFloat16]];
        MPSMatrix* mPW1    = [[MPSMatrix alloc] initWithBuffer:b_ff    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:2048 rowBytes:2048*2 dataType:MPSDataTypeFloat16]];
        MPSMatrix* mAttnO  = [[MPSMatrix alloc] initWithBuffer:b_attn_out descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:1024 rowBytes:1024*2 dataType:MPSDataTypeFloat16]];
        MPSMatrix* mConvDW = [[MPSMatrix alloc] initWithBuffer:b_conv_dw  descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:1024 rowBytes:1024*2 dataType:MPSDataTypeFloat16]];
        MPSMatrix* mRes    = [[MPSMatrix alloc] initWithBuffer:b_res   descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:1024 rowBytes:1024*4 dataType:MPSDataTypeFloat32]];
        MPSMatrix* mEncP   = [[MPSMatrix alloc] initWithBuffer:b_enc_proj descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:640 rowBytes:640*4 dataType:MPSDataTypeFloat32]];

        MPSMatrixMultiplication* mmFF1  = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:4096 interiorColumns:1024 alpha:1.0 beta:0.0];
        MPSMatrixMultiplication* mmFF2  = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:1024 interiorColumns:4096 alpha:0.5 beta:1.0];
        MPSMatrixMultiplication* mmQKV  = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:3072 interiorColumns:1024 alpha:1.0 beta:0.0];
        MPSMatrixMultiplication* mmPW1  = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:2048 interiorColumns:1024 alpha:1.0 beta:0.0];
        MPSMatrixMultiplication* mmRes1 = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:1024 interiorColumns:1024 alpha:1.0 beta:1.0];
        MPSMatrixMultiplication* mmEncP = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:640  interiorColumns:1024 alpha:1.0 beta:0.0];

        // Dynamic pos MPS op if T > 512
        MPSMatrix* mPosEmb = nil;
        MPSMatrix* mPosP   = nil;
        MPSMatrixMultiplication* mmPosDyn = nil;
        if (!use_pos_cache) {
            mPosEmb  = [[MPSMatrix alloc] initWithBuffer:b_pos_emb descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)Lpos columns:1024 rowBytes:1024*2 dataType:MPSDataTypeFloat16]];
            mPosP    = [[MPSMatrix alloc] initWithBuffer:b_pos_p   descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)Lpos columns:1024 rowBytes:1024*2 dataType:MPSDataTypeFloat16]];
            mmPosDyn = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)Lpos resultColumns:1024 interiorColumns:1024 alpha:1.0 beta:0.0];
        }

        // Adaptive RelPos Attention:
        //   - T <= 512 (<=41s): 1-encoder simdgroup_matrix batched GEMM (zero MPS switches, direct P_cache read!)
        //   - 512 < T <= 1600 (41s..128s): MPS batched 8-head GEMM (full 4 TFLOPS on large T!)
        //   - T > 1600 (>128s, e.g. 305s unchunked): O(T)-memory FlashAttention (zero OOM!)
        bool use_sg_batched_attn = use_mps_attn && (t3 <= kPrePosMaxT);
        bool use_mps_batched_attn = use_mps_attn && (t3 > kPrePosMaxT);
        int ac_stride = (t3 + 3) & ~3;
        int bd_stride = Lpos;
        float attn_scale = 1.0f / sqrtf(128.0f);

        MPSMatrix *mQu = nil, *mQv = nil, *mKh = nil, *mVh = nil, *mOh = nil, *mAC = nil, *mBD = nil, *mPhDyn = nil;
        MPSMatrixMultiplication *mmAC = nil, *mmBD = nil, *mmAV = nil;
        if (use_mps_batched_attn) {
            size_t head_tb = (size_t)t3 * 128 * 2;
            NSUInteger ac_rb = [MPSMatrixDescriptor rowBytesForColumns:(NSUInteger)t3 dataType:MPSDataTypeFloat16];
            NSUInteger bd_rb = [MPSMatrixDescriptor rowBytesForColumns:(NSUInteger)Lpos dataType:MPSDataTypeFloat16];
            ac_stride = (int)(ac_rb / 2);
            bd_stride = (int)(bd_rb / 2);
            MPSMatrixDescriptor* dHead = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:128 matrices:8 rowBytes:128*2 matrixBytes:head_tb dataType:MPSDataTypeFloat16];
            mQu = [[MPSMatrix alloc] initWithBuffer:b_qu descriptor:dHead];
            mQv = [[MPSMatrix alloc] initWithBuffer:b_qv descriptor:dHead];
            mKh = [[MPSMatrix alloc] initWithBuffer:b_kh descriptor:dHead];
            mVh = [[MPSMatrix alloc] initWithBuffer:b_vh descriptor:dHead];
            mOh = [[MPSMatrix alloc] initWithBuffer:b_oh descriptor:dHead];
            mAC = [[MPSMatrix alloc] initWithBuffer:b_ac descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:(NSUInteger)t3 matrices:8 rowBytes:ac_rb matrixBytes:(NSUInteger)t3*ac_rb dataType:MPSDataTypeFloat16]];
            mBD = [[MPSMatrix alloc] initWithBuffer:b_bd descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:(NSUInteger)Lpos matrices:8 rowBytes:bd_rb matrixBytes:(NSUInteger)t3*bd_rb dataType:MPSDataTypeFloat16]];
            mPhDyn = [[MPSMatrix alloc] initWithBuffer:b_pos_ph descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)Lpos columns:128 matrices:8 rowBytes:128*2 matrixBytes:(NSUInteger)Lpos*128*2 dataType:MPSDataTypeFloat16]];
            double asc = 1.0 / sqrt(128.0);
            mmAC = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:(NSUInteger)t3   interiorColumns:128 alpha:asc beta:0.0];
            mmBD = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:(NSUInteger)Lpos interiorColumns:128 alpha:asc beta:0.0];
            mmAV = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:NO  resultRows:(NSUInteger)t3 resultColumns:128              interiorColumns:(NSUInteger)t3 alpha:1.0 beta:0.0];
            mmAC.batchSize = 8; mmBD.batchSize = 8; mmAV.batchSize = 8;
        }
        AttnParams ap { t3, 8, 128, attn_scale, ac_stride, bd_stride };
        int n4_ff = (t3 * 4096) / 4;

        for (int i = 0; i < n_run; ++i) {
            const auto& L = layers[i];

            // --- FFN 1 ---
            if (i == 0 || (layers_per_commit > 0 && (i % layers_per_commit == 0))) {
                enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_ln_f16];
                [enc setBuffer:b_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:L.norm_ff1_w atIndex:1];
                [enc setBuffer:weights.buf offset:L.norm_ff1_b atIndex:2];
                [enc setBuffer:b_xnorm offset:0 atIndex:3];
                [enc setBytes:&np length:sizeof(np) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }

            [mmFF1 encodeToCommandBuffer:cb leftMatrix:mXnorm rightMatrix:m_ff1_w1[i] resultMatrix:mFF];

            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_silu_inp];
            [enc setBuffer:b_ff offset:0 atIndex:0];
            [enc setBytes:&n4_ff length:sizeof(int) atIndex:1];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n4_ff, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];

            [mmFF2 encodeToCommandBuffer:cb leftMatrix:mFF rightMatrix:m_ff1_w2[i] resultMatrix:mRes];

            // --- Self-Attention ---
            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_ln_f16];
            [enc setBuffer:b_res offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:L.norm_att_w atIndex:1];
            [enc setBuffer:weights.buf offset:L.norm_att_b atIndex:2];
            [enc setBuffer:b_xnorm offset:0 atIndex:3];
            [enc setBytes:&np length:sizeof(np) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];

            [mmQKV encodeToCommandBuffer:cb leftMatrix:mXnorm rightMatrix:m_attn_qkv[i] resultMatrix:mQKV];

            if (use_sg_batched_attn) {
                // T <= 512: ALL 5 attention steps in ONE compute encoder (zero MPS switches, direct P_cache read, direct flat output!)
                enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_qkv_prep];
                [enc setBuffer:b_ff offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:L.attn_u atIndex:1];
                [enc setBuffer:weights.buf offset:L.attn_v atIndex:2];
                [enc setBuffer:b_qu offset:0 atIndex:3];
                [enc setBuffer:b_qv offset:0 atIndex:4];
                [enc setBuffer:b_kh offset:0 atIndex:5];
                [enc setBuffer:b_vh offset:0 atIndex:6];
                [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                [enc dispatchThreads:MTLSizeMake(32, (NSUInteger)t3, 8) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                BatchedGemmParams gp_ac { t3, t3, 128, 128, 128, t3, 0, ac_stride, attn_scale };
                [enc setComputePipelineState:pso_bgemm_nt];
                [enc setBuffer:b_qu offset:0 atIndex:0];
                [enc setBuffer:b_kh offset:0 atIndex:1];
                [enc setBuffer:b_ac offset:0 atIndex:2];
                [enc setBytes:&gp_ac length:sizeof(gp_ac) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((t3 + 31) / 32), (NSUInteger)((t3 + 31) / 32), 8)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                BatchedGemmParams gp_bd { t3, Lpos, 128, 128, 128, kPrePosLen, kPrePosMaxT - t3, bd_stride, attn_scale };
                [enc setBuffer:b_qv offset:0 atIndex:0];
                [enc setBuffer:b_pos_cache_h offset:(NSUInteger)(i * pos_layer_bytes) atIndex:1];
                [enc setBuffer:b_bd offset:0 atIndex:2];
                [enc setBytes:&gp_bd length:sizeof(gp_bd) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((Lpos + 31) / 32), (NSUInteger)((t3 + 31) / 32), 8)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_rel_soft];
                [enc setBuffer:b_ac offset:0 atIndex:0];
                [enc setBuffer:b_bd offset:0 atIndex:1];
                [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                BatchedGemmParams gp_av { t3, 128, t3, ac_stride, 128, t3, 0, 1024, 1.0f };
                [enc setComputePipelineState:pso_bgemm_nn];
                [enc setBuffer:b_ac offset:0 atIndex:0];
                [enc setBuffer:b_vh offset:0 atIndex:1];
                [enc setBuffer:b_attn_out offset:0 atIndex:2];
                [enc setBytes:&gp_av length:sizeof(gp_av) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(4, (NSUInteger)((t3 + 31) / 32), 8)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
            } else if (use_mps_batched_attn) {
                // 512 < T <= 1600: MPS batched 8-head GEMMs (4 TFLOPS on long audio!)
                [mmPosDyn encodeToCommandBuffer:cb leftMatrix:mPosEmb rightMatrix:m_attn_pos[i] resultMatrix:mPosP];
                enc = [cb computeCommandEncoder];
                RelPosParams ph_p { Lpos, 1024 };
                [enc setComputePipelineState:pso_pos_heads];
                [enc setBuffer:b_pos_p offset:0 atIndex:0];
                [enc setBuffer:b_pos_ph offset:0 atIndex:1];
                [enc setBytes:&ph_p length:sizeof(ph_p) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(32, (NSUInteger)Lpos, 8) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                [enc setComputePipelineState:pso_qkv_prep];
                [enc setBuffer:b_ff offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:L.attn_u atIndex:1];
                [enc setBuffer:weights.buf offset:L.attn_v atIndex:2];
                [enc setBuffer:b_qu offset:0 atIndex:3];
                [enc setBuffer:b_qv offset:0 atIndex:4];
                [enc setBuffer:b_kh offset:0 atIndex:5];
                [enc setBuffer:b_vh offset:0 atIndex:6];
                [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                [enc dispatchThreads:MTLSizeMake(32, (NSUInteger)t3, 8) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [enc endEncoding];

                [mmAC encodeToCommandBuffer:cb leftMatrix:mQu rightMatrix:mKh resultMatrix:mAC];
                [mmBD encodeToCommandBuffer:cb leftMatrix:mQv rightMatrix:mPhDyn resultMatrix:mBD];

                enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_rel_soft];
                [enc setBuffer:b_ac offset:0 atIndex:0];
                [enc setBuffer:b_bd offset:0 atIndex:1];
                [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];

                [mmAV encodeToCommandBuffer:cb leftMatrix:mAC rightMatrix:mVh resultMatrix:mOh];

                enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_heads_flat];
                [enc setBuffer:b_oh offset:0 atIndex:0];
                [enc setBuffer:b_attn_out offset:0 atIndex:1];
                [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(32, (NSUInteger)t3, 8) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [enc endEncoding];
            } else {
                // O(T)-memory FlashAttention fallback for ultra-long audio (>128s, e.g. 305s unchunked)
                [mmPosDyn encodeToCommandBuffer:cb leftMatrix:mPosEmb rightMatrix:m_attn_pos[i] resultMatrix:mPosP];
                enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_flash_attn];
                [enc setBuffer:b_ff offset:0 atIndex:0];
                [enc setBuffer:b_pos_p offset:0 atIndex:1];
                [enc setBuffer:weights.buf offset:L.attn_u atIndex:2];
                [enc setBuffer:weights.buf offset:L.attn_v atIndex:3];
                [enc setBuffer:b_attn_out offset:0 atIndex:4];
                [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((t3 + 31) / 32), 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
            }

            [mmRes1 encodeToCommandBuffer:cb leftMatrix:mAttnO rightMatrix:m_attn_out[i] resultMatrix:mRes];

            // --- Convolution Module ---
            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_ln_f16];
            [enc setBuffer:b_res offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:L.norm_conv_w atIndex:1];
            [enc setBuffer:weights.buf offset:L.norm_conv_b atIndex:2];
            [enc setBuffer:b_xnorm offset:0 atIndex:3];
            [enc setBytes:&np length:sizeof(np) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];

            [mmPW1 encodeToCommandBuffer:cb leftMatrix:mXnorm rightMatrix:m_conv_pw1[i] resultMatrix:mPW1];

            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_glu_f16];
            [enc setBuffer:b_ff offset:0 atIndex:0];
            [enc setBuffer:b_attn_out offset:0 atIndex:1];
            [enc setBytes:&dcp length:sizeof(dcp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(256, (NSUInteger)t3, 1) threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];

            [enc setComputePipelineState:pso_dwconv];
            [enc setBuffer:b_attn_out offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:L.conv_dw_w atIndex:1];
            [enc setBuffer:weights.buf offset:L.conv_dw_b atIndex:2];
            [enc setBuffer:b_conv_dw offset:0 atIndex:3];
            [enc setBytes:&dcp length:sizeof(dcp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(1024, (NSUInteger)t3, 1) threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];
            [enc endEncoding];

            [mmRes1 encodeToCommandBuffer:cb leftMatrix:mConvDW rightMatrix:m_conv_pw2[i] resultMatrix:mRes];

            // --- FFN 2 + norm_out (+ fuse next layer's norm_ff1 in the SAME encoder!) ---
            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_ln_f16];
            [enc setBuffer:b_res offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:L.norm_ff2_w atIndex:1];
            [enc setBuffer:weights.buf offset:L.norm_ff2_b atIndex:2];
            [enc setBuffer:b_xnorm offset:0 atIndex:3];
            [enc setBytes:&np length:sizeof(np) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];

            [mmFF1 encodeToCommandBuffer:cb leftMatrix:mXnorm rightMatrix:m_ff2_w1[i] resultMatrix:mFF];

            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_silu_inp];
            [enc setBuffer:b_ff offset:0 atIndex:0];
            [enc setBytes:&n4_ff length:sizeof(int) atIndex:1];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n4_ff, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];

            [mmFF2 encodeToCommandBuffer:cb leftMatrix:mFF rightMatrix:m_ff2_w2[i] resultMatrix:mRes];

            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_ln_inp];
            [enc setBuffer:b_res offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:L.norm_out_w atIndex:1];
            [enc setBuffer:weights.buf offset:L.norm_out_b atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            bool split_commit = (layers_per_commit > 0 && ((i + 1) % layers_per_commit == 0) && (i + 1 < n_run));
            if (!split_commit && (i + 1 < n_run)) {
                const auto& Lnext = layers[i + 1];
                [enc setComputePipelineState:pso_ln_f16];
                [enc setBuffer:b_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:Lnext.norm_ff1_w atIndex:1];
                [enc setBuffer:weights.buf offset:Lnext.norm_ff1_b atIndex:2];
                [enc setBuffer:b_xnorm offset:0 atIndex:3];
                [enc setBytes:&np length:sizeof(np) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];

            if (split_commit) {
                sent_cbs.push_back(cb); [cb commit];
                cb = [ctx.queue commandBuffer];
            }
        }

        if (n_run == 24) {
            enc = [cb computeCommandEncoder];
            int n_el = t3 * 1024;
            [enc setComputePipelineState:pso_cast_f16];
            [enc setBuffer:b_res offset:0 atIndex:0];
            [enc setBuffer:b_xnorm offset:0 atIndex:1];
            [enc setBytes:&n_el length:sizeof(n_el) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_el, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];

            [mmEncP encodeToCommandBuffer:cb leftMatrix:mXnorm rightMatrix:m_joint_enc resultMatrix:mEncP];

            enc = [cb computeCommandEncoder];
            NormParams bp { t3, 640, 0.0f };
            [enc setComputePipelineState:pso_add_bias];
            [enc setBuffer:b_enc_proj offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:joint_enc_b atIndex:1];
            [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(640, (NSUInteger)t3, 1) threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];
            [enc endEncoding];
        }

        [cb commit];
        tfmetal::wait_until_done(cb);
        tfmetal::cb_chain_failed(cb, sent_cbs, gpu_error);
        if (ms_mel_enc) {
            *ms_mel_enc = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    }

    void ensure_bf12_packed() {
        if (bf12_pool.ready) return;
        std::vector<tfmetal::Bf12Spec> specs_s0, specs_s4;
        auto add0 = [&](NSUInteger src_off, int N, int K) {
            if (src_off == 0 || bf12_index.count(src_off)) return;
            bf12_index[src_off] = { &bf12_pool, specs_s0.size(), 1.0f };
            specs_s0.push_back({ src_off, N, K });
        };
        auto add4 = [&](NSUInteger src_off, int N, int K) {
            if (src_off == 0 || bf12_index.count(src_off)) return;
            bf12_index[src_off] = { &bf12_pool_s4, specs_s4.size(), 16.0f };
            specs_s4.push_back({ src_off, N, K });
        };
        add0(lstm_w_f16[0],  2560, 1280);
        add0(joint_pred_f16,  640,  640);
        add4(lstm_w_f16[1],  2560, 1280);
        add4(joint_out_f16,  8198,  640);

        bool ok0 = specs_s0.empty() || tfmetal::pack_bf12_pool(ctx, pso_pack_bf12, weights.buf, specs_s0, tfmetal::Bf12Policy::Rounded, bf12_pool);
        bool ok4 = specs_s4.empty() || tfmetal::pack_bf12_pool(ctx, pso_pack_bf12_s4, weights.buf, specs_s4, tfmetal::Bf12Policy::Rounded, bf12_pool_s4);
        if (!ok0 && !ok4) {
            bf12_index.clear();
        }
        bf12_pool.ready = true;
        bf12_pool_s4.ready = true;
    }

    struct Bf12Hit { const tfmetal::Bf12Pool* pool; const tfmetal::Bf12Matrix* mat; float scale; };
    Bf12Hit lookup_bf12(NSUInteger f16_off) const {
        auto it = bf12_index.find(f16_off);
        if (it != bf12_index.end()) {
            const auto& r = it->second;
            if (r.pool && r.idx < r.pool->mats.size() && r.pool->mats[r.idx].valid) {
                return { r.pool, &r.pool->mats[r.idx], r.scale };
            }
        }
        return { nullptr, nullptr, 1.0f };
    }

    int run_tdt_decode(int t_enc, int quant_mode, int steps_per_batch,
                       int* out_tok, int* out_frm, int* out_dur, float* out_conf, int max_out,
                       double* ms_dec = nullptr)
    {
        // Mode zero retains the legacy adaptive path. Strict mode is per call,
        // including after a previous invocation populated the BF12 pools.
        const bool adaptive = quant_mode == 0;
        if (quant_mode == 3) quant_mode = 0;
        if (adaptive) ensure_bf12_packed();
        const Bf12Hit none{nullptr, nullptr, 1.0f};
        const auto bh_l0 = adaptive ? lookup_bf12(lstm_w_f16[0]) : none;
        const auto bh_l1 = adaptive ? lookup_bf12(lstm_w_f16[1]) : none;
        const auto bh_jp = adaptive ? lookup_bf12(joint_pred_f16) : none;
        const auto bh_jo = adaptive ? lookup_bf12(joint_out_f16) : none;
        const int packed = !!bh_l0.mat + !!bh_l1.mat + !!bh_jp.mat + !!bh_jo.mat;
        last_decoder_precision = quant_mode == 1 ? "q8" : quant_mode == 2 ? "q4+q8" :
            packed == 4 ? "bf12" : packed ? "bf12+fp16" : "fp16";

        auto t0 = std::chrono::steady_clock::now();
        TdtState init_st {};
        init_st.t = 0;
        init_st.T = t_enc;
        init_st.last_token = -1;
        init_st.new_symbols = 0;
        init_st.max_symbols = 10;
        init_st.need_lstm = 1;
        init_st.n_emitted = 0;
        init_st.max_out = std::min(max_out, max_out_tokens);
        init_st.done = (t_enc <= 0) ? 1 : 0;
        init_st.quant_mode = quant_mode;
        memcpy(b_state.contents, &init_st, sizeof(TdtState));
        memset(b_h0.contents, 0, 640 * sizeof(float));
        memset(b_c0.contents, 0, 640 * sizeof(float));
        memset(b_h1.contents, 0, 640 * sizeof(float));
        memset(b_c1.contents, 0, 640 * sizeof(float));

        NSUInteger w_l0 = (quant_mode == 0) ? lstm_w_f16[0] : (quant_mode == 1 ? lstm_w_q8[0] : lstm_w_q4[0]);
        NSUInteger s_l0 = (quant_mode == 1) ? lstm_s8[0] : lstm_s4[0];
        NSUInteger w_l1 = (quant_mode == 0) ? lstm_w_f16[1] : (quant_mode == 1 ? lstm_w_q8[1] : lstm_w_q4[1]);
        NSUInteger s_l1 = (quant_mode == 1) ? lstm_s8[1] : lstm_s4[1];
        NSUInteger w_jp = (quant_mode == 0) ? joint_pred_f16 : joint_pred_q8;
        NSUInteger s_jp = joint_pred_s8;
        NSUInteger w_jo = (quant_mode == 0) ? joint_out_f16 : (quant_mode == 1 ? joint_out_q8 : joint_out_q4);
        NSUInteger s_jo = (quant_mode == 1) ? joint_out_s8 : joint_out_s4;

        int layer0 = 0, layer1 = 1;
        PkTdtBf12Params bp_l0{0, bh_l0.mat ? bh_l0.mat->n_esc : 0, bh_l0.scale, 0};
        PkTdtBf12Params bp_l1{1, bh_l1.mat ? bh_l1.mat->n_esc : 0, bh_l1.scale, 0};
        PkTdtBf12Params bp_jp{0, bh_jp.mat ? bh_jp.mat->n_esc : 0, bh_jp.scale, 0};
        PkTdtBf12Params bp_jo{0, bh_jo.mat ? bh_jo.mat->n_esc : 0, bh_jo.scale, 0};

        int max_total_steps = t_enc * 11 + 64;
        int executed = 0;
        int batch = (steps_per_batch > 0) ? steps_per_batch : std::clamp(t_enc / 2, 16, 40);

        while (executed < max_total_steps) {
            const TdtState* st_ptr = (const TdtState*)b_state.contents;
            if (st_ptr->done) break;
            int chunk = std::min(batch, max_total_steps - executed);

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            for (int s = 0; s < chunk; ++s) {
                if (bh_l0.mat) {
                    [enc setComputePipelineState:pso_tdt_lstm_bf12];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:dec_embed atIndex:1];
                    [enc setBuffer:b_h0c offset:0 atIndex:2];
                    [enc setBuffer:b_h0 offset:0 atIndex:3];
                    [enc setBuffer:b_c0 offset:0 atIndex:4];
                    [enc setBuffer:bh_l0.pool->b_hi8 offset:bh_l0.mat->hi8_off atIndex:5];
                    [enc setBuffer:bh_l0.pool->b_lo4 offset:bh_l0.mat->lo4_off atIndex:6];
                    [enc setBuffer:bh_l0.pool->b_esc_ptr offset:bh_l0.mat->esc_ptr_off atIndex:7];
                    [enc setBuffer:bh_l0.pool->b_esc_col offset:bh_l0.mat->esc_col_off atIndex:8];
                    [enc setBuffer:bh_l0.pool->b_esc_val offset:bh_l0.mat->esc_val_off atIndex:9];
                    [enc setBuffer:weights.buf offset:lstm_b[0] atIndex:10];
                    [enc setBuffer:b_h0c offset:0 atIndex:11];
                    [enc setBuffer:b_c0c offset:0 atIndex:12];
                    [enc setBytes:&bp_l0 length:sizeof(bp_l0) atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_tdt_lstm];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:dec_embed atIndex:1];
                    [enc setBuffer:b_h0c offset:0 atIndex:2];
                    [enc setBuffer:b_h0 offset:0 atIndex:3];
                    [enc setBuffer:b_c0 offset:0 atIndex:4];
                    [enc setBuffer:weights.buf offset:w_l0 atIndex:5];
                    [enc setBuffer:weights.buf offset:s_l0 atIndex:6];
                    [enc setBuffer:weights.buf offset:lstm_b[0] atIndex:7];
                    [enc setBuffer:b_h0c offset:0 atIndex:8];
                    [enc setBuffer:b_c0c offset:0 atIndex:9];
                    [enc setBytes:&layer0 length:sizeof(int) atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                if (bh_l1.mat) {
                    [enc setComputePipelineState:pso_tdt_lstm_bf12];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:dec_embed atIndex:1];
                    [enc setBuffer:b_h0c offset:0 atIndex:2];
                    [enc setBuffer:b_h1 offset:0 atIndex:3];
                    [enc setBuffer:b_c1 offset:0 atIndex:4];
                    [enc setBuffer:bh_l1.pool->b_hi8 offset:bh_l1.mat->hi8_off atIndex:5];
                    [enc setBuffer:bh_l1.pool->b_lo4 offset:bh_l1.mat->lo4_off atIndex:6];
                    [enc setBuffer:bh_l1.pool->b_esc_ptr offset:bh_l1.mat->esc_ptr_off atIndex:7];
                    [enc setBuffer:bh_l1.pool->b_esc_col offset:bh_l1.mat->esc_col_off atIndex:8];
                    [enc setBuffer:bh_l1.pool->b_esc_val offset:bh_l1.mat->esc_val_off atIndex:9];
                    [enc setBuffer:weights.buf offset:lstm_b[1] atIndex:10];
                    [enc setBuffer:b_h1c offset:0 atIndex:11];
                    [enc setBuffer:b_c1c offset:0 atIndex:12];
                    [enc setBytes:&bp_l1 length:sizeof(bp_l1) atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_tdt_lstm];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:dec_embed atIndex:1];
                    [enc setBuffer:b_h0c offset:0 atIndex:2];
                    [enc setBuffer:b_h1 offset:0 atIndex:3];
                    [enc setBuffer:b_c1 offset:0 atIndex:4];
                    [enc setBuffer:weights.buf offset:w_l1 atIndex:5];
                    [enc setBuffer:weights.buf offset:s_l1 atIndex:6];
                    [enc setBuffer:weights.buf offset:lstm_b[1] atIndex:7];
                    [enc setBuffer:b_h1c offset:0 atIndex:8];
                    [enc setBuffer:b_c1c offset:0 atIndex:9];
                    [enc setBytes:&layer1 length:sizeof(int) atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                if (bh_jp.mat) {
                    [enc setComputePipelineState:pso_tdt_pred_bf12];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:b_h1c offset:0 atIndex:1];
                    [enc setBuffer:bh_jp.pool->b_hi8 offset:bh_jp.mat->hi8_off atIndex:2];
                    [enc setBuffer:bh_jp.pool->b_lo4 offset:bh_jp.mat->lo4_off atIndex:3];
                    [enc setBuffer:bh_jp.pool->b_esc_ptr offset:bh_jp.mat->esc_ptr_off atIndex:4];
                    [enc setBuffer:bh_jp.pool->b_esc_col offset:bh_jp.mat->esc_col_off atIndex:5];
                    [enc setBuffer:bh_jp.pool->b_esc_val offset:bh_jp.mat->esc_val_off atIndex:6];
                    [enc setBuffer:weights.buf offset:joint_pred_b atIndex:7];
                    [enc setBuffer:b_pred_proj offset:0 atIndex:8];
                    [enc setBytes:&bp_jp length:sizeof(bp_jp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(40, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_tdt_pred];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:b_h1c offset:0 atIndex:1];
                    [enc setBuffer:weights.buf offset:w_jp atIndex:2];
                    [enc setBuffer:weights.buf offset:s_jp atIndex:3];
                    [enc setBuffer:weights.buf offset:joint_pred_b atIndex:4];
                    [enc setBuffer:b_pred_proj offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(40, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                if (bh_jo.mat) {
                    [enc setComputePipelineState:pso_tdt_joint_bf12];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:b_enc_proj offset:0 atIndex:1];
                    [enc setBuffer:b_pred_proj offset:0 atIndex:2];
                    [enc setBuffer:bh_jo.pool->b_hi8 offset:bh_jo.mat->hi8_off atIndex:3];
                    [enc setBuffer:bh_jo.pool->b_lo4 offset:bh_jo.mat->lo4_off atIndex:4];
                    [enc setBuffer:bh_jo.pool->b_esc_ptr offset:bh_jo.mat->esc_ptr_off atIndex:5];
                    [enc setBuffer:bh_jo.pool->b_esc_col offset:bh_jo.mat->esc_col_off atIndex:6];
                    [enc setBuffer:bh_jo.pool->b_esc_val offset:bh_jo.mat->esc_val_off atIndex:7];
                    [enc setBuffer:weights.buf offset:joint_out_b atIndex:8];
                    [enc setBuffer:b_logits offset:0 atIndex:9];
                    [enc setBytes:&bp_jo length:sizeof(bp_jo) atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_tdt_joint];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:b_enc_proj offset:0 atIndex:1];
                    [enc setBuffer:b_pred_proj offset:0 atIndex:2];
                    [enc setBuffer:weights.buf offset:w_jo atIndex:3];
                    [enc setBuffer:weights.buf offset:s_jo atIndex:4];
                    [enc setBuffer:weights.buf offset:joint_out_b atIndex:5];
                    [enc setBuffer:b_logits offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                [enc setComputePipelineState:pso_tdt_sel];
                [enc setBuffer:b_state offset:0 atIndex:0];
                [enc setBuffer:b_logits offset:0 atIndex:1];
                [enc setBuffer:b_h0 offset:0 atIndex:2];
                [enc setBuffer:b_c0 offset:0 atIndex:3];
                [enc setBuffer:b_h1 offset:0 atIndex:4];
                [enc setBuffer:b_c1 offset:0 atIndex:5];
                [enc setBuffer:b_h0c offset:0 atIndex:6];
                [enc setBuffer:b_c0c offset:0 atIndex:7];
                [enc setBuffer:b_h1c offset:0 atIndex:8];
                [enc setBuffer:b_c1c offset:0 atIndex:9];
                [enc setBuffer:b_out_tok offset:0 atIndex:10];
                [enc setBuffer:b_out_frm offset:0 atIndex:11];
                [enc setBuffer:b_out_dur offset:0 atIndex:12];
                [enc setBuffer:b_out_conf offset:0 atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            tfmetal::wait_until_done(cb);
            if (tfmetal::cb_chain_failed(cb, sent_cbs, gpu_error)) return -1;
            executed += chunk;
        }

        const TdtState* final_st = (const TdtState*)b_state.contents;
        int n = std::min(final_st->n_emitted, max_out);
        if (n > 0) {
            memcpy(out_tok, b_out_tok.contents, (size_t)n * sizeof(int));
            memcpy(out_frm, b_out_frm.contents, (size_t)n * sizeof(int));
            memcpy(out_dur, b_out_dur.contents, (size_t)n * sizeof(int));
            memcpy(out_conf, b_out_conf.contents, (size_t)n * sizeof(float));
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

const char* tf_pk_last_error() { return g_last_err.c_str(); }

void tf_pk_destroy(void* handle);
void* tf_pk_create(const char* common_msl_path, const char* parakeet_msl_path, const char* tfw_path) {
    @autoreleasepool {
        if (!tfw_path || tfw_path[0] == '\0') { g_last_err = "Invalid .tfw path"; return nullptr; }
        auto* eng = new ParakeetEngine();
        std::string p_common = tfmetal::resolve_shader_path(common_msl_path, "tf_metal_common.metal", "parakeet");
        std::string p_pk     = tfmetal::resolve_shader_path(parakeet_msl_path, "tf_parakeet.metal", "parakeet");
        std::ifstream f1(p_common), f2(p_pk);
        if (!f1 || !f2) { g_last_err = "Failed to open MSL files"; delete eng; return nullptr; }
        std::stringstream ss;
        ss << f1.rdbuf() << "\n" << f2.rdbuf();
        std::string msl = ss.str();

        // Auto-invalidated binary archive keyed by shader content hash!
        char hbuf[32];
        snprintf(hbuf, sizeof(hbuf), "%016llx", (unsigned long long)fnv1a64(msl));
        std::string archive_path = tfmetal::archive_cache_path(std::string("parakeet_") + hbuf + ".metallib");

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
        eng->enc_qkind = (eq && [eq isEqualToString:@"w4ffn"]) ? 2 : ((eq && [eq isEqualToString:@"q8"]) ? 1 : 0);
        NSDictionary* tensors = root[@"tensors"];
        for (NSString* key in tensors) {
            eng->offsets[std::string([key UTF8String])] = [tensors[key][@"offset"] unsignedLongValue];
        }

        eng->mel_fb = eng->off("mel_fb"); eng->hann_win = eng->off("hann_win");
        eng->pre_c0_w = eng->off("pre.conv0.w"); eng->pre_c0_b = eng->off("pre.conv0.b");
        eng->pre_c2_w = eng->off("pre.conv2.w"); eng->pre_c2_b = eng->off("pre.conv2.b");
        eng->pre_c3_w = eng->off("pre.conv3.w"); eng->pre_c3_b = eng->off("pre.conv3.b");
        eng->pre_c5_w = eng->off("pre.conv5.w"); eng->pre_c5_b = eng->off("pre.conv5.b");
        eng->pre_c6_w = eng->off("pre.conv6.w"); eng->pre_c6_b = eng->off("pre.conv6.b");
        eng->pre_out_w = eng->off("pre.out.w");  eng->pre_out_b = eng->off("pre.out.b");

        for (int i = 0; i < 24; ++i) {
            std::string p = "L" + std::to_string(i) + ".";
            auto& L = eng->layers[i];
            L.norm_ff1_w = eng->off(p + "norm_feed_forward1.w"); L.norm_ff1_b = eng->off(p + "norm_feed_forward1.b");
            L.ff1_w1 = eng->off(p + "ff1.w1"); L.ff1_w1_s = eng->off_q(p + "ff1.w1.s");
            L.ff1_w2 = eng->off(p + "ff1.w2"); L.ff1_w2_s = eng->off_q(p + "ff1.w2.s");
            L.norm_att_w = eng->off(p + "norm_self_att.w"); L.norm_att_b = eng->off(p + "norm_self_att.b");
            L.attn_qkv = eng->off(p + "attn.qkv"); L.attn_qkv_s = eng->off_q(p + "attn.qkv.s");
            L.attn_pos = eng->off(p + "attn.pos");
            L.attn_out = eng->off(p + "attn.out"); L.attn_out_s = eng->off_q(p + "attn.out.s");
            L.attn_u = eng->off(p + "attn.u"); L.attn_v = eng->off(p + "attn.v");
            L.norm_conv_w = eng->off(p + "norm_conv.w"); L.norm_conv_b = eng->off(p + "norm_conv.b");
            L.conv_pw1 = eng->off(p + "conv.pw1"); L.conv_pw1_s = eng->off_q(p + "conv.pw1.s");
            L.conv_dw_w = eng->off(p + "conv.dw_w"); L.conv_dw_b = eng->off(p + "conv.dw_b");
            L.conv_pw2 = eng->off(p + "conv.pw2"); L.conv_pw2_s = eng->off_q(p + "conv.pw2.s");
            L.norm_ff2_w = eng->off(p + "norm_feed_forward2.w"); L.norm_ff2_b = eng->off(p + "norm_feed_forward2.b");
            L.ff2_w1 = eng->off(p + "ff2.w1"); L.ff2_w1_s = eng->off_q(p + "ff2.w1.s");
            L.ff2_w2 = eng->off(p + "ff2.w2"); L.ff2_w2_s = eng->off_q(p + "ff2.w2.s");
            L.norm_out_w = eng->off(p + "norm_out.w"); L.norm_out_b = eng->off(p + "norm_out.b");

            eng->m_attn_pos[i] = eng->wrap_w_f16(L.attn_pos, 1024, 1024);
            if (eng->enc_qkind == 0) {
                eng->m_ff1_w1[i]   = eng->wrap_w_f16(L.ff1_w1, 4096, 1024);
                eng->m_ff1_w2[i]   = eng->wrap_w_f16(L.ff1_w2, 1024, 4096);
                eng->m_attn_qkv[i] = eng->wrap_w_f16(L.attn_qkv, 3072, 1024);
                eng->m_attn_out[i] = eng->wrap_w_f16(L.attn_out, 1024, 1024);
                eng->m_conv_pw1[i] = eng->wrap_w_f16(L.conv_pw1, 2048, 1024);
                eng->m_conv_pw2[i] = eng->wrap_w_f16(L.conv_pw2, 1024, 1024);
                eng->m_ff2_w1[i]   = eng->wrap_w_f16(L.ff2_w1, 4096, 1024);
                eng->m_ff2_w2[i]   = eng->wrap_w_f16(L.ff2_w2, 1024, 4096);
            }
        }
        eng->m_pre_out   = eng->wrap_w_f16(eng->pre_out_w, 1024, 4096);
        eng->dec_embed   = eng->off("dec.embed");
        for (int li = 0; li < 2; ++li) {
            std::string p = "dec.lstm" + std::to_string(li) + ".";
            eng->lstm_w_f16[li] = eng->off_opt(p + "wxh_f16");
            eng->lstm_w_q8[li]  = eng->off_opt(p + "wxh_q8");
            eng->lstm_s8[li]    = eng->off(p + "wxh_s8");
            eng->lstm_w_q4[li]  = eng->off_opt(p + "wxh_q4");
            eng->lstm_s4[li]    = eng->off(p + "wxh_s4");
            eng->lstm_b[li]     = eng->off(p + "b");
        }
        eng->joint_enc_w = eng->off("joint.enc.w"); eng->joint_enc_b = eng->off("joint.enc.b");
        eng->m_joint_enc = eng->wrap_w_f16(eng->joint_enc_w, 640, 1024);
        eng->joint_pred_f16 = eng->off_opt("joint.pred.w_f16"); eng->joint_pred_q8 = eng->off_opt("joint.pred.w_q8");
        eng->joint_pred_s8 = eng->off_opt("joint.pred.s8"); eng->joint_pred_b = eng->off("joint.pred.b");
        eng->joint_out_f16 = eng->off_opt("joint.out.w_f16"); eng->joint_out_q8 = eng->off_opt("joint.out.w_q8");
        eng->joint_out_s8 = eng->off_opt("joint.out.s8"); eng->joint_out_q4 = eng->off_opt("joint.out.w_q4");
        eng->joint_out_s4 = eng->off_opt("joint.out.s4"); eng->joint_out_b = eng->off("joint.out.b");

        eng->pso_ln_f16     = tfmetal::make_pipeline(eng->ctx, @"layernorm_f32_to_f16");
        eng->pso_ln_inp     = tfmetal::make_pipeline(eng->ctx, @"layernorm_f32_inplace");
        eng->pso_cast_f16   = tfmetal::make_pipeline(eng->ctx, @"cast_f32_to_f16");
        eng->pso_mel_stft   = tfmetal::make_pipeline(eng->ctx, @"pk_mel_stft");
        eng->pso_mel_norm   = tfmetal::make_pipeline(eng->ctx, @"pk_mel_norm");
        eng->pso_sub_c0     = tfmetal::make_pipeline(eng->ctx, @"pk_sub_conv0");
        eng->pso_sub_dw     = tfmetal::make_pipeline(eng->ctx, @"pk_sub_dw");
        eng->pso_sub_tr     = tfmetal::make_pipeline(eng->ctx, @"pk_sub_transpose");
        eng->pso_rel_pos    = tfmetal::make_pipeline(eng->ctx, @"pk_rel_pos_emb");
        eng->pso_flash_attn = tfmetal::make_pipeline(eng->ctx, @"pk_relpos_flash_attn");
        eng->pso_dwconv     = tfmetal::make_pipeline(eng->ctx, @"pk_dwconv1d_k9_silu");
        eng->pso_silu_inp   = tfmetal::make_pipeline(eng->ctx, @"pk_silu_inplace_f16");
        eng->pso_glu_f16    = tfmetal::make_pipeline(eng->ctx, @"pk_glu_f16");
        eng->pso_add_bias   = tfmetal::make_pipeline(eng->ctx, @"pk_add_bias_f32");
        eng->pso_qkv_prep   = tfmetal::make_pipeline(eng->ctx, @"pk_qkv_prep_heads");
        eng->pso_pos_heads  = tfmetal::make_pipeline(eng->ctx, @"pk_pos_to_heads");
        eng->pso_pos_slice  = tfmetal::make_pipeline(eng->ctx, @"pk_pos_cache_slice");
        eng->pso_rel_soft   = tfmetal::make_pipeline(eng->ctx, @"pk_relpos_softmax_inplace");
        eng->pso_heads_flat = tfmetal::make_pipeline(eng->ctx, @"pk_heads_to_flat");
        eng->pso_bgemm_nt   = tfmetal::make_pipeline(eng->ctx, @"pk_batched_gemm_nt");
        eng->pso_bgemm_nn   = tfmetal::make_pipeline(eng->ctx, @"pk_batched_gemm_nn_flat");
        eng->pso_tdt_lstm       = tfmetal::make_pipeline(eng->ctx, @"pk_tdt_lstm_fused");
        eng->pso_tdt_lstm_bf12  = tfmetal::make_pipeline(eng->ctx, @"pk_tdt_lstm_fused_bf12");
        eng->pso_tdt_pred       = tfmetal::make_pipeline(eng->ctx, @"pk_tdt_pred_proj");
        eng->pso_tdt_pred_bf12  = tfmetal::make_pipeline(eng->ctx, @"pk_tdt_pred_proj_bf12");
        eng->pso_tdt_joint      = tfmetal::make_pipeline(eng->ctx, @"pk_tdt_joint_logits");
        eng->pso_tdt_joint_bf12 = tfmetal::make_pipeline(eng->ctx, @"pk_tdt_joint_logits_bf12");
        eng->pso_tdt_sel        = tfmetal::make_pipeline(eng->ctx, @"pk_tdt_step_select");
        eng->pso_pack_bf12      = tfmetal::make_pipeline(eng->ctx, @"pk_pack_bf12");
        eng->pso_pack_bf12_s4   = tfmetal::make_pipeline(eng->ctx, @"pk_pack_bf12_s4");
        if (!eng->pso_flash_attn || !eng->pso_pack_bf12 || !eng->pso_pack_bf12_s4 || !eng->pso_tdt_lstm_bf12 ||
            !eng->pso_tdt_pred_bf12 || !eng->pso_tdt_joint_bf12 || !eng->pso_tdt_sel) {
            g_last_err = eng->ctx.last_error.empty() ? "Failed to create Parakeet Metal pipelines" : eng->ctx.last_error;
            tf_pk_destroy(eng);
            return nullptr;
        }

        // Pre-warm GEMMs used for this weight format (cached in MTLBinaryArchive!)
        struct TileSz { int bm, bn; };
        TileSz tsz[] = {{16, 32}, {32, 32}, {32, 64}, {64, 64}};
        int q_ffn  = (eng->enc_qkind == 2) ? 2 : eng->enc_qkind;
        int q_attn = (eng->enc_qkind == 0) ? 0 : 1;
        for (auto ts : tsz) {
            eng->get_gemm_pso(ts.bm, ts.bn, 6, true, 0);
            eng->get_gemm_pso(ts.bm, ts.bn, 5, true, 0);
            eng->get_gemm_pso(ts.bm, ts.bn, 0, false, 0);
            eng->get_gemm_pso(ts.bm, ts.bn, 0, false, q_attn);
            eng->get_gemm_pso(ts.bm, ts.bn, 2, false, q_attn);
            eng->get_gemm_pso(ts.bm, ts.bn, 4, false, q_attn);
            eng->get_gemm_pso(ts.bm, ts.bn, 1, false, q_ffn);
            eng->get_gemm_pso(ts.bm, ts.bn, 4, false, q_ffn);
        }
        tfmetal::save_archive(eng->ctx);

        auto dev = eng->ctx.device;
        eng->b_state     = [dev newBufferWithLength:sizeof(TdtState) options:MTLResourceStorageModeShared];
        eng->b_h0        = [dev newBufferWithLength:640 * 4 options:MTLResourceStorageModeShared];
        eng->b_c0        = [dev newBufferWithLength:640 * 4 options:MTLResourceStorageModeShared];
        eng->b_h1        = [dev newBufferWithLength:640 * 4 options:MTLResourceStorageModeShared];
        eng->b_c1        = [dev newBufferWithLength:640 * 4 options:MTLResourceStorageModeShared];
        eng->b_h0c       = [dev newBufferWithLength:640 * 4 options:MTLResourceStorageModePrivate];
        eng->b_c0c       = [dev newBufferWithLength:640 * 4 options:MTLResourceStorageModePrivate];
        eng->b_h1c       = [dev newBufferWithLength:640 * 4 options:MTLResourceStorageModePrivate];
        eng->b_c1c       = [dev newBufferWithLength:640 * 4 options:MTLResourceStorageModePrivate];
        eng->b_pred_proj = [dev newBufferWithLength:640 * 4 options:MTLResourceStorageModePrivate];
        eng->b_logits    = [dev newBufferWithLength:8198 * 4 options:MTLResourceStorageModePrivate];
        eng->b_out_tok   = [dev newBufferWithLength:(NSUInteger)eng->max_out_tokens * 4 options:MTLResourceStorageModeShared];
        eng->b_out_frm   = [dev newBufferWithLength:(NSUInteger)eng->max_out_tokens * 4 options:MTLResourceStorageModeShared];
        eng->b_out_dur   = [dev newBufferWithLength:(NSUInteger)eng->max_out_tokens * 4 options:MTLResourceStorageModeShared];
        eng->b_out_conf  = [dev newBufferWithLength:(NSUInteger)eng->max_out_tokens * 4 options:MTLResourceStorageModeShared];

        for (id<MTLBuffer> made : {eng->b_state, eng->b_h0, eng->b_c0, eng->b_h1, eng->b_c1, eng->b_h0c, eng->b_c0c, eng->b_h1c, eng->b_c1c,
                                   eng->b_pred_proj, eng->b_logits, eng->b_out_tok, eng->b_out_frm, eng->b_out_dur, eng->b_out_conf}) {
            if (made) continue;
            g_last_err = "No memory for the decoder state of Parakeet";
            tf_pk_destroy(eng);
            return nullptr;
        }

        eng->m4.init(eng->ctx);
        eng->precompute_pos_cache();
        if (!eng->gpu_error.empty()) {
            // Every call clears gpu_error first, so a failed create-time
            // precompute would otherwise serve a garbage position cache.
            g_last_err = "Parakeet position-cache precompute failed: " + eng->gpu_error;
            tf_pk_destroy(eng);
            return nullptr;
        }
        if (!eng->ensure_capacity(16000 * 30, 3005, 380)) {
            g_last_err = eng->gpu_error;
            tf_pk_destroy(eng);
            return nullptr;
        }
        if (!eng->missing_key.empty()) {
            g_last_err = "Missing required tensor in .tfw.json: " + eng->missing_key;
            tf_pk_destroy(eng);
            return nullptr;
        }
        return eng;
    }
}

void tf_pk_destroy(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        auto* eng = (ParakeetEngine*)handle;
        tfmetal::destroy_bf12_pool(eng->bf12_pool);
        tfmetal::destroy_bf12_pool(eng->bf12_pool_s4);
        tfmetal::unmap_weights(eng->weights);
        tfmetal::destroy_context(eng->ctx);
        delete eng;
    }
}

const char* tf_pk_device_name(void* handle) {
    return handle ? ((ParakeetEngine*)handle)->ctx.device_name.c_str() : "";
}

const char* tf_pk_last_decoder_precision(void* handle) {
    return handle ? ((ParakeetEngine*)handle)->last_decoder_precision : "unused";
}

int tf_pk_transcribe(
    void* handle,
    const float* audio, int n_samples,
    int quant_mode, int layers_per_commit, int steps_per_batch,
    int* out_tok, int* out_frm, int* out_dur, float* out_conf, int max_out,
    double* out_ms_enc, double* out_ms_dec)
{
    @autoreleasepool {
        if (!handle) { g_last_err = "null handle"; return -1; }
        auto* eng = (ParakeetEngine*)handle;
        eng->gpu_error.clear();
        int t_mel = 0, t_enc = 0;
        eng->encode_mel_and_encoder(audio, n_samples, t_mel, t_enc, 24, layers_per_commit, out_ms_enc);
        if (!eng->gpu_error.empty()) { g_last_err = eng->gpu_error; eng->drop_call_buffers(); return -1; }
        int rc = eng->run_tdt_decode(t_enc, quant_mode, steps_per_batch, out_tok, out_frm, out_dur, out_conf, max_out, out_ms_dec);
        if (rc < 0 && !eng->gpu_error.empty()) { g_last_err = eng->gpu_error; eng->drop_call_buffers(); }
        return rc;
    }
}

void tf_pk_debug_encode(
    void* handle,
    const float* audio, int n_samples, int max_layer,
    float* out_mel, int* out_t_mel,
    float* out_enc, int* out_t_enc)
{
    @autoreleasepool {
        auto* eng = (ParakeetEngine*)handle;
        eng->gpu_error.clear();
        int t_mel = 0, t_enc = 0;
        eng->encode_mel_and_encoder(audio, n_samples, t_mel, t_enc, max_layer, 0, nullptr);
        if (!eng->gpu_error.empty()) { g_last_err = eng->gpu_error; eng->drop_call_buffers(); return; }
        if (out_t_mel) *out_t_mel = t_mel;
        if (out_t_enc) *out_t_enc = t_enc;
        if (out_mel || out_enc) {
            id<MTLBuffer> tmp_mel = nil, tmp_enc = nil;
            size_t mel_bytes = (size_t)t_mel * 128 * sizeof(float);
            size_t enc_bytes = (size_t)t_enc * 1024 * sizeof(float);
            if (out_mel) tmp_mel = [eng->ctx.device newBufferWithLength:mel_bytes options:MTLResourceStorageModeShared];
            if (out_enc) tmp_enc = [eng->ctx.device newBufferWithLength:enc_bytes options:MTLResourceStorageModeShared];
            if ((out_mel && !tmp_mel) || (out_enc && !tmp_enc)) { g_last_err = "No memory for the stages of Parakeet"; return; }
            id<MTLCommandBuffer> cb = [eng->ctx.queue commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            if (out_mel) {
                [bl copyFromBuffer:eng->b_mel_norm sourceOffset:0 toBuffer:tmp_mel destinationOffset:0 size:mel_bytes];
            }
            if (out_enc) {
                [bl copyFromBuffer:eng->b_res sourceOffset:0 toBuffer:tmp_enc destinationOffset:0 size:enc_bytes];
            }
            [bl endEncoding];
            [cb commit];
            tfmetal::wait_until_done(cb);
            if (tfmetal::cb_failed(cb, eng->gpu_error)) { g_last_err = eng->gpu_error; return; }
            if (out_mel) memcpy(out_mel, tmp_mel.contents, mel_bytes);
            if (out_enc) memcpy(out_enc, tmp_enc.contents, enc_bytes);
        }
    }
}

} // extern "C"
