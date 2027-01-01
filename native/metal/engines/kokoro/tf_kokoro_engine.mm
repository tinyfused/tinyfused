// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Apple Silicon Kokoro-82M C-ABI Engine (ObjC++)
// Zero PyTorch / MLX / ONNX Runtime at inference time —
// macOS Metal.framework + MetalPerformanceShaders.framework + Foundation.framework ONLY.
//
// Architecture:
//   - Frontend (Albert 12L + bert_encoder + TextEncoder + ProsodyPredictor dur/F0/N):
//     100% FP32 via MPSMatrixMultiplication + coalesced GPU BiLSTM (exact pred_dur integers!)
//   - Pre-folded weight_norm (pack-time FP64) & pre-folded AdaIN style affine (CPU < 0.1 ms/utt)
//   - Decoder & ISTFTNet Generator (89% of FLOPs):
//     Zero-im2col sliding-window simdgroup_matrix Dilated Conv1d (FP32 + fused residual)
//     + polyphase ConvTranspose1d (1 GEMM + col2im) + 1-pass shifted FP32 AdaIN+Snake1d
//     + pure FP32 m_source SineGen & exact zero-atomic 20-pt TorchSTFT / iSTFT
//   - Interactive 60 Hz GPU guardrail via adaptive command-buffer chunking (commit_mode=0/1/2)
//   - Also exports tf_piper_resblock_bench() proving shared tf_metal_conv1d.metal reuse for Piper VITS!

#import "tf_metal_core.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <cfenv>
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

// Must match MSL structs identically
struct Conv1dParams {
    int T, C_in_pad, C_out, K_sz, dilation, pad;
    float scale;
};
struct ConvTransposeSgParams {
    int T_in, T_out_raw, T_out_final, C_in, C_out, stride, pad;
    int reflect_left_1, add_src, write_lrelu_f16;
    float lrelu_slope;
};
struct LreluScaleVec4Params {
    int N4;
    float scale, slope;
};
struct StridedConvParams {
    int T_in, T_out, C_in, C_out, K_sz, stride, pad, dilation;
};
struct Col2ImParams {
    int T_in, T_out_raw, T_out_final, C_out, K_sz, stride, pad;
    int reflect_left_1, add_src;
};
struct DwPoolParams { int T_in, C, C_out_pad; };
struct InormParams  { int T, C, C_pad, n_blocks; float eps, slope; };
struct BiLstmParams { int T, H; };
struct AlbertEmbParams { int T; float eps; };
struct BiasParams   { int M, N; };
struct ResLnParams  { int T, D; float eps; };
struct AlignParams  { int T_aln, C; };
struct Up2Params    { int T_in, C, C_pad; };
struct SourceParams { int T_f0, N_wav; uint32_t seed; int use_ext_noise; };
struct StftParams   { int N_wav, n_frames; };

struct BiLstmOffsets {
    NSUInteger w_ih, b, w_hh, w_hh_f16;
    int C_in;
};

struct AdaInSlot {
    NSUInteger fc_w, fc_b;
    int C;
    bool use_pred_style; // true = s_pred (ref_s[128:256]), false = s_dec (ref_s[0:128])
    NSUInteger gp1_off;  // byte offset inside b_style_folded
    NSUInteger beta_off; // byte offset inside b_style_folded
};

struct AdainResBlkOffsets {
    int C_in, C_in_pad, C_out;
    bool upsample, learned_sc;
    int norm1_slot, norm2_slot;
    NSUInteger conv1_w, conv1_b;
    NSUInteger conv2_w, conv2_b;
    NSUInteger pool_w, pool_b;
    NSUInteger sc_w;
};

struct GenResBlockOffsets {
    int C, K_sz;
    NSUInteger c1_w[3], c1_b[3];
    NSUInteger c2_w[3], c2_b[3];
    NSUInteger alpha1[3], alpha2[3];
    int a1_slot[3], a2_slot[3];
};

static uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

static std::string read_text_file(const char* path) {
    std::ifstream ifs(path);
    if (!ifs) return "";
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// Parse .tfw.json tensor offsets cleanly (no external JSON dependency!)
static bool parse_tfw_json_offsets(const std::string& json_path, std::unordered_map<std::string, NSUInteger>& out) {
    std::string txt = read_text_file(json_path.c_str());
    if (txt.empty()) return false;
    size_t pos = txt.find("\"tensors\"");
    if (pos == std::string::npos) return false;
    pos = txt.find('{', pos);
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < txt.size()) {
        while (pos < txt.size() && (txt[pos] == ' ' || txt[pos] == '\n' || txt[pos] == '\r' || txt[pos] == '\t' || txt[pos] == ',')) ++pos;
        if (pos >= txt.size() || txt[pos] == '}') break;
        if (txt[pos] != '"') break;
        size_t k0 = ++pos;
        size_t k1 = txt.find('"', k0);
        if (k1 == std::string::npos) break;
        std::string key = txt.substr(k0, k1 - k0);
        size_t ob = txt.find('{', k1);
        size_t cb = txt.find('}', ob);
        if (ob == std::string::npos || cb == std::string::npos) break;
        std::string body = txt.substr(ob, cb - ob);
        size_t op = body.find("\"offset\"");
        if (op != std::string::npos) {
            size_t col = body.find(':', op);
            if (col != std::string::npos) {
                uint64_t off = std::strtoull(body.c_str() + col + 1, nullptr, 10);
                out[key] = (NSUInteger)off;
            }
        }
        pos = cb + 1;
    }
    return !out.empty();
}

struct MpsMmKey {
    int M, N, K, beta1;
    bool operator==(const MpsMmKey& o) const {
        return M == o.M && N == o.N && K == o.K && beta1 == o.beta1;
    }
};
struct MpsMmHash {
    size_t operator()(const MpsMmKey& k) const {
        size_t h = (size_t)k.M;
        h = h * 1315423911u + (size_t)k.N;
        h = h * 1315423911u + (size_t)k.K;
        return (h << 1) | (size_t)k.beta1;
    }
};

struct ConvPsoKey {
    int tile_idx; // 0=32x64, 1=32x32
    int epi;
    bool operator==(const ConvPsoKey& o) const { return tile_idx == o.tile_idx && epi == o.epi; }
};
struct ConvPsoHash {
    size_t operator()(const ConvPsoKey& k) const { return (size_t)k.tile_idx * 17 + (size_t)k.epi; }
};

struct KokoroEngine {
    tfmetal::Context ctx;
    std::vector<id<MTLCommandBuffer>> sent_cbs;  // committed earlier in the current call (same queue)
    tfmetal::MappedWeights weights;
    std::unordered_map<std::string, NSUInteger> offsets;

    // Style folding table (precomputed on CPU once per utterance!)
    std::vector<AdaInSlot> adain_slots;
    NSUInteger style_pred_off = 0; // byte offset of raw s_pred[128] in b_style_folded
    NSUInteger style_buf_bytes = 0;
    id<MTLBuffer> b_style_folded = nil;

    // Tensor offsets
    NSUInteger bert_word, bert_pos, bert_emb_ln_w, bert_emb_ln_b, bert_map_w, bert_map_b;
    NSUInteger bert_qkv_w, bert_qkv_b, bert_out_w, bert_out_b, bert_attn_ln_w, bert_attn_ln_b;
    NSUInteger bert_ffn_w, bert_ffn_b, bert_ffn_out_w, bert_ffn_out_b, bert_full_ln_w, bert_full_ln_b;
    NSUInteger bert_enc_w, bert_enc_b;

    NSUInteger tenc_emb;
    NSUInteger tenc_cnn_w[3], tenc_cnn_b[3], tenc_cnn_lng[3], tenc_cnn_lnb[3];
    BiLstmOffsets tenc_lstm;

    BiLstmOffsets pred_dur_lstm[3];
    int pred_dur_aln_slot[3];
    BiLstmOffsets pred_lstm;
    NSUInteger pred_dur_proj_w, pred_dur_proj_b;
    BiLstmOffsets pred_shared;
    AdainResBlkOffsets pred_f0[3], pred_n[3];
    NSUInteger pred_f0_proj_w, pred_f0_proj_b, pred_n_proj_w, pred_n_proj_b;

    NSUInteger dec_f0_conv_w, dec_f0_conv_b, dec_n_conv_w, dec_n_conv_b;
    NSUInteger dec_asr_res_w, dec_asr_res_b;
    AdainResBlkOffsets dec_encode;
    AdainResBlkOffsets dec_decode[4];

    NSUInteger gen_ms_w, gen_ms_b;
    NSUInteger gen_ups_w[2], gen_ups_b[2];
    NSUInteger gen_nc_w[2], gen_nc_b[2];
    GenResBlockOffsets gen_noise_res[2];
    GenResBlockOffsets gen_resblocks[6];
    NSUInteger gen_conv_post_w, gen_conv_post_b;

    // Pipelines
    std::unordered_map<ConvPsoKey, id<MTLComputePipelineState>, ConvPsoHash> conv_psos;
    std::unordered_map<MpsMmKey, MPSMatrixMultiplication*, MpsMmHash> mps_mm_cache;
    id<MTLComputePipelineState> pso_conv1d_f32 = nil;
    id<MTLComputePipelineState> pso_conv1d_strided_sg_f32 = nil;
    id<MTLComputePipelineState> pso_conv_t1d = nil;
    id<MTLComputePipelineState> pso_col2im = nil;
    id<MTLComputePipelineState> pso_dw_pool_f32 = nil;
    id<MTLComputePipelineState> pso_dw_pool_pad = nil;
    id<MTLComputePipelineState> pso_inorm_part = nil;
    id<MTLComputePipelineState> pso_inorm_part_v4 = nil;
    id<MTLComputePipelineState> pso_inorm_fin = nil;
    id<MTLComputePipelineState> pso_inorm_fin_tiles = nil;
    id<MTLComputePipelineState> pso_toom_adain_snake = nil;
    id<MTLComputePipelineState> pso_adain_snake = nil;
    tfmetal::ResidualConv residual_conv;
    id<MTLComputePipelineState> pso_adain_lrelu_pad = nil;
    id<MTLComputePipelineState> pso_adain_lrelu_v4 = nil;
    id<MTLComputePipelineState> pso_adain_lrelu_f32 = nil;
    id<MTLComputePipelineState> pso_lrelu_scale_v4 = nil;
    id<MTLComputePipelineState> pso_lrelu_inp = nil;
    id<MTLComputePipelineState> pso_bilstm = nil;
    id<MTLComputePipelineState> pso_bilstm_w16 = nil;

    id<MTLComputePipelineState> pso_albert_emb = nil;
    id<MTLComputePipelineState> pso_add_bias = nil;
    id<MTLComputePipelineState> pso_add_bias_v4 = nil;
    id<MTLComputePipelineState> pso_fill_bias = nil;
    id<MTLComputePipelineState> pso_fill_bias_v4 = nil;
    id<MTLComputePipelineState> pso_gelu_new = nil;
    id<MTLComputePipelineState> pso_res_ln = nil;
    id<MTLComputePipelineState> pso_albert_attn = nil;
    id<MTLComputePipelineState> pso_tenc_emb = nil;
    id<MTLComputePipelineState> pso_ln_lrelu = nil;
    id<MTLComputePipelineState> pso_cat_style = nil;
    id<MTLComputePipelineState> pso_adaln_cat = nil;
    id<MTLComputePipelineState> pso_align_gather = nil;
    id<MTLComputePipelineState> pso_up2_f32 = nil;
    id<MTLComputePipelineState> pso_up2_pad = nil;
    id<MTLComputePipelineState> pso_pad = nil;
    id<MTLComputePipelineState> pso_res_rsqrt2 = nil;
    id<MTLComputePipelineState> pso_cat_dec_enc = nil;
    id<MTLComputePipelineState> pso_cat_dec_dec = nil;
    id<MTLComputePipelineState> pso_f0_cumsum = nil;
    id<MTLComputePipelineState> pso_m_source = nil;
    id<MTLComputePipelineState> pso_stft_fwd = nil;
    id<MTLComputePipelineState> pso_istft_frames = nil;
    id<MTLComputePipelineState> pso_istft_ola = nil;
    id<MTLComputePipelineState> pso_zero = nil;
    id<MTLComputePipelineState> pso_add_scaled = nil;

    // Static frontend buffers (T_ph <= 512)
    static constexpr int kMaxPh = 512;
    static constexpr int kSamplesPerFrame = 600;
    size_t dur_row_bytes = 0;
    id<MTLBuffer> b_input_ids = nil;    // Shared [512] int32
    id<MTLBuffer> b_bert_emb = nil;     // Private [512, 128] f32
    id<MTLBuffer> b_bert_x = nil;       // Private [512, 768] f32
    id<MTLBuffer> b_bert_mid = nil;     // Private [512, 768] f32
    id<MTLBuffer> b_bert_qkv = nil;     // Private [512, 2304] f32
    id<MTLBuffer> b_bert_ctx = nil;     // Private [512, 768] f32
    id<MTLBuffer> b_bert_proj = nil;    // Private [512, 768] f32
    id<MTLBuffer> b_bert_ffn = nil;     // Private [512, 2048] f32
    id<MTLBuffer> b_d_en = nil;         // Private [512, 512] f32
    id<MTLBuffer> b_dur_d = nil;        // Private [512, 640] f32
    id<MTLBuffer> b_lstm_out = nil;     // Private [512, 512] f32
    id<MTLBuffer> b_dur_logits = nil;   // Shared [512, dur_row_bytes/4] f32
    id<MTLBuffer> b_tenc_a = nil;       // Private [512, 512] f32
    id<MTLBuffer> b_tenc_b = nil;       // Private [512, 512] f32
    id<MTLBuffer> b_t_en = nil;         // Private [512, 512] f32
    id<MTLBuffer> b_inorm_pd = nil;     // Private [64, 1120] f32
    id<MTLBuffer> b_inorm_pd2 = nil;    // Private [64, 1120] f32
    id<MTLBuffer> b_inorm_pd_mrf = nil; // Private [64, 256] f32 (shared across 3 parallel MRF ResBlocks!)
    id<MTLBuffer> b_inorm_pd2_mrf = nil;// Private [64, 256] f32
    id<MTLBuffer> b_eff_scale = nil;    // Private [1120] f32
    id<MTLBuffer> b_eff_bias = nil;     // Private [1120] f32

    // Dynamic utterance buffers (grown on demand based on T_aln)
    int cap_aln = 0;
    id<MTLBuffer> b_aln_idx = nil;      // Shared [cap_aln] int32
    id<MTLBuffer> b_gates_x = nil;      // Private [max(512, cap_aln), 2048] f32
    id<MTLBuffer> b_en = nil;           // Private [cap_aln, 640] f32
    id<MTLBuffer> b_asr = nil;          // Private [cap_aln, 512] f32
    id<MTLBuffer> b_shared = nil;       // Private [cap_aln, 512] f32
    // Predictor F0/N & Decoder workspace
    id<MTLBuffer> b_fn_a = nil;         // Private [2*cap_aln, 512] f32
    id<MTLBuffer> b_fn_b = nil;         // Private [2*cap_aln, 512] f32
    id<MTLBuffer> b_fn_c = nil;         // Private [2*cap_aln, 512] f32
    id<MTLBuffer> b_fn_sc = nil;        // Private [2*cap_aln, 512] f32
    id<MTLBuffer> b_f0 = nil;           // Private [2*cap_aln] f32
    id<MTLBuffer> b_n = nil;            // Private [2*cap_aln] f32
    id<MTLBuffer> b_f0_down = nil;      // Private [cap_aln] f32
    id<MTLBuffer> b_n_down = nil;       // Private [cap_aln] f32
    id<MTLBuffer> b_asr_res = nil;      // Private [cap_aln, 64] f32
    id<MTLBuffer> b_dec_in = nil;       // Private [cap_aln, 1090] f32
    id<MTLBuffer> b_dec_x = nil;        // Private [2*cap_aln, 1024] f32
    id<MTLBuffer> b_dec_mid = nil;      // Private [2*cap_aln, 1090] f32
    id<MTLBuffer> b_dec_sc = nil;       // Private [2*cap_aln, 1024] f32
    // Generator workspace (T_f0 = 2*cap_aln, T_up0 = 20*cap_aln, T_up1 = 120*cap_aln+1, N_wav = 600*cap_aln)
    id<MTLBuffer> b_phase_low = nil;    // Private [2*cap_aln, 9] f32
    id<MTLBuffer> b_har_source = nil;   // Private [600*cap_aln] f32
    id<MTLBuffer> b_inputs = nil;       // Shared (lazy, inputs of decode)
    id<MTLBuffer> b_ext_noise = nil;    // Shared (lazy, only if ext_noise passed!)
    size_t cap_ext_noise_bytes = 0;
    id<MTLBuffer> b_har = nil;          // Private [T_up1, 22] f32
    id<MTLBuffer> b_gen_x = nil;        // Private [max(T_up0*256, T_up1*128)] f32
    id<MTLBuffer> b_gen_src = nil;      // Private [max(T_up0*256, T_up1*128)] f32
    id<MTLBuffer> b_gen_rb = nil;       // Private [max(T_up0*256, T_up1*128)] f32
    id<MTLBuffer> b_gen_mid = nil;      // Private [max(T_up0*256, T_up1*128)] f32
    id<MTLBuffer> b_gen_acc = nil;      // Private [max(T_up0*256, T_up1*128)] f32
    id<MTLBuffer> b_xt = nil;       // Private [max(2*cap_aln*1120, T_up0*256, T_up1*128)] f32
    id<MTLBuffer> b_gen_stats = nil;    // Private, statistics of residual_conv's tiles [tiles, 3, C] f32
    id<MTLBuffer> b_act = nil;          // Private, input of residual_conv [max(T_up0*256, T_up1*128)] f32
    id<MTLBuffer> b_post = nil;         // Private [T_up1, 22] f32
    id<MTLBuffer> b_istft_frames = nil; // Private [T_up1, 20] f32
    id<MTLBuffer> b_audio_out = nil;    // Shared [600*cap_aln] f32

    // Dummy 64-byte buffer when optional buffer slots are unused
    id<MTLBuffer> b_dummy = nil;

    // Required tensor: a missing key is recorded and fails init (never silent offset 0).
    mutable std::string missing_key;
    NSUInteger off(const std::string& k) const { return (NSUInteger)tfmetal::tfw_require(offsets, k, missing_key); }
    NSUInteger off_opt(const std::string& k) const { return (NSUInteger)tfmetal::tfw_optional(offsets, k); }

    int register_adain(const std::string& pfx, int C, bool use_pred_style) {
        AdaInSlot s {};
        s.fc_w = off(pfx + ".fc_w");
        s.fc_b = off(pfx + ".fc_b");
        s.C = C;
        s.use_pred_style = use_pred_style;
        // Align each slot to 16 bytes
        style_buf_bytes = (style_buf_bytes + 15) & ~(NSUInteger)15;
        s.gp1_off = style_buf_bytes;
        style_buf_bytes += (NSUInteger)C * 4;
        style_buf_bytes = (style_buf_bytes + 15) & ~(NSUInteger)15;
        s.beta_off = style_buf_bytes;
        style_buf_bytes += (NSUInteger)C * 4;
        int idx = (int)adain_slots.size();
        adain_slots.push_back(s);
        return idx;
    }

    BiLstmOffsets load_bilstm(const std::string& pfx, int C_in) {
        BiLstmOffsets b {};
        b.w_ih     = off(pfx + ".w_ih");
        b.b        = off(pfx + ".b");
        b.w_hh     = off(pfx + ".w_hh");
        b.w_hh_f16 = off(pfx + ".w_hh_f16");
        b.C_in     = C_in;
        return b;
    }

    AdainResBlkOffsets load_adain_resblk(const std::string& pfx, int C_in, int C_out, bool upsample, bool learned_sc, bool use_pred_style) {
        AdainResBlkOffsets r {};
        r.C_in = C_in;
        r.C_in_pad = ((C_in + 31) / 32) * 32;
        r.C_out = C_out;
        r.upsample = upsample;
        r.learned_sc = learned_sc;
        r.norm1_slot = register_adain(pfx + ".norm1", C_in, use_pred_style);
        r.norm2_slot = register_adain(pfx + ".norm2", C_out, use_pred_style);
        r.conv1_w = off(pfx + ".conv1.w");
        r.conv1_b = off(pfx + ".conv1.b");
        r.conv2_w = off(pfx + ".conv2.w");
        r.conv2_b = off(pfx + ".conv2.b");
        if (upsample) {
            r.pool_w = off(pfx + ".pool.w");
            r.pool_b = off(pfx + ".pool.b");
        }
        if (learned_sc) {
            r.sc_w = off(pfx + ".sc.w");
        }
        return r;
    }

    GenResBlockOffsets load_gen_resblock(const std::string& pfx, int C, int K_sz) {
        GenResBlockOffsets g {};
        g.C = C;
        g.K_sz = K_sz;
        for (int m = 0; m < 3; ++m) {
            std::string ms = std::to_string(m);
            g.c1_w[m] = off(pfx + ".c1." + ms + ".w");
            g.c1_b[m] = off(pfx + ".c1." + ms + ".b");
            g.c2_w[m] = off(pfx + ".c2." + ms + ".w");
            g.c2_b[m] = off(pfx + ".c2." + ms + ".b");
            g.alpha1[m] = off(pfx + ".alpha1." + ms);
            g.alpha2[m] = off(pfx + ".alpha2." + ms);
            g.a1_slot[m] = register_adain(pfx + ".a1." + ms, C, false);
            g.a2_slot[m] = register_adain(pfx + ".a2." + ms, C, false);
        }
        return g;
    }

    id<MTLComputePipelineState> get_conv_pso(int tile_idx, int epi) {
        ConvPsoKey k { tile_idx, epi };
        auto it = conv_psos.find(k);
        if (it != conv_psos.end()) return it->second;
        static NSString* const kNames[2] = {
            @"tf_conv1d_sg_f32_32x64",
            @"tf_conv1d_sg_f32_32x32",
        };
        auto pso = tfmetal::make_pipeline(ctx, kNames[tile_idx], &epi, 1);
        if (pso) conv_psos[k] = pso;
        return pso;
    }

    void prefold_styles_cpu(const float* ref_s) {
        const float* s_dec  = ref_s;
        const float* s_pred = ref_s + 128;
        uint8_t* dst_base = (uint8_t*)[b_style_folded contents];
        const uint8_t* w_base = (const uint8_t*)weights.ptr;

        std::memcpy(dst_base + style_pred_off, s_pred, 128 * sizeof(float));

        for (const auto& sl : adain_slots) {
            const float* s = sl.use_pred_style ? s_pred : s_dec;
            const float* W = (const float*)(w_base + sl.fc_w);
            const float* B = (const float*)(w_base + sl.fc_b);
            float* gp1  = (float*)(dst_base + sl.gp1_off);
            float* beta = (float*)(dst_base + sl.beta_off);
            int C = sl.C;
            for (int r = 0; r < C; ++r) {
                const float* wr = W + (size_t)r * 128;
                float acc = B[r];
                for (int k = 0; k < 128; ++k) acc += wr[k] * s[k];
                gp1[r] = 1.0f + acc;
            }
            for (int r = 0; r < C; ++r) {
                const float* wr = W + (size_t)(C + r) * 128;
                float acc = B[C + r];
                for (int k = 0; k < 128; ++k) acc += wr[k] * s[k];
                beta[r] = acc;
            }
        }
    }

    // False with the reason in ctx.last_error when one of the buffers could not be made.
    bool ensure_dynamic_buffers(int T_aln) {
        if (T_aln <= cap_aln) return true;
        tfmetal::Room room;
        int cap = std::max(256, ((T_aln + 63) / 64) * 64);
        cap_aln = cap;
        int cap_f0  = 2 * cap;
        int cap_up0 = 10 * cap_f0;     // 20 * cap
        int cap_up1 = 6 * cap_up0 + 1; // 120 * cap + 1
        int cap_wav = 300 * cap_f0;    // 600 * cap

        auto mkPriv = [&](size_t bytes) {
            return room.kept([ctx.device newBufferWithLength:std::max<size_t>(bytes, 256)
                                           options:MTLResourceStorageModePrivate]);
        };
        auto mkShared = [&](size_t bytes) {
            return room.kept([ctx.device newBufferWithLength:std::max<size_t>(bytes, 256)
                                           options:MTLResourceStorageModeShared]);
        };

        b_aln_idx = mkShared((size_t)cap * 4);
        b_gates_x = mkPriv((size_t)std::max(kMaxPh, cap) * 2048 * 4);
        b_en      = mkPriv((size_t)cap * 640 * 4);
        b_asr     = mkPriv((size_t)cap * 512 * 4);
        b_shared  = mkPriv((size_t)cap * 512 * 4);

        b_fn_a  = mkPriv((size_t)cap_f0 * 512 * 4);
        b_fn_b  = mkPriv((size_t)cap_f0 * 512 * 4);
        b_fn_c  = mkPriv((size_t)cap_f0 * 512 * 4);
        b_fn_sc = mkPriv((size_t)cap_f0 * 512 * 4);
        b_f0    = mkPriv((size_t)cap_f0 * 4);
        b_n     = mkPriv((size_t)cap_f0 * 4);
        b_f0_down = mkPriv((size_t)cap * 4);
        b_n_down  = mkPriv((size_t)cap * 4);
        b_asr_res = mkPriv((size_t)cap * 64 * 4);

        b_dec_in  = mkPriv((size_t)cap * 1090 * 4);
        b_dec_x   = mkPriv((size_t)cap_f0 * 1024 * 4);
        b_dec_mid = mkPriv((size_t)cap_f0 * 1090 * 4);
        b_dec_sc  = mkPriv((size_t)cap_f0 * 1024 * 4);

        b_phase_low  = mkPriv((size_t)cap_f0 * 9 * 4);
        b_har_source = mkPriv((size_t)cap_wav * 4);
        b_har        = mkPriv((size_t)cap_up1 * 22 * 4);

        size_t gen_elems = std::max((size_t)cap_up0 * 256, (size_t)cap_up1 * 128);
        b_gen_x   = mkPriv(gen_elems * 4);
        b_gen_src = mkPriv(gen_elems * 4);
        b_gen_rb  = mkPriv(gen_elems * 4);
        b_gen_mid = mkPriv(gen_elems * 4);
        b_gen_acc = mkPriv(gen_elems * 4);

        size_t xt_elems = std::max<size_t>({(size_t)cap_f0 * 1120, gen_elems});
        b_xt = mkPriv(xt_elems * 4);
        b_act = mkPriv(tfmetal::ResidualConv::input_bytes(gen_elems * 4)); // Metal clears new buffers
        b_gen_stats = mkPriv(gen_elems * 4 / 16 + 8 * 3 * 256 * 4); // a tile has 64 rows or more
        residual_conv.points = mkPriv(tfmetal::ResidualConv::points_bytes(gen_elems * 4));

        b_post         = mkPriv((size_t)cap_up1 * 22 * 4);
        b_istft_frames = mkPriv((size_t)cap_up1 * 20 * 4);
        b_audio_out    = mkShared((size_t)cap_wav * 4);
        if (room.has_room(ctx.last_error)) return true;
        drop_dynamic_buffers();
        return false;
    }

    // The next call makes them again.
    void drop_dynamic_buffers() {
        cap_aln = 0;
        cap_ext_noise_bytes = 0;
        tfmetal::Room::drop({&b_aln_idx, &b_gates_x, &b_en, &b_asr, &b_shared, &b_fn_a, &b_fn_b, &b_fn_c, &b_fn_sc, &b_f0, &b_n,
                             &b_f0_down, &b_n_down, &b_asr_res, &b_dec_in, &b_dec_x, &b_dec_mid, &b_dec_sc, &b_phase_low, &b_har_source,
                             &b_har, &b_gen_x, &b_gen_src, &b_gen_rb, &b_gen_mid, &b_gen_acc, &b_xt, &b_act, &b_gen_stats,
                             &residual_conv.points, &b_post, &b_istft_frames, &b_audio_out,
                             &b_ext_noise, &b_inputs});
    }

    MPSMatrixMultiplication* get_mps_mm(int M, int N, int K, double beta) {
        int b1 = (beta > 0.5) ? 1 : 0;
        MpsMmKey key { M, N, K, b1 };
        auto it = mps_mm_cache.find(key);
        if (it != mps_mm_cache.end()) return it->second;
        if (mps_mm_cache.size() > 512) mps_mm_cache.clear();
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
                                                                        transposeLeft:NO
                                                                       transposeRight:YES
                                                                           resultRows:(NSUInteger)M
                                                                        resultColumns:(NSUInteger)N
                                                                      interiorColumns:(NSUInteger)K
                                                                                alpha:1.0
                                                                                 beta:b1 ? 1.0 : 0.0];
        mps_mm_cache[key] = mm;
        return mm;
    }

    // ------------------------------------------------------------------
    // Encoding Helpers
    // ------------------------------------------------------------------
    void enc_mps_gemm_f32(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer> bA, NSUInteger a_off, int M, int K,
        id<MTLBuffer> bB, NSUInteger b_off, int N,
        id<MTLBuffer> bC, NSUInteger c_off,
        double beta = 0.0, size_t c_row_bytes_override = 0)
    {
        size_t rbA = (size_t)K * 4;
        size_t rbB = (size_t)K * 4;
        size_t rbC = c_row_bytes_override ? c_row_bytes_override : (size_t)N * 4;
        MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)M columns:(NSUInteger)K rowBytes:rbA dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)N columns:(NSUInteger)K rowBytes:rbB dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)M columns:(NSUInteger)N rowBytes:rbC dataType:MPSDataTypeFloat32];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bA offset:a_off descriptor:dA];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bB offset:b_off descriptor:dB];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bC offset:c_off descriptor:dC];
        MPSMatrixMultiplication* mm = get_mps_mm(M, N, K, beta);
        [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
    }

    void enc_add_bias(id<MTLCommandBuffer> cb, id<MTLBuffer> bY, NSUInteger b_off, int M, int N) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        BiasParams p { M, N };
        if ((N & 3) == 0) {
            [enc setComputePipelineState:pso_add_bias_v4];
            [enc setBuffer:bY offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:b_off atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            int n4 = N >> 2;
            [enc dispatchThreads:MTLSizeMake(n4, M, 1) threadsPerThreadgroup:MTLSizeMake(std::min(n4, 64), std::min(M, 4), 1)];
        } else {
            [enc setComputePipelineState:pso_add_bias];
            [enc setBuffer:bY offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:b_off atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(N, M, 1) threadsPerThreadgroup:MTLSizeMake(std::min(N, 64), std::min(M, 4), 1)];
        }
        [enc endEncoding];
    }

    void enc_fill_bias(id<MTLCommandBuffer> cb, id<MTLBuffer> bY, NSUInteger b_off, int M, int N) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        BiasParams p { M, N };
        if ((N & 3) == 0) {
            [enc setComputePipelineState:pso_fill_bias_v4];
            [enc setBuffer:bY offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:b_off atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            int n4 = N >> 2;
            [enc dispatchThreads:MTLSizeMake(n4, M, 1) threadsPerThreadgroup:MTLSizeMake(std::min(n4, 64), std::min(M, 4), 1)];
        } else {
            [enc setComputePipelineState:pso_fill_bias];
            [enc setBuffer:bY offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:b_off atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(N, M, 1) threadsPerThreadgroup:MTLSizeMake(std::min(N, 64), std::min(M, 4), 1)];
        }
        [enc endEncoding];
    }

    // Exact FP32 Conv1d (stride=1, dilation=1, same padding) via K shifted MPS FP32 GEMMs!
    void enc_conv1d_mps_f32(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer> bX, id<MTLBuffer> bY,
        NSUInteger w_off, NSUInteger b_off,
        int T, int C_in, int C_out, int K_sz)
    {
        enc_fill_bias(cb, bY, b_off, T, C_out);
        int pad = (K_sz - 1) / 2;
        size_t w_tap_bytes = (size_t)C_out * C_in * 4;
        for (int ki = 0; ki < K_sz; ++ki) {
            int shift = ki - pad;
            int t_out0 = std::max(0, -shift);
            int t_in0  = std::max(0,  shift);
            int rows   = T - std::abs(shift);
            if (rows <= 0) continue;
            enc_mps_gemm_f32(cb,
                             bX, (NSUInteger)t_in0 * C_in * 4, rows, C_in,
                             weights.buf, w_off + (NSUInteger)ki * w_tap_bytes, C_out,
                             bY, (NSUInteger)t_out0 * C_out * 4,
                             1.0);
        }
    }

    // BiLSTM: 1 MPS GEMM for W_ih (both dirs) + 1 GPU dispatch (2 TGs = fwd & rev in parallel!)
    // use_w16=true uses 1024-thread FP16 W_hh (4.2x faster, FP32 states/gates!); false uses 256t vec4 FP32.
    void enc_bilstm(id<MTLCommandBuffer> cb, const BiLstmOffsets& bl, id<MTLBuffer> bX, id<MTLBuffer> bOut, int T, bool use_w16 = true) {
        enc_mps_gemm_f32(cb, bX, 0, T, bl.C_in, weights.buf, bl.w_ih, 2048, b_gates_x, 0, 0.0);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        {
            BiasParams bp { T, 2048 };
            [enc setComputePipelineState:pso_add_bias_v4];
            [enc setBuffer:b_gates_x offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:bl.b atIndex:1];
            [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(2048 / 4, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        }
        {
            BiLstmParams lp { T, 256 };
            if (use_w16) {
                [enc setComputePipelineState:pso_bilstm_w16];
                [enc setBuffer:b_gates_x offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:bl.w_hh_f16 atIndex:1];
                [enc setBuffer:bOut offset:0 atIndex:2];
                [enc setBytes:&lp length:sizeof(lp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_bilstm];
                [enc setBuffer:b_gates_x offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:bl.w_hh atIndex:1];
                [enc setBuffer:bOut offset:0 atIndex:2];
                [enc setBytes:&lp length:sizeof(lp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        [enc endEncoding];
    }

    // Encode InstanceNorm partial reduction into specified partial buffers
    void enc_inorm_partial(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> bX, int T, int C,
                           id<MTLBuffer> bPd, id<MTLBuffer> bPd2) {
        int n_blocks = std::clamp(T / 256, 1, 64);
        InormParams ip { T, C, ((C + 31) / 32) * 32, n_blocks, 1e-5f, 0.2f };
        if ((C & 31) == 0 && T >= 1024) {
            [enc setComputePipelineState:pso_inorm_part_v4];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bPd offset:0 atIndex:1];
            [enc setBuffer:bPd2 offset:0 atIndex:2];
            [enc setBytes:&ip length:sizeof(ip) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(C / 32, n_blocks, 1) threadsPerThreadgroup:MTLSizeMake(8, 32, 1)];
        } else {
            [enc setComputePipelineState:pso_inorm_part];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bPd offset:0 atIndex:1];
            [enc setBuffer:bPd2 offset:0 atIndex:2];
            [enc setBytes:&ip length:sizeof(ip) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((C + 31) / 32, n_blocks, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
    }

    // Finalize AdaIN stats from precomputed partial buffers
    void enc_inorm_finalize_only(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> bX, int T, int slot_idx,
                                 id<MTLBuffer> bPd, id<MTLBuffer> bPd2) {
        const auto& sl = adain_slots[slot_idx];
        int n_blocks = std::clamp(T / 256, 1, 64);
        InormParams ip { T, sl.C, ((sl.C + 31) / 32) * 32, n_blocks, 1e-5f, 0.2f };
        [enc setComputePipelineState:pso_inorm_fin];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bPd offset:0 atIndex:1];
        [enc setBuffer:bPd2 offset:0 atIndex:2];
        [enc setBuffer:b_style_folded offset:sl.gp1_off atIndex:3];
        [enc setBuffer:b_style_folded offset:sl.beta_off atIndex:4];
        [enc setBuffer:b_eff_scale offset:0 atIndex:5];
        [enc setBuffer:b_eff_bias offset:0 atIndex:6];
        [enc setBytes:&ip length:sizeof(ip) atIndex:7];
        [enc dispatchThreads:MTLSizeMake(sl.C, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(sl.C, 256), 1, 1)];
    }

    // Encode InstanceNorm stats + AdaIN affine fold inside an open compute encoder
    void enc_inorm_adain_stats(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> bX, int T, int slot_idx) {
        const auto& sl = adain_slots[slot_idx];
        enc_inorm_partial(enc, bX, T, sl.C, b_inorm_pd, b_inorm_pd2);
        enc_inorm_finalize_only(enc, bX, T, slot_idx, b_inorm_pd, b_inorm_pd2);
    }

    // Sliding-window simdgroup_matrix Dilated Conv1d (FP32) inside an open compute encoder!
    void enc_conv1d_sg(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> bX, NSUInteger w_off, NSUInteger b_off,
        id<MTLBuffer> bOut, id<MTLBuffer> bSkip,
        int T, int C_in_pad, int C_out, int K_sz, int dilation, int pad,
        int epi, float scale = 1.0f)
    {
        // 32 rows also for long inputs: in FP32 a tile of 64 rows took 2.5 times as long on an M3 Pro.
        const int tile_idx = C_out <= 32, bm = 32, bn = C_out <= 32 ? 32 : 64, tpg = 128;
        int span = bm + (K_sz - 1) * dilation;
        size_t sA_bytes = (size_t)span * 128; // 32 floats * 4B (16-byte aligned!)

        Conv1dParams cp { T, C_in_pad, C_out, K_sz, dilation, pad, scale };
        [enc setComputePipelineState:get_conv_pso(tile_idx, epi)];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:weights.buf offset:b_off atIndex:2];
        [enc setBuffer:bOut offset:0 atIndex:3];
        [enc setBuffer:(bSkip ? bSkip : b_dummy) offset:0 atIndex:4];
        [enc setBytes:&cp length:sizeof(cp) atIndex:5];
        [enc setBuffer:b_dummy offset:0 atIndex:6];
        [enc setThreadgroupMemoryLength:sA_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((C_out + bn - 1) / bn, (T + bm - 1) / bm, 1)
            threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    }

    // Pure FP32 AdainResBlk1d (for Predictor F0/N)
    void enc_adain_resblk_f32(
        id<MTLCommandBuffer> cb,
        const AdainResBlkOffsets& blk,
        id<MTLBuffer> bX, id<MTLBuffer> bOut,
        int T_in)
    {
        int T_out = blk.upsample ? (2 * T_in) : T_in;
        // 1. Shortcut -> b_fn_sc
        if (blk.upsample) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            Up2Params up { T_in, blk.C_in, blk.C_in };
            [enc setComputePipelineState:pso_up2_f32];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:b_fn_c offset:0 atIndex:1];
            [enc setBytes:&up length:sizeof(up) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(blk.C_in / 4, T_out, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc endEncoding];
            if (blk.learned_sc) {
                enc_mps_gemm_f32(cb, b_fn_c, 0, T_out, blk.C_in, weights.buf, blk.sc_w, blk.C_out, b_fn_sc, 0, 0.0);
            } else {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:b_fn_c sourceOffset:0 toBuffer:b_fn_sc destinationOffset:0 size:(size_t)T_out * blk.C_out * 4];
                [blit endEncoding];
            }
        } else if (blk.learned_sc) {
            enc_mps_gemm_f32(cb, bX, 0, T_in, blk.C_in, weights.buf, blk.sc_w, blk.C_out, b_fn_sc, 0, 0.0);
        } else {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:bX sourceOffset:0 toBuffer:b_fn_sc destinationOffset:0 size:(size_t)T_in * blk.C_out * 4];
            [blit endEncoding];
        }

        // 2. norm1 + lrelu(0.2) (+ pool if upsample) -> b_fn_c
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            enc_inorm_adain_stats(enc, bX, T_in, blk.norm1_slot);
            InormParams ip { T_in, blk.C_in, blk.C_in, 1, 1e-5f, 0.2f };
            id<MTLBuffer> norm1_dst = blk.upsample ? b_fn_b : b_fn_c;
            [enc setComputePipelineState:pso_adain_lrelu_f32];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:b_eff_scale offset:0 atIndex:1];
            [enc setBuffer:b_eff_bias offset:0 atIndex:2];
            [enc setBuffer:norm1_dst offset:0 atIndex:3];
            [enc setBytes:&ip length:sizeof(ip) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(blk.C_in, T_in, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            if (blk.upsample) {
                DwPoolParams dp { T_in, blk.C_in, blk.C_in };
                [enc setComputePipelineState:pso_dw_pool_f32];
                [enc setBuffer:b_fn_b offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:blk.pool_w atIndex:1];
                [enc setBuffer:weights.buf offset:blk.pool_b atIndex:2];
                [enc setBuffer:b_fn_c offset:0 atIndex:3];
                [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(blk.C_in, T_out, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }
            [enc endEncoding];
        }

        // 3. conv1 (FP32 MPS) -> b_fn_b
        enc_conv1d_mps_f32(cb, b_fn_c, b_fn_b, blk.conv1_w, blk.conv1_b, T_out, blk.C_in, blk.C_out, 3);

        // 4. norm2 + lrelu(0.2) -> b_fn_c
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            enc_inorm_adain_stats(enc, b_fn_b, T_out, blk.norm2_slot);
            InormParams ip { T_out, blk.C_out, blk.C_out, 1, 1e-5f, 0.2f };
            [enc setComputePipelineState:pso_adain_lrelu_f32];
            [enc setBuffer:b_fn_b offset:0 atIndex:0];
            [enc setBuffer:b_eff_scale offset:0 atIndex:1];
            [enc setBuffer:b_eff_bias offset:0 atIndex:2];
            [enc setBuffer:b_fn_c offset:0 atIndex:3];
            [enc setBytes:&ip length:sizeof(ip) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(blk.C_out, T_out, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc endEncoding];
        }

        // 5. conv2 (FP32 MPS) -> bOut, then (bOut + b_fn_sc) * rsqrt(2)
        enc_conv1d_mps_f32(cb, b_fn_c, bOut, blk.conv2_w, blk.conv2_b, T_out, blk.C_out, blk.C_out, 3);
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            int N4 = (T_out * blk.C_out) >> 2;
            [enc setComputePipelineState:pso_res_rsqrt2];
            [enc setBuffer:bOut offset:0 atIndex:0];
            [enc setBuffer:b_fn_sc offset:0 atIndex:1];
            [enc setBytes:&N4 length:sizeof(N4) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(N4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
    }

    // AdainResBlk1d (for Decoder encode & decode[0..3])
    void enc_adain_resblk_dec(
        id<MTLCommandBuffer> cb,
        const AdainResBlkOffsets& blk,
        id<MTLBuffer> bX, id<MTLBuffer> bOut,
        int T_in)
    {
        int T_out = blk.upsample ? (2 * T_in) : T_in;
        // 1. Shortcut: pad/upsample -> b_xt -> MPS sc -> b_dec_sc
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            Up2Params up { T_in, blk.C_in, blk.C_in_pad };
            [enc setComputePipelineState:(blk.upsample ? pso_up2_pad : pso_pad)];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:b_xt offset:0 atIndex:1];
            [enc setBytes:&up length:sizeof(up) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(blk.C_in_pad, T_out, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc endEncoding];
        }
        enc_mps_gemm_f32(cb, b_xt, 0, T_out, blk.C_in_pad, weights.buf, blk.sc_w, blk.C_out, b_dec_sc, 0, 0.0);

        // 2. Entire residual path in ONE compute encoder!
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        enc_inorm_adain_stats(enc, bX, T_in, blk.norm1_slot);
        if (blk.upsample) {
            InormParams ip { T_in, blk.C_in, blk.C_in, 1, 1e-5f, 0.2f };
            [enc setComputePipelineState:pso_adain_lrelu_f32];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:b_eff_scale offset:0 atIndex:1];
            [enc setBuffer:b_eff_bias offset:0 atIndex:2];
            [enc setBuffer:b_dec_mid offset:0 atIndex:3];
            [enc setBytes:&ip length:sizeof(ip) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(blk.C_in, T_in, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            DwPoolParams dp { T_in, blk.C_in, blk.C_in_pad };
            [enc setComputePipelineState:pso_dw_pool_pad];
            [enc setBuffer:b_dec_mid offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:blk.pool_w atIndex:1];
            [enc setBuffer:weights.buf offset:blk.pool_b atIndex:2];
            [enc setBuffer:b_xt offset:0 atIndex:3];
            [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(blk.C_in_pad, T_out, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        } else {
            InormParams ip { T_in, blk.C_in, blk.C_in_pad, 1, 1e-5f, 0.2f };
            [enc setComputePipelineState:pso_adain_lrelu_pad];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:b_eff_scale offset:0 atIndex:1];
            [enc setBuffer:b_eff_bias offset:0 atIndex:2];
            [enc setBuffer:b_xt offset:0 atIndex:3];
            [enc setBytes:&ip length:sizeof(ip) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(blk.C_in_pad, T_in, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
        // conv1 -> b_dec_mid (FP32)
        enc_conv1d_sg(enc, b_xt, blk.conv1_w, blk.conv1_b, b_dec_mid, nil,
                      T_out, blk.C_in_pad, blk.C_out, 3, 1, 1, 0 /*CEPI_STORE_F32*/);
        // norm2 + lrelu -> b_xt (vectorized since C_out is 1024 or 512!)
        enc_inorm_adain_stats(enc, b_dec_mid, T_out, blk.norm2_slot);
        {
            InormParams ip { T_out, blk.C_out, blk.C_out, 1, 1e-5f, 0.2f };
            [enc setComputePipelineState:pso_adain_lrelu_v4];
            [enc setBuffer:b_dec_mid offset:0 atIndex:0];
            [enc setBuffer:b_eff_scale offset:0 atIndex:1];
            [enc setBuffer:b_eff_bias offset:0 atIndex:2];
            [enc setBuffer:b_xt offset:0 atIndex:3];
            [enc setBytes:&ip length:sizeof(ip) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(blk.C_out / 4, T_out, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
        // conv2 + fused (y + b_dec_sc) * rsqrt(2) -> bOut!
        enc_conv1d_sg(enc, b_xt, blk.conv2_w, blk.conv2_b, bOut, b_dec_sc,
                      T_out, blk.C_out, blk.C_out, 3, 1, 1, 2 /*CEPI_SC_SCALE_F32*/, 0.7071067811865475f);
        [enc endEncoding];
    }

    // b_act = snake(x * scale + bias) of the last enc_inorm_*
    void enc_adain_snake(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> bX, NSUInteger alpha_off, int T, int C) {
        const NSUInteger columns = (NSUInteger)C / 4;
        InormParams ip { T, C, C, 1, 1e-5f, 0.0f };
        [enc setComputePipelineState:pso_adain_snake];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:b_eff_scale offset:0 atIndex:1];
        [enc setBuffer:b_eff_bias offset:0 atIndex:2];
        [enc setBuffer:weights.buf offset:alpha_off atIndex:3];
        [enc setBuffer:b_act offset:tfmetal::ResidualConv::kStart atIndex:4];
        [enc setBytes:&ip length:sizeof(ip) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(columns, (NSUInteger)(T + tfmetal::ResidualConv::kZeroRows), 1)
            threadsPerThreadgroup:MTLSizeMake(columns, 512 / columns, 1)];
    }

    // AdaIN from the statistics that a convolution left in b_gen_stats (tiles > 0), or from those of bX itself
    void enc_gen_adain(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> bX, int T, int slot_idx, int tiles) {
        if (!tiles) return enc_inorm_adain_stats(enc, bX, T, slot_idx);
        const auto& sl = adain_slots[slot_idx];
        InormParams ip { T, sl.C, sl.C, tiles, 1e-5f, 0.0f };
        [enc setComputePipelineState:pso_inorm_fin_tiles];
        [enc setBuffer:b_gen_stats offset:0 atIndex:0];
        [enc setBuffer:b_style_folded offset:sl.gp1_off atIndex:1];
        [enc setBuffer:b_style_folded offset:sl.beta_off atIndex:2];
        [enc setBuffer:b_eff_scale offset:0 atIndex:3];
        [enc setBuffer:b_eff_bias offset:0 atIndex:4];
        [enc setBytes:&ip length:sizeof(ip) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)sl.C / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    // bOut = conv(snake(adain(bX))) + bSkip + (add ? bOut : 0). bSkip may be nil or bOut.
    // Returns the tiles whose statistics are in b_gen_stats: with `stats` and 7 taps or more, else 0.
    int enc_gen_conv(id<MTLComputeCommandEncoder> enc, const GenResBlockOffsets& rb, int T, int dilation, id<MTLBuffer> bX,
                     NSUInteger alpha_off, NSUInteger w_off, NSUInteger b_off, id<MTLBuffer> bSkip, bool add, id<MTLBuffer> bOut,
                     bool stats) {
        using RC = tfmetal::ResidualConv;
        const int groups = RC::groups(rb.K_sz);
        tfmetal::TfConvParams p { T, rb.C, rb.C, rb.K_sz, dilation, 1, rb.K_sz / 2 * dilation, bSkip != nil, add,
                                  groups && stats ? tfmetal::TF_END_STATS : tfmetal::TF_END_STORE, 0.0f, groups };
        if (groups) {
            const NSUInteger columns = (NSUInteger)rb.C / 4;
            p.plane = RC::plane(p);
            [enc setComputePipelineState:pso_toom_adain_snake];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:residual_conv.points offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc setBuffer:b_eff_scale offset:0 atIndex:3];
            [enc setBuffer:b_eff_bias offset:0 atIndex:4];
            [enc setBuffer:weights.buf offset:alpha_off atIndex:5];
            [enc dispatchThreads:MTLSizeMake(columns, (NSUInteger)RC::input_rows(p), 1)
                threadsPerThreadgroup:MTLSizeMake(columns, 256 / columns, 1)];
        } else {
            enc_adain_snake(enc, bX, alpha_off, T, rb.C);
        }
        // Without an activation at the end, the buffer for alpha is not used, and the one for it only with TF_END_STATS.
        residual_conv.encode(ctx, enc, p, weights.buf, groups ? nil : b_act, RC::kStart, w_off, b_off, b_off,
                             b_gen_stats, bSkip ? bSkip : bOut, bOut, 0);
        return p.end == tfmetal::TF_END_STATS ? (RC::toom_rows(p) + RC::toom_tile(p) - 1) / RC::toom_tile(p) : 0;
    }

    // ISTFTNet AdaINResBlock1: three times x += conv2(snake(adain(conv1(snake(adain(x)))))).
    // With bSrcIn the first step reads bSrcIn, whose partial statistics are in b_inorm_pd_mrf, and the last one
    // writes to bAccOut (mrf_init) or adds to it.
    void run_gen_resblock(
        __strong id<MTLCommandBuffer>& cb,
        const GenResBlockOffsets& rb,
        id<MTLBuffer> bX,
        int T,
        bool commit_per_substep,
        bool commit_per_conv,
        id<MTLBuffer> bSrcIn = nil,
        id<MTLBuffer> bAccOut = nil,
        bool mrf_init = false)
    {
        static const int kDil[3] = { 1, 3, 5 };
        int tiles = 0;
        for (int m = 0; m < 3; ++m) {
            id<MTLBuffer> cur_in = (m == 0 && bSrcIn != nil) ? bSrcIn : bX;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (m == 0 && bSrcIn != nil) {
                enc_inorm_finalize_only(enc, cur_in, T, rb.a1_slot[0], b_inorm_pd_mrf, b_inorm_pd2_mrf);
            } else {
                enc_gen_adain(enc, cur_in, T, rb.a1_slot[m], tiles);
            }
            tiles = enc_gen_conv(enc, rb, T, kDil[m], cur_in, rb.alpha1[m], rb.c1_w[m], rb.c1_b[m], nil, false, b_gen_mid, true);

            if (commit_per_conv) {
                [enc endEncoding];
                sent_cbs.push_back(cb); [cb commit];
                cb = [ctx.queue commandBuffer];
                enc = [cb computeCommandEncoder];
            }

            enc_gen_adain(enc, b_gen_mid, T, rb.a2_slot[m], tiles);
            const bool to_acc = m == 2 && bAccOut != nil;
            tiles = enc_gen_conv(enc, rb, T, 1, b_gen_mid, rb.alpha2[m], rb.c2_w[m], rb.c2_b[m], cur_in, to_acc && !mrf_init,
                                 to_acc ? bAccOut : bX, m < 2);
            [enc endEncoding];

            if (commit_per_substep || commit_per_conv) {
                sent_cbs.push_back(cb); [cb commit];
                cb = [ctx.queue commandBuffer];
            }
        }
    }

    bool init(const char* common_msl_path, const char* conv1d_msl_path, const char* kokoro_msl_path, const char* tfw_path) {
        if (!tfw_path || tfw_path[0] == '\0') {
            ctx.last_error = "Invalid .tfw path";
            return false;
        }
        std::string p_common = tfmetal::resolve_shader_path(common_msl_path, "tf_metal_common.metal", "kokoro");
        std::string p_conv1d = tfmetal::resolve_shader_path(conv1d_msl_path, "tf_metal_conv1d.metal", "kokoro");
        std::string p_kokoro = tfmetal::resolve_shader_path(kokoro_msl_path, "tf_kokoro.metal", "kokoro");
        std::string s_common = read_text_file(p_common.c_str());
        std::string s_conv1d = read_text_file(p_conv1d.c_str());
        std::string s_kokoro = read_text_file(p_kokoro.c_str());
        if (s_common.empty() || s_conv1d.empty() || s_kokoro.empty()) {
            ctx.last_error = "Failed to read MSL source files";
            return false;
        }
        std::string src = s_common + "\n" + s_conv1d + "\n" + s_kokoro;

        // Content-addressed persistent MTLBinaryArchive cache
        char hbuf[32];
        snprintf(hbuf, sizeof(hbuf), "%016llx", (unsigned long long)fnv1a64(src));
        std::string arch_path = tfmetal::archive_cache_path(std::string("kokoro_") + hbuf + ".metallib");

        if (!tfmetal::init_context(ctx, src, arch_path)) return false;
        if (!tfmetal::mmap_weights(ctx, tfw_path, weights)) return false;
        if (!parse_tfw_json_offsets(std::string(tfw_path) + ".json", offsets)) {
            ctx.last_error = "Failed to parse .tfw.json offset table";
            return false;
        }

        // Bind all tensor offsets & build AdaIN style folding table
        bert_word = off("bert.emb.word"); bert_pos = off("bert.emb.pos");
        bert_emb_ln_w = off("bert.emb.ln_w"); bert_emb_ln_b = off("bert.emb.ln_b");
        bert_map_w = off("bert.emb.map_w"); bert_map_b = off("bert.emb.map_b");
        bert_qkv_w = off("bert.layer.qkv_w"); bert_qkv_b = off("bert.layer.qkv_b");
        bert_out_w = off("bert.layer.out_w"); bert_out_b = off("bert.layer.out_b");
        bert_attn_ln_w = off("bert.layer.attn_ln_w"); bert_attn_ln_b = off("bert.layer.attn_ln_b");
        bert_ffn_w = off("bert.layer.ffn_w"); bert_ffn_b = off("bert.layer.ffn_b");
        bert_ffn_out_w = off("bert.layer.ffn_out_w"); bert_ffn_out_b = off("bert.layer.ffn_out_b");
        bert_full_ln_w = off("bert.layer.full_ln_w"); bert_full_ln_b = off("bert.layer.full_ln_b");
        bert_enc_w = off("bert_enc.w"); bert_enc_b = off("bert_enc.b");

        tenc_emb = off("tenc.emb");
        for (int i = 0; i < 3; ++i) {
            std::string p = "tenc.cnn." + std::to_string(i);
            tenc_cnn_w[i] = off(p + ".w"); tenc_cnn_b[i] = off(p + ".b");
            tenc_cnn_lng[i] = off(p + ".ln_g"); tenc_cnn_lnb[i] = off(p + ".ln_b");
        }
        tenc_lstm = load_bilstm("tenc.lstm", 512);

        for (int i = 0; i < 3; ++i) {
            pred_dur_lstm[i] = load_bilstm("pred.dur_lstm." + std::to_string(i), 640);
            pred_dur_aln_slot[i] = register_adain("pred.dur_aln." + std::to_string(i), 512, true);
        }
        pred_lstm = load_bilstm("pred.lstm", 640);
        pred_dur_proj_w = off("pred.dur_proj.w"); pred_dur_proj_b = off("pred.dur_proj.b");
        pred_shared = load_bilstm("pred.shared", 640);

        pred_f0[0] = load_adain_resblk("pred.f0.0", 512, 512, false, false, true);
        pred_f0[1] = load_adain_resblk("pred.f0.1", 512, 256, true,  true,  true);
        pred_f0[2] = load_adain_resblk("pred.f0.2", 256, 256, false, false, true);
        pred_n[0]  = load_adain_resblk("pred.n.0",  512, 512, false, false, true);
        pred_n[1]  = load_adain_resblk("pred.n.1",  512, 256, true,  true,  true);
        pred_n[2]  = load_adain_resblk("pred.n.2",  256, 256, false, false, true);
        pred_f0_proj_w = off("pred.f0_proj.w"); pred_f0_proj_b = off("pred.f0_proj.b");
        pred_n_proj_w  = off("pred.n_proj.w");  pred_n_proj_b  = off("pred.n_proj.b");

        dec_f0_conv_w = off("dec.f0_conv.w"); dec_f0_conv_b = off("dec.f0_conv.b");
        dec_n_conv_w  = off("dec.n_conv.w");  dec_n_conv_b  = off("dec.n_conv.b");
        dec_asr_res_w = off("dec.asr_res.w"); dec_asr_res_b = off("dec.asr_res.b");
        dec_encode    = load_adain_resblk("dec.encode",   514,  1024, false, true, false);
        dec_decode[0] = load_adain_resblk("dec.decode.0", 1090, 1024, false, true, false);
        dec_decode[1] = load_adain_resblk("dec.decode.1", 1090, 1024, false, true, false);
        dec_decode[2] = load_adain_resblk("dec.decode.2", 1090, 1024, false, true, false);
        dec_decode[3] = load_adain_resblk("dec.decode.3", 1090, 512,  true,  true, false);

        gen_ms_w = off("gen.m_source.w"); gen_ms_b = off("gen.m_source.b");
        for (int i = 0; i < 2; ++i) {
            gen_ups_w[i] = off("gen.ups." + std::to_string(i) + ".w");
            gen_ups_b[i] = off("gen.ups." + std::to_string(i) + ".b");
            gen_nc_w[i]  = off("gen.noise_convs." + std::to_string(i) + ".w");
            gen_nc_b[i]  = off("gen.noise_convs." + std::to_string(i) + ".b");
        }
        gen_noise_res[0] = load_gen_resblock("gen.noise_res.0", 256, 7);
        gen_noise_res[1] = load_gen_resblock("gen.noise_res.1", 128, 11);
        static const int kRbK[3] = { 3, 7, 11 };
        for (int j = 0; j < 3; ++j) {
            gen_resblocks[j]     = load_gen_resblock("gen.resblocks." + std::to_string(j),     256, kRbK[j]);
            gen_resblocks[3 + j] = load_gen_resblock("gen.resblocks." + std::to_string(3 + j), 128, kRbK[j]);
        }
        gen_conv_post_w = off("gen.conv_post.w");
        gen_conv_post_b = off("gen.conv_post.b");

        style_buf_bytes = (style_buf_bytes + 15) & ~(NSUInteger)15;
        style_pred_off = style_buf_bytes;
        style_buf_bytes += 128 * 4;
        b_style_folded = [ctx.device newBufferWithLength:style_buf_bytes options:MTLResourceStorageModeShared];
        if (!b_style_folded) {
            ctx.last_error = "No memory for the styles of Kokoro";
            return false;
        }

        // Compile all pipelines (loaded instantaneously from MTLBinaryArchive after first run!)
        auto mk = [&](NSString* fn) -> id<MTLComputePipelineState> {
            return tfmetal::make_pipeline(ctx, fn);
        };
        pso_conv1d_f32          = mk(@"tf_conv1d_f32");
        pso_conv1d_strided_sg_f32 = mk(@"tf_conv1d_strided_sg_f32");
        pso_conv_t1d            = mk(@"tf_conv_transpose1d_sg_f32_32x64");
        pso_col2im              = mk(@"tf_col2im_transpose1d_f32");
        pso_dw_pool_f32         = mk(@"tf_dw_conv_transpose1d_k3_s2_f32");
        pso_dw_pool_pad         = mk(@"tf_dw_conv_transpose1d_k3_s2_pad_f32");
        pso_inorm_part          = mk(@"tf_inorm_partial_f32");
        pso_inorm_part_v4       = mk(@"tf_inorm_partial_vec4_f32");
        pso_inorm_fin           = mk(@"tf_inorm_finalize_adain_f32");
        pso_inorm_fin_tiles     = mk(@"tf_inorm_finalize_tiles_f32");
        pso_toom_adain_snake    = mk(@"kk_toom_input_adain_snake_f32");
        pso_adain_snake         = mk(@"tf_adain_snake_zeros_f32");
        pso_adain_lrelu_pad     = mk(@"tf_adain_lrelu_pad_f32");
        pso_adain_lrelu_v4      = mk(@"tf_adain_lrelu_vec4_f32");
        pso_adain_lrelu_f32     = mk(@"tf_adain_lrelu_f32");
        pso_lrelu_scale_v4      = mk(@"tf_lrelu_scale_vec4_f32");
        pso_lrelu_inp           = mk(@"tf_lrelu_f32_inplace");
        pso_bilstm              = mk(@"tf_bilstm_h256_f32");
        pso_bilstm_w16          = mk(@"tf_bilstm_h256_w16_f32");

        pso_albert_emb      = mk(@"kk_albert_embed_ln_f32");
        pso_add_bias        = mk(@"kk_add_bias_f32");
        pso_add_bias_v4     = mk(@"kk_add_bias_vec4_f32");
        pso_fill_bias       = mk(@"kk_fill_bias_f32");
        pso_fill_bias_v4    = mk(@"kk_fill_bias_vec4_f32");
        pso_gelu_new        = mk(@"kk_add_bias_gelu_new_f32");
        pso_res_ln          = mk(@"kk_res_bias_ln_f32");
        pso_albert_attn     = mk(@"kk_albert_attn_f32");
        pso_tenc_emb        = mk(@"kk_tenc_embed_f32");
        pso_ln_lrelu        = mk(@"kk_ln_lrelu_inplace_f32");
        pso_cat_style       = mk(@"kk_concat_style_f32");
        pso_adaln_cat       = mk(@"kk_adaln_concat_style_f32");
        pso_align_gather    = mk(@"kk_align_gather_f32");
        pso_up2_f32         = mk(@"kk_upsample2_f32");
        pso_up2_pad         = mk(@"kk_upsample2_pad_f32");
        pso_pad             = mk(@"kk_pad_f32");
        pso_res_rsqrt2      = mk(@"kk_res_add_rsqrt2_f32");
        pso_cat_dec_enc     = mk(@"kk_concat_dec_encode_f32");
        pso_cat_dec_dec     = mk(@"kk_concat_dec_decode_f32");
        pso_f0_cumsum       = mk(@"kk_f0_phase_cumsum_f32");
        pso_m_source        = mk(@"kk_m_source_gen_f32");
        pso_stft_fwd        = mk(@"kk_stft20_forward_f32");
        pso_istft_frames    = mk(@"kk_istft20_frames_f32");
        pso_istft_ola       = mk(@"kk_istft20_ola_f32");
        pso_zero            = mk(@"kk_zero_f32");
        pso_add_scaled      = mk(@"kk_add_scaled_f32");

        // Pre-warm all needed Conv1d PSOs into the binary archive!
        for (int ti : {0, 1}) {
            for (int epi : {0, 1, 2, 6, 7}) {
                if (!get_conv_pso(ti, epi)) return false;
            }
        }
        if (!pso_conv1d_f32 || !pso_conv1d_strided_sg_f32 || !pso_conv_t1d ||
            !pso_col2im || !pso_bilstm || !pso_albert_attn || !pso_istft_ola ||
            !residual_conv.init(ctx) || !pso_inorm_fin_tiles || !pso_toom_adain_snake || !pso_adain_snake || !pso_adain_lrelu_v4 || !pso_lrelu_scale_v4 ||
            !pso_add_bias_v4 || !pso_fill_bias_v4) return false;
        tfmetal::save_archive(ctx);

        // Allocate static frontend buffers
        tfmetal::Room room;
        auto mkP = [&](size_t b) { return room.kept([ctx.device newBufferWithLength:b options:MTLResourceStorageModePrivate]); };
        auto mkS = [&](size_t b) { return room.kept([ctx.device newBufferWithLength:b options:MTLResourceStorageModeShared]); };
        dur_row_bytes = [MPSMatrixDescriptor rowBytesForColumns:50 dataType:MPSDataTypeFloat32];
        b_input_ids  = mkS(kMaxPh * 4);
        b_bert_emb   = mkP(kMaxPh * 128 * 4);
        b_bert_x     = mkP(kMaxPh * 768 * 4);
        b_bert_mid   = mkP(kMaxPh * 768 * 4);
        b_bert_qkv   = mkP(kMaxPh * 2304 * 4);
        b_bert_ctx   = mkP(kMaxPh * 768 * 4);
        b_bert_proj  = mkP(kMaxPh * 768 * 4);
        b_bert_ffn   = mkP(kMaxPh * 2048 * 4);
        b_d_en       = mkP(kMaxPh * 512 * 4);
        b_dur_d      = mkP(kMaxPh * 640 * 4);
        b_lstm_out   = mkP(kMaxPh * 512 * 4);
        b_dur_logits = mkS((size_t)kMaxPh * dur_row_bytes);
        b_tenc_a     = mkP(kMaxPh * 512 * 4);
        b_tenc_b     = mkP(kMaxPh * 512 * 4);
        b_t_en       = mkP(kMaxPh * 512 * 4);
        b_inorm_pd     = mkP(64 * 1120 * 4);
        b_inorm_pd2    = mkP(64 * 1120 * 4);
        b_inorm_pd_mrf = mkP(64 * 256 * 4);
        b_inorm_pd2_mrf= mkP(64 * 256 * 4);
        b_eff_scale    = mkP(1120 * 4);
        b_eff_bias     = mkP(1120 * 4);
        b_dummy        = mkP(256);

        return room.has_room(ctx.last_error) && ensure_dynamic_buffers(256);
    }

    int synthesize(
        const int* input_ids, int T_ph,
        const float* ref_s, float speed,
        int commit_mode, uint32_t seed,
        const float* ext_noise, int ext_noise_len,
        float* out_audio, int max_audio,
        int* out_pred_dur,
        double* out_ms_front, double* out_ms_gen,
        // Optional debug stage dumps (nullptr in normal inference)
        float* dbg_bert = nullptr,
        float* dbg_ten = nullptr,
        float* dbg_f0 = nullptr,
        float* dbg_n = nullptr,
        float* dbg_dec = nullptr,
        float* dbg_har_src = nullptr)
    {
        sent_cbs.clear();  // intermediate commits of this call, checked by cb_chain_failed
        if (T_ph <= 0 || T_ph > kMaxPh) {
            ctx.last_error = "T_ph out of bounds [1..512]";
            return -1;
        }
        // speed divides predicted durations: non-finite / tiny values would explode the
        // alignment length (host + GPU buffer overflow). Same contract as the CUDA engine.
        if (!std::isfinite(speed) || speed < 0.1f || speed > 10.0f) {
            ctx.last_error = "speed must be finite and in [0.1, 10.0]";
            return -1;
        }
        using clk = std::chrono::steady_clock;
        auto t_start = clk::now();
        // The first pass uses some of them too, and a failed call dropped them.
        if (!ensure_dynamic_buffers(1)) return -1;

        // Optional debug copy for bert & t_en
        id<MTLBuffer> b_dbg_bert = nil, b_dbg_ten = nil;
        if (dbg_bert) b_dbg_bert = [ctx.device newBufferWithLength:(size_t)T_ph * 768 * 4 options:MTLResourceStorageModeShared];
        if (dbg_ten) b_dbg_ten = [ctx.device newBufferWithLength:(size_t)T_ph * 512 * 4 options:MTLResourceStorageModeShared];
        if ((dbg_bert && !b_dbg_bert) || (dbg_ten && !b_dbg_ten)) {
            ctx.last_error = "No memory for the stages of Kokoro";
            return -1;
        }

        // 1. Pre-fold all AdaIN (1+gamma, beta) on CPU (~0.08 ms)
        prefold_styles_cpu(ref_s);
        std::memcpy([b_input_ids contents], input_ids, (size_t)T_ph * 4);

        // =================================================================
        // CB #1: ALBERT (12L) + bert_encoder + DurationEncoder + pred.lstm + dur_proj + TextEncoder
        // =================================================================
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];

        // ALBERT embeddings + LN + map_in
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            AlbertEmbParams ep { T_ph, 1e-12f };
            [enc setComputePipelineState:pso_albert_emb];
            [enc setBuffer:b_input_ids offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:bert_word atIndex:1];
            [enc setBuffer:weights.buf offset:bert_pos atIndex:2];
            [enc setBuffer:weights.buf offset:bert_emb_ln_w atIndex:3];
            [enc setBuffer:weights.buf offset:bert_emb_ln_b atIndex:4];
            [enc setBuffer:b_bert_emb offset:0 atIndex:5];
            [enc setBytes:&ep length:sizeof(ep) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(T_ph, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }
        enc_mps_gemm_f32(cb, b_bert_emb, 0, T_ph, 128, weights.buf, bert_map_w, 768, b_bert_x, 0, 0.0);
        enc_add_bias(cb, b_bert_x, bert_map_b, T_ph, 768);

        // 12 shared ALBERT layers
        for (int l = 0; l < 12; ++l) {
            enc_mps_gemm_f32(cb, b_bert_x, 0, T_ph, 768, weights.buf, bert_qkv_w, 2304, b_bert_qkv, 0, 0.0);
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_albert_attn];
                [enc setBuffer:b_bert_qkv offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:bert_qkv_b atIndex:1];
                [enc setBuffer:b_bert_ctx offset:0 atIndex:2];
                [enc setBytes:&T_ph length:sizeof(T_ph) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T_ph, 12, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
            }
            enc_mps_gemm_f32(cb, b_bert_ctx, 0, T_ph, 768, weights.buf, bert_out_w, 768, b_bert_proj, 0, 0.0);
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                ResLnParams rp { T_ph, 768, 1e-12f };
                [enc setComputePipelineState:pso_res_ln];
                [enc setBuffer:b_bert_x offset:0 atIndex:0];
                [enc setBuffer:b_bert_proj offset:0 atIndex:1];
                [enc setBuffer:weights.buf offset:bert_out_b atIndex:2];
                [enc setBuffer:weights.buf offset:bert_attn_ln_w atIndex:3];
                [enc setBuffer:weights.buf offset:bert_attn_ln_b atIndex:4];
                [enc setBuffer:b_bert_mid offset:0 atIndex:5];
                [enc setBytes:&rp length:sizeof(rp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(T_ph, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            enc_mps_gemm_f32(cb, b_bert_mid, 0, T_ph, 768, weights.buf, bert_ffn_w, 2048, b_bert_ffn, 0, 0.0);
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                BiasParams bp { T_ph, 2048 };
                [enc setComputePipelineState:pso_gelu_new];
                [enc setBuffer:b_bert_ffn offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:bert_ffn_b atIndex:1];
                [enc setBytes:&bp length:sizeof(bp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(2048, T_ph, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                [enc endEncoding];
            }
            enc_mps_gemm_f32(cb, b_bert_ffn, 0, T_ph, 2048, weights.buf, bert_ffn_out_w, 768, b_bert_proj, 0, 0.0);
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                ResLnParams rp { T_ph, 768, 1e-12f };
                [enc setComputePipelineState:pso_res_ln];
                [enc setBuffer:b_bert_mid offset:0 atIndex:0];
                [enc setBuffer:b_bert_proj offset:0 atIndex:1];
                [enc setBuffer:weights.buf offset:bert_ffn_out_b atIndex:2];
                [enc setBuffer:weights.buf offset:bert_full_ln_w atIndex:3];
                [enc setBuffer:weights.buf offset:bert_full_ln_b atIndex:4];
                [enc setBuffer:b_bert_x offset:0 atIndex:5];
                [enc setBytes:&rp length:sizeof(rp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(T_ph, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
        }

        // bert_encoder -> b_d_en[T_ph, 512]
        enc_mps_gemm_f32(cb, b_bert_x, 0, T_ph, 768, weights.buf, bert_enc_w, 512, b_d_en, 0, 0.0);
        enc_add_bias(cb, b_d_en, bert_enc_b, T_ph, 512);
        if (commit_mode >= 2) {
            sent_cbs.push_back(cb); [cb commit];
            cb = [ctx.queue commandBuffer];
        }

        // DurationEncoder: cat([d_en, s_pred]) -> 3x (BiLSTM + AdaLN + cat(s_pred))
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_cat_style];
            [enc setBuffer:b_d_en offset:0 atIndex:0];
            [enc setBuffer:b_style_folded offset:style_pred_off atIndex:1];
            [enc setBuffer:b_dur_d offset:0 atIndex:2];
            [enc setBytes:&T_ph length:sizeof(T_ph) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(640 / 4, T_ph, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc endEncoding];
        }
        for (int i = 0; i < 3; ++i) {
            enc_bilstm(cb, pred_dur_lstm[i], b_dur_d, b_lstm_out, T_ph);
            const auto& sl = adain_slots[pred_dur_aln_slot[i]];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ResLnParams rp { T_ph, 512, 1e-5f };
            [enc setComputePipelineState:pso_adaln_cat];
            [enc setBuffer:b_lstm_out offset:0 atIndex:0];
            [enc setBuffer:b_style_folded offset:sl.gp1_off atIndex:1];
            [enc setBuffer:b_style_folded offset:sl.beta_off atIndex:2];
            [enc setBuffer:b_style_folded offset:style_pred_off atIndex:3];
            [enc setBuffer:b_dur_d offset:0 atIndex:4];
            [enc setBytes:&rp length:sizeof(rp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(T_ph, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        // predictor.lstm + duration_proj -> b_dur_logits
        enc_bilstm(cb, pred_lstm, b_dur_d, b_lstm_out, T_ph);
        enc_mps_gemm_f32(cb, b_lstm_out, 0, T_ph, 512, weights.buf, pred_dur_proj_w, 50, b_dur_logits, 0, 0.0, dur_row_bytes);

        // TextEncoder (runs in same CB before duration sync!)
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_tenc_emb];
            [enc setBuffer:b_input_ids offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:tenc_emb atIndex:1];
            [enc setBuffer:b_tenc_a offset:0 atIndex:2];
            [enc setBytes:&T_ph length:sizeof(T_ph) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(512 / 4, T_ph, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc endEncoding];
        }
        id<MTLBuffer> ta = b_tenc_a, tb = b_tenc_b;
        for (int i = 0; i < 3; ++i) {
            enc_conv1d_mps_f32(cb, ta, tb, tenc_cnn_w[i], tenc_cnn_b[i], T_ph, 512, 512, 5);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ResLnParams rp { T_ph, 512, 1e-5f };
            [enc setComputePipelineState:pso_ln_lrelu];
            [enc setBuffer:tb offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:tenc_cnn_lng[i] atIndex:1];
            [enc setBuffer:weights.buf offset:tenc_cnn_lnb[i] atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T_ph, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            std::swap(ta, tb);
        }
        enc_bilstm(cb, tenc_lstm, ta, b_t_en, T_ph);

        if (dbg_bert) {
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:b_bert_x sourceOffset:0 toBuffer:b_dbg_bert destinationOffset:0 size:(size_t)T_ph * 768 * 4];
            [bl endEncoding];
        }
        if (dbg_ten) {
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:b_t_en sourceOffset:0 toBuffer:b_dbg_ten destinationOffset:0 size:(size_t)T_ph * 512 * 4];
            [bl endEncoding];
        }

        [cb commit];
        tfmetal::wait_until_done(cb);
        if (tfmetal::cb_chain_failed(cb, sent_cbs, ctx.last_error)) { drop_dynamic_buffers(); return -1; }

        if (dbg_bert) std::memcpy(dbg_bert, [b_dbg_bert contents], (size_t)T_ph * 768 * 4);
        if (dbg_ten)  std::memcpy(dbg_ten,  [b_dbg_ten contents],  (size_t)T_ph * 512 * 4);

        // Compute exact pred_dur on CPU (round-half-to-even matching torch.round)
        const float* dur_logits = (const float*)[b_dur_logits contents];
        const float* dur_bias   = (const float*)((const uint8_t*)weights.ptr + pred_dur_proj_b);
        size_t dur_stride = dur_row_bytes / 4;
        std::vector<int> pred_dur(T_ph);
        int64_t T_aln64 = 0;
        int prev_rm = fegetround();
        fesetround(FE_TONEAREST);
        for (int i = 0; i < T_ph; ++i) {
            const float* row = dur_logits + (size_t)i * dur_stride;
            float s = 0.0f;
            for (int k = 0; k < 50; ++k) {
                float v = row[k] + dur_bias[k];
                s += 1.0f / (1.0f + std::exp(-std::clamp(v, -80.0f, 80.0f)));
            }
            int d = std::max(1, (int)std::nearbyintf(s / speed));
            pred_dur[i] = d;
            T_aln64 += d;
        }
        fesetround(prev_rm);
        // Overflow-checked before any size arithmetic or buffer write below.
        if (300 * 2 * T_aln64 > (int64_t)max_audio) {
            ctx.last_error = "Audio output exceeds max_audio buffer";
            return -2;
        }
        const int T_aln = (int)T_aln64;
        if (out_pred_dur) std::memcpy(out_pred_dur, pred_dur.data(), (size_t)T_ph * 4);

        int T_f0  = 2 * T_aln;
        int N_wav = 300 * T_f0;
        if (N_wav > max_audio) {
            ctx.last_error = "Audio output exceeds max_audio buffer";
            return -2;
        }
        if (!ensure_dynamic_buffers(T_aln)) return -1;

        // Build alignment gather indices on CPU
        int* aln_ptr = (int*)[b_aln_idx contents];
        int pos = 0;
        for (int i = 0; i < T_ph; ++i) {
            for (int r = 0; r < pred_dur[i]; ++r) aln_ptr[pos++] = i;
        }

        // Handle optional external m_source noise for deterministic parity check
        int use_ext_noise = 0;
        if (ext_noise && ext_noise_len >= N_wav * 9) {
            size_t nb = (size_t)N_wav * 9 * 4;
            if (nb > cap_ext_noise_bytes) {
                b_ext_noise = [ctx.device newBufferWithLength:nb options:MTLResourceStorageModeShared];
                cap_ext_noise_bytes = b_ext_noise ? nb : 0;
                if (!b_ext_noise) {
                    ctx.last_error = "No memory for the noise of Kokoro";
                    return -1;
                }
            }
            std::memcpy([b_ext_noise contents], ext_noise, nb);
            use_ext_noise = 1;
        }

        Dumps dumps { dbg_f0, dbg_n, dbg_dec, dbg_har_src };
        if (!dumps.make(ctx.device, T_f0, N_wav)) {
            ctx.last_error = "No memory for the stages of Kokoro";
            return -1;
        }

        // =================================================================
        // Stage 2: Alignment + shared BiLSTM + F0 & N AdainResBlk1d (FP32)
        // =================================================================
        cb = [ctx.queue commandBuffer];
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            AlignParams ap1 { T_aln, 640 };
            [enc setComputePipelineState:pso_align_gather];
            [enc setBuffer:b_dur_d offset:0 atIndex:0];
            [enc setBuffer:b_aln_idx offset:0 atIndex:1];
            [enc setBuffer:b_en offset:0 atIndex:2];
            [enc setBytes:&ap1 length:sizeof(ap1) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(640 / 4, T_aln, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            AlignParams ap2 { T_aln, 512 };
            [enc setBuffer:b_t_en offset:0 atIndex:0];
            [enc setBuffer:b_aln_idx offset:0 atIndex:1];
            [enc setBuffer:b_asr offset:0 atIndex:2];
            [enc setBytes:&ap2 length:sizeof(ap2) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(512 / 4, T_aln, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc endEncoding];
        }
        enc_bilstm(cb, pred_shared, b_en, b_shared, T_aln);

        // F0 branch
        enc_adain_resblk_f32(cb, pred_f0[0], b_shared, b_fn_a, T_aln);
        enc_adain_resblk_f32(cb, pred_f0[1], b_fn_a,   b_fn_b, T_aln); // T_aln -> T_f0
        enc_adain_resblk_f32(cb, pred_f0[2], b_fn_b,   b_fn_a, T_f0);
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            StridedConvParams sp { T_f0, T_f0, 256, 1, 1, 1, 0, 1 };
            [enc setComputePipelineState:pso_conv1d_f32];
            [enc setBuffer:b_fn_a offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:pred_f0_proj_w atIndex:1];
            [enc setBuffer:weights.buf offset:pred_f0_proj_b atIndex:2];
            [enc setBuffer:b_f0 offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(1, T_f0, 1) threadsPerThreadgroup:MTLSizeMake(1, std::min(T_f0, 64), 1)];
            [enc endEncoding];
        }
        // N branch
        enc_adain_resblk_f32(cb, pred_n[0], b_shared, b_fn_a, T_aln);
        enc_adain_resblk_f32(cb, pred_n[1], b_fn_a,   b_fn_b, T_aln);
        enc_adain_resblk_f32(cb, pred_n[2], b_fn_b,   b_fn_a, T_f0);
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            StridedConvParams sp { T_f0, T_f0, 256, 1, 1, 1, 0, 1 };
            [enc setComputePipelineState:pso_conv1d_f32];
            [enc setBuffer:b_fn_a offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:pred_n_proj_w atIndex:1];
            [enc setBuffer:weights.buf offset:pred_n_proj_b atIndex:2];
            [enc setBuffer:b_n offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(1, T_f0, 1) threadsPerThreadgroup:MTLSizeMake(1, std::min(T_f0, 64), 1)];
            [enc endEncoding];
        }

        if (commit_mode >= 1) {
            sent_cbs.push_back(cb); [cb commit];
            cb = [ctx.queue commandBuffer];
        }

        auto t_front_enc = clk::now();
        if (!render(cb, T_aln, commit_mode, SourceParams { T_f0, N_wav, seed, use_ext_noise }, false, out_audio, dumps)) return -1;
        auto t_end = clk::now();
        if (out_ms_front) *out_ms_front = std::chrono::duration<double, std::milli>(t_front_enc - t_start).count();
        if (out_ms_gen)   *out_ms_gen   = std::chrono::duration<double, std::milli>(t_end - t_front_enc).count();
        return N_wav;
    }

    // The original's text features, pitch, energy and spectrum of its excitation -> audio.
    // The pitch and the spectrum come from the original because the audio follows their last bits.
    int decode(const float* asr, const float* f0, const float* energy, const float* style,
               const float* excitation, int frames, int commit_mode, float* out_audio, int max_audio) {
        sent_cbs.clear();
        if (frames <= 0 || (int64_t)frames * kSamplesPerFrame > max_audio) {
            ctx.last_error = "Kokoro decoder frames do not fit the audio buffer";
            return -2;
        }
        if (!ensure_dynamic_buffers(frames)) return -1;
        float styles[256] = {};
        std::memcpy(styles, style, 128 * sizeof(float));
        prefold_styles_cpu(styles);

        const size_t n = (size_t)frames;
        const struct { const float* from; size_t floats; id<MTLBuffer> to; } inputs[] = {
            { asr, n * 512, b_asr }, { f0, n * 2, b_f0 }, { energy, n * 2, b_n }, { excitation, (n * 120 + 1) * 22, b_har },
        };
        size_t bytes = 0;
        for (const auto& input : inputs) bytes += input.floats * sizeof(float);
        if (bytes > b_inputs.length) b_inputs = [ctx.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b_inputs) {
            ctx.last_error = "No memory for the inputs of Kokoro's decoder";
            return -1;
        }
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLBlitCommandEncoder> copy = [cb blitCommandEncoder];
        size_t offset = 0;
        for (const auto& input : inputs) {
            const size_t size = input.floats * sizeof(float);
            std::memcpy((uint8_t*)[b_inputs contents] + offset, input.from, size);
            [copy copyFromBuffer:b_inputs sourceOffset:offset toBuffer:input.to destinationOffset:0 size:size];
            offset += size;
        }
        [copy endEncoding];
        const int samples = frames * kSamplesPerFrame;
        return render(cb, frames, commit_mode, SourceParams { 2 * frames, samples, 0, 0 }, true, out_audio, {}) ? samples : -1;
    }

    struct Dumps {
        float *f0 = nullptr, *n = nullptr, *dec = nullptr, *har_src = nullptr;
        id<MTLBuffer> b_f0 = nil, b_n = nil, b_dec = nil, b_har_src = nil;
        bool make(id<MTLDevice> device, int T_f0, int N_wav) {
            tfmetal::Room room;
            auto mk = [&](float* to, size_t floats) {
                return to ? room.kept([device newBufferWithLength:floats * 4 options:MTLResourceStorageModeShared]) : nil;
            };
            b_f0 = mk(f0, (size_t)T_f0);
            b_n = mk(n, (size_t)T_f0);
            b_dec = mk(dec, (size_t)T_f0 * 512);
            b_har_src = mk(har_src, (size_t)N_wav);
            return !room.refused;
        }
    };

    // Decoder and generator, from b_asr, b_f0 and b_n. With `spectrum_ready` b_har is already filled.
    bool render(id<MTLCommandBuffer> cb, int T_aln, int commit_mode, const SourceParams& source, bool spectrum_ready,
                float* out_audio, const Dumps& dumps) {
        const int T_f0 = source.T_f0, N_wav = source.N_wav;
        const int T_up0 = 10 * T_f0, T_up1 = 6 * T_up0 + 1;
        // =================================================================
        // Stage 3: Decoder (F0/N conv + asr_res + encode + decode[0..3])
        // =================================================================
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            StridedConvParams sp { T_f0, T_aln, 1, 1, 3, 2, 1, 1 };
            [enc setComputePipelineState:pso_conv1d_f32];
            [enc setBuffer:b_f0 offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:dec_f0_conv_w atIndex:1];
            [enc setBuffer:weights.buf offset:dec_f0_conv_b atIndex:2];
            [enc setBuffer:b_f0_down offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(1, T_aln, 1) threadsPerThreadgroup:MTLSizeMake(1, std::min(T_aln, 64), 1)];

            [enc setBuffer:b_n offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:dec_n_conv_w atIndex:1];
            [enc setBuffer:weights.buf offset:dec_n_conv_b atIndex:2];
            [enc setBuffer:b_n_down offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(1, T_aln, 1) threadsPerThreadgroup:MTLSizeMake(1, std::min(T_aln, 64), 1)];
            [enc endEncoding];
        }
        enc_mps_gemm_f32(cb, b_asr, 0, T_aln, 512, weights.buf, dec_asr_res_w, 64, b_asr_res, 0, 0.0);
        enc_add_bias(cb, b_asr_res, dec_asr_res_b, T_aln, 64);

        // concat([asr, F0_down, N_down]) -> b_dec_in[T_aln, 514] -> dec.encode -> b_dec_x[T_aln, 1024]
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_cat_dec_enc];
            [enc setBuffer:b_asr offset:0 atIndex:0];
            [enc setBuffer:b_f0_down offset:0 atIndex:1];
            [enc setBuffer:b_n_down offset:0 atIndex:2];
            [enc setBuffer:b_dec_in offset:0 atIndex:3];
            [enc setBytes:&T_aln length:sizeof(T_aln) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(514, T_aln, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            [enc endEncoding];
        }
        enc_adain_resblk_dec(cb, dec_encode, b_dec_in, b_dec_x, T_aln);
        for (int i = 0; i < 4; ++i) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_cat_dec_dec];
            [enc setBuffer:b_dec_x offset:0 atIndex:0];
            [enc setBuffer:b_asr_res offset:0 atIndex:1];
            [enc setBuffer:b_f0_down offset:0 atIndex:2];
            [enc setBuffer:b_n_down offset:0 atIndex:3];
            [enc setBuffer:b_dec_in offset:0 atIndex:4];
            [enc setBytes:&T_aln length:sizeof(T_aln) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(1090, T_aln, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            [enc endEncoding];
            id<MTLBuffer> dst = (i == 3) ? b_gen_x : b_dec_x;
            enc_adain_resblk_dec(cb, dec_decode[i], b_dec_in, dst, T_aln);
            if (commit_mode >= 1 && i == 1) {
                sent_cbs.push_back(cb); [cb commit];
                cb = [ctx.queue commandBuffer];
            }
        }
        if (commit_mode >= 1) {
            sent_cbs.push_back(cb); [cb commit];
            cb = [ctx.queue commandBuffer];
        }

        // Optional debug copies for F0, N, dec_out
        if (dumps.f0) {
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:b_f0 sourceOffset:0 toBuffer:dumps.b_f0 destinationOffset:0 size:(size_t)T_f0 * 4];
            [bl endEncoding];
        }
        if (dumps.n) {
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:b_n sourceOffset:0 toBuffer:dumps.b_n destinationOffset:0 size:(size_t)T_f0 * 4];
            [bl endEncoding];
        }
        if (dumps.dec) {
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:b_gen_x sourceOffset:0 toBuffer:dumps.b_dec destinationOffset:0 size:(size_t)T_f0 * 512 * 4];
            [bl endEncoding];
        }

        // =================================================================
        // Stage 4: ISTFTNet Generator (m_source -> STFT -> 2x Ups + 8x ResBlocks -> conv_post -> iSTFT)
        // =================================================================
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!spectrum_ready) {
                [enc setComputePipelineState:pso_f0_cumsum];
                [enc setBuffer:b_f0 offset:0 atIndex:0];
                [enc setBuffer:b_phase_low offset:0 atIndex:1];
                [enc setBytes:&T_f0 length:sizeof(T_f0) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:pso_m_source];
                [enc setBuffer:b_f0 offset:0 atIndex:0];
                [enc setBuffer:b_phase_low offset:0 atIndex:1];
                [enc setBuffer:weights.buf offset:gen_ms_w atIndex:2];
                [enc setBuffer:weights.buf offset:gen_ms_b atIndex:3];
                [enc setBuffer:(source.use_ext_noise ? b_ext_noise : b_dummy) offset:0 atIndex:4];
                [enc setBuffer:b_har_source offset:0 atIndex:5];
                [enc setBytes:&source length:sizeof(source) atIndex:6];
                [enc dispatchThreads:MTLSizeMake(N_wav, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                StftParams stp { N_wav, T_up1 };
                [enc setComputePipelineState:pso_stft_fwd];
                [enc setBuffer:b_har_source offset:0 atIndex:0];
                [enc setBuffer:b_har offset:0 atIndex:1];
                [enc setBytes:&stp length:sizeof(stp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(T_up1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // noise_convs[0]: [T_up1, 22] -> [T_up0, 256] (k=12, s=6, p=3) via pure-FP32 simdgroup_float8x8!
            StridedConvParams nc0 { T_up1, T_up0, 22, 256, 12, 6, 3, 1 };
            [enc setComputePipelineState:pso_conv1d_strided_sg_f32];
            [enc setBuffer:b_har offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:gen_nc_w[0] atIndex:1];
            [enc setBuffer:weights.buf offset:gen_nc_b[0] atIndex:2];
            [enc setBuffer:b_gen_src offset:0 atIndex:3];
            [enc setBytes:&nc0 length:sizeof(nc0) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((256 + 63) / 64, (T_up0 + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }
        if (dumps.har_src) {
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:b_har_source sourceOffset:0 toBuffer:dumps.b_har_src destinationOffset:0 size:(size_t)N_wav * 4];
            [bl endEncoding];
        }

        // Upsample Stage 0 (T_f0 -> T_up0, C=256): zero-im2col fused ConvTranspose1d + shared MRF inorm!
        run_gen_resblock(cb, gen_noise_res[0], b_gen_src, T_up0, commit_mode >= 1, commit_mode >= 2);
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            LreluScaleVec4Params lp { (T_f0 * 512) >> 2, 1.0f, 0.1f };
            [enc setComputePipelineState:pso_lrelu_scale_v4];
            [enc setBuffer:b_gen_x offset:0 atIndex:0];
            [enc setBuffer:b_xt offset:0 atIndex:1];
            [enc setBytes:&lp length:sizeof(lp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(lp.N4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ConvTransposeSgParams tp0 { T_f0, T_up0, T_up0, 512, 256, 10, 5, 0, 1, 0, 0.0f };
            [enc setComputePipelineState:pso_conv_t1d];
            [enc setBuffer:b_xt offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:gen_ups_w[0] atIndex:1];
            [enc setBuffer:weights.buf offset:gen_ups_b[0] atIndex:2];
            [enc setBuffer:b_gen_src offset:0 atIndex:3];
            [enc setBuffer:b_gen_x offset:0 atIndex:4];
            [enc setBuffer:b_dummy offset:0 atIndex:5];
            [enc setBytes:&tp0 length:sizeof(tp0) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(256 / 64, (T_f0 + 32) / 32, 10)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Precompute b_gen_x InstanceNorm partial stats ONCE for all 3 parallel MRF ResBlocks!
            enc_inorm_partial(enc, b_gen_x, T_up0, 256, b_inorm_pd_mrf, b_inorm_pd2_mrf);
            [enc endEncoding];
        }
        for (int j = 0; j < 3; ++j) {
            run_gen_resblock(cb, gen_resblocks[j], b_gen_rb, T_up0, commit_mode >= 1, commit_mode >= 2,
                             b_gen_x, b_gen_acc, j == 0);
        }
        std::swap(b_gen_x, b_gen_acc); // holds unscaled MRF sum (scaled by 1/3 inside next lrelu_scale_v4!)

        // Upsample Stage 1 (T_up0 -> T_up1 = 6*T_up0 + 1, C=128)
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            StridedConvParams nc1 { T_up1, T_up1, 22, 128, 1, 1, 0, 1 };
            [enc setComputePipelineState:pso_conv1d_strided_sg_f32];
            [enc setBuffer:b_har offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:gen_nc_w[1] atIndex:1];
            [enc setBuffer:weights.buf offset:gen_nc_b[1] atIndex:2];
            [enc setBuffer:b_gen_src offset:0 atIndex:3];
            [enc setBytes:&nc1 length:sizeof(nc1) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((128 + 63) / 64, (T_up1 + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }
        run_gen_resblock(cb, gen_noise_res[1], b_gen_src, T_up1, commit_mode >= 1, commit_mode >= 2);
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            LreluScaleVec4Params lp { (T_up0 * 256) >> 2, 1.0f / 3.0f, 0.1f };
            [enc setComputePipelineState:pso_lrelu_scale_v4];
            [enc setBuffer:b_gen_x offset:0 atIndex:0];
            [enc setBuffer:b_xt offset:0 atIndex:1];
            [enc setBytes:&lp length:sizeof(lp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(lp.N4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ConvTransposeSgParams tp1 { T_up0, 6 * T_up0, T_up1, 256, 128, 6, 3, 1 /*reflect_left_1*/, 1 /*add_src*/, 0, 0.0f };
            [enc setComputePipelineState:pso_conv_t1d];
            [enc setBuffer:b_xt offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:gen_ups_w[1] atIndex:1];
            [enc setBuffer:weights.buf offset:gen_ups_b[1] atIndex:2];
            [enc setBuffer:b_gen_src offset:0 atIndex:3];
            [enc setBuffer:b_gen_x offset:0 atIndex:4];
            [enc setBuffer:b_dummy offset:0 atIndex:5];
            [enc setBytes:&tp1 length:sizeof(tp1) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(128 / 64, (T_up0 + 32) / 32, 6)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Precompute b_gen_x InstanceNorm partial stats ONCE for all 3 parallel MRF ResBlocks!
            enc_inorm_partial(enc, b_gen_x, T_up1, 128, b_inorm_pd_mrf, b_inorm_pd2_mrf);
            [enc endEncoding];
        }
        for (int j = 0; j < 3; ++j) {
            run_gen_resblock(cb, gen_resblocks[3 + j], b_gen_rb, T_up1, commit_mode >= 1, commit_mode >= 2,
                             b_gen_x, b_gen_acc, j == 0);
        }
        std::swap(b_gen_x, b_gen_acc);

        // Final scale(1/3) + LeakyReLU(0.01) + simdgroup_matrix conv_post(128->22, k=7) + exact 20-pt iSTFT -> b_audio_out
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            LreluScaleVec4Params lp { (T_up1 * 128) >> 2, 1.0f / 3.0f, 0.01f };
            [enc setComputePipelineState:pso_lrelu_scale_v4];
            [enc setBuffer:b_gen_x offset:0 atIndex:0];
            [enc setBuffer:b_xt offset:0 atIndex:1];
            [enc setBytes:&lp length:sizeof(lp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(lp.N4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            enc_conv1d_sg(enc, b_xt, gen_conv_post_w, gen_conv_post_b, b_post, nil,
                          T_up1, 128, 22, 7, 1, 3, 0 /*CEPI_STORE_F32*/);

            StftParams stp { N_wav, T_up1 };
            [enc setComputePipelineState:pso_istft_frames];
            [enc setBuffer:b_post offset:0 atIndex:0];
            [enc setBuffer:b_istft_frames offset:0 atIndex:1];
            [enc setBytes:&stp length:sizeof(stp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(T_up1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_istft_ola];
            [enc setBuffer:b_istft_frames offset:0 atIndex:0];
            [enc setBuffer:b_audio_out offset:0 atIndex:1];
            [enc setBytes:&stp length:sizeof(stp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(N_wav, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }

        [cb commit];
        tfmetal::wait_until_done(cb);
        if (tfmetal::cb_chain_failed(cb, sent_cbs, ctx.last_error)) { drop_dynamic_buffers(); return false; }

        if (dumps.f0)      std::memcpy(dumps.f0,      [dumps.b_f0 contents],   (size_t)T_f0 * 4);
        if (dumps.n)       std::memcpy(dumps.n,       [dumps.b_n contents],    (size_t)T_f0 * 4);
        if (dumps.dec)     std::memcpy(dumps.dec,     [dumps.b_dec contents],  (size_t)T_f0 * 512 * 4);
        if (dumps.har_src) std::memcpy(dumps.har_src, [dumps.b_har_src contents], (size_t)N_wav * 4);

        std::memcpy(out_audio, [b_audio_out contents], (size_t)N_wav * 4);
        return true;
    }

    // Reusable Piper VITS HiFi-GAN ResBlock1 verifier & micro-benchmark
    // Directly executes LeakyReLU(0.1) -> Dilated Conv1d (d=1,3,5) -> LeakyReLU(0.1) -> Conv1d (d=1) + residual
    // using tf_metal_conv1d.metal kernels, returning achieved TFLOPS & max numerical diff vs CPU!
    double piper_resblock_bench(int T, int C, int K_sz, int n_iters, double* out_max_diff, double* out_tflops) {
        size_t x_bytes = (size_t)T * C * 4;
        size_t w_bytes = (size_t)K_sz * C * C * 4;
        size_t b_bytes = (size_t)C * 4;
        id<MTLBuffer> bx = [ctx.device newBufferWithLength:x_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bmid = [ctx.device newBufferWithLength:x_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bxt = [ctx.device newBufferWithLength:(size_t)T * C * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bw1[3], bb1[3], bw2[3], bb2[3];
        if (!bx || !bmid || !bxt) return -1.0;

        // Deterministic pseudo-random inputs & weights
        std::vector<float> x_init(T * C);
        for (int i = 0; i < T * C; ++i) x_init[i] = std::sin((float)i * 0.013f) * 0.5f;

        std::vector<std::vector<float>> w1f(3), w2f(3), b1f(3), b2f(3);
        float scale = 1.0f / std::sqrt((float)(K_sz * C));
        for (int m = 0; m < 3; ++m) {
            bw1[m] = [ctx.device newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
            bw2[m] = [ctx.device newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
            bb1[m] = [ctx.device newBufferWithLength:b_bytes options:MTLResourceStorageModeShared];
            bb2[m] = [ctx.device newBufferWithLength:b_bytes options:MTLResourceStorageModeShared];
            if (!bw1[m] || !bw2[m] || !bb1[m] || !bb2[m]) return -1.0;
            w1f[m].resize(K_sz * C * C); w2f[m].resize(K_sz * C * C);
            b1f[m].resize(C); b2f[m].resize(C);
            float* pw1 = (float*)[bw1[m] contents];
            float* pw2 = (float*)[bw2[m] contents];
            float* pb1 = (float*)[bb1[m] contents];
            float* pb2 = (float*)[bb2[m] contents];
            for (size_t i = 0; i < (size_t)K_sz * C * C; ++i) {
                pw1[i] = std::cos((float)(i + m * 17) * 0.017f) * scale;
                pw2[i] = std::sin((float)(i + m * 31) * 0.019f) * scale;
                w1f[m][i] = pw1[i];
                w2f[m][i] = pw2[i];
            }
            for (int c = 0; c < C; ++c) {
                pb1[c] = b1f[m][c] = 0.01f * std::sin((float)(c + m));
                pb2[c] = b2f[m][c] = -0.01f * std::cos((float)(c + m));
            }
        }

        auto run_once = [&]() {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            static const int kDil[3] = { 1, 3, 5 };
            int tile_idx = C < 64, bm = 32, bn = C < 64 ? 32 : 64;
            int tpg = 128;
            for (int m = 0; m < 3; ++m) {
                int d1 = kDil[m], p1 = (K_sz * d1 - d1) / 2, p2 = (K_sz - 1) / 2;
                LreluScaleVec4Params lp { (T * C) >> 2, 1.0f, 0.1f };
                [enc setComputePipelineState:pso_lrelu_scale_v4];
                [enc setBuffer:bx offset:0 atIndex:0];
                [enc setBuffer:bxt offset:0 atIndex:1];
                [enc setBytes:&lp length:sizeof(lp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(lp.N4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                int span1 = bm + (K_sz - 1) * d1;
                int ti1 = tile_idx;
                Conv1dParams cp1 { T, C, C, K_sz, d1, p1, 1.0f };
                [enc setComputePipelineState:get_conv_pso(ti1, 0)];
                [enc setBuffer:bxt offset:0 atIndex:0];
                [enc setBuffer:bw1[m] offset:0 atIndex:1];
                [enc setBuffer:bb1[m] offset:0 atIndex:2];
                [enc setBuffer:bmid offset:0 atIndex:3];
                [enc setBuffer:b_dummy offset:0 atIndex:4];
                [enc setBytes:&cp1 length:sizeof(cp1) atIndex:5];
                [enc setBuffer:b_dummy offset:0 atIndex:6];
                [enc setThreadgroupMemoryLength:(size_t)span1 * 128 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((C + bn - 1) / bn, (T + bm - 1) / bm, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];

                [enc setComputePipelineState:pso_lrelu_scale_v4];
                [enc setBuffer:bmid offset:0 atIndex:0];
                [enc setBuffer:bxt offset:0 atIndex:1];
                [enc setBytes:&lp length:sizeof(lp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(lp.N4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                int span2 = bm + (K_sz - 1);
                int ti2 = tile_idx;
                Conv1dParams cp2 { T, C, C, K_sz, 1, p2, 1.0f };
                [enc setComputePipelineState:get_conv_pso(ti2, 1)];
                [enc setBuffer:bxt offset:0 atIndex:0];
                [enc setBuffer:bw2[m] offset:0 atIndex:1];
                [enc setBuffer:bb2[m] offset:0 atIndex:2];
                [enc setBuffer:bx offset:0 atIndex:3];
                [enc setBuffer:b_dummy offset:0 atIndex:4];
                [enc setBytes:&cp2 length:sizeof(cp2) atIndex:5];
                [enc setBuffer:b_dummy offset:0 atIndex:6];
                [enc setThreadgroupMemoryLength:(size_t)span2 * 128 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((C + bn - 1) / bn, (T + bm - 1) / bm, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            tfmetal::wait_until_done(cb);
        };

        // 1. Accuracy check on 1 run (sample 16 positions vs exact CPU ref if T is large)
        std::memcpy([bx contents], x_init.data(), x_bytes);
        run_once();
        const float* gpu_out = (const float*)[bx contents];

        double max_diff = 0.0;
        if (T <= 512) {
            std::vector<float> cur = x_init, mid(T * C), xt(T * C);
            static const int kDil[3] = { 1, 3, 5 };
            for (int m = 0; m < 3; ++m) {
                int d1 = kDil[m], p1 = (K_sz * d1 - d1) / 2, p2 = (K_sz - 1) / 2;
                for (int i = 0; i < T * C; ++i) {
                    float v = cur[i];
                    xt[i] = v >= 0.0f ? v : 0.1f * v;
                }
                for (int t = 0; t < T; ++t) {
                    for (int co = 0; co < C; ++co) {
                        float acc = b1f[m][co];
                        for (int ki = 0; ki < K_sz; ++ki) {
                            int ti = t - p1 + ki * d1;
                            if (ti < 0 || ti >= T) continue;
                            const float* wp = &w1f[m][(ki * C + co) * C];
                            const float* xp = &xt[ti * C];
                            for (int ci = 0; ci < C; ++ci) acc += xp[ci] * wp[ci];
                        }
                        mid[t * C + co] = acc;
                    }
                }
                for (int i = 0; i < T * C; ++i) {
                    float v = mid[i];
                    xt[i] = v >= 0.0f ? v : 0.1f * v;
                }
                for (int t = 0; t < T; ++t) {
                    for (int co = 0; co < C; ++co) {
                        float acc = b2f[m][co];
                        for (int ki = 0; ki < K_sz; ++ki) {
                            int ti = t - p2 + ki;
                            if (ti < 0 || ti >= T) continue;
                            const float* wp = &w2f[m][(ki * C + co) * C];
                            const float* xp = &xt[ti * C];
                            for (int ci = 0; ci < C; ++ci) acc += xp[ci] * wp[ci];
                        }
                        cur[t * C + co] += acc;
                    }
                }
            }
            for (int i = 0; i < T * C; ++i) max_diff = std::max(max_diff, (double)std::fabs(gpu_out[i] - cur[i]));
        }

        // 2. Benchmark timing (warmup + median)
        for (int w = 0; w < 3; ++w) run_once();
        std::vector<double> ms;
        for (int it = 0; it < n_iters; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            run_once();
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        double med_ms = ms[ms.size() / 2];
        double flops = 6.0 * 2.0 * (double)T * (double)C * (double)C * (double)K_sz;
        if (out_max_diff) *out_max_diff = max_diff;
        if (out_tflops) *out_tflops = (flops / (med_ms * 1e-3)) / 1e12;
        return med_ms;
    }
};

static thread_local std::string g_last_error;

} // namespace

extern "C" {

void tf_kk_destroy(void* handle);
void* tf_kk_create(const char* common_msl_path, const char* conv1d_msl_path, const char* kokoro_msl_path, const char* tfw_path) {
    @autoreleasepool {
        auto* eng = new KokoroEngine();
        if (!eng->init(common_msl_path, conv1d_msl_path, kokoro_msl_path, tfw_path)) {
            g_last_error = eng->ctx.last_error;
            tfmetal::unmap_weights(eng->weights);
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }
        if (!eng->missing_key.empty()) {
            g_last_error = "Missing required tensor in .tfw.json: " + eng->missing_key;
            tf_kk_destroy(eng);
            return nullptr;
        }
        return eng;
    }
}

void tf_kk_destroy(void* handle) {
    @autoreleasepool {
        if (!handle) return;
        auto* eng = static_cast<KokoroEngine*>(handle);
        tfmetal::unmap_weights(eng->weights);
        tfmetal::destroy_context(eng->ctx);
        delete eng;
    }
}

const char* tf_kk_last_error() {
    return g_last_error.c_str();
}

const char* tf_kk_device_name(void* handle) {
    if (!handle) return "";
    return static_cast<KokoroEngine*>(handle)->ctx.device_name.c_str();
}

int tf_kk_synthesize(
    void* handle,
    const int* input_ids, int T_ph,
    const float* ref_s, float speed,
    int commit_mode, uint32_t seed,
    const float* ext_noise, int ext_noise_len,
    float* out_audio, int max_audio,
    int* out_pred_dur,
    double* out_ms_front, double* out_ms_gen)
{
    @autoreleasepool {
        if (!handle) { g_last_error = "null handle"; return -1; }
        auto* eng = static_cast<KokoroEngine*>(handle);
        int rc = eng->synthesize(input_ids, T_ph, ref_s, speed, commit_mode, seed,
                                 ext_noise, ext_noise_len, out_audio, max_audio,
                                 out_pred_dur, out_ms_front, out_ms_gen);
        if (rc < 0) g_last_error = eng->ctx.last_error;
        return rc;
    }
}

int tf_kk_decode(
    void* handle,
    const float* asr, const float* f0, const float* energy, const float* style, const float* excitation,
    int frames, int commit_mode,
    float* out_audio, int max_audio)
{
    @autoreleasepool {
        if (!handle) { g_last_error = "null handle"; return -1; }
        auto* eng = static_cast<KokoroEngine*>(handle);
        int rc = eng->decode(asr, f0, energy, style, excitation, frames, commit_mode, out_audio, max_audio);
        if (rc < 0) g_last_error = eng->ctx.last_error;
        return rc;
    }
}

int tf_kk_debug_stages(
    void* handle,
    const int* input_ids, int T_ph,
    const float* ref_s, float speed,
    int commit_mode, uint32_t seed,
    const float* ext_noise, int ext_noise_len,
    float* out_audio, int max_audio,
    int* out_pred_dur,
    float* dbg_bert, float* dbg_ten, float* dbg_f0, float* dbg_n, float* dbg_dec, float* dbg_har_src,
    double* out_ms_front, double* out_ms_gen)
{
    @autoreleasepool {
        if (!handle) { g_last_error = "null handle"; return -1; }
        auto* eng = static_cast<KokoroEngine*>(handle);
        int rc = eng->synthesize(input_ids, T_ph, ref_s, speed, commit_mode, seed,
                                 ext_noise, ext_noise_len, out_audio, max_audio,
                                 out_pred_dur, out_ms_front, out_ms_gen,
                                 dbg_bert, dbg_ten, dbg_f0, dbg_n, dbg_dec, dbg_har_src);
        if (rc < 0) g_last_error = eng->ctx.last_error;
        return rc;
    }
}

double tf_piper_resblock_bench(void* handle, int T, int C, int K_sz, int n_iters, double* out_max_diff, double* out_tflops) {
    @autoreleasepool {
        if (!handle) return -1.0;
        double ms = static_cast<KokoroEngine*>(handle)->piper_resblock_bench(T, C, K_sz, n_iters, out_max_diff, out_tflops);
        if (ms < 0) g_last_error = "No memory for the benchmark";
        return ms;
    }
}

} // extern "C"
