// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Kokoro-82M C-ABI Engine (C++17 + NVRTC + cuBLASLt + CUDA Graphs)
// Zero PyTorch / ONNX Runtime / TensorRT / nvcc-CLI at runtime!
// Standalone packs stay torch-free. KModel packs retain original recurrent biases.
#include "tf_cuda_core.h"
#include "tf_kokoro_cudnn.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

static thread_local std::string g_last_error;

static inline unsigned int div_up(int a, int b) {
    return (unsigned int)((a + b - 1) / b);
}

struct StyleSlotDesc {
    unsigned long long fc_w_off;
    unsigned long long fc_b_off;
    unsigned long long gp1_off;
    unsigned long long beta_off;
    int C;
    int use_pred_style;
};

struct BiLstmPtrs {
    const void* w_ih;
    const void* b;
    const void* w_hh;
    const void* w_hh_f16;
    int C_in;
};

struct AdainResBlkPtrs {
    int C_in, C_in_pad, C_out;
    bool upsample, learned_sc;
    int norm1_slot, norm2_slot;
    const void* conv1_w;
    const void* conv1_b;
    const void* conv2_w;
    const void* conv2_b;
    const void* pool_w;
    const void* pool_b;
    const void* sc_w;
};

struct GenResBlockPtrs {
    int C, K_sz;
    const void* c1_w[3];
    const void* c1_b[3];
    const void* c2_w[3];
    const void* c2_b[3];
    const void* alpha1[3];
    const void* alpha2[3];
    int a1_slot[3];
    int a2_slot[3];
};

static constexpr int CEPI_STORE_F32     = 0;
static constexpr int CEPI_RESIDUAL_F32  = 1;
static constexpr int CEPI_SC_SCALE_F32  = 2;
static constexpr int CEPI_RB_SKIP_ACC   = 6;
static constexpr int CEPI_RB_SKIP_STORE = 7;

struct KokoroCudaEngine {
    tfcuda::Context ctx;
    tfcuda::MappedWeights weights;
    CUmodule mod = nullptr;

    // Style folding metadata (100% GPU!)
    std::vector<StyleSlotDesc> adain_slots;
    size_t style_pred_off = 0;
    size_t style_buf_bytes = 0;
    void* d_style_slots = nullptr;
    void* d_style_folded = nullptr;
    void* d_ref_s = nullptr;         // [256] fp32
    void* d_speed = nullptr;         // [1] fp32
    int n_vocab = 0;                 // rows of bert.emb.word (phoneme id bound)
    void* d_seed = nullptr;          // [1] uint32
    void* d_rand_ini = nullptr;      // [9] fp32

    // Weight device pointers
    const void *bert_word = nullptr, *bert_pos = nullptr, *bert_emb_ln_w = nullptr, *bert_emb_ln_b = nullptr;
    const void *bert_map_w = nullptr, *bert_map_b = nullptr;
    const void *bert_qkv_w = nullptr, *bert_qkv_b = nullptr, *bert_out_w = nullptr, *bert_out_b = nullptr;
    const void *bert_attn_ln_w = nullptr, *bert_attn_ln_b = nullptr;
    const void *bert_ffn_w = nullptr, *bert_ffn_b = nullptr, *bert_ffn_out_w = nullptr, *bert_ffn_out_b = nullptr;
    const void *bert_full_ln_w = nullptr, *bert_full_ln_b = nullptr;
    const void *bert_enc_w = nullptr, *bert_enc_b = nullptr;

    const void* tenc_emb = nullptr;
    const void *tenc_cnn_w[3] = {}, *tenc_cnn_b[3] = {}, *tenc_cnn_lng[3] = {}, *tenc_cnn_lnb[3] = {};
    BiLstmPtrs tenc_lstm{};

    BiLstmPtrs pred_dur_lstm[4]{};  // three of the encoder and the one that the durations are read from
    int pred_dur_aln_slot[3]{};
    const void *pred_dur_proj_w = nullptr, *pred_dur_proj_b = nullptr;
    BiLstmPtrs pred_shared{};
    AdainResBlkPtrs pred_f0[3]{}, pred_n[3]{};
    const void *pred_f0_proj_w = nullptr, *pred_f0_proj_b = nullptr, *pred_n_proj_w = nullptr, *pred_n_proj_b = nullptr;

    const void *dec_f0_conv_w = nullptr, *dec_f0_conv_b = nullptr, *dec_n_conv_w = nullptr, *dec_n_conv_b = nullptr;
    const void *dec_asr_res_w = nullptr, *dec_asr_res_b = nullptr;
    AdainResBlkPtrs dec_encode{};
    AdainResBlkPtrs dec_decode[4]{};

    const void *gen_ms_w = nullptr, *gen_ms_b = nullptr;
    const void *gen_ups_w[2] = {}, *gen_ups_b[2] = {};
    const void *gen_nc_w[2] = {}, *gen_nc_b[2] = {};
    GenResBlockPtrs gen_noise_res[2]{};
    GenResBlockPtrs gen_resblocks[6]{};
    const void *gen_conv_post_w = nullptr, *gen_conv_post_w_f16 = nullptr, *gen_conv_post_b = nullptr;

    // Kernels (shared tf_cuda_conv1d.cuh + model-specific tf_kokoro_kernels.cuh)
    CUfunction fn_conv_128x64 = nullptr;
    CUfunction fn_conv_64x128 = nullptr;
    CUfunction fn_conv_64x64 = nullptr;
    CUfunction fn_conv_64x32 = nullptr;
    CUfunction fn_conv_32x64 = nullptr;
    CUfunction fn_conv_32x32 = nullptr;
    CUfunction fn_conv1d_f32 = nullptr;
    CUfunction fn_col2im = nullptr;
    CUfunction fn_dw_pool_f32 = nullptr;
    CUfunction fn_dw_pool_f16 = nullptr;
    CUfunction fn_inorm_part = nullptr;
    CUfunction fn_inorm_part_v4 = nullptr;
    CUfunction fn_inorm_fin = nullptr;
    CUfunction fn_adain_snake_v4 = nullptr;
    CUfunction fn_adain_lrelu_f16 = nullptr;
    CUfunction fn_adain_lrelu_f32 = nullptr;
    CUfunction fn_lrelu_f16 = nullptr;
    CUfunction fn_scale_lrelu_f16 = nullptr;
    CUfunction fn_bilstm_f32 = nullptr;
    CUfunction fn_bilstm_w16 = nullptr;
    CUfunction fn_bilstm_smem16 = nullptr;
    CUfunction fn_bilstm = nullptr;  // the GPU has the 16 SMs it needs
    CUfunction fn_f0_phase = nullptr;
    CUfunction fn_windows = nullptr;

    CUfunction fn_prefold_styles = nullptr;
    CUfunction fn_compute_pred_dur = nullptr;
    CUfunction fn_albert_emb = nullptr;
    CUfunction fn_add_bias = nullptr;
    CUfunction fn_gelu_new = nullptr;
    CUfunction fn_res_ln = nullptr;
    CUfunction fn_albert_attn = nullptr;
    CUfunction fn_tenc_emb = nullptr;
    CUfunction fn_ln_lrelu = nullptr;
    CUfunction fn_cat_style = nullptr;
    CUfunction fn_adaln_cat = nullptr;
    CUfunction fn_align_gather = nullptr;
    CUfunction fn_up2_f32 = nullptr;
    CUfunction fn_up2_pad_f16 = nullptr;
    CUfunction fn_pad_f16 = nullptr;
    CUfunction fn_res_rsqrt2 = nullptr;
    CUfunction fn_cat_dec_enc = nullptr;
    CUfunction fn_cat_dec_dec = nullptr;
    CUfunction fn_f0_cumsum = nullptr;
    CUfunction fn_m_source = nullptr;
    CUfunction fn_stft_fwd = nullptr;
    CUfunction fn_istft_frames = nullptr;
    CUfunction fn_istft_ola = nullptr;

    // Static frontend buffers (T_ph <= 512)
    static constexpr int kMaxPh = 512;
    void* d_input_ids = nullptr;
    void* d_bert_emb = nullptr;
    void* d_bert_x = nullptr;
    void* d_bert_mid = nullptr;
    void* d_bert_qkv = nullptr;
    void* d_bert_ctx = nullptr;
    void* d_bert_proj = nullptr;
    void* d_bert_ffn = nullptr;
    void* d_d_en = nullptr;
    void* d_dur_d = nullptr;
    void* d_lstm_out = nullptr;
    void* d_dur_logits = nullptr;
    void* d_pred_dur = nullptr;
    void* d_tenc_a = nullptr;
    void* d_tenc_b = nullptr;
    void* d_tenc_windows = nullptr;
    void* d_t_en = nullptr;
    void* d_inorm_pd = nullptr;
    void* d_inorm_pd2 = nullptr;
    void* d_eff_scale = nullptr;
    void* d_eff_bias = nullptr;
    void* d_bilstm_gates = nullptr;
    void* d_bilstm_h = nullptr;
    void* d_bilstm_sync = nullptr;
    void* d_bilstm_states = nullptr;
    std::unordered_map<const void*, void*> conv_rows;  // filters in the order of conv1d_f32_gemm, by packed filter
    void* d_dummy = nullptr;

    // Pinned host staging for fast sync-free D2H/H2D
    int* h_pred_dur = nullptr;
    int* h_aln_idx = nullptr;
    int h_aln_cap = 0;

    // Dynamic utterance buffers (grown on demand based on T_aln)
    int cap_aln = 0;
    void* d_aln_idx = nullptr;
    void* d_gates_x = nullptr;
    void* d_en = nullptr;
    void* d_asr = nullptr;
    void* d_shared = nullptr;
    void* d_fn_a = nullptr;
    void* d_fn_b = nullptr;
    void* d_fn_c = nullptr;
    void* d_fn_sc = nullptr;
    void* d_f0 = nullptr;
    void* d_n = nullptr;
    void* d_f0_down = nullptr;
    void* d_n_down = nullptr;
    void* d_asr_res = nullptr;
    void* d_dec_in = nullptr;
    void* d_dec_x = nullptr;
    void* d_dec_mid = nullptr;
    void* d_dec_sc = nullptr;
    void* d_phase_low = nullptr;
    void* d_har_source = nullptr;
    void* d_ext_noise = nullptr;
    size_t cap_ext_noise_bytes = 0;
    void* d_har = nullptr;
    void* d_up_poly = nullptr;
    void* d_gen_x = nullptr;
    void* d_gen_src = nullptr;
    void* d_gen_rb = nullptr;
    void* d_gen_mid = nullptr;
    void* d_gen_acc = nullptr;
    void* d_xt_f16 = nullptr;
    void* d_post = nullptr;
    void* d_istft_frames = nullptr;
    void* d_audio_out = nullptr;

    // CUDA Graph tracking (warm on 1st call of shape, capture on 2nd, replay on 3rd+)
    bool enable_graphs = true;
    bool sdk = false;
    bool allow_tf32 = false;
    void* d_pitch_launches = nullptr;
    PitchRnn shared_rnn, duration_rnn[4];
    CUfunction fn_duration_norm = nullptr;
    CUfunction fn_albert_norm = nullptr, fn_pitch_sdpa = nullptr, fn_pitch_gelu = nullptr;
    void* d_bert_extra = nullptr;
    unsigned duration_calls = 0;
    int shared_calls = 0, style_calls = 0;
    PitchDnn pitch_dnn, pitch_project{256, 1, 1};
    PitchDnn pitch_first{512, 512, 3}, pitch_change{512, 256, 3}, pitch_skip{512, 256, 1};
    CUfunction fn_pitch_pool = nullptr;
    CUfunction fn_norm_pack = nullptr, fn_norm_apply = nullptr;
    CUfunction fn_pitch_pack = nullptr, fn_pitch_unpack = nullptr;
    bool use_bilstm_w16 = false; // default exact FP32 W_hh for 100% pred_dur match; selectable via env!
    std::unordered_set<uint64_t> warmed_graphs;

    // Required tensor: a missing key is recorded and fails create.

    mutable std::string missing_key;

    const void* wptr(const std::string& k) const {
        void* p = weights.ptr(k);

        if (!p && missing_key.empty()) missing_key = k;
        if (!p) {
            fprintf(stderr, "FATAL(kokoro_cuda): missing weight key '%s'\n", k.c_str());
        }
        return p;
    }

    size_t woff(const std::string& k) const {
        if (!weights.has(k) && missing_key.empty()) missing_key = k;
        return weights.offset(k);
    }

    int register_adain(const std::string& pfx, int C, bool use_pred_style) {
        StyleSlotDesc s{};
        s.fc_w_off = (unsigned long long)woff(pfx + ".fc_w");
        s.fc_b_off = (unsigned long long)woff(pfx + ".fc_b");
        s.C = C;
        s.use_pred_style = use_pred_style ? 1 : 0;
        style_buf_bytes = (style_buf_bytes + 15) & ~(size_t)15;
        s.gp1_off = (unsigned long long)style_buf_bytes;
        style_buf_bytes += (size_t)C * 4;
        style_buf_bytes = (style_buf_bytes + 15) & ~(size_t)15;
        s.beta_off = (unsigned long long)style_buf_bytes;
        style_buf_bytes += (size_t)C * 4;
        int idx = (int)adain_slots.size();
        adain_slots.push_back(s);
        return idx;
    }

    BiLstmPtrs load_bilstm(const std::string& pfx, int C_in) {
        BiLstmPtrs b{};
        b.w_ih     = wptr(pfx + ".w_ih");
        b.b        = wptr(pfx + ".b");
        b.w_hh     = wptr(pfx + ".w_hh");
        b.w_hh_f16 = wptr(pfx + ".w_hh_f16");
        b.C_in     = C_in;
        return b;
    }

    AdainResBlkPtrs load_adain_resblk(const std::string& pfx, int C_in, int C_out, bool upsample, bool learned_sc, bool use_pred_style) {
        AdainResBlkPtrs r{};
        r.C_in = C_in;
        r.C_in_pad = ((C_in + 31) / 32) * 32;
        r.C_out = C_out;
        r.upsample = upsample;
        r.learned_sc = learned_sc;
        r.norm1_slot = register_adain(pfx + ".norm1", C_in, use_pred_style);
        r.norm2_slot = register_adain(pfx + ".norm2", C_out, use_pred_style);
        r.conv1_w = wptr(pfx + ".conv1.w");
        r.conv1_b = wptr(pfx + ".conv1.b");
        r.conv2_w = wptr(pfx + ".conv2.w");
        r.conv2_b = wptr(pfx + ".conv2.b");
        if (upsample) {
            r.pool_w = wptr(pfx + ".pool.w");
            r.pool_b = wptr(pfx + ".pool.b");
        }
        if (learned_sc) {
            r.sc_w = wptr(pfx + ".sc.w");
        }
        return r;
    }

    GenResBlockPtrs load_gen_resblock(const std::string& pfx, int C, int K_sz) {
        GenResBlockPtrs g{};
        g.C = C;
        g.K_sz = K_sz;
        for (int m = 0; m < 3; ++m) {
            std::string ms = std::to_string(m);
            g.c1_w[m] = wptr(pfx + ".c1." + ms + ".w");
            g.c1_b[m] = wptr(pfx + ".c1." + ms + ".b");
            g.c2_w[m] = wptr(pfx + ".c2." + ms + ".w");
            g.c2_b[m] = wptr(pfx + ".c2." + ms + ".b");
            g.alpha1[m] = wptr(pfx + ".alpha1." + ms);
            g.alpha2[m] = wptr(pfx + ".alpha2." + ms);
            g.a1_slot[m] = register_adain(pfx + ".a1." + ms, C, false);
            g.a2_slot[m] = register_adain(pfx + ".a2." + ms, C, false);
        }
        return g;
    }

    void free_dynamic_buffers() {
        auto f = [](void*& p) { if (p) { cudaFree(p); p = nullptr; } };
        f(d_aln_idx); f(d_gates_x); f(d_en); f(d_asr); f(d_shared);
        f(d_fn_a); f(d_fn_b); f(d_fn_c); f(d_fn_sc);
        f(d_f0); f(d_n); f(d_f0_down); f(d_n_down); f(d_asr_res);
        f(d_dec_in); f(d_dec_x); f(d_dec_mid); f(d_dec_sc);
        f(d_phase_low); f(d_har_source); f(d_har); f(d_up_poly);
        f(d_gen_x); f(d_gen_src); f(d_gen_rb); f(d_gen_mid); f(d_gen_acc);
        f(d_xt_f16); f(d_post); f(d_istft_frames); f(d_audio_out);
        if (h_aln_idx) { cudaFreeHost(h_aln_idx); h_aln_idx = nullptr; }
        h_aln_cap = 0;
        cap_aln = 0;
    }

    void free_all() {
        free_dynamic_buffers();
        auto f = [](void*& p) { if (p) { cudaFree(p); p = nullptr; } };
        shared_rnn.close();
        for (auto& r : duration_rnn) r.close();
        pitch_dnn.close(); pitch_first.close(); pitch_change.close(); pitch_skip.close();
        pitch_project.close();
        f(d_pitch_launches);
        f(d_ext_noise); cap_ext_noise_bytes = 0;
        f(d_style_slots); f(d_style_folded); f(d_ref_s); f(d_speed); f(d_seed); f(d_rand_ini);
        f(d_input_ids); f(d_bert_emb); f(d_bert_x); f(d_bert_mid);
        f(d_bert_qkv); f(d_bert_ctx); f(d_bert_proj); f(d_bert_ffn);
        f(d_d_en); f(d_dur_d); f(d_lstm_out); f(d_dur_logits); f(d_pred_dur);
        f(d_tenc_a); f(d_tenc_b); f(d_tenc_windows); f(d_t_en);
        f(d_inorm_pd); f(d_inorm_pd2); f(d_eff_scale); f(d_eff_bias);
        f(d_bilstm_gates); f(d_bilstm_h); f(d_bilstm_sync); f(d_bilstm_states); f(d_dummy);
        if (h_pred_dur) { cudaFreeHost(h_pred_dur); h_pred_dur = nullptr; }
        for (auto& w : conv_rows) cudaFree(w.second);
        conv_rows.clear();
        tfcuda::free_tfw_weights(weights);
        tfcuda::destroy_context(ctx);
    }

    bool ensure_dynamic_buffers(int T_aln) {
        if (T_aln <= cap_aln) return true;
        // Reallocating device pointers invalidates captured CUDA graphs!
        cudaStreamSynchronize(ctx.stream);
        tfcuda::graph_clear(ctx);
        warmed_graphs.clear();
        free_dynamic_buffers();

        int cap = std::max(256, ((T_aln + 63) / 64) * 64);
        int cap_f0  = 2 * cap;
        int cap_up0 = 10 * cap_f0;
        int cap_up1 = 6 * cap_up0 + 1;
        int cap_wav = 300 * cap_f0;

        auto alloc = [&](void*& p, size_t bytes) -> bool {
            cudaError_t ce = cudaMalloc(&p, std::max<size_t>(bytes, 256));
            if (ce != cudaSuccess) {
                ctx.last_error = std::string("cudaMalloc failed: ") + cudaGetErrorString(ce);
                return false;
            }
            return true;
        };

        bool ok = true;
        ok &= alloc(d_aln_idx,      (size_t)cap * 4);
        ok &= alloc(d_gates_x,      (size_t)std::max(kMaxPh, cap) * 2048 * 4);
        ok &= alloc(d_en,           (size_t)cap * 640 * 4);
        ok &= alloc(d_asr,          (size_t)cap * 512 * 4);
        ok &= alloc(d_shared,       (size_t)cap * 512 * 4);
        ok &= alloc(d_fn_a,         (size_t)cap_f0 * 512 * 4);
        ok &= alloc(d_fn_b,         (size_t)cap_f0 * 512 * 4);
        ok &= alloc(d_fn_c,         (size_t)cap_f0 * 512 * 4);
        ok &= alloc(d_fn_sc,        (size_t)cap_f0 * 512 * 4);
        ok &= alloc(d_f0,           (size_t)cap_f0 * 4);
        ok &= alloc(d_n,            (size_t)cap_f0 * 4);
        ok &= alloc(d_f0_down,      (size_t)cap * 4);
        ok &= alloc(d_n_down,       (size_t)cap * 4);
        ok &= alloc(d_asr_res,      (size_t)cap * 64 * 4);
        ok &= alloc(d_dec_in,       (size_t)cap * 1090 * 4);
        ok &= alloc(d_dec_x,        (size_t)cap_f0 * 1024 * 4);
        ok &= alloc(d_dec_mid,      (size_t)cap_f0 * 1090 * 4);
        ok &= alloc(d_dec_sc,       (size_t)cap_f0 * 1024 * 4);
        ok &= alloc(d_phase_low,    (size_t)cap_f0 * 9 * 4);
        ok &= alloc(d_har_source,   (size_t)cap_wav * 4);
        ok &= alloc(d_har,          (size_t)cap_up1 * 22 * 4);

        size_t up_poly_elems = std::max((size_t)cap_f0 * 5120, (size_t)cap_up0 * 1536);
        ok &= alloc(d_up_poly,      up_poly_elems * 4);

        size_t gen_elems = std::max((size_t)cap_up0 * 256, (size_t)cap_up1 * 128);
        ok &= alloc(d_gen_x,        gen_elems * 4);
        ok &= alloc(d_gen_src,      gen_elems * 4);
        ok &= alloc(d_gen_rb,       gen_elems * 4);
        ok &= alloc(d_gen_mid,      gen_elems * 4);
        ok &= alloc(d_gen_acc,      gen_elems * 4);

        size_t xt_f16_elems = std::max<size_t>({(size_t)cap_f0 * 1120, gen_elems});
        ok &= alloc(d_xt_f16,       xt_f16_elems * 2);

        ok &= alloc(d_post,         (size_t)cap_up1 * 22 * 4);
        ok &= alloc(d_istft_frames, (size_t)cap_up1 * 20 * 4);
        ok &= alloc(d_audio_out,    (size_t)cap_wav * 4);

        if (ok) {
            cudaError_t ce = cudaMallocHost(&h_aln_idx, (size_t)cap * sizeof(int));
            if (ce != cudaSuccess) {
                ctx.last_error = std::string("cudaMallocHost h_aln_idx failed: ") + cudaGetErrorString(ce);
                ok = false;
            }
        }
        if (!ok) {
            free_dynamic_buffers();
            return false;
        }
        cap_aln = cap;
        h_aln_cap = cap;
        return true;
    }

    // ------------------------------------------------------------------
    // Launch Helpers
    // ------------------------------------------------------------------
    bool gemm_f32(const void* A, int M, int K, const void* B, int N, void* C, float beta = 0.0f) {
        // C[M, N] = A[M, K] @ B[N, K]^T + beta * C  (strict IEEE FP32 pedantic!)
        return tfcuda::lt_gemm(
            ctx, M, N, K, false, true,
            CUDA_R_32F, A, K,
            CUDA_R_32F, B, K,
            CUDA_R_32F, C, N,
            1.0f, beta, CUBLASLT_EPILOGUE_DEFAULT, nullptr, CUDA_R_32F, 1, 0, 0, 0, true);
    }

    bool gemm_f16_to_f32(const void* A, int M, int K, const void* B, int N, void* C, float beta = 0.0f) {
        return tfcuda::lt_gemm(
            ctx, M, N, K, false, true,
            CUDA_R_16F, A, K,
            CUDA_R_16F, B, K,
            CUDA_R_32F, C, N,
            1.0f, beta, CUBLASLT_EPILOGUE_DEFAULT, nullptr, CUDA_R_32F, 1, 0, 0, 0, false);
    }

    bool add_bias(void* Y, const void* bias, int M, int N) {
        void* args[] = { &Y, &bias, &M, &N };
        return tfcuda::launch_kernel(ctx, fn_add_bias, div_up(N, 64), div_up(M, 4), 1, 64, 4, 1, 0, args);
    }

    // Convolution as one matrix product. `windows` takes T_out * taps * C_in floats.
    bool conv1d_f32_gemm(const void* X, void* Y, const void* W, const void* bias,
                         int T_in, int T_out, int C_in, int C_out, int taps, int stride, void* windows) {
        const int pad = (taps - stride) / 2, K = taps * C_in;
        if (taps > 1) {
            void* args[] = { (void*)&X, &windows, &T_in, &T_out, &C_in, &taps, &stride, (void*)&pad };
            if (!tfcuda::launch_kernel(ctx, fn_windows, div_up(T_out * K / 2, 256), 1, 1, 256, 1, 1, 0, args)) return false;
        }
        return tfcuda::lt_gemm(
            ctx, T_out, C_out, K, false, true,
            CUDA_R_32F, taps > 1 ? windows : X, K, CUDA_R_32F, conv_rows.at(W), K, CUDA_R_32F, Y, C_out,
            1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, bias, CUDA_R_32F, 1, 0, 0, 0, true);
    }

    // Reorders a filter [taps, C_out, C_in] to [C_out, taps * C_in] for conv1d_f32_gemm.
    bool prepare_conv(const void* W, int taps, int C_out, int C_in) {
        const size_t row = (size_t)C_in * 4;
        void* p = nullptr;
        if (!W || cudaMalloc(&p, taps * row * C_out) != cudaSuccess) return false;
        conv_rows[W] = p;
        for (int k = 0; k < taps; ++k)
            if (cudaMemcpy2DAsync(static_cast<uint8_t*>(p) + k * row, taps * row, static_cast<const uint8_t*>(W) + k * C_out * row,
                                  row, row, C_out, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) return false;
        return true;
    }

    bool run_bilstm(const BiLstmPtrs& bl, const void* X, void* Out, int T, bool allow_w16 = false) {
        if (!gemm_f32(X, T, bl.C_in, bl.w_ih, 2048, d_gates_x, 0.0f)) return false;
        if (fn_bilstm) {
            void* args[] = { &d_gates_x, (void*)&bl.b, (void*)&bl.w_hh, &Out, &d_bilstm_states, &T };
            // The blocks wait for each other, so all of them have to be resident at once.
            const CUresult status = cuLaunchCooperativeKernel(fn_bilstm, 16, 1, 1, 512, 1, 1, 0, ctx.stream, args);
            if (status != CUDA_SUCCESS) ctx.last_error = "LSTM launch failed with CUDA error " + std::to_string((int)status);
            return status == CUDA_SUCCESS;
        }
        if (!add_bias(d_gates_x, bl.b, T, 2048)) return false;
        if (fn_bilstm_smem16 && ctx.sm_count >= 32 && ctx.max_smem_optin >= 69632) {
            if (cudaMemsetAsync(d_bilstm_sync, 0, 16, ctx.stream) != cudaSuccess) return false;
            void* args[] = { &d_gates_x, (void*)&bl.w_hh, &Out, &d_bilstm_gates, &d_bilstm_h, &d_bilstm_sync, &T };
            return tfcuda::launch_kernel(ctx, fn_bilstm_smem16, 16, 2, 1, 256, 1, 1, 65536, args);
        } else if (allow_w16 && use_bilstm_w16) {
            void* args[] = { &d_gates_x, (void*)&bl.w_hh_f16, &Out, &T };
            return tfcuda::launch_kernel(ctx, fn_bilstm_w16, 2, 1, 1, 1024, 1, 1, 0, args);
        } else {
            void* args[] = { &d_gates_x, (void*)&bl.w_hh, &Out, &T };
            return tfcuda::launch_kernel(ctx, fn_bilstm_f32, 2, 1, 1, 256, 1, 1, 0, args);
        }
    }

    bool pitch_shared(const void* x, void* y, int frames) {
        if (!sdk) return run_bilstm(pred_shared, x, y, frames, true);
        if (!shared_rnn.run(x, y, frames)) {
            ctx.last_error = shared_rnn.error;
            return false;
        }
        ++shared_calls;
        return true;
    }

    bool run_inorm_adain_stats(const void* X, int T, int slot_idx) {
        const auto& sl = adain_slots[slot_idx];
        int C = sl.C;
        int n_blocks = std::clamp(T / 256, 1, 64);
        if ((C & 31) == 0 && T >= 512) {
            void* args[] = { (void*)&X, &d_inorm_pd, &d_inorm_pd2, &T, &C, &n_blocks };
            if (!tfcuda::launch_kernel(ctx, fn_inorm_part_v4, (unsigned int)(C / 32), (unsigned int)n_blocks, 1, 8, 32, 1, 0, args)) return false;
        } else {
            void* args[] = { (void*)&X, &d_inorm_pd, &d_inorm_pd2, &T, &C, &n_blocks };
            if (!tfcuda::launch_kernel(ctx, fn_inorm_part, div_up(C, 32), (unsigned int)n_blocks, 1, 32, 8, 1, 0, args)) return false;
        }
        void* gp1_p  = static_cast<uint8_t*>(d_style_folded) + sl.gp1_off;
        void* beta_p = static_cast<uint8_t*>(d_style_folded) + sl.beta_off;
        float eps = 1e-5f;
        void* fargs[] = { (void*)&X, &d_inorm_pd, &d_inorm_pd2, &gp1_p, &beta_p, &d_eff_scale, &d_eff_bias, &T, &C, &n_blocks, &eps };
        return tfcuda::launch_kernel(ctx, fn_inorm_fin, div_up(C, 256), 1, 1, 256, 1, 1, 0, fargs);
    }

    // Zero-im2col sliding-window Tensor Core dilated Conv1d launcher!
    bool run_conv1d_mma(
        const void* X_f16, const void* W, const void* bias,
        void* out, const void* skip, void* aux_f16,
        int T, int C_in_pad, int C_out, int K_sz, int dilation, int pad,
        int epi, float scale = 1.0f)
    {
        CUfunction fn = fn_conv_64x64;
        int bm = 64, bn = 64, tpg = 128;
        if (C_out <= 32) {
            if (T >= 256) { fn = fn_conv_64x32; bm = 64; bn = 32; tpg = 128; }
            else          { fn = fn_conv_32x32; bm = 32; bn = 32; tpg = 128; }
        } else if (T <= (C_out >= 512 ? 512 : 192) ||
                   (ctx.sm_arch >= 80 && C_in_pad == 256 && C_out == 256 && T >= 256 &&
                    2 * static_cast<int>(div_up(T, 64)) < ctx.sm_count)) {
            // Generator stage 0 has just two 128-channel tiles. When that
            // grid cannot cover the SMs, split both time and channels.
            // Each output still sees the same BK=32 MMA reduction order.
            // The wide decoder layers have few steps, where 64-step tiles leave a mostly empty last row.
            fn = fn_conv_32x64; bm = 32; bn = 64; tpg = 128;
        } else if (C_out >= 128 && T >= 256) {
            // 64x128 cuts X global reads in HALF vs 128x64 for C=128/256/512/1024!
            fn = fn_conv_64x128; bm = 64; bn = 128; tpg = 256;
        } else {
            fn = fn_conv_64x64; bm = 64; bn = 64; tpg = 128;
        }

        int span = bm + (K_sz - 1) * dilation;
        unsigned int smem_bytes = (unsigned int)((2 * bn + span) * 40 * 2);
        const void* sk = skip ? skip : d_dummy;
        void* ax = aux_f16 ? aux_f16 : d_dummy;
        void* args[] = {
            (void*)&X_f16, (void*)&W, (void*)&bias,
            &out, (void*)&sk, &ax,
            &T, &C_in_pad, &C_out,
            &K_sz, &dilation, &pad,
            &epi, &scale
        };
        return tfcuda::launch_kernel(ctx, fn, div_up(C_out, bn), div_up(T, bm), 1, (unsigned int)tpg, 1, 1, smem_bytes, args);
    }

    // The style projection is a linear layer with one row. Like PyTorch, it asks cuBLASLt, which adds up in another order on other cards.
    bool pitch_style(const void* w, const void* bias, int C, void* out) {
        return albert_linear(1, 128, 2 * C, static_cast<const float*>(d_ref_s) + 128, w, bias, out);
    }

    bool run_predictor_adain(const void* X, void* Y, int T, int slot_idx, bool matched) {
        const auto& sl = adain_slots[slot_idx];
        int C = sl.C;
        if (matched) {
            // d_up_poly is idle during F0 normalization. The four temporary
            // vectors plus two T*C tensors fit in cap_f0 * 15360 floats.
            if (T <= 0 || (C != 256 && C != 512) || !sl.use_pred_style) return false;
            float* x = static_cast<float*>(d_up_poly);
            float* y = x + (size_t)T * C;
            float* ones = y + (size_t)T * C;
            float* zeros = ones + C;
            float* style = zeros + C;
            const auto* base = static_cast<const uint8_t*>(weights.d_ptr);
            if (!pitch_style(base + sl.fc_w_off, base + sl.fc_b_off, C, style)) return false;
            ++style_calls;
            void* pack[] = { (void*)&X, &x, &ones, &zeros, &T, &C };
            if (!tfcuda::launch_kernel(ctx, fn_norm_pack, div_up(T*C,256), 1,1,256,1,1,0,pack)) return false;
            if (!pitch_dnn.normalize(C, T, x, y, ones, zeros)) {
                ctx.last_error = pitch_dnn.error;
                return false;
            }
            void* apply[] = { &y, &style, &Y, &T, &C, &d_pitch_launches };
            return tfcuda::launch_kernel(ctx, fn_norm_apply, div_up(T*C,256), 1,1,256,1,1,0,apply);
        }
        if (!run_inorm_adain_stats(X, T, slot_idx)) return false;
        float slope = 0.2f;
        void* args[] = { (void*)&X, &d_eff_scale, &d_eff_bias, &Y, &T, &C, &slope };
        return tfcuda::launch_kernel(ctx, fn_adain_lrelu_f32, div_up(C, 32), div_up(T, 8), 1, 32, 8, 1, 0, args);
    }

    bool pitch_conv(PitchDnn& plan, int counter, const void* X, void* Y, const void* W,
                    const void* bias, int T) {
        // d_up_poly holds cap_f0 * 15360 floats, cap_f0 >= 512. The largest
        // working set is 1024*T + 3*512*512 floats, all aligned by 32 bytes.
        int ci = plan.ci, co = plan.co, taps = plan.taps;
        float* x = static_cast<float*>(d_up_poly);
        float* w = x + (size_t)T * ci;
        float* y = w + taps * ci * co;
        void* pack[] = { (void*)&X, (void*)&W, &x, &w, &T, &ci, &co, &taps };
        if (!tfcuda::launch_kernel(ctx, fn_pitch_pack, std::max(T, co*taps)*(ci/256),
                                   1, 1, 256, 1, 1, 0, pack)) return false;
        if (!plan.run(T, x, w, y, ctx.lt_workspace, ctx.lt_workspace_bytes)) {
            ctx.last_error = plan.error;
            return false;
        }
        void* unpack[] = { &y, (void*)&bias, &Y, &T, &co, &d_pitch_launches, &counter };
        return tfcuda::launch_kernel(ctx, fn_pitch_unpack, div_up(T*co, 256), 1, 1, 256, 1, 1, 0, unpack);
    }

    bool shortcut_f0(const void* X, int frames, const AdainResBlkPtrs& blk, void* Y, bool matched) {
        if (matched)
            return blk.C_in == 512 && blk.C_out == 256 &&
                   pitch_conv(pitch_skip, 5, X, Y, blk.sc_w, nullptr, frames);
        return gemm_f32(X, frames, blk.C_in, blk.sc_w, blk.C_out, Y, 0.f);
    }

    bool predictor_conv(const void* X, void* Y, const void* W, const void* bias,
                        int T, int C_in, int C_out, bool matched) {
        // F0[1].conv2 and both F0[2] convolutions use exactly the same shape,
        // scratch addresses and stream. Repack the current weights before each call.
        if (!matched) return conv1d_f32_gemm(X, Y, W, bias, T, T, C_in, C_out, 3, 1, d_up_poly);
        if (C_in == 256 && C_out == 256)
            return pitch_conv(pitch_dnn, 1, X, Y, W, bias, T);
        if (C_in == 512 && C_out == 512)
            return pitch_conv(pitch_first, 3, X, Y, W, bias, T);
        return C_in == 512 && C_out == 256 && pitch_conv(pitch_change, 4, X, Y, W, bias, T);
    }

    bool run_adain_resblk_f32(const AdainResBlkPtrs& blk, const void* X, void* Out, int T_in, bool matched = false) {
        int T_out = blk.upsample ? (2 * T_in) : T_in;
        if (blk.upsample) {
            void* uargs[] = { (void*)&X, &d_fn_c, &T_in, (void*)&blk.C_in };
            if (!tfcuda::launch_kernel(ctx, fn_up2_f32, div_up(blk.C_in, 32), div_up(T_out, 8), 1, 32, 8, 1, 0, uargs)) return false;
            if (blk.learned_sc) {
                if (!shortcut_f0(d_fn_c, T_out, blk, d_fn_sc, matched)) return false;
            } else {
                if (cudaMemcpyAsync(d_fn_sc, d_fn_c, (size_t)T_out * blk.C_out * 4, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) return false;
            }
        } else if (blk.learned_sc) {
            if (!gemm_f32(X, T_in, blk.C_in, blk.sc_w, blk.C_out, d_fn_sc, 0.0f)) return false;
        } else {
            if (cudaMemcpyAsync(d_fn_sc, X, (size_t)T_in * blk.C_out * 4, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) return false;
        }

        // norm1 + lrelu(0.2) (+ pool if upsample)
        if (!run_predictor_adain(X, blk.upsample ? d_fn_b : d_fn_c, T_in, blk.norm1_slot, matched)) return false;
        if (blk.upsample) {
            void* pargs[] = { &d_fn_b, (void*)&blk.pool_w, (void*)&blk.pool_b, &d_fn_c, &T_in, (void*)&blk.C_in };
            if (!tfcuda::launch_kernel(ctx, matched ? fn_pitch_pool : fn_dw_pool_f32, div_up(blk.C_in, 32), div_up(T_out, 8), 1, 32, 8, 1, 0, pargs)) return false;
        }

        if (!predictor_conv(d_fn_c, d_fn_b, blk.conv1_w, blk.conv1_b, T_out, blk.C_in, blk.C_out, matched)) return false;
        if (!run_predictor_adain(d_fn_b, d_fn_c, T_out, blk.norm2_slot, matched)) return false;
        if (!predictor_conv(d_fn_c, Out, blk.conv2_w, blk.conv2_b, T_out, blk.C_out, blk.C_out, matched)) return false;
        int N = T_out * blk.C_out;
        void* rargs[] = { &Out, &d_fn_sc, &N };
        return tfcuda::launch_kernel(ctx, fn_res_rsqrt2, div_up(N, 256), 1, 1, 256, 1, 1, 0, rargs);
    }

    // Fast FP16-Conv1d + FP32-AdaIN/Residual AdainResBlk1d (Decoder encode & decode[0..3])
    bool run_adain_resblk_dec(const AdainResBlkPtrs& blk, const void* X, void* Out, int T_in) {
        int T_out = blk.upsample ? (2 * T_in) : T_in;
        {
            CUfunction fn_pad = blk.upsample ? fn_up2_pad_f16 : fn_pad_f16;
            void* pargs[] = { (void*)&X, &d_xt_f16, &T_in, (void*)&blk.C_in, (void*)&blk.C_in_pad };
            if (!tfcuda::launch_kernel(ctx, fn_pad, div_up(blk.C_in_pad, 32), div_up(T_out, 8), 1, 32, 8, 1, 0, pargs)) return false;
        }
        if (!gemm_f16_to_f32(d_xt_f16, T_out, blk.C_in_pad, blk.sc_w, blk.C_out, d_dec_sc, 0.0f)) return false;

        if (!run_inorm_adain_stats(X, T_in, blk.norm1_slot)) return false;
        float slope = 0.2f;
        if (blk.upsample) {
            void* aargs[] = { (void*)&X, &d_eff_scale, &d_eff_bias, &d_dec_mid, &T_in, (void*)&blk.C_in, &slope };
            if (!tfcuda::launch_kernel(ctx, fn_adain_lrelu_f32, div_up(blk.C_in, 32), div_up(T_in, 8), 1, 32, 8, 1, 0, aargs)) return false;
            void* pargs[] = { &d_dec_mid, (void*)&blk.pool_w, (void*)&blk.pool_b, &d_xt_f16, &T_in, (void*)&blk.C_in, (void*)&blk.C_in_pad };
            if (!tfcuda::launch_kernel(ctx, fn_dw_pool_f16, div_up(blk.C_in_pad, 32), div_up(T_out, 8), 1, 32, 8, 1, 0, pargs)) return false;
        } else {
            void* aargs[] = { (void*)&X, &d_eff_scale, &d_eff_bias, &d_xt_f16, &T_in, (void*)&blk.C_in, (void*)&blk.C_in_pad, &slope };
            if (!tfcuda::launch_kernel(ctx, fn_adain_lrelu_f16, div_up(blk.C_in_pad, 32), div_up(T_in, 8), 1, 32, 8, 1, 0, aargs)) return false;
        }

        if (!run_conv1d_mma(d_xt_f16, blk.conv1_w, blk.conv1_b, d_dec_mid, nullptr, nullptr,
                       T_out, blk.C_in_pad, blk.C_out, 3, 1, 1, CEPI_STORE_F32)) return false;

        if (!run_inorm_adain_stats(d_dec_mid, T_out, blk.norm2_slot)) return false;
        {
            void* aargs[] = { &d_dec_mid, &d_eff_scale, &d_eff_bias, &d_xt_f16, &T_out, (void*)&blk.C_out, (void*)&blk.C_out, &slope };
            if (!tfcuda::launch_kernel(ctx, fn_adain_lrelu_f16, div_up(blk.C_out, 32), div_up(T_out, 8), 1, 32, 8, 1, 0, aargs)) return false;
        }

        if (!run_conv1d_mma(d_xt_f16, blk.conv2_w, blk.conv2_b, Out, d_dec_sc, nullptr,
                       T_out, blk.C_out, blk.C_out, 3, 1, 1, CEPI_SC_SCALE_F32, 0.7071067811865475f)) return false;
        return true;
    }

    // Fused AdaINResBlock1 (3 sub-steps, d={1,3,5})
    // Supports BOTH in-place (for noise_res: src==dst==work) AND zero-copy MRF fuse
    // (m=0 reads X_in -> writes work=X_in+conv2; m=1 updates work; m=2 writes acc =/+= work+conv2)!
    bool run_gen_resblock(
        const GenResBlockPtrs& rb,
        void* X_in, void* work, void* mrf_acc, int mrf_mode, // mrf_mode: 0=in-place on X_in, 1=store acc, 2=acc into acc
        int T)
    {
        static const int kDil[3] = { 1, 3, 5 };
        int C = rb.C;
        int C4 = C >> 2;
        for (int m = 0; m < 3; ++m) {
            int d1 = kDil[m];
            int p1 = (rb.K_sz * d1 - d1) / 2;
            int p2 = (rb.K_sz - 1) / 2;

            void* cur_in = (mrf_mode == 0) ? X_in : ((m == 0) ? X_in : work);

            if (!run_inorm_adain_stats(cur_in, T, rb.a1_slot[m])) return false;
            {
                void* sargs[] = { &cur_in, &d_eff_scale, &d_eff_bias, (void*)&rb.alpha1[m], &d_xt_f16, &T, &C };
                if (!tfcuda::launch_kernel(ctx, fn_adain_snake_v4, div_up(C4, 8), div_up(T, 32), 1, 8, 32, 1, 0, sargs)) return false;
            }
            if (!run_conv1d_mma(d_xt_f16, rb.c1_w[m], rb.c1_b[m], d_gen_mid, nullptr, nullptr,
                           T, C, C, rb.K_sz, d1, p1, CEPI_STORE_F32)) return false;

            if (!run_inorm_adain_stats(d_gen_mid, T, rb.a2_slot[m])) return false;
            {
                void* sargs[] = { &d_gen_mid, &d_eff_scale, &d_eff_bias, (void*)&rb.alpha2[m], &d_xt_f16, &T, &C };
                if (!tfcuda::launch_kernel(ctx, fn_adain_snake_v4, div_up(C4, 8), div_up(T, 32), 1, 8, 32, 1, 0, sargs)) return false;
            }

            if (mrf_mode == 0) {
                if (!run_conv1d_mma(d_xt_f16, rb.c2_w[m], rb.c2_b[m], X_in, nullptr, nullptr,
                               T, C, C, rb.K_sz, 1, p2, CEPI_RESIDUAL_F32)) return false;
            } else if (m == 0) {
                if (!run_conv1d_mma(d_xt_f16, rb.c2_w[m], rb.c2_b[m], work, X_in, nullptr,
                               T, C, C, rb.K_sz, 1, p2, CEPI_RB_SKIP_STORE)) return false;
            } else if (m == 1) {
                if (!run_conv1d_mma(d_xt_f16, rb.c2_w[m], rb.c2_b[m], work, nullptr, nullptr,
                               T, C, C, rb.K_sz, 1, p2, CEPI_RESIDUAL_F32)) return false;
            } else {
                int epi = (mrf_mode == 1) ? CEPI_RB_SKIP_STORE : CEPI_RB_SKIP_ACC;
                if (!run_conv1d_mma(d_xt_f16, rb.c2_w[m], rb.c2_b[m], mrf_acc, work, nullptr,
                               T, C, C, rb.K_sz, 1, p2, epi)) return false;
            }
        }
        return true;
    }

    // ------------------------------------------------------------------
    // Pipeline Stages (100% CUDA-Graph capture safe!)
    // ------------------------------------------------------------------
    // A failed insertion into a CUDA graph may leave the stream error-free.
    // Always check the submission itself and discard any partial capture.
    template<class Encode>
    bool submit_stage(uint64_t key, Encode encode) {
        if (enable_graphs && tfcuda::graph_has(ctx, key))
            return tfcuda::graph_launch(ctx, key);
        if (enable_graphs && warmed_graphs.count(key)) {
            if (ctx.graph_cache.size() >= 48) { tfcuda::graph_clear(ctx); warmed_graphs.clear(); }
            tfcuda::GraphCaptureGuard capture(ctx);
            if (capture.begin()) {
                if (!encode()) return false;
                if (capture.end(key)) return tfcuda::graph_launch(ctx, key);
            }
        }
        if (!encode()) return false;
        if (enable_graphs) warmed_graphs.insert(key);
        return true;
    }

    bool encode_stage1(int T_ph) {
        // 0. Fold all AdaIN styles on GPU (~8 us)
        {
            int n_slots = (int)adain_slots.size();
            unsigned long long sp_off = (unsigned long long)style_pred_off;
            void* args[] = { &weights.d_ptr, &d_ref_s, &d_style_slots, &d_style_folded, &sp_off, &n_slots };
            if (!tfcuda::launch_kernel(ctx, fn_prefold_styles, (unsigned int)n_slots, 1, 1, 256, 1, 1, 0, args)) return false;
        }

        if (!encode_albert(T_ph) || !project_duration(d_bert_x, d_d_en, T_ph) ||
            !duration_features(d_d_en, d_dur_d, T_ph)) return false;
        if (!duration_lstm(3, d_dur_d, d_lstm_out, T_ph)) return false;
        if (!gemm_f32(d_lstm_out, T_ph, 512, pred_dur_proj_w, 50, d_dur_logits)) return false;
        {
            void* args[] = { &d_dur_logits, (void*)&pred_dur_proj_b, &d_speed, &d_pred_dur, &T_ph };
            if (!tfcuda::launch_kernel(ctx, fn_compute_pred_dur, div_up(T_ph, 64), 1, 1, 64, 1, 1, 0, args)) return false;
        }

        return encode_text(T_ph);
    }

    bool albert_norm(int t, const void* x, const void* residual, const void* w,
                     const void* b, void* dst, bool embed = false) {
        void* ids = embed ? d_input_ids : nullptr;
        void* args[] = {&x, &residual, &w, &b, &dst, &ids, &d_bert_extra};
        return tfcuda::launch_kernel(ctx, fn_albert_norm, t, 1, 1, embed ? 32 : 128, 1, 1, 0, args);
    }

    bool albert_matched(int t) {
        if (!albert_norm(t, bert_word, nullptr, bert_emb_ln_w, bert_emb_ln_b, d_bert_emb, true) ||
            !albert_linear(t, 128, 768, d_bert_emb, bert_map_w, bert_map_b, d_bert_x)) return false;
        for (int l = 0; l < 12; ++l) {
            for (int i = 0; i < 3; ++i) {
                auto* w = static_cast<const float*>(bert_qkv_w) + i * 768 * 768;
                auto* b = static_cast<const float*>(bert_qkv_b) + i * 768;
                auto* y = static_cast<float*>(d_bert_qkv) + i * t * 768;
                if (!albert_linear(t, 768, 768, d_bert_x, w, b, y)) return false;
            }
            void* args[] = {&d_bert_qkv, &d_bert_ctx, &t};
            if (!tfcuda::launch_kernel(ctx, fn_pitch_sdpa, div_up(t,16), 12, 1, 32, 1, 1, 0, args)) return false;
            if (!albert_linear(t, 768, 768, d_bert_ctx, bert_out_w, bert_out_b, d_bert_proj) ||
                !albert_norm(t, d_bert_proj, d_bert_x, bert_attn_ln_w, bert_attn_ln_b, d_bert_mid) ||
                !albert_linear(t, 768, 2048, d_bert_mid, bert_ffn_w, bert_ffn_b, d_bert_ffn)) return false;
            void* act[] = {&d_bert_ffn};
            if (!tfcuda::launch_kernel(ctx, fn_pitch_gelu, t * 8, 1, 1, 256, 1, 1, 0, act)) return false;
            if (!albert_linear(t, 2048, 768, d_bert_ffn, bert_ffn_out_w, bert_ffn_out_b, d_bert_proj) ||
                !albert_norm(t, d_bert_proj, d_bert_mid, bert_full_ln_w, bert_full_ln_b, d_bert_x)) return false;
        }
        return true;
    }

    bool encode_albert(int T_ph) {
        if (sdk) return albert_matched(T_ph);
        // 1. ALBERT embeddings + LN + map_in
        {
            float eps = 1e-12f;
            void* args[] = { &d_input_ids, (void*)&bert_word, (void*)&bert_pos, (void*)&bert_emb_ln_w, (void*)&bert_emb_ln_b, &d_bert_emb, &T_ph, &eps };
            if (!tfcuda::launch_kernel(ctx, fn_albert_emb, (unsigned int)T_ph, 1, 1, 128, 1, 1, 0, args)) return false;
        }
        if (!gemm_f32(d_bert_emb, T_ph, 128, bert_map_w, 768, d_bert_x)) return false;
        if (!add_bias(d_bert_x, bert_map_b, T_ph, 768)) return false;

        // 2. 12 shared ALBERT layers
        int D768 = 768, D2048 = 2048;
        float eps12 = 1e-12f;
        for (int l = 0; l < 12; ++l) {
            if (!gemm_f32(d_bert_x, T_ph, 768, bert_qkv_w, 2304, d_bert_qkv)) return false;
            {
                void* args[] = { &d_bert_qkv, (void*)&bert_qkv_b, &d_bert_ctx, &T_ph };
                if (!tfcuda::launch_kernel(ctx, fn_albert_attn, (unsigned int)T_ph, 12, 1, 32, 1, 1, 0, args)) return false;
            }
            if (!gemm_f32(d_bert_ctx, T_ph, 768, bert_out_w, 768, d_bert_proj)) return false;
            {
                void* args[] = { &d_bert_x, &d_bert_proj, (void*)&bert_out_b, (void*)&bert_attn_ln_w, (void*)&bert_attn_ln_b, &d_bert_mid, &T_ph, &D768, &eps12 };
                if (!tfcuda::launch_kernel(ctx, fn_res_ln, (unsigned int)T_ph, 1, 1, 256, 1, 1, 0, args)) return false;
            }
            if (!gemm_f32(d_bert_mid, T_ph, 768, bert_ffn_w, 2048, d_bert_ffn)) return false;
            {
                void* args[] = { &d_bert_ffn, (void*)&bert_ffn_b, &T_ph, &D2048 };
                if (!tfcuda::launch_kernel(ctx, fn_gelu_new, div_up(2048, 64), div_up(T_ph, 4), 1, 64, 4, 1, 0, args)) return false;
            }
            if (!gemm_f32(d_bert_ffn, T_ph, 2048, bert_ffn_out_w, 768, d_bert_proj)) return false;
            {
                void* args[] = { &d_bert_mid, &d_bert_proj, (void*)&bert_ffn_out_b, (void*)&bert_full_ln_w, (void*)&bert_full_ln_b, &d_bert_x, &T_ph, &D768, &eps12 };
                if (!tfcuda::launch_kernel(ctx, fn_res_ln, (unsigned int)T_ph, 1, 1, 256, 1, 1, 0, args)) return false;
            }
        }

        return true;
    }

    // FP32 linear shapes here have their own bias-epilogue cache keys.
    // Pitch mode is immutable for a handle. Keep the 1 MiB plan selection
    // local to these calls, without shrinking cuDNN's actual workspace.
    bool albert_linear(int rows, int in, int out, const void* src,
                       const void* weights, const void* bias, void* dst) {
        struct Restore {
            tfcuda::Context& ctx;
            size_t bytes;
            bool tune;
            ~Restore() { ctx.lt_workspace_bytes = bytes; ctx.autotune_enabled = tune; }
        } guard{ctx, ctx.lt_workspace_bytes, ctx.autotune_enabled};
        if (sdk) {
            if (ctx.lt_workspace_bytes < (1u << 20)) {
                ctx.last_error = "Kokoro ALBERT needs 1 MiB for the reference plan";
                return false;
            }
            ctx.lt_workspace_bytes = 1u << 20;
            ctx.autotune_enabled = false;
        }
        return tfcuda::lt_gemm_nt(ctx, rows, out, in, CUDA_R_32F, src,
            CUDA_R_32F, weights, CUDA_R_32F, dst, 1.f, 0.f,
            CUBLASLT_EPILOGUE_BIAS, bias);
    }

    bool project_duration(void* bert, void* features, int T_ph) {
        // 3. bert_encoder -> features[T_ph, 512]
        // KModel uses a separate linear with bias in the addmm epilogue.
        if (sdk)
            return albert_linear(T_ph, 768, 512, bert, bert_enc_w, bert_enc_b, features);
        if (!gemm_f32(bert, T_ph, 768, bert_enc_w, 512, features)) return false;
        if (!add_bias(features, bert_enc_b, T_ph, 512)) return false;

        return true;
    }

    bool duration_lstm(int i, void* x, void* y, int tokens) {
        if (!sdk) return run_bilstm(pred_dur_lstm[i], x, y, tokens, false);
        if (!duration_rnn[i].run(x, y, tokens)) {
            ctx.last_error = duration_rnn[i].error;
            return false;
        }
        ++duration_calls;
        return true;
    }

    bool duration_norm(int i, void* x, void* out, int tokens) {
        const auto& sl = adain_slots[pred_dur_aln_slot[i]];
        void* s = static_cast<uint8_t*>(d_style_folded) + style_pred_off;
        if (sdk) {
            if (sl.C != 512 || !sl.use_pred_style) return false;
            const auto* base = static_cast<const uint8_t*>(weights.d_ptr);
            // d_eff_scale holds 1120 floats and is idle until the decoder.
            if (!pitch_style(base + sl.fc_w_off, base + sl.fc_b_off, sl.C, d_eff_scale)) return false;
            void* args[] = { &x, &d_eff_scale, &s, &out };
            return tfcuda::launch_kernel(ctx, fn_duration_norm, tokens, 1,1,128,1,1,0,args);
        }
        float eps5 = 1e-5f;
        void* gp1 = static_cast<uint8_t*>(d_style_folded) + sl.gp1_off;
        void* beta = static_cast<uint8_t*>(d_style_folded) + sl.beta_off;
        void* args[] = { &x, &gp1, &beta, &s, &out, &tokens, &eps5 };
        return tfcuda::launch_kernel(ctx, fn_adaln_cat, tokens, 1, 1, 256, 1, 1, 0, args);
    }

    bool duration_features(void* features, void* out, int T_ph) {
        // 4. DurationEncoder: cat([d_en, s_pred]) -> 3x (BiLSTM + AdaLN + cat(s_pred))
        void* d_style_pred = static_cast<uint8_t*>(d_style_folded) + style_pred_off;
        {
            void* args[] = { &features, &d_style_pred, &out, &T_ph };
            if (!tfcuda::launch_kernel(ctx, fn_cat_style, div_up(640, 64), div_up(T_ph, 4), 1, 64, 4, 1, 0, args)) return false;
        }
        for (int i = 0; i < 3; ++i) {
            if (!duration_lstm(i, out, d_lstm_out, T_ph) ||
                !duration_norm(i, d_lstm_out, out, T_ph)) return false;
        }
        return true;
    }

    bool encode_text(int T_ph) {
        float eps5 = 1e-5f;
        {
            void* args[] = { &d_input_ids, (void*)&tenc_emb, &d_tenc_a, &T_ph };
            if (!tfcuda::launch_kernel(ctx, fn_tenc_emb, div_up(512, 64), div_up(T_ph, 4), 1, 64, 4, 1, 0, args)) return false;
        }
        void* ta = d_tenc_a;
        void* tb = d_tenc_b;
        int D512 = 512;
        for (int i = 0; i < 3; ++i) {
            if (!conv1d_f32_gemm(ta, tb, tenc_cnn_w[i], tenc_cnn_b[i], T_ph, T_ph, 512, 512, 5, 1, d_tenc_windows)) return false;
            void* args[] = { &tb, (void*)&tenc_cnn_lng[i], (void*)&tenc_cnn_lnb[i], &T_ph, &D512, &eps5 };
            if (!tfcuda::launch_kernel(ctx, fn_ln_lrelu, (unsigned int)T_ph, 1, 1, 256, 1, 1, 0, args)) return false;
            std::swap(ta, tb);
        }
        return run_bilstm(tenc_lstm, ta, d_t_en, T_ph, false);
    }

    bool project_pitch(void* x, void* y, int T_f0) {
        if (sdk) return pitch_conv(pitch_project, 0, x, y, pred_f0_proj_w, pred_f0_proj_b, T_f0);
        int c256 = 256, c1 = 1, k1 = 1, s1 = 1, p0 = 0, d1 = 1;
        void* args[] = { &x, (void*)&pred_f0_proj_w, (void*)&pred_f0_proj_b, &y, &T_f0, &T_f0, &c256, &c1, &k1, &s1, &p0, &d1 };
        return tfcuda::launch_kernel(ctx, fn_conv1d_f32, 1, div_up(T_f0, 64), 1, 1, 64, 1, 0, args);
    }

    bool encode_stage234(int T_aln, int use_ext_noise, int use_rand_ini) {
        int T_f0  = 2 * T_aln;

        // Stage 2: Alignment + shared BiLSTM + F0 & N AdainResBlk1d (FP32)
        {
            int C640 = 640, C512 = 512;
            void* a1[] = { &d_dur_d, &d_aln_idx, &d_en, &T_aln, &C640 };
            if (!tfcuda::launch_kernel(ctx, fn_align_gather, div_up(640, 64), div_up(T_aln, 4), 1, 64, 4, 1, 0, a1)) return false;
            void* a2[] = { &d_t_en, &d_aln_idx, &d_asr, &T_aln, &C512 };
            if (!tfcuda::launch_kernel(ctx, fn_align_gather, div_up(512, 64), div_up(T_aln, 4), 1, 64, 4, 1, 0, a2)) return false;
        }
        if (!pitch_shared(d_en, d_shared, T_aln)) return false;

        // F0 branch
        if (!run_adain_resblk_f32(pred_f0[0], d_shared, d_fn_a, T_aln, sdk)) return false;
        if (!run_adain_resblk_f32(pred_f0[1], d_fn_a,   d_fn_b, T_aln, sdk)) return false;
        if (!run_adain_resblk_f32(pred_f0[2], d_fn_b,   d_fn_a, T_f0, sdk)) return false;
        if (!project_pitch(d_fn_a, d_f0, T_f0)) return false;

        // N branch
        if (!run_adain_resblk_f32(pred_n[0], d_shared, d_fn_a, T_aln)) return false;
        if (!run_adain_resblk_f32(pred_n[1], d_fn_a,   d_fn_b, T_aln)) return false;
        if (!run_adain_resblk_f32(pred_n[2], d_fn_b,   d_fn_a, T_f0)) return false;
        {
            int c256 = 256, c1 = 1, k1 = 1, s1 = 1, p0 = 0, d1 = 1;
            void* args[] = { &d_fn_a, (void*)&pred_n_proj_w, (void*)&pred_n_proj_b, &d_n, &T_f0, &T_f0, &c256, &c1, &k1, &s1, &p0, &d1 };
            if (!tfcuda::launch_kernel(ctx, fn_conv1d_f32, 1, div_up(T_f0, 64), 1, 1, 64, 1, 0, args)) return false;
        }

        if (!encode_decoder(T_aln)) return false;

        return encode_generator(T_f0, use_ext_noise, use_rand_ini);
    }

    bool encode_decoder(int T_aln) {
        int T_f0 = 2 * T_aln;
        // Stage 3: Decoder (F0/N conv + asr_res + encode + decode[0..3])
        {
            int c1 = 1, k3 = 3, s2 = 2, p1 = 1, d1 = 1;
            void* fargs[] = { &d_f0, (void*)&dec_f0_conv_w, (void*)&dec_f0_conv_b, &d_f0_down, &T_f0, &T_aln, &c1, &c1, &k3, &s2, &p1, &d1 };
            if (!tfcuda::launch_kernel(ctx, fn_conv1d_f32, 1, div_up(T_aln, 64), 1, 1, 64, 1, 0, fargs)) return false;
            void* nargs[] = { &d_n, (void*)&dec_n_conv_w, (void*)&dec_n_conv_b, &d_n_down, &T_f0, &T_aln, &c1, &c1, &k3, &s2, &p1, &d1 };
            if (!tfcuda::launch_kernel(ctx, fn_conv1d_f32, 1, div_up(T_aln, 64), 1, 1, 64, 1, 0, nargs)) return false;
        }
        if (!gemm_f32(d_asr, T_aln, 512, dec_asr_res_w, 64, d_asr_res)) return false;
        if (!add_bias(d_asr_res, dec_asr_res_b, T_aln, 64)) return false;

        {
            void* args[] = { &d_asr, &d_f0_down, &d_n_down, &d_dec_in, &T_aln };
            if (!tfcuda::launch_kernel(ctx, fn_cat_dec_enc, div_up(514, 64), div_up(T_aln, 4), 1, 64, 4, 1, 0, args)) return false;
        }
        if (!run_adain_resblk_dec(dec_encode, d_dec_in, d_dec_x, T_aln)) return false;
        for (int i = 0; i < 4; ++i) {
            void* args[] = { &d_dec_x, &d_asr_res, &d_f0_down, &d_n_down, &d_dec_in, &T_aln };
            if (!tfcuda::launch_kernel(ctx, fn_cat_dec_dec, div_up(1090, 64), div_up(T_aln, 4), 1, 64, 4, 1, 0, args)) return false;
            void* dst = (i == 3) ? d_gen_x : d_dec_x;
            if (!run_adain_resblk_dec(dec_decode[i], d_dec_in, dst, T_aln)) return false;
        }

        return true;
    }

    bool encode_generator(int T_f0, int use_ext_noise, int use_rand_ini) {
        int T_up0 = 10 * T_f0;
        int T_up1 = 6 * T_up0 + 1;
        int N_wav = 300 * T_f0;
        // Stage 4: ISTFTNet Generator
        {
            void* cargs[] = { &d_f0, &d_rand_ini, &d_phase_low, &T_f0, &use_rand_ini };
            void* phase[] = { &d_f0, &d_phase_low, &T_f0 };
            if (!(sdk ? tfcuda::launch_kernel(ctx, fn_f0_cumsum, 1, 1, 1, 32, 1, 1, 0, cargs)
                      : tfcuda::launch_kernel(ctx, fn_f0_phase, 1, 1, 1, 256, 1, 1, 0, phase))) return false;
            void* ini = use_rand_ini ? d_rand_ini : nullptr;

            void* en_p = use_ext_noise ? d_ext_noise : d_dummy;
            void* margs[] = { &d_f0, &d_phase_low, (void*)&gen_ms_w, (void*)&gen_ms_b, &en_p, &d_seed, &ini, &d_har_source, &T_f0, &N_wav, &use_ext_noise };
            if (!tfcuda::launch_kernel(ctx, fn_m_source, div_up(N_wav, 256), 1, 1, 256, 1, 1, 0, margs)) return false;

            void* stargs[] = { &d_har_source, &d_har, &N_wav, &T_up1 };
            if (!tfcuda::launch_kernel(ctx, fn_stft_fwd, div_up(T_up1, 256), 1, 1, 256, 1, 1, 0, stargs)) return false;

            // d_up_poly is idle until the first upsampling.
            if (!conv1d_f32_gemm(d_har, d_gen_src, gen_nc_w[0], gen_nc_b[0], T_up1, T_up0, 22, 256, 12, 6, d_up_poly)) return false;
        }

        // Upsample Stage 0 (T_f0 -> T_up0, C=256)
        if (!run_gen_resblock(gen_noise_res[0], d_gen_src, d_gen_src, nullptr, 0, T_up0)) return false;
        {
            int c512 = 512;
            float sl01 = 0.1f;
            void* largs[] = { &d_gen_x, &d_xt_f16, &T_f0, &c512, &c512, &sl01 };
            if (!tfcuda::launch_kernel(ctx, fn_lrelu_f16, div_up(512, 32), div_up(T_f0, 8), 1, 32, 8, 1, 0, largs)) return false;
        }
        if (!gemm_f16_to_f32(d_xt_f16, T_f0, 512, gen_ups_w[0], 20 * 256, d_up_poly)) return false;
        {
            int c256 = 256, k20 = 20, s10 = 10, p5 = 5, ref0 = 0, add1 = 1, emit0 = 0;
            float sl0 = 0.0f;
            void* cargs[] = { &d_up_poly, (void*)&gen_ups_b[0], &d_gen_src, &d_gen_x, &d_dummy,
                              &T_f0, &T_up0, &T_up0, &c256, &c256, &k20, &s10, &p5, &ref0, &add1, &emit0, &sl0 };
            if (!tfcuda::launch_kernel(ctx, fn_col2im, div_up(256, 32), div_up(T_up0, 8), 1, 32, 8, 1, 0, cargs)) return false;
        }
        // Fused 3x MRF ResBlocks (zero copy, zero zero, zero add_scaled!)
        for (int j = 0; j < 3; ++j) {
            if (!run_gen_resblock(gen_resblocks[j], d_gen_x, d_gen_rb, d_gen_acc, (j == 0) ? 1 : 2, T_up0)) return false;
        }

        // Upsample Stage 1 (T_up0 -> T_up1 = 6*T_up0 + 1, C=128)
        if (!conv1d_f32_gemm(d_har, d_gen_src, gen_nc_w[1], gen_nc_b[1], T_up1, T_up1, 22, 128, 1, 1, nullptr)) return false;
        if (!run_gen_resblock(gen_noise_res[1], d_gen_src, d_gen_src, nullptr, 0, T_up1)) return false;
        {
            // Fused (1/3) scale + LeakyReLU(0.1) -> d_xt_f16!
            int n0 = T_up0 * 256;
            float inv3 = 1.0f / 3.0f;
            float sl01 = 0.1f;
            void* slargs[] = { &d_gen_acc, &d_xt_f16, &n0, &inv3, &sl01 };
            if (!tfcuda::launch_kernel(ctx, fn_scale_lrelu_f16, div_up(n0, 256), 1, 1, 256, 1, 1, 0, slargs)) return false;
        }
        if (!gemm_f16_to_f32(d_xt_f16, T_up0, 256, gen_ups_w[1], 12 * 128, d_up_poly)) return false;
        {
            int t_raw1 = 6 * T_up0;
            int c128 = 128, k12 = 12, s6 = 6, p3 = 3, ref1 = 1, add1 = 1, emit0 = 0;
            float sl0 = 0.0f;
            void* cargs[] = { &d_up_poly, (void*)&gen_ups_b[1], &d_gen_src, &d_gen_x, &d_dummy,
                              &T_up0, &t_raw1, &T_up1, &c128, &c128, &k12, &s6, &p3, &ref1, &add1, &emit0, &sl0 };
            if (!tfcuda::launch_kernel(ctx, fn_col2im, div_up(128, 32), div_up(T_up1, 8), 1, 32, 8, 1, 0, cargs)) return false;
        }
        for (int j = 0; j < 3; ++j) {
            if (!run_gen_resblock(gen_resblocks[3 + j], d_gen_x, d_gen_rb, d_gen_acc, (j == 0) ? 1 : 2, T_up1)) return false;
        }

        // Final fused (1/3) scale + LeakyReLU(0.01) -> FP16 + conv_post(128->22, k=7) + 20-pt iSTFT
        {
            int n1 = T_up1 * 128;
            float inv3 = 1.0f / 3.0f;
            float sl001 = 0.01f;
            void* slargs[] = { &d_gen_acc, &d_xt_f16, &n1, &inv3, &sl001 };
            if (!tfcuda::launch_kernel(ctx, fn_scale_lrelu_f16, div_up(n1, 256), 1, 1, 256, 1, 1, 0, slargs)) return false;
        }
        if (!run_conv1d_mma(d_xt_f16, gen_conv_post_w_f16, gen_conv_post_b, d_post, nullptr, nullptr,
                       T_up1, 128, 22, 7, 1, 3, CEPI_STORE_F32)) return false;
        {
            void* fargs[] = { &d_post, &d_istft_frames, &T_up1 };
            if (!tfcuda::launch_kernel(ctx, fn_istft_frames, div_up(T_up1, 256), 1, 1, 256, 1, 1, 0, fargs)) return false;
            void* oargs[] = { &d_istft_frames, &d_audio_out, &N_wav, &T_up1 };
            if (!tfcuda::launch_kernel(ctx, fn_istft_ola, div_up(N_wav, 256), 1, 1, 256, 1, 1, 0, oargs)) return false;
        }
        return true;
    }

    void* sdk_tensor(const std::string& name, size_t count) {
        const auto it = weights.tensors.find(name);
        if (it == weights.tensors.end() || it->second.dtype != "float32" ||
            it->second.nbytes != count * sizeof(float)) {
            g_last_error = "Invalid Kokoro SDK tensor: " + name;
            return nullptr;
        }
        return weights.ptr(name);
    }

    bool init_recurrent(PitchRnn& layer, const std::string& name, bool packed) {
        constexpr int count = 2 * 1024 * (640 + 256 + 2);
        auto* raw = static_cast<const float*>(sdk_tensor(name, count));
        if (!raw) return false;
        if (layer.load(ctx.stream, raw, count, packed, allow_tf32)) return true;
        g_last_error = layer.error;
        return false;
    }

    // The layer that the durations are read from. A sum near k + 0.5 rounds to another number of frames when this layer does not
    // round like PyTorch's, which uses TF32 on Ampere and later. The pack holds its weights for the engine's own kernel, with the
    // recurrent ones transposed and the two biases in one sum, so the second bias is zero here.
    bool init_duration_rnn(PitchRnn& layer) {
        constexpr int gates = 1024, inputs = 640, units = 256, half = gates * (inputs + units + 2);
        const auto* w_ih = static_cast<const float*>(sdk_tensor("pred.lstm.w_ih", 2 * gates * inputs));
        const auto* w_hh = static_cast<const float*>(sdk_tensor("pred.lstm.w_hh", 2 * gates * units));
        const auto* bias = static_cast<const float*>(sdk_tensor("pred.lstm.b", 2 * gates));
        if (!w_ih || !w_hh || !bias) return false;
        std::vector<float> all(2 * half, 0.0f), turned(2 * gates * units);
        auto copy = [](void* dst, const void* src, size_t n, cudaMemcpyKind kind) { return cudaMemcpy(dst, src, n * sizeof(float), kind) == cudaSuccess; };
        bool ok = copy(turned.data(), w_hh, turned.size(), cudaMemcpyDeviceToHost);
        for (int d = 0; ok && d < 2; ++d) {
            float* to = all.data() + d * half;
            ok = copy(to, w_ih + d * gates * inputs, gates * inputs, cudaMemcpyDeviceToHost) &&
                 copy(to + gates * (inputs + units), bias + d * gates, gates, cudaMemcpyDeviceToHost);
            for (int g = 0; g < gates; ++g)
                for (int u = 0; u < units; ++u) to[gates * inputs + g * units + u] = turned[(size_t)(d * units + u) * gates + g];
        }
        void* device = nullptr;
        ok = ok && cudaMalloc(&device, all.size() * sizeof(float)) == cudaSuccess && copy(device, all.data(), all.size(), cudaMemcpyHostToDevice);
        if (!ok) g_last_error = "Kokoro duration weights could not be copied";
        else if (!(ok = layer.load(ctx.stream, static_cast<const float*>(device), 2 * half, false, allow_tf32))) g_last_error = layer.error;
        if (device) {
            cudaStreamSynchronize(ctx.stream);
            cudaFree(device);
        }
        return ok;
    }

    bool init_pitch() {
        if (!pitch_dnn.init(ctx.stream, true, allow_tf32)) {
            g_last_error = pitch_dnn.error;
            return false;
        }
        for (auto* p : {&pitch_first, &pitch_change, &pitch_skip, &pitch_project}) {
            if (!p->init(ctx.stream, false, allow_tf32)) { g_last_error = p->error; return false; }
        }
        d_bert_extra = sdk_tensor("sdk.embeddings", (kMaxPh + 1) * 128);
        if (!d_bert_extra || !init_recurrent(shared_rnn, "sdk.shared", false)) return false;
        for (int i = 0; i < 3; ++i) {
            if (!init_recurrent(duration_rnn[i], "sdk.duration." + std::to_string(i), true)) return false;
        }
        return init_duration_rnn(duration_rnn[3]);
    }

    bool init(const char* common_cuh, const char* conv1d_cuh, const char* kokoro_cuh, const char* tfw_path) {
        if (!tfw_path || !tfw_path[0]) { g_last_error = "Invalid .tfw path"; return false; }
        std::string p_common = (common_cuh && common_cuh[0])
            ? std::string(common_cuh)
            : tfcuda::resolve_shader_path("tf_cuda_common.cuh", "kokoro");
        std::string p_conv1d = (conv1d_cuh && conv1d_cuh[0])
            ? std::string(conv1d_cuh)
            : tfcuda::resolve_shader_path("tf_cuda_conv1d.cuh", "kokoro");
        std::string p_kokoro = (kokoro_cuh && kokoro_cuh[0])
            ? std::string(kokoro_cuh)
            : tfcuda::resolve_shader_path("tf_kokoro_cuda.cuh", "kokoro");
        if (p_common.empty() || p_conv1d.empty() || p_kokoro.empty()) {
            g_last_error = "Failed to resolve Kokoro CUDA shader paths";
            return false;
        }
        if (!tfcuda::init_context(ctx, 0, 32)) { g_last_error = ctx.last_error; return false; }

        if (!tfcuda::load_tfw_weights(ctx, tfw_path, weights, false)) {
            g_last_error = ctx.last_error;
            return false;
        }

        std::string s_common, s_conv1d, s_kokoro;
        if (!tfcuda::read_text_file(p_common, s_common) ||
            !tfcuda::read_text_file(p_conv1d, s_conv1d) ||
            !tfcuda::read_text_file(p_kokoro, s_kokoro)) {
            g_last_error = "Failed to read CUDA kernel source headers (.cuh)";
            return false;
        }
        // Strip #pragma once when concatenating into single NVRTC translation unit
        auto strip_po = [](std::string s) {
            const std::string tok = "#pragma once";
            size_t p = 0;
            while ((p = s.find(tok, p)) != std::string::npos) s.replace(p, tok.size(), "// pragma once");
            return s;
        };
        std::string full_src = strip_po(s_common) + "\n" + strip_po(s_conv1d) + "\n" + strip_po(s_kokoro);

        if (sdk) full_src.insert(0, "#define TF_KK_TORCH_PHASE 1\n");
        // Compile WITHOUT --use_fast_math for strict IEEE FP32 trig/STFT/Snake1d/exp accuracy!
        mod = tfcuda::compile_or_load_module(
            ctx, "tf_kokoro_cuda", full_src, {"-DTF_CUDA_STRICT_IEEE=1", "--no-fast-math"}, false);
        if (!mod) { g_last_error = ctx.last_error; return false; }

        // Bind all kernels
        auto gk = [&](const char* name) -> CUfunction {
            CUfunction fn = tfcuda::get_kernel(ctx, mod, name);
            if (!fn) g_last_error = ctx.last_error;
            return fn;
        };
        fn_conv_128x64     = gk("tf_conv1d_mma_f16_128x64");
        fn_conv_64x128     = gk("tf_conv1d_mma_f16_64x128");
        fn_conv_64x64      = gk("tf_conv1d_mma_f16_64x64");
        fn_conv_64x32      = gk("tf_conv1d_mma_f16_64x32");
        fn_conv_32x64      = gk("tf_conv1d_mma_f16_32x64");
        fn_conv_32x32      = gk("tf_conv1d_mma_f16_32x32");
        fn_conv1d_f32      = gk("tf_conv1d_f32");
        fn_col2im          = gk("tf_col2im_transpose1d_f32");
        fn_dw_pool_f32     = gk("tf_dw_conv_transpose1d_k3_s2_f32");
        fn_dw_pool_f16     = gk("tf_dw_conv_transpose1d_k3_s2_to_f16");
        fn_inorm_part      = gk("tf_inorm_partial_f32");
        fn_inorm_part_v4   = gk("tf_inorm_partial_vec4_f32");
        fn_inorm_fin       = gk("tf_inorm_finalize_adain_f32");
        fn_adain_snake_v4  = gk("tf_adain_snake_vec4_f32_to_f16");
        fn_adain_lrelu_f16 = gk("tf_adain_lrelu_f32_to_f16");
        fn_adain_lrelu_f32 = gk("tf_adain_lrelu_f32");
        fn_lrelu_f16       = gk("tf_lrelu_f32_to_f16");
        fn_scale_lrelu_f16 = gk("tf_scale_lrelu_f32_to_f16");
        fn_bilstm_f32      = gk("tf_bilstm_h256_f32");
        fn_bilstm_w16      = gk("tf_bilstm_h256_w16_f32");
        fn_bilstm_smem16   = gk("tf_bilstm_h256_smem16_f32");

        fn_prefold_styles   = gk("kk_prefold_styles_f32");
        fn_compute_pred_dur = gk("kk_compute_pred_dur_f32");
        fn_albert_emb       = gk("kk_albert_embed_ln_f32");
        fn_add_bias         = gk("kk_add_bias_f32");
        fn_gelu_new         = gk("kk_add_bias_gelu_new_f32");
        fn_res_ln           = gk("kk_res_bias_ln_f32");
        fn_albert_attn      = gk("kk_albert_attn_f32");
        fn_tenc_emb         = gk("kk_tenc_embed_f32");
        fn_ln_lrelu         = gk("kk_ln_lrelu_inplace_f32");
        fn_cat_style        = gk("kk_concat_style_f32");
        fn_adaln_cat        = gk("kk_adaln_concat_style_f32");
        fn_align_gather     = gk("kk_align_gather_f32");
        fn_up2_f32          = gk("kk_upsample2_f32");
        fn_up2_pad_f16      = gk("kk_upsample2_pad_f32_to_f16");
        fn_pad_f16          = gk("kk_pad_f32_to_f16");
        fn_res_rsqrt2       = gk("kk_res_add_rsqrt2_f32");
        fn_cat_dec_enc      = gk("kk_concat_dec_encode_f32");
        fn_cat_dec_dec      = gk("kk_concat_dec_decode_f32");
        if (sdk) {
            fn_pitch_pack = gk("kk_pitch_pack_nchw");
            fn_pitch_unpack = gk("kk_pitch_unpack_nchw");
            fn_norm_pack = gk("kk_pitch_norm_pack");
            fn_norm_apply = gk("kk_pitch_norm_apply");
            fn_duration_norm = gk("kk_pitch_duration_norm");
            fn_albert_norm = gk("kk_pitch_albert_norm");
            fn_pitch_sdpa = gk("kk_pitch_sdpa");
            fn_pitch_gelu = gk("kk_pitch_gelu");
            fn_pitch_pool = gk("kk_pitch_pool");
            if (!fn_pitch_pack || !fn_pitch_unpack || !fn_norm_pack ||
                !fn_norm_apply || !fn_duration_norm || !fn_albert_norm ||
                !fn_pitch_sdpa || !fn_pitch_gelu || !fn_pitch_pool || !init_pitch()) return false;
            // Each length replaces plans and workspaces referenced by the previous length.
            enable_graphs = false;
        }
        if (ctx.sm_count >= 16) fn_bilstm = gk("kk_bilstm");
        fn_f0_phase         = gk("kk_f0_phase");
        fn_windows          = gk("kk_windows");
        fn_f0_cumsum        = gk("kk_f0_phase_cumsum_f32");
        fn_m_source         = gk("kk_m_source_gen_f32");
        fn_stft_fwd         = gk("kk_stft20_forward_f32");
        fn_istft_frames     = gk("kk_istft20_frames_f32");
        fn_istft_ola        = gk("kk_istft20_ola_f32");

        if (!fn_conv_128x64 || !fn_istft_ola || !fn_prefold_styles) return false;

        // Opt-in dynamic SMEM if needed (>48 KB on larger dilations, safe up to max_smem_optin)
        for (CUfunction cf : {fn_conv_128x64, fn_conv_64x128, fn_conv_64x64, fn_conv_64x32, fn_conv_32x64, fn_conv_32x32, fn_bilstm_smem16}) {
            tfcuda::set_kernel_max_smem(ctx, cf, 65536);
        }

        if (const char* eg = std::getenv("TF_KK_NO_GRAPHS")) {
            if (eg[0] == '1') enable_graphs = false;
        }
        if (const char* bw = std::getenv("TF_KK_BILSTM_W16")) {
            if (!sdk && bw[0] == '1') use_bilstm_w16 = true;
        }

        // Bind all tensor pointers & register AdaIN slots
        bert_word = wptr("bert.emb.word"); bert_pos = wptr("bert.emb.pos");
        {
            // Phoneme vocabulary = rows of the [n_vocab, 128] fp32 word embedding.
            auto it = weights.tensors.find("bert.emb.word");
            if (it != weights.tensors.end()) {
                if (!it->second.shape.empty()) n_vocab = it->second.shape[0];
                else if (it->second.nbytes) n_vocab = (int)(it->second.nbytes / (128 * sizeof(float)));
            }
            if (n_vocab <= 0) {
                ctx.last_error = "Cannot determine phoneme vocabulary size from bert.emb.word";
                return false;
            }
        }
        bert_emb_ln_w = wptr("bert.emb.ln_w"); bert_emb_ln_b = wptr("bert.emb.ln_b");
        bert_map_w = wptr("bert.emb.map_w"); bert_map_b = wptr("bert.emb.map_b");
        bert_qkv_w = wptr("bert.layer.qkv_w"); bert_qkv_b = wptr("bert.layer.qkv_b");
        bert_out_w = wptr("bert.layer.out_w"); bert_out_b = wptr("bert.layer.out_b");
        bert_attn_ln_w = wptr("bert.layer.attn_ln_w"); bert_attn_ln_b = wptr("bert.layer.attn_ln_b");
        bert_ffn_w = wptr("bert.layer.ffn_w"); bert_ffn_b = wptr("bert.layer.ffn_b");
        bert_ffn_out_w = wptr("bert.layer.ffn_out_w"); bert_ffn_out_b = wptr("bert.layer.ffn_out_b");
        bert_full_ln_w = wptr("bert.layer.full_ln_w"); bert_full_ln_b = wptr("bert.layer.full_ln_b");
        bert_enc_w = wptr("bert_enc.w"); bert_enc_b = wptr("bert_enc.b");

        tenc_emb = wptr("tenc.emb");
        for (int i = 0; i < 3; ++i) {
            std::string p = "tenc.cnn." + std::to_string(i);
            tenc_cnn_w[i] = wptr(p + ".w"); tenc_cnn_b[i] = wptr(p + ".b");
            tenc_cnn_lng[i] = wptr(p + ".ln_g"); tenc_cnn_lnb[i] = wptr(p + ".ln_b");
        }
        tenc_lstm = load_bilstm("tenc.lstm", 512);

        for (int i = 0; i < 3; ++i) {
            pred_dur_lstm[i] = load_bilstm("pred.dur_lstm." + std::to_string(i), 640);
            pred_dur_aln_slot[i] = register_adain("pred.dur_aln." + std::to_string(i), 512, true);
        }
        pred_dur_lstm[3] = load_bilstm("pred.lstm", 640);
        pred_dur_proj_w = wptr("pred.dur_proj.w"); pred_dur_proj_b = wptr("pred.dur_proj.b");
        pred_shared = load_bilstm("pred.shared", 640);

        pred_f0[0] = load_adain_resblk("pred.f0.0", 512, 512, false, false, true);
        pred_f0[1] = load_adain_resblk("pred.f0.1", 512, 256, true,  true,  true);
        pred_f0[2] = load_adain_resblk("pred.f0.2", 256, 256, false, false, true);
        pred_n[0]  = load_adain_resblk("pred.n.0",  512, 512, false, false, true);
        pred_n[1]  = load_adain_resblk("pred.n.1",  512, 256, true,  true,  true);
        pred_n[2]  = load_adain_resblk("pred.n.2",  256, 256, false, false, true);
        pred_f0_proj_w = wptr("pred.f0_proj.w"); pred_f0_proj_b = wptr("pred.f0_proj.b");
        pred_n_proj_w  = wptr("pred.n_proj.w");  pred_n_proj_b  = wptr("pred.n_proj.b");

        dec_f0_conv_w = wptr("dec.f0_conv.w"); dec_f0_conv_b = wptr("dec.f0_conv.b");
        dec_n_conv_w  = wptr("dec.n_conv.w");  dec_n_conv_b  = wptr("dec.n_conv.b");
        dec_asr_res_w = wptr("dec.asr_res.w"); dec_asr_res_b = wptr("dec.asr_res.b");
        dec_encode    = load_adain_resblk("dec.encode",   514,  1024, false, true, false);
        dec_decode[0] = load_adain_resblk("dec.decode.0", 1090, 1024, false, true, false);
        dec_decode[1] = load_adain_resblk("dec.decode.1", 1090, 1024, false, true, false);
        dec_decode[2] = load_adain_resblk("dec.decode.2", 1090, 1024, false, true, false);
        dec_decode[3] = load_adain_resblk("dec.decode.3", 1090, 512,  true,  true, false);

        gen_ms_w = wptr("gen.m_source.w"); gen_ms_b = wptr("gen.m_source.b");
        for (int i = 0; i < 2; ++i) {
            gen_ups_w[i] = wptr("gen.ups." + std::to_string(i) + ".w");
            gen_ups_b[i] = wptr("gen.ups." + std::to_string(i) + ".b");
            gen_nc_w[i]  = wptr("gen.noise_convs." + std::to_string(i) + ".w");
            gen_nc_b[i]  = wptr("gen.noise_convs." + std::to_string(i) + ".b");
        }
        gen_noise_res[0] = load_gen_resblock("gen.noise_res.0", 256, 7);
        gen_noise_res[1] = load_gen_resblock("gen.noise_res.1", 128, 11);
        static const int kRbK[3] = { 3, 7, 11 };
        for (int j = 0; j < 3; ++j) {
            gen_resblocks[j]     = load_gen_resblock("gen.resblocks." + std::to_string(j),     256, kRbK[j]);
            gen_resblocks[3 + j] = load_gen_resblock("gen.resblocks." + std::to_string(3 + j), 128, kRbK[j]);
        }
        gen_conv_post_w     = wptr("gen.conv_post.w");
        gen_conv_post_w_f16 = wptr("gen.conv_post.w_f16");
        gen_conv_post_b     = wptr("gen.conv_post.b");

        style_buf_bytes = (style_buf_bytes + 15) & ~(size_t)15;
        style_pred_off = style_buf_bytes;
        style_buf_bytes += 128 * 4;

        auto alloc = [&](void*& p, size_t bytes) -> bool {
            cudaError_t ce = cudaMalloc(&p, std::max<size_t>(bytes, 256));
            if (ce != cudaSuccess) {
                g_last_error = std::string("cudaMalloc failed: ") + cudaGetErrorString(ce);
                return false;
            }
            return true;
        };

        bool ok = true;
        ok &= alloc(d_style_slots,  adain_slots.size() * sizeof(StyleSlotDesc));
        ok &= alloc(d_style_folded, style_buf_bytes);
        ok &= alloc(d_ref_s,        256 * 4);
        ok &= alloc(d_speed,        16);
        ok &= alloc(d_seed,         16);
        ok &= alloc(d_rand_ini,     64);
        ok &= alloc(d_input_ids,    kMaxPh * 4);
        ok &= alloc(d_bert_emb,     kMaxPh * 128 * 4);
        ok &= alloc(d_bert_x,       kMaxPh * 768 * 4);
        ok &= alloc(d_bert_mid,     kMaxPh * 768 * 4);
        ok &= alloc(d_bert_qkv,     kMaxPh * 2304 * 4);
        ok &= alloc(d_bert_ctx,     kMaxPh * 768 * 4);
        ok &= alloc(d_bert_proj,    kMaxPh * 768 * 4);
        ok &= alloc(d_bert_ffn,     kMaxPh * 2048 * 4);
        ok &= alloc(d_d_en,         kMaxPh * 512 * 4);
        ok &= alloc(d_dur_d,        kMaxPh * 640 * 4);
        ok &= alloc(d_lstm_out,     kMaxPh * 512 * 4);
        ok &= alloc(d_dur_logits,   kMaxPh * 50 * 4);
        ok &= alloc(d_pred_dur,     kMaxPh * 4);
        ok &= alloc(d_tenc_a,       kMaxPh * 512 * 4);
        ok &= alloc(d_tenc_b,       kMaxPh * 512 * 4);
        ok &= alloc(d_tenc_windows, kMaxPh * 2560 * 4);
        for (auto* w : tenc_cnn_w) ok = ok && prepare_conv(w, 5, 512, 512);
        for (int i = 0; i < 6; ++i) {
            const auto& block = i < 3 ? pred_n[i] : pred_f0[i - 3];
            if (sdk && i >= 3) break;  // those run in cuDNN
            ok = ok && prepare_conv(block.conv1_w, 3, block.C_out, block.C_in) && prepare_conv(block.conv2_w, 3, block.C_out, block.C_out);
        }
        ok = ok && prepare_conv(gen_nc_w[0], 12, 256, 22) && prepare_conv(gen_nc_w[1], 1, 128, 22);
        ok &= alloc(d_t_en,         kMaxPh * 512 * 4);
        ok &= alloc(d_inorm_pd,     64 * 1120 * 4);
        ok &= alloc(d_inorm_pd2,    64 * 1120 * 4);
        ok &= alloc(d_eff_scale,    1120 * 4);
        ok &= alloc(d_eff_bias,     1120 * 4);
        ok &= alloc(d_bilstm_gates, 2 * 1024 * 4);
        ok &= alloc(d_bilstm_h,     2 * 256 * 4);
        ok &= alloc(d_bilstm_sync,  64);
        ok = ok && alloc(d_bilstm_states, 1025 * 8) && cudaMemsetAsync(d_bilstm_states, 0, 1025 * 8, ctx.stream) == cudaSuccess;
        if (sdk) ok &= alloc(d_pitch_launches, 6 * sizeof(unsigned));
        ok &= alloc(d_dummy,        256);
        if (!ok) return false;

        auto status = cudaMallocHost(&h_pred_dur, kMaxPh * sizeof(int));
        if (status == cudaSuccess)
            status = cudaMemcpyAsync(d_style_slots, adain_slots.data(), adain_slots.size() * sizeof(StyleSlotDesc),
                                     cudaMemcpyHostToDevice, ctx.stream);
        if (status == cudaSuccess) status = cudaMemsetAsync(d_rand_ini, 0, 64, ctx.stream);
        const auto upload = cudaStreamSynchronize(ctx.stream);
        if (status == cudaSuccess) status = upload;
        if (status != cudaSuccess) {
            g_last_error = std::string("Kokoro input setup failed: ") + cudaGetErrorString(status);
            return false;
        }

        if (!ensure_dynamic_buffers(256)) {
            g_last_error = ctx.last_error;
            return false;
        }
        return true;
    }

    bool copy_input(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
        const auto status = cudaMemcpyAsync(dst, src, bytes, kind, ctx.stream);
        if (status == cudaSuccess) return true;
        cudaStreamSynchronize(ctx.stream);
        g_last_error = std::string("Kokoro input copy failed: ") + cudaGetErrorString(status);
        return false;
    }

    // The SDK callback returns borrowed CUDA tensors, valid through stream sync.
    using Draw = int (*)(int, const float**, const float**);

    int synthesize(
        const int* input_ids, int T_ph,
        const float* ref_s, float speed,
        uint32_t seed,
        const float* ext_noise, int ext_noise_len,
        const float* ext_rand_ini,
        float* out_audio, int max_audio,
        int* out_pred_dur,
        double* out_ms_front, double* out_ms_gen, Draw draw = nullptr)
    {
        if (sdk != (draw != nullptr)) {
            g_last_error = "Kokoro engine and excitation mode differ";
            return -1;
        }
        if (T_ph <= 0 || T_ph > kMaxPh) {
            g_last_error = "T_ph out of bounds [1..512]";
            return -1;
        }
        if (!input_ids || !ref_s || !out_audio || max_audio <= 0) {
            g_last_error = "Null input/output buffer or non-positive max_audio";
            return -1;
        }
        // speed divides every predicted duration on the GPU: 0 / tiny / NaN values explode the
        // alignment length (host heap overflow in h_aln_idx, undersized GPU buffers).
        if (!std::isfinite(speed) || speed < 0.1f || speed > 10.0f) {
            g_last_error = "speed must be finite and in [0.1, 10.0]";
            return -1;
        }
        // Phoneme ids index bert.emb.word / tenc.emb rows on the GPU: validate at the boundary.
        for (int i = 0; i < T_ph; ++i) {
            if (input_ids[i] < 0 || input_ids[i] >= n_vocab) {
                g_last_error = "Phoneme id " + std::to_string(input_ids[i]) + " out of range [0, " +
                               std::to_string(n_vocab) + ")";
                return -1;
            }
        }
        using clk = std::chrono::steady_clock;
        auto t0 = clk::now();

        duration_calls = 0;
        if (!copy_input(d_input_ids, input_ids, T_ph * sizeof(int), cudaMemcpyHostToDevice) ||
            !copy_input(d_ref_s, ref_s, 256 * sizeof(float), cudaMemcpyHostToDevice) ||
            !copy_input(d_speed, &speed, sizeof(float), cudaMemcpyHostToDevice)) return -3;
        const uint64_t key1 = (1ULL << 56) | (uint64_t)T_ph;
        if (!submit_stage(key1, [&] { return encode_stage1(T_ph); })) {
            cudaStreamSynchronize(ctx.stream);
            g_last_error = "Duration stage submission failed: " + ctx.last_error;
            return -3;
        }
        cudaError_t ce = cudaMemcpyAsync(h_pred_dur, d_pred_dur, T_ph * sizeof(int),
                                         cudaMemcpyDeviceToHost, ctx.stream);
        const auto ready = cudaStreamSynchronize(ctx.stream);
        if (ce == cudaSuccess) ce = ready;
        if (ce != cudaSuccess) {
            g_last_error = std::string("Kokoro duration read failed: ") + cudaGetErrorString(ce);
            return -3;
        }
        if (sdk && duration_calls != 4) {
            g_last_error = "Missing KModel duration recurrence";
            return -3;
        }

        // Overflow-checked total (int64) before any size arithmetic, allocation or host write.
        int64_t T_aln64 = 0;
        for (int i = 0; i < T_ph; ++i) {
            if (h_pred_dur[i] < 1) {
                g_last_error = "Invalid predicted duration from GPU";
                return -3;
            }
            T_aln64 += h_pred_dur[i];
        }
        if (out_pred_dur) std::memcpy(out_pred_dur, h_pred_dur, (size_t)T_ph * 4);
        if (T_aln64 * 600 > (int64_t)max_audio) {
            g_last_error = "Audio output exceeds max_audio buffer";
            return -2;
        }
        const int T_aln = (int)T_aln64;
        int T_f0  = 2 * T_aln;
        int N_wav = 300 * T_f0;
        if (!ensure_dynamic_buffers(T_aln)) {
            g_last_error = ctx.last_error;
            return -4;
        }

        if (draw) {
            ext_noise_len = draw(N_wav, &ext_rand_ini, &ext_noise);
            if (ext_noise_len != N_wav * 9 || !ext_rand_ini || !ext_noise) {
                g_last_error = "Kokoro excitation draw failed";
                return -3;
            }
        }
        const auto source = draw ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
        int pos = 0;
        for (int i = 0; i < T_ph; ++i) {
            for (int r = 0; r < h_pred_dur[i]; ++r) h_aln_idx[pos++] = i;
        }
        if (!copy_input(d_aln_idx, h_aln_idx, T_aln * sizeof(int), cudaMemcpyHostToDevice) ||
            !copy_input(d_seed, &seed, sizeof(seed), cudaMemcpyHostToDevice)) return -4;

        int use_ext_noise = 0;
        if (ext_noise && ext_noise_len >= N_wav * 9) {
            size_t nb = (size_t)N_wav * 9 * 4;
            if (nb > cap_ext_noise_bytes) {
                if (d_ext_noise) cudaFree(d_ext_noise);
                d_ext_noise = nullptr;
                cap_ext_noise_bytes = 0;
                cudaError_t me = cudaMalloc(&d_ext_noise, nb);
                if (me != cudaSuccess) {
                    d_ext_noise = nullptr;
                    g_last_error = std::string("cudaMalloc ext_noise failed: ") + cudaGetErrorString(me);
                    return -4;
                }
                cap_ext_noise_bytes = nb;
                tfcuda::graph_clear(ctx);
                warmed_graphs.clear();
            }
            if (!copy_input(d_ext_noise, ext_noise, nb, source)) return -4;
            use_ext_noise = 1;
        }

        int use_rand_ini = 0;
        // SDK still consumes the phase draw but drops sample zero during resampling.
        if (ext_rand_ini && !sdk) {
            if (!copy_input(d_rand_ini, ext_rand_ini, 9 * sizeof(float), source)) return -4;
            use_rand_ini = 1;
        }

        auto t1 = clk::now();

        // Stage 2+3+4: F0/N + Decoder + ISTFTNet Generator + iSTFT (with CUDA Graph replay!)
        uint64_t key2 = (2ULL << 56) | ((uint64_t)use_ext_noise << 50) | ((uint64_t)use_rand_ini << 49) | (uint64_t)T_aln;
        shared_calls = style_calls = 0;
        if (d_pitch_launches &&
            cudaMemsetAsync(d_pitch_launches, 0, 6 * sizeof(unsigned), ctx.stream) != cudaSuccess) {
            cudaStreamSynchronize(ctx.stream);
            g_last_error = "Pitch launch counter reset failed";
            return -5;
        }
        if (!submit_stage(key2, [&] { return encode_stage234(T_aln, use_ext_noise, use_rand_ini); })) {
            cudaStreamSynchronize(ctx.stream);
            g_last_error = "Stage 2-4 predictor or graph submission failed: " + ctx.last_error;
            return -5;
        }
        unsigned launches[6] = {};
        ce = cudaMemcpyAsync(out_audio, d_audio_out, (size_t)N_wav * 4, cudaMemcpyDeviceToHost, ctx.stream);
        if (ce == cudaSuccess && d_pitch_launches)
            ce = cudaMemcpyAsync(launches, d_pitch_launches, sizeof(launches), cudaMemcpyDeviceToHost, ctx.stream);
        cudaError_t sync = cudaStreamSynchronize(ctx.stream);
        if (ce == cudaSuccess) ce = sync;
        if (ce != cudaSuccess) {
            g_last_error = std::string("Stage 2-4 copy or sync failed: ") + cudaGetErrorString(ce);
            return -5;
        }
        if (sdk) {
            const unsigned expected[] = {1, 3, 6, 2, 1, 1};
            if (shared_calls != 1 || style_calls != 6 || !std::equal(launches, launches + 6, expected)) {
                g_last_error = "Incomplete Kokoro pitch execution";
                return -5;
            }
        }

        auto t2 = clk::now();
        if (out_ms_front) *out_ms_front = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (out_ms_gen)   *out_ms_gen   = std::chrono::duration<double, std::milli>(t2 - t1).count();
        tfcuda::flush_autotune_cache(ctx);
        return N_wav;
    }
};

} // namespace

extern "C" {

void tf_kk_destroy(void* handle);
static void* create_engine(const char* common_cuh, const char* conv1d_cuh,
                           const char* kokoro_cuh, const char* tfw_path, bool sdk, bool tf32 = false) {
    auto* eng = new KokoroCudaEngine();
    eng->sdk = sdk;
    eng->allow_tf32 = tf32;
    if (!eng->init(common_cuh, conv1d_cuh, kokoro_cuh, tfw_path)) {
        eng->free_all();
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

void* tf_kk_create(const char* common, const char* conv, const char* kokoro, const char* weights) {
    return create_engine(common, conv, kokoro, weights, false);
}

void* tf_kk_create_sdk(const char* common, const char* conv, const char* kokoro, const char* weights) {
    return create_engine(common, conv, kokoro, weights, true);
}

void* tf_kk_create_sdk_tf32(const char* common, const char* conv, const char* kokoro, const char* weights) {
    return create_engine(common, conv, kokoro, weights, true, true);
}

void tf_kk_destroy(void* handle) {
    if (!handle) return;
    auto* eng = static_cast<KokoroCudaEngine*>(handle);
    eng->free_all();
    delete eng;
}

const char* tf_kk_last_error() {
    return g_last_error.c_str();
}

const char* tf_kk_device_name(void* handle) {
    if (!handle) return "";
    return static_cast<KokoroCudaEngine*>(handle)->ctx.device_name.c_str();
}

const char* tf_kk_cubin_path(void* handle) {
    if (!handle) return "";
    return static_cast<KokoroCudaEngine*>(handle)->ctx.last_cubin_path.c_str();
}

int tf_kk_synthesize(
    void* handle,
    const int* input_ids, int T_ph,
    const float* ref_s, float speed,
    int /*commit_mode*/, uint32_t seed,
    const float* ext_noise, int ext_noise_len,
    float* out_audio, int max_audio,
    int* out_pred_dur,
    double* out_ms_front, double* out_ms_gen)
{
    if (!handle) { g_last_error = "null handle"; return -1; }
    TFCUDA_GUARD_CALL(static_cast<KokoroCudaEngine*>(handle), g_last_error, -1)
    return static_cast<KokoroCudaEngine*>(handle)->synthesize(
        input_ids, T_ph, ref_s, speed, seed,
        ext_noise, ext_noise_len, nullptr,
        out_audio, max_audio, out_pred_dur, out_ms_front, out_ms_gen);
}

int tf_kk_synthesize_ex(
    void* handle,
    const int* input_ids, int T_ph,
    const float* ref_s, float speed,
    uint32_t seed,
    const float* ext_noise, int ext_noise_len,
    const float* ext_rand_ini,
    float* out_audio, int max_audio,
    int* out_pred_dur,
    double* out_ms_front, double* out_ms_gen)
{
    if (!handle) { g_last_error = "null handle"; return -1; }
    TFCUDA_GUARD_CALL(static_cast<KokoroCudaEngine*>(handle), g_last_error, -1)
    return static_cast<KokoroCudaEngine*>(handle)->synthesize(
        input_ids, T_ph, ref_s, speed, seed,
        ext_noise, ext_noise_len, ext_rand_ini,
        out_audio, max_audio, out_pred_dur, out_ms_front, out_ms_gen);
}

int tf_kk_synthesize_sdk_cuda(
    void* handle, const int* ids, int count, const float* style, float speed,
    KokoroCudaEngine::Draw draw, float* audio, int capacity, int* durations,
    double* front_ms, double* generator_ms)
{
    if (!handle || !draw) { g_last_error = "Missing engine or draw callback"; return -1; }
    auto* engine = static_cast<KokoroCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(engine, g_last_error, -1)
    return engine->synthesize(ids, count, style, speed, 0, nullptr, 0, nullptr,
                              audio, capacity, durations, front_ms, generator_ms, draw);
}

} // extern "C"
