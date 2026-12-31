// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Parakeet (TDT 0.6B v3 & Ultra) C-ABI Engine (C++17)
// Zero PyTorch / NeMo / MLX / ONNX / nvcc-CLI dependencies!
// Links ONLY against libcuda.so.1, libcudart.so, libnvrtc.so, libcublasLt.so.
//
// Features:
//   - Consumes the EXACT SAME `.tfw` + `.tfw.json` weight file as tinyfused-metal!
//   - Supports BOTH `nvidia/parakeet-tdt-0.6b-v3` AND `moondream/parakeet-ultra` / `selcukkubur/parakeet-ultra-mlx`!
//   - Precomputed head-major P_cache[24][8, 1023, 128] (0.00 ms linear_pos for clips <= 41s!)
//   - O(T)-memory Tensor Core (`mma.sync.m16n8k16`) RelPos FlashAttention-2 (ZERO T*T DRAM -> 305s+ unchunked!)
//   - Pinned per-shape cuBLASLt FP16/FP32-accum Tensor Core GEMMs
//   - Zero-Sync CUDA-Graph-Captured GPU TDT Decoder (32 steps/graph launch!) supporting:
//       * quant_mode = 0 : FP16 (128-bit uint4 loads)
//       * quant_mode = 1 : Q8_g32 (zero-I2F __half2 PRMT+HSUB2)
//       * quant_mode = 2 : BF12 2-plane (1.5 B/w) + CSR exact-FP32 escape list

#include "tf_cuda_core.h"
#include "tf_cuda_lean_gemm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kLayers     = 24;
constexpr int kD          = 1024;
constexpr int kH          = 8;
constexpr int kDh         = 128;
constexpr int kPrePosMaxT = 512;
constexpr int kPrePosLen  = 2 * kPrePosMaxT - 1; // 1023
constexpr int kTdtGraphSteps = 32;
constexpr int kMaxClips   = 32;     // PK_MAX_CLIPS of the kernels
constexpr int kClipSteps  = 4096;   // the most outputs of a clip in a batch
constexpr int kAloneFrames = 32768;  // 5 min 27 s of features, the longest clip that is computed alone
constexpr int kAloneSteps  = 10 * kAloneFrames / 8;  // its outputs: Transformers ends after ten for each frame of the encoder
constexpr int kClipGraphSteps = 8;
constexpr int kBands = 128, kBins = 257, kWindow = 400, kFft = 512;
constexpr int kFeatureParts = 8;    // in which the features go to the caller

struct PkMelParams {
    int n_samples, n_frames, win_len, hop_len, n_mels;
    float preemph;
    int mel_mode;
};

struct PkSubConvParams {
    int T_in, F_in, T_out, F_out, C;
};

struct TdtState {
    int t, T, last_token, new_symbols, max_symbols, need_lstm, n_emitted, max_out, done, quant_mode, full_alignment;
};

struct BF12Ptrs {
    const uint8_t* p0;
    const uint8_t* p1;
    const uint8_t* ebase;
    const int32_t* esc_ptr;
    const int32_t* esc_col;
    const float*   esc_val;
};

static BF12Ptrs make_bf12_ptrs(const tfcuda::BF12Matrix& m) {
    return BF12Ptrs{m.d_p0, m.d_p1, m.d_ebase, m.d_esc_ptr, m.d_esc_col, m.d_esc_val};
}

// A clip of a batch, and the state of a batch in the decoder: PkClip and PkClips of the kernels.
struct PkClip {
    int from, frames, t1, t2, t3, r2, r3;
};

struct PkClips {
    int count, fresh, step, capacity;
    int row[kMaxClips], renew[kMaxClips], at[kMaxClips], end[kMaxClips], token[kMaxClips], side[kMaxClips], length[kMaxClips];
};

// Clips that go through the encoder together.
struct ClipGroup {
    int first = 0, count = 0;     // the clips
    int rows2 = 0, rows = 0;      // their frames after the second and the third halving
    int most2 = 0, most3 = 0;     // and those of the longest one
    int base = 0;                 // the first row of the encoder's output
};

struct LayerPtrs {
    void *norm_ff1_w, *norm_ff1_b;
    void *ff1_w1, *ff1_w2;
    void *norm_att_w, *norm_att_b;
    void *attn_qkv, *attn_pos, *attn_out, *attn_u, *attn_v;
    void *norm_conv_w, *norm_conv_b;
    void *conv_pw1, *conv_dw_w, *conv_dw_b, *conv_pw2;
    void *norm_ff2_w, *norm_ff2_b;
    void *ff2_w1, *ff2_w2;
    void *norm_out_w, *norm_out_b;
};

struct ParakeetCudaEngine {
    tfcuda::Context ctx;
    tfcuda::MappedWeights weights;
    std::string cubin_path;
    int mel_mode = 0;       // 0 = NeMo/HF exact, 1 = parakeet-mlx exact
    int max_symbols = 10;
    bool bf12_built = false;

    // Static weight pointers
    void *mel_fb, *hann_win;
    void *pre_c0_w, *pre_c0_b, *pre_c2_w, *pre_c2_b, *pre_c3_w, *pre_c3_b;
    void *pre_c5_w, *pre_c5_b, *pre_c6_w, *pre_c6_b, *pre_out_w, *pre_out_b;
    LayerPtrs layers[kLayers]{};
    void *dec_embed;
    void *lstm_w_f16[2], *lstm_w_q8[2], *lstm_s8[2], *lstm_b[2];
    void *joint_enc_w, *joint_enc_b;
    void *joint_pred_f16, *joint_pred_q8, *joint_pred_s8, *joint_pred_b;
    void *joint_out_f16, *joint_out_q8, *joint_out_s8, *joint_out_b;

    // BF12 2-plane + CSR escape list decoder matrices
    tfcuda::BF12Matrix bf12_lstm[2];
    tfcuda::BF12Matrix bf12_jpred;
    tfcuda::BF12Matrix bf12_jout;

    // NVRTC kernels
    CUmodule mod = nullptr;
    CUfunction fn_mel_stft = nullptr;
    CUfunction fn_mel_norm = nullptr;
    CUfunction fn_sub_c0 = nullptr;
    CUfunction fn_sub_dw = nullptr;
    CUfunction fn_add_bias_relu = nullptr;
    CUfunction fn_sub_tr = nullptr;
    CUfunction fn_add_bias_f32 = nullptr;
    CUfunction fn_ln_f16 = nullptr;
    CUfunction fn_ln_inp_fused = nullptr;
    CUfunction fn_silu_inp = nullptr;
    CUfunction fn_glu_f16 = nullptr;
    CUfunction fn_dwconv = nullptr;
    CUfunction fn_rel_pos = nullptr;
    CUfunction fn_pos_heads = nullptr;
    CUfunction fn_relpos_flash = nullptr;
    CUfunction fn_tdt_lstm = nullptr;
    CUfunction fn_tdt_pred = nullptr;
    bool use_fp8_enc = false;
    CUfunction fn_tdt_joint = nullptr;
    CUfunction fn_tdt_sel = nullptr;

    // The kernels for several clips together, those of the decoder for one place, for two, for four, and for sixteen on the tensor cores
    CUfunction fn_clips_sub0 = nullptr, fn_clips_sub1 = nullptr, fn_clips_sub2 = nullptr, fn_clips_attn = nullptr, fn_clips_conv = nullptr;
    CUfunction fn_clips_lstm[4] = {}, fn_clips_pred[4] = {}, fn_clips_joint[4] = {}, fn_clips_pack = nullptr;
    void *lstm_w_tiles[2] = {}, *joint_pred_tiles = nullptr, *joint_out_tiles = nullptr;  // the weights for the tensor cores
    CUfunction fn_clips_mel = nullptr, fn_clips_norm = nullptr;

    tfcuda::LeanGemm lean;  // the encoder's products on Turing
    bool lean_ready = false;
    CUfunction fn_halves = nullptr;

    // Precomputed P_cache: [24][8, kPrePosLen, 128] FP16 (~49 MB VRAM -> 0.00 ms pos GEMM for <= 41s!)
    void* d_pos_cache_h = nullptr;
    float* d_pos_bias = nullptr;  // [24, 8, kPrePosLen + 1] of pk_pos_bias
    CUfunction fn_pos_bias = nullptr;

    // Dynamic GPU workspaces
    int cap_samples = 0, cap_t_mel = 0, cap_t_enc = 0;
    float* d_audio = nullptr;
    float* d_mel_raw = nullptr;
    float* d_mel_norm = nullptr;
    void*  d_sub_a = nullptr;
    void*  d_sub_b = nullptr;
    float* d_res = nullptr;
    void*  d_xnorm = nullptr;
    void*  d_ff = nullptr;
    void*  d_pos_emb = nullptr;
    void*  d_pos_p = nullptr;
    void*  d_attn_out = nullptr;
    void*  d_conv_dw = nullptr;
    float* d_enc_proj = nullptr;

    // Fixed TDT decoder GPU buffers
    int max_out_tokens = kAloneSteps;
    TdtState* d_state = nullptr;
    float *d_h0 = nullptr, *d_c0 = nullptr, *d_h1 = nullptr, *d_c1 = nullptr;
    float *d_h0c = nullptr, *d_c0c = nullptr, *d_h1c = nullptr, *d_c1c = nullptr;
    float *d_pred_proj = nullptr, *d_logits = nullptr;
    int   *d_out_tok = nullptr, *d_out_frm = nullptr, *d_out_dur = nullptr;
    float *d_out_conf = nullptr;

    // Pinned host staging
    TdtState* h_state_pin = nullptr;

    std::unordered_map<uint64_t, int> enc_seen;

    // Buffers for several clips together
    int cap_clips_rows2 = 0, cap_clips_rows = 0;
    PkClip *d_clip_table = nullptr, *h_clip_table = nullptr;
    void *d_clips_a = nullptr, *d_clips_b = nullptr;       // [rows2, 32, 256] FP16
    float* d_clips_enc = nullptr;                          // [rows of all clips, 640]
    PkClips *d_clips = nullptr, *h_clips = nullptr;        // on the host: what goes up, then what came back
    float *d_clips_h[2] = {}, *d_clips_c[2] = {}, *d_clips_pred = nullptr;
    unsigned long long* d_clips_best = nullptr;
    unsigned* d_clips_arrivals = nullptr;
    int *d_clips_out = nullptr, *h_clips_out = nullptr;    // [2, kClipSteps, kMaxClips]: tokens, durations
    cudaEvent_t ev_caller = nullptr;

    // The spectrogram for several clips
    float* d_bank = nullptr;                               // window, twiddle factors, first bin of each band, weights of the bands
    int bank_width = 0;
    size_t cap_waves = 0, cap_features = 0;
    float *h_waves = nullptr, *d_waves = nullptr, *h_features = nullptr, *d_features = nullptr;
    int *h_samples = nullptr, *d_samples = nullptr;        // on the host with a place for the kernels' answer behind them
    cudaEvent_t ev_part[kFeatureParts] = {};

    void free_workspaces() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto ch = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        lean.release();
        cf(d_clip_table); cf(d_clips_a); cf(d_clips_b); cf(d_clips_enc); cf(d_clips); cf(d_clips_pred);
        for (int i = 0; i < 2; ++i) { cf(d_clips_h[i]); cf(d_clips_c[i]); }
        cf(lstm_w_tiles[0]); cf(lstm_w_tiles[1]); cf(joint_pred_tiles); cf(joint_out_tiles);
        cf(d_clips_best); cf(d_clips_arrivals); cf(d_clips_out);
        ch(h_clip_table); ch(h_clips); ch(h_clips_out);
        cf(d_bank); cf(d_waves); cf(d_features); cf(d_samples);
        ch(h_waves); ch(h_features); ch(h_samples);
        for (cudaEvent_t& e : ev_part) if (e) { cudaEventDestroy(e); e = nullptr; }
        if (ev_caller) { cudaEventDestroy(ev_caller); ev_caller = nullptr; }
        cf(d_pos_cache_h); cf(d_pos_bias);
        cf(d_audio); cf(d_mel_raw); cf(d_mel_norm);
        cf(d_sub_a); cf(d_sub_b);
        cf(d_res); cf(d_xnorm); cf(d_ff);
        cf(d_pos_emb); cf(d_pos_p);
        cf(d_attn_out); cf(d_conv_dw); cf(d_enc_proj);
        cf(d_state);
        cf(d_h0); cf(d_c0); cf(d_h1); cf(d_c1);
        cf(d_h0c); cf(d_c0c); cf(d_h1c); cf(d_c1c);
        cf(d_pred_proj); cf(d_logits);
        cf(d_out_tok); cf(d_out_frm); cf(d_out_dur); cf(d_out_conf);
        if (h_state_pin) { cudaFreeHost(h_state_pin); h_state_pin = nullptr; }
    }

    void free_bf12() {
        tfcuda::free_bf12_matrix(bf12_lstm[0]);
        tfcuda::free_bf12_matrix(bf12_lstm[1]);
        tfcuda::free_bf12_matrix(bf12_jpred);
        tfcuda::free_bf12_matrix(bf12_jout);
        bf12_built = false;
    }

    bool build_all_bf12() {
        auto b1 = [&](const std::string& name, int N, int K, tfcuda::BF12Matrix& dst) -> bool {
            const uint16_t* hp = static_cast<const uint16_t*>(weights.host(name));
            if (!hp) return false;
            return tfcuda::build_bf12_from_fp16(ctx, hp, N, K, dst);
        };
        if (!b1("dec.lstm0.wxh_f16", 2560, 1280, bf12_lstm[0])) return false;
        if (!b1("dec.lstm1.wxh_f16", 2560, 1280, bf12_lstm[1])) return false;
        if (!b1("joint.pred.w_f16",  640,  640,  bf12_jpred)) return false;
        if (!b1("joint.out.w_f16",   8198, 640,  bf12_jout)) return false;
        bf12_built = true;
        return true;
    }

    bool precompute_pos_cache() {
        size_t layer_bytes = (size_t)kPrePosLen * kD * 2;
        const size_t bias_values = (size_t)kH * (kPrePosLen + 1);
        if (cudaMalloc(&d_pos_cache_h, (size_t)kLayers * layer_bytes) != cudaSuccess ||
            cudaMalloc(&d_pos_bias, kLayers * bias_values * 4) != cudaSuccess ||
            cudaMemsetAsync(d_pos_bias, 0, kLayers * bias_values * 4, ctx.stream) != cudaSuccess) return false;
        void *tmp_pe = nullptr, *tmp_p = nullptr;
        if (cudaMalloc(&tmp_pe, layer_bytes) != cudaSuccess ||
            cudaMalloc(&tmp_p,  layer_bytes) != cudaSuccess) {
            if (tmp_pe) cudaFree(tmp_pe);
            if (tmp_p) cudaFree(tmp_p);
            return false;
        }
        int t_max = kPrePosMaxT, d1024 = kD;
        void* arp[] = {&tmp_pe, &t_max, &d1024};
        bool ok = tfcuda::launch_kernel(ctx, fn_rel_pos, 512 / 64, (unsigned)((kPrePosLen + 1) / 2), 1, 64, 2, 1, 0, arp);

        int lpos = kPrePosLen;
        for (int i = 0; ok && i < kLayers; ++i) {
            ok = tfcuda::lt_gemm(ctx, kPrePosLen, kD, kD, false, true,
                                 CUDA_R_16F, tmp_pe, kD,
                                 CUDA_R_16F, layers[i].attn_pos, kD,
                                 CUDA_R_16F, tmp_p, kD);
            if (!ok) break;
            void* dst_h = static_cast<uint8_t*>(d_pos_cache_h) + (size_t)i * layer_bytes;
            void* aph[] = {&tmp_p, &dst_h, &lpos};
            float* dst_bias = d_pos_bias + i * bias_values;
            void* apb[] = {&dst_h, &layers[i].attn_u, &layers[i].attn_v, &dst_bias, &lpos};
            ok = tfcuda::launch_kernel(ctx, fn_pos_heads, 1, (unsigned)((kPrePosLen + 3) / 4), kH, 32, 4, 1, 0, aph) &&
                 tfcuda::launch_kernel(ctx, fn_pos_bias, (unsigned)((kPrePosLen + 3) / 4), kH, 1, 128, 1, 1, 0, apb);
        }
        cudaStreamSynchronize(ctx.stream);
        cudaFree(tmp_pe);
        cudaFree(tmp_p);
        if (ok) tfcuda::flush_autotune_cache(ctx);
        use_fp8_enc = ok && tfcuda::precision_opt_in(ctx, "TF_PARAKEET_FP8", 89);
        return ok;
    }

    // A graph capture can neither pack weights nor grow scratch.
    void prepare_fp8(int t3) {
        if (!use_fp8_enc) return;
        for (const LayerPtrs& L : layers) {
            for (const void* w : {L.ff1_w1, L.ff2_w1}) tfcuda::prepare_fp8(ctx, t3, 4096, kD, w);
            for (const void* w : {L.ff1_w2, L.ff2_w2}) tfcuda::prepare_fp8(ctx, t3, kD, 4096, w);
            tfcuda::prepare_fp8(ctx, t3, 3072, kD, L.attn_qkv);
            tfcuda::prepare_fp8(ctx, t3, 2048, kD, L.conv_pw1);
            for (const void* w : {L.attn_out, L.conv_pw2}) tfcuda::prepare_fp8(ctx, t3, kD, kD, w);
        }
    }

    // The encoder's products in the kernels of tf_cuda_lean_gemm.h, on the cards that these are for: where the power limit sets the
    // speed. Their copy of the second matrix of a feed-forward layer holds half of its values, which is what the residual sum adds.
    bool prepare_lean() {
        const auto pack = [&](const void* w, int N, int K) { return lean.prepare_cut(ctx, w, N, K); };
        if (!pack(layers[0].attn_out, kD, kD)) return false;
        void* keep = nullptr;
        int n = 4096 * kD;
        const size_t bytes = (size_t)n * 2;
        if (cudaMalloc(&keep, bytes) != cudaSuccess) return lean.release(), false;
        const auto pack_half = [&](void* w) {
            void* a[] = {&keep, &w, &n};
            if (cudaMemcpyAsync(keep, w, bytes, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess ||
                !tfcuda::launch_kernel(ctx, fn_halves, 1024, 1, 1, 256, 1, 1, 0, a)) return false;
            const bool done = pack(w, kD, 4096);
            return cudaMemcpyAsync(w, keep, bytes, cudaMemcpyDeviceToDevice, ctx.stream) == cudaSuccess && done;
        };
        bool ok = true;
        for (const LayerPtrs& L : layers)
            ok = ok && pack(L.ff1_w1, 4096, kD) && pack_half(L.ff1_w2) && pack(L.attn_qkv, 3072, kD) && pack(L.attn_out, kD, kD) &&
                 pack(L.conv_pw1, 2048, kD) && pack(L.conv_pw2, kD, kD) && pack(L.ff2_w1, 4096, kD) && pack_half(L.ff2_w2);
        ok = tfcuda::synchronize(ctx) == cudaSuccess && ok;
        cudaFree(keep);
        if (!ok) lean.release();
        return ok;
    }

    bool pk_conformer_gemm(int t3, int N, int K, const void* dA_f16, const void* dW_f16, cudaDataType_t dtC, void* dC,
                           float alpha = 1.0f, float beta = 0.0f) {
        if (lean_ready) return lean.run_cut(ctx, dtC == CUDA_R_16F ? tfcuda::LeanGemm::TO_F16 : tfcuda::LeanGemm::ADD_F32, t3, nullptr, {dA_f16}, dW_f16, {dC});
        if (use_fp8_enc) return tfcuda::lt_gemm_nt_fp8(ctx, t3, N, K, dA_f16, dW_f16, dtC, dC, alpha, beta);
        return tfcuda::lt_gemm(ctx, t3, N, K, false, true,
                               CUDA_R_16F, dA_f16, K, CUDA_R_16F, dW_f16, K, dtC, dC, N, alpha, beta);
    }

    // False without room on the card. What could not grow has the capacity 0 then, and the next call makes it again.
    bool ensure_capacity(int n_samples, int t_mel, int t_enc) {
        bool dropped = false;
        auto realloc_buf = [&](auto*& p, size_t bytes) -> bool {
            if (!dropped) { drop_graphs(); dropped = true; }
            if (p) { cudaFree(p); p = nullptr; }
            return cudaMalloc(&p, bytes) == cudaSuccess;
        };
        if (n_samples > cap_samples) {
            const int most = std::max(n_samples, std::max(16000 * 30, cap_samples * 2));
            cap_samples = 0;
            if (!realloc_buf(d_audio, (size_t)most * sizeof(float))) return false;
            cap_samples = most;
        }
        if (t_mel > cap_t_mel) {
            const int most = std::max(t_mel, std::max(3010, cap_t_mel * 2));
            cap_t_mel = 0;
            int t1 = (most - 1) / 2 + 1;
            if (!realloc_buf(d_mel_raw,  (size_t)most * 128 * sizeof(float))) return false;
            if (!realloc_buf(d_mel_norm, (size_t)most * 128 * sizeof(float))) return false;
            if (!realloc_buf(d_sub_a,    (size_t)t1 * 64 * 256 * 2)) return false;
            if (!realloc_buf(d_sub_b,    (size_t)t1 * 32 * 256 * 2)) return false;
            cap_t_mel = most;
        }
        if (t_enc > cap_t_enc) {
            const int most = (std::max(t_enc, std::max(400, cap_t_enc * 2)) + 63) & ~63;  // whole tiles of tf_cuda_lean_gemm.h
            cap_t_enc = 0;
            size_t T = (size_t)most;
            size_t Lpos = 2 * T - 1;
            if (!realloc_buf(d_res,      T * kD * 4)) return false;
            if (!realloc_buf(d_xnorm,    T * kD * 2)) return false;
            if (!realloc_buf(d_ff,       T * 4096 * 2)) return false;
            if (!realloc_buf(d_pos_emb,  Lpos * kD * 2)) return false;
            if (!realloc_buf(d_pos_p,    Lpos * kD * 2)) return false;
            if (!realloc_buf(d_attn_out, T * kD * 2)) return false;
            if (!realloc_buf(d_conv_dw,  T * kD * 2)) return false;
            if (!realloc_buf(d_enc_proj, T * 640 * 4)) return false;
            cap_t_enc = most;
        }
        return true;
    }

    // Room for the features of one clip.
    bool ensure_frames(int frames) {
        if (ensure_capacity(0, frames, padded((frames + 7) / 8))) return true;
        cudaGetLastError();  // or the next call of the program finds this error and takes it for its own
        ctx.last_error = "no memory on the card for a clip of this length";
        return false;
    }

    int calc_t_mel(int n_samples, int m_mode) const {
        if (m_mode == 0) return std::max(1, n_samples / 160);
        int n_pad = n_samples + 512;
        return std::max(1, (n_pad - 400 + 160) / 160);
    }

    // One thread for 4 columns of one row.
    bool launch_rows(CUfunction fn, int width, int rows, void** args) {
        const tfcuda::BlockShape b = tfcuda::block_for_rows(rows, {64, 4});
        return tfcuda::launch_kernel(ctx, fn, ((unsigned)width / 4 + b.x - 1) / b.x, ((unsigned)rows + b.y - 1) / b.y, 1,
                                     b.x, b.y, 1, 0, args);
    }

    bool emit_encoder_ops(int n_samples, int t_mel, int t3, int max_layer, int eff_mel_mode) {
        int t1 = (t_mel - 1) / 2 + 1;
        int t2 = (t1 - 1) / 2 + 1;

        // Features supplied by Transformers have already been normalized.
        if (eff_mel_mode >= 0) {
            PkMelParams mp{n_samples, t_mel, 400, 160, 128, 0.97f, eff_mel_mode};
            void* a1[] = {&d_audio, &hann_win, &mel_fb, &d_mel_raw, &mp};
            if (!tfcuda::launch_kernel(ctx, fn_mel_stft, (unsigned)t_mel, 1, 1, 256, 1, 1, 0, a1)) return false;
            void* a2[] = {&d_mel_raw, &d_mel_norm, &mp};
            if (!tfcuda::launch_kernel(ctx, fn_mel_norm, 128, 1, 1, 256, 1, 1, 0, a2)) return false;
        }

        // 2. Subsampling 8x (ReLU)
        {
            PkSubConvParams sp0{t_mel, 128, t1, 64, 256};
            void* a0[] = {&d_mel_norm, &pre_c0_w, &pre_c0_b, &d_sub_a, &sp0};
            if (!tfcuda::launch_kernel(ctx, fn_sub_c0, (unsigned)t1, 16, 8, 32, 4, 1, 0, a0)) return false;

            PkSubConvParams sp1{t1, 64, t2, 32, 256};
            void* a1[] = {&d_sub_a, &pre_c2_w, &pre_c2_b, &d_sub_b, &sp1};
            if (!tfcuda::launch_kernel(ctx, fn_sub_dw, (unsigned)t2, 8, 8, 32, 4, 1, 0, a1)) return false;

            if (!tfcuda::lt_gemm(ctx, t2 * 32, 256, 256, false, true,
                                 CUDA_R_16F, d_sub_b, 256,
                                 CUDA_R_16F, pre_c3_w, 256,
                                 CUDA_R_16F, d_sub_a, 256)) return false;
            int m3 = t2 * 32, c256 = 256;
            void* ab3[] = {&d_sub_a, &pre_c3_b, &m3, &c256};
            if (!launch_rows(fn_add_bias_relu, 256, m3, ab3)) return false;

            PkSubConvParams sp2{t2, 32, t3, 16, 256};
            void* a2[] = {&d_sub_a, &pre_c5_w, &pre_c5_b, &d_sub_b, &sp2};
            if (!tfcuda::launch_kernel(ctx, fn_sub_dw, (unsigned)t3, 4, 8, 32, 4, 1, 0, a2)) return false;

            if (!tfcuda::lt_gemm(ctx, t3 * 16, 256, 256, false, true,
                                 CUDA_R_16F, d_sub_b, 256,
                                 CUDA_R_16F, pre_c6_w, 256,
                                 CUDA_R_16F, d_sub_a, 256)) return false;
            int m6 = t3 * 16;
            void* ab6[] = {&d_sub_a, &pre_c6_b, &m6, &c256};
            if (!launch_rows(fn_add_bias_relu, 256, m6, ab6)) return false;

            void* atr[] = {&d_sub_a, &d_ff, &sp2};
            if (!tfcuda::launch_kernel(ctx, fn_sub_tr, (unsigned)t3, 4, 8, 32, 4, 1, 0, atr)) return false;

            if (!tfcuda::lt_gemm(ctx, t3, kD, 4096, false, true,
                                 CUDA_R_16F, d_ff, 4096,
                                 CUDA_R_16F, pre_out_w, 4096,
                                 CUDA_R_32F, d_res, kD)) return false;
            int d1024 = kD;
            void* abo[] = {&d_res, &pre_out_b, &t3, &d1024};
            if (!tfcuda::launch_kernel(ctx, fn_add_bias_f32, 4, (unsigned)((t3 + 3) / 4), 1, 64, 4, 1, 0, abo)) return false;
        }

        return emit_layers(t3, max_layer, nullptr);
    }

    // Adds half of silu(x W1^T) W2^T to the residual sum, with x the normalised rows.
    bool feed_forward(int rows, int t3, const void* w1, const void* w2) {
        using Lean = tfcuda::LeanGemm;
        if (lean_ready)
            return lean.run_cut(ctx, Lean::TO_F16_SILU, rows, nullptr, {d_xnorm}, w1, {d_ff, true}) &&
                   lean.run_cut(ctx, Lean::ADD_F32, rows, nullptr, {d_ff, true}, w2, {d_res});
        int n4 = t3 * 4096 / 4;
        void* a[] = {&d_ff, &n4};
        return pk_conformer_gemm(rows, 4096, kD, d_xnorm, w1, CUDA_R_16F, d_ff) &&
               tfcuda::launch_kernel(ctx, fn_silu_inp, (unsigned)((n4 + 255) / 256), 1, 1, 256, 1, 1, 0, a) &&
               pk_conformer_gemm(rows, kD, 4096, d_ff, w2, CUDA_R_32F, d_res, 0.5f, 1.0f);
    }

    // The layers and the encoder's part of the joint network for t3 frames, of one clip or of the clips of `group`.
    bool emit_layers(int t3, int max_layer, const ClipGroup* group) {
        int n_run = std::min(max_layer, kLayers);
        if (n_run <= 0) return true;

        const int rows = group ? padded(t3) : t3;  // few different shapes for the products
        const PkClip* table = group ? d_clip_table + group->first : nullptr;
        bool use_pos_cache = group || (t3 <= kPrePosMaxT);
        int Lpos = 2 * t3 - 1;
        int d1024 = kD;
        if (!use_pos_cache) {
            void* arp[] = {&d_pos_emb, &t3, &d1024};
            if (!tfcuda::launch_kernel(ctx, fn_rel_pos, 512 / 64, (unsigned)((Lpos + 1) / 2), 1, 64, 2, 1, 0, arp)) return false;
        }

        float eps = 1e-5f;
        float attn_scale = 1.0f / sqrtf(128.0f);
        size_t pos_layer_bytes = (size_t)kPrePosLen * kD * 2;

        // Layer 0 initial norm_ff1
        {
            void* a[] = {&d_res, &layers[0].norm_ff1_w, &layers[0].norm_ff1_b, &d_xnorm, &t3, &eps};
            if (!tfcuda::launch_kernel(ctx, fn_ln_f16, (unsigned)t3, 1, 1, 128, 1, 1, 0, a)) return false;
        }

        for (int i = 0; i < n_run; ++i) {
            auto& L = layers[i];

            // --- FFN 1 ---
            if (!feed_forward(rows, t3, L.ff1_w1, L.ff1_w2)) return false;

            // --- Self-Attention (O(T) Tensor Core RelPos FlashAttention-2!) ---
            {
                void* a[] = {&d_res, &L.norm_att_w, &L.norm_att_b, &d_xnorm, &t3, &eps};
                if (!tfcuda::launch_kernel(ctx, fn_ln_f16, (unsigned)t3, 1, 1, 128, 1, 1, 0, a)) return false;
            }
            if (!pk_conformer_gemm(rows, 3072, kD, d_xnorm, L.attn_qkv, CUDA_R_16F, d_ff)) return false;

            void* p_ptr = nullptr;
            int p_stride = 1024;
            int p_row_base = 0;
            int p_total_rows = Lpos;
            if (use_pos_cache) {
                p_ptr = static_cast<uint8_t*>(d_pos_cache_h) + (size_t)i * pos_layer_bytes;
                p_stride = 128;
                p_row_base = kPrePosMaxT - t3;
                p_total_rows = kPrePosLen;
            } else {
                if (!tfcuda::lt_gemm(ctx, Lpos, kD, kD, false, true,
                                     CUDA_R_16F, d_pos_emb, kD, CUDA_R_16F, L.attn_pos, kD, CUDA_R_16F, d_pos_p, kD)) return false;
                p_ptr = d_pos_p;
            }
            if (group) {
                float* bias = d_pos_bias + (size_t)i * kH * (kPrePosLen + 1);
                void* a[] = {&table, &d_ff, &p_ptr, &L.attn_u, &L.attn_v, &bias, &d_attn_out, &p_total_rows, &attn_scale};
                if (!tfcuda::launch_kernel(ctx, fn_clips_attn, (unsigned)((group->most3 + 63) / 64), kH, (unsigned)group->count, 128, 1, 1, 0, a)) return false;
            } else {
                void* a[] = {&d_ff, &p_ptr, &L.attn_u, &L.attn_v, &d_attn_out, &t3, &p_stride, &p_row_base, &p_total_rows, &attn_scale};
                if (!tfcuda::launch_kernel(ctx, fn_relpos_flash, (unsigned)((t3 + 63) / 64), kH, 1, 128, 1, 1, 0, a)) return false;
            }
            if (!pk_conformer_gemm(rows, kD, kD, d_attn_out, L.attn_out, CUDA_R_32F, d_res, 1.0f, 1.0f)) return false;

            // --- Conv Module ---
            {
                void* a[] = {&d_res, &L.norm_conv_w, &L.norm_conv_b, &d_xnorm, &t3, &eps};
                if (!tfcuda::launch_kernel(ctx, fn_ln_f16, (unsigned)t3, 1, 1, 128, 1, 1, 0, a)) return false;
            }
            if (!pk_conformer_gemm(rows, 2048, kD, d_xnorm, L.conv_pw1, CUDA_R_16F, d_ff)) return false;
            if (group) {
                void* a[] = {&table, &d_ff, &L.conv_dw_w, &L.conv_dw_b, &d_conv_dw};
                if (!tfcuda::launch_kernel(ctx, fn_clips_conv, (unsigned)((group->most3 + 15) / 16), 16, (unsigned)group->count, 128, 1, 1, 0, a)) return false;
            } else {
                void* a[] = {&d_ff, &d_attn_out, &t3, &d1024};
                if (!tfcuda::launch_kernel(ctx, fn_glu_f16, 4, (unsigned)((t3 + 1) / 2), 1, 64, 2, 1, 0, a)) return false;
                void* a2[] = {&d_attn_out, &L.conv_dw_w, &L.conv_dw_b, &d_conv_dw, &t3, &d1024};
                if (!tfcuda::launch_kernel(ctx, fn_dwconv, 16, (unsigned)((t3 + 1) / 2), 1, 64, 2, 1, 0, a2)) return false;
            }
            if (!pk_conformer_gemm(rows, kD, kD, d_conv_dw, L.conv_pw2, CUDA_R_32F, d_res, 1.0f, 1.0f)) return false;

            // --- FFN 2 + Fused norm_out & next layer's norm_ff1 (or final cast to f16!) ---
            {
                void* a[] = {&d_res, &L.norm_ff2_w, &L.norm_ff2_b, &d_xnorm, &t3, &eps};
                if (!tfcuda::launch_kernel(ctx, fn_ln_f16, (unsigned)t3, 1, 1, 128, 1, 1, 0, a)) return false;
            }
            if (!feed_forward(rows, t3, L.ff2_w1, L.ff2_w2)) return false;

            void* wn = (i + 1 < n_run) ? layers[i + 1].norm_ff1_w : nullptr;
            void* bn = (i + 1 < n_run) ? layers[i + 1].norm_ff1_b : nullptr;
            void* yn = (i + 1 < n_run || n_run == kLayers) ? d_xnorm : nullptr;
            {
                void* a[] = {&d_res, &L.norm_out_w, &L.norm_out_b, &wn, &bn, &yn, &t3, &eps};
                if (!tfcuda::launch_kernel(ctx, fn_ln_inp_fused, (unsigned)t3, 1, 1, 128, 1, 1, 0, a)) return false;
            }
        }

        // Joint encoder projection: d_xnorm[t3, 1024] @ joint.enc.w[640, 1024]^T + bias -> d_enc_proj[t3, 640]
        if (n_run == kLayers) {
            float* proj = group ? d_clips_enc + (size_t)group->base * 640 : d_enc_proj;
            if (!tfcuda::lt_gemm(ctx, t3, 640, kD, false, true,
                                 CUDA_R_16F, d_xnorm, kD, CUDA_R_16F, joint_enc_w, kD, CUDA_R_32F, proj, 640)) return false;
            int d640 = 640;
            void* ab[] = {&proj, &joint_enc_b, &t3, &d640};
            if (!tfcuda::launch_kernel(ctx, fn_add_bias_f32, (640 / 4 + 63) / 64, (unsigned)((t3 + 3) / 4), 1, 64, 4, 1, 0, ab)) return false;
        }
        return true;
    }

    bool run_encoder(
        const float* audio, int n_samples,
        int& out_t_mel, int& out_t_enc,
        int max_layer, int mel_mode_override,
        bool use_graph, double* ms_enc = nullptr)
    {
        auto t0 = std::chrono::steady_clock::now();
        int eff_mel = (mel_mode_override >= 0) ? mel_mode_override : mel_mode;
        int t_mel = calc_t_mel(n_samples, eff_mel);
        int t1 = (t_mel - 1) / 2 + 1;
        int t2 = (t1 - 1) / 2 + 1;
        int t3 = (t2 - 1) / 2 + 1;
        out_t_mel = t_mel;
        out_t_enc = t3;

        int t3_pad = (t3 + 15) & ~15;
        if (!ensure_capacity(n_samples, t_mel, t3_pad)) return false;
        prepare_fp8(t3);
        cudaMemcpyAsync(d_audio, audio, (size_t)n_samples * sizeof(float), cudaMemcpyHostToDevice, ctx.stream);

        bool allow_graph = use_graph && (max_layer == kLayers) && (t3 <= 2048);
        uint64_t gkey = 0x504BE00000000000ULL ^ ((uint64_t)n_samples << 20) ^ ((uint64_t)t3 << 4) ^ (uint64_t)eff_mel;

        bool ok = true;
        if (allow_graph && tfcuda::graph_has(ctx, gkey)) {
            ok = tfcuda::graph_launch(ctx, gkey);
        } else if (allow_graph && enc_seen[gkey] >= 1) {
            tfcuda::graph_evict_if_over(ctx, 128);
            tfcuda::GraphCaptureGuard cap(ctx);  // aborts the capture on any failure below
            if (cap.begin()) {
                ok = emit_encoder_ops(n_samples, t_mel, t3, max_layer, eff_mel);
                if (ok) ok = cap.end(gkey);
                if (ok) ok = tfcuda::graph_launch(ctx, gkey);
            } else {
                ok = emit_encoder_ops(n_samples, t_mel, t3, max_layer, eff_mel);
            }
        } else {
            ok = emit_encoder_ops(n_samples, t_mel, t3, max_layer, eff_mel);
            if (allow_graph) enc_seen[gkey] += 1;
        }

        cudaStreamSynchronize(ctx.stream);
        if (ms_enc) *ms_enc = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (ok) tfcuda::flush_autotune_cache(ctx);
        return ok;
    }

    bool emit_tdt_steps(int quant_mode, int n_steps) {
        void* w_l0 = (quant_mode == 0) ? lstm_w_f16[0] : lstm_w_q8[0];
        void* s_l0 = (quant_mode == 1) ? lstm_s8[0] : nullptr;
        void* w_l1 = (quant_mode == 0) ? lstm_w_f16[1] : lstm_w_q8[1];
        void* s_l1 = (quant_mode == 1) ? lstm_s8[1] : nullptr;
        void* w_jp = (quant_mode == 0) ? joint_pred_f16 : joint_pred_q8;
        void* s_jp = (quant_mode == 1) ? joint_pred_s8 : nullptr;
        void* w_jo = (quant_mode == 0) ? joint_out_f16 : joint_out_q8;
        void* s_jo = (quant_mode == 1) ? joint_out_s8 : nullptr;
        BF12Ptrs bf_l0 = make_bf12_ptrs(bf12_lstm[0]);
        BF12Ptrs bf_l1 = make_bf12_ptrs(bf12_lstm[1]);
        BF12Ptrs bf_jp = make_bf12_ptrs(bf12_jpred);
        BF12Ptrs bf_jo = make_bf12_ptrs(bf12_jout);
        int l0 = 0, l1 = 1;

        for (int s = 0; s < n_steps; ++s) {
            {
                void* a[] = {&d_state, &dec_embed, &d_h0c, &d_h0, &d_c0, &w_l0, &s_l0, &bf_l0, &lstm_b[0], &d_h0c, &d_c0c, &l0};
                if (!tfcuda::launch_kernel(ctx, fn_tdt_lstm, 160, 1, 1, 128, 1, 1, 0, a)) return false;
            }
            {
                void* a[] = {&d_state, &dec_embed, &d_h0c, &d_h1, &d_c1, &w_l1, &s_l1, &bf_l1, &lstm_b[1], &d_h1c, &d_c1c, &l1};
                if (!tfcuda::launch_kernel(ctx, fn_tdt_lstm, 160, 1, 1, 128, 1, 1, 0, a)) return false;
            }
            {
                void* a[] = {&d_state, &d_h1c, &w_jp, &s_jp, &bf_jp, &joint_pred_b, &d_pred_proj};
                if (!tfcuda::launch_kernel(ctx, fn_tdt_pred, 160, 1, 1, 128, 1, 1, 0, a)) return false;
            }
            {
                void* a[] = {&d_state, &d_enc_proj, &d_pred_proj, &w_jo, &s_jo, &bf_jo, &joint_out_b, &d_logits};
                if (!tfcuda::launch_kernel(ctx, fn_tdt_joint, (8198 + 15) / 16, 1, 1, 256, 1, 1, 0, a)) return false;
            }
            {
                void* a[] = {&d_state, &d_logits, &d_h0, &d_c0, &d_h1, &d_c1, &d_h0c, &d_c0c, &d_h1c, &d_c1c,
                             &d_out_tok, &d_out_frm, &d_out_dur, &d_out_conf};
                if (!tfcuda::launch_kernel(ctx, fn_tdt_sel, 1, 1, 1, 1024, 1, 1, 0, a)) return false;
            }
        }
        return true;
    }

    static int padded(int rows) { return (rows + 15) & ~15; }

    // Everything between the first two convolutions and the decoder for one group of clips.
    bool emit_clips_encoder(const ClipGroup& g) {
        const PkClip* table = d_clip_table + g.first;
        int rows = padded(g.rows), rows2 = 2 * rows, bias_rows = g.rows, d1024 = kD;
        if (!tfcuda::lt_gemm(ctx, rows2 * 32, 256, 256, false, true, CUDA_R_16F, d_clips_b, 256, CUDA_R_16F, pre_c3_w, 256,
                             CUDA_R_16F, d_clips_a, 256)) return false;
        void* a1[] = {&table, &d_clips_a, &pre_c3_b, &pre_c5_w, &pre_c5_b, &d_clips_b};
        if (!tfcuda::launch_kernel(ctx, fn_clips_sub1, (unsigned)((g.most3 + 3) / 4), 4, (unsigned)g.count, 64, 4, 1, 0, a1)) return false;
        if (!tfcuda::lt_gemm(ctx, rows * 16, 256, 256, false, true, CUDA_R_16F, d_clips_b, 256, CUDA_R_16F, pre_c6_w, 256,
                             CUDA_R_16F, d_clips_a, 256)) return false;
        void* a2[] = {&d_clips_a, &pre_c6_b, &d_ff};
        if (!tfcuda::launch_kernel(ctx, fn_clips_sub2, (unsigned)g.rows, 1, 1, 256, 1, 1, 0, a2)) return false;
        if (!tfcuda::lt_gemm(ctx, rows, kD, 4096, false, true, CUDA_R_16F, d_ff, 4096, CUDA_R_16F, pre_out_w, 4096,
                             CUDA_R_32F, d_res, kD)) return false;
        void* a3[] = {&d_res, &pre_out_b, &bias_rows, &d1024};
        if (!tfcuda::launch_kernel(ctx, fn_add_bias_f32, 4, (unsigned)((g.rows + 3) / 4), 1, 64, 4, 1, 0, a3)) return false;
        return emit_layers(g.rows, kLayers, &g);
    }

    // Steps of the decoder for up to `places` running clips: 1, 2, 4, 8, 16 or 32.
    // Copies of the decoder's FP16 weights in the order in which its kernels on tensor cores read them, 24 MB in all.
    bool pack_decoder() {
        if (!lstm_w_f16[0] || !lstm_w_f16[1] || !joint_pred_f16 || !joint_out_f16) {
            ctx.last_error = "a batch needs the decoder's weights in FP16";
            return false;
        }
        const auto pack = [&](void* w, int rows, int cols, void*& to) {
            const int whole = padded(rows);
            if (to) { cudaFree(to); to = nullptr; }
            if (!checked(cudaMalloc(&to, (size_t)whole * cols * 2))) return false;
            void* a[] = {&w, &rows, &cols, &to};
            return tfcuda::launch_kernel(ctx, fn_clips_pack, (unsigned)(whole / 16), 1, 1, 256, 1, 1, 0, a);
        };
        return pack(lstm_w_f16[0], 2560, 1280, lstm_w_tiles[0]) && pack(lstm_w_f16[1], 2560, 1280, lstm_w_tiles[1]) &&
               pack(joint_pred_f16, 640, 640, joint_pred_tiles) && pack(joint_out_f16, 8198, 640, joint_out_tiles);
    }
    bool emit_clips_steps(int places, int steps) {
        // A few clips in FP32, one block for all. More of them on the tensor cores, 16 to a block. Those kernels are only 40 blocks per 16
        // clips in the LSTM, so a card with many more cores is faster with them from five clips on, and one with fewer from three on.
        const bool tensor = places > (ctx.sm_count > 64 ? 4 : 2);
        const int size = tensor ? 3 : places > 2 ? 2 : places - 1;
        const unsigned groups = tensor ? (unsigned)((places + 15) / 16) : 1, block = tensor ? 256 : 128;
        const unsigned lstm_blocks = tensor ? 40 : 320, pred_blocks = tensor ? 5 : 80, joint_blocks = tensor ? 65 : places > 2 ? 257 : 513;
        const float* none = nullptr;
        for (int s = 0; s < steps; ++s) {
            for (int l = 0; l < 2; ++l) {
                void* a[] = {&d_clips, &dec_embed, l ? (void*)&d_clips_h[0] : (void*)&none, &d_clips_h[l], &d_clips_c[l],
                             tensor ? &lstm_w_tiles[l] : &lstm_w_f16[l], &lstm_b[l]};
                if (!tfcuda::launch_kernel(ctx, fn_clips_lstm[size], groups, lstm_blocks, 1, block, 1, 1, 0, a)) return false;
            }
            void* ap[] = {&d_clips, &d_clips_h[1], tensor ? &joint_pred_tiles : &joint_pred_f16, &joint_pred_b, &d_clips_pred};
            if (!tfcuda::launch_kernel(ctx, fn_clips_pred[size], groups, pred_blocks, 1, block, 1, 1, 0, ap)) return false;
            int* durations = d_clips_out + (size_t)kClipSteps * kMaxClips;
            void* aj[] = {&d_clips, &d_clips_enc, &d_clips_pred, tensor ? &joint_out_tiles : &joint_out_f16, &joint_out_b, &d_clips_best, &d_clips_arrivals, &d_clips_out, &durations};
            if (!tfcuda::launch_kernel(ctx, fn_clips_joint[size], groups, joint_blocks, 1, block, 1, 1, 0, aj)) return false;
        }
        return true;
    }

    // Runs body() directly the first time, and as a recorded graph from the second time on.
    template <class Body>
    bool run_graphed(uint64_t key, Body body) {
        if (tfcuda::graph_has(ctx, key)) return tfcuda::graph_launch(ctx, key);
        if (enc_seen[key]++ == 0) {
            if (enc_seen.size() > 4096) enc_seen.clear();
            return body();
        }
        tfcuda::graph_evict_if_over(ctx, 128);
        tfcuda::GraphCaptureGuard cap(ctx);  // aborts the capture on any failure below
        if (!cap.begin()) return body();
        if (!body()) return false;
        return cap.end(key) ? tfcuda::graph_launch(ctx, key) : body();
    }

    bool ensure_clips_capacity(int rows2, int rows, int all_rows) {
        bool ok = true;
        const auto get = [&](auto*& p, size_t bytes) {
            if (p) { cudaFree(p); p = nullptr; }
            if (ok) ok = checked(cudaMalloc(&p, bytes));
        };
        if (!ev_caller) {
            get(d_clip_table, kMaxClips * sizeof(PkClip));
            get(d_clips, sizeof(PkClips));
            for (int i = 0; i < 2; ++i) {
                get(d_clips_h[i], (size_t)2 * kMaxClips * 640 * 4);
                get(d_clips_c[i], (size_t)kMaxClips * 640 * 4);
            }
            get(d_clips_pred, (size_t)kMaxClips * 640 * 4);
            get(d_clips_best, 2 * kMaxClips * 8);
            get(d_clips_arrivals, 4);
            get(d_clips_out, (size_t)2 * kClipSteps * kMaxClips * 4);
            if (ok) ok = checked(cudaMallocHost(&h_clip_table, kMaxClips * sizeof(PkClip)));
            if (ok) ok = checked(cudaMallocHost(&h_clips, 2 * sizeof(PkClips)));
            if (ok) ok = checked(cudaMallocHost(&h_clips_out, (size_t)2 * kClipSteps * kMaxClips * 4));
            if (ok) ok = checked(cudaMemsetAsync(d_clips_best, 0, 2 * kMaxClips * 8, ctx.stream));
            if (ok) ok = checked(cudaMemsetAsync(d_clips_arrivals, 0, 4, ctx.stream));
            if (ok) ok = pack_decoder();
            if (ok) ok = checked(cudaEventCreateWithFlags(&ev_caller, cudaEventDisableTiming));
        }
        if (ok && rows2 > cap_clips_rows2) {
            cap_clips_rows2 = 0;
            drop_graphs();
            get(d_clips_a, (size_t)rows2 * 32 * 256 * 2);
            get(d_clips_b, (size_t)rows2 * 32 * 256 * 2);
            if (ok) cap_clips_rows2 = rows2;
        }
        if (ok && all_rows > cap_clips_rows) {
            cap_clips_rows = 0;
            drop_graphs();
            get(d_clips_enc, (size_t)all_rows * 640 * 4);
            if (ok) cap_clips_rows = all_rows;
        }
        if (ok && !ensure_capacity(0, 0, rows)) {
            if (ctx.last_error.empty()) ctx.last_error = "out of memory for the encoder";
            ok = false;
        }
        return ok;
    }

    void drop_graphs() {
        tfcuda::graph_clear(ctx);
        enc_seen.clear();
    }

    // Greedy decoding of `clips` clips together. features: [clips, frames, 128] FP32 on this card, which are complete once the work queued
    // on `caller` is. Clip c has lengths[c] frames, and gets counts[c] outputs at tokens + c * capacity and durations + c * capacity.
    bool generate_batch(uintptr_t features, uintptr_t caller, int clips, int frames, const int* lengths, int* tokens, int* durations,
                        int capacity, int* counts) {
        tfcuda::DeviceSpan span;
        if (!tfcuda::make_device_span(features, (size_t)clips * frames * 128 * 4, 16, caller, ctx.device_id, span, ctx.last_error)) return false;

        PkClip table[kMaxClips];
        int all_rows = 0;
        for (int c = 0; c < clips; ++c) {
            PkClip& k = table[c];
            k.from = c * frames;
            k.frames = lengths[c];
            k.t1 = (k.frames + 1) / 2;
            k.t2 = (k.t1 + 1) / 2;
            k.t3 = (k.t2 + 1) / 2;
            all_rows += k.t3;
        }
        // A layer touches 24 KB per row. A cache that is large for the number of cores belongs to slow memory: there the rows of a group fit.
        const int most_rows = ctx.l2_bytes / std::max(ctx.sm_count, 1) >= (512 << 10) ? ctx.l2_bytes / (24 << 10) : 4096;
        const int parts = (all_rows + most_rows - 1) / most_rows;
        std::vector<ClipGroup> groups;
        int cap2 = 0, cap3 = 0;
        for (int c = 0, at = 0, part = -1; c < clips; at += table[c++].t3) {
            const int now = (int)((int64_t)at * parts / all_rows);
            if (now != part) {
                groups.emplace_back();
                groups.back().first = c;
                groups.back().base = at;
                part = now;
            }
            ClipGroup& g = groups.back();
            table[c].r2 = g.rows2;
            table[c].r3 = g.rows;
            g.count += 1;
            g.rows2 += table[c].t2;
            g.rows += table[c].t3;
            g.most2 = std::max(g.most2, table[c].t2);
            g.most3 = std::max(g.most3, table[c].t3);
            cap3 = std::max(cap3, padded(g.rows));
            cap2 = std::max(cap2, 2 * cap3);
        }
        if (!ensure_clips_capacity(cap2, cap3, all_rows)) return false;

        if (!checked(cudaEventRecord(ev_caller, span.stream)) || !checked(cudaStreamWaitEvent(ctx.stream, ev_caller, 0))) return false;
        std::copy_n(table, clips, h_clip_table);
        PkClips *up = h_clips, *st = h_clips + 1;
        *up = PkClips{};
        up->count = up->fresh = clips;
        up->capacity = capacity;
        for (int c = 0, at = 0; c < clips; at += table[c++].t3) {
            up->row[c] = up->renew[c] = c;
            up->at[c] = at;
            up->end[c] = at + table[c].t3;
            up->token[c] = -1;
        }
        if (!checked(cudaMemcpyAsync(d_clip_table, h_clip_table, clips * sizeof(PkClip), cudaMemcpyHostToDevice, ctx.stream)) ||
            !checked(cudaMemcpyAsync(d_clips, up, sizeof(PkClips), cudaMemcpyHostToDevice, ctx.stream))) return false;
        for (int i = 0; i < 2; ++i) {
            if (!checked(cudaMemsetAsync(d_clips_h[i], 0, (size_t)kMaxClips * 640 * 4, ctx.stream)) ||
                !checked(cudaMemsetAsync(d_clips_c[i], 0, (size_t)kMaxClips * 640 * 4, ctx.stream))) return false;
        }

        const void* x = (const void*)features;
        for (const ClipGroup& g : groups) {
            const PkClip* part = d_clip_table + g.first;
            void* a[] = {&part, &x, &pre_c0_w, &pre_c0_b, &pre_c2_w, &pre_c2_b, &d_clips_b};
            if (!tfcuda::launch_kernel(ctx, fn_clips_sub0, (unsigned)((g.most2 + 3) / 4), 2, (unsigned)g.count, 128, 1, 1, 0, a)) return false;
            prepare_fp8(padded(g.rows));
            // The graph depends on where the group starts and on the length of every clip.
            uint64_t key = 0xcbf29ce484222325ULL;
            const auto mix = [&](int v) { key = (key ^ (uint32_t)v) * 0x100000001b3ULL; key ^= key >> 29; };
            mix(g.first); mix(g.base); mix(g.count);
            for (int c = 0; c < g.count; ++c) mix(table[g.first + c].frames);
            if (!run_graphed(key, [&] { return emit_clips_encoder(g); })) return false;
        }

        st->count = clips;  // until the first state comes back
        int places = 1;
        while (places < clips) places *= 2;
        const auto finished = [&] { return static_cast<const volatile PkClips*>(st)->count == 0; };
        const auto batch = [&]() -> cudaError_t {
            // The state on the host may be some steps old. Clips only leave, so it never counts too few.
            const int going = static_cast<const volatile PkClips*>(st)->count;
            while (places > 1 && going > 0 && going <= places / 2) places /= 2;
            if (!run_graphed(0x504BC00000000000ULL | (uint64_t)places, [&] { return emit_clips_steps(places, kClipGraphSteps); }))
                return cudaErrorLaunchFailure;
            return cudaMemcpyAsync(st, d_clips, sizeof(PkClips), cudaMemcpyDeviceToHost, ctx.stream);
        };
        if (cudaError_t err = tfcuda::run_batches(ctx, capacity / kClipGraphSteps + 1, batch, finished)) {
            if (ctx.last_error.empty()) ctx.last_error = cudaGetErrorString(err);
            return false;
        }
        if (st->count) {
            ctx.last_error = "the TDT decoder did not finish within its step budget";
            return false;
        }
        const size_t bytes = (size_t)st->step * kMaxClips * sizeof(int), half = (size_t)kClipSteps * kMaxClips;
        if (!checked(cudaMemcpyAsync(h_clips_out, d_clips_out, bytes, cudaMemcpyDeviceToHost, ctx.stream)) ||
            !checked(cudaMemcpyAsync(h_clips_out + half, d_clips_out + half, bytes, cudaMemcpyDeviceToHost, ctx.stream)) ||
            !checked(tfcuda::synchronize(ctx))) return false;
        for (int c = 0; c < clips; ++c) {
            counts[c] = st->length[c];
            for (int i = 0; i < counts[c]; ++i) {
                tokens[(size_t)c * capacity + i] = h_clips_out[(size_t)i * kMaxClips + c];
                durations[(size_t)c * capacity + i] = h_clips_out[half + (size_t)i * kMaxClips + c];
            }
        }
        return true;
    }

    // The spectrogram's window of 400 values and its bands, [128, 257].
    bool set_bank(const float* window, const float* matrix) {
        int first[kBands], width = 1;
        for (int f = 0; f < kBands; ++f) {
            const float* row = matrix + (size_t)f * kBins;
            int lo = 0, hi = kBins - 1;
            while (lo < hi && row[lo] == 0.0f) ++lo;
            while (hi > lo && row[hi] == 0.0f) --hi;
            first[f] = lo;
            width = std::max(width, hi - lo + 1);
        }
        std::vector<float> bank(kWindow + 2 * kFft + kBands + (size_t)kBands * width);
        std::copy_n(window, kWindow, bank.data());
        for (int k = 0; k < kFft; ++k) {
            const double angle = 2.0 * 3.14159265358979323846 * k / kFft;
            bank[kWindow + 2 * k] = (float)std::cos(angle);
            bank[kWindow + 2 * k + 1] = (float)-std::sin(angle);
        }
        for (int f = 0; f < kBands; ++f) {
            first[f] = std::min(first[f], kBins - width);
            std::copy_n(matrix + (size_t)f * kBins + first[f], width, bank.data() + kWindow + 2 * kFft + kBands + (size_t)f * width);
        }
        std::memcpy(bank.data() + kWindow + 2 * kFft, first, sizeof(first));
        bank_width = 0;
        if (!checked(tfcuda::synchronize(ctx))) return false;
        if (d_bank) { cudaFree(d_bank); d_bank = nullptr; }
        if (!checked(cudaMalloc(&d_bank, bank.size() * 4)) || !checked(tfcuda::upload(ctx, d_bank, bank.data(), bank.size() * 4))) return false;
        bank_width = width;
        return true;
    }

    bool ensure_features_capacity(size_t waves, size_t features) {
        bool ok = true;
        const auto get = [&](float*& host, float*& device, size_t& cap, size_t bytes) {
            if (!ok || bytes <= cap) return;
            cap = 0;
            if (host) { cudaFreeHost(host); host = nullptr; }
            if (device) { cudaFree(device); device = nullptr; }
            ok = checked(cudaMallocHost(&host, bytes)) && checked(cudaMalloc(&device, bytes));
            if (ok) cap = bytes;
        };
        if (!ev_part[0]) {
            ok = checked(cudaMallocHost(&h_samples, (kMaxClips + 1) * sizeof(int))) && checked(cudaMalloc(&d_samples, kMaxClips * sizeof(int)));
            for (int i = kFeatureParts - 1; ok && i >= 0; --i) ok = checked(cudaEventCreateWithFlags(&ev_part[i], cudaEventDisableTiming));
        }
        get(h_waves, d_waves, cap_waves, waves);
        get(h_features, d_features, cap_features, features);
        return ok;
    }

    // The features of clips of at least 320 samples, [clips, frames, 128] FP32 on the host. 1: done, 0: a value is not finite, -1: failed.
    // The room for the largest part is there before the work of the first one starts.
    int extract(const float* const* waves, const int* samples, int clips, int frames, float* out) {
        if (!bank_width) { ctx.last_error = "no filter bank"; return -1; }
        const auto pitch = [&](int at, int n) { return (*std::max_element(samples + at, samples + at + n) + 3) & ~3; };
        size_t most = 0;
        for (int at = 0, n; at < clips; at += n) {
            n = std::min(clips - at, kMaxClips);
            most = std::max(most, (size_t)n * pitch(at, n) * 4);
        }
        if (!ensure_features_capacity(most, (size_t)std::min(clips, kMaxClips) * frames * kBands * 4)) {
            cudaGetLastError();  // or the next call of the program finds this error and takes it for its own
            ctx.last_error = "no memory for the features";
            return -1;
        }
        for (int at = 0, n; at < clips; at += n) {
            n = std::min(clips - at, kMaxClips);
            const int done = extract_part(waves + at, samples + at, n, pitch(at, n), frames, out + (size_t)at * frames * kBands);
            if (done != 1) return done;
        }
        return 1;
    }

    int extract_part(const float* const* waves, const int* samples, int clips, int pitch, int frames, float* out) {
        const size_t bytes = (size_t)clips * frames * kBands * 4;
        bool ok = true;
        for (int c = 0; c < clips; ++c) {
            const size_t at = (size_t)c * pitch, size = (size_t)samples[c] * 4;
            std::memcpy(h_waves + at, waves[c], size);
            ok = ok && checked(cudaMemcpyAsync(d_waves + at, h_waves + at, size, cudaMemcpyHostToDevice, ctx.stream));
        }
        std::copy_n(samples, clips, h_samples);
        int* strange = h_samples + kMaxClips;
        *strange = 0;
        ok = ok && checked(cudaMemcpyAsync(d_samples, h_samples, clips * sizeof(int), cudaMemcpyHostToDevice, ctx.stream));
        float *turns = d_bank + kWindow, *first = turns + 2 * kFft, *weights = first + kBands;
        void* am[] = {&d_waves, &d_samples, &d_bank, &turns, &first, &weights, &d_features, &pitch, &frames, &bank_width};
        void* an[] = {&d_features, &d_samples, &strange, &frames};
        ok = ok && tfcuda::launch_kernel(ctx, fn_clips_mel, (unsigned)((frames + 7) / 8), (unsigned)clips, 1, 128, 1, 1, 0, am) &&
             tfcuda::launch_kernel(ctx, fn_clips_norm, (unsigned)clips, 1, 1, 256, 1, 1, 0, an);
        // The caller's memory fills up while the next part is still on its way.
        const size_t part = (bytes / kFeatureParts + 4095) & ~(size_t)4095;
        char *to = reinterpret_cast<char*>(h_features), *from = reinterpret_cast<char*>(d_features);
        for (size_t at = 0, i = 0; ok && at < bytes; at += part, ++i)
            ok = checked(cudaMemcpyAsync(to + at, from + at, std::min(part, bytes - at), cudaMemcpyDeviceToHost, ctx.stream)) &&
                 checked(cudaEventRecord(ev_part[i], ctx.stream));
        for (size_t at = 0, i = 0; ok && at < bytes; at += part, ++i) {
            ok = checked(cudaEventSynchronize(ev_part[i]));
            if (ok && *strange) break;
            if (ok) std::memcpy(reinterpret_cast<char*>(out) + at, to + at, std::min(part, bytes - at));
        }
        if (!checked(tfcuda::synchronize(ctx)) || !ok) return -1;
        return *strange ? 0 : 1;
    }

    bool checked(cudaError_t result) {
        if (result == cudaSuccess) return true;
        ctx.last_error = cudaGetErrorString(result);
        return false;
    }

    bool encode_features(const float* features, int frames) {
        if (!ensure_frames(frames)) return false;
        if (!checked(cudaMemcpyAsync(d_mel_norm, features, (size_t)frames * 128 * sizeof(float),
                                     cudaMemcpyHostToDevice, ctx.stream))) return false;
        const bool ok = emit_encoder_ops(0, frames, (frames + 7) / 8, kLayers, -1);
        return checked(cudaStreamSynchronize(ctx.stream)) && ok;
    }

    int run_tdt_decode(
        int t_enc, int quant_mode, bool use_graph,
        int* out_tok, int* out_frm, int* out_dur, float* out_conf, int max_out,
        double* ms_dec = nullptr, bool full_alignment = false)
    {
        auto t0 = std::chrono::steady_clock::now();
        if (quant_mode == 2 && !bf12_built) quant_mode = 0;

        TdtState init_st{};
        init_st.t = 0;
        init_st.T = t_enc;
        init_st.last_token = -1;
        init_st.new_symbols = 0;
        init_st.full_alignment = full_alignment;
        init_st.max_symbols = full_alignment ? 0 : max_symbols;
        init_st.need_lstm = 1;
        init_st.n_emitted = 0;
        init_st.max_out = std::min(max_out, max_out_tokens);
        init_st.done = (t_enc <= 0) ? 1 : 0;
        init_st.quant_mode = quant_mode;

        *h_state_pin = init_st;
        if (!checked(cudaMemcpyAsync(d_state, h_state_pin, sizeof(TdtState), cudaMemcpyHostToDevice, ctx.stream))) return -1;
        for (auto* ptr : {d_h0, d_c0, d_h1, d_c1}) {
            if (!checked(cudaMemsetAsync(ptr, 0, 640 * sizeof(float), ctx.stream))) return -1;
        }

        uint64_t dec_gkey = 0x504BD00000000000ULL | (uint64_t)quant_mode;
        if (use_graph && !tfcuda::graph_has(ctx, dec_gkey)) {
            tfcuda::GraphCaptureGuard cap(ctx);  // never leaves ctx.stream stuck in capture
            if (cap.begin()) {
                if (emit_tdt_steps(quant_mode, kTdtGraphSteps)) cap.end(dec_gkey);
            }
        }

        int max_total_steps = t_enc * (max_symbols + 1) + 64;
        int executed = 0;
        while (executed < max_total_steps) {
            if (use_graph && tfcuda::graph_has(ctx, dec_gkey)) {
                if (!tfcuda::graph_launch(ctx, dec_gkey)) return -1;
                executed += kTdtGraphSteps;
            } else {
                int chunk = std::min(kTdtGraphSteps, max_total_steps - executed);
                if (!emit_tdt_steps(quant_mode, chunk)) return -1;
                executed += chunk;
            }
            if (!checked(cudaMemcpyAsync(h_state_pin, d_state, sizeof(TdtState), cudaMemcpyDeviceToHost, ctx.stream))) return -1;
            if (cudaError_t se = cudaStreamSynchronize(ctx.stream); se != cudaSuccess) {
                ctx.last_error = std::string("decode sync failed: ") + cudaGetErrorString(se);
                return -1;
            }
            if (h_state_pin->done) break;
        }

        if (!h_state_pin->done) {
            ctx.last_error = "TDT decoder did not finish within its step budget";
            return -1;
        }
        int n = std::min(h_state_pin->n_emitted, max_out);
        if (n > 0) {
            const size_t bytes = (size_t)n * sizeof(int);
            bool ok = checked(cudaMemcpyAsync(out_tok, d_out_tok, bytes, cudaMemcpyDeviceToHost, ctx.stream))
                && checked(cudaMemcpyAsync(out_dur, d_out_dur, bytes, cudaMemcpyDeviceToHost, ctx.stream));
            if (!full_alignment && ok) {
                ok = checked(cudaMemcpyAsync(out_frm, d_out_frm, bytes, cudaMemcpyDeviceToHost, ctx.stream))
                    && checked(cudaMemcpyAsync(out_conf, d_out_conf, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, ctx.stream));
            }
            if (!checked(cudaStreamSynchronize(ctx.stream)) || !ok) return -1;
        }
        if (ms_dec) *ms_dec = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return n;
    }
};

static thread_local std::string g_last_err;

// The decoder kernels for one place, for two, for four, and for sixteen on the tensor cores.
constexpr const char* clips_suffix[4] = {"1", "2", "4", "mma"};

} // namespace

extern "C" {

const char* tf_pk_last_error() { return g_last_err.c_str(); }

void tf_pk_destroy(void* handle);
void* tf_pk_create(const char* common_cuh_path, const char* parakeet_cuh_path, const char* tfw_path, int enable_bf12) {
    if (!tfw_path || tfw_path[0] == '\0') { g_last_err = "Invalid .tfw path"; return nullptr; }
    std::string common_path = (common_cuh_path && common_cuh_path[0])
        ? std::string(common_cuh_path)
        : tfcuda::resolve_shader_path("tf_cuda_common.cuh", "parakeet");
    std::string pk_path = (parakeet_cuh_path && parakeet_cuh_path[0])
        ? std::string(parakeet_cuh_path)
        : tfcuda::resolve_shader_path("tf_parakeet_cuda.cuh", "parakeet");
    if (common_path.empty() || pk_path.empty()) {
        g_last_err = "Failed to resolve Parakeet CUDA shader paths";
        return nullptr;
    }

    auto* eng = new ParakeetCudaEngine();
    if (!tfcuda::init_context(eng->ctx, 0, 32)) {
        g_last_err = eng->ctx.last_error; delete eng; return nullptr;
    }

    if (!tfcuda::load_tfw_weights(eng->ctx, tfw_path, eng->weights, enable_bf12 != 0)) {
        g_last_err = eng->ctx.last_error;
        tfcuda::destroy_context(eng->ctx); delete eng; return nullptr;
    }

    std::string s_common, s_pk;
    if (!tfcuda::read_text_file(common_path, s_common) || !tfcuda::read_text_file(pk_path, s_pk)) {
        g_last_err = "Failed to read CUDA kernel headers";
        tfcuda::free_tfw_weights(eng->weights);
        tfcuda::destroy_context(eng->ctx); delete eng; return nullptr;
    }
    auto strip_po = [](std::string s) {
        const std::string tok = "#pragma once";
        size_t p = 0;
        while ((p = s.find(tok, p)) != std::string::npos) s.replace(p, tok.size(), "// pragma once");
        return s;
    };
    eng->mod = tfcuda::compile_or_load_module(
        eng->ctx, "tf_parakeet", strip_po(s_common) + "\n" + strip_po(s_pk),
        {}, /*use_fast_math=*/true, &eng->cubin_path);
    if (!eng->mod) {
        g_last_err = eng->ctx.last_error;
        tfcuda::free_tfw_weights(eng->weights);
        tfcuda::destroy_context(eng->ctx); delete eng; return nullptr;
    }

    eng->mel_mode = (int)eng->weights.get_int("mel_mode", 0);
    eng->max_symbols = (int)eng->weights.get_int("max_symbols", 10);

    // Required tensors record the first missing key (create fails); Popt = quant variants.
    std::string missing_key;
    auto P = [&](const std::string& k) {
        void* p = eng->weights.ptr(k);
        if (!p && missing_key.empty()) missing_key = k;
        return p;
    };
    auto Popt = [&](const std::string& k) { return eng->weights.ptr(k); };
    eng->mel_fb = P("mel_fb"); eng->hann_win = P("hann_win");
    eng->pre_c0_w = P("pre.conv0.w"); eng->pre_c0_b = P("pre.conv0.b");
    eng->pre_c2_w = P("pre.conv2.w"); eng->pre_c2_b = P("pre.conv2.b");
    eng->pre_c3_w = P("pre.conv3.w"); eng->pre_c3_b = P("pre.conv3.b");
    eng->pre_c5_w = P("pre.conv5.w"); eng->pre_c5_b = P("pre.conv5.b");
    eng->pre_c6_w = P("pre.conv6.w"); eng->pre_c6_b = P("pre.conv6.b");
    eng->pre_out_w = P("pre.out.w");  eng->pre_out_b = P("pre.out.b");

    for (int i = 0; i < kLayers; ++i) {
        std::string p = "L" + std::to_string(i) + ".";
        auto& L = eng->layers[i];
        L.norm_ff1_w = P(p + "norm_feed_forward1.w"); L.norm_ff1_b = P(p + "norm_feed_forward1.b");
        L.ff1_w1 = P(p + "ff1.w1"); L.ff1_w2 = P(p + "ff1.w2");
        L.norm_att_w = P(p + "norm_self_att.w"); L.norm_att_b = P(p + "norm_self_att.b");
        L.attn_qkv = P(p + "attn.qkv"); L.attn_pos = P(p + "attn.pos"); L.attn_out = P(p + "attn.out");
        L.attn_u = P(p + "attn.u"); L.attn_v = P(p + "attn.v");
        L.norm_conv_w = P(p + "norm_conv.w"); L.norm_conv_b = P(p + "norm_conv.b");
        L.conv_pw1 = P(p + "conv.pw1"); L.conv_dw_w = P(p + "conv.dw_w");
        L.conv_dw_b = P(p + "conv.dw_b"); L.conv_pw2 = P(p + "conv.pw2");
        L.norm_ff2_w = P(p + "norm_feed_forward2.w"); L.norm_ff2_b = P(p + "norm_feed_forward2.b");
        L.ff2_w1 = P(p + "ff2.w1"); L.ff2_w2 = P(p + "ff2.w2");
        L.norm_out_w = P(p + "norm_out.w"); L.norm_out_b = P(p + "norm_out.b");
    }

    eng->dec_embed = P("dec.embed");
    for (int li = 0; li < 2; ++li) {
        std::string p = "dec.lstm" + std::to_string(li) + ".";
        eng->lstm_w_f16[li] = Popt(p + "wxh_f16");
        eng->lstm_w_q8[li]  = Popt(p + "wxh_q8");
        eng->lstm_s8[li]    = Popt(p + "wxh_s8");
        eng->lstm_b[li]     = P(p + "b");
    }
    eng->joint_enc_w = P("joint.enc.w"); eng->joint_enc_b = P("joint.enc.b");
    eng->joint_pred_f16 = Popt("joint.pred.w_f16"); eng->joint_pred_q8 = Popt("joint.pred.w_q8");
    eng->joint_pred_s8 = Popt("joint.pred.s8"); eng->joint_pred_b = P("joint.pred.b");
    eng->joint_out_f16 = Popt("joint.out.w_f16"); eng->joint_out_q8 = Popt("joint.out.w_q8");
    eng->joint_out_s8 = Popt("joint.out.s8"); eng->joint_out_b = P("joint.out.b");

    if (enable_bf12) {
        if (!eng->build_all_bf12()) {
            g_last_err = eng->ctx.last_error;
            tfcuda::free_tfw_weights(eng->weights);
            tfcuda::destroy_context(eng->ctx); delete eng; return nullptr;
        }
        tfcuda::release_host_mmap(eng->weights);
    }

    auto K = [&](const char* name) { return tfcuda::get_kernel(eng->ctx, eng->mod, name); };
    eng->fn_mel_stft       = K("pk_mel_stft");
    eng->fn_mel_norm       = K("pk_mel_norm");
    eng->fn_sub_c0         = K("pk_sub_conv0_relu");
    eng->fn_sub_dw         = K("pk_sub_dw");
    eng->fn_add_bias_relu  = K("pk_add_bias_relu_f16");
    eng->fn_sub_tr         = K("pk_sub_transpose");
    eng->fn_add_bias_f32   = K("pk_add_bias_f32");
    eng->fn_ln_f16         = K("pk_layernorm_1024_to_f16");
    eng->fn_ln_inp_fused   = K("pk_layernorm_1024_inplace_fused");
    eng->fn_silu_inp       = K("pk_silu_inplace_f16");
    eng->fn_glu_f16        = K("pk_glu_f16");
    eng->fn_dwconv         = K("pk_dwconv1d_k9_silu");
    eng->fn_rel_pos        = K("pk_rel_pos_emb");
    eng->fn_pos_heads      = K("pk_pos_to_heads");
    eng->fn_relpos_flash   = K("pk_relpos_flash_attn_128");
    eng->fn_tdt_lstm       = K("pk_tdt_lstm_fused");
    eng->fn_tdt_pred       = K("pk_tdt_pred_proj");
    eng->fn_tdt_joint      = K("pk_tdt_joint_logits");
    eng->fn_tdt_sel        = K("pk_tdt_step_select");

    eng->fn_halves         = K("pk_halves");
    eng->fn_clips_pack     = K("pk_clips_pack");
    eng->fn_clips_sub0     = K("pk_clips_sub0");
    eng->fn_clips_sub1     = K("pk_clips_sub1");
    eng->fn_clips_sub2     = K("pk_clips_sub2");
    eng->fn_clips_attn     = K("pk_clips_attn");
    eng->fn_pos_bias       = K("pk_pos_bias");
    eng->fn_clips_conv     = K("pk_clips_conv");
    for (int i = 0; i < 4; ++i) {
        const std::string places = clips_suffix[i];
        eng->fn_clips_lstm[i]  = K(("pk_clips_lstm_" + places).c_str());
        eng->fn_clips_pred[i]  = K(("pk_clips_pred_" + places).c_str());
        eng->fn_clips_joint[i] = K(("pk_clips_joint_" + places).c_str());
    }

    eng->fn_clips_mel      = K("pk_clips_mel");
    eng->fn_clips_norm     = K("pk_clips_norm");

    if (!eng->fn_mel_stft || !eng->fn_relpos_flash || !eng->fn_tdt_sel) {
        g_last_err = eng->ctx.last_error;
        eng->free_bf12();
        tfcuda::free_tfw_weights(eng->weights);
        tfcuda::destroy_context(eng->ctx); delete eng; return nullptr;
    }

    if (cudaMalloc(&eng->d_state, sizeof(TdtState)) != cudaSuccess
        || cudaMalloc(&eng->d_h0, 640 * sizeof(float)) != cudaSuccess
        || cudaMalloc(&eng->d_c0, 640 * sizeof(float)) != cudaSuccess
        || cudaMalloc(&eng->d_h1, 640 * sizeof(float)) != cudaSuccess
        || cudaMalloc(&eng->d_c1, 640 * sizeof(float)) != cudaSuccess
        || cudaMalloc(&eng->d_h0c, 640 * sizeof(float)) != cudaSuccess
        || cudaMalloc(&eng->d_c0c, 640 * sizeof(float)) != cudaSuccess
        || cudaMalloc(&eng->d_h1c, 640 * sizeof(float)) != cudaSuccess
        || cudaMalloc(&eng->d_c1c, 640 * sizeof(float)) != cudaSuccess
        || cudaMalloc(&eng->d_pred_proj, 640 * sizeof(float)) != cudaSuccess
        || cudaMalloc(&eng->d_logits, 8198 * sizeof(float)) != cudaSuccess
        || cudaMalloc(&eng->d_out_tok,  (size_t)eng->max_out_tokens * sizeof(int)) != cudaSuccess
        || cudaMalloc(&eng->d_out_frm,  (size_t)eng->max_out_tokens * sizeof(int)) != cudaSuccess
        || cudaMalloc(&eng->d_out_dur,  (size_t)eng->max_out_tokens * sizeof(int)) != cudaSuccess
        || cudaMalloc(&eng->d_out_conf, (size_t)eng->max_out_tokens * sizeof(float)) != cudaSuccess
        || cudaMallocHost(&eng->h_state_pin, sizeof(TdtState)) != cudaSuccess) {
        g_last_err = "Parakeet decoder allocation failed";
        tf_pk_destroy(eng);
        return nullptr;
    }

    eng->lean_ready = eng->prepare_lean();
    if (!eng->precompute_pos_cache()) {
        g_last_err = eng->ctx.last_error;
        eng->free_workspaces(); eng->free_bf12();
        tfcuda::free_tfw_weights(eng->weights);
        tfcuda::destroy_context(eng->ctx); delete eng; return nullptr;
    }
    if (!eng->ensure_capacity(16000 * 30, 3010, 400)) {
        g_last_err = "Parakeet workspace allocation failed";
        tf_pk_destroy(eng);
        return nullptr;
    }
    if (!missing_key.empty()) {
        g_last_err = "Missing required tensor in .tfw.json: " + missing_key;
        tf_pk_destroy(eng);
        return nullptr;
    }
    return eng;
}

void tf_pk_destroy(void* handle) {
    if (!handle) return;
    auto* eng = static_cast<ParakeetCudaEngine*>(handle);
    eng->free_workspaces();
    eng->free_bf12();
    tfcuda::free_tfw_weights(eng->weights);
    tfcuda::destroy_context(eng->ctx);
    delete eng;
}

const char* tf_pk_device_name(void* handle) {
    return handle ? static_cast<ParakeetCudaEngine*>(handle)->ctx.device_name.c_str() : "";
}

const char* tf_pk_cubin_path(void* handle) {
    return handle ? static_cast<ParakeetCudaEngine*>(handle)->cubin_path.c_str() : "";
}

int tf_pk_audit_kernels(void* handle, char* out_json, int max_len) {
    if (!handle || !out_json || max_len <= 0) return -1;
    TFCUDA_GUARD_CALL(static_cast<ParakeetCudaEngine*>(handle), g_last_err, -1)
    auto* eng = static_cast<ParakeetCudaEngine*>(handle);
    std::vector<std::pair<std::string, CUfunction>> list = {
        {"pk_mel_stft", eng->fn_mel_stft},
        {"pk_layernorm_1024_to_f16", eng->fn_ln_f16},
        {"pk_layernorm_1024_inplace_fused", eng->fn_ln_inp_fused},
        {"pk_relpos_flash_attn_128", eng->fn_relpos_flash},
        {"pk_dwconv1d_k9_silu", eng->fn_dwconv},
        {"pk_tdt_lstm_fused", eng->fn_tdt_lstm},
        {"pk_tdt_pred_proj", eng->fn_tdt_pred},
        {"pk_tdt_joint_logits", eng->fn_tdt_joint},
        {"pk_tdt_step_select", eng->fn_tdt_sel},
        {"pk_clips_sub0", eng->fn_clips_sub0},
        {"pk_clips_sub1", eng->fn_clips_sub1},
        {"pk_clips_sub2", eng->fn_clips_sub2},
        {"pk_clips_attn", eng->fn_clips_attn},
        {"pk_clips_conv", eng->fn_clips_conv},
        {"pk_clips_mel", eng->fn_clips_mel},
        {"pk_clips_norm", eng->fn_clips_norm},
    };
    for (int i = 0; i < 4; ++i) {
        const std::string places = clips_suffix[i];
        list.push_back({"pk_clips_lstm_" + places, eng->fn_clips_lstm[i]});
        list.push_back({"pk_clips_pred_" + places, eng->fn_clips_pred[i]});
        list.push_back({"pk_clips_joint_" + places, eng->fn_clips_joint[i]});
    }
    std::ostringstream ss;
    ss << "{";
    int max_local = 0;
    for (size_t i = 0; i < list.size(); ++i) {
        tfcuda::KernelResourceInfo info{};
        tfcuda::audit_kernel(list[i].second, list[i].first.c_str(), info);
        max_local = std::max(max_local, info.local_bytes);
        if (i) ss << ",";
        ss << "\"" << info.name << "\":{\"regs\":" << info.num_regs
           << ",\"local_bytes\":" << info.local_bytes
           << ",\"shared_bytes\":" << info.shared_bytes << "}";
    }
    ss << "}";
    std::string s = ss.str();
    int n = (int)std::min(s.size(), (size_t)max_len - 1);
    memcpy(out_json, s.data(), (size_t)n);
    out_json[n] = '\0';
    return max_local;
}

int tf_pk_bf12_stats(void* handle, int* out_total_esc, size_t* out_total_bytes) {
    if (!handle) return -1;
    auto* eng = static_cast<ParakeetCudaEngine*>(handle);
    if (!eng->bf12_built) return 0;
    int esc = eng->bf12_lstm[0].nnz_esc + eng->bf12_lstm[1].nnz_esc + eng->bf12_jpred.nnz_esc + eng->bf12_jout.nnz_esc;
    size_t bytes = eng->bf12_lstm[0].total_bytes + eng->bf12_lstm[1].total_bytes + eng->bf12_jpred.total_bytes + eng->bf12_jout.total_bytes;
    if (out_total_esc) *out_total_esc = esc;
    if (out_total_bytes) *out_total_bytes = bytes;
    return 1;
}

// Whether the card has room for a clip of so many frames, which it then keeps: 1, or 0 with nothing started.
int tf_pk_has_room(void* handle, int frames) {
    if (!handle || frames < 1 || frames > kAloneFrames) { g_last_err = "invalid Parakeet clip"; return -1; }
    TFCUDA_GUARD_CALL(static_cast<ParakeetCudaEngine*>(handle), g_last_err, -1)
    return static_cast<ParakeetCudaEngine*>(handle)->ensure_frames(frames) ? 1 : 0;
}

// Batch-one normalized [frames, 128] features. The start token is added by the adapter.
int tf_pk_generate_features(void* handle, const float* features, int frames,
                            int* tokens, int* durations, int capacity) {
    if (!handle || !features || !tokens || !durations || frames < 1 || frames > kAloneFrames ||
        capacity < 1 || capacity > kAloneSteps) {
        g_last_err = "invalid Parakeet feature buffer or output capacity";
        return -1;
    }
    TFCUDA_GUARD_CALL(static_cast<ParakeetCudaEngine*>(handle), g_last_err, -1)
    auto* eng = static_cast<ParakeetCudaEngine*>(handle);
    if (!eng->encode_features(features, frames)) {
        g_last_err = eng->ctx.last_error;
        return -1;
    }
    const int n = eng->run_tdt_decode((frames + 7) / 8, 0, true, tokens, nullptr,
                                      durations, nullptr, capacity, nullptr, true);
    if (n < 0) g_last_err = eng->ctx.last_error;
    return n;
}

// [clips, frames, 128] normalized FP32 features on this card, complete once the work queued on the CUDA stream `caller` is.
// Clip c has lengths[c] frames, and gets counts[c] tokens and durations at c * capacity. Returns the most outputs of a clip.
int tf_pk_generate_batch(void* handle, uintptr_t features, uintptr_t caller, int clips, int frames, const int* lengths,
                         int* tokens, int* durations, int capacity, int* counts) {
    bool fits = handle && features && lengths && tokens && durations && counts && clips >= 1 && clips <= kMaxClips &&
                frames >= 1 && frames <= 3000 && capacity >= 1 && capacity <= kClipSteps;
    for (int c = 0; fits && c < clips; ++c) fits = lengths[c] >= 1 && lengths[c] <= frames;
    if (!fits) {
        g_last_err = "invalid Parakeet feature batch or output capacity";
        return -1;
    }
    TFCUDA_GUARD_CALL(static_cast<ParakeetCudaEngine*>(handle), g_last_err, -1)
    auto* eng = static_cast<ParakeetCudaEngine*>(handle);
    eng->ctx.last_error.clear();
    if (!eng->generate_batch(features, caller, clips, frames, lengths, tokens, durations, capacity, counts)) {
        (void)tfcuda::synchronize(eng->ctx);  // the next call writes to the buffers that a queued copy may still read
        g_last_err = eng->ctx.last_error.empty() ? "Parakeet batch failed" : eng->ctx.last_error;
        return -1;
    }
    return *std::max_element(counts, counts + clips);
}

// The filter bank of ``tf_pk_extract``: a window of 400 values and the weights of the bands, [128, 257].
int tf_pk_set_bank(void* handle, const float* window, const float* matrix) {
    if (!handle || !window || !matrix) { g_last_err = "invalid Parakeet filter bank"; return -1; }
    TFCUDA_GUARD_CALL(static_cast<ParakeetCudaEngine*>(handle), g_last_err, -1)
    auto* eng = static_cast<ParakeetCudaEngine*>(handle);
    eng->ctx.last_error.clear();
    if (eng->set_bank(window, matrix)) return 0;
    g_last_err = eng->ctx.last_error.empty() ? "Parakeet filter bank failed" : eng->ctx.last_error;
    return -1;
}

// The features of FP32 waves on the host, [clips, frames, 128] FP32 on the host. 0: a value is not finite, and `out` is unfinished.
int tf_pk_extract(void* handle, const float* const* waves, const int* samples, int clips, int frames, float* out) {
    bool fits = handle && waves && samples && out && clips >= 1 && frames >= 1 && frames <= 3000;
    for (int c = 0; fits && c < clips; ++c) fits = waves[c] && samples[c] >= 320 && samples[c] / 160 < frames;
    if (!fits) { g_last_err = "invalid Parakeet waves"; return -1; }
    TFCUDA_GUARD_CALL(static_cast<ParakeetCudaEngine*>(handle), g_last_err, -1)
    auto* eng = static_cast<ParakeetCudaEngine*>(handle);
    eng->ctx.last_error.clear();
    const int done = eng->extract(waves, samples, clips, frames, out);
    if (done < 0) g_last_err = eng->ctx.last_error.empty() ? "Parakeet features failed" : eng->ctx.last_error;
    return done;
}

int tf_pk_transcribe(
    void* handle,
    const float* audio, int n_samples,
    int quant_mode, int mel_mode_override, int use_graph,
    int* out_tok, int* out_frm, int* out_dur, float* out_conf, int max_out,
    double* out_ms_enc, double* out_ms_dec)
{
    if (!handle) { g_last_err = "null handle"; return -1; }
    TFCUDA_GUARD_CALL(static_cast<ParakeetCudaEngine*>(handle), g_last_err, -1)
    auto* eng = static_cast<ParakeetCudaEngine*>(handle);
    int t_mel = 0, t_enc = 0;
    if (!eng->run_encoder(audio, n_samples, t_mel, t_enc, kLayers, mel_mode_override, use_graph != 0, out_ms_enc)) {
        g_last_err = eng->ctx.last_error;
        return -1;
    }
    int n_out = eng->run_tdt_decode(t_enc, quant_mode, use_graph != 0, out_tok, out_frm, out_dur, out_conf, max_out, out_ms_dec);
    if (n_out < 0) g_last_err = eng->ctx.last_error;
    return n_out;
}

void tf_pk_debug_encode(
    void* handle,
    const float* audio, int n_samples, int max_layer, int mel_mode_override,
    float* out_mel, int* out_t_mel,
    float* out_enc, int* out_t_enc)
{
    g_last_err.clear();
    if (out_t_mel) *out_t_mel = 0;
    if (out_t_enc) *out_t_enc = 0;
    if (!handle) { g_last_err = "null handle"; return; }
    TFCUDA_GUARD_CALL(static_cast<ParakeetCudaEngine*>(handle), g_last_err, )
    auto* eng = static_cast<ParakeetCudaEngine*>(handle);
    int t_mel = 0, t_enc = 0;
    if (!eng->run_encoder(audio, n_samples, t_mel, t_enc, max_layer, mel_mode_override, false, nullptr)) {
        g_last_err = eng->ctx.last_error.empty() ? "Parakeet CUDA encoder failed" : eng->ctx.last_error;
        return;
    }
    cudaError_t err = cudaSuccess;
    if (out_mel) err = cudaMemcpy(out_mel, eng->d_mel_norm, (size_t)t_mel * 128 * sizeof(float), cudaMemcpyDeviceToHost);
    if (out_enc && err == cudaSuccess)
        err = cudaMemcpy(out_enc, eng->d_res, (size_t)t_enc * kD * sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) { g_last_err = cudaGetErrorString(err); return; }
    if (out_t_mel) *out_t_mel = t_mel;
    if (out_t_enc) *out_t_enc = t_enc;
}

} // extern "C"
