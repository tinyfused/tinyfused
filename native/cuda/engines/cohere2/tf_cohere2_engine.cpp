// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Cohere Transcribe 2.0 Nano C-ABI Engine (C++17)
// Zero PyTorch / ONNX / TensorRT / nvcc-CLI dependencies!
// Links ONLY against libcuda.so.1, libcudart.so, libnvrtc.so, libcublasLt.so.
//
// Features:
//   - Consumes the EXACT SAME `.tfw` + `.tfw.json` weight file as tinyfused-metal!
//   - Pinned per-shape cuBLASLt FP16/FP32-accum Tensor Core GEMMs
//   - O(T)-memory Tensor Core (`mma.sync.m16n8k16`) FlashAttention-2 (Dh=96, zero T*T DRAM)
//   - 4L GQA Autoregressive Decoder supporting:
//       * quant_mode = 0 : FP16 (tensor cores, the prompt in passes of up to 64 tokens)
//       * quant_mode = 1 : Q8_g32 (zero-I2F __half2 PRMT+HSUB2)
//       * quant_mode = 2 : BF12 2-plane (1.5 B/w) + CSR exact-FP32 escape list
//   - Decoder steps as CUDA Graphs, one always queued behind the one that runs
//   - Built-in kernel register & local-memory spill audit C API

#include "tf_cuda_core.h"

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
constexpr int kPromptRows = 64;   // prompt tokens in one pass of the decoder
constexpr int kAttnKeys   = 256;  // of a block of the decoder's attention

int key_blocks(int keys) { return (keys + kAttnKeys - 1) / kAttnKeys; }

struct C2MelParams {
    int n_samples, n_frames, win_len, hop_len, n_mels;
    float preemph;
};

struct C2SubConvParams {
    int T_in, F_in, T_out, F_out, C;
};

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

// The tokens of a decoder pass: `count` prompt tokens from position `first`, or the current token if first is -1.
struct C2Rows { int count, first; };
struct C2Tiles { const void* w; float scale; };  // scale: 0 for weights of 16 bits, see tf_pack12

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

struct EncLayerPtrs {
    void *n_ff1, *n_att, *n_conv, *n_ff2;
    void *ff1_gu_w, *ff1_gu_b, *ff1_d_w, *ff1_d_b;
    void *att_qkv, *att_qn, *att_kn, *att_o_w, *att_o_b;
    void *conv_pw1_w, *conv_pw1_b, *conv_dw_w, *conv_dw_b, *conv_pw2_w, *conv_pw2_b;
    void *ff2_gu_w, *ff2_gu_b, *ff2_d_w, *ff2_d_b;
};

struct DecMatPtrs {
    void* f16 = nullptr;
    float scale12 = 0.0f;
    void* q8  = nullptr;
    void* s8  = nullptr;
    tfcuda::BF12Matrix bf12;
    BF12Ptrs bf_ptrs() const { return make_bf12_ptrs(bf12); }
    C2Tiles tiles() const { return {f16, scale12}; }
};

struct DecLayerPtrs {
    void *n_in, *n_x, *n_ff;
    void *sqn, *skn, *xqn, *xkn;
    void *xkv; // [2048, 768] FP16 folded with encoder_bridge
    DecMatPtrs sqkv, so, xq, xo, gu, d;
};

struct Cohere2CudaEngine {
    tfcuda::Context ctx;
    tfcuda::MappedWeights weights;
    std::string cubin_path;
    float enc_eps = 2.44140625e-10f;
    float dec_eps = 2.44140625e-10f;
    int eos_token_id = 3;
    bool bf12_built = false;

    // Static weight pointers
    void *mel_fb, *hann_win, *enc_inv_freq, *dec_inv_freq;
    void *pre_c0_w, *pre_c0_b, *pre_c2_w, *pre_c2_b, *pre_c3_w, *pre_c3_b;
    void *pre_c5_w, *pre_c5_b, *pre_c6_w, *pre_c6_b, *pre_out_w, *pre_out_b;
    EncLayerPtrs enc_layers[kEncLayers]{};
    void *enc_final_norm, *dec_final_norm;
    DecMatPtrs dec_embed;
    DecLayerPtrs dec_layers[kDecLayers]{};

    // NVRTC kernels
    CUmodule mod = nullptr;
    CUfunction fn_mel_stft = nullptr;
    CUfunction fn_mel_norm = nullptr;
    CUfunction fn_sub_c0 = nullptr;
    CUfunction fn_sub_dw = nullptr;
    CUfunction fn_add_bias_silu = nullptr;
    CUfunction fn_sub_tr = nullptr;
    CUfunction fn_add_bias_f32 = nullptr;
    CUfunction fn_add_rms_768 = nullptr;
    CUfunction fn_swiglu_b = nullptr;
    CUfunction fn_glu_b = nullptr;
    CUfunction fn_dwconv = nullptr;
    CUfunction fn_enc_qkv_rope = nullptr;
    CUfunction fn_flash_attn96 = nullptr;
    CUfunction fn_cross_kv_prep = nullptr;
    CUfunction fn_dec_init_embed = nullptr;
    CUfunction fn_dec_gemv_rms1024 = nullptr;
    CUfunction fn_dec_gemv_res = nullptr;
    CUfunction fn_dec_gemv_rms_swiglu = nullptr;
    CUfunction fn_dec_lm_head_max = nullptr;
    CUfunction fn_dec_retile = nullptr;
    CUfunction fn_dec_rms = nullptr;
    CUfunction fn_dec_survey12 = nullptr;
    CUfunction fn_dec_pack12 = nullptr;
    CUfunction fn_dec_project = nullptr;
    CUfunction fn_dec_project12 = nullptr;
    CUfunction fn_dec_head = nullptr;
    CUfunction fn_dec_head12 = nullptr;
    CUfunction fn_dec_heads = nullptr;
    CUfunction fn_dec_self_attn = nullptr;
    CUfunction fn_dec_cross_attn_b1 = nullptr;
    CUfunction fn_dec_cross_attn_b8 = nullptr;
    CUfunction fn_dec_argmax_embed = nullptr;

    // Dynamic GPU workspaces
    int cap_samples = 0, cap_t_mel = 0, cap_t_enc = 0, cap_dec_len = 0;
    float*  d_audio = nullptr;
    float*  d_mel_in = nullptr;
    float*  d_mel_raw = nullptr;
    float*  d_mel_norm = nullptr;
    void*   d_sub_a = nullptr;
    void*   d_sub_b = nullptr;
    float*  d_res = nullptr;
    void*   d_xnorm = nullptr;
    void*   d_ff = nullptr;
    void*   d_ff_act = nullptr;
    void*   d_attn_out = nullptr;
    void*   d_conv_dw = nullptr;
    void*   d_qh = nullptr;
    void*   d_kh = nullptr;
    void*   d_vh = nullptr;
    void*   d_enc_f16 = nullptr;
    float*  d_enc_f32 = nullptr;
    void*   d_cross_k = nullptr;
    void*   d_cross_v = nullptr;

    // Fixed decoder GPU buffers
    C2DecState* d_dec_state = nullptr;
    int*    d_prefix_ids = nullptr;
    int*    d_out_tok = nullptr;
    void*   d_self_k = nullptr;
    void*   d_self_v = nullptr;
    float*  d_dec_x = nullptr;
    float*  d_dec_norm = nullptr;
    float*  d_dec_qkv = nullptr;
    float*  d_dec_q = nullptr;
    float*  d_dec_attn = nullptr;
    float*  d_dec_ff = nullptr;
    float*  d_dec_logits = nullptr;
    float*  d_tg_mval = nullptr;
    float*  d_attn_part = nullptr;
    void*   d_arrivals = nullptr;
    int*    d_tg_midx = nullptr;

    // Pinned host staging for zero-overhead small syncs
    C2DecState* h_dec_state_pin = nullptr;
    int*        h_out_tok_pin = nullptr;

    // Encoder graph warmup tracker
    std::unordered_map<uint64_t, int> enc_seen;

    void free_workspaces() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_audio); cf(d_mel_in); cf(d_mel_raw); cf(d_mel_norm);
        cf(d_sub_a); cf(d_sub_b);
        cf(d_res); cf(d_xnorm); cf(d_ff); cf(d_ff_act);
        cf(d_attn_out); cf(d_conv_dw);
        cf(d_qh); cf(d_kh); cf(d_vh);
        cf(d_enc_f16); cf(d_enc_f32);
        cf(d_cross_k); cf(d_cross_v);
        cf(d_self_k); cf(d_self_v);
        cf(d_dec_state); cf(d_prefix_ids); cf(d_out_tok);
        cf(d_dec_x); cf(d_dec_norm); cf(d_dec_qkv); cf(d_dec_q); cf(d_dec_attn); cf(d_dec_ff);
        cf(d_dec_logits); cf(d_tg_mval); cf(d_tg_midx); cf(d_attn_part); cf(d_arrivals);
        if (h_dec_state_pin) { cudaFreeHost(h_dec_state_pin); h_dec_state_pin = nullptr; }
        if (h_out_tok_pin)   { cudaFreeHost(h_out_tok_pin);   h_out_tok_pin = nullptr; }
    }

    void free_bf12() {
        tfcuda::free_bf12_matrix(dec_embed.bf12);
        for (int l = 0; l < kDecLayers; ++l) {
            tfcuda::free_bf12_matrix(dec_layers[l].sqkv.bf12);
            tfcuda::free_bf12_matrix(dec_layers[l].so.bf12);
            tfcuda::free_bf12_matrix(dec_layers[l].xq.bf12);
            tfcuda::free_bf12_matrix(dec_layers[l].xo.bf12);
            tfcuda::free_bf12_matrix(dec_layers[l].gu.bf12);
            tfcuda::free_bf12_matrix(dec_layers[l].d.bf12);
        }
        bf12_built = false;
    }

    bool build_all_bf12() {
        auto build_one = [&](const std::string& base, int N, int K, DecMatPtrs& m) -> bool {
            const uint16_t* hptr = static_cast<const uint16_t*>(weights.host(base + ".f16"));
            if (!hptr) return false;
            return tfcuda::build_bf12_from_fp16(ctx, hptr, N, K, m.bf12);
        };
        if (!build_one("dec.embed", kVocab, kDecD, dec_embed)) return false;
        for (int l = 0; l < kDecLayers; ++l) {
            std::string p = "D" + std::to_string(l) + ".";
            auto& DL = dec_layers[l];
            if (!build_one(p + "sqkv", 2048, kDecD, DL.sqkv)) return false;
            if (!build_one(p + "so",   kDecD, kDecD, DL.so)) return false;
            if (!build_one(p + "xq",   kDecD, kDecD, DL.xq)) return false;
            if (!build_one(p + "xo",   kDecD, kDecD, DL.xo)) return false;
            if (!build_one(p + "gu",   2 * kDecFfn, kDecD, DL.gu)) return false;
            if (!build_one(p + "d",    kDecD, kDecFfn, DL.d)) return false;
        }
        bf12_built = true;
        return true;
    }

    bool allocate_decoder_buffers() {
        auto allocate = [&](auto*& target, size_t bytes) {
            return check_cuda(cudaMalloc(&target, bytes), "decoder allocation");
        };
        return allocate(d_dec_state, sizeof(C2DecState)) &&
               allocate(d_prefix_ids, 512 * sizeof(int)) &&
               allocate(d_out_tok, 4096 * sizeof(int)) &&
               allocate(d_dec_x, (size_t)kPromptRows * kDecD * sizeof(float)) &&
               allocate(d_dec_norm, (size_t)kPromptRows * kDecD * sizeof(float)) &&
               allocate(d_dec_qkv, (size_t)kPromptRows * 2048 * sizeof(float)) &&
               allocate(d_dec_q, (size_t)kPromptRows * kDecD * sizeof(float)) &&
               allocate(d_dec_attn, (size_t)kPromptRows * kDecD * sizeof(float)) &&
               allocate(d_dec_ff, (size_t)kPromptRows * kDecFfn * sizeof(float)) &&
               allocate(d_dec_logits, kVocab * sizeof(float)) &&
               allocate(d_tg_mval, 1024 * sizeof(float)) &&
               allocate(d_tg_midx, 1024 * sizeof(int)) &&
               allocate(d_arrivals, (size_t)kPromptRows * kDecNH * sizeof(unsigned)) &&
               check_cuda(cudaMemsetAsync(d_arrivals, 0, (size_t)kPromptRows * kDecNH * sizeof(unsigned), ctx.stream), "decoder setup") &&
               check_cuda(cudaMallocHost(&h_dec_state_pin, sizeof(C2DecState)), "pinned decoder state allocation") &&
               check_cuda(cudaMallocHost(&h_out_tok_pin, 4096 * sizeof(int)), "pinned token allocation");
    }

    // Lays the decoder's FP16 matrices out for c2_dec_project, in place, in 12 bits where those hold them.
    bool tile_decoder() {
        const size_t scratch_bytes = (size_t)2 * kDecFfn * kDecD * 2;
        void* scratch = nullptr;
        cudaError_t err = cudaMalloc(&scratch, scratch_bytes);
        auto tile = [&](DecMatPtrs& m, int N, int K, int order = 0) {
            if (err == cudaSuccess) err = tfcuda::pack12_in_place(ctx, {fn_dec_survey12, fn_dec_pack12}, m.f16, N, K, order, scratch, scratch_bytes, m.scale12);
            if (err != cudaSuccess || m.scale12 != 0.0f) return;
            if (order == 0) {
                err = tfcuda::retile_in_place(ctx, fn_dec_retile, m.f16, nullptr, N, K, 1, scratch, scratch_bytes);
                return;
            }
            err = cudaMemcpyAsync(scratch, m.f16, scratch_bytes, cudaMemcpyDeviceToDevice, ctx.stream);
            if (err == cudaSuccess) err = tfcuda::copy_tiles(ctx, fn_dec_retile, scratch, m.f16, nullptr, N, K, order);
        };
        tile(dec_embed, kVocab, kDecD);
        for (DecLayerPtrs& d : dec_layers) {
            tile(d.sqkv, 2048, kDecD);
            tile(d.so, kDecD, kDecD);
            tile(d.xq, kDecD, kDecD);
            tile(d.xo, kDecD, kDecD);
            tile(d.gu, 2 * kDecFfn, kDecD, 2);
            tile(d.d, kDecD, kDecFfn);
        }
        if (err == cudaSuccess) err = cudaStreamSynchronize(ctx.stream);
        if (scratch) cudaFree(scratch);
        return check_cuda(err, "decoder weight layout");
    }

    bool ensure_capacity(int n_samples, int t_mel, int t_enc, int need_dec_len = 0) {
        bool reallocated = false;
        auto realloc_buf = [&](auto*& p, size_t bytes) -> bool {
            auto* next = p;
            if (!check_cuda(cudaMalloc(&next, bytes), "workspace allocation")) return false;
            if (!reallocated) {
                // Invalidate captured pointers before releasing any of them, even on partial growth.
                tfcuda::graph_clear(ctx);
                enc_seen.clear();
                reallocated = true;
            }
            if (p) cudaFree(p);
            p = next;
            return true;
        };

        // A partially grown group is still usable at its old capacity.
        if (n_samples > cap_samples) {
            const int samples = std::max(n_samples, std::max(16000 * 35, cap_samples * 2));
            if (!realloc_buf(d_audio, (size_t)samples * sizeof(float))) return false;
            cap_samples = samples;
        }
        if (t_mel > cap_t_mel) {
            const int frames = std::max(t_mel, std::max(3500, cap_t_mel * 2));
            int t1 = (frames - 1) / 2 + 1;
            if (!realloc_buf(d_mel_in,   (size_t)frames * 128 * sizeof(float))) return false;
            if (!realloc_buf(d_mel_raw,  (size_t)frames * 128 * sizeof(float))) return false;
            if (!realloc_buf(d_mel_norm, (size_t)frames * 128 * sizeof(float))) return false;
            if (!realloc_buf(d_sub_a,    (size_t)t1 * 64 * 256 * 2)) return false;
            if (!realloc_buf(d_sub_b,    (size_t)t1 * 32 * 256 * 2)) return false;
            cap_t_mel = frames;
        }
        if (t_enc > cap_t_enc) {
            const int encoded = std::max(t_enc, std::max(512, cap_t_enc * 2));
            size_t T = (size_t)encoded;
            if (!realloc_buf(d_res,      T * kEncD * 4)) return false;
            if (!realloc_buf(d_xnorm,    T * kEncD * 2)) return false;
            if (!realloc_buf(d_ff,       T * (2 * kEncFfn) * 2)) return false;
            if (!realloc_buf(d_ff_act,   T * kEncFfn * 2)) return false;
            if (!realloc_buf(d_attn_out, T * kEncD * 2)) return false;
            if (!realloc_buf(d_conv_dw,  T * kEncD * 2)) return false;
            if (!realloc_buf(d_qh,       (size_t)kEncH * T * kEncDh * 2)) return false;
            if (!realloc_buf(d_kh,       (size_t)kEncH * T * kEncDh * 2)) return false;
            if (!realloc_buf(d_vh,       (size_t)kEncH * T * kEncDh * 2)) return false;
            if (!realloc_buf(d_enc_f16,  T * kEncD * 2)) return false;
            if (!realloc_buf(d_enc_f32,  T * kEncD * 4)) return false;
            if (!realloc_buf(d_cross_k,  (size_t)kDecLayers * kDecNH * T * kDecDh * 2)) return false;
            if (!realloc_buf(d_cross_v,  (size_t)kDecLayers * kDecNH * T * kDecDh * 2)) return false;
            const int splits = std::max(key_blocks(4096), key_blocks(encoded));  // of the self- and the cross-attention
            if (!realloc_buf(d_attn_part, (size_t)kPromptRows * kDecNH * splits * (kDecDh + 2) * sizeof(float))) return false;
            cap_t_enc = encoded;
        }
        if (need_dec_len > cap_dec_len) {
            const int tokens = std::min(4096, std::max(need_dec_len, std::max(1024, cap_dec_len * 2)));
            if (!realloc_buf(d_self_k, (size_t)kDecLayers * kDecNKV * tokens * kDecDh * 2)) return false;
            if (!realloc_buf(d_self_v, (size_t)kDecLayers * kDecNKV * tokens * kDecDh * 2)) return false;
            cap_dec_len = tokens;
        }
        return true;
    }

    // Issue all encoder kernels + cuBLASLt GEMMs onto ctx.stream (100% CUDA-Graph capture safe!)
    bool emit_encoder_ops(
        bool from_audio, int n_samples, int t_mel, int t3,
        int max_layer, bool run_cross_kv, bool write_f32_out)
    {
        int t1 = (t_mel - 1) / 2 + 1;
        int t2 = (t1 - 1) / 2 + 1;
        float* mel_src = from_audio ? d_mel_norm : d_mel_in;

        if (from_audio) {
            C2MelParams mp{n_samples, t_mel, 400, 160, 128, 0.97f};
            void* a1[] = {&d_audio, &hann_win, &mel_fb, &d_mel_raw, &mp};
            if (!tfcuda::launch_kernel(ctx, fn_mel_stft, (unsigned)t_mel, 1, 1, 256, 1, 1, 0, a1)) return false;
            void* a2[] = {&d_mel_raw, &d_mel_norm, &mp};
            if (!tfcuda::launch_kernel(ctx, fn_mel_norm, 128, 1, 1, 256, 1, 1, 0, a2)) return false;
        }

        // Subsampling 8x
        {
            C2SubConvParams sp0{t_mel, 128, t1, 64, 256};
            void* a0[] = {&mel_src, &pre_c0_w, &pre_c0_b, &d_sub_a, &sp0};
            if (!tfcuda::launch_kernel(ctx, fn_sub_c0, 8, 16, (unsigned)t1, 32, 4, 1, 0, a0)) return false;

            C2SubConvParams sp1{t1, 64, t2, 32, 256};
            void* a1[] = {&d_sub_a, &pre_c2_w, &pre_c2_b, &d_sub_b, &sp1};
            if (!tfcuda::launch_kernel(ctx, fn_sub_dw, 8, 8, (unsigned)t2, 32, 4, 1, 0, a1)) return false;

            if (!tfcuda::lt_gemm(ctx, t2 * 32, 256, 256, false, true,
                                 CUDA_R_16F, d_sub_b, 256,
                                 CUDA_R_16F, pre_c3_w, 256,
                                 CUDA_R_16F, d_sub_a, 256)) return false;
            int m3 = t2 * 32, c256 = 256;
            void* ab3[] = {&d_sub_a, &pre_c3_b, &m3, &c256};
            if (!tfcuda::launch_kernel(ctx, fn_add_bias_silu, 1, (unsigned)((m3 + 3) / 4), 1, 64, 4, 1, 0, ab3)) return false;

            C2SubConvParams sp2{t2, 32, t3, 16, 256};
            void* a2[] = {&d_sub_a, &pre_c5_w, &pre_c5_b, &d_sub_b, &sp2};
            if (!tfcuda::launch_kernel(ctx, fn_sub_dw, 8, 4, (unsigned)t3, 32, 4, 1, 0, a2)) return false;

            if (!tfcuda::lt_gemm(ctx, t3 * 16, 256, 256, false, true,
                                 CUDA_R_16F, d_sub_b, 256,
                                 CUDA_R_16F, pre_c6_w, 256,
                                 CUDA_R_16F, d_sub_a, 256)) return false;
            int m6 = t3 * 16;
            void* ab6[] = {&d_sub_a, &pre_c6_b, &m6, &c256};
            if (!tfcuda::launch_kernel(ctx, fn_add_bias_silu, 1, (unsigned)((m6 + 3) / 4), 1, 64, 4, 1, 0, ab6)) return false;

            void* atr[] = {&d_sub_a, &d_ff, &sp2};
            if (!tfcuda::launch_kernel(ctx, fn_sub_tr, 8, 4, (unsigned)t3, 32, 4, 1, 0, atr)) return false;

            if (!tfcuda::lt_gemm(ctx, t3, kEncD, 4096, false, true,
                                 CUDA_R_16F, d_ff, 4096,
                                 CUDA_R_16F, pre_out_w, 4096,
                                 CUDA_R_32F, d_res, kEncD)) return false;
        }

        int n_run = std::min(max_layer, kEncLayers);
        if (n_run <= 0) {
            int d768 = kEncD;
            void* ab[] = {&d_res, &pre_out_b, &t3, &d768};
            return tfcuda::launch_kernel(ctx, fn_add_bias_f32, 3, (unsigned)((t3 + 3) / 4), 1, 64, 4, 1, 0, ab);
        }

        float attn_scale = 1.0f / sqrtf((float)kEncDh);
        float* null_f32 = nullptr;
        int d_ffn = kEncFfn;
        int d_enc = kEncD;

        for (int i = 0; i < n_run; ++i) {
            auto& L = enc_layers[i];
            void* prev_b = (i == 0) ? pre_out_b : enc_layers[i - 1].ff2_d_b;

            // Fused +prev_bias + RMSNorm(n_ff1) -> d_xnorm
            {
                void* a[] = {&d_res, &prev_b, &L.n_ff1, &d_xnorm, &null_f32, &t3, &enc_eps};
                if (!tfcuda::launch_kernel(ctx, fn_add_rms_768, (unsigned)t3, 1, 1, 64, 1, 1, 0, a)) return false;
            }
            // FFN1: gate+up -> SwiGLU+bias -> down (0.5*res + d_res)
            if (!tfcuda::lt_gemm(ctx, t3, 2 * kEncFfn, kEncD, false, true,
                                 CUDA_R_16F, d_xnorm, kEncD,
                                 CUDA_R_16F, L.ff1_gu_w, kEncD,
                                 CUDA_R_16F, d_ff, 2 * kEncFfn)) return false;
            {
                void* a[] = {&d_ff, &L.ff1_gu_b, &d_ff_act, &t3, &d_ffn};
                if (!tfcuda::launch_kernel(ctx, fn_swiglu_b, (unsigned)((kEncFfn / 4 + 63) / 64), (unsigned)((t3 + 1) / 2), 1, 64, 2, 1, 0, a)) return false;
            }
            if (!tfcuda::lt_gemm(ctx, t3, kEncD, kEncFfn, false, true,
                                 CUDA_R_16F, d_ff_act, kEncFfn,
                                 CUDA_R_16F, L.ff1_d_w, kEncFfn,
                                 CUDA_R_32F, d_res, kEncD, 0.5f, 1.0f)) return false;

            // Self-Attention: fused +ff1_d_b + RMSNorm(n_att) -> QKV -> QKNorm+RoPE -> TensorCore FlashAttn2 -> O-proj
            {
                void* a[] = {&d_res, &L.ff1_d_b, &L.n_att, &d_xnorm, &null_f32, &t3, &enc_eps};
                if (!tfcuda::launch_kernel(ctx, fn_add_rms_768, (unsigned)t3, 1, 1, 64, 1, 1, 0, a)) return false;
            }
            if (!tfcuda::lt_gemm(ctx, t3, 3 * kEncD, kEncD, false, true,
                                 CUDA_R_16F, d_xnorm, kEncD,
                                 CUDA_R_16F, L.att_qkv, kEncD,
                                 CUDA_R_16F, d_ff, 3 * kEncD)) return false;
            {
                void* a[] = {&d_ff, &L.att_qn, &L.att_kn, &enc_inv_freq, &d_qh, &d_kh, &d_vh, &t3, &enc_eps};
                if (!tfcuda::launch_kernel(ctx, fn_enc_qkv_rope, (unsigned)t3, kEncH, 1, kEncDh, 1, 1, 0, a)) return false;
            }
            {
                void* a[] = {&d_qh, &d_kh, &d_vh, &d_attn_out, &t3, &attn_scale};
                if (!tfcuda::launch_kernel(ctx, fn_flash_attn96, (unsigned)((t3 + 63) / 64), kEncH, 1, 128, 1, 1, 0, a)) return false;
            }
            if (!tfcuda::lt_gemm(ctx, t3, kEncD, kEncD, false, true,
                                 CUDA_R_16F, d_attn_out, kEncD,
                                 CUDA_R_16F, L.att_o_w, kEncD,
                                 CUDA_R_32F, d_res, kEncD, 1.0f, 1.0f)) return false;

            // Conv Module: fused +att_o_b + RMSNorm(n_conv) -> PW1 -> GLU+bias -> DWConv1d k=9 + SiLU -> PW2
            {
                void* a[] = {&d_res, &L.att_o_b, &L.n_conv, &d_xnorm, &null_f32, &t3, &enc_eps};
                if (!tfcuda::launch_kernel(ctx, fn_add_rms_768, (unsigned)t3, 1, 1, 64, 1, 1, 0, a)) return false;
            }
            if (!tfcuda::lt_gemm(ctx, t3, 2 * kEncD, kEncD, false, true,
                                 CUDA_R_16F, d_xnorm, kEncD,
                                 CUDA_R_16F, L.conv_pw1_w, kEncD,
                                 CUDA_R_16F, d_ff, 2 * kEncD)) return false;
            {
                void* a[] = {&d_ff, &L.conv_pw1_b, &d_attn_out, &t3, &d_enc};
                if (!tfcuda::launch_kernel(ctx, fn_glu_b, 3, (unsigned)((t3 + 1) / 2), 1, 64, 2, 1, 0, a)) return false;
            }
            {
                void* a[] = {&d_attn_out, &L.conv_dw_w, &L.conv_dw_b, &d_conv_dw, &t3, &d_enc};
                if (!tfcuda::launch_kernel(ctx, fn_dwconv, 12, (unsigned)((t3 + 1) / 2), 1, 64, 2, 1, 0, a)) return false;
            }
            if (!tfcuda::lt_gemm(ctx, t3, kEncD, kEncD, false, true,
                                 CUDA_R_16F, d_conv_dw, kEncD,
                                 CUDA_R_16F, L.conv_pw2_w, kEncD,
                                 CUDA_R_32F, d_res, kEncD, 1.0f, 1.0f)) return false;

            // FFN2: fused +conv_pw2_b + RMSNorm(n_ff2) -> gate+up -> SwiGLU+bias -> down (0.5*res + d_res)
            {
                void* a[] = {&d_res, &L.conv_pw2_b, &L.n_ff2, &d_xnorm, &null_f32, &t3, &enc_eps};
                if (!tfcuda::launch_kernel(ctx, fn_add_rms_768, (unsigned)t3, 1, 1, 64, 1, 1, 0, a)) return false;
            }
            if (!tfcuda::lt_gemm(ctx, t3, 2 * kEncFfn, kEncD, false, true,
                                 CUDA_R_16F, d_xnorm, kEncD,
                                 CUDA_R_16F, L.ff2_gu_w, kEncD,
                                 CUDA_R_16F, d_ff, 2 * kEncFfn)) return false;
            {
                void* a[] = {&d_ff, &L.ff2_gu_b, &d_ff_act, &t3, &d_ffn};
                if (!tfcuda::launch_kernel(ctx, fn_swiglu_b, (unsigned)((kEncFfn / 4 + 63) / 64), (unsigned)((t3 + 1) / 2), 1, 64, 2, 1, 0, a)) return false;
            }
            if (!tfcuda::lt_gemm(ctx, t3, kEncD, kEncFfn, false, true,
                                 CUDA_R_16F, d_ff_act, kEncFfn,
                                 CUDA_R_16F, L.ff2_d_w, kEncFfn,
                                 CUDA_R_32F, d_res, kEncD, 0.5f, 1.0f)) return false;
        }

        // Final bias + encoder final RMSNorm
        auto& Llast = enc_layers[n_run - 1];
        if (n_run == kEncLayers) {
            float* out_f32_ptr = write_f32_out ? d_enc_f32 : nullptr;
            void* a[] = {&d_res, &Llast.ff2_d_b, &enc_final_norm, &d_enc_f16, &out_f32_ptr, &t3, &enc_eps};
            if (!tfcuda::launch_kernel(ctx, fn_add_rms_768, (unsigned)t3, 1, 1, 64, 1, 1, 0, a)) return false;
        } else {
            int d768 = kEncD;
            void* ab[] = {&d_res, &Llast.ff2_d_b, &t3, &d768};
            if (!tfcuda::launch_kernel(ctx, fn_add_bias_f32, 3, (unsigned)((t3 + 3) / 4), 1, 64, 4, 1, 0, ab)) return false;
        }

        // Cross-KV precomputation across 4 decoder layers (folded encoder_bridge!)
        if (run_cross_kv && n_run == kEncLayers) {
            for (int l = 0; l < kDecLayers; ++l) {
                if (!tfcuda::lt_gemm(ctx, t3, 2048, kEncD, false, true,
                                     CUDA_R_16F, d_enc_f16, kEncD,
                                     CUDA_R_16F, dec_layers[l].xkv, kEncD,
                                     CUDA_R_16F, d_ff, 2048)) return false;
                void* a[] = {&d_ff, &dec_layers[l].xkn, &d_cross_k, &d_cross_v, &t3, &l, &dec_eps};
                if (!tfcuda::launch_kernel(ctx, fn_cross_kv_prep, (unsigned)t3, kDecNH, 1, kDecDh, 1, 1, 0, a)) return false;
            }
        }
        return true;
    }

    bool run_encoder(
        const float* audio, int n_samples,
        const float* mel_in, int t_mel_in,
        int& out_t_mel, int& out_t_enc,
        int max_layer, bool run_cross_kv, bool write_f32_out,
        bool use_graph, double* ms_enc = nullptr)
    {
        auto t0 = std::chrono::steady_clock::now();
        int t_mel = (audio != nullptr) ? (n_samples / 160) : t_mel_in;
        if (t_mel < 1) t_mel = 1;
        int t1 = (t_mel - 1) / 2 + 1;
        int t2 = (t1 - 1) / 2 + 1;
        int t3 = (t2 - 1) / 2 + 1;
        out_t_mel = t_mel;
        out_t_enc = t3;

        if (!ensure_capacity(audio ? n_samples : 0, t_mel, t3)) return false;

        if (audio != nullptr) {
            if (!copy_to_device(d_audio, audio, (size_t)n_samples * sizeof(float))) return false;
        } else if (!copy_to_device(d_mel_in, mel_in, (size_t)t_mel * 128 * sizeof(float))) {
            return false;
        }

        // Capture full encoder CUDA Graph on 2nd call to any shape (after 1st call warms cuBLASLt heuristics!)
        bool allow_graph = use_graph && (max_layer == kEncLayers) && !write_f32_out && (t3 <= 2048);
        uint64_t gkey = 0xC2E0000000000000ULL ^ ((uint64_t)(audio ? n_samples : t_mel) << 20)
                      ^ ((uint64_t)t3 << 4) ^ (audio ? 1ULL : 0ULL) ^ (run_cross_kv ? 2ULL : 0ULL);

        bool ok = true;
        if (allow_graph && tfcuda::graph_has(ctx, gkey)) {
            ok = tfcuda::graph_launch(ctx, gkey);
        } else if (allow_graph && enc_seen[gkey] >= 1) {
            tfcuda::graph_evict_if_over(ctx, 128);
            tfcuda::GraphCaptureGuard cap(ctx);  // aborts the capture on any failure below
            if (cap.begin()) {
                ok = emit_encoder_ops(audio != nullptr, n_samples, t_mel, t3, max_layer, run_cross_kv, write_f32_out);
                if (ok) ok = cap.end(gkey);
                if (ok) ok = tfcuda::graph_launch(ctx, gkey);
            } else {
                ok = emit_encoder_ops(audio != nullptr, n_samples, t_mel, t3, max_layer, run_cross_kv, write_f32_out);
            }
        } else {
            ok = emit_encoder_ops(audio != nullptr, n_samples, t_mel, t3, max_layer, run_cross_kv, write_f32_out);
            if (allow_graph) enc_seen[gkey] += 1;
        }

        if (!check_cuda(cudaStreamSynchronize(ctx.stream), "encoder synchronization")) return false;
        if (ms_enc) {
            *ms_enc = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        if (ok) tfcuda::flush_autotune_cache(ctx);
        return ok;
    }

    // The decoder over `r` and, if `choose`, the choice of the next token. The attention gets blocks for `self_keys` keys and
    // stops at the ones there are. Safe to capture: what changes from step to step is in d_dec_state.
    bool emit_decoder(int quant_mode, C2Rows r, int self_keys, int enc_len, bool choose) {
        const bool fp16 = quant_mode == 0;
        const unsigned rows = (unsigned)r.count;
        bool ok = true;
        auto launch = [&](CUfunction f, unsigned x, unsigned y, unsigned z, unsigned threads, void** a) {
            ok = ok && tfcuda::launch_kernel(ctx, f, x, y, z, threads, 1, 1, 0, a);
        };
        auto rms = [&](float* x, void* w, C2Rows of) {
            void* a[] = {&d_dec_state, &x, &w, &d_dec_norm, &of};
            launch(fn_dec_rms, (unsigned)of.count, 1, 1, 128, a);
        };
        auto project = [&](void* x, const DecMatPtrs& m, int N, int K, float* y, int epi) {
            C2Tiles w = m.tiles();
            void* a[] = {&d_dec_state, &x, &w, &y, &K, &epi, &r};
            launch(w.scale != 0.0f ? fn_dec_project12 : fn_dec_project, (unsigned)N / 16, (rows + 7) / 8, 1, (unsigned)K / 8, a);
        };
        // y = W norm(d_dec_x)
        auto normed = [&](void* w, const DecMatPtrs& m, int N) {
            if (fp16) { rms(d_dec_x, w, r); project(d_dec_norm, m, N, kDecD, d_dec_qkv, 0); return; }
            BF12Ptrs bf = m.bf_ptrs();
            void *q8 = m.q8, *s8 = m.s8, *a[] = {&d_dec_state, &d_dec_x, &w, &q8, &s8, &bf, &d_dec_qkv, &N};
            launch(fn_dec_gemv_rms1024, (unsigned)N / 4, 1, 1, 128, a);
        };
        // d_dec_x += W x
        auto add = [&](float* x, const DecMatPtrs& m, int K) {
            if (fp16) { project(x, m, kDecD, K, d_dec_x, 1); return; }
            BF12Ptrs bf = m.bf_ptrs();
            void *q8 = m.q8, *s8 = m.s8, *a[] = {&d_dec_state, &x, &q8, &s8, &bf, &d_dec_x, &K};
            launch(fn_dec_gemv_res, kDecD / 4, 1, 1, 128, a);
        };
        for (int l = 0; l < kDecLayers; ++l) {
            auto& D = dec_layers[l];
            void* none = nullptr;
            normed(D.n_in, D.sqkv, 2048);
            void* sh[] = {&d_dec_state, &d_dec_qkv, &D.sqn, &D.skn, &dec_inv_freq, &d_dec_q, &d_self_k, &d_self_v, &l, &r};
            launch(fn_dec_heads, kDecNH + kDecNKV, rows, 1, kDecDh, sh);
            void* sa[] = {&d_dec_state, &d_dec_q, &d_self_k, &d_self_v, &d_attn_part, &d_arrivals, &d_dec_attn, &l, &r};
            launch(fn_dec_self_attn, kDecNH, rows, (unsigned)key_blocks(self_keys), kAttnKeys, sa);
            add(d_dec_attn, D.so, kDecD);

            normed(D.n_x, D.xq, kDecD);
            void* xh[] = {&d_dec_state, &d_dec_qkv, &D.xqn, &none, &none, &d_dec_q, &none, &none, &l, &r};
            launch(fn_dec_heads, kDecNH, rows, 1, kDecDh, xh);
            void* xa[] = {&d_dec_state, &d_dec_q, &d_cross_k, &d_cross_v, &d_attn_part, &d_arrivals, &d_dec_attn, &l, &r};
            launch(rows == 1 ? fn_dec_cross_attn_b1 : fn_dec_cross_attn_b8, (unsigned)key_blocks(enc_len), kDecNH, (rows + 7) / 8, kAttnKeys, xa);
            add(d_dec_attn, D.xo, kDecD);

            if (fp16) {
                rms(d_dec_x, D.n_ff, r);
                project(d_dec_norm, D.gu, 2 * kDecFfn, kDecD, d_dec_ff, 2);
            } else {
                BF12Ptrs bf = D.gu.bf_ptrs();
                void* a[] = {&d_dec_state, &d_dec_x, &D.n_ff, &D.gu.q8, &D.gu.s8, &bf, &d_dec_ff};
                launch(fn_dec_gemv_rms_swiglu, kDecFfn / 4, 1, 1, 128, a);
            }
            add(d_dec_ff, D.d, kDecFfn);
        }
        if (!choose) return ok;
        C2Tiles embed = dec_embed.tiles();
        if (fp16) {
            rms(d_dec_x + (size_t)(r.count - 1) * kDecD, dec_final_norm, C2Rows{1, r.first});
            void* a[] = {&d_dec_state, &d_dec_norm, &embed, &d_tg_mval, &d_tg_midx, &d_dec_logits};
            launch(embed.scale != 0.0f ? fn_dec_head12 : fn_dec_head, kVocab / 16, 1, 1, 128, a);
        } else {
            BF12Ptrs bf = dec_embed.bf_ptrs();
            void* a[] = {&d_dec_state, &d_dec_x, &dec_final_norm, &dec_embed.q8, &dec_embed.s8, &bf, &d_tg_mval, &d_tg_midx, &d_dec_logits};
            launch(fn_dec_lm_head_max, kVocab / 16, 1, 1, 256, a);
        }
        void* a[] = {&d_dec_state, &d_tg_mval, &d_tg_midx, &d_prefix_ids, &embed, &d_dec_x, &d_out_tok};
        launch(fn_dec_argmax_embed, 1, 1, 1, 512, a);
        return ok;
    }

    bool embed_prompt(C2Rows r) {
        C2Tiles embed = dec_embed.tiles();
        void* a[] = {&d_prefix_ids, &embed, &d_dec_x, &r};
        return tfcuda::launch_kernel(ctx, fn_dec_init_embed, (unsigned)r.count, 1, 1, 512, 1, 1, 0, a);
    }

    // One step of the decoder from d_dec_state, from a CUDA Graph if `use_graph`.
    bool decode_step(int quant_mode, int self_keys, int enc_len, bool use_graph) {
        auto emit = [&] { return emit_decoder(quant_mode, C2Rows{1, -1}, self_keys, enc_len, true); };
        if (!use_graph) return emit();
        const uint64_t key = 0xC2D0000000000000ULL | (uint64_t)key_blocks(enc_len) << 16 | (uint64_t)key_blocks(self_keys) << 8 | (uint64_t)quant_mode;
        if (!tfcuda::graph_has(ctx, key)) {
            tfcuda::GraphCaptureGuard cap(ctx);  // never leaves ctx.stream stuck in capture
            if (!cap.begin()) return emit();
            if (!emit()) return false;
            if (!cap.end(key)) return emit();
        }
        return tfcuda::graph_launch(ctx, key);
    }

    bool check_cuda(cudaError_t status, const char* operation) {
        if (status == cudaSuccess) return true;
        ctx.last_error = std::string("Cohere CUDA ") + operation + " failed: " + cudaGetErrorString(status);
        return false;
    }

    bool copy_to_device(void* dst, const void* src, size_t bytes) {
        return check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, ctx.stream), "upload");
    }

    bool copy_to_host(void* dst, const void* src, size_t bytes) {
        cudaError_t status = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, ctx.stream);
        if (status == cudaSuccess) status = cudaStreamSynchronize(ctx.stream);
        return check_cuda(status, "readback");
    }

    bool read_decode_state() {
        if (!check_cuda(cudaMemcpyAsync(h_dec_state_pin, d_dec_state, sizeof(C2DecState), cudaMemcpyDeviceToHost, ctx.stream), "readback") ||
            !check_cuda(cudaStreamSynchronize(ctx.stream), "decoder")) return false;
        if (h_dec_state_pin->done < 0) {
            ctx.last_error = "invalid decoder token from Cohere ASR";
            return false;
        }
        return true;
    }

    int run_decoder(
        int enc_len,
        const int* prefix_ids, int n_prefix,
        int max_new, int quant_mode, bool use_graph,
        bool stop_after_first_logits,
        int* out_tok, int max_out,
        float* out_first_logits,
        double* ms_dec = nullptr)
    {
        auto t0 = std::chrono::steady_clock::now();
        if (n_prefix < 1 || n_prefix > 512) {  // d_prefix_ids holds 512 ids
            ctx.last_error = "prompt length " + std::to_string(n_prefix) + " is outside the decoder's 1..512 tokens";
            return -1;
        }
        if (!prefix_ids) { ctx.last_error = "Null prefix_ids"; return -1; }
        for (int i = 0; i < n_prefix; ++i) {  // ids index dec.embed rows on the GPU
            if (prefix_ids[i] < 0 || prefix_ids[i] >= kVocab) {
                ctx.last_error = "Prefix token id " + std::to_string(prefix_ids[i]) +
                                 " out of range [0, " + std::to_string(kVocab) + ")";
                return -1;
            }
        }
        if (quant_mode == 2 && !bf12_built) quant_mode = 0;

        int eff_max_new = std::min(max_new, std::min(max_out > 0 ? max_out : 4096, 4096));
        if (!stop_after_first_logits && eff_max_new <= 0) return 0;
        int need_len = std::min(4096, n_prefix + eff_max_new + 2);
        if (!ensure_capacity(0, 0, 0, need_len)) return -1;

        const bool whole_prompt = quant_mode == 0;  // the other formats take it a token at a time
        C2DecState st{};
        st.pos = whole_prompt ? n_prefix - 1 : 0;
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

        *h_dec_state_pin = st;
        if (!copy_to_device(d_prefix_ids, prefix_ids, (size_t)n_prefix * sizeof(int))) return -1;
        if (!copy_to_device(d_dec_state, h_dec_state_pin, sizeof(C2DecState))) return -1;

        int steps = st.max_pos;
        if (whole_prompt) {
            for (int first = 0; first < n_prefix; first += kPromptRows) {
                const C2Rows r{std::min(kPromptRows, n_prefix - first), first};
                if (!embed_prompt(r) || !emit_decoder(quant_mode, r, first + r.count, enc_len, first + r.count == n_prefix)) return -1;
            }
            steps -= n_prefix;
        } else if (!embed_prompt(C2Rows{1, 0})) {
            return -1;
        }
        if (stop_after_first_logits) steps = whole_prompt ? 0 : n_prefix;

        const cudaError_t err = tfcuda::run_batches(ctx, steps, [&] {
            if (!decode_step(quant_mode, st.max_pos + 1, enc_len, use_graph)) return cudaErrorLaunchFailure;
            return cudaMemcpyAsync(h_dec_state_pin, d_dec_state, sizeof(C2DecState), cudaMemcpyDeviceToHost, ctx.stream);
        }, [&] { return h_dec_state_pin->done != 0; });
        if (err != cudaSuccess) {
            if (ctx.last_error.empty()) check_cuda(err, "decoder");
            return -1;
        }
        if (!read_decode_state()) return -1;
        if (stop_after_first_logits) {
            if (out_first_logits && !copy_to_host(out_first_logits, d_dec_logits, (size_t)kVocab * sizeof(float))) return -1;
            if (ms_dec) *ms_dec = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }

        int n = std::min(h_dec_state_pin->n_emitted, max_out);
        if (n > 0 && out_tok != nullptr) {
            if (!copy_to_host(h_out_tok_pin, d_out_tok, (size_t)n * sizeof(int))) return -1;
            memcpy(out_tok, h_out_tok_pin, (size_t)n * sizeof(int));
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
void* tf_c2_create(const char* common_cuh_path, const char* cohere2_cuh_path, const char* tfw_path, int enable_bf12) {
    if (!tfw_path || tfw_path[0] == '\0') { g_last_err = "Invalid .tfw path"; return nullptr; }
    std::string common_path = (common_cuh_path && common_cuh_path[0])
        ? std::string(common_cuh_path)
        : tfcuda::resolve_shader_path("tf_cuda_common.cuh", "cohere2");
    std::string c2_path = (cohere2_cuh_path && cohere2_cuh_path[0])
        ? std::string(cohere2_cuh_path)
        : tfcuda::resolve_shader_path("tf_cohere2_cuda.cuh", "cohere2");
    if (common_path.empty() || c2_path.empty()) {
        g_last_err = "Failed to resolve Cohere2 CUDA shader paths";
        return nullptr;
    }

    auto* eng = new Cohere2CudaEngine();
    if (!tfcuda::init_context(eng->ctx, 0, 32)) {
        g_last_err = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }

    // Load weights (keep host mmap briefly if building BF12 2-plane + CSR escape list)
    if (!tfcuda::load_tfw_weights(eng->ctx, tfw_path, eng->weights, enable_bf12 != 0)) {
        g_last_err = eng->ctx.last_error;
        tfcuda::destroy_context(eng->ctx);
        delete eng;
        return nullptr;
    }

    std::string s_common, s_c2;
    if (!tfcuda::read_text_file(common_path, s_common) || !tfcuda::read_text_file(c2_path, s_c2)) {
        g_last_err = "Failed to read CUDA kernel headers";
        tfcuda::free_tfw_weights(eng->weights);
        tfcuda::destroy_context(eng->ctx);
        delete eng;
        return nullptr;
    }
    auto strip_po = [](std::string s) {
        const std::string tok = "#pragma once";
        size_t p = 0;
        while ((p = s.find(tok, p)) != std::string::npos) s.replace(p, tok.size(), "// pragma once");
        return s;
    };
    std::string full_src = strip_po(s_common) + "\n" + strip_po(s_c2);
    eng->mod = tfcuda::compile_or_load_module(
        eng->ctx, "tf_cohere2", full_src, {}, /*use_fast_math=*/true, &eng->cubin_path);
    if (!eng->mod) {
        g_last_err = eng->ctx.last_error;
        tfcuda::free_tfw_weights(eng->weights);
        tfcuda::destroy_context(eng->ctx);
        delete eng;
        return nullptr;
    }

    eng->enc_eps = (float)eng->weights.get_float("enc_rms_eps", 2.44140625e-10);
    eng->dec_eps = (float)eng->weights.get_float("dec_rms_eps", 2.44140625e-10);
    eng->eos_token_id = (int)eng->weights.get_int("eos_token_id", 3);

    // Required tensors record the first missing key (create fails); Popt = quant variants.
    std::string missing_key;
    auto P = [&](const std::string& k) {
        void* p = eng->weights.ptr(k);
        if (!p && missing_key.empty()) missing_key = k;
        return p;
    };
    auto Popt = [&](const std::string& k) { return eng->weights.ptr(k); };
    eng->mel_fb       = P("mel_fb");
    eng->hann_win     = P("hann_win");
    eng->enc_inv_freq = P("enc.inv_freq");
    eng->dec_inv_freq = P("dec.inv_freq");
    eng->pre_c0_w = P("pre.conv0.w"); eng->pre_c0_b = P("pre.conv0.b");
    eng->pre_c2_w = P("pre.conv2.w"); eng->pre_c2_b = P("pre.conv2.b");
    eng->pre_c3_w = P("pre.conv3.w"); eng->pre_c3_b = P("pre.conv3.b");
    eng->pre_c5_w = P("pre.conv5.w"); eng->pre_c5_b = P("pre.conv5.b");
    eng->pre_c6_w = P("pre.conv6.w"); eng->pre_c6_b = P("pre.conv6.b");
    eng->pre_out_w = P("pre.out.w");  eng->pre_out_b = P("pre.out.b");

    for (int i = 0; i < kEncLayers; ++i) {
        std::string p = "E" + std::to_string(i) + ".";
        auto& L = eng->enc_layers[i];
        L.n_ff1 = P(p + "n_ff1"); L.n_att = P(p + "n_att");
        L.n_conv = P(p + "n_conv"); L.n_ff2 = P(p + "n_ff2");
        L.ff1_gu_w = P(p + "ff1.gu_w"); L.ff1_gu_b = P(p + "ff1.gu_b");
        L.ff1_d_w  = P(p + "ff1.d_w");  L.ff1_d_b  = P(p + "ff1.d_b");
        L.att_qkv  = P(p + "att.qkv");  L.att_qn   = P(p + "att.qn"); L.att_kn = P(p + "att.kn");
        L.att_o_w  = P(p + "att.o_w");  L.att_o_b  = P(p + "att.o_b");
        L.conv_pw1_w = P(p + "conv.pw1_w"); L.conv_pw1_b = P(p + "conv.pw1_b");
        L.conv_dw_w  = P(p + "conv.dw_w");  L.conv_dw_b  = P(p + "conv.dw_b");
        L.conv_pw2_w = P(p + "conv.pw2_w"); L.conv_pw2_b = P(p + "conv.pw2_b");
        L.ff2_gu_w = P(p + "ff2.gu_w"); L.ff2_gu_b = P(p + "ff2.gu_b");
        L.ff2_d_w  = P(p + "ff2.d_w");  L.ff2_d_b  = P(p + "ff2.d_b");
    }
    eng->enc_final_norm = P("enc.final_norm");
    eng->dec_final_norm = P("dec.final_norm");

    auto dm = [&](const std::string& base) {
        DecMatPtrs m{};
        m.f16 = P(base + ".f16");
        m.q8  = Popt(base + ".q8");
        m.s8  = Popt(base + ".s8");
        return m;
    };
    eng->dec_embed = dm("dec.embed");
    for (int i = 0; i < kDecLayers; ++i) {
        std::string p = "D" + std::to_string(i) + ".";
        auto& DL = eng->dec_layers[i];
        DL.n_in = P(p + "n_in"); DL.n_x = P(p + "n_x"); DL.n_ff = P(p + "n_ff");
        DL.sqn = P(p + "sqn"); DL.skn = P(p + "skn"); DL.xqn = P(p + "xqn"); DL.xkn = P(p + "xkn");
        DL.xkv = P(p + "xkv");
        DL.sqkv = dm(p + "sqkv"); DL.so = dm(p + "so");
        DL.xq = dm(p + "xq"); DL.xo = dm(p + "xo");
        DL.gu = dm(p + "gu"); DL.d = dm(p + "d");
    }

    if (enable_bf12) {
        if (!eng->build_all_bf12()) {
            g_last_err = eng->ctx.last_error;
            tfcuda::free_tfw_weights(eng->weights);
            tfcuda::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }
        tfcuda::release_host_mmap(eng->weights);
    }

    auto K = [&](const char* name) { return tfcuda::get_kernel(eng->ctx, eng->mod, name); };
    eng->fn_mel_stft          = K("c2_mel_stft");
    eng->fn_mel_norm          = K("c2_mel_norm");
    eng->fn_sub_c0            = K("c2_sub_conv0_silu");
    eng->fn_sub_dw            = K("c2_sub_dw");
    eng->fn_add_bias_silu     = K("c2_add_bias_silu_f16");
    eng->fn_sub_tr            = K("c2_sub_transpose");
    eng->fn_add_bias_f32      = K("c2_add_bias_f32");
    eng->fn_add_rms_768       = K("c2_add_bias_rmsnorm_768");
    eng->fn_swiglu_b          = K("c2_swiglu_bias_f16");
    eng->fn_glu_b             = K("c2_glu_bias_f16");
    eng->fn_dwconv            = K("c2_dwconv1d_k9_silu");
    eng->fn_enc_qkv_rope      = K("c2_enc_qkv_qknorm_rope");
    eng->fn_flash_attn96      = K("c2_enc_flash_attn_96");
    eng->fn_cross_kv_prep     = K("c2_cross_kv_prep");
    eng->fn_dec_init_embed    = K("c2_dec_init_embed");
    eng->fn_dec_gemv_rms1024  = K("c2_dec_gemv_rms_k1024");
    eng->fn_dec_gemv_res      = K("c2_dec_gemv_res");
    eng->fn_dec_gemv_rms_swiglu = K("c2_dec_gemv_rms_swiglu");
    eng->fn_dec_lm_head_max   = K("c2_dec_lm_head_max");
    eng->fn_dec_self_attn      = K("c2_dec_self_attn");
    eng->fn_dec_cross_attn_b1  = K("c2_dec_cross_attn_b1");
    eng->fn_dec_cross_attn_b8  = K("c2_dec_cross_attn_b8");
    eng->fn_dec_retile         = K("c2_dec_retile");
    eng->fn_dec_rms            = K("c2_dec_rms");
    eng->fn_dec_survey12       = K("c2_dec_survey12");
    eng->fn_dec_pack12         = K("c2_dec_pack12");
    eng->fn_dec_project        = K("c2_dec_project");
    eng->fn_dec_project12      = K("c2_dec_project12");
    eng->fn_dec_head           = K("c2_dec_head");
    eng->fn_dec_head12         = K("c2_dec_head12");
    eng->fn_dec_heads          = K("c2_dec_heads");
    eng->fn_dec_argmax_embed   = K("c2_dec_argmax_embed_step");

    if (!eng->fn_mel_stft || !eng->fn_flash_attn96 || !eng->fn_dec_cross_attn_b1 || !eng->fn_dec_cross_attn_b8 ||
        !eng->fn_dec_retile || !eng->fn_dec_rms || !eng->fn_dec_survey12 || !eng->fn_dec_pack12 ||
        !eng->fn_dec_project || !eng->fn_dec_project12 || !eng->fn_dec_head || !eng->fn_dec_head12 || !eng->fn_dec_heads ||
        !eng->fn_dec_argmax_embed) {
        g_last_err = eng->ctx.last_error;
        eng->free_bf12();
        tfcuda::free_tfw_weights(eng->weights);
        tfcuda::destroy_context(eng->ctx);
        delete eng;
        return nullptr;
    }

    // Pre-allocate standard 35s workspace and release partial allocations on failure.
    if (!eng->allocate_decoder_buffers() || !eng->ensure_capacity(16000 * 35, 3500, 440, 1024)) {
        g_last_err = eng->ctx.last_error;
        tf_c2_destroy(eng);
        return nullptr;
    }
    if (!missing_key.empty()) {
        g_last_err = "Missing required tensor in .tfw.json: " + missing_key;
        tf_c2_destroy(eng);
        return nullptr;
    }
    if (!eng->tile_decoder()) {
        g_last_err = eng->ctx.last_error;
        tf_c2_destroy(eng);
        return nullptr;
    }
    return eng;
}

void tf_c2_destroy(void* handle) {
    if (!handle) return;
    auto* eng = static_cast<Cohere2CudaEngine*>(handle);
    eng->free_workspaces();
    eng->free_bf12();
    tfcuda::free_tfw_weights(eng->weights);
    tfcuda::destroy_context(eng->ctx);
    delete eng;
}

const char* tf_c2_device_name(void* handle) {
    return handle ? static_cast<Cohere2CudaEngine*>(handle)->ctx.device_name.c_str() : "";
}

const char* tf_c2_cubin_path(void* handle) {
    return handle ? static_cast<Cohere2CudaEngine*>(handle)->cubin_path.c_str() : "";
}

int tf_c2_audit_kernels(void* handle, char* out_json, int max_len) {
    if (!handle || !out_json || max_len <= 0) return -1;
    TFCUDA_GUARD_CALL(static_cast<Cohere2CudaEngine*>(handle), g_last_err, -1)
    auto* eng = static_cast<Cohere2CudaEngine*>(handle);
    std::pair<const char*, CUfunction> list[] = {
        {"c2_mel_stft", eng->fn_mel_stft},
        {"c2_add_bias_rmsnorm_768", eng->fn_add_rms_768},
        {"c2_enc_qkv_qknorm_rope", eng->fn_enc_qkv_rope},
        {"c2_enc_flash_attn_96", eng->fn_flash_attn96},
        {"c2_dec_gemv_rms_k1024", eng->fn_dec_gemv_rms1024},
        {"c2_dec_gemv_res", eng->fn_dec_gemv_res},
        {"c2_dec_gemv_rms_swiglu", eng->fn_dec_gemv_rms_swiglu},
        {"c2_dec_lm_head_max", eng->fn_dec_lm_head_max},
        {"c2_dec_self_attn", eng->fn_dec_self_attn},
        {"c2_dec_rms", eng->fn_dec_rms},
        {"c2_dec_project", eng->fn_dec_project},
        {"c2_dec_project12", eng->fn_dec_project12},
        {"c2_dec_head", eng->fn_dec_head},
        {"c2_dec_head12", eng->fn_dec_head12},
        {"c2_dec_heads", eng->fn_dec_heads},
        {"c2_dec_cross_attn_b1", eng->fn_dec_cross_attn_b1},
        {"c2_dec_cross_attn_b8", eng->fn_dec_cross_attn_b8},
        {"c2_dec_argmax_embed_step", eng->fn_dec_argmax_embed},
    };
    std::ostringstream ss;
    ss << "{";
    int max_local = 0;
    for (size_t i = 0; i < sizeof(list) / sizeof(list[0]); ++i) {
        tfcuda::KernelResourceInfo info{};
        tfcuda::audit_kernel(list[i].second, list[i].first, info);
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

int tf_c2_bf12_stats(void* handle, int* out_total_esc, size_t* out_total_bytes) {
    if (!handle) return -1;
    auto* eng = static_cast<Cohere2CudaEngine*>(handle);
    if (!eng->bf12_built) return 0;
    int esc = eng->dec_embed.bf12.nnz_esc;
    size_t bytes = eng->dec_embed.bf12.total_bytes;
    for (int l = 0; l < kDecLayers; ++l) {
        const auto& DL = eng->dec_layers[l];
        esc += DL.sqkv.bf12.nnz_esc + DL.so.bf12.nnz_esc + DL.xq.bf12.nnz_esc
             + DL.xo.bf12.nnz_esc + DL.gu.bf12.nnz_esc + DL.d.bf12.nnz_esc;
        bytes += DL.sqkv.bf12.total_bytes + DL.so.bf12.total_bytes + DL.xq.bf12.total_bytes
               + DL.xo.bf12.total_bytes + DL.gu.bf12.total_bytes + DL.d.bf12.total_bytes;
    }
    if (out_total_esc) *out_total_esc = esc;
    if (out_total_bytes) *out_total_bytes = bytes;
    return 1;
}

int tf_c2_transcribe(
    void* handle,
    const float* audio, int n_samples,
    const int* prefix_ids, int n_prefix,
    int max_new, int dec_quant_mode, int use_graph,
    int* out_tok, int max_out,
    double* out_ms_enc, double* out_ms_dec)
{
    if (!handle) { g_last_err = "null handle"; return -1; }
    TFCUDA_GUARD_CALL(static_cast<Cohere2CudaEngine*>(handle), g_last_err, -1)
    auto* eng = static_cast<Cohere2CudaEngine*>(handle);
    int t_mel = 0, t_enc = 0;
    if (!eng->run_encoder(audio, n_samples, nullptr, 0, t_mel, t_enc, kEncLayers, true, false, use_graph != 0, out_ms_enc)) {
        g_last_err = eng->ctx.last_error;
        return -1;
    }
    int n_out = eng->run_decoder(t_enc, prefix_ids, n_prefix, max_new, dec_quant_mode, use_graph != 0, false, out_tok, max_out, nullptr, out_ms_dec);
    if (n_out < 0) g_last_err = eng->ctx.last_error;
    return n_out;
}

int tf_c2_transcribe_features(
    void* handle,
    const float* mel_features, int t_mel,
    const int* prefix_ids, int n_prefix,
    int max_new, int dec_quant_mode, int use_graph,
    int* out_tok, int max_out,
    double* out_ms_enc, double* out_ms_dec)
{
    if (!handle) { g_last_err = "null handle"; return -1; }
    TFCUDA_GUARD_CALL(static_cast<Cohere2CudaEngine*>(handle), g_last_err, -1)
    auto* eng = static_cast<Cohere2CudaEngine*>(handle);
    int tm = 0, t_enc = 0;
    if (!eng->run_encoder(nullptr, 0, mel_features, t_mel, tm, t_enc, kEncLayers, true, false, use_graph != 0, out_ms_enc)) {
        g_last_err = eng->ctx.last_error;
        return -1;
    }
    int n_out = eng->run_decoder(t_enc, prefix_ids, n_prefix, max_new, dec_quant_mode, use_graph != 0, false, out_tok, max_out, nullptr, out_ms_dec);
    if (n_out < 0) g_last_err = eng->ctx.last_error;
    return n_out;
}

void tf_c2_debug_stages(
    void* handle,
    const float* audio, int n_samples,
    const int* prefix_ids, int n_prefix,
    int max_layer, int dec_quant_mode,
    float* out_mel, int* out_t_mel,
    float* out_enc, int* out_t_enc,
    float* out_first_logits)
{
    g_last_err.clear();
    if (out_t_mel) *out_t_mel = 0;
    if (out_t_enc) *out_t_enc = 0;
    if (!handle) { g_last_err = "null handle"; return; }
    TFCUDA_GUARD_CALL(static_cast<Cohere2CudaEngine*>(handle), g_last_err, )
    auto* eng = static_cast<Cohere2CudaEngine*>(handle);
    eng->ctx.last_error.clear();
    int t_mel = 0, t_enc = 0;
    bool need_dec = (out_first_logits != nullptr && max_layer == kEncLayers);
    if (!eng->run_encoder(audio, n_samples, nullptr, 0, t_mel, t_enc, max_layer, need_dec, true, false, nullptr)) {
        g_last_err = eng->ctx.last_error.empty() ? "Cohere CUDA encoder failed" : eng->ctx.last_error;
        return;
    }
    float* src = (max_layer == kEncLayers) ? eng->d_enc_f32 : eng->d_res;
    if ((out_mel && !eng->copy_to_host(out_mel, eng->d_mel_norm, (size_t)t_mel * 128 * sizeof(float))) ||
        (out_enc && !eng->copy_to_host(out_enc, src, (size_t)t_enc * kEncD * sizeof(float)))) {
        g_last_err = eng->ctx.last_error;
        return;
    }
    if (need_dec && eng->run_decoder(t_enc, prefix_ids, n_prefix, 1, dec_quant_mode, false, true,
                                     nullptr, 0, out_first_logits, nullptr) < 0) {
        g_last_err = eng->ctx.last_error.empty() ? "Cohere CUDA decoder failed" : eng->ctx.last_error;
        return;
    }
    if (out_t_mel) *out_t_mel = t_mel;
    if (out_t_enc) *out_t_enc = t_enc;
}

} // extern "C"
