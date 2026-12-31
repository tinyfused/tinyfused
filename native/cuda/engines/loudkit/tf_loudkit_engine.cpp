// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA LoudKit & Chatterbox Unified Engine (C++17 + NVRTC + cuBLASLt + CUDA Graphs)
// Covers:
//   - loudreader/loudr-1 (16L GQA4, single decode, K=2 single_path CFM, HiFT FP32)
//   - loudreader/loudr-1-turbo (16L + fusion_mtp2 head2/fuse, K=1 CFM, HiFT FP32)
//   - ResembleAI/chatterbox English & Multilingual (30L MHA16, B=2 CFG, K=10 CFG CFM, HiFT FP32)
//
// Zero PyTorch / ONNX Runtime / TensorRT / cuDNN / cuFFT dependencies.
#include "tf_cuda_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

static thread_local std::string g_last_err;

static inline unsigned int div_up(int a, int b) {
    return (a <= 0) ? 0u : (unsigned int)((a + b - 1) / b);
}

static inline double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static inline void free_dev(void*& p) {
    if (p) {
        cudaFree(p);
        p = nullptr;
    }
}

static inline bool alloc_dev(void*& p, size_t bytes, std::string& err) {
    free_dev(p);
    if (bytes == 0) return true;
    cudaError_t ce = cudaMalloc(&p, bytes);
    if (ce != cudaSuccess) {
        err = std::string("cudaMalloc(") + std::to_string(bytes) + ") failed: " + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

// Must match LkT3State in tf_loudkit_cuda.cuh byte-for-byte!
struct LkT3StateHost {
    int step;
    int pair_idx;
    int kv_pos;
    int speech_pos;
    int max_new_tokens;
    int eos_floor;
    int stop_token;
    int done;
    int valid_second;
    int cur_tok_a;
    int cur_tok_b;
    int n_out;
    int peak_at;
    int use_min_p;
    int observe_eos;
    int greedy;
    int cfg_batch;
    float cfg_weight;
    int reading;
    uint64_t seed;
    double peak_prob;
    double temperature;
    double rep_penalty;
    double min_p_log;
    const float* draws;
    int draw_rows;
};

struct Q8Mat {
    void* d_q = nullptr; // int8_t [N, K]
    void* d_s = nullptr; // __half [N, K/32]
    int N = 0;
    int K = 0;
};

struct T3LayerW {
    const void* in_ln = nullptr;
    const void* post_ln = nullptr;
    const void* qkv_w = nullptr;
    const void* o_w = nullptr;
    const void* gate_up_w = nullptr;
    const void* down_w = nullptr;
    uint64_t qkv_off = 0;
    uint64_t o_off = 0;
    uint64_t gu_off = 0;
    uint64_t down_off = 0;
    int bf12_qkv = -1;
    int bf12_o = -1;
    int bf12_gu = -1;
    int bf12_down = -1;
    Q8Mat q8_qkv{};
    Q8Mat q8_o{};
    Q8Mat q8_gu{};
    Q8Mat q8_down{};
};

struct FlowEncBlockW {
    const void* norm_mha_w = nullptr;
    const void* norm_mha_b = nullptr;
    const void* qkv_w = nullptr;
    const void* qkv_b = nullptr;
    const void* pos_w = nullptr;
    const void* pos_u = nullptr;
    const void* pos_v = nullptr;
    const void* out_w = nullptr;
    const void* out_b = nullptr;
    const void* norm_ff_w = nullptr;
    const void* norm_ff_b = nullptr;
    const void* ff1_w = nullptr;
    const void* ff1_b = nullptr;
    const void* ff2_w = nullptr;
    const void* ff2_b = nullptr;
};

struct FlowEstTfW {
    const void* n1_w = nullptr;
    const void* n1_b = nullptr;
    const void* qkv_w = nullptr;
    const void* out_w = nullptr;
    const void* out_b = nullptr;
    const void* n3_w = nullptr;
    const void* n3_b = nullptr;
    const void* ff1_w = nullptr;
    const void* ff1_b = nullptr;
    const void* ff2_w = nullptr;
    const void* ff2_b = nullptr;
};

struct FlowEstStageW {
    int c_in = 256;
    bool has_tail = false;
    const void* b1_c_w = nullptr;
    const void* b1_c_b = nullptr;
    const void* b1_ln_w = nullptr;
    const void* b1_ln_b = nullptr;
    const void* t_w = nullptr;
    const void* t_b = nullptr;
    const void* b2_c_w = nullptr;
    const void* b2_c_b = nullptr;
    const void* b2_ln_w = nullptr;
    const void* b2_ln_b = nullptr;
    const void* res_w = nullptr;
    const void* res_b = nullptr;
    FlowEstTfW tf[4]{};
    const void* tail_w = nullptr;
    const void* tail_b = nullptr;
};

struct VocResBlockW {
    const void* a1[3]{};
    const void* a2[3]{};
    const void* c1_w[3]{};
    const void* c1_b[3]{};
    const void* c2_w[3]{};
    const void* c2_b[3]{};
};

struct CondCacheEntry {
    uint64_t key = 0;
    void* d_cond = nullptr; // [34, 1024] FP16
};

struct LkConfig {
    int hidden_size = 1024;
    int n_layers = 16;
    int n_heads = 16;
    int n_kv_heads = 4;
    int head_dim = 64;
    int intermediate_size = 2100;
    int intermediate_pad = 2112;
    int text_vocab = 704;
    int speech_vocab = 8194;
    int max_text_pos = 2050;
    int max_speech_pos = 4100;
    int start_text_token = 255;
    int stop_text_token = 0;
    int start_speech_token = 6561;
    int stop_speech_token = 6562;
    int speaker_dim = 256;
    int flow_spk_dim = 192;
    int t3_cfg_batch = 1;
    int n_start_tokens = 1;
    int has_fusion_mtp2 = 0;
    int flow_guidance_cfg = 0;
    int euler_steps = 2;
    int estimator_fp32 = 0;
    int static_prompt_tokens = 238;
    int static_length = 255;
    int pad_token_id = 4254;
    int sample_rate = 24000;
    float rms_norm_eps = 1e-5f;
    float flow_guidance_rate = 0.0f;
};

// While it lives, a miss in the L2 cache may fetch up to 128 bytes, so that lk_t3_read_ahead needs fewer loads. The old
// value returns for the other models of the process.
struct WideFetch {
    size_t before = 0;
    bool on;
    explicit WideFetch(bool use)
        : on(use && cudaDeviceGetLimit(&before, cudaLimitMaxL2FetchGranularity) == cudaSuccess &&
             cudaDeviceSetLimit(cudaLimitMaxL2FetchGranularity, 128) == cudaSuccess) {}
    ~WideFetch() { if (on) cudaDeviceSetLimit(cudaLimitMaxL2FetchGranularity, before); }
    WideFetch(const WideFetch&) = delete;
    WideFetch& operator=(const WideFetch&) = delete;
};

struct LoudkitCudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    std::unordered_map<std::string, uint64_t> offsets;
    std::unordered_map<std::string, uint64_t> tensor_nbytes;
    CUmodule mod = nullptr;
    LkConfig cfg;
    std::string model_variant;
    std::vector<int> default_silence_ids;

    // --- T3 weights ---
    const void* t3_rope_inv_freq = nullptr;
    const void* t3_text_emb = nullptr;
    const void* t3_text_pos = nullptr;
    const void* t3_speech_emb = nullptr;
    const void* t3_speech_pos = nullptr;
    const void* t3_speech_head = nullptr;
    uint64_t t3_speech_head_off = 0;
    const void* t3_cond_spkr_w = nullptr;
    const void* t3_cond_spkr_b = nullptr;
    const void* t3_cond_emo_w = nullptr;
    const void* t3_cond_perc_q = nullptr;
    const void* t3_cond_perc_ln_w = nullptr;
    const void* t3_cond_perc_ln_b = nullptr;
    const void* t3_cond_perc_qw = nullptr;
    const void* t3_cond_perc_qb = nullptr;
    const void* t3_cond_perc_kw = nullptr;
    const void* t3_cond_perc_kb = nullptr;
    const void* t3_cond_perc_vw = nullptr;
    const void* t3_cond_perc_vb = nullptr;
    const void* t3_cond_perc_ow = nullptr;
    const void* t3_cond_perc_ob = nullptr;
    std::vector<T3LayerW> t3_layers;
    const void* t3_final_norm = nullptr;
    const void* t3_head2_w = nullptr;
    uint64_t t3_head2_off = 0;
    const void* t3_fuse0_w = nullptr;
    const void* t3_fuse0_b = nullptr;
    const void* t3_fuse2_w = nullptr;
    const void* t3_fuse2_b = nullptr;

    // On-GPU BF12 and Q8_g32 weight pools for T3 decode
    tfcuda::Bf12Pool bf12_pool;
    int bf12_head = -1;
    int bf12_head2 = -1;
    bool q8_ready = false;
    Q8Mat q8_head{};
    Q8Mat q8_head2{};

    // --- Flow encoder weights (STRICT FP32) ---
    const void* flow_input_emb = nullptr;
    const void* flow_spk_w = nullptr;
    const void* flow_spk_b = nullptr;
    const void* fenc_embed_w = nullptr;
    const void* fenc_embed_b = nullptr;
    const void* fenc_embed_ln_w = nullptr;
    const void* fenc_embed_ln_b = nullptr;
    const void* fenc_up_embed_w = nullptr;
    const void* fenc_up_embed_b = nullptr;
    const void* fenc_up_embed_ln_w = nullptr;
    const void* fenc_up_embed_ln_b = nullptr;
    const void* fenc_pre_c1_w = nullptr;
    const void* fenc_pre_c1_b = nullptr;
    const void* fenc_pre_c2_w = nullptr;
    const void* fenc_pre_c2_b = nullptr;
    const void* fenc_up_conv_w = nullptr;
    const void* fenc_up_conv_b = nullptr;
    FlowEncBlockW fenc_blocks[6]{};
    FlowEncBlockW fenc_up_blocks[4]{};
    const void* fenc_after_ln_w = nullptr;
    const void* fenc_after_ln_b = nullptr;
    const void* fenc_proj_w = nullptr;
    const void* fenc_proj_b = nullptr;

    // --- Flow estimator weights (FP16 or FP32) ---
    const void* fest_time_l1_w = nullptr;
    const void* fest_time_l1_b = nullptr;
    const void* fest_time_l2_w = nullptr;
    const void* fest_time_l2_b = nullptr;
    FlowEstStageW fest_stages[14]{};
    const void* fest_final_c_w = nullptr;
    const void* fest_final_c_b = nullptr;
    const void* fest_final_ln_w = nullptr;
    const void* fest_final_ln_b = nullptr;
    const void* fest_final_proj_w = nullptr;
    const void* fest_final_proj_b = nullptr;

    // --- Vocoder weights (STRICT FP32) ---
    const void* voc_f0_c_w[5]{};
    const void* voc_f0_c_b[5]{};
    const void* voc_f0_cls_w = nullptr;
    const void* voc_f0_cls_b = nullptr;
    const void* voc_src_w = nullptr;
    const void* voc_src_b = nullptr;
    const void* voc_conv_pre_w = nullptr;
    const void* voc_conv_pre_b = nullptr;
    const void* voc_conv_post_w = nullptr;
    const void* voc_conv_post_b = nullptr;
    const void* voc_ups_w[3]{};
    const void* voc_ups_b[3]{};
    const void* voc_sdown_w[3]{};
    const void* voc_sdown_b[3]{};
    VocResBlockW voc_srb[3]{};
    VocResBlockW voc_rb[9]{};

    // --- Kernel function handles ---
    CUfunction fn_philox_kat = nullptr;
    CUfunction fn_philox_gauss = nullptr;
    CUfunction fn_pack_bf12 = nullptr;
    CUfunction fn_quant_q8 = nullptr;

    CUfunction fn_t3_prompt_emb = nullptr;
    CUfunction fn_t3_ln1024 = nullptr;
    CUfunction fn_add_bias_f16 = nullptr;
    CUfunction fn_res_add_bias_f16 = nullptr;
    CUfunction fn_t3_perc_attn = nullptr;
    CUfunction fn_t3_asm_cond = nullptr;
    CUfunction fn_t3_asm_prefill = nullptr;
    CUfunction fn_t3_concat_pairs = nullptr;
    CUfunction fn_t3_bias_gelu_f16 = nullptr;
    CUfunction fn_t3_rmsnorm_pf = nullptr;
    CUfunction fn_t3_pf_rope_kv = nullptr;
    CUfunction fn_t3_pf_gqa = nullptr;
    CUfunction fn_t3_swiglu_pf = nullptr;
    CUfunction fn_t3_tf_cat_h2 = nullptr;
    CUfunction fn_t3_extract_last = nullptr;
    CUfunction fn_t3_cfg_logits = nullptr;

    CUfunction fn_t3_dec_emb_single = nullptr;
    CUfunction fn_t3_dec_emb_pair = nullptr;
    CUfunction fn_t3_dec_cat_h2 = nullptr;
    CUfunction fn_t3_dec_rms = nullptr;
    CUfunction fn_t3_gemv_f16 = nullptr;
    CUfunction fn_t3_gemv_f16_swiglu = nullptr;
    CUfunction fn_t3_gemv_f16_lm = nullptr;
    CUfunction fn_t3_gemv_bf12 = nullptr;
    CUfunction fn_t3_gemv_bf12_swiglu = nullptr;
    CUfunction fn_t3_gemv_q8 = nullptr;
    CUfunction fn_t3_gemv_q8_swiglu = nullptr;
    CUfunction fn_t3_dec_gqa_split = nullptr;
    CUfunction fn_t3_dec_gqa_reduce = nullptr;
    CUfunction fn_t3_sample_f64 = nullptr;

    CUfunction fn_flow_spk_norm = nullptr;
    CUfunction fn_flow_in_emb = nullptr;
    CUfunction fn_flow_ln512 = nullptr;
    CUfunction fn_flow_rel_pos = nullptr;
    CUfunction fn_flow_im2col = nullptr;
    CUfunction fn_flow_bias_act_res = nullptr;
    CUfunction fn_flow_relpos_attn = nullptr;

    CUfunction fn_est_sin_t_f16 = nullptr;
    CUfunction fn_est_sin_t_f32 = nullptr;
    CUfunction fn_est_bias_silu_f16 = nullptr;
    CUfunction fn_est_bias_mish_f16 = nullptr;
    CUfunction fn_est_bias_mish_f32 = nullptr;
    CUfunction fn_est_concat_in_f16 = nullptr;
    CUfunction fn_est_concat_in_f32 = nullptr;
    CUfunction fn_est_ln256_mish_f16 = nullptr;
    CUfunction fn_est_ln256_mish_res_ln_f16 = nullptr;
    CUfunction fn_est_ln256_mish_f32 = nullptr;
    CUfunction fn_est_ln256_f32 = nullptr;
    CUfunction fn_est_res_bias_ln_f16 = nullptr;
    CUfunction fn_est_concat_skip_f16 = nullptr;
    CUfunction fn_est_concat_skip_f32 = nullptr;
    CUfunction fn_est_bias_gelu_f32 = nullptr;
    CUfunction fn_est_flash_attn2 = nullptr;
    CUfunction fn_est_attn_f32 = nullptr;
    CUfunction fn_est_euler = nullptr;
    CUfunction fn_flow_slice_mel = nullptr;

    CUfunction fn_est_conv3 = nullptr;
    CUfunction fn_est_ff1 = nullptr;
    CUfunction fn_est_qkv = nullptr;
    CUfunction fn_cast_f32_to_f16 = nullptr;
    CUfunction fn_col2im_t1d_f32 = nullptr;

    CUfunction fn_voc_pad_mel = nullptr;
    CUfunction fn_voc_conv_tile = nullptr;
    CUfunction fn_voc_conv_gen = nullptr;
    CUfunction fn_voc_lrelu = nullptr;
    CUfunction fn_voc_f0_head = nullptr;
    CUfunction fn_voc_nsf_prep = nullptr;
    CUfunction fn_voc_nsf_synth = nullptr;
    CUfunction fn_voc_stft16 = nullptr;
    CUfunction fn_voc_istft_frames = nullptr;
    CUfunction fn_voc_istft_ola = nullptr;

    std::vector<std::string> own_kernel_names;

    // --- Voice Cond Cache (LRU-8) + Perceiver scratch ---
    std::vector<CondCacheEntry> cond_cache;
    int cap_cond_prompt = 0;
    void* d_cond_spkr_in = nullptr;
    void* d_cond_spkr_out = nullptr;
    void* d_cond_ptoks = nullptr;
    void* d_cond_pemb = nullptr;
    void* d_cond_ln_q = nullptr;
    void* d_cond_ln_k = nullptr;
    void* d_cond_q = nullptr;
    void* d_cond_k = nullptr;
    void* d_cond_v = nullptr;
    void* d_cond_attn = nullptr;
    void* d_cond_proj = nullptr;
    void* d_cond_res = nullptr;

    // --- T3 buffers ---
    int cap_t3_ctx = 0;
    int cap_t3_pf = 0;
    int cap_t3_out = 0;
    void* d_t3_k = nullptr;
    void* d_t3_v = nullptr;
    void* d_t3_state = nullptr;
    LkT3StateHost* h_t3_state = nullptr; // pinned host memory
    void* d_t3_seen = nullptr;
    void* d_t3_silence = nullptr;
    void* d_t3_sbuf = nullptr;
    void* d_t3_out_toks = nullptr;
    void* d_t3_dec_x = nullptr;
    void* d_t3_dec_xn = nullptr;
    void* d_t3_dec_qkv = nullptr;
    void* d_t3_dec_attn = nullptr;
    void* d_t3_dec_gqa_part = nullptr;
    void* d_t3_dec_mlp = nullptr;
    void* d_t3_dec_logits = nullptr;
    void* d_t3_dec_cat = nullptr;
    void* d_t3_dec_fmid = nullptr;

    void* d_t3_pf_text = nullptr;
    void* d_t3_pf_prefix = nullptr;
    void* d_t3_pf_pcat = nullptr;
    void* d_t3_pf_pmid = nullptr;
    void* d_t3_pf_pfused = nullptr;
    void* d_t3_pf_x = nullptr;
    void* d_t3_pf_xn = nullptr;
    void* d_t3_pf_qkv = nullptr;
    void* d_t3_pf_qrot = nullptr;
    void* d_t3_pf_attn = nullptr;
    void* d_t3_pf_o = nullptr;
    void* d_t3_pf_gu = nullptr;
    void* d_t3_pf_act = nullptr;
    void* d_t3_pf_logits = nullptr;

    // --- Flow buffers ---
    int cap_flow_tok = 0;
    int cap_flow_b = 0;
    void* d_flow_toks = nullptr;
    void* d_flow_cond_mel = nullptr;
    void* d_flow_spk_raw = nullptr;
    void* d_flow_spk_norm = nullptr;
    void* d_flow_spks = nullptr;
    void* d_flow_seed = nullptr;
    void* d_fenc_a = nullptr;
    void* d_fenc_b = nullptr;
    void* d_fenc_n = nullptr;
    void* d_fenc_qkv = nullptr;
    void* d_fenc_attn = nullptr;
    void* d_fenc_ff = nullptr;
    void* d_fenc_pos = nullptr;
    void* d_fenc_pos_p = nullptr;
    void* d_fenc_col = nullptr;
    void* d_fenc_mu = nullptr;

    void* d_est_x_ct = nullptr;
    void* d_est_in = nullptr;
    void* d_est_t_sin = nullptr;
    void* d_est_t_mid = nullptr;
    void* d_est_t_emb = nullptr;
    void* d_est_t_mish = nullptr;
    void* d_est_t_proj = nullptr;
    // The time embedding of every step and stage, [steps, stages, batch, 256] in FP16, by time grid and batch. It does
    // not depend on the text, and a captured graph keeps the address, so an entry stays until the engine goes.
    std::map<std::pair<std::vector<float>, int>, void*> est_times;
    void* d_est_h_f32 = nullptr;
    void* d_est_skip_f32 = nullptr;
    void* d_est_conv_f32 = nullptr;
    void* d_est_res_f32 = nullptr;
    void* d_est_act = nullptr;
    void* d_est_qkv = nullptr;
    void* d_est_attn = nullptr;
    void* d_est_proj = nullptr;
    void* d_est_ff = nullptr;
    void* d_est_vel_f32 = nullptr;
    void* d_flow_mel_out = nullptr;

    // --- Vocoder buffers ---
    int cap_voc_frames = 0;
    void* d_voc_mel_in = nullptr;
    void* d_voc_seed = nullptr;
    void* d_voc_noise = nullptr;  // 9 phases, 7 unused, [9, samples] normal numbers; only for callers that bring their own
    int cap_voc_noise = 0;
    void* d_voc_mel_tc = nullptr;
    void* d_voc_f0_a = nullptr;
    void* d_voc_f0_b = nullptr;
    void* d_voc_f0 = nullptr;
    void* d_voc_frame_cum = nullptr;
    void* d_voc_phase_off = nullptr;
    void* d_voc_source = nullptr;
    void* d_voc_stft = nullptr;
    void* d_voc_x = nullptr;
    void* d_voc_acc = nullptr;
    void* d_voc_src = nullptr;
    void* d_voc_rb = nullptr;
    void* d_voc_mid = nullptr;
    void* d_voc_up_poly = nullptr;
    void* d_voc_post = nullptr;
    void* d_voc_istft_frames = nullptr;
    void* d_voc_audio = nullptr;

    // --- Graph cache state ---
    bool enable_graphs = true;
    std::unordered_set<uint64_t> warmed_graphs;

    // The weight matrices of one decode step in the order of their use, for lk_t3_read_ahead.
    struct Span { const void* at; long long before; };
    std::vector<Span> spans;
    bool note_spans = false;
    void* d_spans = nullptr;
    cudaStream_t read_stream = nullptr;
    cudaEvent_t draw_event = nullptr;
    CUfunction fn_t3_read_ahead = nullptr;

    // Returns the number of the matrix in the decode step, or -1 outside of it.
    int note_matrix(const void* w, size_t bytes) {
        if (!note_spans) return -1;
        spans.back().at = w;
        spans.push_back({ nullptr, spans.back().before + (long long)bytes });
        return (int)spans.size() - 2;
    }

    bool prepare_read_ahead() {
        // Measured on an L4 with 48 MB of L2 cache. Most older GPUs have 6 MB or less, where the weights would be gone
        // again before their use.
        if (ctx.sm_arch != 89) return true;
        if (!read_stream && cudaStreamCreateWithFlags(&read_stream, cudaStreamNonBlocking) != cudaSuccess) return true;
        cudaStreamSynchronize(read_stream);
        free_dev(d_spans);
        const size_t bytes = spans.size() * sizeof(Span);
        return alloc_dev(d_spans, bytes + 4, g_last_err) && tfcuda::upload(ctx, d_spans, spans.data(), bytes) == cudaSuccess;
    }

    // Starts reading ahead for decode steps [first, last). It is only a help: after a refused launch the decoder goes on without it.
    void read_ahead(int first, int last, int rows) {
        const int count = (int)spans.size() - 1;
        if (count < 1 || !d_spans) return;
        const int from = first * count, to = last * count;
        // One matrix ahead at most: while the decoder itself streams the largest one, the memory is busy anyway.
        long long window = 0;
        for (int i = 0; i < count; ++i) window = std::max(window, spans[(size_t)i + 1].before - spans[(size_t)i].before);
        // Together with WideFetch, one load per 64 bytes is enough for one row, and leaves more of the power limit to the
        // decoder. With two rows the memory is busier and drops such wide fetches: there only every 32 bytes gained.
        const int step = rows == 1 ? 64 : 32;
        void* sink = static_cast<Span*>(d_spans) + spans.size();
        void* a[] = { &d_t3_state, &d_spans, (void*)&count, (void*)&from, (void*)&to, &window, (void*)&step, &sink };
        if (cuLaunchKernel(fn_t3_read_ahead, (unsigned)ctx.sm_count, 1, 1, 256, 1, 1, 0, read_stream, a, nullptr) != CUDA_SUCCESS) free_dev(d_spans);
    }

    void free_all_buffers() {
        if (read_stream) { cudaStreamSynchronize(read_stream); cudaStreamDestroy(read_stream); read_stream = nullptr; }
        free_dev(d_spans);
        if (draw_event) { cudaEventDestroy(draw_event); draw_event = nullptr; }
        for (auto& e : cond_cache) free_dev(e.d_cond);
        cond_cache.clear();
        free_dev(d_cond_spkr_in); free_dev(d_cond_spkr_out); free_dev(d_cond_ptoks);
        free_dev(d_cond_pemb); free_dev(d_cond_ln_q); free_dev(d_cond_ln_k);
        free_dev(d_cond_q); free_dev(d_cond_k); free_dev(d_cond_v);
        free_dev(d_cond_attn); free_dev(d_cond_proj); free_dev(d_cond_res);

        free_dev(d_t3_k); free_dev(d_t3_v); free_dev(d_t3_state);
        if (h_t3_state) { cudaFreeHost(h_t3_state); h_t3_state = nullptr; }
        free_dev(d_t3_seen); free_dev(d_t3_silence); free_dev(d_t3_sbuf); free_dev(d_t3_out_toks);
        free_dev(d_t3_dec_x); free_dev(d_t3_dec_xn); free_dev(d_t3_dec_qkv);
        free_dev(d_t3_dec_attn); free_dev(d_t3_dec_gqa_part); free_dev(d_t3_dec_mlp); free_dev(d_t3_dec_logits);
        free_dev(d_t3_dec_cat); free_dev(d_t3_dec_fmid);
        free_dev(d_t3_pf_text); free_dev(d_t3_pf_prefix); free_dev(d_t3_pf_pcat);
        free_dev(d_t3_pf_pmid); free_dev(d_t3_pf_pfused); free_dev(d_t3_pf_x);
        free_dev(d_t3_pf_xn); free_dev(d_t3_pf_qkv); free_dev(d_t3_pf_qrot);
        free_dev(d_t3_pf_attn); free_dev(d_t3_pf_o); free_dev(d_t3_pf_gu);
        free_dev(d_t3_pf_act); free_dev(d_t3_pf_logits);

        free_dev(d_flow_toks); free_dev(d_flow_cond_mel); free_dev(d_flow_spk_raw);
        free_dev(d_flow_spk_norm); free_dev(d_flow_spks); free_dev(d_flow_seed);
        free_dev(d_fenc_a); free_dev(d_fenc_b); free_dev(d_fenc_n); free_dev(d_fenc_qkv);
        free_dev(d_fenc_attn); free_dev(d_fenc_ff); free_dev(d_fenc_pos);
        free_dev(d_fenc_pos_p); free_dev(d_fenc_col); free_dev(d_fenc_mu);
        free_dev(d_est_x_ct); free_dev(d_est_in); free_dev(d_est_t_sin);
        free_dev(d_est_t_mid); free_dev(d_est_t_emb); free_dev(d_est_t_mish);
        for (auto& entry : est_times) free_dev(entry.second);
        free_dev(d_est_t_proj); free_dev(d_est_h_f32); free_dev(d_est_skip_f32);
        free_dev(d_est_conv_f32); free_dev(d_est_res_f32); free_dev(d_est_act);
        free_dev(d_est_qkv); free_dev(d_est_attn); free_dev(d_est_proj);
        free_dev(d_est_ff); free_dev(d_est_vel_f32); free_dev(d_flow_mel_out);

        free_dev(d_voc_mel_in); free_dev(d_voc_seed); free_dev(d_voc_noise); free_dev(d_voc_mel_tc);
        free_dev(d_voc_f0_a); free_dev(d_voc_f0_b); free_dev(d_voc_f0);
        free_dev(d_voc_frame_cum); free_dev(d_voc_phase_off); free_dev(d_voc_source);
        free_dev(d_voc_stft); free_dev(d_voc_x); free_dev(d_voc_acc);
        free_dev(d_voc_src); free_dev(d_voc_rb); free_dev(d_voc_mid);
        free_dev(d_voc_up_poly); free_dev(d_voc_post); free_dev(d_voc_istft_frames);
        free_dev(d_voc_audio);

        bf12_pool.destroy();
        for (auto& lw : t3_layers) {
            free_dev(lw.q8_qkv.d_q); free_dev(lw.q8_qkv.d_s);
            free_dev(lw.q8_o.d_q); free_dev(lw.q8_o.d_s);
            free_dev(lw.q8_gu.d_q); free_dev(lw.q8_gu.d_s);
            free_dev(lw.q8_down.d_q); free_dev(lw.q8_down.d_s);
        }
        free_dev(q8_head.d_q); free_dev(q8_head.d_s);
        free_dev(q8_head2.d_q); free_dev(q8_head2.d_s);
        q8_ready = false;
    }
};

// =========================================================================
// Helpers: Weights, BF12 / Q8 Builders, Buffer Growth
// =========================================================================

static const void* req_w(
    const LoudkitCudaEngine& e, const std::string& key, std::string& missing,
    uint64_t* off_out = nullptr, size_t min_bytes = 2u)
{
    uint64_t off = tfcuda::tfw_require(e.offsets, key, missing);
    if (!missing.empty()) return nullptr;
    size_t req_bytes = min_bytes;
    auto nb_it = e.tensor_nbytes.find(key);
    if (nb_it != e.tensor_nbytes.end() && nb_it->second > req_bytes) {
        req_bytes = (size_t)nb_it->second;
    }
    if (!e.weights.range_ok(off, req_bytes)) {
        if (missing.empty()) {
            missing = key + " (span exceeds .tfw size)";
        }
        return nullptr;
    }
    if (off_out) *off_out = off;
    return e.weights.at(off);
}

static bool ensure_bf12(LoudkitCudaEngine& e) {
    if (e.bf12_pool.ready) return true;
    std::vector<tfcuda::Bf12Spec> specs;
    int qkv_out = (e.cfg.n_heads + 2 * e.cfg.n_kv_heads) * e.cfg.head_dim;
    int D = e.cfg.hidden_size;
    int Ipad = e.cfg.intermediate_pad;
    int V = e.cfg.speech_vocab;

    for (auto& lw : e.t3_layers) {
        lw.bf12_qkv = (int)specs.size();
        specs.push_back({ lw.qkv_off, qkv_out, D });
        lw.bf12_o = (int)specs.size();
        specs.push_back({ lw.o_off, D, D });
        lw.bf12_gu = (int)specs.size();
        specs.push_back({ lw.gu_off, 2 * Ipad, D });
        lw.bf12_down = (int)specs.size();
        specs.push_back({ lw.down_off, D, Ipad });
    }
    e.bf12_head = (int)specs.size();
    specs.push_back({ e.t3_speech_head_off, V, D });
    if (e.cfg.has_fusion_mtp2 && e.t3_head2_w) {
        e.bf12_head2 = (int)specs.size();
        specs.push_back({ e.t3_head2_off, V, 2 * D });
    }

    if (!e.bf12_pool.build(e.ctx, e.fn_pack_bf12, e.weights, specs)) {
        g_last_err = e.ctx.last_error.empty() ? "BF12 pool build failed" : e.ctx.last_error;
        return false;
    }
    // The kernels read the planes of every matrix, so one that has none must not reach them.
    for (size_t i = 0; i < specs.size(); ++i) {
        if (e.bf12_pool.mats[i].valid) continue;
        g_last_err = "BF12 cannot hold decoder matrix " + std::to_string(i) + " (" + std::to_string(specs[i].N)
            + "x" + std::to_string(specs[i].K) + "): more than 4096 weights of 2.0 or above, a width that is no "
            "multiple of 8, or TF_CUDA_DISABLE_BF12=1. Use fp16.";
        e.bf12_pool.destroy();
        return false;
    }
    return true;
}

static bool quant_one_q8(LoudkitCudaEngine& e, const void* src_f16, int N, int K, Q8Mat& out) {
    out.N = N;
    out.K = K;
    int n_groups = (N * K) / 32;
    if (!alloc_dev(out.d_q, (size_t)N * (size_t)K, g_last_err)) return false;
    if (!alloc_dev(out.d_s, (size_t)n_groups * 2ULL, g_last_err)) return false;
    void* args[] = { &src_f16, &out.d_q, &out.d_s, &n_groups };
    unsigned int gx = div_up(n_groups, 8);
    if (!tfcuda::launch_kernel(e.ctx, e.fn_quant_q8, gx, 1, 1, 256, 1, 1, 0, args)) {
        g_last_err = e.ctx.last_error;
        return false;
    }
    return true;
}

static bool ensure_q8(LoudkitCudaEngine& e) {
    if (e.q8_ready) return true;
    int qkv_out = (e.cfg.n_heads + 2 * e.cfg.n_kv_heads) * e.cfg.head_dim;
    int D = e.cfg.hidden_size;
    int Ipad = e.cfg.intermediate_pad;
    int V = e.cfg.speech_vocab;

    for (auto& lw : e.t3_layers) {
        if (!quant_one_q8(e, lw.qkv_w, qkv_out, D, lw.q8_qkv)) return false;
        if (!quant_one_q8(e, lw.o_w, D, D, lw.q8_o)) return false;
        if (!quant_one_q8(e, lw.gate_up_w, 2 * Ipad, D, lw.q8_gu)) return false;
        if (!quant_one_q8(e, lw.down_w, D, Ipad, lw.q8_down)) return false;
    }
    if (!quant_one_q8(e, e.t3_speech_head, V, D, e.q8_head)) return false;
    if (e.cfg.has_fusion_mtp2 && e.t3_head2_w) {
        if (!quant_one_q8(e, e.t3_head2_w, V, 2 * D, e.q8_head2)) return false;
    }
    cudaStreamSynchronize(e.ctx.stream);
    e.q8_ready = true;
    return true;
}

static bool ensure_cond_scratch(LoudkitCudaEngine& e, int n_prompt) {
    int need = std::max(n_prompt, 160);
    if (need <= e.cap_cond_prompt) return true;
    e.cap_cond_prompt = need;
    if (!alloc_dev(e.d_cond_spkr_in, (size_t)e.cfg.speaker_dim * 2ULL, g_last_err)) return false;
    if (!alloc_dev(e.d_cond_spkr_out, 1024ULL * 2ULL, g_last_err)) return false;
    if (!alloc_dev(e.d_cond_ptoks, (size_t)need * sizeof(int), g_last_err)) return false;
    if (!alloc_dev(e.d_cond_pemb, (size_t)need * 1024ULL * 2ULL, g_last_err)) return false;
    if (!alloc_dev(e.d_cond_ln_q, 32ULL * 1024ULL * 2ULL, g_last_err)) return false;
    if (!alloc_dev(e.d_cond_ln_k, (size_t)need * 1024ULL * 2ULL, g_last_err)) return false;
    if (!alloc_dev(e.d_cond_q, 32ULL * 1024ULL * 2ULL, g_last_err)) return false;
    if (!alloc_dev(e.d_cond_k, (size_t)need * 1024ULL * 2ULL, g_last_err)) return false;
    if (!alloc_dev(e.d_cond_v, (size_t)need * 1024ULL * 2ULL, g_last_err)) return false;
    if (!alloc_dev(e.d_cond_attn, 32ULL * 1024ULL * 2ULL, g_last_err)) return false;
    if (!alloc_dev(e.d_cond_proj, 32ULL * 1024ULL * 2ULL, g_last_err)) return false;
    if (!alloc_dev(e.d_cond_res, 32ULL * 1024ULL * 2ULL, g_last_err)) return false;
    return true;
}

static bool ensure_t3_buffers(LoudkitCudaEngine& e, int need_ctx, int need_pf, int need_out) {
    int Bmax = std::max(1, e.cfg.t3_cfg_batch);
    int D = e.cfg.hidden_size;
    int Ipad = e.cfg.intermediate_pad;
    int n_tot = e.cfg.n_heads + 2 * e.cfg.n_kv_heads;
    int V = e.cfg.speech_vocab;

    if (!e.d_t3_state) {
        if (!alloc_dev(e.d_t3_state, sizeof(LkT3StateHost), g_last_err)) return false;
        cudaError_t ce = cudaHostAlloc(&e.h_t3_state, sizeof(LkT3StateHost), cudaHostAllocDefault);
        if (ce != cudaSuccess) {
            g_last_err = std::string("cudaHostAlloc failed: ") + cudaGetErrorString(ce);
            return false;
        }
        if (!alloc_dev(e.d_t3_seen, (size_t)V, g_last_err)) return false;
        if (!alloc_dev(e.d_t3_silence, (size_t)V, g_last_err)) return false;
        if (!alloc_dev(e.d_t3_sbuf, (size_t)V * sizeof(double), g_last_err)) return false;
        if (!alloc_dev(e.d_t3_dec_x, (size_t)Bmax * D * sizeof(float), g_last_err)) return false;
        if (!alloc_dev(e.d_t3_dec_xn, (size_t)Bmax * D * sizeof(float), g_last_err)) return false;
        if (!alloc_dev(e.d_t3_dec_qkv, (size_t)Bmax * n_tot * 64ULL * sizeof(float), g_last_err)) return false;
        if (!alloc_dev(e.d_t3_dec_attn, (size_t)Bmax * D * sizeof(float), g_last_err)) return false;
        if (!alloc_dev(e.d_t3_dec_gqa_part, (size_t)Bmax * 16ULL * 16ULL * 66ULL * sizeof(float), g_last_err)) return false;
        if (!alloc_dev(e.d_t3_dec_mlp, (size_t)Bmax * Ipad * sizeof(float), g_last_err)) return false;
        if (!alloc_dev(e.d_t3_dec_logits, (size_t)Bmax * V * sizeof(float), g_last_err)) return false;
        if (!alloc_dev(e.d_t3_dec_cat, 2ULL * D * sizeof(float), g_last_err)) return false;
        if (!alloc_dev(e.d_t3_dec_fmid, (size_t)D * sizeof(float), g_last_err)) return false;
    }

    int target_out = std::max(need_out + 64, 2048);
    if (target_out > e.cap_t3_out) {
        tfcuda::graph_clear(e.ctx);
        e.warmed_graphs.clear();
        e.cap_t3_out = target_out;
        if (!alloc_dev(e.d_t3_out_toks, (size_t)target_out * sizeof(int), g_last_err)) return false;
    }

    int target_ctx = ((std::max(need_ctx, 2048) + 255) / 256) * 256;
    if (target_ctx > e.cap_t3_ctx) {
        tfcuda::graph_clear(e.ctx);
        e.warmed_graphs.clear();
        e.cap_t3_ctx = target_ctx;
        size_t kv_bytes = (size_t)e.cfg.n_layers * (size_t)Bmax * (size_t)e.cfg.n_kv_heads
                        * (size_t)target_ctx * 64ULL * 2ULL;
        if (!alloc_dev(e.d_t3_k, kv_bytes, g_last_err)) return false;
        if (!alloc_dev(e.d_t3_v, kv_bytes, g_last_err)) return false;
    }

    int target_pf = std::max(need_pf, 512);
    if (target_pf > e.cap_t3_pf) {
        e.cap_t3_pf = target_pf;
        size_t M = (size_t)Bmax * (size_t)target_pf;
        if (!alloc_dev(e.d_t3_pf_text, (size_t)target_pf * sizeof(int), g_last_err)) return false;
        if (!alloc_dev(e.d_t3_pf_prefix, (size_t)target_pf * 2ULL * sizeof(int), g_last_err)) return false;
        if (!alloc_dev(e.d_t3_pf_pcat, (size_t)target_pf * 2ULL * D * 2ULL, g_last_err)) return false;
        if (!alloc_dev(e.d_t3_pf_pmid, (size_t)target_pf * D * 2ULL, g_last_err)) return false;
        if (!alloc_dev(e.d_t3_pf_pfused, (size_t)target_pf * D * 2ULL, g_last_err)) return false;
        if (!alloc_dev(e.d_t3_pf_x, M * D * 2ULL, g_last_err)) return false;
        if (!alloc_dev(e.d_t3_pf_xn, M * D * 2ULL, g_last_err)) return false;
        if (!alloc_dev(e.d_t3_pf_qkv, M * n_tot * 64ULL * 2ULL, g_last_err)) return false;
        if (!alloc_dev(e.d_t3_pf_qrot, M * e.cfg.n_heads * 64ULL * 2ULL, g_last_err)) return false;
        if (!alloc_dev(e.d_t3_pf_attn, M * D * 2ULL, g_last_err)) return false;
        if (!alloc_dev(e.d_t3_pf_o, M * D * 2ULL, g_last_err)) return false;
        if (!alloc_dev(e.d_t3_pf_gu, M * 2ULL * Ipad * 2ULL, g_last_err)) return false;
        if (!alloc_dev(e.d_t3_pf_act, M * Ipad * 2ULL, g_last_err)) return false;
        if (!alloc_dev(e.d_t3_pf_logits, (size_t)target_pf * V * sizeof(float), g_last_err)) return false;
    }
    return true;
}

static bool ensure_flow_buffers(LoudkitCudaEngine& e, int T_tok, int B_est) {
    int target_tok = std::max(T_tok, 512);
    int target_b = std::max(B_est, 1);
    if (target_tok <= e.cap_flow_tok && target_b <= e.cap_flow_b) return true;

    tfcuda::graph_clear(e.ctx);
    e.warmed_graphs.clear();
    e.cap_flow_tok = std::max(target_tok, e.cap_flow_tok);
    e.cap_flow_b = std::max(target_b, e.cap_flow_b);

    int T1 = e.cap_flow_tok;
    int T2 = 2 * T1;
    int B = e.cap_flow_b;
    size_t M = (size_t)B * (size_t)T2;
    size_t esz = e.cfg.estimator_fp32 ? 4ULL : 2ULL;

    if (!alloc_dev(e.d_flow_toks, (size_t)T1 * sizeof(int), g_last_err)) return false;
    if (!alloc_dev(e.d_flow_cond_mel, 80ULL * T2 * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_flow_spk_raw, (size_t)e.cfg.flow_spk_dim * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_flow_spk_norm, (size_t)e.cfg.flow_spk_dim * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_flow_spks, 80ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_flow_seed, sizeof(uint64_t), g_last_err)) return false;

    if (!alloc_dev(e.d_fenc_a, (size_t)T2 * 512ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_fenc_b, (size_t)T2 * 512ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_fenc_n, (size_t)T2 * 512ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_fenc_qkv, (size_t)T2 * 1536ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_fenc_attn, (size_t)T2 * 512ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_fenc_ff, (size_t)T2 * 2048ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_fenc_pos, (size_t)(2 * T2 - 1) * 512ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_fenc_pos_p, (size_t)(2 * T2 - 1) * 512ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_fenc_col, (size_t)T2 * 5ULL * 512ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_fenc_mu, (size_t)T2 * 80ULL * sizeof(float), g_last_err)) return false;

    if (!alloc_dev(e.d_est_x_ct, 80ULL * T2 * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_est_in, M * 512ULL * esz, g_last_err)) return false;
    if (!alloc_dev(e.d_est_t_sin, (size_t)B * 320ULL * esz, g_last_err)) return false;
    if (!alloc_dev(e.d_est_t_mid, (size_t)B * 1024ULL * esz, g_last_err)) return false;
    if (!alloc_dev(e.d_est_t_emb, (size_t)B * 1024ULL * esz, g_last_err)) return false;
    if (!alloc_dev(e.d_est_t_mish, (size_t)B * 1024ULL * esz, g_last_err)) return false;
    if (!alloc_dev(e.d_est_t_proj, (size_t)B * 256ULL * esz, g_last_err)) return false;
    if (!alloc_dev(e.d_est_h_f32, M * 256ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_est_skip_f32, M * 256ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_est_conv_f32, M * 256ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_est_res_f32, M * 256ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_est_act, M * 256ULL * esz, g_last_err)) return false;
    if (!alloc_dev(e.d_est_qkv, M * 1536ULL * esz, g_last_err)) return false;
    if (!alloc_dev(e.d_est_attn, M * 512ULL * esz, g_last_err)) return false;
    if (!alloc_dev(e.d_est_proj, M * 256ULL * esz, g_last_err)) return false;
    if (!alloc_dev(e.d_est_ff, M * 1024ULL * esz, g_last_err)) return false;
    if (!alloc_dev(e.d_est_vel_f32, M * 80ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_flow_mel_out, 80ULL * T2 * sizeof(float), g_last_err)) return false;
    return true;
}

static bool ensure_voc_buffers(LoudkitCudaEngine& e, int T_pad) {
    int target = std::max(T_pad, 512);
    if (target <= e.cap_voc_frames) return true;

    tfcuda::graph_clear(e.ctx);
    e.warmed_graphs.clear();
    e.cap_voc_frames = target;

    size_t T0 = (size_t)target;
    size_t N_wav = T0 * 480ULL;
    size_t N_stft = T0 * 120ULL + 1ULL;
    size_t feat_elems = std::max(T0 * 512ULL, N_stft * 64ULL);
    size_t poly_elems = T0 * 40ULL * 7ULL * 64ULL; // max across ups.0 (T0*16*256), ups.1 (8T0*11*128), ups.2 (40T0*7*64)

    if (!alloc_dev(e.d_voc_mel_in, 80ULL * T0 * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_seed, sizeof(uint64_t), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_mel_tc, T0 * 80ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_f0_a, T0 * 512ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_f0_b, T0 * 512ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_f0, T0 * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_frame_cum, 9ULL * T0 * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_phase_off, 9ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_source, N_wav * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_stft, N_stft * 18ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_x, feat_elems * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_acc, feat_elems * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_src, feat_elems * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_rb, feat_elems * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_mid, feat_elems * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_up_poly, poly_elems * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_post, N_stft * 18ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_istft_frames, N_stft * 16ULL * sizeof(float), g_last_err)) return false;
    if (!alloc_dev(e.d_voc_audio, N_wav * sizeof(float), g_last_err)) return false;
    return true;
}

// =========================================================================
// Stage 1: Voice Conditioning (LRU-8 Cached) & T3 Prefill / Decode
// =========================================================================

static uint16_t f32_to_f16_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u + ((mant >> 13) & 1u)) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t r = mant + 0x0FFFu + ((mant >> 13) & 1u);
    if (r & 0x800000u) { r = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (r >> 13));
}

static bool get_or_compute_cond(
    LoudkitCudaEngine& e,
    const float* speaker_emb,
    const int* prompt_tokens,
    int n_prompt,
    float emotion_adv,
    void*& out_d_cond)
{
    // Compute FNV-1a cache key over (speaker_emb, prompt_tokens, emotion_adv)
    uint64_t h = tfcuda::fnv1a64(speaker_emb, (size_t)e.cfg.speaker_dim * sizeof(float));
    uint64_t h2 = tfcuda::fnv1a64(prompt_tokens, (size_t)n_prompt * sizeof(int));
    uint64_t h3 = tfcuda::fnv1a64(&emotion_adv, sizeof(emotion_adv));
    uint64_t key = h ^ (h2 * 0x9e3779b97f4a7c15ULL) ^ (h3 * 0xbf58476d1ce4e5b9ULL);

    for (auto it = e.cond_cache.begin(); it != e.cond_cache.end(); ++it) {
        if (it->key == key) {
            CondCacheEntry entry = *it;
            e.cond_cache.erase(it);
            e.cond_cache.push_back(entry);
            out_d_cond = entry.d_cond;
            return true;
        }
    }

    if (!ensure_cond_scratch(e, n_prompt)) return false;

    void* d_cond = nullptr;
    if (e.cond_cache.size() >= 8) {
        d_cond = e.cond_cache.front().d_cond;
        e.cond_cache.erase(e.cond_cache.begin());
    } else {
        if (!alloc_dev(d_cond, 34ULL * 1024ULL * 2ULL, g_last_err)) return false;
    }

    // Upload speaker_emb (FP16) and prompt_tokens
    std::vector<uint16_t> spkr_f16((size_t)e.cfg.speaker_dim);
    for (int i = 0; i < e.cfg.speaker_dim; ++i) spkr_f16[(size_t)i] = f32_to_f16_host(speaker_emb[i]);
    cudaMemcpyAsync(e.d_cond_spkr_in, spkr_f16.data(), spkr_f16.size() * 2ULL, cudaMemcpyHostToDevice, e.ctx.stream);
    cudaMemcpyAsync(e.d_cond_ptoks, prompt_tokens, (size_t)n_prompt * sizeof(int), cudaMemcpyHostToDevice, e.ctx.stream);

    int D = 1024;
    // 1. spkr_enc: [1, speaker_dim] @ [1024, speaker_dim]^T + spkr_b
    if (!tfcuda::lt_gemm_nt(e.ctx, 1, D, e.cfg.speaker_dim,
            CUDA_R_16F, e.d_cond_spkr_in, CUDA_R_16F, e.t3_cond_spkr_w, CUDA_R_16F, e.d_cond_spkr_out)) {
        g_last_err = e.ctx.last_error; return false;
    }
    {
        int M1 = 1;
        void* args[] = { &e.d_cond_spkr_out, &e.t3_cond_spkr_b, &M1, &D };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_add_bias_f16, div_up(D / 4, 64), 1, 1, 64, 1, 1, 0, args)) {
            g_last_err = e.ctx.last_error; return false;
        }
    }

    // 2. prompt_emb = speech_emb[prompt_tokens] + speech_pos[0..n_prompt-1]
    {
        void* args[] = { &e.d_cond_ptoks, &e.t3_speech_emb, &e.t3_speech_pos, &e.d_cond_pemb, &n_prompt, &D };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_prompt_emb, div_up(D / 4, 64), (unsigned int)n_prompt, 1, 64, 1, 1, 0, args)) {
            g_last_err = e.ctx.last_error; return false;
        }
    }

    // Helper lambda for one PerceiverAttention pass: out = x1 + proj_out(attn(to_q(LN(x1)), to_k(LN(x2)), to_v(LN(x2))))
    auto run_perc_pass = [&](const void* x1, int Tq, const void* x2, int Tk, void* out_buf) -> bool {
        float eps = 1e-5f;
        void* a_lnq[] = { &x1, &e.t3_cond_perc_ln_w, &e.t3_cond_perc_ln_b, &e.d_cond_ln_q, &Tq, &eps };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_ln1024, (unsigned int)Tq, 1, 1, 128, 1, 1, 0, a_lnq)) return false;

        const void* kv_in = e.d_cond_ln_q;
        if (x2 != x1) {
            void* a_lnk[] = { &x2, &e.t3_cond_perc_ln_w, &e.t3_cond_perc_ln_b, &e.d_cond_ln_k, &Tk, &eps };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_ln1024, (unsigned int)Tk, 1, 1, 128, 1, 1, 0, a_lnk)) return false;
            kv_in = e.d_cond_ln_k;
        }

        if (!tfcuda::lt_gemm_nt(e.ctx, Tq, D, D, CUDA_R_16F, e.d_cond_ln_q, CUDA_R_16F, e.t3_cond_perc_qw, CUDA_R_16F, e.d_cond_q)) return false;
        {
            void* a[] = { &e.d_cond_q, &e.t3_cond_perc_qb, &Tq, &D };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_add_bias_f16, div_up(D / 4, 64), (unsigned int)Tq, 1, 64, 1, 1, 0, a)) return false;
        }
        if (!tfcuda::lt_gemm_nt(e.ctx, Tk, D, D, CUDA_R_16F, kv_in, CUDA_R_16F, e.t3_cond_perc_kw, CUDA_R_16F, e.d_cond_k)) return false;
        {
            void* a[] = { &e.d_cond_k, &e.t3_cond_perc_kb, &Tk, &D };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_add_bias_f16, div_up(D / 4, 64), (unsigned int)Tk, 1, 64, 1, 1, 0, a)) return false;
        }
        if (!tfcuda::lt_gemm_nt(e.ctx, Tk, D, D, CUDA_R_16F, kv_in, CUDA_R_16F, e.t3_cond_perc_vw, CUDA_R_16F, e.d_cond_v)) return false;
        {
            void* a[] = { &e.d_cond_v, &e.t3_cond_perc_vb, &Tk, &D };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_add_bias_f16, div_up(D / 4, 64), (unsigned int)Tk, 1, 64, 1, 1, 0, a)) return false;
        }

        void* a_attn[] = { &e.d_cond_q, &e.d_cond_k, &e.d_cond_v, &e.d_cond_attn, &Tq, &Tk };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_perc_attn, (unsigned int)Tq, 4, 1, 64, 1, 1, 0, a_attn)) return false;

        if (!tfcuda::lt_gemm_nt(e.ctx, Tq, D, D, CUDA_R_16F, e.d_cond_attn, CUDA_R_16F, e.t3_cond_perc_ow, CUDA_R_16F, e.d_cond_proj)) return false;

        // out_buf = x1 + d_cond_proj + perc_ob
        if (out_buf != x1) {
            cudaMemcpyAsync(out_buf, x1, (size_t)Tq * D * 2ULL, cudaMemcpyDeviceToDevice, e.ctx.stream);
        }
        void* a_res[] = { &out_buf, &e.d_cond_proj, &e.t3_cond_perc_ob, &Tq, &D };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_res_add_bias_f16, div_up(D / 4, 64), (unsigned int)Tq, 1, 64, 1, 1, 0, a_res)) return false;
        return true;
    };

    // Pass 1 (cross-attn: pre_attention_query[32] -> prompt_emb[n_prompt]) -> d_cond_res
    if (!run_perc_pass(e.t3_cond_perc_q, 32, e.d_cond_pemb, n_prompt, e.d_cond_res)) {
        g_last_err = e.ctx.last_error; return false;
    }
    // Pass 2 (self-attn: d_cond_res[32] -> d_cond_res[32]) in-place
    if (!run_perc_pass(e.d_cond_res, 32, e.d_cond_res, 32, e.d_cond_res)) {
        g_last_err = e.ctx.last_error; return false;
    }

    // 3. Assemble cond[34, 1024]
    {
        void* args[] = { &e.d_cond_spkr_out, &e.d_cond_res, &e.t3_cond_emo_w, &d_cond, &emotion_adv };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_asm_cond, div_up(D, 256), 34, 1, 256, 1, 1, 0, args)) {
            g_last_err = e.ctx.last_error; return false;
        }
    }

    e.cond_cache.push_back({ key, d_cond });
    out_d_cond = d_cond;
    return true;
}

// Run T3 prefill transformer on d_t3_pf_x [B, S, 1024] FP16 -> writes KV cache [0..S-1] and final-normed d_t3_pf_xn [B, S, 1024] FP16
static bool run_t3_prefill_stack(LoudkitCudaEngine& e, int B, int S) {
    int M = B * S;
    int D = e.cfg.hidden_size;
    int Ipad = e.cfg.intermediate_pad;
    int n_kv = e.cfg.n_kv_heads;
    int n_tot = e.cfg.n_heads + 2 * n_kv;
    int qkv_dim = n_tot * 64;
    int max_ctx = e.cap_t3_ctx;
    size_t kv_layer_elems = (size_t)B * (size_t)n_kv * (size_t)max_ctx * 64ULL;
    float eps = e.cfg.rms_norm_eps;
    const void* null_bias = nullptr;

    for (int l = 0; l < e.cfg.n_layers; ++l) {
        T3LayerW& lw = e.t3_layers[(size_t)l];
        void* d_kl = static_cast<uint8_t*>(e.d_t3_k) + (size_t)l * kv_layer_elems * 2ULL;
        void* d_vl = static_cast<uint8_t*>(e.d_t3_v) + (size_t)l * kv_layer_elems * 2ULL;

        // 1. RMSNorm -> d_t3_pf_xn
        {
            void* a[] = { &e.d_t3_pf_x, &lw.in_ln, &e.d_t3_pf_xn, &M, &eps };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_rmsnorm_pf, (unsigned int)M, 1, 1, 128, 1, 1, 0, a)) return false;
        }
        // 2. QKV GEMM
        if (!tfcuda::lt_gemm_nt(e.ctx, M, qkv_dim, D, CUDA_R_16F, e.d_t3_pf_xn, CUDA_R_16F, lw.qkv_w, CUDA_R_16F, e.d_t3_pf_qkv)) return false;
        // 3. RoPE + scatter KV
        {
            void* a[] = { &e.d_t3_pf_qkv, &e.t3_rope_inv_freq, &e.d_t3_pf_qrot, &d_kl, &d_vl, &B, &S, &n_kv, &max_ctx };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_pf_rope_kv, (unsigned int)n_tot, (unsigned int)M, 1, 32, 1, 1, 0, a)) return false;
        }
        // 4. Causal GQA Attention
        {
            void* a[] = { &e.d_t3_pf_qrot, &d_kl, &d_vl, &e.d_t3_pf_attn, &B, &S, &n_kv, &max_ctx };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_pf_gqa, (unsigned int)S, (unsigned int)e.cfg.n_heads, (unsigned int)B, 32, 1, 1, 0, a)) return false;
        }
        // 5. O proj + residual add
        if (!tfcuda::lt_gemm_nt(e.ctx, M, D, D, CUDA_R_16F, e.d_t3_pf_attn, CUDA_R_16F, lw.o_w, CUDA_R_16F, e.d_t3_pf_o)) return false;
        {
            void* a[] = { &e.d_t3_pf_x, &e.d_t3_pf_o, &null_bias, &M, &D };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_res_add_bias_f16, div_up(D / 4, 64), (unsigned int)M, 1, 64, 1, 1, 0, a)) return false;
        }
        // 6. Post-attn RMSNorm
        {
            void* a[] = { &e.d_t3_pf_x, &lw.post_ln, &e.d_t3_pf_xn, &M, &eps };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_rmsnorm_pf, (unsigned int)M, 1, 1, 128, 1, 1, 0, a)) return false;
        }
        // 7. Gate+Up GEMM -> SwiGLU -> Down GEMM + residual add
        if (!tfcuda::lt_gemm_nt(e.ctx, M, 2 * Ipad, D, CUDA_R_16F, e.d_t3_pf_xn, CUDA_R_16F, lw.gate_up_w, CUDA_R_16F, e.d_t3_pf_gu)) return false;
        {
            void* a[] = { &e.d_t3_pf_gu, &e.d_t3_pf_act, &M, &Ipad };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_swiglu_pf, div_up(Ipad / 4, 64), (unsigned int)M, 1, 64, 1, 1, 0, a)) return false;
        }
        if (!tfcuda::lt_gemm_nt(e.ctx, M, D, Ipad, CUDA_R_16F, e.d_t3_pf_act, CUDA_R_16F, lw.down_w, CUDA_R_16F, e.d_t3_pf_o)) return false;
        {
            void* a[] = { &e.d_t3_pf_x, &e.d_t3_pf_o, &null_bias, &M, &D };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_res_add_bias_f16, div_up(D / 4, 64), (unsigned int)M, 1, 64, 1, 1, 0, a)) return false;
        }
    }

    // Final RMSNorm -> d_t3_pf_xn [B, S, 1024] FP16
    void* a_fn[] = { &e.d_t3_pf_x, &e.t3_final_norm, &e.d_t3_pf_xn, &M, &eps };
    return tfcuda::launch_kernel(e.ctx, e.fn_t3_rmsnorm_pf, (unsigned int)M, 1, 1, 128, 1, 1, 0, a_fn);
}

// Helper: launch T3 decode linear GEMV in selected quant_mode (0=FP16, 1=BF12, 2=Q8)
// When rms_w != nullptr (K == 1024), fuses RMSNorm(1024) directly into SMEM sX!
static bool launch_t3_dec_gemv(
    LoudkitCudaEngine& e,
    int quant_mode,
    const void* d_x,
    const void* rms_w,
    const void* w_f16,
    int bf12_idx,
    Q8Mat& q8,
    void* d_y,
    int N, int K,
    int epi, int check_valid_second)
{
    float eps = e.cfg.rms_norm_eps;
    if (quant_mode == 1 && e.bf12_pool.ready) {
        const tfcuda::Bf12Mat& bm = e.bf12_pool.mats[(size_t)bf12_idx];
        const void* hi8 = e.bf12_pool.d_hi8 + bm.hi8_off;
        const void* lo4 = e.bf12_pool.d_lo4 + bm.lo4_off;
        const void* ep  = e.bf12_pool.d_esc_ptr + bm.esc_ptr_off;
        const void* ec  = e.bf12_pool.d_esc_col + bm.esc_col_off;
        const void* ev  = e.bf12_pool.d_esc_val + bm.esc_val_off;
        int n_esc = bm.n_esc;
        void* a[] = { &e.d_t3_state, &d_x, &rms_w, &hi8, &lo4, &ep, &ec, &ev, &d_y, &N, &K, &n_esc, &epi, &check_valid_second, &eps };
        return tfcuda::launch_kernel(e.ctx, e.fn_t3_gemv_bf12, div_up(N, 4), 1, 1, 128, 1, 1, 0, a);
    }
    if (quant_mode == 2 && q8.d_q != nullptr) {
        void* a[] = { &e.d_t3_state, &d_x, &rms_w, &q8.d_q, &q8.d_s, &d_y, &N, &K, &epi, &check_valid_second, &eps };
        return tfcuda::launch_kernel(e.ctx, e.fn_t3_gemv_q8, div_up(N, 4), 1, 1, 128, 1, 1, 0, a);
    }
    const int matrix = e.note_matrix(w_f16, (size_t)N * K * 2);
    if (epi == 4) {
        void* a[] = { &e.d_t3_state, &d_x, &rms_w, &w_f16, &d_y, &N, &K, &check_valid_second, &eps, (void*)&matrix };
        return tfcuda::launch_kernel(e.ctx, e.fn_t3_gemv_f16_lm, div_up(N, 8), 1, 1, 128, 1, 1, 0, a);
    }
    const void* null_bias = nullptr;
    void* a[] = { &e.d_t3_state, &d_x, &rms_w, &w_f16, &null_bias, &d_y, &N, &K, &epi, &eps, (void*)&matrix };
    return tfcuda::launch_kernel(e.ctx, e.fn_t3_gemv_f16, div_up(N, 4), 1, 1, 128, 1, 1, 0, a);
}

static bool launch_t3_dec_swiglu(LoudkitCudaEngine& e, int quant_mode, T3LayerW& lw) {
    int Ipad = e.cfg.intermediate_pad;
    int D = e.cfg.hidden_size;
    float eps = e.cfg.rms_norm_eps;
    if (quant_mode == 1 && e.bf12_pool.ready) {
        const tfcuda::Bf12Mat& bm = e.bf12_pool.mats[(size_t)lw.bf12_gu];
        const void* hi8 = e.bf12_pool.d_hi8 + bm.hi8_off;
        const void* lo4 = e.bf12_pool.d_lo4 + bm.lo4_off;
        const void* ep  = e.bf12_pool.d_esc_ptr + bm.esc_ptr_off;
        const void* ec  = e.bf12_pool.d_esc_col + bm.esc_col_off;
        const void* ev  = e.bf12_pool.d_esc_val + bm.esc_val_off;
        int n_esc = bm.n_esc;
        void* a[] = { &e.d_t3_state, &e.d_t3_dec_x, &lw.post_ln, &hi8, &lo4, &ep, &ec, &ev, &e.d_t3_dec_mlp, &Ipad, &D, &n_esc, &eps };
        return tfcuda::launch_kernel(e.ctx, e.fn_t3_gemv_bf12_swiglu, div_up(Ipad, 4), 1, 1, 128, 1, 1, 0, a);
    }
    if (quant_mode == 2 && lw.q8_gu.d_q != nullptr) {
        void* a[] = { &e.d_t3_state, &e.d_t3_dec_x, &lw.post_ln, &lw.q8_gu.d_q, &lw.q8_gu.d_s, &e.d_t3_dec_mlp, &Ipad, &D, &eps };
        return tfcuda::launch_kernel(e.ctx, e.fn_t3_gemv_q8_swiglu, div_up(Ipad, 4), 1, 1, 128, 1, 1, 0, a);
    }
    const int matrix = e.note_matrix(lw.gate_up_w, (size_t)Ipad * D * 4);
    void* a[] = { &e.d_t3_state, &e.d_t3_dec_x, &lw.post_ln, &lw.gate_up_w, &e.d_t3_dec_mlp, &Ipad, &D, &eps, (void*)&matrix };
    return tfcuda::launch_kernel(e.ctx, e.fn_t3_gemv_f16_swiglu, div_up(Ipad, 4), 1, 1, 128, 1, 1, 0, a);
}

// One full T3 decode transformer step: embed -> L fused layers (5 kernels/L) -> head(s) (+ optional sampler)
static bool run_t3_decode_one_slot(
    LoudkitCudaEngine& e, int quant_mode, int B, bool fused, bool run_sampler)
{
    int D = e.cfg.hidden_size;
    int Ipad = e.cfg.intermediate_pad;
    int n_kv = e.cfg.n_kv_heads;
    int n_tot = e.cfg.n_heads + 2 * n_kv;
    int qkv_dim = n_tot * 64;
    int max_ctx = e.cap_t3_ctx;
    int V = e.cfg.speech_vocab;
    size_t kv_layer_elems = (size_t)B * (size_t)n_kv * (size_t)max_ctx * 64ULL;
    float eps = e.cfg.rms_norm_eps;
    const void* null_rms = nullptr;

    // 1. Token + pos embedding into d_t3_dec_x [B, 1024] FP32
    if (!fused) {
        void* a[] = { &e.d_t3_state, &e.t3_speech_emb, &e.t3_speech_pos, &e.d_t3_dec_x };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_dec_emb_single, div_up(D / 4, 64), (unsigned int)B, 1, 64, 1, 1, 0, a)) return false;
    } else {
        void* a_prep[] = { &e.d_t3_state, &e.t3_speech_emb, &e.t3_speech_pos, &e.d_t3_dec_cat, &e.d_t3_dec_x };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_dec_emb_pair, div_up(D / 4, 64), 1, 1, 64, 1, 1, 0, a_prep)) return false;
        int K2048 = 2 * D;
        int epi_gelu = 2;
        int matrix = e.note_matrix(e.t3_fuse0_w, (size_t)D * K2048 * 2);
        void* a_f0[] = { &e.d_t3_state, &e.d_t3_dec_cat, &null_rms, &e.t3_fuse0_w, &e.t3_fuse0_b, &e.d_t3_dec_fmid, &D, &K2048, &epi_gelu, &eps, &matrix };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_gemv_f16, div_up(D, 4), 1, 1, 128, 1, 1, 0, a_f0)) return false;
        int epi_resb = 3;
        int matrix2 = e.note_matrix(e.t3_fuse2_w, (size_t)D * D * 2);
        void* a_f2[] = { &e.d_t3_state, &e.d_t3_dec_fmid, &null_rms, &e.t3_fuse2_w, &e.t3_fuse2_b, &e.d_t3_dec_x, &D, &D, &epi_resb, &eps, &matrix2 };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_gemv_f16, div_up(D, 4), 1, 1, 128, 1, 1, 0, a_f2)) return false;
    }

    // 2. Transformer layers (5 kernels/layer: RMS+QKV -> RoPE+KV+8wGQA -> O+res -> RMS+SwiGLU -> Down+res!)
    for (int l = 0; l < e.cfg.n_layers; ++l) {
        T3LayerW& lw = e.t3_layers[(size_t)l];
        void* d_kl = static_cast<uint8_t*>(e.d_t3_k) + (size_t)l * kv_layer_elems * 2ULL;
        void* d_vl = static_cast<uint8_t*>(e.d_t3_v) + (size_t)l * kv_layer_elems * 2ULL;

        if (!launch_t3_dec_gemv(e, quant_mode, e.d_t3_dec_x, lw.in_ln, lw.qkv_w, lw.bf12_qkv, lw.q8_qkv,
                                e.d_t3_dec_qkv, qkv_dim, D, 0, 0)) return false;
        {
            int s_split = std::max(1, std::min(16, 64 / n_kv));
            void* a_sp[] = { &e.d_t3_state, &e.d_t3_dec_qkv, &e.t3_rope_inv_freq, &d_kl, &d_vl, &e.d_t3_dec_gqa_part, &n_kv, &max_ctx, &s_split };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_dec_gqa_split, (unsigned int)(n_kv * s_split), (unsigned int)B, 1, 256, 1, 1, 0, a_sp)) return false;
            void* a_rd[] = { &e.d_t3_state, &e.d_t3_dec_gqa_part, &e.d_t3_dec_attn, &s_split };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_dec_gqa_reduce, (unsigned int)e.cfg.n_heads, (unsigned int)B, 1, 32, 1, 1, 0, a_rd)) return false;
        }
        if (!launch_t3_dec_gemv(e, quant_mode, e.d_t3_dec_attn, nullptr, lw.o_w, lw.bf12_o, lw.q8_o,
                                e.d_t3_dec_x, D, D, 1, 0)) return false;
        if (!launch_t3_dec_swiglu(e, quant_mode, lw)) return false;
        if (!launch_t3_dec_gemv(e, quant_mode, e.d_t3_dec_mlp, nullptr, lw.down_w, lw.bf12_down, lw.q8_down,
                                e.d_t3_dec_x, D, Ipad, 1, 0)) return false;
    }

    // 3 & 4. Final RMSNorm + speech_head (fused in single mode; separate in fusion_mtp2 so head2 reuses d_t3_dec_xn!)
    if (!fused) {
        if (!launch_t3_dec_gemv(e, quant_mode, e.d_t3_dec_x, e.t3_final_norm, e.t3_speech_head, e.bf12_head, e.q8_head,
                                e.d_t3_dec_logits, V, D, 4, 0)) return false;
    } else {
        {
            void* a[] = { &e.d_t3_state, &e.d_t3_dec_x, &e.t3_final_norm, &e.d_t3_dec_xn, &eps };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_dec_rms, (unsigned int)B, 1, 1, 128, 1, 1, 0, a)) return false;
        }
        if (!launch_t3_dec_gemv(e, quant_mode, e.d_t3_dec_xn, nullptr, e.t3_speech_head, e.bf12_head, e.q8_head,
                                e.d_t3_dec_logits, V, D, 4, 0)) return false;
    }

    if (!run_sampler) return true;

    // 5. On-GPU FP64 sampler (+ head2 + second draw in fusion_mtp2!)
    int role1 = fused ? 1 : 0;
    {
        void* a[] = { &e.d_t3_state, &e.d_t3_dec_logits, &e.d_t3_seen, &e.d_t3_silence,
                      &e.d_t3_sbuf, &e.d_t3_out_toks, &V, &role1 };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_sample_f64, 1, 1, 1, 256, 1, 1, 0, a)) return false;
    }
    if (fused) {
        {
            void* a[] = { &e.d_t3_state, &e.d_t3_dec_xn, &e.t3_speech_emb, &e.d_t3_dec_cat };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_dec_cat_h2, div_up(D / 4, 64), 1, 1, 64, 1, 1, 0, a)) return false;
        }
        int K2048 = 2 * D;
        if (!launch_t3_dec_gemv(e, quant_mode, e.d_t3_dec_cat, nullptr, e.t3_head2_w, e.bf12_head2, e.q8_head2,
                                e.d_t3_dec_logits, V, K2048, 4, 1)) return false;
        int role2 = 2;
        void* a[] = { &e.d_t3_state, &e.d_t3_dec_logits, &e.d_t3_seen, &e.d_t3_silence,
                      &e.d_t3_sbuf, &e.d_t3_out_toks, &V, &role2 };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_t3_sample_f64, 1, 1, 1, 256, 1, 1, 0, a)) return false;
    }
    return true;
}

// =========================================================================
// Stage 2: Flow Conformer Encoder (STRICT FP32) + 1D U-Net Estimator
// =========================================================================

static bool run_flow_conformer_block(
    LoudkitCudaEngine& e, FlowEncBlockW& blk, int T, void* d_x)
{
    int D = 512;
    int D3 = 1536;
    int FF = 2048;
    int Lpos = 2 * T - 1;
    float eps_conf = 1e-12f;
    float post_one = 1.0f;
    const void* null_p = nullptr;

    // 1. norm_mha(x) -> d_fenc_n
    {
        void* a[] = { &d_x, &null_p, &blk.norm_mha_w, &blk.norm_mha_b, &e.d_fenc_n, &T, &eps_conf, &post_one };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_ln512, (unsigned int)T, 1, 1, 128, 1, 1, 0, a)) return false;
    }
    // 2. QKV GEMM [T, 512] -> [T, 1536] FP32
    if (!tfcuda::lt_gemm_nt(e.ctx, T, D3, D, CUDA_R_32F, e.d_fenc_n, CUDA_R_32F, blk.qkv_w, CUDA_R_32F, e.d_fenc_qkv)) return false;
    // 3. Pos projection [2T-1, 512] -> [2T-1, 512] FP32
    if (!tfcuda::lt_gemm_nt(e.ctx, Lpos, D, D, CUDA_R_32F, e.d_fenc_pos, CUDA_R_32F, blk.pos_w, CUDA_R_32F, e.d_fenc_pos_p)) return false;
    // 4. O(T)-memory Flash-RelPosAttention FP32
    {
        void* a[] = { &e.d_fenc_qkv, &blk.qkv_b, &e.d_fenc_pos_p, &blk.pos_u, &blk.pos_v, &e.d_fenc_attn, &T };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_relpos_attn, div_up(T, 32), 8, 1, 128, 1, 1, 0, a)) return false;
    }
    // 5. Out proj -> bias + residual into d_x
    if (!tfcuda::lt_gemm_nt(e.ctx, T, D, D, CUDA_R_32F, e.d_fenc_attn, CUDA_R_32F, blk.out_w, CUDA_R_32F, e.d_fenc_n)) return false;
    {
        int act_none = 0;
        void* a[] = { &e.d_fenc_n, &blk.out_b, &d_x, &T, &D, &act_none };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_bias_act_res, div_up(D / 4, 64), (unsigned int)T, 1, 64, 1, 1, 0, a)) return false;
        cudaMemcpyAsync(d_x, e.d_fenc_n, (size_t)T * D * sizeof(float), cudaMemcpyDeviceToDevice, e.ctx.stream);
    }
    // 6. norm_ff(x) -> d_fenc_n
    {
        void* a[] = { &d_x, &null_p, &blk.norm_ff_w, &blk.norm_ff_b, &e.d_fenc_n, &T, &eps_conf, &post_one };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_ln512, (unsigned int)T, 1, 1, 128, 1, 1, 0, a)) return false;
    }
    // 7. FF1 [T, 512] -> [T, 2048] + bias + SiLU
    if (!tfcuda::lt_gemm_nt(e.ctx, T, FF, D, CUDA_R_32F, e.d_fenc_n, CUDA_R_32F, blk.ff1_w, CUDA_R_32F, e.d_fenc_ff)) return false;
    {
        int act_silu = 2;
        void* a[] = { &e.d_fenc_ff, &blk.ff1_b, &null_p, &T, &FF, &act_silu };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_bias_act_res, div_up(FF / 4, 64), (unsigned int)T, 1, 64, 1, 1, 0, a)) return false;
    }
    // 8. FF2 [T, 2048] -> [T, 512] + bias + residual into d_x
    if (!tfcuda::lt_gemm_nt(e.ctx, T, D, FF, CUDA_R_32F, e.d_fenc_ff, CUDA_R_32F, blk.ff2_w, CUDA_R_32F, e.d_fenc_n)) return false;
    {
        int act_none = 0;
        void* a[] = { &e.d_fenc_n, &blk.ff2_b, &d_x, &T, &D, &act_none };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_bias_act_res, div_up(D / 4, 64), (unsigned int)T, 1, 64, 1, 1, 0, a)) return false;
        cudaMemcpyAsync(d_x, e.d_fenc_n, (size_t)T * D * sizeof(float), cudaMemcpyDeviceToDevice, e.ctx.stream);
    }
    return true;
}

static bool launch_est_causal_conv3(
    LoudkitCudaEngine& e,
    const void* d_in,
    const void* d_w,
    const void* d_b,
    void* d_out_f32,
    int B_est, int T2, int C_in)
{
    int C_out = 256;
    int K_sz = 3, dil = 1, pad = 2;
    if (!e.cfg.estimator_fp32) {
        void* a[] = { &d_in, &d_w, &d_b, &d_out_f32, &T2, &C_in, &C_out };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_est_conv3, div_up(C_out, 64), div_up(T2, 64), (unsigned int)B_est, 128, 1, 1, (64 + 2 + 3 * 64) * 160, a)) return false;
        return true;
    } else {
        const void* null_p = nullptr;
        void* null_mrf = nullptr;
        int in_act = 0, out_epi = 0;
        float zero = 0.0f, one = 1.0f;
        unsigned int smem = (unsigned int)(((64 + 2) * 17 + 64 * 17) * sizeof(float));
        for (int b = 0; b < B_est; ++b) {
            const void* xb = static_cast<const uint8_t*>(d_in) + (size_t)b * T2 * C_in * 4ULL;
            void* ob = static_cast<uint8_t*>(d_out_f32) + (size_t)b * T2 * C_out * 4ULL;
            void* a[] = { &xb, &null_p, &d_w, &d_b, &ob, &null_p, &null_mrf,
                          &T2, &C_in, &C_out, &K_sz, &dil, &pad, &in_act, &zero, &out_epi, &one };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_voc_conv_tile,
                    div_up(C_out, 64), div_up(T2, 64), 1, 16, 16, 1, smem, a)) return false;
        }
        return true;
    }
}

static bool run_flow_est_stage(
    LoudkitCudaEngine& e,
    int s_idx,
    const void* d_in_act,
    int B_est, int T2,
    const void* d_times)
{
    FlowEstStageW& st = e.fest_stages[s_idx];
    int M = B_est * T2;
    int C_in = st.c_in;
    int D = 256;
    const void* null_p = nullptr;
    void* null_mut = nullptr;

    if (!e.cfg.estimator_fp32) {
        // 1. The time embedding of this step and stage, [B_est, 256] FP16
        const void* t_proj = static_cast<const uint8_t*>(d_times) + (size_t)s_idx * B_est * D * 2;
        // 2. res_conv FIRST (before block1 writes e.d_est_act, which aliases d_in_act on mid stages!). Its bias is added in 4.
        if (!tfcuda::lt_gemm_nt(e.ctx, M, D, C_in, CUDA_R_16F, d_in_act, CUDA_R_16F, st.res_w, CUDA_R_32F, e.d_est_res_f32)) return false;
        // 3. block1: causal conv3 -> LN + Mish + t_proj -> d_est_act FP16
        if (!launch_est_causal_conv3(e, d_in_act, st.b1_c_w, st.b1_c_b, e.d_est_conv_f32, B_est, T2, C_in)) return false;
        {
            void* a[] = { &e.d_est_conv_f32, &st.b1_ln_w, &st.b1_ln_b, &t_proj,
                          &null_p, &e.d_est_act, &null_mut, &T2, &B_est };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_est_ln256_mish_f16, (unsigned int)M, 1, 1, 64, 1, 1, 0, a)) return false;
        }
        // 4. block2: causal conv3 -> LN + Mish + residual -> d_est_h_f32 FP32, and its norm1 -> d_est_act FP16
        if (!launch_est_causal_conv3(e, e.d_est_act, st.b2_c_w, st.b2_c_b, e.d_est_conv_f32, B_est, T2, D)) return false;
        {
            FlowEstTfW& t0 = st.tf[0];
            void* a[] = { &e.d_est_conv_f32, &st.b2_ln_w, &st.b2_ln_b, &e.d_est_res_f32, &st.res_b,
                          &t0.n1_w, &t0.n1_b, &e.d_est_h_f32, &e.d_est_act };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_est_ln256_mish_res_ln_f16, (unsigned int)M, 1, 1, 64, 1, 1, 0, a)) return false;
        }
        // 5. 4x TransformerBlocks (fused residual+bias+next-LN cuts DRAM in half!)
        for (int ti = 0; ti < 4; ++ti) {
            FlowEstTfW& tb = st.tf[ti];
            // QKV [M, 256] -> [M, 1536] FP16
            {
                int N1536 = 1536;
                void* a[] = { &e.d_est_act, &tb.qkv_w, &e.d_est_qkv, &M, &D, &N1536 };
                if (!tfcuda::launch_kernel(e.ctx, e.fn_est_qkv, div_up(N1536, 64), div_up(M, 64), 1, 128, 1, 1, (64 + 64) * 160, a)) return false;
            }
            // Register-resident Ampere MMA FlashAttention-2 [B, T2, 1536] -> [B, T2, 512] FP16
            {
                void* a[] = { &e.d_est_qkv, &e.d_est_attn, &B_est, &T2 };
                if (!tfcuda::launch_kernel(e.ctx, e.fn_est_flash_attn2, div_up(T2, 64), 8, (unsigned int)B_est, 128, 1, 1, 0, a)) return false;
            }
            // Out proj [M, 512] -> [M, 256] FP16
            if (!tfcuda::lt_gemm_nt(e.ctx, M, D, 512, CUDA_R_16F, e.d_est_attn, CUDA_R_16F, tb.out_w, CUDA_R_16F, e.d_est_proj)) return false;
            // Fused residual(h_f32) + out_b + norm3 -> d_est_act FP16
            {
                void* a[] = { &e.d_est_h_f32, &e.d_est_proj, &tb.out_b, &tb.n3_w, &tb.n3_b, &e.d_est_act, &M };
                if (!tfcuda::launch_kernel(e.ctx, e.fn_est_res_bias_ln_f16, (unsigned int)M, 1, 1, 64, 1, 1, 0, a)) return false;
            }
            // FF1 [M, 256] -> [M, 1024] FP16 + bias + exact GELU
            {
                int N1024 = 1024;
                void* a[] = { &e.d_est_act, &tb.ff1_w, &tb.ff1_b, &e.d_est_ff, &M, &D, &N1024 };
                if (!tfcuda::launch_kernel(e.ctx, e.fn_est_ff1, div_up(N1024, 64), div_up(M, 64), 1, 128, 1, 1, (64 + 64) * 160, a)) return false;
            }
            // FF2 [M, 1024] -> [M, 256] FP16
            if (!tfcuda::lt_gemm_nt(e.ctx, M, D, 1024, CUDA_R_16F, e.d_est_ff, CUDA_R_16F, tb.ff2_w, CUDA_R_16F, e.d_est_proj)) return false;
            // Fused residual(h_f32) + ff2_b + (next n1 OR raw cast to d_est_act!)
            const void* nxt_w = (ti < 3) ? st.tf[ti + 1].n1_w : nullptr;
            const void* nxt_b = (ti < 3) ? st.tf[ti + 1].n1_b : nullptr;
            void* a[] = { &e.d_est_h_f32, &e.d_est_proj, &tb.ff2_b, &nxt_w, &nxt_b, &e.d_est_act, &M };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_est_res_bias_ln_f16, (unsigned int)M, 1, 1, 64, 1, 1, 0, a)) return false;
        }
        // Save skip BEFORE tail conv for S0 (down_block)!
        if (s_idx == 0) {
            cudaMemcpyAsync(e.d_est_skip_f32, e.d_est_h_f32, (size_t)M * D * sizeof(float), cudaMemcpyDeviceToDevice, e.ctx.stream);
        }
        if (st.has_tail) {
            if (!launch_est_causal_conv3(e, e.d_est_act, st.tail_w, st.tail_b, e.d_est_conv_f32, B_est, T2, D)) return false;
            int total = M * D;
            void* a[] = { &e.d_est_conv_f32, &e.d_est_act, &total };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_cast_f32_to_f16, div_up(total, 256), 1, 1, 256, 1, 1, 0, a)) return false;
        }
        return true;
    } else {
        // Optional strict FP32 estimator path (when packed with estimator_fp32=1)
        if (!tfcuda::lt_gemm_nt(e.ctx, B_est, D, 1024, CUDA_R_32F, e.d_est_t_mish, CUDA_R_32F, st.t_w, CUDA_R_32F, e.d_est_t_proj)) return false;
        {
            int act_none = 0;
            void* a[] = { &e.d_est_t_proj, &st.t_b, &null_p, &B_est, &D, &act_none };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_bias_act_res, div_up(D / 4, 64), (unsigned int)B_est, 1, 64, 1, 1, 0, a)) return false;
        }
        // res_conv FIRST before block1 overwrites e.d_est_act!
        if (!tfcuda::lt_gemm_nt(e.ctx, M, D, C_in, CUDA_R_32F, d_in_act, CUDA_R_32F, st.res_w, CUDA_R_32F, e.d_est_res_f32)) return false;
        {
            int act_none = 0;
            void* a[] = { &e.d_est_res_f32, &st.res_b, &null_p, &M, &D, &act_none };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_bias_act_res, div_up(D / 4, 64), (unsigned int)M, 1, 64, 1, 1, 0, a)) return false;
        }
        if (!launch_est_causal_conv3(e, d_in_act, st.b1_c_w, st.b1_c_b, e.d_est_conv_f32, B_est, T2, C_in)) return false;
        {
            void* a[] = { &e.d_est_conv_f32, &st.b1_ln_w, &st.b1_ln_b, &e.d_est_t_proj, &null_p, &e.d_est_act, &T2, &B_est };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_est_ln256_mish_f32, (unsigned int)M, 1, 1, 64, 1, 1, 0, a)) return false;
        }
        if (!launch_est_causal_conv3(e, e.d_est_act, st.b2_c_w, st.b2_c_b, e.d_est_conv_f32, B_est, T2, D)) return false;
        {
            void* a[] = { &e.d_est_conv_f32, &st.b2_ln_w, &st.b2_ln_b, &null_p, &e.d_est_res_f32, &e.d_est_h_f32, &T2, &B_est };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_est_ln256_mish_f32, (unsigned int)M, 1, 1, 64, 1, 1, 0, a)) return false;
        }
        for (int ti = 0; ti < 4; ++ti) {
            FlowEstTfW& tb = st.tf[ti];
            {
                void* a[] = { &e.d_est_h_f32, &tb.n1_w, &tb.n1_b, &e.d_est_act, &M };
                if (!tfcuda::launch_kernel(e.ctx, e.fn_est_ln256_f32, (unsigned int)M, 1, 1, 64, 1, 1, 0, a)) return false;
            }
            if (!tfcuda::lt_gemm_nt(e.ctx, M, 1536, D, CUDA_R_32F, e.d_est_act, CUDA_R_32F, tb.qkv_w, CUDA_R_32F, e.d_est_qkv)) return false;
            {
                void* a[] = { &e.d_est_qkv, &e.d_est_attn, &B_est, &T2 };
                if (!tfcuda::launch_kernel(e.ctx, e.fn_est_attn_f32, (unsigned int)T2, 8, (unsigned int)B_est, 32, 1, 1, 0, a)) return false;
            }
            if (!tfcuda::lt_gemm_nt(e.ctx, M, D, 512, CUDA_R_32F, e.d_est_attn, CUDA_R_32F, tb.out_w, CUDA_R_32F, e.d_est_proj)) return false;
            {
                int act_none = 0;
                void* a[] = { &e.d_est_proj, &tb.out_b, &e.d_est_h_f32, &M, &D, &act_none };
                if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_bias_act_res, div_up(D / 4, 64), (unsigned int)M, 1, 64, 1, 1, 0, a)) return false;
                cudaMemcpyAsync(e.d_est_h_f32, e.d_est_proj, (size_t)M * D * sizeof(float), cudaMemcpyDeviceToDevice, e.ctx.stream);
            }
            {
                void* a[] = { &e.d_est_h_f32, &tb.n3_w, &tb.n3_b, &e.d_est_act, &M };
                if (!tfcuda::launch_kernel(e.ctx, e.fn_est_ln256_f32, (unsigned int)M, 1, 1, 64, 1, 1, 0, a)) return false;
            }
            if (!tfcuda::lt_gemm_nt(e.ctx, M, 1024, D, CUDA_R_32F, e.d_est_act, CUDA_R_32F, tb.ff1_w, CUDA_R_32F, e.d_est_ff)) return false;
            {
                int N1024 = 1024;
                void* a[] = { &e.d_est_ff, &tb.ff1_b, &M, &N1024 };
                if (!tfcuda::launch_kernel(e.ctx, e.fn_est_bias_gelu_f32, div_up(N1024 / 4, 64), (unsigned int)M, 1, 64, 1, 1, 0, a)) return false;
            }
            if (!tfcuda::lt_gemm_nt(e.ctx, M, D, 1024, CUDA_R_32F, e.d_est_ff, CUDA_R_32F, tb.ff2_w, CUDA_R_32F, e.d_est_proj)) return false;
            {
                int act_none = 0;
                void* a[] = { &e.d_est_proj, &tb.ff2_b, &e.d_est_h_f32, &M, &D, &act_none };
                if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_bias_act_res, div_up(D / 4, 64), (unsigned int)M, 1, 64, 1, 1, 0, a)) return false;
                cudaMemcpyAsync(e.d_est_h_f32, e.d_est_proj, (size_t)M * D * sizeof(float), cudaMemcpyDeviceToDevice, e.ctx.stream);
            }
        }
        if (s_idx == 0) {
            cudaMemcpyAsync(e.d_est_skip_f32, e.d_est_h_f32, (size_t)M * D * sizeof(float), cudaMemcpyDeviceToDevice, e.ctx.stream);
        }
        if (st.has_tail) {
            if (!launch_est_causal_conv3(e, e.d_est_h_f32, st.tail_w, st.tail_b, e.d_est_act, B_est, T2, D)) return false;
        } else {
            cudaMemcpyAsync(e.d_est_act, e.d_est_h_f32, (size_t)M * D * sizeof(float), cudaMemcpyDeviceToDevice, e.ctx.stream);
        }
        return true;
    }
}

// The time embeddings of all steps for the FP16 estimator. Runs outside of a graph capture, once per grid and batch.
static bool flow_times(LoudkitCudaEngine& e, const std::vector<float>& grid, int B_est, const void*& out)
{
    void*& table = e.est_times[{grid, B_est}];
    out = table;
    if (table) return true;
    const int steps = (int)grid.size() - 1, stages = 14, D = 256;
    const size_t bytes = (size_t)B_est * D * 2;
    void* made = nullptr;
    if (!alloc_dev(made, steps * stages * bytes, g_last_err)) return false;
    table = made;
    const auto fill = [&](int step) {
        float t0 = grid[(size_t)step];
        {
            void* a[] = { &t0, &e.d_est_t_sin, &B_est };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_est_sin_t_f16, (unsigned int)B_est, 1, 1, 160, 1, 1, 0, a)) return false;
        }
        if (!tfcuda::lt_gemm_nt(e.ctx, B_est, 1024, 320, CUDA_R_16F, e.d_est_t_sin, CUDA_R_16F, e.fest_time_l1_w, CUDA_R_16F, e.d_est_t_mid)) return false;
        {
            int N1024 = 1024;
            void* a[] = { &e.d_est_t_mid, &e.fest_time_l1_b, &B_est, &N1024 };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_est_bias_silu_f16, div_up(N1024 / 4, 64), (unsigned int)B_est, 1, 64, 1, 1, 0, a)) return false;
        }
        if (!tfcuda::lt_gemm_nt(e.ctx, B_est, 1024, 1024, CUDA_R_16F, e.d_est_t_mid, CUDA_R_16F, e.fest_time_l2_w, CUDA_R_16F, e.d_est_t_emb)) return false;
        {
            int N1024 = 1024;
            void* a[] = { &e.d_est_t_emb, &e.fest_time_l2_b, &e.d_est_t_mish, &B_est, &N1024 };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_est_bias_mish_f16, div_up(N1024 / 4, 64), (unsigned int)B_est, 1, 64, 1, 1, 0, a)) return false;
        }
        for (int s = 0; s < stages; ++s) {
            FlowEstStageW& st = e.fest_stages[s];
            void* to = static_cast<uint8_t*>(made) + ((size_t)step * stages + s) * bytes;
            if (!tfcuda::lt_gemm_nt(e.ctx, B_est, D, 1024, CUDA_R_16F, e.d_est_t_mish, CUDA_R_16F, st.t_w, CUDA_R_16F, to)) return false;
            void* a[] = { &to, &st.t_b, (void*)&B_est, (void*)&D };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_add_bias_f16, div_up(D / 4, 64), (unsigned int)B_est, 1, 64, 1, 1, 0, a)) return false;
        }
        return true;
    };
    for (int step = 0; step < steps; ++step) {
        if (!fill(step)) {
            free_dev(table);
            e.est_times.erase({grid, B_est});
            return false;
        }
    }
    out = made;
    return true;
}

// Execute full Flow body (prior + spk + Conformer FP32 + K Estimator Euler steps) — 100% Graph-Capturable!
static bool run_flow_body(
    LoudkitCudaEngine& e,
    int T_tok,
    int B_est,
    const std::vector<float>& grid,
    float guidance_rate,
    bool skip_estimator,
    bool given_prior = false,
    const void* times = nullptr)
{
    int T1 = T_tok;
    int T2 = 2 * T_tok;
    int D = 512;
    int M = B_est * T2;
    const void* null_p = nullptr;
    void* null_mut = nullptr;

    // 1. Prior Gaussian field [80, T2] FP32 from device seed, unless the caller's is in place
    if (!given_prior) {
        uint32_t stream_id = 0u;
        int rows = 80;
        int quads = (T2 + 3) >> 2;
        void* a[] = { &e.d_flow_seed, &stream_id, &rows, &T2, &e.d_est_x_ct };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_philox_gauss, div_up(quads, 32), div_up(rows, 8), 1, 32, 8, 1, 0, a)) return false;
    }

    // 2. Speaker embedding L2-norm + affine [1, 192] -> [80] FP32
    {
        void* a[] = { &e.d_flow_spk_raw, &e.d_flow_spk_norm };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_spk_norm, 1, 1, 1, 192, 1, 1, 0, a)) return false;
    }
    if (!tfcuda::lt_gemm_nt(e.ctx, 1, 80, e.cfg.flow_spk_dim, CUDA_R_32F, e.d_flow_spk_norm, CUDA_R_32F, e.flow_spk_w, CUDA_R_32F, e.d_flow_spks)) return false;
    {
        int M1 = 1, N80 = 80, act_none = 0;
        void* a[] = { &e.d_flow_spks, &e.flow_spk_b, &null_p, &M1, &N80, &act_none };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_bias_act_res, 1, 1, 1, 32, 1, 1, 0, a)) return false;
    }

    // 3. Conformer Encoder (STRICT FP32!)
    // 3a. input_embedding [T1] -> d_fenc_a [T1, 512]
    {
        void* a[] = { &e.d_flow_toks, &e.flow_input_emb, &e.d_fenc_a, &T1 };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_in_emb, div_up(D / 4, 64), (unsigned int)T1, 1, 64, 1, 1, 0, a)) return false;
    }
    // 3b. embed: Linear + LN(1e-5) * sqrt(512) -> d_fenc_b
    if (!tfcuda::lt_gemm_nt(e.ctx, T1, D, D, CUDA_R_32F, e.d_fenc_a, CUDA_R_32F, e.fenc_embed_w, CUDA_R_32F, e.d_fenc_n)) return false;
    {
        float eps5 = 1e-5f;
        float xscale = 22.627416997969522f; // sqrt(512)
        void* a[] = { &e.d_fenc_n, &e.fenc_embed_b, &e.fenc_embed_ln_w, &e.fenc_embed_ln_b, &e.d_fenc_b, &T1, &eps5, &xscale };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_ln512, (unsigned int)T1, 1, 1, 128, 1, 1, 0, a)) return false;
    }
    // 3c. pre_lookahead: conv1 (k=4, pad_left=0, LeakyReLU(0.01)) + conv2 (k=3, pad_left=2) + residual
    {
        int K4 = 4, pl0 = 0, up0 = 0;
        void* a[] = { &e.d_fenc_b, &e.d_fenc_col, &T1, &T1, &D, &K4, &pl0, &up0 };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_im2col, div_up(D / 4, 64), (unsigned int)T1, 4, 64, 1, 1, 0, a)) return false;
    }
    if (!tfcuda::lt_gemm_nt(e.ctx, T1, D, 4 * D, CUDA_R_32F, e.d_fenc_col, CUDA_R_32F, e.fenc_pre_c1_w, CUDA_R_32F, e.d_fenc_a)) return false;
    {
        int act_lr = 1;
        void* a[] = { &e.d_fenc_a, &e.fenc_pre_c1_b, &null_p, &T1, &D, &act_lr };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_bias_act_res, div_up(D / 4, 64), (unsigned int)T1, 1, 64, 1, 1, 0, a)) return false;
    }
    {
        int K3 = 3, pl2 = 2, up0 = 0;
        void* a[] = { &e.d_fenc_a, &e.d_fenc_col, &T1, &T1, &D, &K3, &pl2, &up0 };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_im2col, div_up(D / 4, 64), (unsigned int)T1, 3, 64, 1, 1, 0, a)) return false;
    }
    if (!tfcuda::lt_gemm_nt(e.ctx, T1, D, 3 * D, CUDA_R_32F, e.d_fenc_col, CUDA_R_32F, e.fenc_pre_c2_w, CUDA_R_32F, e.d_fenc_n)) return false;
    {
        int act_none = 0;
        void* a[] = { &e.d_fenc_n, &e.fenc_pre_c2_b, &e.d_fenc_b, &T1, &D, &act_none };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_bias_act_res, div_up(D / 4, 64), (unsigned int)T1, 1, 64, 1, 1, 0, a)) return false;
        cudaMemcpyAsync(e.d_fenc_b, e.d_fenc_n, (size_t)T1 * D * sizeof(float), cudaMemcpyDeviceToDevice, e.ctx.stream);
    }
    // 3d. RelPos table for T1 + 6 Conformer blocks
    {
        int L1 = 2 * T1 - 1;
        void* a[] = { &e.d_fenc_pos, &T1, &D };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_rel_pos, div_up(D / 2, 32), div_up(L1, 8), 1, 32, 8, 1, 0, a)) return false;
    }
    for (int i = 0; i < 6; ++i) {
        if (!run_flow_conformer_block(e, e.fenc_blocks[i], T1, e.d_fenc_b)) return false;
    }
    // 3e. 2x nearest upsample + k=5 left-pad 4 conv -> T2 frames in d_fenc_a
    {
        int K5 = 5, pl4 = 4, up1 = 1;
        void* a[] = { &e.d_fenc_b, &e.d_fenc_col, &T1, &T2, &D, &K5, &pl4, &up1 };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_im2col, div_up(D / 4, 64), (unsigned int)T2, 5, 64, 1, 1, 0, a)) return false;
    }
    if (!tfcuda::lt_gemm_nt(e.ctx, T2, D, 5 * D, CUDA_R_32F, e.d_fenc_col, CUDA_R_32F, e.fenc_up_conv_w, CUDA_R_32F, e.d_fenc_a)) return false;
    {
        int act_none = 0;
        void* a[] = { &e.d_fenc_a, &e.fenc_up_conv_b, &null_p, &T2, &D, &act_none };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_bias_act_res, div_up(D / 4, 64), (unsigned int)T2, 1, 64, 1, 1, 0, a)) return false;
    }
    // 3f. up_embed: Linear + LN(1e-5) * sqrt(512) -> d_fenc_b
    if (!tfcuda::lt_gemm_nt(e.ctx, T2, D, D, CUDA_R_32F, e.d_fenc_a, CUDA_R_32F, e.fenc_up_embed_w, CUDA_R_32F, e.d_fenc_n)) return false;
    {
        float eps5 = 1e-5f;
        float xscale = 22.627416997969522f;
        void* a[] = { &e.d_fenc_n, &e.fenc_up_embed_b, &e.fenc_up_embed_ln_w, &e.fenc_up_embed_ln_b, &e.d_fenc_b, &T2, &eps5, &xscale };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_ln512, (unsigned int)T2, 1, 1, 128, 1, 1, 0, a)) return false;
    }
    // 3g. RelPos table for T2 + 4 up-Conformer blocks
    {
        int L2 = 2 * T2 - 1;
        void* a[] = { &e.d_fenc_pos, &T2, &D };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_rel_pos, div_up(D / 2, 32), div_up(L2, 8), 1, 32, 8, 1, 0, a)) return false;
    }
    for (int i = 0; i < 4; ++i) {
        if (!run_flow_conformer_block(e, e.fenc_up_blocks[i], T2, e.d_fenc_b)) return false;
    }
    // 3h. after_norm (eps=1e-5) + encoder_proj [T2, 512] -> mu [T2, 80] FP32
    {
        float eps5 = 1e-5f, post_one = 1.0f;
        void* a[] = { &e.d_fenc_b, &null_p, &e.fenc_after_ln_w, &e.fenc_after_ln_b, &e.d_fenc_n, &T2, &eps5, &post_one };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_ln512, (unsigned int)T2, 1, 1, 128, 1, 1, 0, a)) return false;
    }
    if (!tfcuda::lt_gemm_nt(e.ctx, T2, 80, D, CUDA_R_32F, e.d_fenc_n, CUDA_R_32F, e.fenc_proj_w, CUDA_R_32F, e.d_fenc_mu)) return false;
    {
        int N80 = 80, act_none = 0;
        void* a[] = { &e.d_fenc_mu, &e.fenc_proj_b, &null_p, &T2, &N80, &act_none };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_bias_act_res, div_up(N80 / 4, 32), (unsigned int)T2, 1, 32, 1, 1, 0, a)) return false;
    }

    if (skip_estimator) return true;

    // 4. K Euler Integration Steps through 1D U-Net Estimator
    int K_steps = (int)grid.size() - 1;
    for (int step = 0; step < K_steps; ++step) {
        float t0 = grid[(size_t)step];
        float dt = grid[(size_t)step + 1] - t0;
        const void* t_step = times ? static_cast<const uint8_t*>(times) + (size_t)step * 14 * B_est * 256 * 2 : nullptr;

        if (!e.cfg.estimator_fp32) {
            // 4b. Concat [x, mu, spks, cond] -> d_est_in [B_est, T2, 320] FP16
            {
                void* a[] = { &e.d_est_x_ct, &e.d_fenc_mu, &e.d_flow_spks, &e.d_flow_cond_mel, &e.d_est_in, &B_est, &T2 };
                if (!tfcuda::launch_kernel(e.ctx, e.fn_est_concat_in_f16, div_up(320, 32), div_up(T2, 8), (unsigned int)B_est, 32, 8, 1, 0, a)) return false;
            }
        } else {
            {
                void* a[] = { &t0, &e.d_est_t_sin, &B_est };
                if (!tfcuda::launch_kernel(e.ctx, e.fn_est_sin_t_f32, (unsigned int)B_est, 1, 1, 160, 1, 1, 0, a)) return false;
            }
            if (!tfcuda::lt_gemm_nt(e.ctx, B_est, 1024, 320, CUDA_R_32F, e.d_est_t_sin, CUDA_R_32F, e.fest_time_l1_w, CUDA_R_32F, e.d_est_t_mid)) return false;
            {
                int N1024 = 1024, act_silu = 2;
                void* a[] = { &e.d_est_t_mid, &e.fest_time_l1_b, &null_p, &B_est, &N1024, &act_silu };
                if (!tfcuda::launch_kernel(e.ctx, e.fn_flow_bias_act_res, div_up(N1024 / 4, 64), (unsigned int)B_est, 1, 64, 1, 1, 0, a)) return false;
            }
            if (!tfcuda::lt_gemm_nt(e.ctx, B_est, 1024, 1024, CUDA_R_32F, e.d_est_t_mid, CUDA_R_32F, e.fest_time_l2_w, CUDA_R_32F, e.d_est_t_emb)) return false;
            {
                int N1024 = 1024;
                void* a[] = { &e.d_est_t_emb, &e.fest_time_l2_b, &e.d_est_t_mish, &B_est, &N1024 };
                if (!tfcuda::launch_kernel(e.ctx, e.fn_est_bias_mish_f32, div_up(N1024 / 4, 64), (unsigned int)B_est, 1, 64, 1, 1, 0, a)) return false;
            }
            {
                void* a[] = { &e.d_est_x_ct, &e.d_fenc_mu, &e.d_flow_spks, &e.d_flow_cond_mel, &e.d_est_in, &B_est, &T2 };
                if (!tfcuda::launch_kernel(e.ctx, e.fn_est_concat_in_f32, div_up(320, 32), div_up(T2, 8), (unsigned int)B_est, 32, 8, 1, 0, a)) return false;
            }
        }

        // 4c. Down stage S0
        if (!run_flow_est_stage(e, 0, e.d_est_in, B_est, T2, t_step)) return false;
        // 4d. 12 Mid stages S1..S12 (each reads d_est_act produced by previous stage!)
        for (int s = 1; s <= 12; ++s) {
            if (!run_flow_est_stage(e, s, e.d_est_act, B_est, T2, t_step)) return false;
        }
        // 4e. Concat [h_f32, skip_f32] -> d_est_in [M, 512] + Up stage S13
        if (!e.cfg.estimator_fp32) {
            void* a[] = { &e.d_est_h_f32, &e.d_est_skip_f32, &e.d_est_in, &M };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_est_concat_skip_f16, div_up(64, 64), (unsigned int)M, 1, 64, 1, 1, 0, a)) return false;
        } else {
            void* a[] = { &e.d_est_h_f32, &e.d_est_skip_f32, &e.d_est_in, &M };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_est_concat_skip_f32, div_up(64, 64), (unsigned int)M, 1, 64, 1, 1, 0, a)) return false;
        }
        if (!run_flow_est_stage(e, 13, e.d_est_in, B_est, T2, t_step)) return false;

        // 4f. final_block (causal conv3 + LN + Mish) + final_proj -> d_est_vel_f32 [M, 80] FP32
        if (!launch_est_causal_conv3(e, e.d_est_act, e.fest_final_c_w, e.fest_final_c_b, e.d_est_conv_f32, B_est, T2, 256)) return false;
        if (!e.cfg.estimator_fp32) {
            void* a[] = { &e.d_est_conv_f32, &e.fest_final_ln_w, &e.fest_final_ln_b, &null_p,
                          &null_p, &e.d_est_act, &null_mut, &T2, &B_est };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_est_ln256_mish_f16, (unsigned int)M, 1, 1, 64, 1, 1, 0, a)) return false;
            if (!tfcuda::lt_gemm_nt(e.ctx, M, 80, 256, CUDA_R_16F, e.d_est_act, CUDA_R_16F, e.fest_final_proj_w, CUDA_R_32F, e.d_est_vel_f32)) return false;
        } else {
            void* a[] = { &e.d_est_conv_f32, &e.fest_final_ln_w, &e.fest_final_ln_b, &null_p,
                          &null_p, &e.d_est_act, &T2, &B_est };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_est_ln256_mish_f32, (unsigned int)M, 1, 1, 64, 1, 1, 0, a)) return false;
            if (!tfcuda::lt_gemm_nt(e.ctx, M, 80, 256, CUDA_R_32F, e.d_est_act, CUDA_R_32F, e.fest_final_proj_w, CUDA_R_32F, e.d_est_vel_f32)) return false;
        }

        // 4g. Euler update x_ct += dt * vel (+ CFG if B_est == 2!)
        {
            void* a[] = { &e.d_est_x_ct, &e.d_est_vel_f32, &e.fest_final_proj_b, &T2, &B_est, &dt, &guidance_rate };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_est_euler, div_up(80, 16), div_up(T2, 16), 1, 16, 16, 1, 0, a)) return false;
        }
    }
    return true;
}

// =========================================================================
// Stage 3: HiFT Vocoder (100% STRICT IEEE FP32 — CUDA Graph Capturable!)
// =========================================================================

static bool launch_voc_conv_tile(
    LoudkitCudaEngine& e,
    const void* X, const void* alpha, const void* W, const void* bias,
    void* out, const void* skip, void* mrf_acc,
    int T, int C_in, int C_out, int K_sz, int dilation, int pad,
    int in_act, float act_param, int out_epi, float epi_scale)
{
    int span = 64 + (K_sz - 1) * dilation;
    unsigned int smem = (unsigned int)((span * 17 + 64 * 17) * sizeof(float));
    void* a[] = { &X, &alpha, &W, &bias, &out, &skip, &mrf_acc,
                  &T, &C_in, &C_out, &K_sz, &dilation, &pad,
                  &in_act, &act_param, &out_epi, &epi_scale };
    return tfcuda::launch_kernel(e.ctx, e.fn_voc_conv_tile,
        div_up(C_out, 64), div_up(T, 64), 1, 16, 16, 1, smem, a);
}

static bool run_vocoder_body(LoudkitCudaEngine& e, int T_pad, bool given_noise) {
    int N_wav = T_pad * 480;
    int N_stft = T_pad * 120 + 1;
    const void* null_p = nullptr;
    void* null_mut = nullptr;
    const void* phases = given_noise ? e.d_voc_noise : nullptr;
    const void* noise = given_noise ? static_cast<float*>(e.d_voc_noise) + 16 : nullptr;  // aligned for float4

    // 1. F0 Predictor: 5x Conv1d(k=3, pad=1, ELU) + linear head -> d_voc_f0 [T_pad]
    {
        const void* cur_in = e.d_voc_mel_tc;
        int c_in = 80;
        for (int i = 0; i < 5; ++i) {
            void* cur_out = (i & 1) ? e.d_voc_f0_b : e.d_voc_f0_a;
            if (!launch_voc_conv_tile(e, cur_in, null_p, e.voc_f0_c_w[i], e.voc_f0_c_b[i],
                    cur_out, null_p, null_mut, T_pad, c_in, 512, 3, 1, 1, 0, 0.0f, 1, 1.0f)) return false;
            cur_in = cur_out;
            c_in = 512;
        }
        void* a[] = { &e.d_voc_f0_a, &e.voc_f0_cls_w, &e.voc_f0_cls_b, &e.d_voc_f0, &T_pad };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_voc_f0_head, (unsigned int)T_pad, 1, 1, 32, 1, 1, 0, a)) return false;
    }

    // 2. NSF 9-Harmonic Source (Philox + cumsum % 1.0 + tanh) -> d_voc_source [N_wav]
    {
        void* a[] = { &e.d_voc_f0, &e.d_voc_frame_cum, &e.d_voc_phase_off, &e.d_voc_seed, &phases, &T_pad };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_voc_nsf_prep, 1, 1, 1, 32, 1, 1, 0, a)) return false;
    }
    {
        int quads = (N_wav + 3) >> 2;
        void* a[] = { &e.d_voc_f0, &e.d_voc_frame_cum, &e.d_voc_phase_off,
                      &e.voc_src_w, &e.voc_src_b, &e.d_voc_source, &e.d_voc_seed, &noise, &T_pad, &N_wav };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_voc_nsf_synth, div_up(quads, 256), 1, 1, 256, 1, 1, 0, a)) return false;
    }

    // 3. Source STFT (16-pt Hann, hop=4, reflect) -> d_voc_stft [N_stft, 18]
    {
        void* a[] = { &e.d_voc_source, &e.d_voc_stft, &N_wav, &N_stft };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_voc_stft16, div_up(N_stft, 256), 1, 1, 256, 1, 1, 0, a)) return false;
    }

    // 4. conv_pre: [T_pad, 80] -> d_voc_x [T_pad, 512], k=7, pad=3
    if (!launch_voc_conv_tile(e, e.d_voc_mel_tc, null_p, e.voc_conv_pre_w, e.voc_conv_pre_b,
            e.d_voc_x, null_p, null_mut, T_pad, 80, 512, 7, 1, 3, 0, 0.0f, 0, 1.0f)) return false;

    // 5. 3 Upsample + Source Tap + MRF ResBlock Stages
    static constexpr int kUpRates[3]   = { 8, 5, 3 };
    static constexpr int kUpKernels[3] = { 16, 11, 7 };
    static constexpr int kUpPads[3]    = { 4, 3, 2 };
    static constexpr int kSrcDownK[3]  = { 30, 6, 1 };
    static constexpr int kSrcDownS[3]  = { 15, 3, 1 };
    static constexpr int kSrcDownP[3]  = { 7, 1, 0 };
    static constexpr int kSrcRbK[3]    = { 7, 7, 11 };
    static constexpr int kMrfK[3]      = { 3, 7, 11 };
    static constexpr int kDils[3]      = { 1, 3, 5 };

    int cur_T = T_pad;
    int cur_C = 512;
    void* cur_x = e.d_voc_x;
    void* alt_x = e.d_voc_acc;

    for (int st = 0; st < 3; ++st) {
        int next_C = cur_C / 2;
        int rate = kUpRates[st];
        int uk = kUpKernels[st];
        int upad = kUpPads[st];
        int T_raw = cur_T * rate;
        int reflect_l1 = (st == 2) ? 1 : 0;
        int next_T = T_raw + reflect_l1;

        // 5a. LeakyReLU(0.1) into d_voc_mid -> polyphase ConvTranspose1d GEMM -> col2im into cur_x
        {
            int total = cur_T * cur_C;
            float slope = 0.1f;
            void* a[] = { &cur_x, &e.d_voc_mid, &total, &slope };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_voc_lrelu, div_up(total, 256), 1, 1, 256, 1, 1, 0, a)) return false;
        }
        if (!tfcuda::lt_gemm_nt(e.ctx, cur_T, uk * next_C, cur_C,
                CUDA_R_32F, e.d_voc_mid, CUDA_R_32F, e.voc_ups_w[st], CUDA_R_32F, e.d_voc_up_poly)) return false;
        {
            int add_src = 0, emit_f16 = 0;
            float slope = 0.0f;
            void* a[] = { &e.d_voc_up_poly, &e.voc_ups_b[st], &null_p, &cur_x, &null_mut,
                          &cur_T, &T_raw, &next_T, &next_C, &next_C, &uk, &rate, &upad,
                          &reflect_l1, &add_src, &emit_f16, &slope };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_col2im_t1d_f32,
                    div_up(next_C, 32), div_up(next_T, 8), 1, 32, 8, 1, 0, a)) return false;
        }

        // 5b. source_downs[st]: [N_stft, 18] -> d_voc_src [next_T, next_C]
        {
            int c18 = 18, sdk = kSrcDownK[st], sds = kSrcDownS[st], sdp = kSrcDownP[st];
            int in_lr = 0;
            float zero = 0.0f;
            void* a[] = { &e.d_voc_stft, &e.voc_sdown_w[st], &e.voc_sdown_b[st], &e.d_voc_src,
                          &N_stft, &next_T, &c18, &next_C, &sdk, &sds, &sdp, &in_lr, &zero };
            if (!tfcuda::launch_kernel(e.ctx, e.fn_voc_conv_gen,
                    div_up(next_C, 16), div_up(next_T, 16), 1, 16, 16, 1, 0, a)) return false;
        }

        // 5c. source_resblocks[st] (3 dilated Snake conv pairs; last pair fuses cur_x += tap!)
        {
            const VocResBlockW& srb = e.voc_srb[st];
            int K = kSrcRbK[st];
            int p2 = (K - 1) / 2;
            for (int sub = 0; sub < 3; ++sub) {
                int dil = kDils[sub];
                int p1 = (K * dil - dil) / 2;
                if (!launch_voc_conv_tile(e, e.d_voc_src, srb.a1[sub], srb.c1_w[sub], srb.c1_b[sub],
                        e.d_voc_mid, null_p, null_mut, next_T, next_C, next_C, K, dil, p1, 1, 0.0f, 0, 1.0f)) return false;
                if (sub < 2) {
                    if (!launch_voc_conv_tile(e, e.d_voc_mid, srb.a2[sub], srb.c2_w[sub], srb.c2_b[sub],
                            e.d_voc_src, null_p, null_mut, next_T, next_C, next_C, K, 1, p2, 1, 0.0f, 2, 1.0f)) return false;
                } else {
                    // out_epi=3: r = skip + y; out = r; mrf_acc += r * 1.0f (adds tap directly into cur_x!)
                    if (!launch_voc_conv_tile(e, e.d_voc_mid, srb.a2[sub], srb.c2_w[sub], srb.c2_b[sub],
                            e.d_voc_src, e.d_voc_src, cur_x, next_T, next_C, next_C, K, 1, p2, 1, 0.0f, 3, 1.0f)) return false;
                }
            }
        }

        // 5d. 3 MRF ResBlocks averaged into alt_x via fused out_epi=5 (store/3) and out_epi=3 (acc/3)
        float inv3 = 1.0f / 3.0f;
        for (int j = 0; j < 3; ++j) {
            const VocResBlockW& rb = e.voc_rb[st * 3 + j];
            int K = kMrfK[j];
            int p2 = (K - 1) / 2;
            // Sub 0: reads cur_x -> writes d_voc_rb = cur_x + y (out_epi=4)
            {
                int dil = kDils[0], p1 = (K * dil - dil) / 2;
                if (!launch_voc_conv_tile(e, cur_x, rb.a1[0], rb.c1_w[0], rb.c1_b[0],
                        e.d_voc_mid, null_p, null_mut, next_T, next_C, next_C, K, dil, p1, 1, 0.0f, 0, 1.0f)) return false;
                if (!launch_voc_conv_tile(e, e.d_voc_mid, rb.a2[0], rb.c2_w[0], rb.c2_b[0],
                        e.d_voc_rb, cur_x, null_mut, next_T, next_C, next_C, K, 1, p2, 1, 0.0f, 4, 1.0f)) return false;
            }
            // Sub 1: d_voc_rb += y (out_epi=2)
            {
                int dil = kDils[1], p1 = (K * dil - dil) / 2;
                if (!launch_voc_conv_tile(e, e.d_voc_rb, rb.a1[1], rb.c1_w[1], rb.c1_b[1],
                        e.d_voc_mid, null_p, null_mut, next_T, next_C, next_C, K, dil, p1, 1, 0.0f, 0, 1.0f)) return false;
                if (!launch_voc_conv_tile(e, e.d_voc_mid, rb.a2[1], rb.c2_w[1], rb.c2_b[1],
                        e.d_voc_rb, null_p, null_mut, next_T, next_C, next_C, K, 1, p2, 1, 0.0f, 2, 1.0f)) return false;
            }
            // Sub 2: fuse r = d_voc_rb + y; alt_x = (j==0 ? r/3 : alt_x + r/3)!
            {
                int dil = kDils[2], p1 = (K * dil - dil) / 2;
                if (!launch_voc_conv_tile(e, e.d_voc_rb, rb.a1[2], rb.c1_w[2], rb.c1_b[2],
                        e.d_voc_mid, null_p, null_mut, next_T, next_C, next_C, K, dil, p1, 1, 0.0f, 0, 1.0f)) return false;
                int epi = (j == 0) ? 5 : 3;
                if (!launch_voc_conv_tile(e, e.d_voc_mid, rb.a2[2], rb.c2_w[2], rb.c2_b[2],
                        e.d_voc_rb, e.d_voc_rb, alt_x, next_T, next_C, next_C, K, 1, p2, 1, 0.0f, epi, inv3)) return false;
            }
        }

        std::swap(cur_x, alt_x);
        cur_T = next_T;
        cur_C = next_C;
    }

    // 6. conv_post with STRICT LeakyReLU(0.01) on input! [N_stft, 64] -> [N_stft, 18], k=7, pad=3
    //    Uses fast tiled SMEM Conv1d kernel (C_in=64 % 16 == 0; handles C_out=18 cleanly -> 10x faster!)
    if (!launch_voc_conv_tile(e, cur_x, null_p, e.voc_conv_post_w, e.voc_conv_post_b,
            e.d_voc_post, null_p, null_mut, N_stft, 64, 18, 7, 1, 3, 2, 0.01f, 0, 1.0f)) return false;

    // 7. iSTFT (16-pt periodic Hann, hop=4, clamp(-0.99, 0.99)) -> d_voc_audio [N_wav]
    {
        void* a[] = { &e.d_voc_post, &e.d_voc_istft_frames, &N_stft };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_voc_istft_frames, div_up(N_stft, 256), 1, 1, 256, 1, 1, 0, a)) return false;
    }
    {
        void* a[] = { &e.d_voc_istft_frames, &e.d_voc_audio, &N_wav, &N_stft };
        if (!tfcuda::launch_kernel(e.ctx, e.fn_voc_istft_ola, div_up(N_wav, 256), 1, 1, 256, 1, 1, 0, a)) return false;
    }
    return true;
}

} // namespace

// =========================================================================
// EXPORTED C ABI
// =========================================================================

extern "C" {

void* tf_lk_create(
    const char* common_cuh_path,
    const char* conv1d_cuh_path,
    const char* loudkit_cuh_path,
    const char* tfw_path,
    int device_id)
{
    g_last_err.clear();
    if (!tfw_path || !tfw_path[0]) {
        g_last_err = "tf_lk_create: tfw_path is empty";
        return nullptr;
    }

    struct EngineDeleter {
        void operator()(LoudkitCudaEngine* e) const noexcept {
            if (!e) return;
            e->free_all_buffers();
            tfcuda::free_tfw_raw(e->weights);
            tfcuda::destroy_context(e->ctx);
            delete e;
        }
    };
    std::unique_ptr<LoudkitCudaEngine, EngineDeleter> eng;
    try {
        eng.reset(new LoudkitCudaEngine());
    } catch (const std::exception& ex) {
        g_last_err = std::string("tf_lk_create: alloc failed: ") + ex.what();
        return nullptr;
    }
    auto fail = [&](const std::string& msg) -> void* {
        g_last_err = msg;
        return nullptr;
    };
    try {

    if (!tfcuda::init_context(eng->ctx, device_id, 64)) {
        return fail(eng->ctx.last_error);
    }

    // Parse <tfw_path>.json manifest + config
    std::string json_path = std::string(tfw_path) + ".json";
    tfcuda::JsonVal root;
    std::string jerr;
    if (!tfcuda::parse_json_file(json_path, root, jerr)) {
        return fail("parse manifest failed: " + jerr);
    }
    const tfcuda::JsonVal* off_obj = root.get("offsets");
    if (!off_obj || off_obj->type != tfcuda::JsonVal::J_OBJ) {
        return fail("manifest missing 'offsets' object");
    }
    for (const auto& kv : off_obj->oval) {
        eng->offsets[kv.first] = kv.second->as_u64(0);
    }
    const tfcuda::JsonVal* tensors_obj = root.get("tensors");
    if (tensors_obj && tensors_obj->type == tfcuda::JsonVal::J_OBJ) {
        for (const auto& kv : tensors_obj->oval) {
            if (kv.second && kv.second->type == tfcuda::JsonVal::J_OBJ) {
                const tfcuda::JsonVal* nb = kv.second->get("nbytes");
                if (nb && nb->type == tfcuda::JsonVal::J_NUM) {
                    eng->tensor_nbytes[kv.first] = nb->as_u64(0);
                }
            }
        }
    }

    eng->model_variant = root.get_str("model_variant", "loudr-1");
    const tfcuda::JsonVal* cfg_obj = root.get("config");
    if (cfg_obj && cfg_obj->type == tfcuda::JsonVal::J_OBJ) {
        bool cfg_ok = true;
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("hidden_size", 1024, eng->cfg.hidden_size);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("n_layers", 16, eng->cfg.n_layers);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("n_heads", 16, eng->cfg.n_heads);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("n_kv_heads", 4, eng->cfg.n_kv_heads);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("head_dim", 64, eng->cfg.head_dim);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("intermediate_size", 2100, eng->cfg.intermediate_size);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("intermediate_pad", 2112, eng->cfg.intermediate_pad);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("text_vocab", 704, eng->cfg.text_vocab);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("speech_vocab", 8194, eng->cfg.speech_vocab);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("max_text_pos", 2050, eng->cfg.max_text_pos);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("max_speech_pos", 4100, eng->cfg.max_speech_pos);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("start_text_token", 255, eng->cfg.start_text_token);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("stop_text_token", 0, eng->cfg.stop_text_token);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("start_speech_token", 6561, eng->cfg.start_speech_token);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("stop_speech_token", 6562, eng->cfg.stop_speech_token);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("speaker_dim", 256, eng->cfg.speaker_dim);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("flow_spk_dim", 192, eng->cfg.flow_spk_dim);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("t3_cfg_batch", 1, eng->cfg.t3_cfg_batch);
        // chatterbox puts its start token into the prompt twice, both times at position 0. LoudKit does it once.
        eng->cfg.n_start_tokens = eng->cfg.t3_cfg_batch >= 2 ? 2 : 1;
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("has_fusion_mtp2", 0, eng->cfg.has_fusion_mtp2);
        eng->cfg.flow_guidance_cfg  = (cfg_obj->get_str("flow_guidance", "single_path") == "cfg_dual_path") ? 1 : 0;
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("euler_steps", 2, eng->cfg.euler_steps);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("estimator_fp32", 0, eng->cfg.estimator_fp32);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("static_prompt_tokens", 238, eng->cfg.static_prompt_tokens);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("static_length", 255, eng->cfg.static_length);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("pad_token_id", 4254, eng->cfg.pad_token_id);
        cfg_ok = cfg_ok && cfg_obj->get_opt_int("sample_rate", 24000, eng->cfg.sample_rate);
        if (!cfg_ok) {
            return fail("invalid or out-of-range integer in LoudKit .tfw.json config");
        }
        eng->cfg.rms_norm_eps       = cfg_obj->get_float("rms_norm_eps", 1e-5f);
        eng->cfg.flow_guidance_rate = cfg_obj->get_float("flow_guidance_rate", 0.0f);
    }

    const tfcuda::JsonVal* sil_arr = root.get("silence_token_ids");
    if (sil_arr && sil_arr->type == tfcuda::JsonVal::J_ARR) {
        for (const auto& item : sil_arr->aval) {
            eng->default_silence_ids.push_back(item.as_int(-1));
        }
    }

    // Validate + upload raw .tfw weights via double-buffered pinned DMA
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_path, eng->weights)) {
        return fail(eng->ctx.last_error);
    }

    // Validate exact kernel-supported geometry invariants before computing tensor byte spans
    if (eng->cfg.hidden_size != 1024 ||
        eng->cfg.n_layers <= 0 || eng->cfg.n_layers > 128 ||
        eng->cfg.n_heads != 16 ||
        eng->cfg.n_kv_heads <= 0 || eng->cfg.n_kv_heads > 16 || (16 % eng->cfg.n_kv_heads) != 0 ||
        eng->cfg.head_dim != 64 ||
        eng->cfg.intermediate_pad <= 0 || eng->cfg.intermediate_pad > 32768 ||
        eng->cfg.text_vocab <= 0 || eng->cfg.text_vocab > 65536 ||
        eng->cfg.speech_vocab <= 0 || eng->cfg.speech_vocab > 65536 ||
        eng->cfg.max_text_pos <= 0 || eng->cfg.max_text_pos > 65536 ||
        eng->cfg.max_speech_pos <= 0 || eng->cfg.max_speech_pos > 65536 ||
        eng->cfg.speaker_dim <= 0 || eng->cfg.speaker_dim > 4096 ||
        eng->cfg.flow_spk_dim != 192) {
        return fail("invalid LoudKit model geometry in .tfw.json");
    }

    // Bind ALL required tensor pointers strictly via exact span validation
    const size_t D = (size_t)eng->cfg.hidden_size;
    const size_t Ipad = (size_t)eng->cfg.intermediate_pad;
    const size_t Vtxt = (size_t)eng->cfg.text_vocab;
    const size_t Vsp = (size_t)eng->cfg.speech_vocab;
    const size_t Mtxt = (size_t)eng->cfg.max_text_pos;
    const size_t Msp = (size_t)eng->cfg.max_speech_pos;
    const size_t SpkD = (size_t)eng->cfg.speaker_dim;
    const size_t FSpkD = (size_t)eng->cfg.flow_spk_dim;
    const size_t qkv_out = ((size_t)eng->cfg.n_heads + 2u * (size_t)eng->cfg.n_kv_heads) * (size_t)eng->cfg.head_dim;
    const size_t est_w = eng->cfg.estimator_fp32 ? 4u : 2u;

    std::string missing;
    eng->t3_rope_inv_freq = req_w(*eng, "t3.rope_inv_freq", missing, nullptr, ((size_t)eng->cfg.head_dim / 2u) * 4u);
    eng->t3_text_emb      = req_w(*eng, "t3.text_emb", missing, nullptr, Vtxt * D * 2u);
    eng->t3_text_pos      = req_w(*eng, "t3.text_pos_emb", missing, nullptr, Mtxt * D * 2u);
    eng->t3_speech_emb    = req_w(*eng, "t3.speech_emb", missing, nullptr, Vsp * D * 2u);
    eng->t3_speech_pos    = req_w(*eng, "t3.speech_pos_emb", missing, nullptr, Msp * D * 2u);
    eng->t3_speech_head   = req_w(*eng, "t3.speech_head", missing, &eng->t3_speech_head_off, Vsp * D * 2u);

    eng->t3_cond_spkr_w    = req_w(*eng, "t3.cond.spkr_w", missing, nullptr, D * SpkD * 2u);
    eng->t3_cond_spkr_b    = req_w(*eng, "t3.cond.spkr_b", missing, nullptr, D * 4u);
    eng->t3_cond_emo_w     = req_w(*eng, "t3.cond.emo_w", missing, nullptr, D * 2u);
    eng->t3_cond_perc_q    = req_w(*eng, "t3.cond.perc_q", missing, nullptr, 32u * D * 2u);
    eng->t3_cond_perc_ln_w = req_w(*eng, "t3.cond.perc_ln_w", missing, nullptr, D * 4u);
    eng->t3_cond_perc_ln_b = req_w(*eng, "t3.cond.perc_ln_b", missing, nullptr, D * 4u);
    eng->t3_cond_perc_qw   = req_w(*eng, "t3.cond.perc_q_w", missing, nullptr, D * D * 2u);
    eng->t3_cond_perc_qb   = req_w(*eng, "t3.cond.perc_q_b", missing, nullptr, D * 4u);
    eng->t3_cond_perc_kw   = req_w(*eng, "t3.cond.perc_k_w", missing, nullptr, D * D * 2u);
    eng->t3_cond_perc_kb   = req_w(*eng, "t3.cond.perc_k_b", missing, nullptr, D * 4u);
    eng->t3_cond_perc_vw   = req_w(*eng, "t3.cond.perc_v_w", missing, nullptr, D * D * 2u);
    eng->t3_cond_perc_vb   = req_w(*eng, "t3.cond.perc_v_b", missing, nullptr, D * 4u);
    eng->t3_cond_perc_ow   = req_w(*eng, "t3.cond.perc_o_w", missing, nullptr, D * D * 2u);
    eng->t3_cond_perc_ob   = req_w(*eng, "t3.cond.perc_o_b", missing, nullptr, D * 4u);

    eng->t3_layers.resize((size_t)eng->cfg.n_layers);
    for (int l = 0; l < eng->cfg.n_layers; ++l) {
        std::string p = "t3.L" + std::to_string(l) + ".";
        T3LayerW& lw = eng->t3_layers[(size_t)l];
        lw.in_ln     = req_w(*eng, p + "in_ln", missing, nullptr, D * 4u);
        lw.post_ln   = req_w(*eng, p + "post_ln", missing, nullptr, D * 4u);
        lw.qkv_w     = req_w(*eng, p + "qkv_w", missing, &lw.qkv_off, qkv_out * D * 2u);
        lw.o_w       = req_w(*eng, p + "o_w", missing, &lw.o_off, D * D * 2u);
        lw.gate_up_w = req_w(*eng, p + "gate_up_w", missing, &lw.gu_off, 2u * Ipad * D * 2u);
        lw.down_w    = req_w(*eng, p + "down_w", missing, &lw.down_off, D * Ipad * 2u);
    }
    eng->t3_final_norm = req_w(*eng, "t3.final_norm", missing, nullptr, D * 4u);

    if (eng->cfg.has_fusion_mtp2) {
        eng->t3_head2_w = req_w(*eng, "t3.head2_w", missing, &eng->t3_head2_off, Vsp * 2u * D * 2u);
        eng->t3_fuse0_w = req_w(*eng, "t3.fuse0_w", missing, nullptr, D * 2u * D * 2u);
        eng->t3_fuse0_b = req_w(*eng, "t3.fuse0_b", missing, nullptr, D * 4u);
        eng->t3_fuse2_w = req_w(*eng, "t3.fuse2_w", missing, nullptr, D * D * 2u);
        eng->t3_fuse2_b = req_w(*eng, "t3.fuse2_b", missing, nullptr, D * 4u);
    }

    // Flow encoder weights (STRICT FP32, D_flow = 512, FF_flow = 2048)
    eng->flow_input_emb      = req_w(*eng, "flow.input_emb", missing, nullptr, 6561u * 512u * 4u);
    eng->flow_spk_w          = req_w(*eng, "flow.spk_w", missing, nullptr, 80u * FSpkD * 4u);
    eng->flow_spk_b          = req_w(*eng, "flow.spk_b", missing, nullptr, 80u * 4u);
    eng->fenc_embed_w        = req_w(*eng, "flow.enc.embed_w", missing, nullptr, 512u * 512u * 4u);
    eng->fenc_embed_b        = req_w(*eng, "flow.enc.embed_b", missing, nullptr, 512u * 4u);
    eng->fenc_embed_ln_w     = req_w(*eng, "flow.enc.embed_ln_w", missing, nullptr, 512u * 4u);
    eng->fenc_embed_ln_b     = req_w(*eng, "flow.enc.embed_ln_b", missing, nullptr, 512u * 4u);
    eng->fenc_up_embed_w     = req_w(*eng, "flow.enc.up_embed_w", missing, nullptr, 512u * 512u * 4u);
    eng->fenc_up_embed_b     = req_w(*eng, "flow.enc.up_embed_b", missing, nullptr, 512u * 4u);
    eng->fenc_up_embed_ln_w  = req_w(*eng, "flow.enc.up_embed_ln_w", missing, nullptr, 512u * 4u);
    eng->fenc_up_embed_ln_b  = req_w(*eng, "flow.enc.up_embed_ln_b", missing, nullptr, 512u * 4u);
    eng->fenc_pre_c1_w       = req_w(*eng, "flow.enc.pre_c1_w", missing, nullptr, 512u * 4u * 512u * 4u);
    eng->fenc_pre_c1_b       = req_w(*eng, "flow.enc.pre_c1_b", missing, nullptr, 512u * 4u);
    eng->fenc_pre_c2_w       = req_w(*eng, "flow.enc.pre_c2_w", missing, nullptr, 512u * 3u * 512u * 4u);
    eng->fenc_pre_c2_b       = req_w(*eng, "flow.enc.pre_c2_b", missing, nullptr, 512u * 4u);
    eng->fenc_up_conv_w      = req_w(*eng, "flow.enc.up_conv_w", missing, nullptr, 512u * 5u * 512u * 4u);
    eng->fenc_up_conv_b      = req_w(*eng, "flow.enc.up_conv_b", missing, nullptr, 512u * 4u);

    auto bind_enc_blk = [&](FlowEncBlockW& blk, const std::string& p) {
        blk.norm_mha_w = req_w(*eng, p + ".norm_mha_w", missing, nullptr, 512u * 4u);
        blk.norm_mha_b = req_w(*eng, p + ".norm_mha_b", missing, nullptr, 512u * 4u);
        blk.qkv_w      = req_w(*eng, p + ".qkv_w", missing, nullptr, 3u * 512u * 512u * 4u);
        blk.qkv_b      = req_w(*eng, p + ".qkv_b", missing, nullptr, 3u * 512u * 4u);
        blk.pos_w      = req_w(*eng, p + ".pos_w", missing, nullptr, 512u * 512u * 4u);
        blk.pos_u      = req_w(*eng, p + ".pos_u", missing, nullptr, 512u * 4u);
        blk.pos_v      = req_w(*eng, p + ".pos_v", missing, nullptr, 512u * 4u);
        blk.out_w      = req_w(*eng, p + ".out_w", missing, nullptr, 512u * 512u * 4u);
        blk.out_b      = req_w(*eng, p + ".out_b", missing, nullptr, 512u * 4u);
        blk.norm_ff_w  = req_w(*eng, p + ".norm_ff_w", missing, nullptr, 512u * 4u);
        blk.norm_ff_b  = req_w(*eng, p + ".norm_ff_b", missing, nullptr, 512u * 4u);
        blk.ff1_w      = req_w(*eng, p + ".ff1_w", missing, nullptr, 2048u * 512u * 4u);
        blk.ff1_b      = req_w(*eng, p + ".ff1_b", missing, nullptr, 2048u * 4u);
        blk.ff2_w      = req_w(*eng, p + ".ff2_w", missing, nullptr, 512u * 2048u * 4u);
        blk.ff2_b      = req_w(*eng, p + ".ff2_b", missing, nullptr, 512u * 4u);
    };
    for (int i = 0; i < 6; ++i) bind_enc_blk(eng->fenc_blocks[i], "flow.enc.e" + std::to_string(i));
    for (int i = 0; i < 4; ++i) bind_enc_blk(eng->fenc_up_blocks[i], "flow.enc.u" + std::to_string(i));

    eng->fenc_after_ln_w = req_w(*eng, "flow.enc.after_ln_w", missing, nullptr, 512u * 4u);
    eng->fenc_after_ln_b = req_w(*eng, "flow.enc.after_ln_b", missing, nullptr, 512u * 4u);
    eng->fenc_proj_w     = req_w(*eng, "flow.enc.proj_w", missing, nullptr, 80u * 512u * 4u);
    eng->fenc_proj_b     = req_w(*eng, "flow.enc.proj_b", missing, nullptr, 80u * 4u);

    // Flow estimator weights
    eng->fest_time_l1_w = req_w(*eng, "flow.est.time_l1_w", missing, nullptr, 1024u * 320u * est_w);
    eng->fest_time_l1_b = req_w(*eng, "flow.est.time_l1_b", missing, nullptr, 1024u * 4u);
    eng->fest_time_l2_w = req_w(*eng, "flow.est.time_l2_w", missing, nullptr, 1024u * 1024u * est_w);
    eng->fest_time_l2_b = req_w(*eng, "flow.est.time_l2_b", missing, nullptr, 1024u * 4u);

    for (int s = 0; s < 14; ++s) {
        FlowEstStageW& st = eng->fest_stages[s];
        st.c_in = (s == 0) ? 320 : ((s == 13) ? 512 : 256);
        st.has_tail = (s == 0 || s == 13);
        const size_t cin = (size_t)st.c_in;
        std::string p = "flow.est.S" + std::to_string(s) + ".";
        st.b1_c_w  = req_w(*eng, p + "b1_c_w", missing, nullptr, 3u * 256u * cin * est_w);
        st.b1_c_b  = req_w(*eng, p + "b1_c_b", missing, nullptr, 256u * 4u);
        st.b1_ln_w = req_w(*eng, p + "b1_ln_w", missing, nullptr, 256u * 4u);
        st.b1_ln_b = req_w(*eng, p + "b1_ln_b", missing, nullptr, 256u * 4u);
        st.t_w     = req_w(*eng, p + "t_w", missing, nullptr, 256u * 1024u * est_w);
        st.t_b     = req_w(*eng, p + "t_b", missing, nullptr, 256u * 4u);
        st.b2_c_w  = req_w(*eng, p + "b2_c_w", missing, nullptr, 3u * 256u * 256u * est_w);
        st.b2_c_b  = req_w(*eng, p + "b2_c_b", missing, nullptr, 256u * 4u);
        st.b2_ln_w = req_w(*eng, p + "b2_ln_w", missing, nullptr, 256u * 4u);
        st.b2_ln_b = req_w(*eng, p + "b2_ln_b", missing, nullptr, 256u * 4u);
        st.res_w   = req_w(*eng, p + "res_w", missing, nullptr, 256u * cin * est_w);
        st.res_b   = req_w(*eng, p + "res_b", missing, nullptr, 256u * 4u);
        for (int ti = 0; ti < 4; ++ti) {
            FlowEstTfW& tb = st.tf[ti];
            std::string tp = p + "T" + std::to_string(ti) + ".";
            tb.n1_w  = req_w(*eng, tp + "n1_w", missing, nullptr, 256u * 4u);
            tb.n1_b  = req_w(*eng, tp + "n1_b", missing, nullptr, 256u * 4u);
            tb.qkv_w = req_w(*eng, tp + "qkv_w", missing, nullptr, 1536u * 256u * est_w);
            tb.out_w = req_w(*eng, tp + "out_w", missing, nullptr, 256u * 512u * est_w);
            tb.out_b = req_w(*eng, tp + "out_b", missing, nullptr, 256u * 4u);
            tb.n3_w  = req_w(*eng, tp + "n3_w", missing, nullptr, 256u * 4u);
            tb.n3_b  = req_w(*eng, tp + "n3_b", missing, nullptr, 256u * 4u);
            tb.ff1_w = req_w(*eng, tp + "ff1_w", missing, nullptr, 1024u * 256u * est_w);
            tb.ff1_b = req_w(*eng, tp + "ff1_b", missing, nullptr, 1024u * 4u);
            tb.ff2_w = req_w(*eng, tp + "ff2_w", missing, nullptr, 256u * 1024u * est_w);
            tb.ff2_b = req_w(*eng, tp + "ff2_b", missing, nullptr, 256u * 4u);
        }
        if (st.has_tail) {
            st.tail_w = req_w(*eng, p + "tail_w", missing, nullptr, 3u * 256u * 256u * est_w);
            st.tail_b = req_w(*eng, p + "tail_b", missing, nullptr, 256u * 4u);
        }
    }
    eng->fest_final_c_w    = req_w(*eng, "flow.est.final_c_w", missing, nullptr, 3u * 256u * 256u * est_w);
    eng->fest_final_c_b    = req_w(*eng, "flow.est.final_c_b", missing, nullptr, 256u * 4u);
    eng->fest_final_ln_w   = req_w(*eng, "flow.est.final_ln_w", missing, nullptr, 256u * 4u);
    eng->fest_final_ln_b   = req_w(*eng, "flow.est.final_ln_b", missing, nullptr, 256u * 4u);
    eng->fest_final_proj_w = req_w(*eng, "flow.est.final_proj_w", missing, nullptr, 80u * 256u * est_w);
    eng->fest_final_proj_b = req_w(*eng, "flow.est.final_proj_b", missing, nullptr, 80u * 4u);

    // Vocoder weights (STRICT FP32)
    for (int i = 0; i < 5; ++i) {
        size_t f0_cin = (i == 0) ? 80u : 512u;
        eng->voc_f0_c_w[i] = req_w(*eng, "voc.f0.c" + std::to_string(i) + "_w", missing, nullptr, 3u * 512u * f0_cin * 4u);
        eng->voc_f0_c_b[i] = req_w(*eng, "voc.f0.c" + std::to_string(i) + "_b", missing, nullptr, 512u * 4u);
    }
    eng->voc_f0_cls_w    = req_w(*eng, "voc.f0.cls_w", missing, nullptr, 512u * 4u);
    eng->voc_f0_cls_b    = req_w(*eng, "voc.f0.cls_b", missing, nullptr, 4u);
    eng->voc_src_w       = req_w(*eng, "voc.src_w", missing, nullptr, 9u * 4u);
    eng->voc_src_b       = req_w(*eng, "voc.src_b", missing, nullptr, 4u);
    eng->voc_conv_pre_w  = req_w(*eng, "voc.conv_pre_w", missing, nullptr, 7u * 512u * 80u * 4u);
    eng->voc_conv_pre_b  = req_w(*eng, "voc.conv_pre_b", missing, nullptr, 512u * 4u);
    eng->voc_conv_post_w = req_w(*eng, "voc.conv_post_w", missing, nullptr, 7u * 18u * 64u * 4u);
    eng->voc_conv_post_b = req_w(*eng, "voc.conv_post_b", missing, nullptr, 18u * 4u);

    static constexpr size_t kUpCin[3]   = { 512u, 256u, 128u };
    static constexpr size_t kUpCout[3]  = { 256u, 128u, 64u };
    static constexpr size_t kUpK[3]     = { 16u, 11u, 7u };
    static constexpr size_t kSdownK[3]  = { 30u, 6u, 1u };
    static constexpr size_t kSrbK[3]    = { 7u, 7u, 11u };
    static constexpr size_t kMrfK[3]    = { 3u, 7u, 11u };
    for (int i = 0; i < 3; ++i) {
        eng->voc_ups_w[i]   = req_w(*eng, "voc.ups." + std::to_string(i) + ".w", missing, nullptr, kUpK[i] * kUpCout[i] * kUpCin[i] * 4u);
        eng->voc_ups_b[i]   = req_w(*eng, "voc.ups." + std::to_string(i) + ".b", missing, nullptr, kUpCout[i] * 4u);
        eng->voc_sdown_w[i] = req_w(*eng, "voc.sdown." + std::to_string(i) + ".w", missing, nullptr, kSdownK[i] * kUpCout[i] * 18u * 4u);
        eng->voc_sdown_b[i] = req_w(*eng, "voc.sdown." + std::to_string(i) + ".b", missing, nullptr, kUpCout[i] * 4u);
    }
    auto bind_vrb = [&](VocResBlockW& rb, const std::string& p, size_t ch, size_t k) {
        for (int s = 0; s < 3; ++s) {
            std::string ss = std::to_string(s);
            rb.a1[s]   = req_w(*eng, p + ".a1." + ss, missing, nullptr, ch * 4u);
            rb.a2[s]   = req_w(*eng, p + ".a2." + ss, missing, nullptr, ch * 4u);
            rb.c1_w[s] = req_w(*eng, p + ".c1." + ss + ".w", missing, nullptr, k * ch * ch * 4u);
            rb.c1_b[s] = req_w(*eng, p + ".c1." + ss + ".b", missing, nullptr, ch * 4u);
            rb.c2_w[s] = req_w(*eng, p + ".c2." + ss + ".w", missing, nullptr, k * ch * ch * 4u);
            rb.c2_b[s] = req_w(*eng, p + ".c2." + ss + ".b", missing, nullptr, ch * 4u);
        }
    };
    for (int i = 0; i < 3; ++i) bind_vrb(eng->voc_srb[i], "voc.srb." + std::to_string(i), kUpCout[i], kSrbK[i]);
    for (int i = 0; i < 9; ++i) bind_vrb(eng->voc_rb[i], "voc.rb." + std::to_string(i), kUpCout[i / 3], kMrfK[i % 3]);

    if (!missing.empty()) {
        return fail("missing or out-of-bounds .tfw tensor: " + missing);
    }

    // Resolve and NVRTC-compile CUDA kernel suite
    std::string p_common = (common_cuh_path && common_cuh_path[0])
        ? std::string(common_cuh_path)
        : tfcuda::resolve_shader_path("tf_cuda_common.cuh", "loudkit");
    std::string p_conv1d = (conv1d_cuh_path && conv1d_cuh_path[0])
        ? std::string(conv1d_cuh_path)
        : tfcuda::resolve_shader_path("tf_cuda_conv1d.cuh", "loudkit");
    std::string p_lk = (loudkit_cuh_path && loudkit_cuh_path[0])
        ? std::string(loudkit_cuh_path)
        : tfcuda::resolve_shader_path("tf_loudkit_cuda.cuh", "loudkit");

    std::string src_common, src_conv1d, src_lk;
    if (!tfcuda::read_text_file(p_common, src_common)) return fail("failed to read " + p_common);
    if (!tfcuda::read_text_file(p_conv1d, src_conv1d)) return fail("failed to read " + p_conv1d);
    if (!tfcuda::read_text_file(p_lk, src_lk)) return fail("failed to read " + p_lk);

    // Strip #pragma once and local #include lines when concatenating into a single NVRTC TU
    auto strip_local_inc = [](const std::string& s) -> std::string {
        std::string out;
        out.reserve(s.size());
        size_t pos = 0;
        while (pos < s.size()) {
            size_t nl = s.find('\n', pos);
            size_t end = (nl == std::string::npos) ? s.size() : (nl + 1);
            std::string line = s.substr(pos, end - pos);
            if (line.find("#include \"tf_cuda_common.cuh\"") != std::string::npos ||
                line.find("#include \"tf_cuda_conv1d.cuh\"") != std::string::npos ||
                line.find("#pragma once") != std::string::npos) {
                out.append("// stripped\n");
            } else {
                out.append(line);
            }
            pos = end;
        }
        return out;
    };

    std::string combined = strip_local_inc(src_common) + "\n" + strip_local_inc(src_conv1d) + "\n" + strip_local_inc(src_lk);
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "loudkit", combined, {}, false, nullptr);
    if (!eng->mod) {
        return fail(eng->ctx.last_error);
    }

    auto bind_fn = [&](CUfunction& dst, const char* name, bool is_own = true) -> bool {
        dst = tfcuda::get_kernel(eng->ctx, eng->mod, name);
        if (!dst) return false;
        if (is_own) eng->own_kernel_names.emplace_back(name);
        return true;
    };

    bool ok = true;
    ok = ok && bind_fn(eng->fn_philox_kat, "lk_philox_kat");
    ok = ok && bind_fn(eng->fn_philox_gauss, "lk_philox_gaussian_field_f32");
    ok = ok && bind_fn(eng->fn_pack_bf12, "lk_pack_bf12");
    ok = ok && bind_fn(eng->fn_quant_q8, "lk_quant_f16_to_q8_g32");
    ok = ok && bind_fn(eng->fn_t3_prompt_emb, "lk_t3_prompt_embed_f16");
    ok = ok && bind_fn(eng->fn_t3_ln1024, "lk_t3_ln1024_f16");
    ok = ok && bind_fn(eng->fn_add_bias_f16, "lk_add_bias_f16");
    ok = ok && bind_fn(eng->fn_res_add_bias_f16, "lk_res_add_bias_f16");
    ok = ok && bind_fn(eng->fn_t3_perc_attn, "lk_t3_perceiver_attn_f16");
    ok = ok && bind_fn(eng->fn_t3_asm_cond, "lk_t3_assemble_cond_f16");
    ok = ok && bind_fn(eng->fn_t3_asm_prefill, "lk_t3_assemble_prefill_f16");
    ok = ok && bind_fn(eng->fn_t3_concat_pairs, "lk_t3_concat_pairs_f16");
    ok = ok && bind_fn(eng->fn_t3_bias_gelu_f16, "lk_t3_bias_gelu_exact_f16");
    ok = ok && bind_fn(eng->fn_t3_rmsnorm_pf, "lk_t3_rmsnorm1024_f16");
    ok = ok && bind_fn(eng->fn_t3_pf_rope_kv, "lk_t3_prefill_rope_kv_f16");
    ok = ok && bind_fn(eng->fn_t3_pf_gqa, "lk_t3_prefill_gqa_f16");
    ok = ok && bind_fn(eng->fn_t3_swiglu_pf, "lk_t3_swiglu_f16");
    ok = ok && bind_fn(eng->fn_t3_tf_cat_h2, "lk_t3_tf_concat_head2_f16");
    ok = ok && bind_fn(eng->fn_t3_extract_last, "lk_t3_extract_last_f16_to_f32");
    ok = ok && bind_fn(eng->fn_t3_cfg_logits, "lk_t3_cfg_combine_logits_f32");
    ok = ok && bind_fn(eng->fn_t3_dec_emb_single, "lk_t3_dec_embed_single");
    ok = ok && bind_fn(eng->fn_t3_dec_emb_pair, "lk_t3_dec_embed_pair_prep");
    ok = ok && bind_fn(eng->fn_t3_dec_cat_h2, "lk_t3_dec_concat_head2");
    ok = ok && bind_fn(eng->fn_t3_dec_rms, "lk_t3_dec_rmsnorm1024");
    ok = ok && bind_fn(eng->fn_t3_gemv_f16, "lk_t3_gemv_f16");
    ok = ok && bind_fn(eng->fn_t3_read_ahead, "lk_t3_read_ahead");
    ok = ok && bind_fn(eng->fn_t3_gemv_f16_swiglu, "lk_t3_gemv_f16_swiglu");
    ok = ok && bind_fn(eng->fn_t3_gemv_f16_lm, "lk_t3_gemv_f16_lm");
    ok = ok && bind_fn(eng->fn_t3_gemv_bf12, "lk_t3_gemv_bf12");
    ok = ok && bind_fn(eng->fn_t3_gemv_bf12_swiglu, "lk_t3_gemv_bf12_swiglu");
    ok = ok && bind_fn(eng->fn_t3_gemv_q8, "lk_t3_gemv_q8");
    ok = ok && bind_fn(eng->fn_t3_gemv_q8_swiglu, "lk_t3_gemv_q8_swiglu");
    ok = ok && bind_fn(eng->fn_t3_dec_gqa_split, "lk_t3_dec_gqa_split");
    ok = ok && bind_fn(eng->fn_t3_dec_gqa_reduce, "lk_t3_dec_gqa_reduce");
    ok = ok && bind_fn(eng->fn_t3_sample_f64, "lk_t3_sample_f64");
    ok = ok && bind_fn(eng->fn_flow_spk_norm, "lk_flow_spk_norm_f32");
    ok = ok && bind_fn(eng->fn_flow_in_emb, "lk_flow_input_embed_f32");
    ok = ok && bind_fn(eng->fn_flow_ln512, "lk_flow_ln512_f32");
    ok = ok && bind_fn(eng->fn_flow_rel_pos, "lk_flow_rel_pos_emb_f32");
    ok = ok && bind_fn(eng->fn_flow_im2col, "lk_flow_im2col_1d_f32");
    ok = ok && bind_fn(eng->fn_flow_bias_act_res, "lk_flow_bias_act_res_f32");
    ok = ok && bind_fn(eng->fn_flow_relpos_attn, "lk_flow_relpos_flash_attn_f32");
    ok = ok && bind_fn(eng->fn_est_sin_t_f16, "lk_est_sinusoidal_time_f16");
    ok = ok && bind_fn(eng->fn_est_sin_t_f32, "lk_est_sinusoidal_time_f32");
    ok = ok && bind_fn(eng->fn_est_bias_silu_f16, "lk_est_bias_silu_f16");
    ok = ok && bind_fn(eng->fn_est_bias_mish_f16, "lk_est_bias_mish_f16");
    ok = ok && bind_fn(eng->fn_est_bias_mish_f32, "lk_est_bias_mish_f32");
    ok = ok && bind_fn(eng->fn_est_concat_in_f16, "lk_est_concat_in_f16");
    ok = ok && bind_fn(eng->fn_est_concat_in_f32, "lk_est_concat_in_f32");
    ok = ok && bind_fn(eng->fn_est_ln256_mish_f16, "lk_est_ln256_mish_add_f16");
    ok = ok && bind_fn(eng->fn_est_ln256_mish_res_ln_f16, "lk_est_ln256_mish_res_ln_f16");
    ok = ok && bind_fn(eng->fn_est_ln256_mish_f32, "lk_est_ln256_mish_add_f32");
    ok = ok && bind_fn(eng->fn_est_ln256_f32, "lk_est_ln256_f32");
    ok = ok && bind_fn(eng->fn_est_res_bias_ln_f16, "lk_est_res_bias_ln256_f16");
    ok = ok && bind_fn(eng->fn_est_concat_skip_f16, "lk_est_concat_skip_f16");
    ok = ok && bind_fn(eng->fn_est_concat_skip_f32, "lk_est_concat_skip_f32");
    ok = ok && bind_fn(eng->fn_est_bias_gelu_f32, "lk_est_bias_gelu_exact_f32");
    ok = ok && bind_fn(eng->fn_est_flash_attn2, "lk_est_flash_attn2_hd64");
    ok = ok && bind_fn(eng->fn_est_attn_f32, "lk_est_attn_f32");
    ok = ok && bind_fn(eng->fn_est_euler, "lk_est_euler_update_f32");
    ok = ok && bind_fn(eng->fn_flow_slice_mel, "lk_flow_slice_mel_f32");
    ok = ok && bind_fn(eng->fn_est_conv3, "lk_est_conv3_f16");
    ok = ok && bind_fn(eng->fn_est_ff1, "lk_est_ff1_gelu_f16");
    ok = ok && bind_fn(eng->fn_est_qkv, "lk_est_qkv_f16");
    ok = ok && bind_fn(eng->fn_cast_f32_to_f16, "tf_cast_f32_to_f16", false);
    ok = ok && bind_fn(eng->fn_col2im_t1d_f32, "tf_col2im_transpose1d_f32", false);
    ok = ok && bind_fn(eng->fn_voc_pad_mel, "lk_voc_pad_mel_f32");
    ok = ok && bind_fn(eng->fn_voc_conv_tile, "lk_voc_conv1d_f32_tile");
    ok = ok && bind_fn(eng->fn_voc_conv_gen, "lk_voc_conv1d_general_f32");
    ok = ok && bind_fn(eng->fn_voc_lrelu, "lk_voc_lrelu_f32");
    ok = ok && bind_fn(eng->fn_voc_f0_head, "lk_voc_f0_head_f32");
    ok = ok && bind_fn(eng->fn_voc_nsf_prep, "lk_voc_nsf_prep_f32");
    ok = ok && bind_fn(eng->fn_voc_nsf_synth, "lk_voc_nsf_synth_f32");
    ok = ok && bind_fn(eng->fn_voc_stft16, "lk_voc_stft16_f32");
    ok = ok && bind_fn(eng->fn_voc_istft_frames, "lk_voc_istft16_frames_f32");
    ok = ok && bind_fn(eng->fn_voc_istft_ola, "lk_voc_istft16_ola_f32");

    if (!ok) {
        return fail(eng->ctx.last_error);
    }

    if (const char* env_ng = std::getenv("TINYFUSED_NO_GRAPHS")) {
        if (std::string(env_ng) == "1") eng->enable_graphs = false;
    }
    if (eng->ctx.sm_arch < 70) {
        eng->enable_graphs = false;
    }

    return static_cast<void*>(eng.release());
    } catch (const std::exception& ex) {
        g_last_err = std::string("tf_lk_create exception: ") + ex.what();
        return nullptr;
    } catch (...) {
        g_last_err = "tf_lk_create: unknown exception";
        return nullptr;
    }
}

void tf_lk_destroy(void* handle) {
    if (!handle) return;
    auto* eng = static_cast<LoudkitCudaEngine*>(handle);
    {
        std::lock_guard<std::recursive_mutex> lk(eng->ctx.call_mu);
        cudaSetDevice(eng->ctx.device_id);
        tfcuda::flush_autotune_cache(eng->ctx);
        eng->free_all_buffers();
        tfcuda::free_tfw_raw(eng->weights);
        tfcuda::destroy_context(eng->ctx);
    }
    delete eng;
}

const char* tf_lk_last_error(void) {
    return g_last_err.c_str();
}

const char* tf_lk_device_name(void* handle) {
    if (!handle) return "";
    auto* eng = static_cast<LoudkitCudaEngine*>(handle);
    return eng->ctx.device_name.c_str();
}

const char* tf_lk_cubin_path(void* handle) {
    if (!handle) return "";
    auto* eng = static_cast<LoudkitCudaEngine*>(handle);
    return eng->ctx.last_cubin_path.c_str();
}

int tf_lk_get_config(void* handle, int* out_ints, int n_ints, float* out_floats, int n_floats) {
    if (!handle) { g_last_err = "null handle"; return -1; }
    auto* eng = static_cast<LoudkitCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_err, -1);
    const LkConfig& c = eng->cfg;
    int vals[] = {
        c.hidden_size, c.n_layers, c.n_heads, c.n_kv_heads, c.head_dim,
        c.intermediate_size, c.intermediate_pad, c.text_vocab, c.speech_vocab,
        c.max_text_pos, c.max_speech_pos, c.start_text_token, c.stop_text_token,
        c.start_speech_token, c.stop_speech_token, c.speaker_dim, c.flow_spk_dim,
        c.t3_cfg_batch, c.has_fusion_mtp2, c.flow_guidance_cfg, c.euler_steps,
        c.estimator_fp32, c.static_prompt_tokens, c.static_length, c.pad_token_id,
        c.sample_rate, eng->ctx.sm_arch
    };
    int ni = std::min(n_ints, (int)(sizeof(vals) / sizeof(vals[0])));
    if (out_ints && ni > 0) std::memcpy(out_ints, vals, (size_t)ni * sizeof(int));
    float fvals[] = { c.rms_norm_eps, c.flow_guidance_rate };
    int nf = std::min(n_floats, (int)(sizeof(fvals) / sizeof(fvals[0])));
    if (out_floats && nf > 0) std::memcpy(out_floats, fvals, (size_t)nf * sizeof(float));
    return ni;
}

int tf_lk_bf12_stats(void* handle, int64_t* out_hi8_bytes, int64_t* out_lo4_bytes, int* out_n_escapes) {
    if (!handle) { g_last_err = "null handle"; return -1; }
    auto* eng = static_cast<LoudkitCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_err, -1);
    if (!ensure_bf12(*eng)) return -1;
    if (out_hi8_bytes) *out_hi8_bytes = (int64_t)eng->bf12_pool.total_hi8;
    if (out_lo4_bytes) *out_lo4_bytes = (int64_t)eng->bf12_pool.total_lo4;
    if (out_n_escapes) *out_n_escapes = eng->bf12_pool.total_escapes;
    return (int)eng->bf12_pool.mats.size();
}

int tf_lk_audit_kernels(void* handle, int* out_max_local_bytes, int* out_max_regs, char* out_report, int report_cap) {
    if (!handle) { g_last_err = "null handle"; return -1; }
    auto* eng = static_cast<LoudkitCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_err, -1);
    int max_loc = 0, max_reg = 0;
    std::string rep;
    for (const auto& name : eng->own_kernel_names) {
        CUfunction fn = tfcuda::get_kernel(eng->ctx, eng->mod, name.c_str());
        if (!fn) continue;
        tfcuda::KernelResourceInfo info;
        if (tfcuda::audit_kernel(fn, name.c_str(), info)) {
            if (info.local_bytes > max_loc) max_loc = info.local_bytes;
            if (info.num_regs > max_reg) max_reg = info.num_regs;
            char line[256];
            std::snprintf(line, sizeof(line), "%s: regs=%d local=%dB smem=%dB\n",
                name.c_str(), info.num_regs, info.local_bytes, info.shared_bytes);
            rep += line;
        }
    }
    if (out_max_local_bytes) *out_max_local_bytes = max_loc;
    if (out_max_regs) *out_max_regs = max_reg;
    if (out_report && report_cap > 0) {
        size_t n = std::min((size_t)(report_cap - 1), rep.size());
        std::memcpy(out_report, rep.data(), n);
        out_report[n] = '\0';
    }
    return (int)eng->own_kernel_names.size();
}

int tf_lk_philox_kat(void* handle, const uint32_t* ctrs, const uint32_t* keys, uint32_t* out, int N) {
    if (!handle || !ctrs || !keys || !out || N <= 0) { g_last_err = "invalid args"; return -1; }
    auto* eng = static_cast<LoudkitCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_err, -1);
    void *d_c = nullptr, *d_k = nullptr, *d_o = nullptr;
    auto cleanup = [&]() { free_dev(d_c); free_dev(d_k); free_dev(d_o); };
    if (!alloc_dev(d_c, (size_t)N * 16ULL, g_last_err) ||
        !alloc_dev(d_k, (size_t)N * 8ULL, g_last_err) ||
        !alloc_dev(d_o, (size_t)N * 16ULL, g_last_err)) {
        cleanup(); return -1;
    }
    cudaMemcpyAsync(d_c, ctrs, (size_t)N * 16ULL, cudaMemcpyHostToDevice, eng->ctx.stream);
    cudaMemcpyAsync(d_k, keys, (size_t)N * 8ULL, cudaMemcpyHostToDevice, eng->ctx.stream);
    void* a[] = { &d_c, &d_k, &d_o, &N };
    bool ok = tfcuda::launch_kernel(eng->ctx, eng->fn_philox_kat, div_up(N, 64), 1, 1, 64, 1, 1, 0, a);
    if (ok) {
        cudaMemcpyAsync(out, d_o, (size_t)N * 16ULL, cudaMemcpyDeviceToHost, eng->ctx.stream);
        cudaStreamSynchronize(eng->ctx.stream);
    } else {
        g_last_err = eng->ctx.last_error;
    }
    cleanup();
    return ok ? 0 : -1;
}

// Stage 1: Full Zero-Sync On-GPU T3 Generation (single & fusion_mtp2, FP16 / BF12 / Q8)
int tf_lk_t3_generate(
    void* handle,
    const int* text_tokens, int n_text,       // raw text tokens (we frame with START=255, STOP=0)
    const float* speaker_emb,                  // [speaker_dim]
    const int* prompt_tokens, int n_prompt,    // [n_prompt]
    float emotion_adv,
    const int* prefix_tokens, int n_prefix,    // optional prefix speech tokens
    const int* silence_ids, int n_silence,     // if n_silence < 0, use manifest defaults
    uint64_t seed,
    int max_new_tokens,
    int eos_floor,
    double temperature,
    double rep_penalty,
    double min_p,
    int greedy,
    int observe_eos,
    int quant_mode,                            // 0=FP16, 1=BF12, 2=Q8_g32
    float cfg_weight,                          // 0.0 for loudr-1/turbo, 0.5 for Chatterbox
    int* out_tokens, int out_cap,
    int* out_peak_at, double* out_peak_prob,
    double* out_ms,
    int (*cancel_cb)(void*), void* cancel_ctx,
    // Optional: the exponential numbers of torch.multinomial, one row of speech_vocab per token, row i % draw_rows for
    // token i. draw(ctx, first, count) must queue the rows of tokens [first, first + count) on draw_stream.
    const float* draws, int draw_rows, void* draw_stream, int (*draw)(void*, int, int), void* draw_ctx)
{
    if (!handle || !speaker_emb || !prompt_tokens || n_prompt <= 0 || !out_tokens || out_cap <= 0) {
        g_last_err = "tf_lk_t3_generate: invalid arguments";
        return -1;
    }
    auto* eng = static_cast<LoudkitCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_err, -1);

    const int kChunk = 8;  // tokens per replay of the graph
    if (draws && (!draw || draw_rows < 3 * kChunk || eng->cfg.has_fusion_mtp2)) {
        g_last_err = "tf_lk_t3_generate: unsupported draws";
        return -1;
    }
    // Queue random numbers behind the caller's stream, and let the decoder wait for them on the card.
    auto queue_draws = [&](int first) -> bool {
        if (!draws || first >= max_new_tokens) return true;
        if (draw(draw_ctx, first, first ? std::min(kChunk, max_new_tokens - first) : 1) != 0) {
            g_last_err = "tf_lk_t3_generate: the caller's random numbers failed";
            return false;
        }
        cudaError_t ce = cudaSuccess;
        if (!eng->draw_event) ce = cudaEventCreateWithFlags(&eng->draw_event, cudaEventDisableTiming);
        if (ce == cudaSuccess) ce = cudaEventRecord(eng->draw_event, static_cast<cudaStream_t>(draw_stream));
        if (ce == cudaSuccess) ce = cudaStreamWaitEvent(eng->ctx.stream, eng->draw_event, 0);
        if (ce != cudaSuccess) g_last_err = std::string("tf_lk_t3_generate draws: ") + cudaGetErrorString(ce);
        return ce == cudaSuccess;
    };

    if (cancel_cb && cancel_cb(cancel_ctx)) return -2;

    if (max_new_tokens <= 0) {
        if (out_peak_at) *out_peak_at = -1;
        if (out_peak_prob) *out_peak_prob = 0.0;
        if (out_ms) *out_ms = 0.0;
        return 0;
    }

    if (quant_mode == 1 && !ensure_bf12(*eng)) return -1;
    if (quant_mode == 2 && !ensure_q8(*eng)) return -1;

    double t_start = now_ms();
    bool fused = (eng->cfg.has_fusion_mtp2 != 0);
    int B = (eng->cfg.t3_cfg_batch >= 2 && cfg_weight > 0.0f) ? 2 : 1;
    int eff_prefix = fused ? (n_prefix - (n_prefix % 2)) : n_prefix;
    int p_slots = fused ? (eff_prefix / 2) : eff_prefix;
    int T_txt = n_text + 2;
    if (T_txt > eng->cfg.max_text_pos) {
        g_last_err = "text tokens exceed max_text_pos";
        return -1;
    }
    int n_start = eng->cfg.n_start_tokens;
    int prefill_len = 34 + T_txt + n_start + p_slots;
    int cap_eff = std::min(max_new_tokens, out_cap);
    int need_ctx = prefill_len + (fused ? (cap_eff / 2 + 4) : (cap_eff + 4));
    if (!ensure_t3_buffers(*eng, need_ctx, prefill_len + 4, cap_eff + 32)) return -1;

    // 1. Voice conditioning (cached per voice!)
    void* d_cond = nullptr;
    if (!get_or_compute_cond(*eng, speaker_emb, prompt_tokens, n_prompt, emotion_adv, d_cond)) return -1;

    // 2. Upload framed text tokens + prefix tokens + silence mask + seen mask
    std::vector<int> framed((size_t)T_txt);
    framed[0] = eng->cfg.start_text_token;
    for (int i = 0; i < n_text; ++i) framed[(size_t)i + 1] = text_tokens[i];
    framed[(size_t)T_txt - 1] = eng->cfg.stop_text_token;
    cudaMemcpyAsync(eng->d_t3_pf_text, framed.data(), (size_t)T_txt * sizeof(int), cudaMemcpyHostToDevice, eng->ctx.stream);

    int V = eng->cfg.speech_vocab;
    std::vector<uint8_t> h_seen((size_t)V, 0u);
    // chatterbox applies the repetition penalty to its start token too.
    if (eng->cfg.n_start_tokens > 1) h_seen[(size_t)eng->cfg.start_speech_token] = 1u;
    if (eff_prefix > 0 && prefix_tokens) {
        cudaMemcpyAsync(eng->d_t3_pf_prefix, prefix_tokens, (size_t)eff_prefix * sizeof(int), cudaMemcpyHostToDevice, eng->ctx.stream);
        for (int i = 0; i < eff_prefix; ++i) {
            int tok = prefix_tokens[i];
            if (tok >= 0 && tok < V) h_seen[(size_t)tok] = 1u;
        }
    }
    cudaMemcpyAsync(eng->d_t3_seen, h_seen.data(), (size_t)V, cudaMemcpyHostToDevice, eng->ctx.stream);

    std::vector<uint8_t> h_sil((size_t)V, 0u);
    if (n_silence < 0) {
        for (int sid : eng->default_silence_ids) {
            if (sid >= 0 && sid < V) h_sil[(size_t)sid] = 1u;
        }
    } else if (n_silence > 0 && silence_ids) {
        for (int i = 0; i < n_silence; ++i) {
            int sid = silence_ids[i];
            if (sid >= 0 && sid < V) h_sil[(size_t)sid] = 1u;
        }
    }
    cudaMemcpyAsync(eng->d_t3_silence, h_sil.data(), (size_t)V, cudaMemcpyHostToDevice, eng->ctx.stream);

    // 3. If fusion_mtp2 with prefix pairs, fuse prefix pairs
    int use_fused_prefix = (fused && p_slots > 0) ? 1 : 0;
    if (use_fused_prefix) {
        int D = 1024;
        void* a_cat[] = { &eng->d_t3_pf_prefix, &eng->t3_speech_emb, &eng->d_t3_pf_pcat, &eng->d_t3_pf_pfused, &p_slots };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_t3_concat_pairs, div_up(D / 4, 64), (unsigned int)p_slots, 1, 64, 1, 1, 0, a_cat)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
        if (!tfcuda::lt_gemm_nt(eng->ctx, p_slots, D, 2 * D, CUDA_R_16F, eng->d_t3_pf_pcat, CUDA_R_16F, eng->t3_fuse0_w, CUDA_R_16F, eng->d_t3_pf_pmid)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
        void* a_gelu[] = { &eng->d_t3_pf_pmid, &eng->t3_fuse0_b, &p_slots, &D };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_t3_bias_gelu_f16, div_up(D / 4, 64), (unsigned int)p_slots, 1, 64, 1, 1, 0, a_gelu)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
        if (!tfcuda::lt_gemm_nt(eng->ctx, p_slots, D, D, CUDA_R_16F, eng->d_t3_pf_pmid, CUDA_R_16F, eng->t3_fuse2_w, CUDA_R_16F, eng->d_t3_pf_o)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
        void* a_res[] = { &eng->d_t3_pf_pfused, &eng->d_t3_pf_o, &eng->t3_fuse2_b, &p_slots, &D };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_res_add_bias_f16, div_up(D / 4, 64), (unsigned int)p_slots, 1, 64, 1, 1, 0, a_res)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
    }

    // 4. Assemble prefill embeddings [B, prefill_len, 1024] FP16 + run prefill stack
    {
        int start_sp = eng->cfg.start_speech_token;
        void* a[] = { &d_cond, &eng->d_t3_pf_text, &eng->t3_text_emb, &eng->t3_text_pos,
                      &eng->t3_speech_emb, &eng->t3_speech_pos, &eng->d_t3_pf_prefix,
                      &eng->d_t3_pf_pfused, &eng->d_t3_pf_x,
                      &B, &T_txt, &p_slots, &start_sp, &use_fused_prefix, &n_start };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_t3_asm_prefill,
                div_up(1024 / 4, 64), (unsigned int)prefill_len, (unsigned int)B, 64, 1, 1, 0, a)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
    }
    if (!run_t3_prefill_stack(*eng, B, prefill_len)) {
        g_last_err = eng->ctx.last_error; return -1;
    }

    // 5. Extract last prefill hidden state [B, 1024] FP32 into d_t3_dec_xn
    {
        void* a[] = { &eng->d_t3_pf_xn, &eng->d_t3_dec_xn, &B, &prefill_len };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_t3_extract_last, div_up(1024 / 4, 64), (unsigned int)B, 1, 64, 1, 1, 0, a)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
    }

    // 6. Initialize on-device LkT3State (pair_idx=-1, kv_pos=prefill_len-1, speech_pos=p_slots so prefill draw advances to 0, prefill_len, p_slots+1!)
    LkT3StateHost init_st{};
    init_st.step = 0;
    init_st.pair_idx = -1;
    init_st.kv_pos = prefill_len - 1;
    init_st.speech_pos = p_slots;
    init_st.max_new_tokens = cap_eff;
    init_st.eos_floor = eos_floor;
    init_st.stop_token = eng->cfg.stop_speech_token;
    init_st.done = 0;
    init_st.valid_second = 0;
    init_st.cur_tok_a = 0;
    init_st.cur_tok_b = 0;
    init_st.n_out = 0;
    init_st.peak_at = -1;
    init_st.use_min_p = (min_p > 0.0) ? 1 : 0;
    init_st.observe_eos = observe_eos ? 1 : 0;
    init_st.greedy = greedy ? 1 : 0;
    init_st.cfg_batch = B;
    init_st.cfg_weight = cfg_weight;
    init_st.reading = -1;
    init_st.seed = seed;
    init_st.peak_prob = 0.0;
    init_st.temperature = (temperature > 0.0) ? temperature : 1.0;
    init_st.rep_penalty = (rep_penalty > 0.0) ? rep_penalty : 1.0;
    init_st.min_p_log = (min_p > 0.0) ? std::log(min_p) : -1e300;
    init_st.draws = draws;
    init_st.draw_rows = draw_rows;
    std::memcpy(eng->h_t3_state, &init_st, sizeof(init_st));
    cudaMemcpyAsync(eng->d_t3_state, eng->h_t3_state, sizeof(init_st), cudaMemcpyHostToDevice, eng->ctx.stream);

    // 7. Prefill draw(s) from d_t3_dec_xn
    int D = 1024;
    if (!queue_draws(0)) return -1;
    if (!launch_t3_dec_gemv(*eng, quant_mode, eng->d_t3_dec_xn, nullptr, eng->t3_speech_head, eng->bf12_head, eng->q8_head,
                            eng->d_t3_dec_logits, V, D, 4, 0)) {
        g_last_err = eng->ctx.last_error; return -1;
    }
    int role1 = fused ? 1 : 0;
    {
        void* a[] = { &eng->d_t3_state, &eng->d_t3_dec_logits, &eng->d_t3_seen, &eng->d_t3_silence,
                      &eng->d_t3_sbuf, &eng->d_t3_out_toks, &V, &role1 };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_t3_sample_f64, 1, 1, 1, 256, 1, 1, 0, a)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
    }
    if (fused) {
        void* a_c[] = { &eng->d_t3_state, &eng->d_t3_dec_xn, &eng->t3_speech_emb, &eng->d_t3_dec_cat };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_t3_dec_cat_h2, div_up(D / 4, 64), 1, 1, 64, 1, 1, 0, a_c)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
        int K2048 = 2 * D;
        if (!launch_t3_dec_gemv(*eng, quant_mode, eng->d_t3_dec_cat, nullptr, eng->t3_head2_w, eng->bf12_head2, eng->q8_head2,
                                eng->d_t3_dec_logits, V, K2048, 4, 1)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
        int role2 = 2;
        void* a_s[] = { &eng->d_t3_state, &eng->d_t3_dec_logits, &eng->d_t3_seen, &eng->d_t3_silence,
                        &eng->d_t3_sbuf, &eng->d_t3_out_toks, &V, &role2 };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_t3_sample_f64, 1, 1, 1, 256, 1, 1, 0, a_s)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
    }

    // 8. Zero-Sync Captured CUDA Graph Decode Loop (8 single steps OR 4 fusion_mtp2 pairs per replay!)
    int chunk_slots = fused ? 4 : kChunk;
    if (!queue_draws(1)) return -1;
    uint64_t gkey_data[6] = {
        1ULL, (uint64_t)quant_mode, (uint64_t)B, (uint64_t)(fused ? 1 : 0),
        (uint64_t)eng->cap_t3_ctx, (uint64_t)chunk_slots
    };
    uint64_t gkey = tfcuda::fnv1a64(gkey_data, sizeof(gkey_data));

    if (cap_eff > (fused ? 2 : 1)) {
        const WideFetch wide(quant_mode == 0 && B == 1 && eng->ctx.sm_arch == 89);
        if (eng->enable_graphs && !tfcuda::graph_has(eng->ctx, gkey)) {
            cudaStreamSynchronize(eng->ctx.stream);
            tfcuda::GraphCaptureGuard cg(eng->ctx);
            if (cg.begin()) {
                bool cap_ok = true;
                for (int cs = 0; cs < chunk_slots && cap_ok; ++cs) {
                    eng->note_spans = quant_mode == 0;
                    if (eng->note_spans) eng->spans.assign(1, { nullptr, 0 });
                    cap_ok = run_t3_decode_one_slot(*eng, quant_mode, B, fused, true);
                    eng->note_spans = false;
                }
                if (!cap_ok || !cg.end(gkey)) {
                    g_last_err = eng->ctx.last_error;
                    return -1;
                }
                if (quant_mode == 0 && !eng->prepare_read_ahead()) return -1;
            }
        }

        int max_iters = (cap_eff + 7) / 8 + 2;
        for (int it = 0; it < max_iters; ++it) {
            if (cancel_cb && cancel_cb(cancel_ctx)) return -2;
            if (eng->enable_graphs && tfcuda::graph_has(eng->ctx, gkey)) {
                if (!tfcuda::graph_launch(eng->ctx, gkey)) {
                    g_last_err = eng->ctx.last_error; return -1;
                }
                if (quant_mode == 0) eng->read_ahead(it * chunk_slots, (it + 1) * chunk_slots, B);
            } else {
                for (int cs = 0; cs < chunk_slots; ++cs) {
                    if (!run_t3_decode_one_slot(*eng, quant_mode, B, fused, true)) {
                        g_last_err = eng->ctx.last_error; return -1;
                    }
                }
            }
            cudaError_t ce = cudaMemcpyAsync(eng->h_t3_state, eng->d_t3_state, sizeof(LkT3StateHost), cudaMemcpyDeviceToHost, eng->ctx.stream);
            if (ce != cudaSuccess) {
                g_last_err = std::string("tf_lk_t3_generate D2H state failed: ") + cudaGetErrorString(ce);
                return -1;
            }
            // The numbers of the next replay are drawn while this one runs.
            if (!queue_draws(1 + (it + 1) * chunk_slots)) return -1;
            ce = cudaStreamSynchronize(eng->ctx.stream);
            if (ce != cudaSuccess) {
                g_last_err = std::string("tf_lk_t3_generate sync failed: ") + cudaGetErrorString(ce);
                return -1;
            }
            if (eng->h_t3_state->done) break;
        }
    } else {
        cudaError_t ce = cudaMemcpyAsync(eng->h_t3_state, eng->d_t3_state, sizeof(LkT3StateHost), cudaMemcpyDeviceToHost, eng->ctx.stream);
        if (ce != cudaSuccess) {
            g_last_err = std::string("tf_lk_t3_generate D2H state failed: ") + cudaGetErrorString(ce);
            return -1;
        }
        ce = cudaStreamSynchronize(eng->ctx.stream);
        if (ce != cudaSuccess) {
            g_last_err = std::string("tf_lk_t3_generate sync failed: ") + cudaGetErrorString(ce);
            return -1;
        }
    }

    int n_out = std::min(eng->h_t3_state->n_out, cap_eff);
    if (n_out > 0) {
        cudaError_t ce = cudaMemcpyAsync(out_tokens, eng->d_t3_out_toks, (size_t)n_out * sizeof(int), cudaMemcpyDeviceToHost, eng->ctx.stream);
        if (ce != cudaSuccess) {
            g_last_err = std::string("tf_lk_t3_generate D2H tokens failed: ") + cudaGetErrorString(ce);
            return -1;
        }
        ce = cudaStreamSynchronize(eng->ctx.stream);
        if (ce != cudaSuccess) {
            g_last_err = std::string("tf_lk_t3_generate tokens sync failed: ") + cudaGetErrorString(ce);
            return -1;
        }
    }
    if (out_peak_at) *out_peak_at = eng->h_t3_state->peak_at;
    if (out_peak_prob) *out_peak_prob = eng->h_t3_state->peak_prob;
    if (out_ms) *out_ms = now_ms() - t_start;
    tfcuda::flush_autotune_cache(eng->ctx);
    return n_out;
}

// Stage 1: Exact Teacher-Forced Logits (for parity verification & conformance)
int tf_lk_t3_teacher_forced(
    void* handle,
    const int* text_tokens, int n_text,
    const float* speaker_emb,
    const int* prompt_tokens, int n_prompt,
    float emotion_adv,
    const int* forced_tokens, int n_forced,
    float* out_logits) // [(n_forced + 1) * speech_vocab] FP32
{
    if (!handle || !speaker_emb || !prompt_tokens || n_prompt <= 0 || !out_logits || n_forced < 0) {
        g_last_err = "tf_lk_t3_teacher_forced: invalid args";
        return -1;
    }
    auto* eng = static_cast<LoudkitCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_err, -1);

    bool fused = (eng->cfg.has_fusion_mtp2 != 0);
    int paired = fused ? (n_forced - (n_forced % 2)) : n_forced;
    int p_slots = fused ? (paired / 2) : paired;
    int T_txt = n_text + 2;
    int n_start = eng->cfg.n_start_tokens;
    int speech_start = 34 + T_txt + n_start - 1;  // the last start token predicts the first token
    int prefill_len = speech_start + 1 + p_slots;
    int V = eng->cfg.speech_vocab;
    int D = 1024;
    int B = 1;

    if (!ensure_t3_buffers(*eng, prefill_len + 4, prefill_len + 4, 64)) return -1;

    void* d_cond = nullptr;
    if (!get_or_compute_cond(*eng, speaker_emb, prompt_tokens, n_prompt, emotion_adv, d_cond)) return -1;

    std::vector<int> framed((size_t)T_txt);
    framed[0] = eng->cfg.start_text_token;
    for (int i = 0; i < n_text; ++i) framed[(size_t)i + 1] = text_tokens[i];
    framed[(size_t)T_txt - 1] = eng->cfg.stop_text_token;
    cudaMemcpyAsync(eng->d_t3_pf_text, framed.data(), (size_t)T_txt * sizeof(int), cudaMemcpyHostToDevice, eng->ctx.stream);

    if (paired > 0 && forced_tokens) {
        cudaMemcpyAsync(eng->d_t3_pf_prefix, forced_tokens, (size_t)paired * sizeof(int), cudaMemcpyHostToDevice, eng->ctx.stream);
    }

    int use_fused_prefix = (fused && p_slots > 0) ? 1 : 0;
    if (use_fused_prefix) {
        void* a_cat[] = { &eng->d_t3_pf_prefix, &eng->t3_speech_emb, &eng->d_t3_pf_pcat, &eng->d_t3_pf_pfused, &p_slots };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_t3_concat_pairs, div_up(D / 4, 64), (unsigned int)p_slots, 1, 64, 1, 1, 0, a_cat)) return -1;
        if (!tfcuda::lt_gemm_nt(eng->ctx, p_slots, D, 2 * D, CUDA_R_16F, eng->d_t3_pf_pcat, CUDA_R_16F, eng->t3_fuse0_w, CUDA_R_16F, eng->d_t3_pf_pmid)) return -1;
        void* a_g[] = { &eng->d_t3_pf_pmid, &eng->t3_fuse0_b, &p_slots, &D };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_t3_bias_gelu_f16, div_up(D / 4, 64), (unsigned int)p_slots, 1, 64, 1, 1, 0, a_g)) return -1;
        if (!tfcuda::lt_gemm_nt(eng->ctx, p_slots, D, D, CUDA_R_16F, eng->d_t3_pf_pmid, CUDA_R_16F, eng->t3_fuse2_w, CUDA_R_16F, eng->d_t3_pf_o)) return -1;
        void* a_r[] = { &eng->d_t3_pf_pfused, &eng->d_t3_pf_o, &eng->t3_fuse2_b, &p_slots, &D };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_res_add_bias_f16, div_up(D / 4, 64), (unsigned int)p_slots, 1, 64, 1, 1, 0, a_r)) return -1;
    }

    int start_sp = eng->cfg.start_speech_token;
    void* a_asm[] = { &d_cond, &eng->d_t3_pf_text, &eng->t3_text_emb, &eng->t3_text_pos,
                      &eng->t3_speech_emb, &eng->t3_speech_pos, &eng->d_t3_pf_prefix,
                      &eng->d_t3_pf_pfused, &eng->d_t3_pf_x,
                      &B, &T_txt, &p_slots, &start_sp, &use_fused_prefix, &n_start };
    if (!tfcuda::launch_kernel(eng->ctx, eng->fn_t3_asm_prefill,
            div_up(D / 4, 64), (unsigned int)prefill_len, 1, 64, 1, 1, 0, a_asm)) {
        g_last_err = eng->ctx.last_error; return -1;
    }
    if (!run_t3_prefill_stack(*eng, 1, prefill_len)) {
        g_last_err = eng->ctx.last_error; return -1;
    }

    int n_states = 1 + p_slots;
    const void* states_ptr = static_cast<const uint8_t*>(eng->d_t3_pf_xn) + (size_t)speech_start * D * 2ULL;

    if (!fused) {
        if (!tfcuda::lt_gemm_nt(eng->ctx, n_states, V, D, CUDA_R_16F, states_ptr, CUDA_R_16F, eng->t3_speech_head, CUDA_R_32F, eng->d_t3_pf_logits)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
        cudaMemcpyAsync(out_logits, eng->d_t3_pf_logits, (size_t)n_states * V * sizeof(float), cudaMemcpyDeviceToHost, eng->ctx.stream);
        cudaStreamSynchronize(eng->ctx.stream);
        return n_states;
    }

    // fusion_mtp2: even rows from speech_head(states), odd rows from head2([states[:n_first]; e(forced[0::2])])
    if (!tfcuda::lt_gemm_nt(eng->ctx, n_states, V, D, CUDA_R_16F, states_ptr, CUDA_R_16F, eng->t3_speech_head, CUDA_R_32F, eng->d_t3_pf_logits)) {
        g_last_err = eng->ctx.last_error; return -1;
    }
    std::vector<float> even_buf((size_t)n_states * (size_t)V);
    cudaMemcpyAsync(even_buf.data(), eng->d_t3_pf_logits, even_buf.size() * sizeof(float), cudaMemcpyDeviceToHost, eng->ctx.stream);

    int n_first = (n_forced + 1) / 2;
    std::vector<float> odd_buf((size_t)n_first * (size_t)V);
    if (n_first > 0) {
        std::vector<int> first_ids((size_t)n_first);
        for (int i = 0; i < n_first; ++i) first_ids[(size_t)i] = forced_tokens[2 * i];
        cudaMemcpyAsync(eng->d_t3_pf_prefix, first_ids.data(), (size_t)n_first * sizeof(int), cudaMemcpyHostToDevice, eng->ctx.stream);
        void* a_c[] = { &states_ptr, &eng->d_t3_pf_prefix, &eng->t3_speech_emb, &eng->d_t3_pf_pcat, &n_first };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_t3_tf_cat_h2, div_up(D / 4, 64), (unsigned int)n_first, 1, 64, 1, 1, 0, a_c)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
        if (!tfcuda::lt_gemm_nt(eng->ctx, n_first, V, 2 * D, CUDA_R_16F, eng->d_t3_pf_pcat, CUDA_R_16F, eng->t3_head2_w, CUDA_R_32F, eng->d_t3_pf_logits)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
        cudaMemcpyAsync(odd_buf.data(), eng->d_t3_pf_logits, odd_buf.size() * sizeof(float), cudaMemcpyDeviceToHost, eng->ctx.stream);
    }
    cudaStreamSynchronize(eng->ctx.stream);

    for (int i = 0; i < n_states; ++i) {
        if (2 * i < n_forced + 1) {
            std::memcpy(out_logits + (size_t)(2 * i) * V, even_buf.data() + (size_t)i * V, (size_t)V * sizeof(float));
        }
    }
    for (int i = 0; i < n_first; ++i) {
        if (2 * i + 1 < n_forced + 1) {
            std::memcpy(out_logits + (size_t)(2 * i + 1) * V, odd_buf.data() + (size_t)i * V, (size_t)V * sizeof(float));
        }
    }
    return n_forced + 1;
}

// Stage 1 step-by-step API (for custom Python Sampler / per-token cancellation)
int tf_lk_t3_prefill_step(
    void* handle,
    const int* text_tokens, int n_text,
    const float* speaker_emb,
    const int* prompt_tokens, int n_prompt,
    float emotion_adv,
    const int* prefix_tokens, int n_prefix,
    int max_new_tokens,
    int quant_mode,
    float cfg_weight,
    float* out_logits) // [speech_vocab] FP32
{
    if (!handle || !speaker_emb || !prompt_tokens || n_prompt <= 0 || !out_logits) {
        g_last_err = "tf_lk_t3_prefill_step: invalid args"; return -1;
    }
    auto* eng = static_cast<LoudkitCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_err, -1);
    if (quant_mode == 1 && !ensure_bf12(*eng)) return -1;
    if (quant_mode == 2 && !ensure_q8(*eng)) return -1;

    bool fused = (eng->cfg.has_fusion_mtp2 != 0);
    int B = (eng->cfg.t3_cfg_batch >= 2 && cfg_weight > 0.0f) ? 2 : 1;
    int eff_prefix = fused ? (n_prefix - (n_prefix % 2)) : n_prefix;
    int p_slots = fused ? (eff_prefix / 2) : eff_prefix;
    int T_txt = n_text + 2;
    int n_start = eng->cfg.n_start_tokens;
    int prefill_len = 34 + T_txt + n_start + p_slots;
    int V = eng->cfg.speech_vocab;
    int D = 1024;
    int need_ctx = prefill_len + max_new_tokens + 8;
    if (!ensure_t3_buffers(*eng, need_ctx, prefill_len + 4, max_new_tokens + 16)) return -1;

    void* d_cond = nullptr;
    if (!get_or_compute_cond(*eng, speaker_emb, prompt_tokens, n_prompt, emotion_adv, d_cond)) return -1;

    std::vector<int> framed((size_t)T_txt);
    framed[0] = eng->cfg.start_text_token;
    for (int i = 0; i < n_text; ++i) framed[(size_t)i + 1] = text_tokens[i];
    framed[(size_t)T_txt - 1] = eng->cfg.stop_text_token;
    cudaMemcpyAsync(eng->d_t3_pf_text, framed.data(), (size_t)T_txt * sizeof(int), cudaMemcpyHostToDevice, eng->ctx.stream);
    if (eff_prefix > 0 && prefix_tokens) {
        cudaMemcpyAsync(eng->d_t3_pf_prefix, prefix_tokens, (size_t)eff_prefix * sizeof(int), cudaMemcpyHostToDevice, eng->ctx.stream);
    }

    int use_fused_prefix = (fused && p_slots > 0) ? 1 : 0;
    if (use_fused_prefix) {
        void* a_cat[] = { &eng->d_t3_pf_prefix, &eng->t3_speech_emb, &eng->d_t3_pf_pcat, &eng->d_t3_pf_pfused, &p_slots };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_t3_concat_pairs, div_up(D / 4, 64), (unsigned int)p_slots, 1, 64, 1, 1, 0, a_cat)) return -1;
        if (!tfcuda::lt_gemm_nt(eng->ctx, p_slots, D, 2 * D, CUDA_R_16F, eng->d_t3_pf_pcat, CUDA_R_16F, eng->t3_fuse0_w, CUDA_R_16F, eng->d_t3_pf_pmid)) return -1;
        void* a_g[] = { &eng->d_t3_pf_pmid, &eng->t3_fuse0_b, &p_slots, &D };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_t3_bias_gelu_f16, div_up(D / 4, 64), (unsigned int)p_slots, 1, 64, 1, 1, 0, a_g)) return -1;
        if (!tfcuda::lt_gemm_nt(eng->ctx, p_slots, D, D, CUDA_R_16F, eng->d_t3_pf_pmid, CUDA_R_16F, eng->t3_fuse2_w, CUDA_R_16F, eng->d_t3_pf_o)) return -1;
        void* a_r[] = { &eng->d_t3_pf_pfused, &eng->d_t3_pf_o, &eng->t3_fuse2_b, &p_slots, &D };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_res_add_bias_f16, div_up(D / 4, 64), (unsigned int)p_slots, 1, 64, 1, 1, 0, a_r)) return -1;
    }

    int start_sp = eng->cfg.start_speech_token;
    void* a_asm[] = { &d_cond, &eng->d_t3_pf_text, &eng->t3_text_emb, &eng->t3_text_pos,
                      &eng->t3_speech_emb, &eng->t3_speech_pos, &eng->d_t3_pf_prefix,
                      &eng->d_t3_pf_pfused, &eng->d_t3_pf_x,
                      &B, &T_txt, &p_slots, &start_sp, &use_fused_prefix, &n_start };
    if (!tfcuda::launch_kernel(eng->ctx, eng->fn_t3_asm_prefill,
            div_up(D / 4, 64), (unsigned int)prefill_len, (unsigned int)B, 64, 1, 1, 0, a_asm)) return -1;
    if (!run_t3_prefill_stack(*eng, B, prefill_len)) return -1;
    {
        void* a[] = { &eng->d_t3_pf_xn, &eng->d_t3_dec_xn, &B, &prefill_len };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_t3_extract_last, div_up(D / 4, 64), (unsigned int)B, 1, 64, 1, 1, 0, a)) return -1;
    }

    LkT3StateHost st{};
    st.kv_pos = prefill_len;
    st.speech_pos = p_slots + 1;
    st.done = 0;
    st.valid_second = 1;
    st.cfg_batch = B;
    st.cfg_weight = cfg_weight;
    std::memcpy(eng->h_t3_state, &st, sizeof(st));
    cudaMemcpyAsync(eng->d_t3_state, eng->h_t3_state, sizeof(st), cudaMemcpyHostToDevice, eng->ctx.stream);

    if (!launch_t3_dec_gemv(*eng, quant_mode, eng->d_t3_dec_xn, nullptr, eng->t3_speech_head, eng->bf12_head, eng->q8_head,
                            eng->d_t3_dec_logits, V, D, 4, 0)) return -1;
    cudaMemcpyAsync(out_logits, eng->d_t3_dec_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, eng->ctx.stream);
    cudaStreamSynchronize(eng->ctx.stream);
    return prefill_len;
}

int tf_lk_t3_head2_logits(void* handle, int first_tok, int quant_mode, float* out_logits) {
    if (!handle || !out_logits) { g_last_err = "invalid args"; return -1; }
    auto* eng = static_cast<LoudkitCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_err, -1);
    if (!eng->cfg.has_fusion_mtp2) { g_last_err = "model does not have fusion_mtp2 head2"; return -1; }
    if (quant_mode == 1 && !ensure_bf12(*eng)) return -1;
    if (quant_mode == 2 && !ensure_q8(*eng)) return -1;
    eng->h_t3_state->cur_tok_a = first_tok;
    eng->h_t3_state->valid_second = 1;
    cudaMemcpyAsync(eng->d_t3_state, eng->h_t3_state, sizeof(LkT3StateHost), cudaMemcpyHostToDevice, eng->ctx.stream);
    int D = 1024, K2048 = 2048, V = eng->cfg.speech_vocab;
    void* a[] = { &eng->d_t3_state, &eng->d_t3_dec_xn, &eng->t3_speech_emb, &eng->d_t3_dec_cat };
    if (!tfcuda::launch_kernel(eng->ctx, eng->fn_t3_dec_cat_h2, div_up(D / 4, 64), 1, 1, 64, 1, 1, 0, a)) return -1;
    if (!launch_t3_dec_gemv(*eng, quant_mode, eng->d_t3_dec_cat, nullptr, eng->t3_head2_w, eng->bf12_head2, eng->q8_head2,
                            eng->d_t3_dec_logits, V, K2048, 4, 1)) return -1;
    cudaMemcpyAsync(out_logits, eng->d_t3_dec_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, eng->ctx.stream);
    cudaStreamSynchronize(eng->ctx.stream);
    return 0;
}

int tf_lk_t3_decode_step_logits(
    void* handle,
    int tok_a, int tok_b,
    int kv_pos, int speech_pos,
    int quant_mode,
    float* out_logits)
{
    if (!handle || !out_logits) { g_last_err = "invalid args"; return -1; }
    auto* eng = static_cast<LoudkitCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_err, -1);
    if (quant_mode == 1 && !ensure_bf12(*eng)) return -1;
    if (quant_mode == 2 && !ensure_q8(*eng)) return -1;
    bool fused = (eng->cfg.has_fusion_mtp2 != 0);
    int B = eng->h_t3_state->cfg_batch;
    eng->h_t3_state->cur_tok_a = tok_a;
    eng->h_t3_state->cur_tok_b = tok_b;
    eng->h_t3_state->kv_pos = kv_pos;
    eng->h_t3_state->speech_pos = speech_pos;
    eng->h_t3_state->done = 0;
    cudaMemcpyAsync(eng->d_t3_state, eng->h_t3_state, sizeof(LkT3StateHost), cudaMemcpyHostToDevice, eng->ctx.stream);

    if (!run_t3_decode_one_slot(*eng, quant_mode, B, fused, false)) {
        g_last_err = eng->ctx.last_error; return -1;
    }
    int V = eng->cfg.speech_vocab;
    cudaMemcpyAsync(out_logits, eng->d_t3_dec_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, eng->ctx.stream);
    cudaStreamSynchronize(eng->ctx.stream);
    return 0;
}

// Stage 2: Flow Decode (Conformer FP32 + 1D U-Net Estimator + Euler + CUDA Graph!)
int tf_lk_flow_decode(
    void* handle,
    const int* row_tokens, int T_tok,
    const float* cond_mel,          // [80, 2 * T_tok]
    const float* flow_embedding,    // [192]
    int prompt_frames,
    int n_speech,
    uint64_t seed,
    int euler_steps,
    const float* euler_grid, int grid_len, // optional explicit grid (if grid_len >= 2)
    int guidance_cfg,               // 0=single_path, 1=cfg_dual_path
    float guidance_rate,
    float* out_mel,                 // [80, 2 * n_speech]
    double* out_ms,
    const float* prior)             // optional [80, 2 * T_tok]; like cond_mel and out_mel in host or device memory
{
    if (!handle || !row_tokens || T_tok <= 0 || !cond_mel || !flow_embedding || !out_mel || n_speech < 0) {
        g_last_err = "tf_lk_flow_decode: invalid args"; return -1;
    }
    auto* eng = static_cast<LoudkitCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_err, -1);

    if (n_speech == 0) {
        if (out_ms) *out_ms = 0.0;
        return 0;
    }

    int T2 = 2 * T_tok;
    int n_out = 2 * n_speech;
    if (prompt_frames < 0 || prompt_frames + n_out > T2) {
        g_last_err = "tf_lk_flow_decode: prompt_frames + 2*n_speech exceeds 2*T_tok";
        return -1;
    }

    int B_est = guidance_cfg ? 2 : 1;
    if (!ensure_flow_buffers(*eng, T_tok, B_est)) return -1;

    std::vector<float> grid;
    if (euler_grid && grid_len >= 2) {
        grid.assign(euler_grid, euler_grid + grid_len);
    } else {
        int K = (euler_steps > 0) ? euler_steps : eng->cfg.euler_steps;
        grid.resize((size_t)K + 1);
        for (int i = 0; i <= K; ++i) {
            grid[(size_t)i] = (float)(1.0 - std::cos(((double)i / (double)K) * 1.5707963267948966));
        }
    }

    double t_start = now_ms();

    // Async upload inputs (fixed device addresses so captured graph replays with any tokens/voice/seed!)
    cudaMemcpyAsync(eng->d_flow_toks, row_tokens, (size_t)T_tok * sizeof(int), cudaMemcpyHostToDevice, eng->ctx.stream);
    cudaMemcpyAsync(eng->d_flow_cond_mel, cond_mel, 80ULL * (size_t)T2 * sizeof(float), cudaMemcpyDefault, eng->ctx.stream);
    cudaMemcpyAsync(eng->d_flow_spk_raw, flow_embedding, (size_t)eng->cfg.flow_spk_dim * sizeof(float), cudaMemcpyHostToDevice, eng->ctx.stream);
    cudaMemcpyAsync(eng->d_flow_seed, &seed, sizeof(uint64_t), cudaMemcpyHostToDevice, eng->ctx.stream);
    const bool given = prior != nullptr;
    if (given) cudaMemcpyAsync(eng->d_est_x_ct, prior, 80ULL * (size_t)T2 * sizeof(float), cudaMemcpyDefault, eng->ctx.stream);

    const void* times = nullptr;
    if (!eng->cfg.estimator_fp32 && !flow_times(*eng, grid, B_est, times)) {
        if (g_last_err.empty()) g_last_err = eng->ctx.last_error;
        return -1;
    }

    uint64_t grid_h = tfcuda::fnv1a64(grid.data(), grid.size() * sizeof(float));
    uint64_t gkey_data[6] = {
        given ? 4ULL : 2ULL, (uint64_t)T_tok, (uint64_t)B_est, grid_h,
        (uint64_t)eng->cap_flow_tok,
        (uint64_t)(guidance_cfg ? (int)std::lround(guidance_rate * 10000.0f) : 0)
    };
    uint64_t gkey = tfcuda::fnv1a64(gkey_data, sizeof(gkey_data));

    if (eng->enable_graphs && tfcuda::graph_has(eng->ctx, gkey)) {
        if (!tfcuda::graph_launch(eng->ctx, gkey)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
    } else if (eng->enable_graphs && eng->warmed_graphs.count(gkey) > 0) {
        cudaStreamSynchronize(eng->ctx.stream);
        tfcuda::GraphCaptureGuard cg(eng->ctx);
        if (cg.begin()) {
            if (!run_flow_body(*eng, T_tok, B_est, grid, guidance_rate, false, given, times) || !cg.end(gkey)) {
                g_last_err = eng->ctx.last_error; return -1;
            }
            if (!tfcuda::graph_launch(eng->ctx, gkey)) {
                g_last_err = eng->ctx.last_error; return -1;
            }
        } else {
            if (!run_flow_body(*eng, T_tok, B_est, grid, guidance_rate, false, given, times)) {
                g_last_err = eng->ctx.last_error; return -1;
            }
        }
    } else {
        if (!run_flow_body(*eng, T_tok, B_est, grid, guidance_rate, false, given, times)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
        if (eng->enable_graphs) {
            eng->warmed_graphs.insert(gkey);
            tfcuda::flush_autotune_cache(eng->ctx);
        }
    }

    // Slice [80, prompt_frames : prompt_frames + n_out] -> d_flow_mel_out -> H
    {
        void* a[] = { &eng->d_est_x_ct, &eng->d_flow_mel_out, &T2, &prompt_frames, &n_out };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_flow_slice_mel,
                div_up(n_out, 32), div_up(80, 8), 1, 32, 8, 1, 0, a)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
    }
    cudaError_t ce = cudaMemcpyAsync(out_mel, eng->d_flow_mel_out, 80ULL * (size_t)n_out * sizeof(float), cudaMemcpyDefault, eng->ctx.stream);
    if (ce != cudaSuccess) {
        g_last_err = std::string("tf_lk_flow_infer D2H failed: ") + cudaGetErrorString(ce);
        return -1;
    }
    ce = cudaStreamSynchronize(eng->ctx.stream);
    if (ce != cudaSuccess) {
        g_last_err = std::string("tf_lk_flow_infer sync failed: ") + cudaGetErrorString(ce);
        return -1;
    }
    if (out_ms) *out_ms = now_ms() - t_start;
    return n_out;
}

// Stage 2 Debug: dump prior [80, 2*T_tok] and Conformer encoder output mu [2*T_tok, 80] for stage-by-stage parity!
int tf_lk_flow_debug(
    void* handle,
    const int* row_tokens, int T_tok,
    const float* cond_mel,
    const float* flow_embedding,
    uint64_t seed,
    float* out_prior_ct, // [80, 2 * T_tok] (optional)
    float* out_mu_tc)    // [2 * T_tok, 80] (optional)
{
    if (!handle || !row_tokens || T_tok <= 0 || !cond_mel || !flow_embedding) {
        g_last_err = "tf_lk_flow_debug: invalid args"; return -1;
    }
    auto* eng = static_cast<LoudkitCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_err, -1);
    if (!ensure_flow_buffers(*eng, T_tok, 1)) return -1;
    int T2 = 2 * T_tok;

    cudaMemcpyAsync(eng->d_flow_toks, row_tokens, (size_t)T_tok * sizeof(int), cudaMemcpyHostToDevice, eng->ctx.stream);
    cudaMemcpyAsync(eng->d_flow_cond_mel, cond_mel, 80ULL * (size_t)T2 * sizeof(float), cudaMemcpyHostToDevice, eng->ctx.stream);
    cudaMemcpyAsync(eng->d_flow_spk_raw, flow_embedding, (size_t)eng->cfg.flow_spk_dim * sizeof(float), cudaMemcpyHostToDevice, eng->ctx.stream);
    cudaMemcpyAsync(eng->d_flow_seed, &seed, sizeof(uint64_t), cudaMemcpyHostToDevice, eng->ctx.stream);

    std::vector<float> dummy_grid = { 0.0f, 1.0f };
    if (!run_flow_body(*eng, T_tok, 1, dummy_grid, 0.0f, true)) {
        g_last_err = eng->ctx.last_error; return -1;
    }
    bool queued_d2h = false;
    if (out_prior_ct) {
        cudaError_t ce = cudaMemcpyAsync(out_prior_ct, eng->d_est_x_ct, 80ULL * (size_t)T2 * sizeof(float), cudaMemcpyDeviceToHost, eng->ctx.stream);
        if (ce != cudaSuccess) {
            g_last_err = std::string("tf_lk_flow_debug D2H prior failed: ") + cudaGetErrorString(ce);
            return -1;
        }
        queued_d2h = true;
    }
    if (out_mu_tc) {
        cudaError_t ce = cudaMemcpyAsync(out_mu_tc, eng->d_fenc_mu, (size_t)T2 * 80ULL * sizeof(float), cudaMemcpyDeviceToHost, eng->ctx.stream);
        if (ce != cudaSuccess) {
            if (queued_d2h) (void)cudaStreamSynchronize(eng->ctx.stream);
            g_last_err = std::string("tf_lk_flow_debug D2H mu failed: ") + cudaGetErrorString(ce);
            return -1;
        }
    }
    {
        cudaError_t ce = cudaStreamSynchronize(eng->ctx.stream);
        if (ce != cudaSuccess) {
            g_last_err = std::string("tf_lk_flow_debug sync failed: ") + cudaGetErrorString(ce);
            return -1;
        }
    }
    return 0;
}

// Stage 3: HiFT Vocoder Synthesis (100% STRICT FP32 + CUDA Graph!)
int tf_lk_voc_synthesize(
    void* handle,
    const float* mel_ct, // [80, n_frames] FP32
    int n_frames,
    int T_pad,           // padded frames >= n_frames (e.g. 510 static or bucketed ragged)
    uint64_t seed,
    float* out_wav,      // [n_frames * 480] FP32
    double* out_ms,
    const float* phases, // optional [9]: phase of each harmonic, the first is not read
    const float* noise,  // optional [9, n_frames * 480] normal numbers, together with phases and without padding
    float* out_source)   // optional [n_frames * 480]; mel_ct, noise and the outputs may lie in host or device memory
{
    if (!handle || !mel_ct || n_frames < 0 || !out_wav) {
        g_last_err = "tf_lk_voc_synthesize: invalid args"; return -1;
    }
    auto* eng = static_cast<LoudkitCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_err, -1);

    if (n_frames == 0) {
        if (out_ms) *out_ms = 0.0;
        return 0;
    }
    int eff_pad = std::max(T_pad, n_frames);
    int keep_frames = std::min(n_frames, eff_pad);
    const bool given = noise != nullptr;
    if (given && (!phases || eff_pad != n_frames)) {
        g_last_err = "tf_lk_voc_synthesize: noise needs phases and no padding"; return -1;
    }
    if (!ensure_voc_buffers(*eng, eff_pad)) return -1;
    if (given && eng->cap_voc_noise < eng->cap_voc_frames) {
        tfcuda::graph_clear(eng->ctx);
        eng->warmed_graphs.clear();
        eng->cap_voc_noise = 0;
        if (!alloc_dev(eng->d_voc_noise, (16ULL + 9ULL * 480ULL * (size_t)eng->cap_voc_frames) * sizeof(float), g_last_err)) return -1;
        eng->cap_voc_noise = eng->cap_voc_frames;
    }

    double t_start = now_ms();

    // Upload mel [80, keep_frames] and seed; transpose & zero-pad to [eff_pad, 80] BEFORE captured graph!
    cudaMemcpyAsync(eng->d_voc_mel_in, mel_ct, 80ULL * (size_t)keep_frames * sizeof(float), cudaMemcpyDefault, eng->ctx.stream);
    if (given) {
        cudaMemcpyAsync(eng->d_voc_noise, phases, 9ULL * sizeof(float), cudaMemcpyDefault, eng->ctx.stream);
        cudaMemcpyAsync(static_cast<float*>(eng->d_voc_noise) + 16, noise, 9ULL * 480ULL * (size_t)n_frames * sizeof(float), cudaMemcpyDefault, eng->ctx.stream);
    }
    cudaMemcpyAsync(eng->d_voc_seed, &seed, sizeof(uint64_t), cudaMemcpyHostToDevice, eng->ctx.stream);
    {
        void* a[] = { &eng->d_voc_mel_in, &eng->d_voc_mel_tc, &keep_frames, &eff_pad };
        if (!tfcuda::launch_kernel(eng->ctx, eng->fn_voc_pad_mel,
                div_up(80, 16), div_up(eff_pad, 16), 1, 16, 16, 1, 0, a)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
    }

    uint64_t gkey_data[3] = { given ? 5ULL : 3ULL, (uint64_t)eff_pad, (uint64_t)eng->cap_voc_frames };
    uint64_t gkey = tfcuda::fnv1a64(gkey_data, sizeof(gkey_data));

    if (eng->enable_graphs && tfcuda::graph_has(eng->ctx, gkey)) {
        if (!tfcuda::graph_launch(eng->ctx, gkey)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
    } else if (eng->enable_graphs && eng->warmed_graphs.count(gkey) > 0) {
        cudaStreamSynchronize(eng->ctx.stream);
        tfcuda::GraphCaptureGuard cg(eng->ctx);
        if (cg.begin()) {
            if (!run_vocoder_body(*eng, eff_pad, given) || !cg.end(gkey)) {
                g_last_err = eng->ctx.last_error; return -1;
            }
            if (!tfcuda::graph_launch(eng->ctx, gkey)) {
                g_last_err = eng->ctx.last_error; return -1;
            }
        } else {
            if (!run_vocoder_body(*eng, eff_pad, given)) {
                g_last_err = eng->ctx.last_error; return -1;
            }
        }
    } else {
        if (!run_vocoder_body(*eng, eff_pad, given)) {
            g_last_err = eng->ctx.last_error; return -1;
        }
        if (eng->enable_graphs) {
            eng->warmed_graphs.insert(gkey);
            tfcuda::flush_autotune_cache(eng->ctx);
        }
    }

    int out_samples = keep_frames * 480;
    cudaError_t ce = cudaMemcpyAsync(out_wav, eng->d_voc_audio, (size_t)out_samples * sizeof(float), cudaMemcpyDefault, eng->ctx.stream);
    if (ce == cudaSuccess && out_source) {
        ce = cudaMemcpyAsync(out_source, eng->d_voc_source, (size_t)out_samples * sizeof(float), cudaMemcpyDefault, eng->ctx.stream);
    }
    if (ce != cudaSuccess) {
        g_last_err = std::string("tf_lk_voc_synthesize D2H failed: ") + cudaGetErrorString(ce);
        return -1;
    }
    ce = cudaStreamSynchronize(eng->ctx.stream);
    if (ce != cudaSuccess) {
        g_last_err = std::string("tf_lk_voc_synthesize sync failed: ") + cudaGetErrorString(ce);
        return -1;
    }
    if (out_ms) *out_ms = now_ms() - t_start;
    return out_samples;
}

} // extern "C"
