// SPDX-License-Identifier: MIT
// tinyfused bare-CUDA phonon_tts engine (gradium/phonon-31m-en, 24 kHz streaming TTS).
// Zero PyTorch / ONNX / TensorRT dependencies: CUDA runtime + NVRTC + cuBLASLt only.
//
// Prefill: FP32 cuBLASLt GEMMs (autotuned, FP32 weight copies; FP16 activations drift the
// autoregressive flow LM), prompt rows padded to a multiple of 16 to bound the tuned shapes.
// Per audio frame (12.5 Hz, 1920 samples) one CUDA Graph replays:
//   flow LM step (6 layers of fused-LN GEMVs, RoPE + KV write in the QKV epilogue) -> EOS logit
//   1-step LSD flow head (adaLN + SiLU fused into the block GEMVs, gated residual epilogue)
//   Mimi decoder chunk (latent proj + depthwise upsample, 2-layer windowed transformer, SEANet)
// Step-varying positions live in a device PhState, so one graph per (advance, audio) replays every
// step of every utterance. Caller buffers are copied outside the graph through pinned staging.

#include "tf_cuda_core.h"
#include "engines/tf_phonon_frames.h"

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

extern "C" {
struct PhononInfo {
    int32_t d_model;
    int32_t num_layers;
    int32_t vocab_size;
    int32_t latent_dim;
    int32_t voice_dim;
    int32_t default_voice_frames;
    int32_t frame_size;
    int32_t sample_rate;
    int32_t max_ctx;
    int32_t max_chunk_frames;
    int32_t precision;        // 0 fp16, 1 bf12, 2 q8
    int32_t bf12_matrices;    // decode matrices served from BF12 planes
    int32_t audio_bos_token_id;
    int32_t graphs;           // 1 = frame steps replay CUDA Graphs
    int32_t frame_kernels;    // kernel launches in one full frame (LM step + flow + Mimi)
    int32_t max_local_bytes;  // largest per-thread local memory over all engine kernels
    int32_t graph_launches;   // frame steps served by CUDA Graph launches since create
    int32_t pad0;
    float eos_threshold;
    float temperature;
};
}

namespace {

static thread_local std::string g_last_error;

constexpr int PREC_F16 = 0;
constexpr int PREC_BF12 = 1;
constexpr int PREC_Q8 = 2;
constexpr int ACT_NONE = 0;
constexpr int ACT_GELU = 1;
constexpr int ACT_SILU = 2;
constexpr int kMaxChunk = 16;   // Mimi frames per decode launch sequence
// ph_gemm split-K chunk (multiple of the 32-wide k-tile). A function of K only, so a Mimi chunk of F frames
// sums every output element in the same order for any F (chunked and per-frame decode agree bitwise).
constexpr int kGemmKChunk = 128;
constexpr int kMimiRing = 512;  // Mimi KV ring slots (>= window - 1 + kMaxChunk * stride)
constexpr int kHeadDim = 64;
constexpr int kMaxK = 2048;     // GEMV shared-memory input staging (PH_MAX_K)
constexpr int kPrefillPad = 16; // prompt rows are padded to this multiple (bounded cuBLASLt shapes)

// Kernel parameter blocks: byte-identical to tf_phonon_tts_cuda.cuh
struct PhState { int lm_pos, mimi_pos, pad0, pad1; };
struct PhEpi { const float* bias; const float* res; const float* scale; int ldr; int act; };
struct PhGemmP { int M, N, K, lda, ldy, act_in, kchunk, splits; };
struct PhGemvP { int N, K, has_ln, ln_affine; float eps; int mode, D, cap; };
struct PhLnIn { const float* w; const float* b; const float* shift; const float* scale; };
struct PhKv { float* kc; float* vc; const float* invf; const PhState* state; };
struct PhBf12 { const void* lo4; const void* esc_ptr; const void* esc_col; const void* esc_val; int n_esc; int pad0; };
struct PhLnP { int M, D; float eps; int pad0; };
struct PhRopeP { int M, D, cap, which; };
struct PhAttnP { int D, H, cap, window, ldq, which; float scale; int pad0; };
struct PhCarry { uint32_t src, dst, n, pad0; };

struct Cfg {
    int D = 0, H = 0, L = 0, F = 0, V = 0, voice_dim = 0, latent = 0;
    float theta = 10000.0f, eps = 1e-5f;
    int fdepth = 0, fdim = 0;
    float feps = 1e-6f;
    int mD = 0, mH = 0, mL = 0, mF = 0, mwin = 0;
    float mtheta = 10000.0f;
    std::vector<int> ratios;
    int nfilt = 0, mkernel = 0, mlast = 0, mres = 0, compress = 0, stride = 0, frame = 0, sr = 0;
    int voice_frames = 0, bos_id = 4;
    float eos_thr = 4.0f, temperature = 0.3f;
};

// One weight matrix [N, K]: byte offsets of its stored variants in the .tfw, optional FP32 copy
struct Mat {
    uint64_t f16 = 0, q8 = 0, s8 = 0;
    int N = 0, K = 0;
    int pool = -1;          // index into the BF12 pool
    float* f32 = nullptr;   // FP32 copy for the cuBLASLt prefill (flow LM only)
};

struct TfLayer {
    uint64_t ln1_w = 0, ln1_b = 0, ln2_w = 0, ln2_b = 0, ls1 = 0, ls2 = 0;
    Mat qkv, out, fc1, fc2;
    float* kc = nullptr;
    float* vc = nullptr;
};

struct FlowBlock {
    uint64_t ln_w = 0, ln_b = 0, fc1_b = 0, fc2_b = 0;
    Mat fc1, fc2;
};

struct Stage {
    int r = 0, cin = 0, cout = 0;
    Mat up, res1, res2;
    uint64_t up_b = 0, res1_b = 0, res2_b = 0;
    size_t in_off = 0, x_off = 0, t_off = 0;  // float offsets in the Mimi arena
};

struct Scratch {
    float* a = nullptr;
    float* qkv = nullptr;
    float* o = nullptr;
    float* ff = nullptr;
    int rows = 0;
};

struct Engine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights w;
    Cfg cfg;
    std::unordered_map<std::string, uint64_t> offsets;
    std::string missing_key, bounds_err;
    int precision = PREC_F16;
    int max_ctx = 0;
    bool use_graphs = true;
    int graph_launches = 0;
    bool failed = false;  // a launch failed while recording; g_last_error holds the reason
    bool dry = false;     // count launches without issuing them
    int launches = 0;     // kernel launches issued by the current recording

    CUmodule mod = nullptr;
    CUfunction fn_gemm = nullptr, fn_gemv_f16 = nullptr, fn_gemv_q8 = nullptr, fn_gemv_bf12 = nullptr;
    CUfunction fn_pack = nullptr, fn_ln = nullptr, fn_out_eos = nullptr, fn_rope = nullptr, fn_attn = nullptr;
    CUfunction fn_embed = nullptr, fn_gelu = nullptr, fn_f2f = nullptr, fn_denorm = nullptr, fn_mimi_in = nullptr;
    CUfunction fn_carry = nullptr, fn_conv_out = nullptr, fn_gemm_reduce = nullptr;
    int max_local_bytes = 0;
    unsigned attn_threads = 0;  // ph_attn block size = its __launch_bounds__ (read back at create)

    tfcuda::Bf12Pool pool;
    int bf12_mats = 0;

    // weights (byte offsets)
    uint64_t text_emb = 0, cond = 0, bos = 0, out_norm_w = 0, out_norm_b = 0;
    uint64_t eos_w = 0, eos_b = 0, emb_mean = 0, emb_std = 0, voice_default = 0;
    Mat voice_proj, latent_proj;
    std::vector<TfLayer> lm;
    Mat f_in, f_cond, f_ada, f_final;
    uint64_t f_in_b = 0, f_cond_b = 0, f_ada_b = 0, f_final_b = 0;
    std::vector<FlowBlock> fblocks;
    uint64_t m_in_proj = 0, m_up = 0, m_conv0_b = 0, m_out = 0;
    Mat m_conv0;
    float m_out_bias = 0.0f;
    std::vector<TfLayer> mimi;
    std::vector<Stage> stages;
    float* f32_slab = nullptr;

    // device activations
    PhState* d_state = nullptr;
    float* d_invf = nullptr;
    float* d_minvf = nullptr;
    float* d_io = nullptr;  // [z | lat | eos | h | audio(kMaxChunk frames)]
    size_t io_z = 0, io_lat = 0, io_eos = 0, io_h = 0, io_audio = 0, io_total = 0;
    float* h_io = nullptr;     // pinned mirror of d_io
    float* h_force = nullptr;  // pinned staging for force_latent
    float* h_frames = nullptr;  // pinned [z | lat | eos] of d_io for every running frame, io_h floats each
    cudaEvent_t frame_done[phonon::max_running] = {};
    float *d_x = nullptr, *d_q = nullptr, *d_o = nullptr, *d_ff = nullptr;
    float *d_fx = nullptr, *d_ft = nullptr, *d_fc = nullptr, *d_mod = nullptr;
    Scratch pre, msc;
    float* d_pre_x = nullptr;
    int32_t* d_ids = nullptr;
    float* d_voice = nullptr;
    int pre_rows = 0, voice_rows = 0;
    float* d_arena = nullptr;
    float* d_part = nullptr;  // split-K partial sums, sized by a create-time dry run over every chunk size
    size_t part_cap = 0;      // floats allocated in d_part
    size_t part_need = 0;     // largest split-K workspace any recorded launch asked for
    PhCarry* d_carry = nullptr;
    std::vector<PhCarry> h_carry;
    size_t a_den_hist = 0, a_den = 0, a_c0 = 0, a_fin = 0;
    std::vector<std::pair<size_t, size_t>> hist_regions;  // (float offset, count) zeroed on reset

    // generation state (host mirror of PhState)
    int pos = 0;
    int step_idx = 0;
    bool prefilled = false;
    std::unordered_set<uint64_t> warmed_keys;

    const float* wf(uint64_t off) const { return static_cast<const float*>(w.at(off)); }

    uint64_t req(const std::string& k, size_t nbytes) {
        uint64_t off = tfcuda::tfw_require(offsets, k, missing_key);
        if (!missing_key.empty()) return 0;
        if (!w.range_ok(off, nbytes)) {
            if (bounds_err.empty()) bounds_err = "Tensor '" + k + "' exceeds the .tfw file size";
            return 0;
        }
        return off;
    }

    Mat req_mat(const std::string& k, int N, int K, bool quant) {
        Mat m;
        m.N = N;
        m.K = K;
        size_t nk = (size_t)N * (size_t)K;
        m.f16 = req(quant ? k + ".f16" : k, nk * 2);
        if (quant) {
            m.q8 = req(k + ".q8", nk);
            m.s8 = req(k + ".s8", nk / 32 * 2);
        }
        return m;
    }

    ~Engine() {
        tfcuda::graph_clear(ctx);
        auto cf = [](auto*& p) {
            if (p) cudaFree((void*)p);
            p = nullptr;
        };
        for (TfLayer& L : lm) {
            cf(L.kc);
            cf(L.vc);
        }
        for (TfLayer& L : mimi) {
            cf(L.kc);
            cf(L.vc);
        }
        for (Scratch* s : {&pre, &msc}) {
            cf(s->a);
            cf(s->qkv);
            cf(s->o);
            cf(s->ff);
        }
        cf(f32_slab);
        cf(d_state);
        cf(d_invf);
        cf(d_minvf);
        cf(d_io);
        cf(d_x);
        cf(d_q);
        cf(d_o);
        cf(d_ff);
        cf(d_fx);
        cf(d_ft);
        cf(d_fc);
        cf(d_mod);
        cf(d_pre_x);
        cf(d_ids);
        cf(d_voice);
        cf(d_arena);
        cf(d_part);
        cf(d_carry);
        if (h_io) cudaFreeHost(h_io);
        if (h_force) cudaFreeHost(h_force);
        if (h_frames) cudaFreeHost(h_frames);
        for (cudaEvent_t e : frame_done)
            if (e) cudaEventDestroy(e);
        pool.destroy();
        tfcuda::free_tfw_raw(w);
        tfcuda::destroy_context(ctx);
    }

    // ---------------------------------------------------------------------
    // Launch helpers
    // ---------------------------------------------------------------------
    void launch(CUfunction fn, unsigned gx, unsigned gy, unsigned bx, void** args, unsigned gz = 1) {
        if (failed) return;
        ++launches;
        if (dry) return;
        if (!tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, 1, 1, 0, args)) {
            g_last_error = ctx.last_error;
            failed = true;
        }
    }

    const tfcuda::Bf12Mat* bf12_of(const Mat& W) const {
        if (precision != PREC_BF12 || W.pool < 0 || W.pool >= (int)pool.mats.size()) return nullptr;
        const tfcuda::Bf12Mat& m = pool.mats[(size_t)W.pool];
        return m.valid ? &m : nullptr;
    }

    // y[N] = epi(W x') with x' = x or the fused (adaLN-modulated) LayerNorm of x; mode 1 = QKV + RoPE + KV
    void gemv(const float* X, const Mat& W, const PhLnIn& ln, bool has_ln, bool affine, float eps, PhEpi e,
              float* Y, int mode = 0, const TfLayer* kv_layer = nullptr) {
        PhGemvP p{W.N, W.K, has_ln ? 1 : 0, affine ? 1 : 0, eps, mode, cfg.D, max_ctx};
        PhKv kv{kv_layer ? kv_layer->kc : nullptr, kv_layer ? kv_layer->vc : nullptr, d_invf, d_state};
        const float* x = X;
        float* y = Y;
        unsigned gx = (unsigned)((W.N + 7) / 8);
        if (const tfcuda::Bf12Mat* bm = bf12_of(W)) {
            const void* hi = pool.d_hi8 + bm->hi8_off;
            PhBf12 b{pool.d_lo4 + bm->lo4_off, pool.d_esc_ptr ? pool.d_esc_ptr + bm->esc_ptr_off : nullptr,
                     pool.d_esc_col ? pool.d_esc_col + bm->esc_col_off : nullptr,
                     pool.d_esc_val ? pool.d_esc_val + bm->esc_val_off : nullptr, bm->n_esc, 0};
            void* args[] = {&x, &hi, &b, &p, const_cast<PhLnIn*>(&ln), &e, &y, &kv};
            launch(fn_gemv_bf12, gx, 1, 128, args);
        } else if (precision == PREC_Q8 && W.q8 != 0) {
            const void* q = w.at(W.q8);
            const void* s = w.at(W.s8);
            void* args[] = {&x, &q, &s, &p, const_cast<PhLnIn*>(&ln), &e, &y, &kv};
            launch(fn_gemv_q8, gx, 1, 128, args);
        } else {
            const void* f = w.at(W.f16);
            void* args[] = {&x, &f, &p, const_cast<PhLnIn*>(&ln), &e, &y, &kv};
            launch(fn_gemv_f16, gx, 1, 128, args);
        }
    }

    void gemv_plain(const float* X, const Mat& W, PhEpi e, float* Y) {
        gemv(X, W, PhLnIn{nullptr, nullptr, nullptr, nullptr}, false, false, 0.0f, e, Y);
    }

    // Y[M, N] (row stride ldy) = epi(act_in(A)[M, K] (row stride lda, rows may overlap) x W^T), FP32 SIMT
    void gemm(const float* A, int lda, int M, const Mat& W, int act_in, PhEpi e, float* Y, int ldy) {
        const int splits = (W.K + kGemmKChunk - 1) / kGemmKChunk;
        PhGemmP p{M, W.N, W.K, lda, ldy, act_in, kGemmKChunk, splits};
        const void* wp = w.at(W.f16);
        float* part = d_part;
        if (splits > 1) {
            const size_t need = (size_t)splits * (size_t)M * (size_t)W.N;
            part_need = std::max(part_need, need);
            if (!dry && need > part_cap) {
                g_last_error = "split-K workspace too small: " + std::to_string(need) + " > " +
                               std::to_string(part_cap) + " floats";
                failed = true;
                return;
            }
        }
        void* args[] = {&A, &wp, &e, &Y, &part, &p};
        launch(fn_gemm, (unsigned)((W.N + 31) / 32), (unsigned)((M + 31) / 32), 128, args, (unsigned)splits);
        if (splits > 1) {
            const void* cpart = part;
            void* rargs[] = {&cpart, &e, &Y, &p};
            launch(fn_gemm_reduce, (unsigned)(((size_t)M * W.N + 255) / 256), 1, 256, rargs);
        }
    }

    void layernorm(const float* X, int M, int D, float eps, const float* lw, const float* lb, float* Y) {
        PhLnP p{M, D, eps, 0};
        void* args[] = {&X, &lw, &lb, &Y, &p};
        launch(fn_ln, (unsigned)M, 1, 128, args);
    }

    void rope_kv(float* QKV, const TfLayer& L, int M, int D, int cap, int which) {
        PhRopeP p{M, D, cap, which};
        const float* invf = which ? d_minvf : d_invf;
        const PhState* st = d_state;
        void* args[] = {&QKV, const_cast<float**>(&L.kc), const_cast<float**>(&L.vc), &invf, &st, &p};
        launch(fn_rope, (unsigned)((D / 2 + 63) / 64), (unsigned)M, 64, args);
    }

    void attn(const float* Q, int ldq, const TfLayer& L, float* O, int M, int D, int H, int cap, int window,
              int which) {
        PhAttnP p{D, H, cap, window, ldq, which, 1.0f / std::sqrt((float)kHeadDim), 0};
        const PhState* st = d_state;
        void* args[] = {&Q, const_cast<float**>(&L.kc), const_cast<float**>(&L.vc), &O, &st, &p};
        launch(fn_attn, (unsigned)(M * H), 1, attn_threads, args);
    }

    void out_norm_eos(const float* X, int advance) {
        const float* nw = wf(out_norm_w);
        const float* nb = wf(out_norm_b);
        const float* ew = wf(eos_w);
        const float* eb = wf(eos_b);
        float* h = d_io + io_h;
        float* eos = d_io + io_eos;
        PhState* st = d_state;
        int D = cfg.D;
        float eps = cfg.eps;
        void* args[] = {&X, &nw, &nb, &ew, &eb, &h, &eos, &st, &D, &eps, &advance};
        launch(fn_out_eos, 1, 1, 128, args);
    }

    // ---------------------------------------------------------------------
    // Decode frame: everything below is recorded identically for eager runs, capture and replay
    // ---------------------------------------------------------------------
    // One flow-LM decode step on the previous latent: h, EOS; advances PhState.lm_pos
    void lm_step() {
        const Cfg& c = cfg;
        PhEpi ep{wf(cond), nullptr, nullptr, 0, ACT_NONE};
        gemv_plain(d_io + io_lat, latent_proj, ep, d_x);
        for (const TfLayer& L : lm) {
            PhLnIn ln1{wf(L.ln1_w), wf(L.ln1_b), nullptr, nullptr};
            gemv(d_x, L.qkv, ln1, true, true, c.eps, PhEpi{}, d_q, 1, &L);
            attn(d_q, c.D, L, d_o, 1, c.D, c.H, max_ctx, 0, 0);
            gemv_plain(d_o, L.out, PhEpi{nullptr, d_x, nullptr, c.D, ACT_NONE}, d_x);
            PhLnIn ln2{wf(L.ln2_w), wf(L.ln2_b), nullptr, nullptr};
            gemv(d_x, L.fc1, ln2, true, true, c.eps, PhEpi{nullptr, nullptr, nullptr, 0, ACT_GELU}, d_ff);
            gemv_plain(d_ff, L.fc2, PhEpi{nullptr, d_x, nullptr, c.D, ACT_NONE}, d_x);
        }
        out_norm_eos(d_x, 1);
    }

    // 1-step LSD flow head: lat = z + v(z | h)
    void flow_step() {
        const Cfg& c = cfg;
        const int FD = c.fdim;
        gemv_plain(d_io + io_z, f_in, PhEpi{wf(f_in_b), nullptr, nullptr, 0, ACT_NONE}, d_fx);
        gemv_plain(d_io + io_h, f_cond, PhEpi{wf(f_cond_b), nullptr, nullptr, 0, ACT_SILU}, d_fc);
        gemv_plain(d_fc, f_ada, PhEpi{wf(f_ada_b), nullptr, nullptr, 0, ACT_NONE}, d_mod);
        for (int b = 0; b < c.fdepth; ++b) {
            const FlowBlock& B = fblocks[(size_t)b];
            const float* m0 = d_mod + (size_t)b * 3 * FD;
            PhLnIn ln{wf(B.ln_w), wf(B.ln_b), m0, m0 + FD};
            gemv(d_fx, B.fc1, ln, true, true, c.feps, PhEpi{wf(B.fc1_b), nullptr, nullptr, 0, ACT_SILU}, d_ft);
            gemv_plain(d_ft, B.fc2, PhEpi{wf(B.fc2_b), d_fx, m0 + 2 * FD, FD, ACT_NONE}, d_fx);
        }
        const float* mf = d_mod + (size_t)c.fdepth * 3 * FD;
        PhLnIn fin{nullptr, nullptr, mf, mf + FD};
        gemv(d_fx, f_final, fin, true, false, c.feps, PhEpi{wf(f_final_b), d_io + io_z, nullptr, c.latent, ACT_NONE},
             d_io + io_lat);
    }

    // arena[den + i] = src[i] * std + mean over n_frames latent rows
    void denorm(const float* src, int n_frames) {
        int n = n_frames * cfg.latent;
        const float* sd = wf(emb_std);
        const float* mean = wf(emb_mean);
        float* y = d_arena + a_den;
        int L = cfg.latent;
        void* args[] = {&src, &sd, &mean, &y, &n, &L};
        launch(fn_denorm, (unsigned)((n + 127) / 128), 1, 128, args);
    }

    void tf_layer_rows(const TfLayer& L, float* X, int M, int D, int H, float eps, int cap, int window, int which,
                       const Scratch& s) {
        layernorm(X, M, D, eps, wf(L.ln1_w), wf(L.ln1_b), s.a);
        gemm(s.a, D, M, L.qkv, 0, PhEpi{}, s.qkv, 3 * D);
        rope_kv(s.qkv, L, M, D, cap, which);
        attn(s.qkv, 3 * D, L, s.o, M, D, H, cap, window, which);
        gemm(s.o, D, M, L.out, 0, PhEpi{nullptr, X, L.ls1 ? wf(L.ls1) : nullptr, D, ACT_NONE}, X, D);
        layernorm(X, M, D, eps, wf(L.ln2_w), wf(L.ln2_b), s.a);
        gemm(s.a, D, M, L.fc1, 0, PhEpi{nullptr, nullptr, nullptr, 0, ACT_GELU}, s.ff, L.fc1.N);
        gemm(s.ff, L.fc1.N, M, L.fc2, 0, PhEpi{nullptr, X, L.ls2 ? wf(L.ls2) : nullptr, D, ACT_NONE}, X, D);
    }

    // Mimi decoder on F denormalised latents in arena[den]; audio -> d_io[audio]; advances PhState.mimi_pos
    void mimi_chunk(int F) {
        const Cfg& c = cfg;
        const int D = c.mD, S = c.stride, hist0 = c.mkernel - 1;
        int T = F * S;
        {
            const float* den = d_arena + a_den;
            const float* hist = d_arena + a_den_hist;
            const float* wp = wf(m_in_proj);
            const float* up = wf(m_up);
            float* y = d_arena + a_c0 + (size_t)hist0 * D;
            int C = D, L = c.latent;
            void* args[] = {&den, &hist, &wp, &up, &y, &F, &C, &L, (void*)&S};
            launch(fn_mimi_in, (unsigned)((D + 127) / 128), (unsigned)T, 128, args);
        }
        float* X = d_arena + a_c0 + (size_t)hist0 * D;
        for (const TfLayer& L : mimi) tf_layer_rows(L, X, T, D, c.mH, c.eps, kMimiRing, c.mwin, 1, msc);

        gemm(d_arena + a_c0, D, T, m_conv0, 0, PhEpi{wf(m_conv0_b), nullptr, nullptr, 0, ACT_NONE},
             d_arena + stages[0].in_off + D, D);
        for (size_t s = 0; s < stages.size(); ++s) {
            const Stage& st = stages[s];
            gemm(d_arena + st.in_off, st.cin, T, st.up, 1, PhEpi{wf(st.up_b), nullptr, nullptr, 0, ACT_NONE},
                 d_arena + st.x_off + 2 * (size_t)st.cout, st.r * st.cout);
            T *= st.r;
            gemm(d_arena + st.x_off, st.cout, T, st.res1, 1, PhEpi{wf(st.res1_b), nullptr, nullptr, 0, ACT_NONE},
                 d_arena + st.t_off, st.cout / 2);
            float* next = (s + 1 < stages.size()) ? d_arena + stages[s + 1].in_off + st.cout
                                                  : d_arena + a_fin + 2 * (size_t)st.cout;
            gemm(d_arena + st.t_off, st.cout / 2, T, st.res2, 1,
                 PhEpi{wf(st.res2_b), d_arena + st.x_off + 2 * (size_t)st.cout, nullptr, st.cout, ACT_NONE}, next,
                 st.cout);
        }
        {
            const float* z = d_arena + a_fin;
            const float* wo = wf(m_out);
            float* out = d_io + io_audio;
            int Cin = c.nfilt, K = c.mlast * c.nfilt;
            float bias = m_out_bias;
            void* args[] = {&z, &wo, &out, &T, &Cin, &K, &bias};
            launch(fn_conv_out, (unsigned)((T + 7) / 8), 1, 256, args);  // 8 warps = 8 samples per block
        }
        {
            const PhCarry* descs = h_carry.data() + (size_t)(F - 1) * kMaxChunk;
            unsigned n_desc = 0, max_n = 0;
            while (n_desc < (unsigned)kMaxChunk && descs[n_desc].n != 0) {
                max_n = std::max(max_n, descs[n_desc].n);
                ++n_desc;
            }
            float* arena = d_arena;
            PhCarry* dd = d_carry + (size_t)(F - 1) * kMaxChunk;
            PhState* st = d_state;
            int adv = F * S;
            void* args[] = {&arena, &dd, &st, &adv};
            launch(fn_carry, std::min(64u, (max_n + 255) / 256), n_desc, 256, args);
        }
    }

    void record_frame(bool advance, bool audio) {
        if (advance) lm_step();
        flow_step();
        if (audio) {
            denorm(d_io + io_lat, 1);
            mimi_chunk(1);
        }
    }

    // Runs one frame eagerly, or through its CUDA Graph (warm -> capture + launch -> replay)
    bool run_frame(bool advance, bool audio) {
        failed = false;
        launches = 0;
        uint64_t key = 0x9e3779b9ULL * 131ULL + (advance ? 1ULL : 0ULL) + (audio ? 2ULL : 0ULL);
        if (!use_graphs) {
            record_frame(advance, audio);
            return !failed;
        }
        if (tfcuda::graph_has(ctx, key)) {
            if (!tfcuda::graph_launch(ctx, key)) {
                g_last_error = ctx.last_error;
                return false;
            }
            ++graph_launches;
            return true;
        }
        if (warmed_keys.count(key) == 0) {
            record_frame(advance, audio);
            if (failed) return false;
            warmed_keys.insert(key);
            return true;
        }
        tfcuda::GraphCaptureGuard cap(ctx);
        if (!cap.begin()) {
            g_last_error = ctx.last_error;
            return false;
        }
        record_frame(advance, audio);
        if (failed) return false;
        if (!cap.end(key)) {
            g_last_error = ctx.last_error;
            return false;
        }
        if (!tfcuda::graph_launch(ctx, key)) {
            g_last_error = ctx.last_error;
            return false;
        }
        ++graph_launches;
        return true;
    }

    bool sync(const char* what) {
        cudaError_t e = cudaStreamSynchronize(ctx.stream);
        if (e != cudaSuccess) {
            g_last_error = std::string(what) + ": " + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    bool mimi_reset() {
        for (const auto& r : hist_regions) {
            if (cudaMemsetAsync(d_arena + r.first, 0, r.second * 4, ctx.stream) != cudaSuccess) {
                g_last_error = "cudaMemsetAsync failed in mimi_reset";
                return false;
            }
        }
        if (cudaMemsetAsync(&d_state->mimi_pos, 0, sizeof(int), ctx.stream) != cudaSuccess) {
            g_last_error = "cudaMemsetAsync failed in mimi_reset";
            return false;
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// Manifest
// ---------------------------------------------------------------------------
static bool parse_manifest(const std::string& json_path, Cfg& cfg, std::unordered_map<std::string, uint64_t>& offsets,
                           std::string& err) {
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(json_path, root, err)) return false;
    const tfcuda::JsonVal& c = root.at("config");
    const tfcuda::JsonVal& t = root.at("offsets");
    if (c.type != tfcuda::JsonVal::J_OBJ || t.type != tfcuda::JsonVal::J_OBJ) {
        err = "Manifest missing config or offsets table";
        return false;
    }
    cfg.D = c.get_int("d_model");
    cfg.H = c.get_int("num_heads");
    cfg.L = c.get_int("num_layers");
    cfg.F = c.get_int("ffn_dim");
    cfg.V = c.get_int("vocab_size");
    cfg.voice_dim = c.get_int("voice_dim");
    cfg.latent = c.get_int("latent_dim");
    cfg.theta = c.get_float("rope_theta", 10000.0f);
    cfg.eps = c.get_float("ln_eps", 1e-5f);
    cfg.fdepth = c.get_int("flow_depth");
    cfg.fdim = c.get_int("flow_dim");
    cfg.feps = c.get_float("flow_ln_eps", 1e-6f);
    cfg.mD = c.get_int("mimi_dim");
    cfg.mH = c.get_int("mimi_heads");
    cfg.mL = c.get_int("mimi_layers");
    cfg.mF = c.get_int("mimi_ffn_dim");
    cfg.mwin = c.get_int("mimi_window");
    cfg.mtheta = c.get_float("mimi_rope_theta", 10000.0f);
    cfg.nfilt = c.get_int("mimi_n_filters");
    cfg.mkernel = c.get_int("mimi_kernel");
    cfg.mlast = c.get_int("mimi_last_kernel");
    cfg.mres = c.get_int("mimi_res_kernel");
    cfg.compress = c.get_int("mimi_compress");
    cfg.stride = c.get_int("latent_stride");
    cfg.frame = c.get_int("frame_size");
    cfg.sr = c.get_int("sample_rate");
    cfg.voice_frames = c.get_int("default_voice_frames");
    cfg.bos_id = c.get_int("audio_bos_token_id");
    cfg.eos_thr = c.get_float("eos_threshold", 4.0f);
    cfg.temperature = c.get_float("temperature", 0.3f);
    const tfcuda::JsonVal& ratios = c.at("mimi_ratios");
    if (ratios.type == tfcuda::JsonVal::J_ARR) {
        for (const auto& r : ratios.aval) cfg.ratios.push_back(r.as_int());
    }
    for (const auto& kv : t.oval) {
        const tfcuda::JsonVal& v = *kv.second;
        if (v.type == tfcuda::JsonVal::J_NUM && v.is_int && v.ival >= 0) offsets[kv.first] = v.as_u64();
    }
    return true;
}

static bool cfg_supported(const Cfg& c, std::string& err) {
    int up = c.stride;
    for (int r : c.ratios) up *= r;
    bool ok = c.D > 0 && c.D % 64 == 0 && c.D <= kMaxK && c.H * kHeadDim == c.D && c.L > 0 && c.F > 0 &&
              c.F % 32 == 0 && c.F <= kMaxK && c.V > 0 && c.voice_dim > 0 && c.voice_dim % 32 == 0 &&
              c.latent == 32 && c.fdepth > 0 && c.fdim > 0 && c.fdim % 32 == 0 && c.fdim <= kMaxK && c.mD > 0 &&
              c.mH * kHeadDim == c.mD && c.mL > 0 && c.mF > 0 && c.mwin > 0 &&
              c.mwin - 1 + kMaxChunk * c.stride <= kMimiRing && c.ratios.size() == 3 && c.nfilt > 0 &&
              c.mkernel > 1 && c.mlast > 1 && c.mres == 3 && c.compress == 2 && c.stride > 0 && up == c.frame &&
              c.mlast - 1 <= 2 && c.mkernel - 1 <= c.stride && (c.mD >> c.ratios.size()) == c.nfilt &&
              c.mD % (1 << (c.ratios.size() + 1)) == 0;
    if (!ok) err = "Unsupported phonon_tts config in manifest";
    return ok;
}

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------
template <class T>
static bool dalloc(T*& p, size_t count) {
    void* v = nullptr;
    if (cudaMalloc(&v, std::max<size_t>(count * sizeof(T), 16)) != cudaSuccess) return false;
    p = static_cast<T*>(v);
    return true;
}

static void load_weights(Engine& g) {
    const Cfg& c = g.cfg;
    const int D = c.D, FD = c.fdim;
    g.text_emb = g.req("lm.text_emb", (size_t)c.V * D * 2);
    g.voice_proj = g.req_mat("lm.voice_proj", D, c.voice_dim, false);
    g.latent_proj = g.req_mat("lm.latent_proj", D, c.latent, true);
    g.cond = g.req("lm.cond", (size_t)D * 4);
    g.bos = g.req("lm.bos_embed", (size_t)D * 4);
    g.out_norm_w = g.req("lm.out_norm_w", (size_t)D * 4);
    g.out_norm_b = g.req("lm.out_norm_b", (size_t)D * 4);
    g.eos_w = g.req("lm.eos_w", (size_t)D * 4);
    g.eos_b = g.req("lm.eos_b", 4);
    g.emb_mean = g.req("lm.emb_mean", (size_t)c.latent * 4);
    g.emb_std = g.req("lm.emb_std", (size_t)c.latent * 4);
    g.voice_default = g.req("voice.default", (size_t)c.voice_frames * c.voice_dim * 4);
    g.lm.resize((size_t)c.L);
    for (int i = 0; i < c.L; ++i) {
        TfLayer& L = g.lm[(size_t)i];
        std::string q = "lm.layer" + std::to_string(i) + ".";
        L.ln1_w = g.req(q + "ln1_w", (size_t)D * 4);
        L.ln1_b = g.req(q + "ln1_b", (size_t)D * 4);
        L.ln2_w = g.req(q + "ln2_w", (size_t)D * 4);
        L.ln2_b = g.req(q + "ln2_b", (size_t)D * 4);
        L.qkv = g.req_mat(q + "qkv", 3 * D, D, true);
        L.out = g.req_mat(q + "out", D, D, true);
        L.fc1 = g.req_mat(q + "fc1", c.F, D, true);
        L.fc2 = g.req_mat(q + "fc2", D, c.F, true);
    }
    g.f_in = g.req_mat("flow.in_proj", FD, c.latent, true);
    g.f_in_b = g.req("flow.in_proj_b", (size_t)FD * 4);
    g.f_cond = g.req_mat("flow.cond", FD, D, true);
    g.f_cond_b = g.req("flow.cond_b", (size_t)FD * 4);
    int n_ada = c.fdepth * 3 * FD + 2 * FD;
    g.f_ada = g.req_mat("flow.ada", n_ada, FD, true);
    g.f_ada_b = g.req("flow.ada_b", (size_t)n_ada * 4);
    g.f_final = g.req_mat("flow.final", c.latent, FD, true);
    g.f_final_b = g.req("flow.final_b", (size_t)c.latent * 4);
    g.fblocks.resize((size_t)c.fdepth);
    for (int b = 0; b < c.fdepth; ++b) {
        FlowBlock& B = g.fblocks[(size_t)b];
        std::string q = "flow.block" + std::to_string(b) + ".";
        B.ln_w = g.req(q + "ln_w", (size_t)FD * 4);
        B.ln_b = g.req(q + "ln_b", (size_t)FD * 4);
        B.fc1 = g.req_mat(q + "fc1", FD, FD, true);
        B.fc1_b = g.req(q + "fc1_b", (size_t)FD * 4);
        B.fc2 = g.req_mat(q + "fc2", FD, FD, true);
        B.fc2_b = g.req(q + "fc2_b", (size_t)FD * 4);
    }
    const int mD = c.mD;
    g.m_in_proj = g.req("mimi.in_proj", (size_t)mD * c.latent * 4);
    g.m_up = g.req("mimi.up", (size_t)mD * 2 * c.stride * 4);
    g.mimi.resize((size_t)c.mL);
    for (int i = 0; i < c.mL; ++i) {
        TfLayer& L = g.mimi[(size_t)i];
        std::string q = "mimi.layer" + std::to_string(i) + ".";
        L.ln1_w = g.req(q + "ln1_w", (size_t)mD * 4);
        L.ln1_b = g.req(q + "ln1_b", (size_t)mD * 4);
        L.ln2_w = g.req(q + "ln2_w", (size_t)mD * 4);
        L.ln2_b = g.req(q + "ln2_b", (size_t)mD * 4);
        L.ls1 = g.req(q + "ls1", (size_t)mD * 4);
        L.ls2 = g.req(q + "ls2", (size_t)mD * 4);
        L.qkv = g.req_mat(q + "qkv", 3 * mD, mD, false);
        L.out = g.req_mat(q + "out", mD, mD, false);
        L.fc1 = g.req_mat(q + "fc1", c.mF, mD, false);
        L.fc2 = g.req_mat(q + "fc2", mD, c.mF, false);
    }
    g.m_conv0 = g.req_mat("mimi.conv0", mD, c.mkernel * mD, false);
    g.m_conv0_b = g.req("mimi.conv0_b", (size_t)mD * 4);
    int cin = mD;
    g.stages.resize(c.ratios.size());
    for (size_t s = 0; s < c.ratios.size(); ++s) {
        Stage& st = g.stages[s];
        st.r = c.ratios[s];
        st.cin = cin;
        st.cout = cin / 2;
        std::string q = "mimi.stage" + std::to_string(s) + ".";
        st.up = g.req_mat(q + "up", st.r * st.cout, 2 * st.cin, false);
        st.up_b = g.req(q + "up_b", (size_t)st.r * st.cout * 4);
        st.res1 = g.req_mat(q + "res1", st.cout / 2, c.mres * st.cout, false);
        st.res1_b = g.req(q + "res1_b", (size_t)st.cout / 2 * 4);
        st.res2 = g.req_mat(q + "res2", st.cout, st.cout / 2, false);
        st.res2_b = g.req(q + "res2_b", (size_t)st.cout * 4);
        cin = st.cout;
    }
    g.m_out = g.req("mimi.out", (size_t)c.mlast * c.nfilt * 4);
    uint64_t out_b = g.req("mimi.out_b", 4);
    if (g.missing_key.empty() && g.bounds_err.empty()) {
        cudaMemcpy(&g.m_out_bias, g.w.at(out_b), 4, cudaMemcpyDeviceToHost);
    }
}

// FP32 copies of the flow-LM prefill matrices (voice projection + every layer) for cuBLASLt FP32
static bool build_f32_copies(Engine& g) {
    std::vector<Mat*> mats{&g.voice_proj};
    for (TfLayer& L : g.lm) {
        for (Mat* m : {&L.qkv, &L.out, &L.fc1, &L.fc2}) mats.push_back(m);
    }
    size_t total = 0;
    for (Mat* m : mats) total += ((size_t)m->N * m->K + 63) & ~(size_t)63;
    if (!dalloc(g.f32_slab, total)) return false;
    size_t off = 0;
    for (Mat* m : mats) {
        m->f32 = g.f32_slab + off;
        const void* src = g.w.at(m->f16);
        float* dst = m->f32;
        int n = m->N * m->K;
        void* args[] = {&src, &dst, &n};
        g.launch(g.fn_f2f, (unsigned)((n + 255) / 256), 1, 256, args);
        off += ((size_t)m->N * m->K + 63) & ~(size_t)63;
    }
    return !g.failed && g.sync("FP32 weight conversion");
}

// Mimi arena: every SEANet layer input keeps its causal history rows in front of the chunk rows
static bool alloc_mimi(Engine& g) {
    const Cfg& c = g.cfg;
    const int D = c.mD, hist0 = c.mkernel - 1, hres = c.mres - 1, hout = c.mlast - 1;
    size_t off = 0;
    auto take = [&](size_t n) {
        size_t o = off;
        off += (n + 63) & ~(size_t)63;
        return o;
    };
    int T = kMaxChunk * c.stride;
    g.a_den_hist = take((size_t)c.latent);
    g.a_den = take((size_t)kMaxChunk * c.latent);
    g.a_c0 = take((size_t)(hist0 + T) * D);
    for (Stage& st : g.stages) {
        st.in_off = take((size_t)(1 + T) * st.cin);
        T *= st.r;
        st.x_off = take((size_t)(hres + T) * st.cout);
        st.t_off = take((size_t)T * (st.cout / 2));
    }
    g.a_fin = take((size_t)(hout + T) * c.nfilt);
    if (!dalloc(g.d_arena, off)) return false;
    if (cudaMemsetAsync(g.d_arena, 0, off * 4, g.ctx.stream) != cudaSuccess) return false;

    g.hist_regions.clear();
    g.hist_regions.push_back({g.a_den_hist, (size_t)c.latent});
    g.hist_regions.push_back({g.a_c0, (size_t)hist0 * D});
    for (const Stage& st : g.stages) {
        g.hist_regions.push_back({st.in_off, (size_t)st.cin});
        g.hist_regions.push_back({st.x_off, (size_t)hres * st.cout});
    }
    g.hist_regions.push_back({g.a_fin, (size_t)hout * c.nfilt});

    // carry descriptors per chunk size F: tail rows -> history rows
    g.h_carry.assign((size_t)kMaxChunk * kMaxChunk, PhCarry{0, 0, 0, 0});
    for (int F = 1; F <= kMaxChunk; ++F) {
        PhCarry* d = g.h_carry.data() + (size_t)(F - 1) * kMaxChunk;
        int n = 0;
        auto add = [&](size_t base, int hist, int rows, int ch) {
            d[n++] = PhCarry{(uint32_t)(base + (size_t)rows * ch), (uint32_t)base, (uint32_t)(hist * ch), 0};
        };
        d[n++] = PhCarry{(uint32_t)(g.a_den + (size_t)(F - 1) * c.latent), (uint32_t)g.a_den_hist, (uint32_t)c.latent,
                         0};
        int rows = F * c.stride;
        add(g.a_c0, hist0, rows, D);
        for (const Stage& st : g.stages) {
            add(st.in_off, 1, rows, st.cin);
            rows *= st.r;
            add(st.x_off, hres, rows, st.cout);
        }
        add(g.a_fin, hout, rows, c.nfilt);
    }
    if (!dalloc(g.d_carry, g.h_carry.size()) ||
        tfcuda::upload(g.ctx, g.d_carry, g.h_carry.data(), g.h_carry.size() * sizeof(PhCarry)) != cudaSuccess) {
        return false;
    }
    for (TfLayer& L : g.mimi) {
        if (!dalloc(L.kc, (size_t)kMimiRing * D) || !dalloc(L.vc, (size_t)kMimiRing * D)) return false;
    }
    int rows = kMaxChunk * c.stride;
    g.msc.rows = rows;
    return dalloc(g.msc.a, (size_t)rows * D) && dalloc(g.msc.qkv, (size_t)rows * 3 * D) &&
           dalloc(g.msc.o, (size_t)rows * D) && dalloc(g.msc.ff, (size_t)rows * c.mF);
}

static bool build_bf12(Engine& g) {
    std::vector<Mat*> mats{&g.latent_proj, &g.f_in, &g.f_cond, &g.f_ada, &g.f_final};
    for (TfLayer& L : g.lm) {
        for (Mat* m : {&L.qkv, &L.out, &L.fc1, &L.fc2}) mats.push_back(m);
    }
    for (FlowBlock& B : g.fblocks) {
        mats.push_back(&B.fc1);
        mats.push_back(&B.fc2);
    }
    std::vector<tfcuda::Bf12Spec> specs;
    for (size_t i = 0; i < mats.size(); ++i) {
        specs.push_back(tfcuda::Bf12Spec{mats[i]->f16, mats[i]->N, mats[i]->K});
        mats[i]->pool = (int)i;
    }
    if (!g.pool.build(g.ctx, g.fn_pack, g.w, specs)) {
        g_last_error = "BF12 weight packing failed: " + g.ctx.last_error;
        return false;
    }
    g.bf12_mats = 0;
    for (const auto& m : g.pool.mats) g.bf12_mats += m.valid ? 1 : 0;
    return true;
}

static bool ensure_rows(Engine& g, int rows_needed) {
    if (rows_needed <= g.pre_rows) return true;
    int rows = std::max(rows_needed, 64);
    const Cfg& c = g.cfg;
    for (float** p : {&g.d_pre_x, &g.pre.a, &g.pre.qkv, &g.pre.o, &g.pre.ff}) {
        if (*p) cudaFree(*p);
        *p = nullptr;
    }
    if (g.d_ids) cudaFree(g.d_ids);
    g.d_ids = nullptr;
    bool ok = dalloc(g.d_pre_x, (size_t)rows * c.D) && dalloc(g.d_ids, (size_t)rows) &&
              dalloc(g.pre.a, (size_t)rows * c.D) && dalloc(g.pre.qkv, (size_t)rows * 3 * c.D) &&
              dalloc(g.pre.o, (size_t)rows * c.D) && dalloc(g.pre.ff, (size_t)rows * c.F);
    if (!ok) {
        g.pre_rows = 0;
        g_last_error = "Failed to allocate prefill buffers";
        return false;
    }
    g.pre_rows = rows;
    return true;
}

// The original rounds the power to FP32 before the division. Without that step ten of its 32 values differ by one ulp.
static float* rope_table(tfcuda::Context& ctx, float theta) {
    float inv[kHeadDim / 2];
    for (int i = 0; i < kHeadDim / 2; ++i) inv[i] = 1.0f / (float)std::pow((double)theta, 2.0 * i / kHeadDim);
    float* d = nullptr;
    if (!dalloc(d, kHeadDim / 2)) return nullptr;
    if (tfcuda::upload(ctx, d, inv, sizeof(inv)) != cudaSuccess) {
        cudaFree(d);
        return nullptr;
    }
    return d;
}

static bool lt(Engine& g, const float* A, int M, const Mat& W, float* C, float beta) {
    if (!tfcuda::lt_gemm_nt(g.ctx, M, W.N, W.K, CUDA_R_32F, A, CUDA_R_32F, W.f32, CUDA_R_32F, C, 1.0f, beta)) {
        g_last_error = "cuBLASLt prefill GEMM failed: " + g.ctx.last_error;
        return false;
    }
    return true;
}

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

// ---------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------
extern "C" {

const char* tf_phonon_last_error() { return g_last_error.c_str(); }

void tf_phonon_destroy(void* handle) {
    if (!handle) return;
    auto* g = static_cast<Engine*>(handle);
    cudaSetDevice(g->ctx.device_id);
    delete g;
}

// precision: 0 fp16, 1 bf12, 2 q8_g32 decode GEMVs. max_ctx bounds prompt + generated frames.
void* tf_phonon_create(const char* cuh_path, const char* tfw_path, int precision, int max_ctx, int device_id) {
    if (!tfw_path || tfw_path[0] == '\0') {
        g_last_error = "Invalid .tfw path passed to tf_phonon_create";
        return nullptr;
    }
    if (precision < PREC_F16 || precision > PREC_Q8 || max_ctx < 16 || max_ctx > 65536 || device_id < 0) {
        g_last_error = "Invalid precision (0 fp16, 1 bf12, 2 q8), max_ctx (16..65536) or device_id";
        return nullptr;
    }
    std::string p_cuh = (cuh_path && cuh_path[0]) ? std::string(cuh_path)
                                                  : tfcuda::resolve_shader_path("tf_phonon_tts_cuda.cuh", "phonon_tts");
    std::string src = p_cuh.empty() ? std::string() : tfcuda::read_text_file_str(p_cuh);
    if (src.empty()) {
        g_last_error = "Failed to read CUDA kernel file: " + (p_cuh.empty() ? std::string("tf_phonon_tts_cuda.cuh") : p_cuh);
        return nullptr;
    }

    auto* g = new Engine();
    g->precision = precision;
    g->max_ctx = max_ctx;
    if (!parse_manifest(std::string(tfw_path) + ".json", g->cfg, g->offsets, g_last_error) ||
        !cfg_supported(g->cfg, g_last_error)) {
        delete g;
        return nullptr;
    }
    if (!tfcuda::init_context(g->ctx, device_id, 32)) {
        g_last_error = g->ctx.last_error;
        delete g;
        return nullptr;
    }
    if (g->ctx.sm_arch < 75) {
        g_last_error = "phonon_tts CUDA engine requires compute capability >= 7.5 (Turing+); found sm_" +
                       std::to_string(g->ctx.sm_arch) + " (" + g->ctx.device_name + ")";
        delete g;
        return nullptr;
    }
    g->mod = tfcuda::compile_or_load_module(g->ctx, "phonon_tts_cuda", src, {}, false);
    if (!g->mod) {
        g_last_error = g->ctx.last_error;
        delete g;
        return nullptr;
    }
    struct {
        CUfunction* fn;
        const char* name;
    } fns[] = {
        {&g->fn_gemm, "ph_gemm"},           {&g->fn_gemv_f16, "ph_gemv_f16"},     {&g->fn_gemv_q8, "ph_gemv_q8"},
        {&g->fn_gemv_bf12, "ph_gemv_bf12"}, {&g->fn_pack, "ph_pack_bf12"},        {&g->fn_ln, "ph_layernorm"},
        {&g->fn_out_eos, "ph_out_norm_eos"}, {&g->fn_rope, "ph_rope_kv"},          {&g->fn_attn, "ph_attn"},
        {&g->fn_embed, "ph_embed_prompt"},  {&g->fn_gelu, "ph_gelu_inplace"},     {&g->fn_f2f, "ph_f16_to_f32"},
        {&g->fn_denorm, "ph_denorm"},       {&g->fn_mimi_in, "ph_mimi_in"},       {&g->fn_carry, "ph_carry"},
        {&g->fn_conv_out, "ph_conv_out"},  {&g->fn_gemm_reduce, "ph_gemm_reduce"},
    };
    for (auto& f : fns) {
        *f.fn = tfcuda::get_kernel(g->ctx, g->mod, f.name);
        tfcuda::KernelResourceInfo info;
        if (!*f.fn || !tfcuda::audit_kernel(*f.fn, f.name, info)) {
            g_last_error = "Missing CUDA kernel " + std::string(f.name) + ": " + g->ctx.last_error;
            delete g;
            return nullptr;
        }
        g->max_local_bytes = std::max(g->max_local_bytes, info.local_bytes);
        if (*f.fn == g->fn_attn) g->attn_threads = (unsigned)info.max_threads;
    }
    if (!tfcuda::load_tfw_raw(g->ctx, tfw_path, g->w)) {
        g_last_error = g->ctx.last_error;
        delete g;
        return nullptr;
    }
    load_weights(*g);
    if (!g->missing_key.empty() || !g->bounds_err.empty()) {
        g_last_error = !g->missing_key.empty() ? "Missing tensor in .tfw manifest: " + g->missing_key : g->bounds_err;
        delete g;
        return nullptr;
    }

    const Cfg& c = g->cfg;
    g->io_z = 0;
    g->io_lat = 64;
    g->io_eos = 128;
    g->io_h = 192;
    g->io_audio = 192 + (((size_t)c.D + 63) & ~(size_t)63);
    g->io_total = g->io_audio + (size_t)kMaxChunk * c.frame;
    g->d_invf = rope_table(g->ctx, c.theta);
    g->d_minvf = rope_table(g->ctx, c.mtheta);
    bool ok = g->d_invf && g->d_minvf && dalloc(g->d_state, 1) && dalloc(g->d_io, g->io_total) &&
              dalloc(g->d_x, (size_t)c.D) && dalloc(g->d_q, (size_t)c.D) && dalloc(g->d_o, (size_t)c.D) &&
              dalloc(g->d_ff, (size_t)c.F) && dalloc(g->d_fx, (size_t)c.fdim) && dalloc(g->d_ft, (size_t)c.fdim) &&
              dalloc(g->d_fc, (size_t)c.fdim) && dalloc(g->d_mod, (size_t)(c.fdepth * 3 + 2) * c.fdim) &&
              cudaMallocHost(reinterpret_cast<void**>(&g->h_io), g->io_total * 4) == cudaSuccess &&
              cudaMallocHost(reinterpret_cast<void**>(&g->h_force), (size_t)c.latent * 4) == cudaSuccess &&
              cudaMallocHost(reinterpret_cast<void**>(&g->h_frames), phonon::max_running * g->io_h * 4) == cudaSuccess;
    for (cudaEvent_t& e : g->frame_done) ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
    ok = ok && cudaMemsetAsync(g->d_state, 0, sizeof(PhState), g->ctx.stream) == cudaSuccess &&
         cudaMemsetAsync(g->d_io, 0, g->io_total * 4, g->ctx.stream) == cudaSuccess;
    for (TfLayer& L : g->lm) {
        ok = ok && dalloc(L.kc, (size_t)max_ctx * c.D) && dalloc(L.vc, (size_t)max_ctx * c.D);
    }
    if (!ok || !alloc_mimi(*g)) {
        g_last_error = "Failed to allocate phonon_tts device buffers";
        delete g;
        return nullptr;
    }
    // split-K workspace: dry-run the Mimi recording for every chunk size and keep the largest request
    g->dry = true;
    for (int F = 1; F <= kMaxChunk; ++F) g->mimi_chunk(F);
    g->dry = false;
    g->launches = 0;
    if (g->part_need > 0 && !dalloc(g->d_part, g->part_need)) {
        g_last_error = "Failed to allocate phonon_tts split-K workspace";
        delete g;
        return nullptr;
    }
    g->part_cap = g->part_need;
    if (!build_f32_copies(*g)) {
        if (g_last_error.empty()) g_last_error = "Failed to build FP32 prefill weights";
        delete g;
        return nullptr;
    }
    if (precision == PREC_BF12 && !build_bf12(*g)) {
        delete g;
        return nullptr;
    }
    if (!g->mimi_reset() || !g->sync("tf_phonon_create")) {
        delete g;
        return nullptr;
    }
    return g;
}

int tf_phonon_get_info(void* handle, PhononInfo* out) {
    if (!handle || !out) {
        g_last_error = "tf_phonon_get_info: null argument";
        return -1;
    }
    auto* g = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(g, g_last_error, -1)
    const Cfg& c = g->cfg;
    // kernels in one full frame: dry-run the recording that eager runs and graph capture share
    g->failed = false;
    g->dry = true;
    g->launches = 0;
    g->record_frame(true, true);
    g->dry = false;
    const int frame_kernels = g->launches;
    *out = PhononInfo{c.D,      c.L,          c.V,        c.latent,      c.voice_dim,  c.voice_frames,
                      c.frame,  c.sr,         g->max_ctx, kMaxChunk,     g->precision, g->bf12_mats,
                      c.bos_id, g->use_graphs ? 1 : 0,    frame_kernels, g->max_local_bytes,
                      g->graph_launches, 0,       c.eos_thr,     c.temperature};
    return 0;
}

// Enables (1) or disables (0) CUDA Graph replay of frame steps (results are bitwise identical)
int tf_phonon_set_graphs(void* handle, int enabled) {
    if (!handle) {
        g_last_error = "tf_phonon_set_graphs: null handle";
        return -1;
    }
    auto* g = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(g, g_last_error, -1)
    g->use_graphs = enabled != 0;
    return 0;
}

// Resets the utterance (flow-LM cache and Mimi stream) and runs the prompt:
// [voice rows (n_voice x voice_dim; voice == NULL selects the packed default voice), text, BOS].
int tf_phonon_prefill(void* handle, const float* voice, int n_voice, const int32_t* text_ids, int n_text,
                      float* out_hidden, float* out_eos, double* ms) {
    if (!handle || n_voice < 0 || n_text < 0 || (n_text > 0 && !text_ids)) {
        g_last_error = "tf_phonon_prefill: invalid arguments";
        return -1;
    }
    auto& g = *static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(&g, g_last_error, -1)
    const Cfg& c = g.cfg;
    if (!voice && n_voice != 0 && n_voice != c.voice_frames) {
        g_last_error = "tf_phonon_prefill: the default voice has " + std::to_string(c.voice_frames) + " frames";
        return -1;
    }
    const int P = n_voice + n_text + 1;
    if (P >= g.max_ctx) {
        g_last_error = "tf_phonon_prefill: prompt exceeds max_ctx";
        return -1;
    }
    auto t0 = std::chrono::steady_clock::now();
    // Rows past P are zero padding: causal attention keeps them out of real rows, and the K/V they write
    // at slots >= P are overwritten by decode steps before any query reads them.
    const int Mp = std::min((P + kPrefillPad - 1) / kPrefillPad * kPrefillPad, g.max_ctx);
    if (!ensure_rows(g, Mp)) return -1;
    const float* vsrc = g.wf(g.voice_default);
    if (voice && n_voice > 0) {
        if (n_voice > g.voice_rows) {
            if (g.d_voice) cudaFree(g.d_voice);
            g.d_voice = nullptr;
            g.voice_rows = dalloc(g.d_voice, (size_t)n_voice * c.voice_dim) ? n_voice : 0;
            if (!g.d_voice) {
                g_last_error = "Failed to allocate voice buffer";
                return -1;
            }
        }
        if (cudaMemcpyAsync(g.d_voice, voice, (size_t)n_voice * c.voice_dim * 4, cudaMemcpyHostToDevice,
                            g.ctx.stream) != cudaSuccess) {
            g_last_error = "voice upload failed";
            return -1;
        }
        vsrc = g.d_voice;
    }
    if (n_text > 0 && cudaMemcpyAsync(g.d_ids, text_ids, (size_t)n_text * 4, cudaMemcpyHostToDevice,
                                      g.ctx.stream) != cudaSuccess) {
        g_last_error = "text id upload failed";
        return -1;
    }
    g.prefilled = false;
    g.failed = false;
    g.launches = 0;
    if (!g.mimi_reset() || cudaMemsetAsync(&g.d_state->lm_pos, 0, sizeof(int), g.ctx.stream) != cudaSuccess ||
        (Mp > P && cudaMemsetAsync(g.d_pre_x + (size_t)P * c.D, 0, (size_t)(Mp - P) * c.D * 4, g.ctx.stream) !=
                       cudaSuccess)) {
        if (g_last_error.empty()) g_last_error = "prefill state reset failed";
        return -1;
    }
    float* X = g.d_pre_x;
    if (n_voice > 0 && !lt(g, vsrc, n_voice, g.voice_proj, X, 0.0f)) return -1;
    {
        const int32_t* ids = g.d_ids;
        const void* emb = g.w.at(g.text_emb);
        const float* bos = g.wf(g.bos);
        int D = c.D, row0 = n_voice, vocab = c.V, nt = n_text;
        void* args[] = {&ids, &emb, &bos, &X, &nt, &D, &row0, &vocab};
        g.launch(g.fn_embed, (unsigned)((D + 127) / 128), (unsigned)(n_text + 1), 128, args);
    }
    for (const TfLayer& L : g.lm) {
        g.layernorm(X, Mp, c.D, c.eps, g.wf(L.ln1_w), g.wf(L.ln1_b), g.pre.a);
        if (!lt(g, g.pre.a, Mp, L.qkv, g.pre.qkv, 0.0f)) return -1;
        g.rope_kv(g.pre.qkv, L, Mp, c.D, g.max_ctx, 0);
        g.attn(g.pre.qkv, 3 * c.D, L, g.pre.o, Mp, c.D, c.H, g.max_ctx, 0, 0);
        if (!lt(g, g.pre.o, Mp, L.out, X, 1.0f)) return -1;
        g.layernorm(X, Mp, c.D, c.eps, g.wf(L.ln2_w), g.wf(L.ln2_b), g.pre.a);
        if (!lt(g, g.pre.a, Mp, L.fc1, g.pre.ff, 0.0f)) return -1;
        {
            float* ff = g.pre.ff;
            int n = Mp * c.F;
            void* args[] = {&ff, &n};
            g.launch(g.fn_gelu, (unsigned)((n + 255) / 256), 1, 256, args);
        }
        if (!lt(g, g.pre.ff, Mp, L.fc2, X, 1.0f)) return -1;
    }
    g.out_norm_eos(X + (size_t)(P - 1) * c.D, P);
    if (g.failed) return -1;
    cudaError_t pre_err = cudaMemcpyAsync(g.h_io + g.io_eos, g.d_io + g.io_eos,
                                          (g.io_h + c.D - g.io_eos) * 4, cudaMemcpyDeviceToHost, g.ctx.stream);
    if (pre_err != cudaSuccess) {
        g_last_error = std::string("tf_phonon_prefill D2H failed: ") + cudaGetErrorString(pre_err);
        return -1;
    }
    if (!g.sync("tf_phonon_prefill")) return -1;
    tfcuda::flush_autotune_cache(g.ctx);
    g.pos = P;
    g.step_idx = 0;
    g.prefilled = true;
    if (out_hidden) std::memcpy(out_hidden, g.h_io + g.io_h, (size_t)c.D * 4);
    if (out_eos) *out_eos = g.h_io[g.io_eos];
    if (ms) *ms = ms_since(t0);
    return 0;
}

// One audio frame (one CUDA Graph replay). Step k > 0 first advances the flow LM on latent k - 1;
// out_eos is the EOS logit of the hidden state that conditions this frame. z: [latent] noise
// (N(0, 1) * sqrt(temperature)). force_latent (optional) replaces the latent fed to the next step.
// out_audio (optional, frame_size samples) runs the Mimi decoder on this frame in the same graph.
int tf_phonon_step(void* handle, const float* z, const float* force_latent, float* out_latent, float* out_eos,
                   float* out_audio, float* out_hidden, double* ms) {
    if (!handle || !z) {
        g_last_error = "tf_phonon_step: invalid arguments";
        return -1;
    }
    auto& g = *static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(&g, g_last_error, -1)
    const Cfg& c = g.cfg;
    if (!g.prefilled) {
        g_last_error = "tf_phonon_step: call tf_phonon_prefill first";
        return -1;
    }
    const bool advance = g.step_idx > 0;
    if (advance && g.pos >= g.max_ctx) {
        g_last_error = "tf_phonon_step: max_ctx reached";
        return -1;
    }
    auto t0 = std::chrono::steady_clock::now();
    const bool audio = out_audio != nullptr;
    g.prefilled = false;  // until the frame is complete: a failed one leaves half of its state behind
    std::memcpy(g.h_io + g.io_z, z, (size_t)c.latent * 4);
    cudaError_t err = cudaMemcpyAsync(g.d_io + g.io_z, g.h_io + g.io_z, (size_t)c.latent * 4, cudaMemcpyHostToDevice, g.ctx.stream);
    if (err != cudaSuccess) {
        g_last_error = std::string("tf_phonon_step H2D failed: ") + cudaGetErrorString(err);
        return -1;
    }
    if (!g.run_frame(advance, audio)) return -1;
    size_t span = (audio ? g.io_audio + (size_t)c.frame : g.io_h + (size_t)c.D) - g.io_lat;
    err = cudaMemcpyAsync(g.h_io + g.io_lat, g.d_io + g.io_lat, span * 4, cudaMemcpyDeviceToHost, g.ctx.stream);
    if (err != cudaSuccess) {
        g_last_error = std::string("tf_phonon_step D2H failed: ") + cudaGetErrorString(err);
        return -1;
    }
    if (!g.sync("tf_phonon_step")) return -1;
    if (advance) ++g.pos;
    ++g.step_idx;
    if (out_eos) *out_eos = g.h_io[g.io_eos];
    if (out_hidden) std::memcpy(out_hidden, g.h_io + g.io_h, (size_t)c.D * 4);
    if (out_latent) std::memcpy(out_latent, g.h_io + g.io_lat, (size_t)c.latent * 4);
    if (audio) std::memcpy(out_audio, g.h_io + g.io_audio, (size_t)c.frame * 4);
    if (force_latent) {
        std::memcpy(g.h_force, force_latent, (size_t)c.latent * 4);
        err = cudaMemcpyAsync(g.d_io + g.io_lat, g.h_force, (size_t)c.latent * 4, cudaMemcpyHostToDevice, g.ctx.stream);
        if (err != cudaSuccess) {
            g_last_error = std::string("tf_phonon_step force_latent H2D failed: ") + cudaGetErrorString(err);
            return -1;
        }
        if (!g.sync("tf_phonon_step force_latent")) return -1;
    }
    g.prefilled = true;
    if (ms) *ms = ms_since(t0);
    return 0;
}

// Generates latents from the noise z [n_frames, latent] and returns how many, or -1. The last one follows `tail`
// frames after the first frame with an EOS logit above eos_threshold, not counting frames before min_frames.
int tf_phonon_generate(void* handle, const float* z, int n_frames, int min_frames, double eos_threshold, int tail,
                       float* out_latents, double* ms) {
    if (!handle || !z || !out_latents || n_frames <= 0 || min_frames < 0 || tail < 0) {
        g_last_error = "tf_phonon_generate: invalid arguments";
        return -1;
    }
    auto& g = *static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(&g, g_last_error, -1)
    const size_t latent = (size_t)g.cfg.latent;
    if (!g.prefilled) {
        g_last_error = "tf_phonon_generate: call tf_phonon_prefill first";
        return -1;
    }
    if (n_frames - (g.step_idx == 0) > g.max_ctx - g.pos) {
        g_last_error = "tf_phonon_generate: max_ctx reached";
        return -1;
    }
    auto t0 = std::chrono::steady_clock::now();
    auto check = [&](cudaError_t err) {
        if (err != cudaSuccess) g_last_error = std::string("tf_phonon_generate: ") + cudaGetErrorString(err);
        return err == cudaSuccess;
    };
    const int frames = phonon::generate(
        n_frames, min_frames, eos_threshold, tail,
        [&](int k) {
            float* host = g.h_frames + (size_t)(k % phonon::max_running) * g.io_h;
            std::memcpy(host + g.io_z, z + (size_t)k * latent, latent * 4);
            if (!check(cudaMemcpyAsync(g.d_io + g.io_z, host + g.io_z, latent * 4, cudaMemcpyHostToDevice, g.ctx.stream)) ||
                !g.run_frame(g.step_idx > 0, false))
                return false;
            if (g.step_idx++ > 0) ++g.pos;
            return check(cudaMemcpyAsync(host + g.io_lat, g.d_io + g.io_lat, (g.io_eos + 1 - g.io_lat) * 4,
                                         cudaMemcpyDeviceToHost, g.ctx.stream)) &&
                   check(cudaEventRecord(g.frame_done[k % phonon::max_running], g.ctx.stream));
        },
        [&](int k, float& eos) {
            if (!check(cudaEventSynchronize(g.frame_done[k % phonon::max_running]))) return false;
            const float* host = g.h_frames + (size_t)(k % phonon::max_running) * g.io_h;
            eos = host[g.io_eos];
            std::memcpy(out_latents + (size_t)k * latent, host + g.io_lat, latent * 4);
            return true;
        });
    if (frames < 0) {
        cudaStreamSynchronize(g.ctx.stream);
        g.prefilled = false;
        return -1;
    }
    if (ms) *ms = ms_since(t0);
    return frames;
}

int tf_phonon_mimi_reset(void* handle) {
    if (!handle) {
        g_last_error = "tf_phonon_mimi_reset: null handle";
        return -1;
    }
    auto* g = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(g, g_last_error, -1)
    return (g->mimi_reset() && g->sync("tf_phonon_mimi_reset")) ? 0 : -1;
}

// Streams n_frames normalised latents [n_frames, latent] through the Mimi decoder (state carries
// across calls). frames_per_cb (1..16) bounds the frames decoded per launch sequence.
int tf_phonon_mimi_decode(void* handle, const float* latents, int n_frames, float* out_audio, int frames_per_cb,
                          double* ms) {
    if (!handle || !latents || !out_audio || n_frames <= 0 || frames_per_cb <= 0) {
        g_last_error = "tf_phonon_mimi_decode: invalid arguments";
        return -1;
    }
    auto& g = *static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(&g, g_last_error, -1)
    const Cfg& c = g.cfg;
    const int per = std::min(frames_per_cb, kMaxChunk);
    auto t0 = std::chrono::steady_clock::now();
    for (int f0 = 0; f0 < n_frames; f0 += per) {
        const int F = std::min(per, n_frames - f0);
        g.failed = false;
        g.launches = 0;
        if (cudaMemcpyAsync(g.d_arena + g.a_den, latents + (size_t)f0 * c.latent, (size_t)F * c.latent * 4,
                            cudaMemcpyHostToDevice, g.ctx.stream) != cudaSuccess) {
            g_last_error = "latent upload failed";
            return -1;
        }
        g.denorm(g.d_arena + g.a_den, F);
        g.mimi_chunk(F);
        if (g.failed) return -1;
        cudaError_t mimi_err = cudaMemcpyAsync(g.h_io + g.io_audio, g.d_io + g.io_audio,
                                               (size_t)F * c.frame * 4, cudaMemcpyDeviceToHost, g.ctx.stream);
        if (mimi_err != cudaSuccess) {
            g_last_error = std::string("tf_phonon_mimi_decode D2H failed: ") + cudaGetErrorString(mimi_err);
            return -1;
        }
        if (!g.sync("tf_phonon_mimi_decode")) return -1;
        std::memcpy(out_audio + (size_t)f0 * c.frame, g.h_io + g.io_audio, (size_t)F * c.frame * 4);
    }
    if (ms) *ms = ms_since(t0);
    return 0;
}

}  // extern "C"
