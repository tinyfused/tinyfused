// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Piper TTS (VITS HiFi-GAN) C-ABI Engine (C++17 + NVRTC + cuBLASLt + CUDA Graphs)
// Zero PyTorch / ONNX Runtime / TensorRT / nvcc-CLI at runtime!
// Consumes the EXACT SAME .tfw + .tfw.json format as our verified Metal Piper engine.
#include "tf_cuda_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

static thread_local std::string g_last_error;

static inline unsigned int div_up(int a, int b) {
    return (unsigned int)((a + b - 1) / b);
}

static inline int pad32(int c) {
    return ((c + 31) / 32) * 32;
}

// ---------------------------------------------------------------------------
// Minimal self-contained JSON parser (for Piper .tfw.json architecture meta)
// ---------------------------------------------------------------------------
struct JVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

    int as_int(int def = 0) const { return (type == J_NUM) ? (int)num : def; }
    float as_float(float def = 0.0f) const { return (type == J_NUM) ? (float)num : def; }
    bool as_bool(bool def = false) const { return (type == J_BOOL) ? b : def; }
    const JVal* get(const std::string& k) const {
        if (type != J_OBJ) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
    int get_int(const std::string& k, int def = 0) const {
        const JVal* v = get(k);
        return v ? v->as_int(def) : def;
    }
    float get_float(const std::string& k, float def = 0.0f) const {
        const JVal* v = get(k);
        return v ? v->as_float(def) : def;
    }
    bool get_bool(const std::string& k, bool def = false) const {
        const JVal* v = get(k);
        return v ? v->as_bool(def) : def;
    }
};

struct JParser {
    const std::string& s;
    size_t i = 0;

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }
    bool parse_str(std::string& out) {
        ws();
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) ++i;
            out.push_back(s[i++]);
        }
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        return true;
    }
    bool parse_val(JVal& v) {
        ws();
        if (i >= s.size()) return false;
        char c = s[i];
        if (c == '"') {
            v.type = JVal::J_STR;
            return parse_str(v.str);
        }
        if (c == '{') {
            ++i;
            v.type = JVal::J_OBJ;
            while (i < s.size()) {
                ws();
                if (s[i] == '}') { ++i; return true; }
                if (s[i] == ',') { ++i; continue; }
                std::string key;
                if (!parse_str(key)) return false;
                ws();
                if (i >= s.size() || s[i] != ':') return false;
                ++i;
                JVal child;
                if (!parse_val(child)) return false;
                v.obj[std::move(key)] = std::move(child);
            }
            return false;
        }
        if (c == '[') {
            ++i;
            v.type = JVal::J_ARR;
            while (i < s.size()) {
                ws();
                if (s[i] == ']') { ++i; return true; }
                if (s[i] == ',') { ++i; continue; }
                JVal child;
                if (!parse_val(child)) return false;
                v.arr.push_back(std::move(child));
            }
            return false;
        }
        if (s.compare(i, 4, "true") == 0) { i += 4; v.type = JVal::J_BOOL; v.b = true; return true; }
        if (s.compare(i, 5, "false") == 0) { i += 5; v.type = JVal::J_BOOL; v.b = false; return true; }
        if (s.compare(i, 4, "null") == 0) { i += 4; v.type = JVal::J_NULL; return true; }
        // Number
        char* endp = nullptr;
        double d = std::strtod(s.c_str() + i, &endp);
        if (endp == s.c_str() + i) return false;
        i = (size_t)(endp - s.c_str());
        v.type = JVal::J_NUM;
        v.num = d;
        return true;
    }
};

// Kernel arguments: tf_piper_cuda.cuh declares the same fields in the same order.
struct PpEncLayer {
    const void *qkv_w, *qkv_b, *o_w, *o_b, *rel_k, *rel_v;
    const void *ln1_w, *ln1_b, *ln2_w, *ln2_b;
    const void *ffn1_w, *ffn1_b, *ffn2_w, *ffn2_b;
};

struct PpDdsLayer {
    const void *sep_w, *sep_b, *ln1_w, *ln1_b, *c1_w, *c1_b, *ln2_w, *ln2_b;
};

struct PpDurationFlow {
    const void *pre_w, *pre_b, *proj_w, *proj_b;
};

struct PpWaveNetLayer {
    const void *in_w, *in_b, *rs_w, *rs_b;
};

struct PpFlowBlock {
    const void *pre_w, *pre_b, *post_w, *post_b;
};

struct PpFront {
    void *encoder, *separable, *flows;
    const void *emb, *proj_w, *proj_b, *dp_pre_w, *dp_pre_b, *dp_proj_w, *dp_proj_b, *aff_m, *aff_scale;
    void *x, *qk, *v, *y, *ffn, *stats, *g, *h[2], *arrived;
    int D, layers, heads, window, ffn_ch, dds_layers, n_flows, bins;
    float tail_bound;
};

struct PpFlow {
    void *blocks, *layers;
    const void *conv_pre_w, *conv_pre_b;
    void *stats, *x, *h, *skip, *gate, *arrived;
    int D, n_blocks, wn_layers, conv_pre_ch;
    float slope;
};

// Accepted pairs of the polar method, in the order in which std::normal_distribution<float> consumes the generator and
// returns its values. pp_flow turns a pair (a, b) into the two values a * m and b * m, m = sqrt(-2 ln(s) / s), s = a a + b b.
void draw_pairs(std::mt19937_64& rng, float* out, size_t pairs) {
    // std::generate_canonical<float, 24>. A direct conversion from uint64_t branches on the top bit, which is random.
    const auto uniform = [&rng] {
        const uint64_t u = rng();
        const float v = (float)((double)(int64_t)((u >> 11) | ((u & 0x7FF) != 0)) * 0x1p-53);
        return v < 1.0f ? v : 0x1.fffffep-1f;
    };
    for (size_t i = 0; i < pairs;) {
        const float x = 2.0f * uniform() - 1.0f, y = 2.0f * uniform() - 1.0f, square = x * x + y * y;
        out[2 * i] = y;
        out[2 * i + 1] = x;
        i += (square <= 1.0f) & (square != 0.0f);  // a rejected pair is overwritten
    }
}

struct UpSpec {
    int c_in, c_out, k, stride, pad;
    const void *w, *b;
};

struct RbStepSpec {
    int k, d1, p1, d2, p2;
    bool has_c2;
    const void *c1_w, *c1_b, *c2_w, *c2_b;
};

struct ResBlockSpec {
    std::vector<RbStepSpec> steps;
};

struct PiperCudaEngine {
    tfcuda::Context ctx;
    tfcuda::MappedWeights weights;
    CUmodule mod = nullptr;

    // Architecture metadata
    int sample_rate = 22050;
    int vocab_size = 256;
    int D = 192;
    int dec_c_init = 256;
    int dec_n_kernels = 3;
    int dec_c_last = 32;
    int dec_conv_post_k = 7;
    float dec_lrelu_slope = 0.1f;
    float dec_post_lrelu_slope = 0.01f;
    int hop_length = 256;
    bool has_speakers = false;

    // Weights and work buffers of the two persistent kernels
    PpFront front{};
    PpFlow flow{};

    std::vector<UpSpec> dec_ups;
    std::vector<ResBlockSpec> dec_rbs;
    const void *dec_conv_post_w = nullptr, *dec_conv_post_b = nullptr;

    // Kernels
    CUfunction fn_conv = nullptr;
    CUfunction fn_overlap = nullptr;
    CUfunction fn_activate = nullptr;
    CUfunction fn_front = nullptr;
    CUfunction fn_flow = nullptr;
    CUfunction fn_conv_post_tanh = nullptr;

    void* d_arrived = nullptr;

    // Packs of earlier versions hold the weights of the flow and the generator in FP16. They are widened here.
    struct Narrow { const void* from; void* to; int n; };
    std::vector<Narrow> narrow;
    void* d_wide = nullptr;

    // Phoneme buffers
    int cap_ph = 0;
    void* d_ids = nullptr;
    void* d_dp_z = nullptr;
    void* d_dp_dur = nullptr;
    void* d_scores = nullptr;

    float* h_dp_z = nullptr;
    int* h_dp_dur = nullptr;

    // Frame and sample buffers
    int cap_mel = 0;
    void* d_aln_idx = nullptr;
    void* d_eps_z = nullptr;

    // Generator: the output of an upsampling, the sum of its residual blocks, the values inside a block, and activated inputs
    void* d_dec_a = nullptr;
    void* d_dec_b = nullptr;
    void* d_dec_rb = nullptr;
    void* d_dec_h0 = nullptr;
    void* d_dec_h1 = nullptr;
    void* d_dec_h2 = nullptr;
    void* d_dec_poly = nullptr;
    void* d_audio_out = nullptr;

    int* h_aln_idx = nullptr;
    float* h_eps_z = nullptr;
    float* h_audio_out = nullptr;
    int last_n_samples = 0;

    bool enable_graphs = true;
    std::unordered_set<uint64_t> warmed_graphs;

    // Required tensor: a missing key is recorded and fails create.

    mutable std::string missing_key;

    const void* wptr(const std::string& k) const {
        void* p = weights.ptr(k);

        if (!p && missing_key.empty()) missing_key = k;
        if (!p) fprintf(stderr, "FATAL(piper_cuda): missing weight key '%s'\n", k.c_str());
        return p;
    }

    // An FP32 tensor of n values, twice as far into d_wide as the FP16 one is into the pack.
    const void* wide_ptr(const std::string& k, size_t n) {
        const void* from = wptr(k);
        if (!d_wide || !from) return from;
        void* to = static_cast<uint8_t*>(d_wide) + 2 * weights.offset(k);
        narrow.push_back({ from, to, (int)n });
        return to;
    }

    void free_ph_buffers() {
        for (void** p : {&d_ids, &d_dp_z, &d_dp_dur, &d_scores, &front.x, &front.qk, &front.v, &front.y, &front.ffn,
                         &front.stats, &front.g, &front.h[0], &front.h[1]}) {
            if (*p) cudaFree(*p);
            *p = nullptr;
        }
        if (h_dp_z) { cudaFreeHost(h_dp_z); h_dp_z = nullptr; }
        if (h_dp_dur) { cudaFreeHost(h_dp_dur); h_dp_dur = nullptr; }
        cap_ph = 0;
    }

    void free_mel_buffers() {
        for (void** p : {&d_aln_idx, &d_eps_z, &flow.x, &flow.h, &flow.skip, &flow.gate, &d_dec_a, &d_dec_b, &d_dec_rb,
                         &d_dec_h0, &d_dec_h1, &d_dec_h2, &d_dec_poly, &d_audio_out}) {
            if (*p) cudaFree(*p);
            *p = nullptr;
        }
        if (h_aln_idx) { cudaFreeHost(h_aln_idx); h_aln_idx = nullptr; }
        if (h_eps_z) { cudaFreeHost(h_eps_z); h_eps_z = nullptr; }
        if (h_audio_out) { cudaFreeHost(h_audio_out); h_audio_out = nullptr; }
        cap_mel = 0;
    }

    void free_all() {
        free_ph_buffers();
        free_mel_buffers();
        for (void** p : {&d_wide, &d_arrived, &front.encoder, &front.separable, &front.flows, &flow.blocks, &flow.layers}) {
            if (*p) cudaFree(*p);
            *p = nullptr;
        }
        tfcuda::free_tfw_weights(weights);
        tfcuda::destroy_context(ctx);
    }

    bool ensure_ph_buffers(int T_ph) {
        if (T_ph <= cap_ph) return true;
        cudaStreamSynchronize(ctx.stream);
        tfcuda::graph_clear(ctx);
        warmed_graphs.clear();
        free_ph_buffers();

        int cap = std::max(256, ((T_ph + 127) / 128) * 128);
        auto alloc = [&](void*& p, size_t bytes) -> bool {
            cudaError_t ce = cudaMalloc(&p, std::max<size_t>(bytes, 256));
            if (ce != cudaSuccess) { g_last_error = std::string("cudaMalloc failed: ") + cudaGetErrorString(ce); return false; }
            return true;
        };
        bool ok = true;
        const size_t n = (size_t)cap, rows = n * D * 4;
        ok &= alloc(d_ids, n * 4) && alloc(d_dp_z, 2 * n * 4) && alloc(d_dp_dur, n * 4);
        ok &= alloc(front.x, rows) && alloc(front.y, rows) && alloc(front.v, rows) && alloc(front.g, rows);
        ok &= alloc(front.h[0], rows) && alloc(front.h[1], rows) && alloc(front.qk, 2 * rows);
        ok &= alloc(front.stats, 2 * rows) && alloc(front.ffn, n * front.ffn_ch * 4);
        if (front_shared_bytes(cap) == 0) ok &= alloc(d_scores, (size_t)ctx.sm_count * 8 * n * 4);
        if (ok) {
            ok &= (cudaMallocHost(&h_dp_z, 2 * n * sizeof(float)) == cudaSuccess);
            ok &= (cudaMallocHost(&h_dp_dur, n * sizeof(int)) == cudaSuccess);
        }
        if (!ok) { free_ph_buffers(); return false; }
        cap_ph = cap;
        return true;
    }

    bool ensure_mel_buffers(int T_mel) {
        if (T_mel <= cap_mel) return true;
        cudaStreamSynchronize(ctx.stream);
        tfcuda::graph_clear(ctx);
        warmed_graphs.clear();
        free_mel_buffers();

        int cap = std::max(256, ((T_mel + 255) / 256) * 256);
        auto alloc = [&](void*& p, size_t bytes) -> bool {
            cudaError_t ce = cudaMalloc(&p, std::max<size_t>(bytes, 256));
            if (ce != cudaSuccess) { g_last_error = std::string("cudaMalloc failed: ") + cudaGetErrorString(ce); return false; }
            return true;
        };
        bool ok = true;
        ok &= alloc(d_aln_idx,     (size_t)cap * 4);
        ok &= alloc(d_eps_z,       (size_t)cap * D * 4);
        ok &= alloc(flow.x, (size_t)cap * D * 4) && alloc(flow.h, (size_t)cap * D * 4);
        ok &= alloc(flow.skip, (size_t)cap * D * 4) && alloc(flow.gate, (size_t)cap * D * 4);

        size_t max_stage_elems = (size_t)cap * (size_t)std::max(dec_c_init, D);
        size_t max_poly_elems = 0;
        size_t cur_T = (size_t)cap;
        for (const auto& up : dec_ups) {
            max_poly_elems = std::max(max_poly_elems, cur_T * (size_t)up.k * (size_t)up.c_out);
            cur_T *= (size_t)up.stride;
            max_stage_elems = std::max(max_stage_elems, cur_T * (size_t)pad32(up.c_out));
        }
        ok &= alloc(d_dec_a,     max_stage_elems * 4);
        ok &= alloc(d_dec_b,     max_stage_elems * 4);
        ok &= alloc(d_dec_rb,    max_stage_elems * 4);
        ok &= alloc(d_dec_h0,    max_stage_elems * 4);
        ok &= alloc(d_dec_h1,    max_stage_elems * 4);
        ok &= alloc(d_dec_h2,    max_stage_elems * 4);
        ok &= alloc(d_dec_poly,  max_poly_elems * 4);
        ok &= alloc(d_audio_out, (size_t)cap * (size_t)hop_length * 4);

        if (ok) {
            ok &= (cudaMallocHost(&h_aln_idx, (size_t)cap * sizeof(int)) == cudaSuccess);
            ok &= (cudaMallocHost(&h_eps_z, (size_t)cap * D * sizeof(float)) == cudaSuccess);
            ok &= (cudaMallocHost(&h_audio_out, (size_t)cap * (size_t)hop_length * sizeof(float)) == cudaSuccess);
        }
        if (!ok) { free_mel_buffers(); return false; }
        cap_mel = cap;
        return true;
    }

    // ------------------------------------------------------------------
    // Launch Helpers
    // ------------------------------------------------------------------
    // tfcuda::synchronize and tfcuda::end_capture report a failed launch of the decoder.
    void launch(CUfunction fn, unsigned int gx, unsigned int gy, unsigned int bx, unsigned int by, unsigned int shared, void** args) {
        tfcuda::launch_kernel(ctx, fn, gx, gy, 1, bx, by, 1, shared, args);
    }

    // [rows, channels] for a kernel that takes any block size: the rows of the last stages are audio samples.
    void launch_rows(CUfunction fn, int channels, int rows, void** args) {
        const tfcuda::BlockShape b = tfcuda::block_for_rows(rows);
        launch(fn, div_up(channels, b.x), div_up(rows, b.y), b.x, b.y, 0, args);
    }

    // out = conv(x) + b + skip, added to what out holds if `add`. active = the same, activated. Null leaves a part out.
    void launch_conv(const void* x, const void* w, const void* b, const void* skip, void* out, void* active,
                     int T, int C, int K, int dilation, int pad, int add) {
        void* args[] = { &x, &w, &b, &skip, &out, &active, &T, &C, &K, &dilation, &pad, &add, &dec_lrelu_slope };
        launch(fn_conv, (unsigned int)ctx.sm_count, 1, 512, 1, 0, args);
    }

    // The blocks of a persistent kernel wait for each other: one per SM, all resident before the first one starts.
    bool launch_persistent(CUfunction fn, unsigned int shared_bytes, void** args) {
        const CUresult status = cuLaunchCooperativeKernel(fn, (unsigned int)ctx.sm_count, 1, 1, 512, 1, 1, shared_bytes, ctx.stream, args);
        if (status == CUDA_SUCCESS) return true;
        g_last_error = "Piper: persistent kernel launch failed with CUDA error " + std::to_string((int)status);
        return false;
    }

    int front_limit = 0;  // the most dynamic shared memory that pp_front can have on this card

    // Shared memory of pp_front for the attention scores of eight phonemes and two tiles of the duration predictor,
    // or 0 when a text is so long that the scores need device memory.
    unsigned int front_shared_bytes(int n) const {
        const int scores = 8 * ((n + 3) / 4 * 4), tiles = 8 * std::max(2 * D, D + 3 * front.bins);
        const int bytes = std::max(scores, tiles) * 4;
        return bytes <= front_limit ? (unsigned int)bytes : 0;
    }

    // ------------------------------------------------------------------
    // Pipeline Stages
    // ------------------------------------------------------------------
    bool launch_front(int n_ids, float length_scale) {
        unsigned int shared = front_shared_bytes(n_ids);
        void* scores = shared ? nullptr : d_scores;
        if (!shared) shared = front_shared_bytes(1);
        void* args[] = { &front, &d_ids, &d_dp_z, &d_dp_dur, &scores, &n_ids, &length_scale };
        return launch_persistent(fn_front, shared, args);
    }

    bool launch_flow(int T_mel, int noise_pairs, float noise_scale) {
        flow.stats = front.stats;
        void* args[] = { &flow, &d_aln_idx, &d_eps_z, &d_dec_h0, &T_mel, &noise_pairs, &noise_scale };
        return launch_persistent(fn_flow, 0, args);
    }

    // HiFi-GAN from the activated output of its first convolution in d_dec_h0. Safe to capture in a CUDA graph.
    void encode_decoder(int T_mel) {
        int cur_T = T_mel;
        for (size_t u = 0; u < dec_ups.size(); ++u) {
            const UpSpec& up = dec_ups[u];
            int T_in = cur_T, C = up.c_out;
            cur_T *= up.stride;
            tfcuda::lt_gemm(ctx, T_in, up.k * C, up.c_in, false, true, CUDA_R_32F, d_dec_h0, up.c_in,
                            CUDA_R_32F, up.w, up.c_in, CUDA_R_32F, d_dec_poly, up.k * C);
            void* overlap[] = { &d_dec_poly, (void*)&up.b, &d_dec_a, &d_dec_h0, &T_in, &cur_T, &C,
                                (void*)&up.k, (void*)&up.stride, (void*)&up.pad, &dec_lrelu_slope };
            launch_rows(fn_overlap, pad32(C), cur_T, overlap);

            // The residual blocks all start from the upsampled values, and their results add up in d_dec_b.
            for (int j = 0; j < dec_n_kernels; ++j) {
                const std::vector<RbStepSpec>& steps = dec_rbs[u * dec_n_kernels + j].steps;
                void* in = d_dec_h0;
                for (size_t i = 0; i < steps.size(); ++i) {
                    const RbStepSpec& step = steps[i];
                    const bool last = i + 1 == steps.size();
                    void *skip = i ? d_dec_rb : d_dec_a, *out = last ? d_dec_b : d_dec_rb;
                    void* next = in == d_dec_h2 ? d_dec_h1 : d_dec_h2;
                    if (step.has_c2) {
                        next = d_dec_h2;
                        launch_conv(in, step.c1_w, step.c1_b, nullptr, nullptr, d_dec_h1, cur_T, C, step.k, step.d1, step.p1, 0);
                        launch_conv(d_dec_h1, step.c2_w, step.c2_b, skip, out, last ? nullptr : next,
                                    cur_T, C, step.k, step.d2, step.p2, last && j);
                    } else {
                        launch_conv(in, step.c1_w, step.c1_b, skip, out, last ? nullptr : next,
                                    cur_T, C, step.k, step.d1, step.p1, last && j);
                    }
                    in = next;
                }
            }

            if (u + 1 < dec_ups.size()) {
                int n = cur_T * C;
                float mean = 1.0f / (float)dec_n_kernels;
                void* activate[] = { &d_dec_b, &d_dec_h0, &n, &mean, &dec_lrelu_slope };
                launch(fn_activate, div_up(n, 256), 1, 256, 1, 0, activate);
            }
        }

        // Fused final stage: Scale(1/n_k) + LeakyReLU(post_slope) + conv_post(C_last->1, k=7) + tanh!
        {
            int pad = dec_conv_post_k / 2;
            float inv_k = 1.0f / (float)dec_n_kernels;
            void* pargs[] = { &d_dec_b, (void*)&dec_conv_post_w, (void*)&dec_conv_post_b, &d_audio_out,
                              &cur_T, &dec_c_last, &dec_conv_post_k, &pad, &inv_k, &dec_post_lrelu_slope };
            launch(fn_conv_post_tanh, div_up(cur_T, 256), 1, 256, 1, 0, pargs);
        }
    }

    template <typename T>
    bool upload(void*& to, const std::vector<T>& from) {
        const size_t bytes = from.size() * sizeof(T);
        return cudaMalloc(&to, std::max<size_t>(bytes, 1)) == cudaSuccess &&
               tfcuda::upload(ctx, to, from.data(), bytes) == cudaSuccess;
    }

    bool load_metadata(const std::string& json_path) {
        std::string txt;
        if (!tfcuda::read_text_file(json_path, txt)) {
            g_last_error = "Cannot read Piper metadata JSON: " + json_path;
            return false;
        }
        JParser p{txt, 0};
        JVal root;
        if (!p.parse_val(root) || root.type != JVal::J_OBJ) {
            g_last_error = "Invalid Piper metadata JSON: " + json_path;
            return false;
        }

        sample_rate          = root.get_int("sample_rate", 22050);
        vocab_size           = root.get_int("vocab_size", 256);
        D                    = root.get_int("hidden_dim", 192);
        front.layers         = root.get_int("n_enc_layers", 6);
        front.heads          = root.get_int("n_heads", 2);
        front.window         = root.get_int("window_size", 4);
        front.ffn_ch         = root.get_int("ffn_ch", 768);
        front.dds_layers     = root.get_int("dp_dds_layers", 3);
        front.n_flows        = root.get_int("dp_n_flows", 3);
        front.bins           = root.get_int("dp_num_bins", 10);
        front.tail_bound     = root.get_float("dp_tail_bound", 5.0f);
        flow.n_blocks        = root.get_int("flow_n_blocks", 4);
        flow.wn_layers       = root.get_int("flow_wn_layers", 4);
        dec_c_init           = root.get_int("dec_c_init", 256);
        dec_n_kernels        = root.get_int("dec_n_kernels", 3);
        dec_c_last           = root.get_int("dec_c_last", 32);
        dec_conv_post_k      = root.get_int("dec_conv_post_k", 7);
        dec_lrelu_slope      = root.get_float("dec_lrelu_slope", 0.1f);
        dec_post_lrelu_slope = root.get_float("dec_post_lrelu_slope", 0.01f);
        hop_length           = root.get_int("hop_length", 256);
        has_speakers         = root.get_bool("has_speakers", false);

        // The persistent kernels have the kernel sizes of every published voice built in.
        const int size = front.heads > 0 ? D / front.heads : 0;
        if (D <= 0 || D > 256 || D % 32 || size * front.heads != D || size % 4 || front.window > 8 || front.ffn_ch % 4 ||
            dec_c_init % 32 || root.get_int("ffn_k", 3) != 3 || root.get_int("flow_wn_k", 5) != 5 ||
            root.get_int("dec_conv_pre_k", 7) != 7 || front.dds_layers < 1 || front.n_flows < 1) {
            g_last_error = "Unsupported Piper layer sizes in " + json_path;
            return false;
        }

        front.emb       = wptr("enc_p.emb");
        front.proj_w    = wptr("enc_p.proj_w");
        front.proj_b    = wptr("enc_p.proj_b");
        front.dp_pre_w  = wptr("dp.pre_w");
        front.dp_pre_b  = wptr("dp.pre_b");
        front.dp_proj_w = wptr("dp.proj_w");
        front.dp_proj_b = wptr("dp.proj_b");
        front.aff_m     = wptr("dp.aff_m");
        front.aff_scale = wptr("dp.aff_scale");

        std::vector<PpEncLayer> encoder;
        for (int i = 0; i < front.layers; ++i) {
            const std::string pf = "enc_p.l" + std::to_string(i) + ".";
            encoder.push_back({
                wptr(pf + "qkv_w"), wptr(pf + "qkv_b"), wptr(pf + "o_w"), wptr(pf + "o_b"),
                wptr(pf + "rel_k"), wptr(pf + "rel_v"),
                wptr(pf + "ln1_w"), wptr(pf + "ln1_b"), wptr(pf + "ln2_w"), wptr(pf + "ln2_b"),
                wptr(pf + "ffn1_w"), wptr(pf + "ffn1_b"), wptr(pf + "ffn2_w"), wptr(pf + "ffn2_b")
            });
        }
        std::vector<PpDdsLayer> separable;
        std::vector<PpDurationFlow> flows;
        for (int f = -1; f < front.n_flows; ++f) {
            const std::string stage = f < 0 ? "dp" : "dp.flow" + std::to_string(f);
            for (int l = 0; l < front.dds_layers; ++l) {
                const std::string pf = stage + ".dds.l" + std::to_string(l) + ".";
                separable.push_back({
                    wptr(pf + "sep_w"), wptr(pf + "sep_b"), wptr(pf + "ln1_w"), wptr(pf + "ln1_b"),
                    wptr(pf + "c1_w"), wptr(pf + "c1_b"), wptr(pf + "ln2_w"), wptr(pf + "ln2_b")
                });
            }
            if (f >= 0) flows.push_back({wptr(stage + ".pre_w"), wptr(stage + ".pre_b"), wptr(stage + ".proj_w"), wptr(stage + ".proj_b")});
        }
        const size_t half = D / 2;
        if (!root.get_bool("fp32_generator", false) && cudaMalloc(&d_wide, 2 * weights.file_size) != cudaSuccess) {
            g_last_error = "Cannot allocate the FP32 weights of Piper";
            return false;
        }
        std::vector<PpFlowBlock> blocks;
        std::vector<PpWaveNetLayer> layers;
        for (int f = 0; f < flow.n_blocks; ++f) {
            const std::string pf = "flow.f" + std::to_string(f) + ".";
            blocks.push_back({wide_ptr(pf + "pre_w", D * half), wptr(pf + "pre_b"), wide_ptr(pf + "post_w", half * D), wptr(pf + "post_b")});
            for (int l = 0; l < flow.wn_layers; ++l) {
                const std::string lp = pf + "l" + std::to_string(l) + ".";
                const size_t rs_rows = l + 1 == flow.wn_layers ? D : 2 * D;
                layers.push_back({wide_ptr(lp + "in_w", 5 * 2 * (size_t)D * D), wptr(lp + "in_b"), wide_ptr(lp + "rs_w", rs_rows * D), wptr(lp + "rs_b")});
            }
        }
        flow.conv_pre_w  = wide_ptr("dec.conv_pre_w", 7 * (size_t)dec_c_init * D);
        flow.conv_pre_b  = wptr("dec.conv_pre_b");
        flow.D           = front.D = D;
        flow.conv_pre_ch = dec_c_init;
        flow.slope       = dec_lrelu_slope;
        if (!upload(front.encoder, encoder) || !upload(front.separable, separable) || !upload(front.flows, flows) ||
            !upload(flow.blocks, blocks) || !upload(flow.layers, layers)) {
            g_last_error = "Cannot allocate the Piper weight tables";
            return false;
        }

        dec_conv_post_w = wptr("dec.conv_post_w");
        dec_conv_post_b = wptr("dec.conv_post_b");

        const JVal* ups_arr = root.get("dec_ups");
        if (!ups_arr || ups_arr->type != JVal::J_ARR) { g_last_error = "Missing dec_ups"; return false; }
        dec_ups.clear();
        for (size_t u = 0; u < ups_arr->arr.size(); ++u) {
            const JVal& d = ups_arr->arr[u];
            std::string pf = "dec.up" + std::to_string(u) + ".";
            UpSpec up{ d.get_int("c_in"), d.get_int("c_out"), d.get_int("k"), d.get_int("stride"), d.get_int("pad"), nullptr, wptr(pf + "b") };
            up.w = wide_ptr(pf + "w", (size_t)up.k * up.c_out * up.c_in);
            dec_ups.push_back(up);
        }

        const JVal* rb_arr = root.get("dec_resblocks");
        if (!rb_arr || rb_arr->type != JVal::J_ARR) { g_last_error = "Missing dec_resblocks"; return false; }
        dec_rbs.clear();
        for (size_t rb = 0; rb < rb_arr->arr.size(); ++rb) {
            const JVal& rd = rb_arr->arr[rb];
            ResBlockSpec spec{};
            const JVal* st_arr = rd.get("steps");
            if (dec_n_kernels < 1 || rb / dec_n_kernels >= dec_ups.size()) { g_last_error = "More Piper residual blocks than stages"; return false; }
            const size_t width = dec_ups[rb / dec_n_kernels].c_out;
            if (st_arr && st_arr->type == JVal::J_ARR) {
                for (size_t j = 0; j < st_arr->arr.size(); ++j) {
                    const JVal& sd = st_arr->arr[j];
                    std::string pf = "dec.rb" + std::to_string(rb) + ".";
                    bool hc2 = sd.get_bool("has_c2", false);
                    RbStepSpec s{};
                    s.k = sd.get_int("k");
                    s.d1 = sd.get_int("d1"); s.p1 = sd.get_int("p1");
                    s.d2 = sd.get_int("d2"); s.p2 = sd.get_int("p2");
                    s.has_c2 = hc2;
                    s.c1_w = wide_ptr(pf + "c1_" + std::to_string(j) + ".w", s.k * width * pad32((int)width));
                    s.c1_b = wptr(pf + "c1_" + std::to_string(j) + ".b");
                    if (hc2) {
                        s.c2_w = wide_ptr(pf + "c2_" + std::to_string(j) + ".w", s.k * width * pad32((int)width));
                        s.c2_b = wptr(pf + "c2_" + std::to_string(j) + ".b");
                    }
                    spec.steps.push_back(s);
                }
            }
            dec_rbs.push_back(std::move(spec));
        }
        return true;
    }

    bool init(const char* common_cuh, const char* piper_cuh, const char* tfw_path) {
        if (!tfw_path || !tfw_path[0]) { g_last_error = "Invalid .tfw path"; return false; }
        std::string p_common = (common_cuh && common_cuh[0])
            ? std::string(common_cuh)
            : tfcuda::resolve_shader_path("tf_cuda_common.cuh", "piper");
        std::string p_piper = (piper_cuh && piper_cuh[0])
            ? std::string(piper_cuh)
            : tfcuda::resolve_shader_path("tf_piper_cuda.cuh", "piper");
        if (p_common.empty() || p_piper.empty()) {
            g_last_error = "Failed to resolve Piper CUDA shader paths";
            return false;
        }
        if (!tfcuda::init_context(ctx, 0, 32)) { g_last_error = ctx.last_error; return false; }

        if (!tfcuda::load_tfw_weights(ctx, tfw_path, weights, false)) {
            g_last_error = ctx.last_error;
            return false;
        }
        if (!load_metadata(std::string(tfw_path) + ".json")) return false;

        std::string s_common, s_piper;
        if (!tfcuda::read_text_file(p_common, s_common) ||
            !tfcuda::read_text_file(p_piper, s_piper)) {
            g_last_error = "Failed to read CUDA kernel source headers (.cuh)";
            return false;
        }
        auto strip_po = [](std::string s) {
            const std::string tok = "#pragma once";
            size_t p = 0;
            while ((p = s.find(tok, p)) != std::string::npos) s.replace(p, tok.size(), "// pragma once");
            return s;
        };
        std::string full_src = strip_po(s_common) + "\n" + strip_po(s_piper);

        // Compile WITHOUT --use_fast_math for strict IEEE FP32 RQS spline & WaveNet accuracy!
        mod = tfcuda::compile_or_load_module(
            ctx, "tf_piper_cuda", full_src, {"-DTF_CUDA_STRICT_IEEE=1", "--no-fast-math"}, false);
        if (!mod) { g_last_error = ctx.last_error; return false; }

        auto gk = [&](const char* name) -> CUfunction {
            CUfunction fn = tfcuda::get_kernel(ctx, mod, name);
            if (!fn) g_last_error = ctx.last_error;
            return fn;
        };
        CUfunction fn_widen = gk("pp_widen");
        fn_conv            = gk("pp_conv");
        fn_overlap         = gk("pp_overlap");
        fn_activate        = gk("pp_activate");

        fn_front           = gk("pp_front");
        fn_flow            = gk("pp_flow");
        fn_conv_post_tanh  = gk("pp_conv_post_tanh_f32");

        if (!fn_widen || !fn_conv || !fn_overlap || !fn_activate || !fn_front || !fn_flow || !fn_conv_post_tanh) return false;
        for (Narrow& t : narrow) {
            void* args[] = { &t.from, &t.to, &t.n };
            launch(fn_widen, div_up(t.n, 256), 1, 256, 1, 0, args);
        }

        // A T4 has 64 KB per block for the static and the dynamic part together.
        int fixed = 0;
        cuFuncGetAttribute(&fixed, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn_front);
        front_limit = std::min(65536, ctx.max_smem_optin - fixed);
        if (!tfcuda::set_kernel_max_smem(ctx, fn_front, front_limit)) { g_last_error = ctx.last_error; return false; }

        if (const char* eg = std::getenv("TF_PP_NO_GRAPHS")) {
            if (eg[0] == '1') enable_graphs = false;
        }

        if (cudaMalloc(&d_arrived, 4) != cudaSuccess ||
            cudaMemsetAsync(d_arrived, 0, 4, ctx.stream) != cudaSuccess) {
            g_last_error = "Piper: device allocation failed";
            return false;
        }
        front.arrived = flow.arrived = d_arrived;

        if (!ensure_ph_buffers(256)) return false;
        if (!ensure_mel_buffers(256)) return false;
        return true;
    }

    // Waits for a stage. The helpers above check no launch: a failed one shows up here, and may be missing in a graph.
    bool finished(const char* stage) {
        const cudaError_t ce = tfcuda::synchronize(ctx);
        if (ce == cudaSuccess) return true;
        g_last_error = std::string("Piper ") + stage + " failed: " + cudaGetErrorString(ce);
        tfcuda::graph_clear(ctx);
        warmed_graphs.clear();
        return false;
    }

    int synthesize(
        const int* phoneme_ids, int n_ids,
        float noise_scale, float length_scale, float noise_w,
        int /*speaker_id*/, uint64_t seed, int /*lpc*/,
        const float* ext_dp_noise, const float* ext_z_noise,
        float* out_audio, int max_audio,
        int* out_durations,
        double* out_ms_enc_dp, double* out_ms_flow, double* out_ms_dec)
    {
        if (n_ids <= 0) { last_n_samples = 0; return 0; }
        if (!phoneme_ids) { g_last_error = "phoneme_ids is null"; return -1; }
        for (int i = 0; i < n_ids; ++i) {
            if (phoneme_ids[i] < 0 || phoneme_ids[i] >= vocab_size) {
                g_last_error = "phoneme id out of range [0, vocab_size) at index " + std::to_string(i);
                return -1;
            }
        }
        using clk = std::chrono::steady_clock;

        if (!ensure_ph_buffers(n_ids)) return -1;

        // Noise of the duration predictor, with the Flip that follows its last flow already applied
        std::mt19937_64 rng(seed == 0 ? std::random_device{}() : seed);
        std::normal_distribution<float> norm(0.0f, 1.0f);
        if (ext_dp_noise) {
            for (int t = 0; t < n_ids; ++t) {
                h_dp_z[t]         = ext_dp_noise[n_ids + t] * noise_w;
                h_dp_z[n_ids + t] = ext_dp_noise[t]         * noise_w;
            }
        } else if (noise_w == 0.0f) {
            std::memset(h_dp_z, 0, (size_t)2 * n_ids * sizeof(float));
        } else {
            for (int t = 0; t < n_ids; ++t) {
                float r0 = norm(rng) * noise_w;
                float r1 = norm(rng) * noise_w;
                h_dp_z[t]         = r1;
                h_dp_z[n_ids + t] = r0;
            }
        }

        auto t0 = clk::now();
        cudaMemcpyAsync(d_ids, phoneme_ids, (size_t)n_ids * sizeof(int), cudaMemcpyHostToDevice, ctx.stream);
        cudaMemcpyAsync(d_dp_z, h_dp_z, (size_t)2 * n_ids * sizeof(float), cudaMemcpyHostToDevice, ctx.stream);
        if (!launch_front(n_ids, length_scale)) return -2;
        cudaMemcpyAsync(h_dp_dur, d_dp_dur, (size_t)n_ids * sizeof(int), cudaMemcpyDeviceToHost, ctx.stream);
        // The number of frames is not known yet, but the noise is one long sequence: draw it while the GPU works.
        const bool draw_noise = !ext_z_noise && noise_scale != 0.0f;
        size_t drawn = 0;
        while (draw_noise && drawn < (size_t)cap_mel * D && cudaStreamQuery(ctx.stream) == cudaErrorNotReady) {
            draw_pairs(rng, h_eps_z + drawn, 512);
            drawn += 1024;
        }
        if (!finished("stage12")) return -2;
        auto t1 = clk::now();

        int T_mel = 0;
        for (int i = 0; i < n_ids; ++i) {
            int d = h_dp_dur[i];
            if (out_durations) out_durations[i] = d;
            T_mel += d;
        }
        if (T_mel < 1) T_mel = 1;
        std::vector<float> early;
        if (T_mel > cap_mel) early.assign(h_eps_z, h_eps_z + drawn);
        if (!ensure_mel_buffers(T_mel)) return -3;
        std::copy(early.begin(), early.end(), h_eps_z);

        int pos = 0;
        for (int i = 0; i < n_ids && pos < T_mel; ++i) {
            for (int k = 0; k < h_dp_dur[i] && pos < T_mel; ++k) {
                h_aln_idx[pos++] = i;
            }
        }
        while (pos < T_mel) h_aln_idx[pos++] = n_ids - 1;

        const size_t n_noise = (size_t)T_mel * D;
        if (ext_z_noise) std::memcpy(h_eps_z, ext_z_noise, n_noise * sizeof(float));
        else if (draw_noise && drawn < n_noise) draw_pairs(rng, h_eps_z + drawn, (n_noise - drawn) / 2);

        auto t2 = clk::now();
        cudaMemcpyAsync(d_aln_idx, h_aln_idx, (size_t)T_mel * sizeof(int), cudaMemcpyHostToDevice, ctx.stream);
        if (noise_scale != 0.0f || ext_z_noise) {
            cudaMemcpyAsync(d_eps_z, h_eps_z, (size_t)T_mel * D * sizeof(float), cudaMemcpyHostToDevice, ctx.stream);
        }
        if (!launch_flow(T_mel, draw_noise ? 1 : 0, noise_scale)) return -4;

        // HiFi-GAN vocoder (with CUDA Graph replay!)
        uint64_t key2 = (2ULL << 56) | (uint64_t)T_mel;
        if (enable_graphs && tfcuda::graph_has(ctx, key2)) {
            tfcuda::graph_launch(ctx, key2);
        } else if (enable_graphs && warmed_graphs.count(key2)) {
            if (ctx.graph_cache.size() >= 48) { tfcuda::graph_clear(ctx); warmed_graphs.clear(); }
            if (tfcuda::graph_begin_capture(ctx)) {
                encode_decoder(T_mel);
                if (tfcuda::graph_end_capture(ctx, key2)) {
                    tfcuda::graph_launch(ctx, key2);
                } else {
                    encode_decoder(T_mel);
                }
            } else {
                encode_decoder(T_mel);
            }
        } else {
            encode_decoder(T_mel);
            if (enable_graphs) warmed_graphs.insert(key2);
        }

        int cur_T = T_mel * hop_length;
        cudaMemcpyAsync(h_audio_out, d_audio_out, (size_t)cur_T * sizeof(float), cudaMemcpyDeviceToHost, ctx.stream);
        if (!finished("stage34")) return -4;
        auto t3 = clk::now();

        last_n_samples = cur_T;
        if (out_audio && max_audio > 0) {
            int n_copy = std::min(cur_T, max_audio);
            std::memcpy(out_audio, h_audio_out, (size_t)n_copy * sizeof(float));
        }
        if (out_ms_enc_dp) *out_ms_enc_dp = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (out_ms_flow)   *out_ms_flow   = 0.0; // counted with the decoder
        if (out_ms_dec)    *out_ms_dec    = std::chrono::duration<double, std::milli>(t3 - t2).count();
        tfcuda::flush_autotune_cache(ctx);
        return cur_T;
    }
};

} // namespace

extern "C" {

const char* tf_pp_last_error() {
    return g_last_error.c_str();
}

void tf_pp_destroy(void* handle);
void* tf_pp_create(const char* common_cuh, const char* /* conv1d_cuh */, const char* piper_cuh, const char* tfw_path) {
    auto* eng = new PiperCudaEngine();
    if (!eng->init(common_cuh, piper_cuh, tfw_path)) {
        eng->free_all();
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

void tf_pp_destroy(void* handle) {
    if (!handle) return;
    auto* eng = static_cast<PiperCudaEngine*>(handle);
    eng->free_all();
    delete eng;
}

const char* tf_pp_device_name(void* handle) {
    if (!handle) return "";
    return static_cast<PiperCudaEngine*>(handle)->ctx.device_name.c_str();
}

const char* tf_pp_cubin_path(void* handle) {
    if (!handle) return "";
    return static_cast<PiperCudaEngine*>(handle)->ctx.last_cubin_path.c_str();
}

int tf_pp_sample_rate(void* handle) { return handle ? static_cast<PiperCudaEngine*>(handle)->sample_rate : 0; }
int tf_pp_hop_length(void* handle)  { return handle ? static_cast<PiperCudaEngine*>(handle)->hop_length : 0; }
const float* tf_pp_audio_ptr(void* handle) {
    return handle ? static_cast<PiperCudaEngine*>(handle)->h_audio_out : nullptr;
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
    TFCUDA_GUARD_CALL(static_cast<PiperCudaEngine*>(handle), g_last_error, -1)
    return static_cast<PiperCudaEngine*>(handle)->synthesize(
        phoneme_ids, n_ids, noise_scale, length_scale, noise_w,
        speaker_id, seed, lpc, ext_dp_noise, ext_z_noise,
        out_audio, max_audio, out_durations,
        out_ms_enc_dp, out_ms_flow, out_ms_dec);
}

} // extern "C"
