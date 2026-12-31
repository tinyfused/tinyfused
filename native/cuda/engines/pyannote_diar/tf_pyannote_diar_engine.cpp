// SPDX-License-Identifier: MIT
// tinyfused bare-CUDA pyannote speaker diarization engine (tf_pyannote_diar_engine.cpp).
//
// One handle runs one of the two neural stages of pyannote/speaker-diarization-3.1:
//   family "pyannet"            -> tf_pd_segment_f32: SincNet + 4-layer BiLSTM + powerset head
//   family "wespeaker_resnet34" -> tf_pd_embed_f32:   Kaldi fbank + ResNet34 + weighted TSTP + seg_1
// Kernels live in tf_pyannote_diar_cuda.cuh (NVRTC). Every forward runs on ctx.stream and,
// in MODE_GRAPH, is captured once per shape key (family, B, N, S, Fw, has_w, stage) and
// replayed from the graph cache. Inputs are staged into fixed device buffers outside the
// graph; any workspace growth clears the cache so no graph keeps a stale pointer.
#include "tf_cuda_core.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static thread_local std::string g_last_error;

constexpr int FAMILY_PYANNET = 0;
constexpr int FAMILY_WESPEAKER = 1;
constexpr int MODE_GRAPH = 0;
constexpr int MODE_EAGER = 1;
constexpr int STAGE_OUTPUT = 0;
constexpr int STAGE_FEATURES = 1;   // SincNet output [B, F, 64] / raw fbank [B, T, 80]
constexpr int STAGE_LSTM = 2;       // BiLSTM output [B, F, 256] (segmentation only)

constexpr int SINC_C = 80;
constexpr int SINC_K = 251;
constexpr int SINC_KP = 256;
constexpr int SINC_S = 10;
constexpr int CONV_CP = 64;
constexpr int HID = 128;
constexpr int GATES = 4 * HID;
constexpr int MELS = 80;
constexpr int FRAME = 400;
constexpr int SHIFT = 160;
constexpr int M_CH = 32;
constexpr int EMB = 256;
constexpr int STATS = 5120;
constexpr int POOL_TMAX = 2048;
constexpr int MAX_SPEAKERS = 64;
constexpr size_t MAX_SAMPLES = (size_t)1 << 24;
// Per-buffer activation budget for one embedding pass (three rotating FP32 buffers); a
// larger call runs as several passes. 10 s chunks fit 37 per pass.
constexpr size_t ACT_BUDGET = (size_t)384 << 20;
constexpr size_t GRAPH_CACHE_MAX = 32;

struct Config {
    int family = -1;
    int sample_rate = 0;
    int chunk_samples = 0;
    int sinc_filters = 0, sinc_kernel_padded = 0, sinc_stride = 0, conv_channels_padded = 0;
    int lstm_layers = 0, lstm_hidden = 0, linear_hidden = 0;
    int num_classes = 0, num_speakers = 0, max_speakers_per_frame = 0;
    float inorm_eps = 1e-5f, leaky_slope = 0.01f;
    int frame_length = 0, frame_shift = 0, n_fft = 0, num_mel_bins = 0;
    float preemphasis = 0.97f, waveform_scale = 32768.0f, log_floor = 1.1920928955078125e-07f;
    int m_channels = 0, stats_dim = 0, embed_dim = 0, min_num_samples = 400;
    std::vector<int> num_blocks;
};

}  // namespace

extern "C" {
// Mirrors _PyannoteDiarInfo in the Python bindings (and the Metal engine's struct).
struct PyannoteDiarInfo {
    int32_t family;
    int32_t sample_rate;
    int32_t chunk_samples;
    int32_t num_frames;
    int32_t num_classes;
    int32_t num_speakers;
    int32_t max_speakers_per_frame;
    int32_t lstm_layers;
    int32_t lstm_kreg;
    int32_t embed_dim;
    int32_t min_num_samples;
    int32_t feat_dim;
    int32_t has_half;  // whether this card runs the FP16 form of the speaker network
};
}

namespace {

struct PdConvArgs {
    int B, H, W, Ho, Wo, Cin, Cout, ksize, stride, pad, act;
    float slope;
    int planar;
};
// TfWinograd in tf_cuda_winograd.cuh, and the tiles (all in one row) and threads of a pd_winograd block.
struct TfWinograd {
    int B, H, W, Cin, Cout;
};
constexpr int WINO_TILES = 16, WINO_THREADS = 352;
// The block sizes of PdAlong in tf_pyannote_diar_cuda.cuh, from large to small. time is what a core needs for a block, in
// proportion, measured where all cores work.
struct Along {
    int rows, cout, time;
    const char* name;
    int threads() const { return 128 * (rows / 5) * (cout / 32); }
    int shared() const { return 32 * ((rows + 2) * (34 + 4 * 16) + 2 * 12 * cout); }  // bytes
};
constexpr int ALONGS = 4, ALONG_TURING = 2;
constexpr Along ALONG[ALONGS] = {
    {10, 64, 28, "pd_along_10x64"}, {5, 64, 16, "pd_along_5x64"}, {10, 32, 19, "pd_along_10x32"}, {5, 32, 10, "pd_along_5x32"}};
// Clips of less than a second run in FP32. They have so few frames that the errors of FP16 do not average out, and
// take a tenth of the work or less.
constexpr int HALF_MIN_SAMPLES = 16000;
struct PdHalfArgs {
    int B, H, W, C, plain;
};
struct PdStillBlock {
    const float *w1, *b1, *w2, *b2, *ws, *bs;
    int cin, cout, stride, plain;
};
// PD_ROWS and PD_SLOT, and where in the centres of a clip block i has f(c) and -c of its two convolutions.
constexpr int ROWS = 2560, SLOT = ROWS / 2 + 16 * 3 * ROWS;
constexpr int centre_at(int i) { return ROWS / 2 + i * 3 * ROWS; }
constexpr int STILL1 = 0, LESS1 = ROWS, STILL2 = ROWS * 3 / 2, LESS2 = ROWS * 5 / 2;

static bool parse_manifest(
    const std::string& json_path,
    Config& cfg,
    std::unordered_map<std::string, uint64_t>& offsets,
    std::unordered_map<std::string, size_t>& sizes,
    std::string& err)
{
    using tfcuda::JsonVal;
    JsonVal root;
    if (!tfcuda::parse_json_file(json_path, root, err)) return false;
    if (root.type != JsonVal::J_OBJ) {
        err = "Invalid JSON in manifest: " + json_path;
        return false;
    }
    const JsonVal* c = root.get("config");
    const JsonVal* t = root.get("offsets");
    if (!c || c->type != JsonVal::J_OBJ || !t || t->type != JsonVal::J_OBJ) {
        err = "Manifest missing config or offsets table";
        return false;
    }
    if (root.get_str("format") != "tfw_pyannote_diar") {
        err = "Manifest format is not tfw_pyannote_diar";
        return false;
    }
    const std::string fam = c->get_str("family");
    if (fam == "pyannet") {
        cfg.family = FAMILY_PYANNET;
    } else if (fam == "wespeaker_resnet34") {
        cfg.family = FAMILY_WESPEAKER;
    } else {
        err = fam.empty() ? "Manifest config missing family" : "Unsupported pyannote_diar family: " + fam;
        return false;
    }
    cfg.sample_rate = c->get_int("sample_rate", 0);
    if (cfg.family == FAMILY_PYANNET) {
        cfg.chunk_samples = c->get_int("chunk_samples", 0);
        cfg.sinc_filters = c->get_int("sinc_filters", 0);
        cfg.sinc_kernel_padded = c->get_int("sinc_kernel_padded", 0);
        cfg.sinc_stride = c->get_int("sinc_stride", 0);
        cfg.conv_channels_padded = c->get_int("conv_channels_padded", 0);
        cfg.lstm_layers = c->get_int("lstm_layers", 0);
        cfg.lstm_hidden = c->get_int("lstm_hidden", 0);
        cfg.linear_hidden = c->get_int("linear_hidden", 0);
        cfg.num_classes = c->get_int("num_classes", 0);
        cfg.num_speakers = c->get_int("num_speakers", 0);
        cfg.max_speakers_per_frame = c->get_int("max_speakers_per_frame", 0);
        cfg.inorm_eps = c->get_float("inorm_eps", 1e-5f);
        cfg.leaky_slope = c->get_float("leaky_slope", 0.01f);
    } else {
        cfg.frame_length = c->get_int("frame_length", 0);
        cfg.frame_shift = c->get_int("frame_shift", 0);
        cfg.n_fft = c->get_int("n_fft", 0);
        cfg.num_mel_bins = c->get_int("num_mel_bins", 0);
        cfg.preemphasis = c->get_float("preemphasis", 0.97f);
        cfg.waveform_scale = c->get_float("waveform_scale", 32768.0f);
        cfg.log_floor = c->get_float("log_floor", 1.1920928955078125e-07f);
        cfg.m_channels = c->get_int("m_channels", 0);
        cfg.stats_dim = c->get_int("stats_dim", 0);
        cfg.embed_dim = c->get_int("embed_dim", 0);
        cfg.min_num_samples = c->get_int("min_num_samples", 400);
        const JsonVal* nb = c->get("num_blocks");
        if (nb && nb->type == JsonVal::J_ARR) {
            for (const JsonVal& v : nb->aval) {
                if (v.type == JsonVal::J_NUM) cfg.num_blocks.push_back(v.as_int());
            }
        }
    }
    for (const auto& kv : t->oval) {
        const JsonVal& v = *kv.second;
        if (v.type != JsonVal::J_NUM || !v.is_int || v.ival < 0) {
            err = "Malformed offsets entry in manifest";
            return false;
        }
        offsets[kv.first] = (uint64_t)v.ival;
    }
    // Byte size of every tensor from its declared shape and dtype; bind_* demands an exact
    // match so a file packed with another layout (FP16 conv weights) fails here.
    const JsonVal* shapes = root.get("shapes");
    const JsonVal* dtypes = root.get("dtypes");
    if (!shapes || shapes->type != JsonVal::J_OBJ || !dtypes || dtypes->type != JsonVal::J_OBJ) {
        err = "Manifest missing shapes or dtypes table";
        return false;
    }
    for (const auto& kv : shapes->oval) {
        const JsonVal& dims = *kv.second;
        const JsonVal* dt = dtypes->get(kv.first);
        if (dims.type != JsonVal::J_ARR || !dt || dt->type != JsonVal::J_STR) {
            err = "Malformed shapes or dtypes entry in manifest";
            return false;
        }
        size_t n = dt->sval == "float32" || dt->sval == "int32" ? 4 : dt->sval == "float16" ? 2 : 0;
        for (const JsonVal& d : dims.aval) {
            if (d.type != JsonVal::J_NUM || !d.is_int || d.ival < 0 ||
                __builtin_mul_overflow(n, (size_t)d.ival, &n)) {
                err = "Malformed shapes entry in manifest";
                return false;
            }
        }
        sizes[kv.first] = n;
    }
    return true;
}

static bool config_supported(const Config& c, std::string& err) {
    if (c.sample_rate != 16000) {
        err = "pyannote_diar requires 16 kHz weights";
        return false;
    }
    if (c.family == FAMILY_PYANNET) {
        if (c.sinc_filters != SINC_C || c.sinc_kernel_padded != SINC_KP || c.sinc_stride != SINC_S ||
            c.conv_channels_padded != CONV_CP || c.lstm_hidden != HID || c.linear_hidden != HID ||
            c.lstm_layers < 1 || c.lstm_layers > 8 || c.num_classes < 2 || c.num_classes > 8 ||
            c.chunk_samples < 2000 || (size_t)c.chunk_samples > MAX_SAMPLES) {
            err = "Unsupported PyanNet config (needs 80 sinc filters, stride 10, 64-padded conv, H=128, <= 8 classes)";
            return false;
        }
        return true;
    }
    const std::vector<int> blocks = {3, 4, 6, 3};
    if (c.frame_length != FRAME || c.frame_shift != SHIFT || c.n_fft != 512 || c.num_mel_bins != MELS ||
        c.m_channels != M_CH || c.num_blocks != blocks || c.stats_dim != STATS || c.embed_dim != EMB ||
        c.min_num_samples < FRAME) {
        err = "Unsupported WeSpeaker config (needs 80-bin 400/160 fbank, ResNet34 m_channels=32, 256-d seg_1)";
        return false;
    }
    return true;
}

struct SegDims {
    int T0p = 0, T1p = 0, F = 0;
};

static SegDims seg_dims(int N) {
    SegDims d;
    if (N < SINC_K) return d;
    const int t0 = (N - SINC_K) / SINC_S + 1;
    d.T0p = t0 / 3;
    const int t1 = d.T0p - 4;
    d.T1p = t1 > 0 ? t1 / 3 : 0;
    const int t2 = d.T1p - 4;
    d.F = t2 > 0 ? t2 / 3 : 0;
    return d;
}

static int fbank_frames(int N) { return N < FRAME ? 0 : 1 + (N - FRAME) / SHIFT; }

static int halve(int n) { return (n - 1) / 2 + 1; }

// FP32 stage-1 activation bytes per waveform ([80, T, 32] plus slack for odd widths).
static size_t act_item_bytes(int T, bool half) { return (size_t)MELS * (size_t)(T + 8) * M_CH * (half ? 2 : 4); }

// torch.nn.functional.interpolate(mode="nearest") source index, IEEE float32 arithmetic.
static void nearest_index(int n_in, int n_out, std::vector<int>& idx) {
    idx.resize((size_t)n_out);
    const float scale = (float)n_in / (float)n_out;
    for (int i = 0; i < n_out; ++i) {
        int s = (int)((float)i * scale);
        idx[(size_t)i] = std::min(s, n_in - 1);
    }
}

struct DevBuf {
    void* p = nullptr;
    size_t cap = 0;
};

struct BlockOffs {
    int cin = 0, cout = 0, stride = 1;
    bool has_short = false;
    uint64_t c1w = 0, c1b = 0, c2w = 0, c2b = 0, sw = 0, sb = 0;
    const float *g1 = nullptr, *g2 = nullptr;  // Winograd weights, if the convolution has stride 1
    // FP16 weights of the convolutions with stride 1, of the first one with stride 2 and of the shortcut
    const void *a1 = nullptr, *a2 = nullptr, *h1 = nullptr, *hs = nullptr;
};

// Instead of a stream of the caller: audio, masks and results may lie in host memory, so a call ends when the results are there.
constexpr long long NO_STREAM = -1;

struct Engine {
    tfcuda::Context ctx;
    Config cfg;
    std::unordered_map<std::string, uint64_t> offsets;
    std::unordered_map<std::string, size_t> sizes;
    tfcuda::DeviceWeights weights;
    CUmodule mod = nullptr;
    mutable std::string missing_key, bounds_err;

    CUfunction k_wav_stats = nullptr, k_sinc = nullptr, k_chan_stats = nullptr, k_conv5 = nullptr,
               k_norm = nullptr, k_linear_pairs = nullptr, k_linear_pairs_weights = nullptr, k_lstm[2] = {}, k_lstm_pairs = nullptr, k_cls = nullptr, k_fbank = nullptr,
               k_fbank_mean = nullptr, k_stem = nullptr, k_conv64 = nullptr, k_conv32 = nullptr, k_linear = nullptr,
               k_tstp = nullptr, k_long_linear = nullptr, k_transpose = nullptr, k_winograd = nullptr, k_winograd_weights = nullptr,
               k_along[ALONGS] = {}, k_along_weights = nullptr,
               k_stem_half = nullptr, k_conv_half = nullptr,
               k_conv_half_weights = nullptr, k_tstp_half = nullptr, k_still = nullptr, k_still_weights = nullptr;

    // PyanNet
    float wn_w = 1.0f, wn_b = 0.0f;
    uint64_t o_filters = 0, o_norm[3] = {0, 0, 0}, o_cw[2] = {0, 0}, o_cb[2] = {0, 0};
    std::vector<uint64_t> o_wih, o_bias, o_whh;
    uint64_t o_l0w = 0, o_l0b = 0, o_l1w = 0, o_l1b = 0, o_cls_w = 0, o_cls_b = 0;
    // WeSpeaker
    uint64_t o_window = 0, o_mel = 0, o_mel_range = 0, o_twiddle = 0, o_stem_w = 0, o_stem_b = 0;
    uint64_t o_seg1_w = 0, o_seg1_b = 0;
    std::vector<BlockOffs> blocks;

    // Linear weights transposed to [K, N] once at create (the GEMM reads Wt[k, n]).
    float* d_slab = nullptr;
    size_t slab_bytes = 0;
    std::vector<const float*> wih_t;
    const float* lin0_t = nullptr;
    const float* lin1_t = nullptr;
    const float* seg1_t = nullptr;
    float* d_winograd = nullptr;
    float* d_sinc = nullptr;
    // Once a caller has asked for the FP16 form: its weights, and those of pd_still with the list of its blocks.
    void* d_half = nullptr;
    void* d_still = nullptr;
    const PdStillBlock* still_blocks = nullptr;
    bool centred = false;  // slot 0 of b_centre is filled

    DevBuf b_wav, b_wstats, b_parts, b_y0, b_st0, b_y1, b_st1, b_y2, b_st2, b_x, b_gx, b_swap, b_turns, b_swap_pairs, b_turns_pairs, b_lstm[2], b_head0, b_head1,
        b_out, b_fb, b_fmean, b_act[3], b_mask, b_widx, b_stats, b_centre, b_slot;
    bool grew = false;
    cudaEvent_t ev_caller = nullptr, ev_done = nullptr;

    ~Engine() {
        if (ctx.cu_ctx) cudaSetDevice(ctx.device_id);
        if (ctx.stream) cudaStreamSynchronize(ctx.stream);  // the last call may have returned before the card was done
        if (ev_caller) cudaEventDestroy(ev_caller);
        if (ev_done) cudaEventDestroy(ev_done);
        tfcuda::graph_clear(ctx);
        for (DevBuf* b : {&b_wav, &b_wstats, &b_parts, &b_y0, &b_st0, &b_y1, &b_st1, &b_y2, &b_st2, &b_x, &b_gx,
                          &b_swap, &b_turns, &b_swap_pairs, &b_turns_pairs, &b_lstm[0], &b_lstm[1], &b_head0, &b_head1, &b_out, &b_fb, &b_fmean, &b_act[0],
                          &b_act[1], &b_act[2], &b_mask, &b_widx, &b_stats, &b_centre, &b_slot}) {
            if (b->p) cudaFree(b->p);
        }
        if (d_slab) cudaFree(d_slab);
        if (d_winograd) cudaFree(d_winograd);
        if (d_sinc) cudaFree(d_sinc);
        if (d_half) cudaFree(d_half);
        if (d_still) cudaFree(d_still);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    template <class T = float>
    T* ensure(DevBuf& b, size_t bytes) {
        const size_t need = std::max<size_t>((bytes + 255) & ~(size_t)255, 256);
        if (b.cap < need) {
            cudaStreamSynchronize(ctx.stream);  // the call before may still use this buffer and the graphs
            if (b.p) cudaFree(b.p);
            b.p = nullptr;
            b.cap = 0;
            if (cudaMalloc(&b.p, need) != cudaSuccess) {
                cudaGetLastError();
                b.p = nullptr;
                return nullptr;
            }
            b.cap = need;
            grew = true;
        }
        return static_cast<T*>(b.p);
    }

    uint64_t req(const std::string& k, size_t nbytes) const {
        const uint64_t off = tfcuda::tfw_require(offsets, k, missing_key);
        if (!missing_key.empty()) return 0;
        auto it = sizes.find(k);
        if (it == sizes.end() || it->second != nbytes) {
            if (bounds_err.empty()) {
                bounds_err = "Tensor '" + k + "' is " +
                             (it == sizes.end() ? std::string("unsized") : std::to_string(it->second) + " bytes") +
                             " in the manifest; the engine reads " + std::to_string(nbytes);
            }
            return 0;
        }
        if (!weights.range_ok(off, nbytes)) {
            if (bounds_err.empty()) bounds_err = "Tensor '" + k + "' exceeds the uploaded .tfw size";
            return 0;
        }
        return off;
    }

    const float* w(uint64_t off) const { return reinterpret_cast<const float*>(weights.d_ptr + off); }

    bool launch(CUfunction fn, unsigned gx, unsigned gy, unsigned bx, void** args) {
        if (gx == 0 || gy == 0) return true;
        if (gy > 65535u) {
            ctx.last_error = "pyannote_diar launch grid exceeds 65535 rows";
            return false;
        }
        return tfcuda::launch_kernel(ctx, fn, gx, gy, 1, bx, 1, 1, 0, args);
    }

    bool gemm(const float* A, const float* Wt, const float* bias, float* Y, int M, int N, int K, int act) {
        float slope = cfg.leaky_slope;
        void* args[] = {&A, &Wt, &bias, &Y, &M, &N, &K, &act, &slope};
        const bool pairs = cfg.family == FAMILY_PYANNET;
        return launch(pairs ? k_linear_pairs : k_linear, (unsigned)(N / (pairs ? 128 : 64)), (unsigned)((M + 127) / 128), 256, args);
    }

    bool conv_launch(const float* X, const float* Wt, const float* bias, const float* R, float* Y,
                     const PdConvArgs& p) {
        const int M = p.B * p.Ho * p.Wo;
        const bool wide = p.Cout % 64 == 0;
        void* args[] = {&X, &Wt, &bias, &R, &Y, const_cast<PdConvArgs*>(&p)};
        return launch(wide ? k_conv64 : k_conv32, (unsigned)(p.Cout / (wide ? 64 : 32)),
                      (unsigned)((M + 127) / 128), 256, args);
    }

    bool load_kernels() {
        auto gk = [&](const char* n) { return tfcuda::get_kernel(ctx, mod, n); };
        k_conv64 = gk("pd_conv_128x64");
        k_conv32 = gk("pd_conv_128x32");
        k_transpose = gk("pd_transpose");
        k_linear = gk("pd_linear");
        if (cfg.family == FAMILY_PYANNET) {
            k_wav_stats = gk("pd_wav_stats");
            k_sinc = gk("pd_sinc_conv_pool");
            k_chan_stats = gk("pd_chan_stats");
            k_conv5 = gk("pd_conv5_pool");
            k_norm = gk("pd_norm_lrelu");
            k_linear_pairs = gk("pd_linear_pairs");
            k_linear_pairs_weights = gk("pd_linear_pairs_weights");
            k_lstm[0] = gk("pd_lstm_1");
            k_lstm[1] = gk("pd_lstm_2");
            k_lstm_pairs = gk("pd_lstm_pairs");
            k_cls = gk("pd_cls_logsoftmax");
            return k_conv64 && k_conv32 && k_transpose && k_linear && k_wav_stats && k_sinc && k_chan_stats && k_conv5 &&
                   k_norm && k_linear_pairs && k_linear_pairs_weights && k_lstm[0] && k_lstm[1] && k_lstm_pairs && k_cls;
        }
        k_fbank = gk("pd_fbank");
        k_fbank_mean = gk("pd_fbank_mean");
        k_stem = gk("pd_stem_conv");
        k_tstp = gk("pd_tstp_stats");
        k_long_linear = gk("pd_long_linear");
        k_winograd = gk("pd_winograd");
        k_winograd_weights = gk("pd_winograd_weights");
        k_stem_half = gk("pd_stem_conv_half");
        for (int i = 0; i < ALONGS; ++i)
            if (has_along(i) && !(k_along[i] = gk(ALONG[i].name))) return false;
        if (!(k_along_weights = gk("pd_along_weights"))) return false;
        k_conv_half = gk("pd_conv_half");
        k_conv_half_weights = gk("pd_conv_half_weights");
        k_tstp_half = gk("pd_tstp_stats_half");
        k_still = gk("pd_still");
        k_still_weights = gk("pd_still_weights");
        return k_conv64 && k_conv32 && k_transpose && k_linear && k_fbank && k_fbank_mean && k_stem && k_tstp && k_long_linear && k_winograd &&
               k_winograd_weights && k_stem_half && k_conv_half &&
               k_conv_half_weights && k_tstp_half && k_still && k_still_weights;
    }

    std::vector<std::pair<const char*, CUfunction>> own_kernels() const {
        std::vector<std::pair<const char*, CUfunction>> v = {
            {"pd_conv_128x64", k_conv64}, {"pd_conv_128x32", k_conv32}, {"pd_transpose", k_transpose}, {"pd_linear", k_linear}};
        // One at a time: GCC 11 takes the insertion of a list for a read behind its end.
        auto add = [&](std::initializer_list<std::pair<const char*, CUfunction>> more) { for (const auto& k : more) v.push_back(k); };
        if (cfg.family == FAMILY_PYANNET) {
            add({{"pd_wav_stats", k_wav_stats}, {"pd_sinc_conv_pool", k_sinc},
                  {"pd_chan_stats", k_chan_stats}, {"pd_conv5_pool", k_conv5},
                  {"pd_norm_lrelu", k_norm}, {"pd_linear_pairs", k_linear_pairs}, {"pd_linear_pairs_weights", k_linear_pairs_weights}, {"pd_lstm_1", k_lstm[0]}, {"pd_lstm_2", k_lstm[1]}, {"pd_lstm_pairs", k_lstm_pairs},
                  {"pd_cls_logsoftmax", k_cls}});
        } else {
            add({{"pd_fbank", k_fbank}, {"pd_fbank_mean", k_fbank_mean},
                  {"pd_stem_conv", k_stem}, {"pd_tstp_stats", k_tstp}, {"pd_long_linear", k_long_linear},
                  {"pd_winograd", k_winograd}, {"pd_winograd_weights", k_winograd_weights}});
            if (has_half()) {
                for (int i = 0; i < ALONGS; ++i)
                    if (has_along(i)) v.push_back({ALONG[i].name, k_along[i]});
                add({{"pd_along_weights", k_along_weights}, {"pd_stem_conv_half", k_stem_half}, {"pd_conv_half", k_conv_half},
                      {"pd_conv_half_weights", k_conv_half_weights}, {"pd_tstp_stats_half", k_tstp_half},
                      {"pd_still", k_still}, {"pd_still_weights", k_still_weights}});
            }
        }
        return v;
    }

    // Allocates the slab of transposed Linear weights, FP16 pairs for PyanNet, and fills it on ctx.stream.
    bool transpose_linears(const std::vector<std::pair<uint64_t, std::pair<int, int>>>& mats,
                           std::vector<const float*>& dst) {
        size_t total = 0;
        for (const auto& m : mats) total += ((size_t)m.second.first * m.second.second * 4 + 255) & ~(size_t)255;
        if (cudaMalloc(&d_slab, total) != cudaSuccess) {
            cudaGetLastError();
            d_slab = nullptr;
            ctx.last_error = "Failed to allocate the transposed weight slab";
            return false;
        }
        slab_bytes = total;
        size_t cur = 0;
        for (const auto& m : mats) {
            const float* src = w(m.first);
            float* out = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_slab) + cur);
            int rows = m.second.first, cols = m.second.second;
            void* args[] = {&src, &out, &rows, &cols};
            const bool ok = cfg.family == FAMILY_PYANNET ? launch(k_linear_pairs_weights, (unsigned)((rows * cols / 2 + 255) / 256), 1, 256, args)
                                                         : launch(k_transpose, (unsigned)((rows * cols + 255) / 256), 1, 256, args);
            if (!ok) return false;
            dst.push_back(out);
            cur += ((size_t)rows * cols * 4 + 255) & ~(size_t)255;
        }
        if (cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
            cudaGetLastError();
            ctx.last_error = "Weight transpose failed during create";
            return false;
        }
        return true;
    }

    bool bind_pyannet() {
        const Config& c = cfg;
        const uint64_t off_wn = req("sinc.wav_norm", 4 * 4);
        o_filters = req("sinc.filters", (size_t)SINC_C * SINC_KP * 4);
        o_norm[0] = req("sinc.norm0", (size_t)2 * SINC_C * 4);
        o_norm[1] = req("sinc.norm1", (size_t)2 * CONV_CP * 4);
        o_norm[2] = req("sinc.norm2", (size_t)2 * CONV_CP * 4);
        o_cw[0] = req("sinc.conv1.w", (size_t)CONV_CP * 5 * SINC_C * 4);
        o_cb[0] = req("sinc.conv1.b", (size_t)CONV_CP * 4);
        o_cw[1] = req("sinc.conv2.w", (size_t)CONV_CP * 5 * CONV_CP * 4);
        o_cb[1] = req("sinc.conv2.b", (size_t)CONV_CP * 4);
        std::vector<std::pair<uint64_t, std::pair<int, int>>> mats;
        for (int l = 0; l < c.lstm_layers; ++l) {
            const int in_pad = l == 0 ? CONV_CP : 2 * HID;
            const std::string p = "lstm." + std::to_string(l);
            o_wih.push_back(req(p + ".w_ih", (size_t)2 * GATES * in_pad * 4));
            o_bias.push_back(req(p + ".bias", (size_t)2 * GATES * 4));
            o_whh.push_back(req(p + ".w_hh", (size_t)2 * GATES * HID * 4));
            mats.push_back({o_wih.back(), {2 * GATES, in_pad}});
        }
        o_l0w = req("head.lin0.w", (size_t)HID * 2 * HID * 4);
        o_l0b = req("head.lin0.b", (size_t)HID * 4);
        o_l1w = req("head.lin1.w", (size_t)HID * HID * 4);
        o_l1b = req("head.lin1.b", (size_t)HID * 4);
        o_cls_w = req("head.cls.w", (size_t)c.num_classes * HID * 4);
        o_cls_b = req("head.cls.b", (size_t)c.num_classes * 4);
        if (!missing_key.empty() || !bounds_err.empty()) return false;
        float wn[2] = {1.0f, 0.0f};
        if (cudaMemcpy(wn, weights.d_ptr + off_wn, sizeof(wn), cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            ctx.last_error = "Failed to read sinc.wav_norm";
            return false;
        }
        wn_w = wn[0];
        wn_b = wn[1];
        if (!fold_sinc_filters()) return false;
        mats.push_back({o_l0w, {HID, 2 * HID}});
        mats.push_back({o_l1w, {HID, HID}});
        std::vector<const float*> t;
        if (!transpose_linears(mats, t)) return false;
        wih_t.assign(t.begin(), t.begin() + c.lstm_layers);
        lin0_t = t[(size_t)c.lstm_layers];
        lin1_t = t[(size_t)c.lstm_layers + 1];
        return allocate_lstm();
    }

    bool bind_wespeaker() {
        o_window = req("fbank.window", (size_t)FRAME * 4);
        o_mel = req("fbank.mel", (size_t)MELS * 256 * 4);
        o_mel_range = req("fbank.mel_range", (size_t)MELS * 2 * 4);
        o_twiddle = req("fbank.twiddle", (size_t)256 * 2 * 4);
        o_stem_w = req("stem.w", (size_t)9 * M_CH * 4);
        o_stem_b = req("stem.b", (size_t)M_CH * 4);
        int cin = M_CH;
        for (int s = 0; s < 4; ++s) {
            const int cout = M_CH << s;
            for (int i = 0; i < cfg.num_blocks[(size_t)s]; ++i) {
                BlockOffs bo;
                const std::string p = "res." + std::to_string(s + 1) + "." + std::to_string(i);
                bo.cin = cin;
                bo.cout = cout;
                bo.stride = (s > 0 && i == 0) ? 2 : 1;
                bo.c1w = req(p + ".conv1.w", (size_t)9 * cin * cout * 4);
                bo.c1b = req(p + ".conv1.b", (size_t)cout * 4);
                bo.c2w = req(p + ".conv2.w", (size_t)9 * cout * cout * 4);
                bo.c2b = req(p + ".conv2.b", (size_t)cout * 4);
                bo.has_short = cin != cout;
                if (bo.has_short) {
                    bo.sw = req(p + ".short.w", (size_t)cin * cout * 4);
                    bo.sb = req(p + ".short.b", (size_t)cout * 4);
                }
                blocks.push_back(bo);
                cin = cout;
            }
        }
        o_seg1_w = req("pool.seg1.w", (size_t)EMB * STATS * 4);
        o_seg1_b = req("pool.seg1.b", (size_t)EMB * 4);
        if (!missing_key.empty() || !bounds_err.empty()) return false;
        std::vector<const float*> t;
        if (!transpose_linears({{o_seg1_w, {EMB, STATS}}}, t)) return false;
        seg1_t = t[0];
        return transform_convolutions();
    }

    // Fills g1 and g2 of the blocks: 36 values for every pair of channels.
    bool transform_convolutions() {
        size_t floats = 0;
        for (const BlockOffs& bo : blocks) floats += (size_t)36 * bo.cout * bo.cout * (bo.has_short ? 1 : 2);
        if (cudaMalloc(&d_winograd, floats * 4) != cudaSuccess) {
            cudaGetLastError();
            d_winograd = nullptr;
            ctx.last_error = "Failed to allocate the Winograd weights";
            return false;
        }
        float* next = d_winograd;
        auto transform = [&](uint64_t offset, int c, const float*& g) {
            const float* src = w(offset);
            void* args[] = {&src, &next, &c, &c};
            if (!launch(k_winograd_weights, (unsigned)(c * c / 256), 1, 256, args)) return false;
            g = next;
            next += (size_t)36 * c * c;
            return true;
        };
        for (BlockOffs& bo : blocks) {
            if (!bo.has_short && !transform(bo.c1w, bo.cout, bo.g1)) return false;
            if (!transform(bo.c2w, bo.cout, bo.g2)) return false;
        }
        return cudaStreamSynchronize(ctx.stream) == cudaSuccess;
    }

    // A Turing card has shared memory for one block at a time, so it takes the largest that fits and no other.
    bool has_along(int size) const { return ctx.sm_arch >= 80 || size == ALONG_TURING; }
    bool has_half() const { return ctx.max_smem_optin >= ALONG[has_along(0) ? 0 : ALONG_TURING].shared(); }

    // Fills a1, a2, h1 and hs of the blocks. The FP32 weights stay: the caller may use both forms.
    bool prepare_half() {
        if (d_half) return true;
        for (int i = 0; i < ALONGS; ++i)
            if (has_along(i) && !tfcuda::set_kernel_max_smem(ctx, k_along[i], ALONG[i].shared())) return false;
        size_t values = 0;
        for (const BlockOffs& bo : blocks) {
            const size_t along = (size_t)12 * bo.cout * bo.cout;
            values += along + (bo.has_short ? (size_t)10 * bo.cin * bo.cout : along);
        }
        if (cudaMalloc(&d_half, values * 2) != cudaSuccess) {
            cudaGetLastError();
            d_half = nullptr;
            ctx.last_error = "Failed to allocate the FP16 weights";
            return false;
        }
        char* next = static_cast<char*>(d_half);
        auto along_weights = [&](uint64_t offset, int c, const void*& to) {
            const float* src = w(offset);
            void* args[] = {&src, &next, &c, &c};
            to = next;
            const bool ok = launch(k_along_weights, (unsigned)((c * c + 255) / 256), 1, 256, args);
            next += (size_t)12 * c * c * 2;
            return ok;
        };
        auto direct = [&](uint64_t offset, int taps, int cin, int cout, const void*& to) {
            const float* src = w(offset);
            void* args[] = {&src, &next, &taps, &cin, &cout};
            to = next;
            const bool ok = launch(k_conv_half_weights, (unsigned)((taps * cin * cout + 255) / 256), 1, 256, args);
            next += (size_t)taps * cin * cout * 2;
            return ok;
        };
        bool ok = true;
        for (BlockOffs& bo : blocks) {
            ok = ok && (bo.has_short ? direct(bo.c1w, 9, bo.cin, bo.cout, bo.h1) && direct(bo.sw, 1, bo.cin, bo.cout, bo.hs)
                                     : along_weights(bo.c1w, bo.cout, bo.a1)) &&
                 along_weights(bo.c2w, bo.cout, bo.a2);
        }
        ok = ok && prepare_still();
        ok = cudaStreamSynchronize(ctx.stream) == cudaSuccess && ok;
        if (!ok) {  // the next call must not take unfinished weights
            cudaGetLastError();
            cudaFree(d_half);
            d_half = nullptr;
        }
        return ok;
    }

    // The weights of pd_still, summed across, and the list of the blocks behind them.
    bool prepare_still() {
        if (blocks.size() != 16) {
            ctx.last_error = "pd_still is written for 16 blocks";
            return false;
        }
        size_t floats = 0;
        for (const BlockOffs& bo : blocks) floats += (size_t)3 * bo.cout * (bo.cin + bo.cout);
        const size_t list = (floats * 4 + 255) & ~(size_t)255;
        if (!d_still && cudaMalloc(&d_still, list + 16 * sizeof(PdStillBlock)) != cudaSuccess) {
            cudaGetLastError();
            d_still = nullptr;
            ctx.last_error = "Failed to allocate the weights of the centres";
            return false;
        }
        float* next = static_cast<float*>(d_still);
        auto across = [&](uint64_t offset, int pairs, const float*& to) {
            const float* src = w(offset);
            void* args[] = {&src, &next, &pairs};
            to = next;
            const bool ok = launch(k_still_weights, (unsigned)((3 * pairs + 255) / 256), 1, 256, args);
            next += (size_t)3 * pairs;
            return ok;
        };
        PdStillBlock host[16];
        for (size_t i = 0; i < 16; ++i) {
            const BlockOffs& bo = blocks[i];
            PdStillBlock& b = host[i];
            if (!across(bo.c1w, bo.cin * bo.cout, b.w1) || !across(bo.c2w, bo.cout * bo.cout, b.w2)) return false;
            b.b1 = w(bo.c1b);
            b.b2 = w(bo.c2b);
            b.ws = bo.has_short ? w(bo.sw) : nullptr;
            b.bs = bo.has_short ? w(bo.sb) : nullptr;
            b.cin = bo.cin;
            b.cout = bo.cout;
            b.stride = bo.stride;
            b.plain = feeds_direct(i);
        }
        void* to = static_cast<char*>(d_still) + list;
        still_blocks = static_cast<const PdStillBlock*>(to);
        return tfcuda::upload(ctx, to, host, sizeof(host)) == cudaSuccess;
    }

    // Whether the output of block i goes into a strided convolution, which copies it into a product as it is.
    int feeds_direct(size_t i) const { return i + 1 < blocks.size() && blocks[i + 1].has_short ? 1 : 0; }

    // One slot for every clip behind slot 0, which holds the centres of the mean frame.
    bool prepare_centres(int B) {
        const size_t need = (size_t)(B + 1) * SLOT * 4;
        if (b_centre.cap < need) centred = false;  // a new buffer
        return ensure(b_centre, need) && ensure(b_slot, (size_t)B * 4) && (centred || centres(1, 0, 1));
    }

    bool centres(int B, int T, int fixed) {
        const float *fb = static_cast<const float*>(b_fb.p), *mean = static_cast<const float*>(b_fmean.p);
        const float *sw = w(o_stem_w), *sb = w(o_stem_b);
        void* args[] = {&fb, &mean, &sw, &sb, &still_blocks, &b_centre.p, &b_slot.p, &T, &fixed};
        if (!launch(k_still, (unsigned)B, 1, 256, args)) return false;
        if (fixed) centred = true;
        return true;
    }

    // ---------------------------------------------------------------- PyanNet
    // Allocates every buffer the (B, N) forward touches; returns false on OOM.
    bool prepare_segment(int B, int N) {
        const SegDims d = seg_dims(N);
        const size_t BF = (size_t)B * (size_t)d.F;
        return ensure(b_wav, (size_t)B * N * 4) && ensure(b_wstats, (size_t)B * 8) &&
               ensure(b_parts, (size_t)B * ((d.T0p + 63) / 64) * SINC_C * 8) &&
               ensure(b_y0, (size_t)B * d.T0p * SINC_C * 4) && ensure(b_st0, (size_t)B * SINC_C * 8) &&
               ensure(b_y1, (size_t)B * d.T1p * CONV_CP * 4) && ensure(b_st1, (size_t)B * CONV_CP * 8) &&
               ensure(b_y2, BF * CONV_CP * 4) && ensure(b_st2, (size_t)B * CONV_CP * 8) &&
               ensure(b_x, BF * CONV_CP * 4) && ensure(b_gx, BF * 2 * GATES * 4) &&
               ensure(b_lstm[0], BF * 2 * HID * 4) && ensure(b_lstm[1], BF * 2 * HID * 4) &&
               ensure(b_head0, BF * HID * 4) && ensure(b_head1, BF * HID * 4) &&
               ensure(b_out, BF * (size_t)cfg.num_classes * 4);
    }

    // Of the output of the kernel before, which left the moments of every R rows in b_parts.
    bool chan_stats(float2* st, int B, int T, int R, int C) {
        float eps = cfg.inorm_eps;
        void* args[] = {&b_parts.p, &st, &T, &R, &C, &eps};
        return launch(k_chan_stats, (unsigned)((C + 31) / 32), (unsigned)B, 256, args);
    }

    bool conv5(const float* y, const float2* st, int layer, float* out, int B, int Tin, int Cin, int Tp) {
        const float* nrm = w(o_norm[layer]);
        const float* W = w(o_cw[layer]);
        const float* bias = w(o_cb[layer]);
        float slope = cfg.leaky_slope;
        void* args[] = {&y, &st, &nrm, &W, &bias, &out, &b_parts.p, &Tin, &Cin, &Tp, &slope};
        return launch(k_conv5, (unsigned)((Tp + 31) / 32), (unsigned)B, 128, args);
    }

    // pd_sinc_conv_pool adds the two samples of a pair before the product, which these filters allow by design:
    // a band-pass times a cosine (the first half of them) or a sine. It takes taps 0 to 125 of each, with half of
    // the tap in the middle, which is a pair with itself.
    bool fold_sinc_filters() {
        std::vector<float> f((size_t)SINC_C * SINC_KP), folded((size_t)SINC_C * 128, 0.0f);
        if (cudaMemcpy(f.data(), weights.d_ptr + o_filters, f.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            ctx.last_error = "Failed to read sinc.filters";
            return false;
        }
        for (int c = 0; c < SINC_C; ++c)
            for (int k = 0; k < SINC_KP; ++k) {
                const float left = f[(size_t)c * SINC_KP + k];
                const float right = k < SINC_K ? f[(size_t)c * SINC_KP + SINC_K - 1 - k] : 0.0f;
                if (left != (c < SINC_C / 2 ? right : -right)) {
                    ctx.last_error = "sinc.filters are not even and odd about their middle tap";
                    return false;
                }
                if (k <= SINC_K / 2) folded[(size_t)c * 128 + k] = k == SINC_K / 2 ? 0.5f * left : left;
            }
        if (cudaMalloc(&d_sinc, folded.size() * 4) != cudaSuccess ||
            tfcuda::upload(ctx, d_sinc, folded.data(), folded.size() * 4) != cudaSuccess) {
            cudaGetLastError();
            ctx.last_error = "Failed to store the folded sinc filters";
            return false;
        }
        return true;
    }

    // The blocks of a group wait for each other, so a launch holds at most one block per SM.
    bool allocate_lstm() {
        const size_t groups = (size_t)ctx.sm_count / 4, turns = groups * 4 * sizeof(unsigned);
        const size_t swap = groups * 2 * 2 * 2 * HID * sizeof(uint64_t);
        if (!groups) {
            ctx.last_error = "The LSTM needs a GPU with at least 4 streaming multiprocessors";
            return false;
        }
        auto zeros = [&](DevBuf& b, size_t bytes) {
            return ensure(b, std::max(bytes, (size_t)4)) && cudaMemsetAsync(b.p, 0, std::max(bytes, (size_t)4), ctx.stream) == cudaSuccess;
        };
        const size_t eights = (size_t)ctx.sm_count / 8;
        if (zeros(b_swap, swap) && zeros(b_turns, turns) && zeros(b_swap_pairs, eights * 2 * 2 * 8 * HID * sizeof(uint64_t)) &&
            zeros(b_turns_pairs, eights * 8 * sizeof(unsigned)))
            return true;
        ctx.last_error = "Failed to allocate the LSTM state";
        return false;
    }

    bool lstm(const float* gx, const float* whh, float* out, int B, int T) {
        const int fours = ctx.sm_count / 4, eights = ctx.sm_count / 8;
        for (int first = 0, count = 0; first < B; first += count) {
            const int left = B - first;
            const bool pairs = left > fours && eights > 0;
            const int each = pairs ? 8 : left > fours ? 2 : 1, blocks = pairs ? 8 : 4;
            count = std::min((pairs ? eights : fours) * each, left);
            const float* from = gx + (size_t)first * T * 2 * GATES;
            float* to = out + (size_t)first * T * 2 * HID;
            void* args[] = {&from, &whh, &to, pairs ? &b_swap_pairs.p : &b_swap.p, pairs ? &b_turns_pairs.p : &b_turns.p, &T, &count};
            const CUresult status = cuLaunchCooperativeKernel(pairs ? k_lstm_pairs : k_lstm[each - 1], blocks * ((count + each - 1) / each), 1, 1,
                                                             pairs ? 256 : 512, 1, 1, 0, ctx.stream, args);
            if (status != CUDA_SUCCESS) {
                ctx.last_error = "pyannote_diar LSTM launch failed (" + std::to_string(status) + ")";
                return false;
            }
        }
        return true;
    }

    // Records the PyanNet forward for B chunks staged in b_wav, up to `stage`.
    bool record_segment(int B, int N, int stage) {
        const SegDims d = seg_dims(N);
        const int F = d.F;
        const int BF = B * F;
        const float* wav = static_cast<const float*>(b_wav.p);
        float2* wst = static_cast<float2*>(b_wstats.p);
        float* y0 = static_cast<float*>(b_y0.p);
        float2* st0 = static_cast<float2*>(b_st0.p);
        float* y1 = static_cast<float*>(b_y1.p);
        float2* st1 = static_cast<float2*>(b_st1.p);
        float* y2 = static_cast<float*>(b_y2.p);
        float2* st2 = static_cast<float2*>(b_st2.p);
        float* x = static_cast<float*>(b_x.p);
        float* gxb = static_cast<float*>(b_gx.p);
        float eps = cfg.inorm_eps, slope = cfg.leaky_slope;

        void* a_ws[] = {&wav, &wst, &N, &eps};
        if (!launch(k_wav_stats, (unsigned)B, 1, 1024, a_ws)) return false;
        const float* filt = d_sinc;
        int T0p = d.T0p;
        void* a_sinc[] = {&wav, &wst, &filt, &y0, &b_parts.p, &N, &T0p, &wn_w, &wn_b};
        if (!launch(k_sinc, (unsigned)((d.T0p + 63) / 64), (unsigned)B, 256, a_sinc)) return false;
        if (!chan_stats(st0, B, d.T0p, 64, SINC_C) || !conv5(y0, st0, 0, y1, B, d.T0p, SINC_C, d.T1p) ||
            !chan_stats(st1, B, d.T1p, 32, CONV_CP) || !conv5(y1, st1, 1, y2, B, d.T1p, CONV_CP, F) ||
            !chan_stats(st2, B, F, 32, CONV_CP)) {
            return false;
        }
        const float* nrm2 = w(o_norm[2]);
        int total = BF * CONV_CP, C = CONV_CP, Tf = F;
        void* a_norm[] = {&y2, &st2, &nrm2, &x, &total, &C, &Tf, &slope};
        if (!launch(k_norm, (unsigned)((total + 255) / 256), 1, 256, a_norm)) return false;
        if (stage == STAGE_FEATURES) return true;
        const float* in = x;
        int K = CONV_CP;
        for (int l = 0; l < cfg.lstm_layers; ++l) {
            float* out = static_cast<float*>(b_lstm[l & 1].p);
            if (!gemm(in, wih_t[(size_t)l], w(o_bias[(size_t)l]), gxb, BF, 2 * GATES, K, 0)) return false;
            const float* whh = w(o_whh[(size_t)l]);
            if (!lstm(gxb, whh, out, B, F)) return false;
            in = out;
            K = 2 * HID;
        }
        if (stage == STAGE_LSTM) return true;
        float* h0 = static_cast<float*>(b_head0.p);
        float* h1 = static_cast<float*>(b_head1.p);
        float* out = static_cast<float*>(b_out.p);
        if (!gemm(in, lin0_t, w(o_l0b), h0, BF, HID, 2 * HID, 2) ||
            !gemm(h0, lin1_t, w(o_l1b), h1, BF, HID, HID, 2)) {
            return false;
        }
        const float* cw = w(o_cls_w);
        const float* cb = w(o_cls_b);
        int M = BF, NC = cfg.num_classes;
        void* a_cls[] = {&h1, &cw, &cb, &out, &M, &NC};
        return launch(k_cls, (unsigned)((BF + 7) / 8), 1, 256, a_cls);
    }

    // ---------------------------------------------------------------- WeSpeaker
    bool prepare_embed(int B, int N, int Sx, int Fw, bool has_w, bool half) {
        const int T = fbank_frames(N);
        const int Tp = halve(halve(halve(T)));
        return ensure(b_wav, (size_t)B * N * 4) && ensure(b_fb, (size_t)B * T * MELS * 4) &&
               ensure(b_fmean, (size_t)B * MELS * 4) && ensure(b_act[0], act_item_bytes(T, half) * B) &&
               ensure(b_act[1], act_item_bytes(T, half) * std::max(B, 2 * std::min(pass_clips(T), B))) &&
               (half || ensure(b_act[2], act_item_bytes(T, half) * B)) &&
               (!half || prepare_centres(B)) && ensure(b_mask, has_w ? (size_t)B * Sx * Fw * 4 : 256) && ensure(b_widx, (size_t)Tp * 4) &&
               ensure(b_stats, (size_t)B * Sx * STATS * 4) && ensure(b_out, (size_t)B * Sx * EMB * 4);
    }

    bool conv(const float* X, float* Y, const float* R, uint64_t wo, uint64_t bo, int B, int H, int W, int Cin,
              int Cout, int ksize, int stride, bool relu) {
        const int Ho = (H - 1) / stride + 1, Wo = (W - 1) / stride + 1;
        PdConvArgs p{B, H, W, Ho, Wo, Cin, Cout, ksize, stride, ksize / 2, relu ? 1 : 0, 0.0f, 1};
        return conv_launch(X, w(wo), w(bo), R, Y, p);
    }

    // 3x3 convolution of stride 1 with bias, optional residual and ReLU.
    bool winograd(const float* X, float* Y, const float* R, const float* g, uint64_t bo, int B, int H, int W, int C) {
        const float* bias = w(bo);
        TfWinograd p{B, H, W, C, C};
        const int strips = B * ((H + 3) / 4) * (((W + 3) / 4 + WINO_TILES - 1) / WINO_TILES);
        void* args[] = {&X, &g, &bias, &R, &Y, &p};
        return launch(k_winograd, (unsigned)(strips * (C / 32)), 1, WINO_THREADS, args);
    }

    // The block with which the cores are done first. A large one reads an input fewer times and transforms it for more
    // channels, but a few large ones leave many cores idle. Where the L2 cache has little room for each core, inputs come
    // from the memory, and a core waits for them better with small blocks.
    int along_size(int rows, int strips, int C) const {
        if (!has_along(0)) return ALONG_TURING;
        int best = ALONGS - 1, least = 1 << 30;
        if (ctx.l2_bytes / ctx.sm_count < (128 << 10)) return best;
        for (int i = 0; i < ALONGS; ++i) {
            const Along& a = ALONG[i];
            const int blocks = C / a.cout * strips * (rows / a.rows), time = (blocks + ctx.sm_count - 1) / ctx.sm_count * a.time;
            if (a.cout > C || time >= least) continue;
            least = time;
            best = i;
        }
        return best;
    }

    // aside, still and less: see "The ResNet in FP16" in tf_pyannote_diar_cuda.cuh.
    bool along(const void* X, void* Y, const void* R, const void* g, const float* aside, const float* still,
               const float* less, const int* slot, int B, int H, int W, int C, int plain) {
        PdHalfArgs p{B, H, W, C, plain};
        const int strips = ((W + 1) / 2 + 15) / 16, size = along_size(B * H, strips, C);
        const Along& a = ALONG[size];
        void* args[] = {&X, &g, &aside, &still, &less, &slot, &R, &Y, &p};
        return tfcuda::launch_kernel(ctx, k_along[size], (unsigned)(C / a.cout), (unsigned)strips, (unsigned)(B * (H / a.rows)),
                                     a.threads(), 1, 1, a.shared(), args);
    }

    bool conv_half(const void* X, void* Y, const void* wt, const float* aside, const float* still, const float* less, const int* slot,
                   int B, int H, int W, int Cin, int Cout, int ksize, int stride) {
        const int Ho = (H - 1) / stride + 1, Wo = (W - 1) / stride + 1;
        PdConvArgs p{B, H, W, Ho, Wo, Cin, Cout, ksize, stride, ksize / 2, 0, 0.0f, 1};
        void* args[] = {&X, &wt, &aside, &still, &less, &slot, &Y, &p};
        return launch(k_conv_half, (unsigned)(Cout / 64), (unsigned)((B * Ho * Wo + 63) / 64), 128, args);
    }

    // The BasicBlocks from i0 up to i1 in FP16, for B clips from clip b0 on. x holds their input [B, C / 16, H, W, 16] and is written over,
    // mid is as large. The last output goes to `to`, which may be x. Leaves its H and W.
    bool blocks_half(size_t i0, size_t i1, float* x, float* mid, float* to, int b0, int B, int& H, int& W) {
        const float* centre = static_cast<const float*>(b_centre.p);
        const float* aside = i0 ? centre + centre_at((int)i0 - 1) + LESS2 : centre;  // of the input of the block
        const int* slot = static_cast<const int*>(b_slot.p) + b0;
        for (size_t i = i0; i < i1; ++i) {
            const BlockOffs& bo = blocks[i];
            const int Ho = (H - 1) / bo.stride + 1, Wo = (W - 1) / bo.stride + 1;
            const float *own = centre + centre_at((int)i), *R = x;
            float* out = i + 1 == i1 ? to : x;
            if (bo.has_short) {
                float* side = mid + ((size_t)B * Ho * Wo * bo.cout * 2 + 255) / 256 * 256 / 4;
                if (!conv_half(x, mid, bo.h1, aside, own + STILL1, own + LESS1, slot, B, H, W, bo.cin, bo.cout, 3, bo.stride) ||
                    !conv_half(x, side, bo.hs, nullptr, nullptr, nullptr, slot, B, H, W, bo.cin, bo.cout, 1, bo.stride)) {
                    return false;
                }
                R = side;
            } else if (!along(x, mid, nullptr, bo.a1, aside, own + STILL1, own + LESS1, slot, B, H, W, bo.cout, 0)) {
                return false;
            }
            if (!along(mid, out, R, bo.a2, own + LESS1, own + STILL2, own + LESS2, slot, B, Ho, Wo, bo.cout, feeds_direct(i))) {
                return false;
            }
            aside = own + LESS2;
            x = out;
            H = Ho;
            W = Wo;
        }
        return true;
    }

    // Clips for one pass through the first blocks: as many as leave half of the L2 cache free with both activations, or 0
    // for all of them, where that would be too few to keep the cores busy.
    int pass_clips(int T) const {
        const int n = (int)((size_t)ctx.l2_bytes / (4 * act_item_bytes(T, true)));
        return n * ((T + 31) / 32) >= ctx.sm_count ? n : 0;
    }

    bool stem_half(float* out, int b0, int B, int T) {
        const float *fb = static_cast<const float*>(b_fb.p) + (size_t)b0 * T * MELS, *mean = static_cast<const float*>(b_fmean.p) + (size_t)b0 * MELS;
        const float *sw = w(o_stem_w), *sb = w(o_stem_b);
        const int* slot = static_cast<const int*>(b_slot.p) + b0;
        int H = MELS, W = T;
        void* args[] = {&fb, &mean, &sw, &sb, &b_centre.p, &slot, &out, &H, &W};
        return launch(k_stem_half, (unsigned)((MELS * T + 255) / 256), (unsigned)B, 256, args);
    }

    // The FP16 ResNet. A card with a large L2 cache works off a few clips after the other, so that activations are read and written there and not
    // in the memory: first through the blocks up to the one that halves the image, then four times as many clips through the next ones, and
    // then twice as many each time. The second stage may fill the cache, for few clips give it too few blocks to end on all cores together.
    // The outputs of a stage lie closer than its inputs, so they go to the same buffer from the front. Leaves the last activation in act[0].
    bool resnet_half(int B, int T, int& Wout) {
        float *all = static_cast<float*>(b_act[0].p), *mid = static_cast<float*>(b_act[1].p);
        int H = MELS, W = T, n = pass_clips(T);
        Wout = halve(halve(halve(T)));
        if (n == 0 || n >= B) return stem_half(all, 0, B, T) && blocks_half(0, blocks.size(), all, mid, all, 0, B, H, W);
        float* few = mid + act_item_bytes(T, true) / 4 * n;  // the first stage of these clips
        for (size_t first = 0, last = 0; last < blocks.size(); n *= first ? 2 : 4, first = last) {
            for (last = first + 1; last < blocks.size() && !blocks[last].has_short; ++last) {}
            if (last < blocks.size()) ++last;
            const int H0 = H, W0 = W;
            const size_t in = (size_t)H * W * (first ? blocks[first - 1].cout : M_CH) / 2;  // words of a clip
            for (int b0 = 0; b0 < B; b0 += n) {
                const int nb = std::min(n, B - b0);
                const BlockOffs& end = blocks[last - 1];
                const size_t out = (size_t)((H0 - 1) / end.stride + 1) * ((W0 - 1) / end.stride + 1) * end.cout / 2;
                H = H0;
                W = W0;
                if (!first && !stem_half(few, b0, nb, T)) return false;
                if (!blocks_half(first, last, first ? all + in * b0 : few, mid, all + out * b0, b0, nb, H, W)) return false;
            }
        }
        return true;
    }

    bool record_embed(int B, int N, int Sx, int Fw, bool has_w, int stage, bool half) {
        int T = fbank_frames(N);
        const float* wav = static_cast<const float*>(b_wav.p);
        float* fb = static_cast<float*>(b_fb.p);
        float* fmean = static_cast<float*>(b_fmean.p);
        const float* window = w(o_window);
        const float* twiddle = w(o_twiddle);
        const float* mel = w(o_mel);
        const float* mel_range = w(o_mel_range);
        float scale = cfg.waveform_scale, pre = cfg.preemphasis, floor_v = cfg.log_floor;
        void* a_fb[] = {&wav, &window, &twiddle, &mel, &mel_range, &fb, &N, &T, &scale, &pre, &floor_v};
        if (!launch(k_fbank, (unsigned)T, (unsigned)B, 256, a_fb)) return false;
        if (stage == STAGE_FEATURES) return true;
        void* a_mean[] = {&fb, &fmean, &T};
        if (!launch(k_fbank_mean, (unsigned)B, 1, 128, a_mean)) return false;
        float* act[3] = {static_cast<float*>(b_act[0].p), static_cast<float*>(b_act[1].p),
                         static_cast<float*>(b_act[2].p)};
        const float* sw = w(o_stem_w);
        const float* sb = w(o_stem_b);
        int H = MELS, W = T;
        void* a_stem[] = {&fb, &fmean, &sw, &sb, &act[0], &H, &W};
        if (half && (!centres(B, T, 0) || !resnet_half(B, T, W))) return false;
        if (!half && !launch(k_stem, (unsigned)((MELS * T + 255) / 256), (unsigned)B, 256, a_stem)) return false;

        int xi = 0;
        for (const BlockOffs& bo : blocks) {
            if (half) break;
            const int mi = (xi + 1) % 3, oi = (xi + 2) % 3;
            const int Ho = (H - 1) / bo.stride + 1, Wo = (W - 1) / bo.stride + 1;
            const size_t mid_floats = (((size_t)B * Ho * Wo * bo.cout * 4 + 255) / 256 * 256) / 4;
            if (!(bo.g1 ? winograd(act[xi], act[mi], nullptr, bo.g1, bo.c1b, B, H, W, bo.cout)
                        : conv(act[xi], act[mi], nullptr, bo.c1w, bo.c1b, B, H, W, bo.cin, bo.cout, 3, bo.stride, true))) {
                return false;
            }
            const float* R = act[xi];
            if (bo.has_short) {
                if (!conv(act[xi], act[mi] + mid_floats, nullptr, bo.sw, bo.sb, B, H, W, bo.cin, bo.cout, 1,
                          bo.stride, false)) {
                    return false;
                }
                R = act[mi] + mid_floats;
            }
            if (!winograd(act[mi], act[oi], R, bo.g2, bo.c2b, B, Ho, Wo, bo.cout)) return false;
            xi = oi;
            H = Ho;
            W = Wo;
        }
        int Tp = W, S = Sx, hw = has_w ? 1 : 0, Fw1 = has_w ? Fw : 1;
        const float* feat = act[xi];
        const float* mask = static_cast<const float*>(b_mask.p);
        const int* widx = static_cast<const int*>(b_widx.p);
        float* stats = static_cast<float*>(b_stats.p);
        const float* less = half ? static_cast<const float*>(b_centre.p) + centre_at(15) + LESS2 : nullptr;
        void* a_tstp[] = {&feat, &mask, &widx, &stats, &Tp, &Fw1, &S, &hw};
        void* a_tstp_half[] = {&feat, &less, &b_slot.p, &fmean, &mask, &widx, &stats, &Tp, &Fw1, &S, &hw};
        if (!launch(half ? k_tstp_half : k_tstp, (unsigned)(Sx * (MELS / 8)), (unsigned)B, 256, half ? a_tstp_half : a_tstp)) return false;
        float* out = static_cast<float*>(b_out.p);
        int M = B * Sx, outputs = EMB, K = STATS;
        if (M > 128) return gemm(stats, seg1_t, w(o_seg1_b), out, M, EMB, STATS, 0);
        const float *w1 = w(o_seg1_w), *b1 = w(o_seg1_b);
        void* a_seg1[] = {&stats, &w1, &b1, &out, &M, &outputs, &K};
        return launch(k_long_linear, EMB / 4, (unsigned)((M + 7) / 8), 256, a_seg1);
    }

    // ---------------------------------------------------------------- graph / eager driver
    template <class Rec>
    bool run(uint64_t key, int mode, Rec&& record) {
        if (mode == MODE_EAGER) return record();
        if (grew) {
            tfcuda::graph_clear(ctx);
            grew = false;
        }
        if (!tfcuda::graph_has(ctx, key)) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (!cap.begin()) return false;
            if (!record() || !cap.end(key)) return false;
            tfcuda::graph_evict_if_over(ctx, GRAPH_CACHE_MAX);
        }
        return tfcuda::graph_launch(ctx, key);
    }

    static uint64_t shape_key(int family, int B, int N, int S, int Fw, int has_w, int stage, bool half = false) {
        const int32_t k[8] = {family, B, N, S, Fw, has_w, stage, half ? 1 : 0};
        return tfcuda::fnv1a64(k, sizeof(k));
    }

    // With a stream of the caller, audio, masks and results lie on this card. The engine starts after what is queued on that
    // stream, and what the caller queues there next starts after the engine. The host waits for neither.
    bool follow(long long caller) {
        if (caller == NO_STREAM) return true;
        const auto stream = reinterpret_cast<cudaStream_t>(static_cast<intptr_t>(caller));
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if ((ev_caller || cudaEventCreateWithFlags(&ev_caller, cudaEventDisableTiming) == cudaSuccess) &&
            (ev_done || cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming) == cudaSuccess) &&
            cudaStreamIsCapturing(stream, &capture) == cudaSuccess) {
            if (capture != cudaStreamCaptureStatusNone) {
                g_last_error = "The stream of the caller records a CUDA graph, which cannot contain this engine";
                return false;
            }
            if (cudaEventRecord(ev_caller, stream) == cudaSuccess && cudaStreamWaitEvent(ctx.stream, ev_caller, 0) == cudaSuccess) return true;
        }
        g_last_error = std::string("Waiting for the stream of the caller failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }

    // Audio, masks and results may lie in host memory or on this card. CUDA tells from the address.
    bool finish(void* out, const float* res, size_t bytes, long long caller) {
        bool ok = cudaMemcpyAsync(out, res, bytes, cudaMemcpyDefault, ctx.stream) == cudaSuccess;
        if (caller == NO_STREAM) {
            ok = ok && cudaStreamSynchronize(ctx.stream) == cudaSuccess;
        } else {
            ok = ok && cudaEventRecord(ev_done, ctx.stream) == cudaSuccess &&
                 cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(static_cast<intptr_t>(caller)), ev_done, 0) == cudaSuccess;
        }
        if (!ok) g_last_error = std::string("CUDA execution failed: ") + cudaGetErrorString(cudaGetLastError());
        return ok;
    }

    int segment(const float* wav, int B, int N, int stage, int mode, float* out, double* ms, long long caller) {
        const auto t0 = std::chrono::steady_clock::now();
        if (cfg.family != FAMILY_PYANNET) {
            g_last_error = "tf_pd_segment_f32 needs a PyanNet (segmentation) .tfw";
            return -1;
        }
        if (!wav || !out || B <= 0 || N <= 0 || (size_t)N > MAX_SAMPLES || seg_dims(N).F < 1 ||
            (stage != STAGE_OUTPUT && stage != STAGE_FEATURES && stage != STAGE_LSTM) ||
            (mode != MODE_GRAPH && mode != MODE_EAGER) || (size_t)B * (size_t)N > ((size_t)1 << 31)) {
            g_last_error = "Invalid tf_pd_segment_f32 arguments (B > 0, N long enough for one frame, stage 0-2, mode 0 or 1)";
            return -1;
        }
        if (!prepare_segment(B, N)) {
            g_last_error = "Failed to allocate segmentation workspace";
            return -1;
        }
        if (!follow(caller)) return -1;
        if (cudaMemcpyAsync(b_wav.p, wav, (size_t)B * N * 4, cudaMemcpyDefault, ctx.stream) != cudaSuccess) {
            g_last_error = std::string("Waveform upload failed: ") + cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        if (!run(shape_key(FAMILY_PYANNET, B, N, 0, 0, 0, stage), mode,
                 [&] { return record_segment(B, N, stage); })) {
            g_last_error = ctx.last_error.empty() ? "PyanNet forward failed" : ctx.last_error;
            return -1;
        }
        const int F = seg_dims(N).F;
        const int width = stage == STAGE_FEATURES ? CONV_CP : stage == STAGE_LSTM ? 2 * HID : cfg.num_classes;
        const float* res = stage == STAGE_FEATURES ? static_cast<const float*>(b_x.p)
            : stage == STAGE_LSTM ? static_cast<const float*>(b_lstm[(cfg.lstm_layers - 1) & 1].p)
            : static_cast<const float*>(b_out.p);
        if (!finish(out, res, (size_t)B * F * width * 4, caller)) return -1;
        if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    int embed(const float* wav, int B, int N, const float* mask, int S, int Fw, int stage, int mode, bool half,
              float* out, double* ms, long long caller) {
        const auto t0 = std::chrono::steady_clock::now();
        if (cfg.family != FAMILY_WESPEAKER) {
            g_last_error = "tf_pd_embed_f32 needs a WeSpeaker (embedding) .tfw";
            return -1;
        }
        const int T = fbank_frames(N);
        const int Tp = halve(halve(halve(T > 0 ? T : 1)));
        if (!wav || !out || B <= 0 || N < cfg.min_num_samples || (size_t)N > MAX_SAMPLES || Tp > POOL_TMAX ||
            (mask && (S < 1 || S > MAX_SPEAKERS || Fw < 1 || (size_t)Fw > MAX_SAMPLES)) ||
            (stage != STAGE_OUTPUT && stage != STAGE_FEATURES) || (mode != MODE_GRAPH && mode != MODE_EAGER)) {
            g_last_error = "Invalid tf_pd_embed_f32 arguments (B > 0, 400 <= N, pooled frames <= 2048, 1 <= S <= 64, stage 0-1, mode 0 or 1)";
            return -1;
        }
        half = half && has_half() && N >= HALF_MIN_SAMPLES;
        if (half && !prepare_half()) {
            g_last_error = ctx.last_error.empty() ? "Failed to prepare the FP16 weights" : ctx.last_error;
            return -1;
        }
        const bool has_w = mask != nullptr;
        const int Sx = has_w ? S : 1;
        const size_t per = stage == STAGE_FEATURES ? (size_t)T * MELS : (size_t)Sx * EMB;
        const int sub = (int)std::clamp<size_t>(ACT_BUDGET / act_item_bytes(T, half), 1, (size_t)B);
        std::vector<int> idx;
        if (has_w) nearest_index(Fw, Tp, idx);
        if (!follow(caller)) return -1;
        for (int b0 = 0; b0 < B; b0 += sub) {
            const int nb = std::min(sub, B - b0);
            if (!prepare_embed(nb, N, Sx, Fw, has_w, half)) {
                g_last_error = "Failed to allocate embedding workspace";
                return -1;
            }
            bool ok = cudaMemcpyAsync(b_wav.p, wav + (size_t)b0 * N, (size_t)nb * N * 4, cudaMemcpyDefault,
                                      ctx.stream) == cudaSuccess;
            if (ok && has_w) {
                ok = cudaMemcpyAsync(b_mask.p, mask + (size_t)b0 * S * Fw, (size_t)nb * S * Fw * 4,
                                     cudaMemcpyDefault, ctx.stream) == cudaSuccess &&
                     cudaMemcpyAsync(b_widx.p, idx.data(), (size_t)Tp * 4, cudaMemcpyHostToDevice, ctx.stream) ==
                         cudaSuccess;
            }
            if (!ok) {
                g_last_error = std::string("Input upload failed: ") + cudaGetErrorString(cudaGetLastError());
                return -1;
            }
            if (!run(shape_key(FAMILY_WESPEAKER, nb, N, Sx, has_w ? Fw : 0, has_w ? 1 : 0, stage, half), mode,
                     [&] { return record_embed(nb, N, Sx, Fw, has_w, stage, half); })) {
                g_last_error = ctx.last_error.empty() ? "WeSpeaker forward failed" : ctx.last_error;
                return -1;
            }
            const float* res = stage == STAGE_FEATURES ? static_cast<const float*>(b_fb.p)
                                                       : static_cast<const float*>(b_out.p);
            if (!finish(out + (size_t)b0 * per, res, (size_t)nb * per * 4, caller)) return -1;
        }
        if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    std::string audit_json(int* max_local) const {
        std::ostringstream ss;
        ss << "{";
        *max_local = 0;
        const auto own = own_kernels();
        for (size_t i = 0; i < own.size(); ++i) {
            tfcuda::KernelResourceInfo info{};
            tfcuda::audit_kernel(own[i].second, own[i].first, info);
            *max_local = std::max(*max_local, info.local_bytes);
            if (i) ss << ",";
            ss << "\"" << info.name << "\":{\"regs\":" << info.num_regs << ",\"local_bytes\":" << info.local_bytes
               << ",\"shared_bytes\":" << info.shared_bytes << "}";
        }
        ss << "}";
        return ss.str();
    }
};

}  // namespace

extern "C" {

const char* tf_pd_last_error(void) { return g_last_error.c_str(); }

void tf_pd_destroy(void* handle) {
    if (!handle) return;
    delete static_cast<Engine*>(handle);
}

void* tf_pd_create(const char* cuh_path, const char* tfw_path, int device_id) {
    if (!tfw_path || !tfw_path[0]) {
        g_last_error = "Null or empty tfw_path passed to tf_pd_create";
        return nullptr;
    }
    const std::string cuh = (cuh_path && cuh_path[0])
        ? std::string(cuh_path)
        : tfcuda::resolve_shader_path("tf_pyannote_diar_cuda.cuh", "pyannote_diar");
    const std::string src = cuh.empty() ? std::string() : tfcuda::read_text_file_str(cuh);
    if (src.empty()) {
        g_last_error = "Failed to read tf_pyannote_diar_cuda.cuh" + (cuh.empty() ? std::string() : ": " + cuh);
        return nullptr;
    }
    auto* eng = new Engine();
    if (!parse_manifest(std::string(tfw_path) + ".json", eng->cfg, eng->offsets, eng->sizes, g_last_error) ||
        !config_supported(eng->cfg, g_last_error)) {
        delete eng;
        return nullptr;
    }
    if (!tfcuda::init_context(eng->ctx, device_id, 4)) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }
    if (eng->ctx.sm_arch < 75) {
        g_last_error = "pyannote_diar CUDA engine requires compute capability >= 7.5 (Turing+); found sm_" +
                       std::to_string(eng->ctx.sm_arch) + " (" + eng->ctx.device_name + ")";
        delete eng;
        return nullptr;
    }
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "pyannote_diar_cuda", src, {}, false);
    if (!eng->mod || !eng->load_kernels()) {
        g_last_error = eng->ctx.last_error.empty() ? "Failed to load pyannote_diar kernels" : eng->ctx.last_error;
        delete eng;
        return nullptr;
    }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_path, eng->weights)) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }
    const bool ok = eng->cfg.family == FAMILY_PYANNET ? eng->bind_pyannet() : eng->bind_wespeaker();
    if (!ok) {
        g_last_error = !eng->missing_key.empty() ? "Missing tensor in .tfw manifest: " + eng->missing_key
                     : !eng->bounds_err.empty() ? eng->bounds_err
                     : eng->ctx.last_error;
        delete eng;
        return nullptr;
    }
    return eng;
}

int tf_pd_get_info(void* handle, PyannoteDiarInfo* info) {
    if (!handle || !info) {
        g_last_error = "Null engine handle or info pointer";
        return -1;
    }
    auto* eng = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    const Config& c = eng->cfg;
    std::memset(info, 0, sizeof(*info));
    info->family = c.family;
    info->sample_rate = c.sample_rate;
    if (c.family == FAMILY_PYANNET) {
        info->chunk_samples = c.chunk_samples;
        info->num_frames = seg_dims(c.chunk_samples).F;
        info->num_classes = c.num_classes;
        info->num_speakers = c.num_speakers;
        info->max_speakers_per_frame = c.max_speakers_per_frame;
        info->lstm_layers = c.lstm_layers;
        info->lstm_kreg = HID;
        info->feat_dim = CONV_CP;
    } else {
        info->embed_dim = c.embed_dim;
        info->min_num_samples = c.min_num_samples;
        info->feat_dim = MELS;
        info->has_half = eng->has_half() ? 1 : 0;
    }
    return 0;
}

// Frames produced for an N-sample input: segmentation frames (PyanNet) or fbank frames
// (WeSpeaker). Returns -1 when N is too short.
int tf_pd_num_frames(void* handle, int n_samples) {
    if (!handle) {
        g_last_error = "Null engine handle";
        return -1;
    }
    const auto* eng = static_cast<const Engine*>(handle);
    const int f = eng->cfg.family == FAMILY_PYANNET ? seg_dims(n_samples).F : fbank_frames(n_samples);
    return f > 0 ? f : -1;
}

// caller: the CUDA stream to which audio and results on this card belong. The call returns when its work is queued behind
// that of the stream, and out_ms is only the time until then, not that of the work. -1: the call ends when the results are there.
int tf_pd_segment_f32_ex(void* handle, const float* wav, int B, int N, int stage, int mode, float* out,
                         double* out_ms, long long caller) {
    if (!handle) {
        g_last_error = "Null engine handle";
        return -1;
    }
    auto* eng = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    const int rc = eng->segment(wav, B, N, stage, mode, out, out_ms, caller);
    if (rc != 0) cudaStreamSynchronize(eng->ctx.stream);  // nothing writes to out any more
    return rc;
}

// The same without a stream of the caller, for programs built before the function above: the call ends when the results are there.
int tf_pd_segment_f32(void* handle, const float* wav, int B, int N, int stage, int mode, float* out, double* out_ms) {
    return tf_pd_segment_f32_ex(handle, wav, B, N, stage, mode, out, out_ms, NO_STREAM);
}

// half: the ResNet in FP16 on tensor cores. Audio, pooling, last layer and results stay FP32.
// A card without PyannoteDiarInfo::has_half runs FP32 instead. caller and out_ms: as above, and for the weights too.
int tf_pd_embed_f32_ex(void* handle, const float* wav, int B, int N, const float* weights, int S, int Fw,
                       int stage, int mode, int half, float* out, double* out_ms, long long caller) {
    if (!handle) {
        g_last_error = "Null engine handle";
        return -1;
    }
    auto* eng = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    const int rc = eng->embed(wav, B, N, weights, S, Fw, stage, mode, half != 0, out, out_ms, caller);
    if (rc != 0) cudaStreamSynchronize(eng->ctx.stream);  // nothing writes to out any more
    return rc;
}

int tf_pd_embed_f32(void* handle, const float* wav, int B, int N, const float* weights, int S, int Fw,
                    int stage, int mode, int half, float* out, double* out_ms) {
    return tf_pd_embed_f32_ex(handle, wav, B, N, weights, S, Fw, stage, mode, half, out, out_ms, NO_STREAM);
}

// JSON of {kernel: {regs, local_bytes, shared_bytes}} for the engine's own kernels; returns
// the largest per-thread local (stack + spill) frame among them.
int tf_pd_audit_kernels(void* handle, char* out_json, int max_len) {
    if (!handle || !out_json || max_len <= 0) {
        g_last_error = "Null engine handle or output buffer";
        return -1;
    }
    auto* eng = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    int max_local = 0;
    const std::string s = eng->audit_json(&max_local);
    const int n = (int)std::min(s.size(), (size_t)max_len - 1);
    std::memcpy(out_json, s.data(), (size_t)n);
    out_json[n] = '\0';
    return max_local;
}

}  // extern "C"
