// SPDX-License-Identifier: MIT
// tinyfused bare-Metal pyannote speaker diarization engine (tf_pyannote_diar_engine.mm).
// Metal + Foundation only. One handle serves one packed .tfw:
//   family "pyannet"            -> tf_pd_segment_f32 (powerset log-probabilities per frame)
//   family "wespeaker_resnet34" -> tf_pd_embed_f32   (256-d speaker embeddings per chunk/speaker)
// Clustering and chunk stitching (Stage 3) live in the Python host.
//
// mode 0 encodes a whole batch into one command buffer. mode -2 is the 60 Hz UI guard:
// small sub-batches, a command buffer per stage slice and the BiLSTM split into step
// slices, each committed only after the previous one completed, so the UI compositor
// never waits behind more than one short slice.

#import "tf_metal_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" {
struct PyannoteDiarInfo {
    int32_t family;                  // 0 = PyanNet segmentation, 1 = WeSpeaker ResNet34 embedding
    int32_t sample_rate;
    int32_t chunk_samples;           // segmentation chunk length (samples)
    int32_t num_frames;              // segmentation frames per chunk
    int32_t num_classes;             // powerset classes
    int32_t num_speakers;
    int32_t max_speakers_per_frame;
    int32_t lstm_layers;
    int32_t lstm_kreg;               // W_hh columns held in registers by the BiLSTM kernel
    int32_t embed_dim;
    int32_t min_num_samples;
    int32_t feat_dim;                // SincNet channels (padded) or mel bins
};
}

namespace {

constexpr int FAMILY_PYANNET = 0;
constexpr int FAMILY_WESPEAKER = 1;
constexpr int MODE_THROUGHPUT = 0;
constexpr int MODE_UI_GUARD = -2;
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
constexpr int WINO_STRIP = 40960;  // tiles times channels in one Winograd strip
constexpr int FRAME = 400;
constexpr int SHIFT = 160;
constexpr int M_CH = 32;
constexpr int EMB = 256;
constexpr int STATS = 5120;
constexpr int POOL_TMAX = 2048;
constexpr int MAX_SPEAKERS = 64;
constexpr size_t MAX_SAMPLES = (size_t)1 << 24;
// Per-buffer activation budget for one embedding pass (three rotating FP32 buffers); a
// throughput call larger than this runs as several passes. 10 s chunks fit 37 per pass.
constexpr size_t ACT_BUDGET = (size_t)384 << 20;

struct PdWavParams   { int N; float eps; };
struct PdSincParams  { int N; int T0p; float wn_w; float wn_b; };
struct PdStatParams  { int T; int C; float eps; };
struct PdConv5Params { int Tin; int Cin; int Tp; float slope; };
struct PdNormParams  { int total; int C; float slope; };
struct PdGemmParams  { int M; int N; int K; int act; float slope; };
struct PdLstmParams  { int T; int step0; int nsteps; };
struct PdClsParams   { int M; int C; };
struct PdFbankParams { int N; int T; float scale; float preemph; float log_floor; };
struct PdMeanParams  { int T; };
struct PdStemParams  { int H; int W; };
struct PdConvParams  { int B; int H; int W; int Ho; int Wo; int Cin; int Cout; int ksize; int stride; int pad; int has_res; int relu; };
struct PdWinoParams  { int B; int H; int W; int C; int first; int rows; int has_res; };
struct PdPoolParams  { int Tp; int Fw; int S; int has_w; };

static thread_local std::string g_last_error;

static uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

struct Config {
    int family = FAMILY_PYANNET;
    int sample_rate = 16000;
    // PyanNet
    int chunk_samples = 160000;
    int sinc_filters = 80;
    int sinc_kernel_padded = 256;
    int sinc_stride = 10;
    int conv_channels_padded = 64;
    int lstm_layers = 4;
    int lstm_hidden = 128;
    int linear_hidden = 128;
    int num_classes = 7;
    int num_speakers = 3;
    int max_speakers_per_frame = 2;
    float inorm_eps = 1e-5f;
    float leaky_slope = 0.01f;
    // WeSpeaker
    int frame_length = 400;
    int frame_shift = 160;
    int n_fft = 512;
    int num_mel_bins = 80;
    float preemphasis = 0.97f;
    float waveform_scale = 32768.0f;
    float log_floor = 1.1920928955078125e-07f;
    int m_channels = 32;
    std::vector<int> num_blocks;
    int stats_dim = 5120;
    int embed_dim = 256;
    int min_num_samples = 400;
};

static bool parse_manifest(
    const std::string& json_path,
    Config& cfg,
    std::unordered_map<std::string, NSUInteger>& offsets,
    std::unordered_map<std::string, size_t>& sizes,
    std::string& err)
{
    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:json_path.c_str()]];
        if (!data) {
            err = "Failed to read manifest: " + json_path;
            return false;
        }
        NSError* jerr = nil;
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&jerr];
        if (![root isKindOfClass:[NSDictionary class]]) {
            err = "Invalid JSON in manifest: " + json_path;
            return false;
        }
        NSDictionary* dict = (NSDictionary*)root;
        NSDictionary* c = dict[@"config"];
        NSDictionary* t = dict[@"offsets"];
        if (![c isKindOfClass:[NSDictionary class]] || ![t isKindOfClass:[NSDictionary class]]) {
            err = "Manifest missing config or offsets table";
            return false;
        }
        if (![dict[@"format"] isKindOfClass:[NSString class]] ||
            ![(NSString*)dict[@"format"] isEqualToString:@"tfw_pyannote_diar"]) {
            err = "Manifest format is not tfw_pyannote_diar";
            return false;
        }
        auto gi = [&](NSString* k, int def) -> int {
            id v = c[k];
            return [v isKindOfClass:[NSNumber class]] ? [v intValue] : def;
        };
        auto gf = [&](NSString* k, float def) -> float {
            id v = c[k];
            return [v isKindOfClass:[NSNumber class]] ? [v floatValue] : def;
        };
        NSString* fam = c[@"family"];
        if (![fam isKindOfClass:[NSString class]]) {
            err = "Manifest config missing family";
            return false;
        }
        std::string fam_str([fam UTF8String]);
        if (fam_str == "pyannet") {
            cfg.family = FAMILY_PYANNET;
        } else if (fam_str == "wespeaker_resnet34") {
            cfg.family = FAMILY_WESPEAKER;
        } else {
            err = "Unsupported pyannote_diar family: " + fam_str;
            return false;
        }
        cfg.sample_rate = gi(@"sample_rate", 0);
        if (cfg.family == FAMILY_PYANNET) {
            cfg.chunk_samples = gi(@"chunk_samples", 0);
            cfg.sinc_filters = gi(@"sinc_filters", 0);
            cfg.sinc_kernel_padded = gi(@"sinc_kernel_padded", 0);
            cfg.sinc_stride = gi(@"sinc_stride", 0);
            cfg.conv_channels_padded = gi(@"conv_channels_padded", 0);
            cfg.lstm_layers = gi(@"lstm_layers", 0);
            cfg.lstm_hidden = gi(@"lstm_hidden", 0);
            cfg.linear_hidden = gi(@"linear_hidden", 0);
            cfg.num_classes = gi(@"num_classes", 0);
            cfg.num_speakers = gi(@"num_speakers", 0);
            cfg.max_speakers_per_frame = gi(@"max_speakers_per_frame", 0);
            cfg.inorm_eps = gf(@"inorm_eps", 1e-5f);
            cfg.leaky_slope = gf(@"leaky_slope", 0.01f);
        } else {
            cfg.frame_length = gi(@"frame_length", 0);
            cfg.frame_shift = gi(@"frame_shift", 0);
            cfg.n_fft = gi(@"n_fft", 0);
            cfg.num_mel_bins = gi(@"num_mel_bins", 0);
            cfg.preemphasis = gf(@"preemphasis", 0.97f);
            cfg.waveform_scale = gf(@"waveform_scale", 32768.0f);
            cfg.log_floor = gf(@"log_floor", 1.1920928955078125e-07f);
            cfg.m_channels = gi(@"m_channels", 0);
            cfg.stats_dim = gi(@"stats_dim", 0);
            cfg.embed_dim = gi(@"embed_dim", 0);
            cfg.min_num_samples = gi(@"min_num_samples", 400);
            NSArray* nb = c[@"num_blocks"];
            if ([nb isKindOfClass:[NSArray class]]) {
                for (id v in nb) {
                    if ([v isKindOfClass:[NSNumber class]]) cfg.num_blocks.push_back([v intValue]);
                }
            }
        }
        for (NSString* key in t) {
            id v = t[key];
            if (![key isKindOfClass:[NSString class]] || ![v isKindOfClass:[NSNumber class]] ||
                [v longLongValue] < 0) {
                err = "Malformed offsets entry in manifest";
                return false;
            }
            offsets[std::string([key UTF8String])] = (NSUInteger)[v unsignedLongLongValue];
        }
        // Byte size of every tensor from its declared shape and dtype; bind_* demands an
        // exact match so a file packed with another layout (FP16 conv weights) fails here.
        NSDictionary* shapes = dict[@"shapes"];
        NSDictionary* dtypes = dict[@"dtypes"];
        if (![shapes isKindOfClass:[NSDictionary class]] || ![dtypes isKindOfClass:[NSDictionary class]]) {
            err = "Manifest missing shapes or dtypes table";
            return false;
        }
        for (NSString* key in shapes) {
            NSArray* dims = shapes[key];
            NSString* dt = [key isKindOfClass:[NSString class]] ? dtypes[key] : nil;
            if (![dims isKindOfClass:[NSArray class]] || ![dt isKindOfClass:[NSString class]]) {
                err = "Malformed shapes or dtypes entry in manifest";
                return false;
            }
            size_t n = [dt isEqualToString:@"float32"] || [dt isEqualToString:@"int32"] ? 4
                     : [dt isEqualToString:@"float16"] ? 2 : 0;
            for (id d in dims) {
                if (![d isKindOfClass:[NSNumber class]] || [d longLongValue] < 0 ||
                    __builtin_mul_overflow(n, (size_t)[d unsignedLongLongValue], &n)) {
                    err = "Malformed shapes entry in manifest";
                    return false;
                }
            }
            sizes[std::string([key UTF8String])] = n;
        }
        return true;
    }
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
    int t0 = (N - SINC_K) / SINC_S + 1;
    d.T0p = t0 / 3;
    int t1 = d.T0p - 4;
    d.T1p = t1 > 0 ? t1 / 3 : 0;
    int t2 = d.T1p - 4;
    d.F = t2 > 0 ? t2 / 3 : 0;
    return d;
}

static int fbank_frames(int N) { return N < FRAME ? 0 : 1 + (N - FRAME) / SHIFT; }

static int halve(int n) { return (n - 1) / 2 + 1; }

// FP32 NHWC stage-1 activation bytes per waveform ([80, T, 32] plus slack for odd widths).
static size_t act_item_bytes(int T) { return (size_t)MELS * (size_t)(T + 8) * M_CH * 4; }

// torch.nn.functional.interpolate(mode="nearest") source index, IEEE float32 arithmetic.
static void nearest_index(int n_in, int n_out, std::vector<int>& idx) {
    idx.resize((size_t)n_out);
    const float scale = (float)n_in / (float)n_out;
    for (int t = 0; t < n_out; ++t) {
        if (n_in == n_out) {
            idx[(size_t)t] = t;
        } else if (n_out == 2 * n_in) {
            idx[(size_t)t] = t >> 1;
        } else {
            int v = (int)std::floor((float)t * scale);
            idx[(size_t)t] = std::min(v, n_in - 1);
        }
    }
}

// Command-buffer scheduler: one buffer in throughput mode; in UI-guard mode cut() commits the
// current slice once the previous slice has finished.
struct Sched {
    id<MTLCommandQueue> queue = nil;
    bool split = false;
    id<MTLCommandBuffer> cb = nil;
    id<MTLCommandBuffer> prev = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    std::vector<id<MTLCommandBuffer>> sent;

    Sched(id<MTLCommandQueue> q, bool s) : queue(q), split(s) {
        cb = [queue commandBuffer];
        enc = [cb computeCommandEncoder];
    }
    void cut() {
        if (!split) return;
        [enc endEncoding];
        if (prev) tfmetal::wait_until_done(prev);
        sent.push_back(cb);
        [cb commit];
        prev = cb;
        cb = [queue commandBuffer];
        enc = [cb computeCommandEncoder];
    }
    bool finish(std::string& err) {
        [enc endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        return !tfmetal::cb_chain_failed(cb, sent, err);
    }
};

struct BlockOffs {
    int cin = 0, cout = 0, stride = 1;
    NSUInteger c1w = 0, c1b = 0, c2w = 0, c2b = 0, sw = 0, sb = 0;
    NSInteger g1 = -1, g2 = -1;  // Winograd weights in b_wino, if the convolution uses them
    bool has_short = false;
};

struct Engine {
    tfmetal::Context ctx;
    tfmetal::MappedWeights weights;
    std::unordered_map<std::string, NSUInteger> offsets;
    std::unordered_map<std::string, size_t> sizes;
    mutable std::string missing_key;
    mutable std::string bounds_err;
    Config cfg;

    // PyanNet pipelines and weights
    id<MTLComputePipelineState> p_wav_stats = nil, p_sinc = nil, p_chan_stats = nil, p_conv5 = nil;
    id<MTLComputePipelineState> p_norm = nil, p_gemm = nil, p_lstm = nil, p_cls = nil;
    float wn_w = 1.0f, wn_b = 0.0f;
    NSUInteger o_filters = 0, o_norm[3] = {0, 0, 0}, o_cw[2] = {0, 0}, o_cb[2] = {0, 0};
    std::vector<NSUInteger> o_wih, o_bias, o_whh;
    NSUInteger o_l0w = 0, o_l0b = 0, o_l1w = 0, o_l1b = 0, o_cls_w = 0, o_cls_b = 0;

    // WeSpeaker pipelines and weights
    id<MTLComputePipelineState> p_fbank = nil, p_fbank_mean = nil, p_stem = nil;
    id<MTLComputePipelineState> p_conv64 = nil, p_conv32 = nil, p_tstp = nil;
    id<MTLComputePipelineState> p_wino_in = nil, p_wino_gemm = nil, p_wino_out = nil;
    id<MTLBuffer> b_wino = nil;
    NSUInteger o_window = 0, o_mel = 0, o_mel_range = 0, o_twiddle = 0, o_stem_w = 0, o_stem_b = 0;
    NSUInteger o_seg1_w = 0, o_seg1_b = 0;
    std::vector<BlockOffs> blocks;

    // Workspace (shared storage: unified memory, stage taps read directly)
    struct Buf {
        id<MTLBuffer> buf = nil;
        size_t cap = 0;
    };
    Buf b_wav, b_wstats, b_y0, b_st0, b_y1, b_st1, b_y2, b_st2, b_x, b_gx, b_lstm[2], b_h, b_c;
    Buf b_head0, b_head1, b_out;
    Buf b_fb, b_fmean, b_act[3], b_mask, b_widx, b_planes[2];

    id<MTLBuffer> ensure(Buf& b, size_t bytes) {
        size_t need = std::max<size_t>(bytes, 256);
        if (!b.buf || b.cap < need) {
            b.buf = [ctx.device newBufferWithLength:need options:MTLResourceStorageModeShared];
            b.cap = b.buf ? need : 0;
        }
        return b.buf;
    }

    NSUInteger req(const std::string& k, size_t nbytes) const {
        size_t off = tfmetal::tfw_require(offsets, k, missing_key);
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
        if (!tfmetal::tfw_range_ok(weights, off, nbytes)) {
            if (bounds_err.empty()) bounds_err = "Tensor '" + k + "' exceeds mapped .tfw file size";
            return 0;
        }
        return (NSUInteger)off;
    }

    void wbuf(id<MTLComputeCommandEncoder> enc, NSUInteger off, int idx) {
        [enc setBuffer:weights.buf offset:off atIndex:(NSUInteger)idx];
    }

    static void go(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                   NSUInteger gx, NSUInteger gy, NSUInteger tpg) {
        [enc setComputePipelineState:pso];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    }

    bool bind_pyannet() {
        const Config& c = cfg;
        size_t off_wn = req("sinc.wav_norm", 16);
        o_filters = req("sinc.filters", (size_t)SINC_C * SINC_KP * 4);
        o_norm[0] = req("sinc.norm0", (size_t)2 * SINC_C * 4);
        o_norm[1] = req("sinc.norm1", (size_t)2 * CONV_CP * 4);
        o_norm[2] = req("sinc.norm2", (size_t)2 * CONV_CP * 4);
        o_cw[0] = req("sinc.conv1.w", (size_t)CONV_CP * 5 * SINC_C * 4);
        o_cb[0] = req("sinc.conv1.b", (size_t)CONV_CP * 4);
        o_cw[1] = req("sinc.conv2.w", (size_t)CONV_CP * 5 * CONV_CP * 4);
        o_cb[1] = req("sinc.conv2.b", (size_t)CONV_CP * 4);
        for (int l = 0; l < c.lstm_layers; ++l) {
            int in_pad = l == 0 ? CONV_CP : 2 * HID;
            std::string p = "lstm." + std::to_string(l);
            o_wih.push_back(req(p + ".w_ih", (size_t)2 * GATES * in_pad * 4));
            o_bias.push_back(req(p + ".bias", (size_t)2 * GATES * 4));
            o_whh.push_back(req(p + ".w_hh", (size_t)2 * GATES * HID * 4));
        }
        o_l0w = req("head.lin0.w", (size_t)HID * 2 * HID * 4);
        o_l0b = req("head.lin0.b", (size_t)HID * 4);
        o_l1w = req("head.lin1.w", (size_t)HID * HID * 4);
        o_l1b = req("head.lin1.b", (size_t)HID * 4);
        o_cls_w = req("head.cls.w", (size_t)c.num_classes * HID * 4);
        o_cls_b = req("head.cls.b", (size_t)c.num_classes * 4);
        if (!missing_key.empty() || !bounds_err.empty()) return false;
        const float* wn = (const float*)((const uint8_t*)weights.ptr + off_wn);
        wn_w = wn[0];
        wn_b = wn[1];
        p_wav_stats = tfmetal::make_pipeline(ctx, @"pd_wav_stats");
        p_sinc = tfmetal::make_pipeline(ctx, @"pd_sinc_conv_pool");
        p_chan_stats = tfmetal::make_pipeline(ctx, @"pd_chan_stats");
        p_conv5 = tfmetal::make_pipeline(ctx, @"pd_conv5_pool");
        p_norm = tfmetal::make_pipeline(ctx, @"pd_norm_lrelu");
        p_gemm = tfmetal::make_pipeline(ctx, @"pd_gemm_nt_f32");
        p_cls = tfmetal::make_pipeline(ctx, @"pd_cls_logsoftmax");
        if (!p_wav_stats || !p_sinc || !p_chan_stats || !p_conv5 || !p_norm || !p_gemm || !p_cls) return false;
        p_lstm = tfmetal::make_pipeline(ctx, @"pd_lstm_rec");
        if (!p_lstm) return false;
        if (p_lstm.maxTotalThreadsPerThreadgroup < (NSUInteger)GATES) {
            ctx.last_error = "BiLSTM pipeline does not support 512 threads per threadgroup";
            return false;
        }
        if (p_sinc.maxTotalThreadsPerThreadgroup < 192 || p_conv5.maxTotalThreadsPerThreadgroup < 192 ||
            p_wav_stats.maxTotalThreadsPerThreadgroup < 1024) {
            ctx.last_error = "PyanNet pipelines do not support the required threadgroup sizes";
            return false;
        }
        return true;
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
            int cout = M_CH << s;
            for (int i = 0; i < cfg.num_blocks[(size_t)s]; ++i) {
                BlockOffs bo;
                std::string p = "res." + std::to_string(s + 1) + "." + std::to_string(i);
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
        p_fbank = tfmetal::make_pipeline(ctx, @"pd_fbank");
        p_fbank_mean = tfmetal::make_pipeline(ctx, @"pd_fbank_mean");
        p_stem = tfmetal::make_pipeline(ctx, @"pd_stem_conv");
        p_conv64 = tfmetal::make_pipeline(ctx, @"pd_conv_32x64");
        p_conv32 = tfmetal::make_pipeline(ctx, @"pd_conv_64x32");
        p_tstp = tfmetal::make_pipeline(ctx, @"pd_tstp_seg1");
        p_wino_in = tfmetal::make_pipeline(ctx, @"pd_wino_in");
        p_wino_gemm = tfmetal::make_pipeline(ctx, @"pd_wino_gemm");
        p_wino_out = tfmetal::make_pipeline(ctx, @"pd_wino_out");
        if (!p_wino_in || !p_wino_gemm || !p_wino_out || !pack_winograd()) return false;
        if (!p_fbank || !p_fbank_mean || !p_stem || !p_conv64 || !p_conv32 || !p_tstp) return false;
        if (p_tstp.maxTotalThreadsPerThreadgroup < 1024 || p_fbank.maxTotalThreadsPerThreadgroup < 256 ||
            p_wino_in.maxTotalThreadsPerThreadgroup < 256 || p_wino_out.maxTotalThreadsPerThreadgroup < 256 ||
            p_wino_gemm.maxTotalThreadsPerThreadgroup < 32 || p_wino_gemm.threadExecutionWidth != 32 ||
            p_conv64.maxTotalThreadsPerThreadgroup < 128 || p_conv32.maxTotalThreadsPerThreadgroup < 128) {
            ctx.last_error = "WeSpeaker pipelines do not support the required threadgroup or SIMD group sizes";
            return false;
        }
        return true;
    }

    // Transforms the weights [9, C, C] of the stride-1 convolutions with 64 or more channels
    // to [36, C / 16, C, 16], as pd_wino_gemm reads them.
    bool pack_winograd() {
        size_t floats = 0;
        for (BlockOffs& bo : blocks) {
            if (bo.cout < 64) continue;
            const size_t each = (size_t)36 * bo.cout * bo.cout;
            if (!bo.has_short) {
                bo.g1 = (NSInteger)(floats * 4);
                floats += each;
            }
            bo.g2 = (NSInteger)(floats * 4);
            floats += each;
        }
        b_wino = [ctx.device newBufferWithLength:floats * 4 options:MTLResourceStorageModeShared];
        if (!b_wino) {
            ctx.last_error = "Failed to allocate the Winograd weights";
            return false;
        }
        // Rows scaled by 4, 4, 4, 2, 2, 4 against the scaled input transform.
        static const float g[6][3] = {{1, 0, 0},
                                      {-2.f / 3, -2.f / 3, -2.f / 3},
                                      {-2.f / 3, 2.f / 3, -2.f / 3},
                                      {1.f / 12, 1.f / 6, 1.f / 3},
                                      {1.f / 12, -1.f / 6, 1.f / 3},
                                      {0, 0, 4}};
        auto transform = [&](NSUInteger w_off, NSInteger g_off, size_t c) {
            const float* w = (const float*)((const uint8_t*)weights.ptr + w_off);
            float* out = (float*)((uint8_t*)[b_wino contents] + g_off);
            std::vector<float> half(3 * c);
            for (size_t j = 0; j < 6; ++j) {
                for (size_t k = 0; k < c; ++k) {
                    for (size_t x = 0; x < 3; ++x) {
                        const float *w0 = w + (x * c + k) * c, *w1 = w0 + 3 * c * c, *w2 = w1 + 3 * c * c;
                        for (size_t n = 0; n < c; ++n) half[x * c + n] = g[j][0] * w0[n] + g[j][1] * w1[n] + g[j][2] * w2[n];
                    }
                    for (size_t i = 0; i < 6; ++i)
                        for (size_t n = 0; n < c; ++n)
                            out[(((6 * j + i) * (c / 16) + n / 16) * c + k) * 16 + n % 16] =
                                g[i][0] * half[n] + g[i][1] * half[c + n] + g[i][2] * half[2 * c + n];
                }
            }
        };
        for (const BlockOffs& bo : blocks) {
            if (bo.g1 >= 0) transform(bo.c1w, bo.g1, (size_t)bo.cout);
            if (bo.g2 >= 0) transform(bo.c2w, bo.g2, (size_t)bo.cout);
        }
        return true;
    }

    // ------------------------------------------------------------------ PyanNet
    // pd_gemm_nt_f32 contract: K % 32 == 0 and N % 64 == 0 (K in {64, 128, 256}, N in {128, 1024}).
    void gemm(Sched& sc, id<MTLBuffer> A, id<MTLBuffer> C, NSUInteger w_off, NSUInteger b_off,
              int M, int N, int K, int act) {
        id<MTLComputeCommandEncoder> enc = sc.enc;
        PdGemmParams gp{M, N, K, act, cfg.leaky_slope};
        [enc setBuffer:A offset:0 atIndex:0];
        wbuf(enc, w_off, 1);
        wbuf(enc, b_off, 2);
        [enc setBuffer:C offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        go(enc, p_gemm, (NSUInteger)(N / 64), (NSUInteger)((M + 31) / 32), 128);
    }

    void chan_stats(Sched& sc, id<MTLBuffer> y, id<MTLBuffer> st, int B, int T, int C) {
        PdStatParams sp{T, C, cfg.inorm_eps};
        [sc.enc setBuffer:y offset:0 atIndex:0];
        [sc.enc setBuffer:st offset:0 atIndex:1];
        [sc.enc setBytes:&sp length:sizeof(sp) atIndex:2];
        go(sc.enc, p_chan_stats, (NSUInteger)((C + 31) / 32), (NSUInteger)B, 256);
    }

    void conv5(Sched& sc, id<MTLBuffer> y, id<MTLBuffer> st, int layer, id<MTLBuffer> out,
               int B, int Tin, int Cin, int Tp) {
        PdConv5Params cp{Tin, Cin, Tp, cfg.leaky_slope};
        id<MTLComputeCommandEncoder> enc = sc.enc;
        [enc setBuffer:y offset:0 atIndex:0];
        [enc setBuffer:st offset:0 atIndex:1];
        wbuf(enc, o_norm[layer], 2);
        wbuf(enc, o_cw[layer], 3);
        wbuf(enc, o_cb[layer], 4);
        [enc setBuffer:out offset:0 atIndex:5];
        [enc setBytes:&cp length:sizeof(cp) atIndex:6];
        go(enc, p_conv5, (NSUInteger)((Tp + 15) / 16), (NSUInteger)B, 192);
    }

    // Encodes the PyanNet forward for B chunks already copied into b_wav. Returns the
    // buffer holding the requested stage.
    id<MTLBuffer> encode_segment(Sched& sc, int B, int N, int stage, int lstm_slice) {
        const SegDims d = seg_dims(N);
        const int F = d.F;
        const size_t BF = (size_t)B * (size_t)F;
        id<MTLBuffer> wav = b_wav.buf;
        id<MTLBuffer> wst = ensure(b_wstats, (size_t)B * 8);
        id<MTLBuffer> y0 = ensure(b_y0, (size_t)B * d.T0p * SINC_C * 4);
        id<MTLBuffer> st0 = ensure(b_st0, (size_t)B * SINC_C * 8);
        id<MTLBuffer> y1 = ensure(b_y1, (size_t)B * d.T1p * CONV_CP * 4);
        id<MTLBuffer> st1 = ensure(b_st1, (size_t)B * CONV_CP * 8);
        id<MTLBuffer> y2 = ensure(b_y2, BF * CONV_CP * 4);
        id<MTLBuffer> st2 = ensure(b_st2, (size_t)B * CONV_CP * 8);
        id<MTLBuffer> x = ensure(b_x, BF * CONV_CP * 4);
        id<MTLBuffer> gxb = ensure(b_gx, BF * 2 * GATES * 4);
        id<MTLBuffer> ls[2] = {ensure(b_lstm[0], BF * 2 * HID * 4), ensure(b_lstm[1], BF * 2 * HID * 4)};
        id<MTLBuffer> hs = ensure(b_h, (size_t)B * 2 * HID * 4);
        id<MTLBuffer> cs = ensure(b_c, (size_t)B * 2 * HID * 4);
        if (!wst || !y0 || !st0 || !y1 || !st1 || !y2 || !st2 || !x || !gxb || !ls[0] || !ls[1] || !hs || !cs) {
            return nil;
        }
        id<MTLComputeCommandEncoder> enc = sc.enc;

        PdWavParams wp{N, cfg.inorm_eps};
        [enc setBuffer:wav offset:0 atIndex:0];
        [enc setBuffer:wst offset:0 atIndex:1];
        [enc setBytes:&wp length:sizeof(wp) atIndex:2];
        go(enc, p_wav_stats, (NSUInteger)B, 1, 1024);

        PdSincParams spp{N, d.T0p, wn_w, wn_b};
        [enc setBuffer:wav offset:0 atIndex:0];
        [enc setBuffer:wst offset:0 atIndex:1];
        wbuf(enc, o_filters, 2);
        [enc setBuffer:y0 offset:0 atIndex:3];
        [enc setBytes:&spp length:sizeof(spp) atIndex:4];
        go(enc, p_sinc, (NSUInteger)((d.T0p + 15) / 16), (NSUInteger)B, 192);
        sc.cut();

        chan_stats(sc, y0, st0, B, d.T0p, SINC_C);
        conv5(sc, y0, st0, 0, y1, B, d.T0p, SINC_C, d.T1p);
        chan_stats(sc, y1, st1, B, d.T1p, CONV_CP);
        conv5(sc, y1, st1, 1, y2, B, d.T1p, CONV_CP, F);
        chan_stats(sc, y2, st2, B, F, CONV_CP);
        PdNormParams np{(int)(BF * CONV_CP), CONV_CP, cfg.leaky_slope};
        int Tf = F;
        enc = sc.enc;
        [enc setBuffer:y2 offset:0 atIndex:0];
        [enc setBuffer:st2 offset:0 atIndex:1];
        wbuf(enc, o_norm[2], 2);
        [enc setBuffer:x offset:0 atIndex:3];
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc setBytes:&Tf length:sizeof(Tf) atIndex:5];
        go(enc, p_norm, (NSUInteger)((np.total + 255) / 256), 1, 256);
        sc.cut();
        if (stage == STAGE_FEATURES) return x;

        const int slice = lstm_slice > 0 ? lstm_slice : F;
        id<MTLBuffer> in = x;
        int K = CONV_CP;
        for (int l = 0; l < cfg.lstm_layers; ++l) {
            id<MTLBuffer> out = ls[l & 1];
            gemm(sc, in, gxb, o_wih[(size_t)l], o_bias[(size_t)l], (int)BF, 2 * GATES, K, 0);
            for (int s0 = 0; s0 < F; s0 += slice) {
                PdLstmParams lp{F, s0, std::min(slice, F - s0)};
                enc = sc.enc;
                [enc setBuffer:gxb offset:0 atIndex:0];
                wbuf(enc, o_whh[(size_t)l], 1);
                [enc setBuffer:out offset:0 atIndex:2];
                [enc setBuffer:hs offset:0 atIndex:3];
                [enc setBuffer:cs offset:0 atIndex:4];
                [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                go(enc, p_lstm, (NSUInteger)B, 2, GATES);
                sc.cut();
            }
            in = out;
            K = 2 * HID;
        }
        if (stage == STAGE_LSTM) return in;

        id<MTLBuffer> h0 = ensure(b_head0, BF * HID * 4);
        id<MTLBuffer> h1 = ensure(b_head1, BF * HID * 4);
        id<MTLBuffer> out = ensure(b_out, BF * (size_t)cfg.num_classes * 4);
        if (!h0 || !h1 || !out) return nil;
        gemm(sc, in, h0, o_l0w, o_l0b, (int)BF, HID, 2 * HID, 1);
        gemm(sc, h0, h1, o_l1w, o_l1b, (int)BF, HID, HID, 1);
        PdClsParams cp{(int)BF, cfg.num_classes};
        enc = sc.enc;
        [enc setBuffer:h1 offset:0 atIndex:0];
        wbuf(enc, o_cls_w, 1);
        wbuf(enc, o_cls_b, 2);
        [enc setBuffer:out offset:0 atIndex:3];
        [enc setBytes:&cp length:sizeof(cp) atIndex:4];
        go(enc, p_cls, (NSUInteger)((BF + 7) / 8), 1, 256);
        return out;
    }

    int segment(const float* wav, int B, int N, int stage, int mode, float* out, double* ms) {
        auto t0 = std::chrono::steady_clock::now();
        if (cfg.family != FAMILY_PYANNET) {
            g_last_error = "tf_pd_segment_f32 needs a PyanNet (segmentation) .tfw";
            return -1;
        }
        if (!wav || !out || B <= 0 || N <= 0 || (size_t)N > MAX_SAMPLES || seg_dims(N).F < 1 ||
            (stage != STAGE_OUTPUT && stage != STAGE_FEATURES && stage != STAGE_LSTM) ||
            (mode != MODE_THROUGHPUT && mode != MODE_UI_GUARD)) {
            g_last_error = "Invalid tf_pd_segment_f32 arguments (B > 0, N long enough for one frame, stage 0-2, mode 0 or -2)";
            return -1;
        }
        const int F = seg_dims(N).F;
        const int width = stage == STAGE_OUTPUT ? cfg.num_classes : (stage == STAGE_FEATURES ? CONV_CP : 2 * HID);
        const bool guard = mode == MODE_UI_GUARD;
        const int sub = guard ? std::min(B, 2) : B;
        @autoreleasepool {
            for (int b0 = 0; b0 < B; b0 += sub) {
                const int nb = std::min(sub, B - b0);
                id<MTLBuffer> wb = ensure(b_wav, (size_t)nb * (size_t)N * 4);
                if (!wb) {
                    g_last_error = "Failed to allocate the waveform buffer";
                    return -1;
                }
                std::memcpy([wb contents], wav + (size_t)b0 * N, (size_t)nb * N * 4);
                Sched sc(ctx.queue, guard);
                id<MTLBuffer> res = encode_segment(sc, nb, N, stage, guard ? 64 : 0);
                if (!res) {
                    [sc.enc endEncoding];
                    g_last_error = "Failed to allocate segmentation workspace";
                    return -1;
                }
                if (!sc.finish(g_last_error)) return -1;
                std::memcpy(out + (size_t)b0 * F * width, [res contents], (size_t)nb * F * width * 4);
            }
        }
        if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    // ---------------------------------------------------------------- WeSpeaker
    void conv(Sched& sc, id<MTLBuffer> X, NSUInteger x_off, id<MTLBuffer> Y, NSUInteger y_off,
              id<MTLBuffer> R, NSUInteger r_off, NSUInteger w_off, NSUInteger b_off,
              int B, int H, int W, int Cin, int Cout, int ksize, int stride, bool relu) {
        const int Ho = (H - 1) / stride + 1, Wo = (W - 1) / stride + 1;
        PdConvParams cp{B, H, W, Ho, Wo, Cin, Cout, ksize, stride, ksize / 2, R ? 1 : 0, relu ? 1 : 0};
        id<MTLComputeCommandEncoder> enc = sc.enc;
        [enc setBuffer:X offset:x_off atIndex:0];
        wbuf(enc, w_off, 1);
        wbuf(enc, b_off, 2);
        [enc setBuffer:(R ? R : X) offset:(R ? r_off : x_off) atIndex:3];
        [enc setBuffer:Y offset:y_off atIndex:4];
        [enc setBytes:&cp length:sizeof(cp) atIndex:5];
        const int M = B * Ho * Wo;
        // pd_conv_32x64 (BM 32, BN 64) for Cout >= 64, pd_conv_64x32 (BM 64, BN 32) for Cout 32.
        const bool wide = Cout >= 64;
        const int bm = wide ? 32 : 64, bn = wide ? 64 : 32;
        go(enc, wide ? p_conv64 : p_conv32, (NSUInteger)(Cout / bn), (NSUInteger)((M + bm - 1) / bm), 128);
    }

    // conv() with ksize 3, stride 1 and ReLU, for the weights of pack_winograd(). Strips of
    // tiles keep the planes in the system cache.
    void winograd(Sched& sc, id<MTLBuffer> X, id<MTLBuffer> Y, id<MTLBuffer> R, NSUInteger r_off,
                  NSInteger g_off, NSUInteger b_off, int B, int H, int W, int C) {
        const int tiles = B * ((H + 3) / 4) * ((W + 3) / 4), strip = WINO_STRIP / C;
        id<MTLComputeCommandEncoder> enc = sc.enc;
        for (int first = 0; first < tiles; first += strip) {
            const int rows = (std::min(strip, tiles - first) + 7) / 8 * 8;
            PdWinoParams wp{B, H, W, C, first, rows, R ? 1 : 0};
            [enc setBuffer:X offset:0 atIndex:0];
            [enc setBuffer:b_planes[0].buf offset:0 atIndex:1];
            [enc setBytes:&wp length:sizeof(wp) atIndex:2];
            go(enc, p_wino_in, (NSUInteger)((rows * C + 255) / 256), 1, 256);
            [enc setBuffer:b_planes[0].buf offset:0 atIndex:0];
            [enc setBuffer:b_wino offset:(NSUInteger)g_off atIndex:1];
            [enc setBuffer:b_planes[1].buf offset:0 atIndex:2];
            [enc setBytes:&wp length:sizeof(wp) atIndex:3];
            go(enc, p_wino_gemm, (NSUInteger)(C / 16 * ((rows + 31) / 32)), 36, 32);
            [enc setBuffer:b_planes[1].buf offset:0 atIndex:0];
            wbuf(enc, b_off, 1);
            [enc setBuffer:(R ? R : X) offset:r_off atIndex:2];
            [enc setBuffer:Y offset:0 atIndex:3];
            [enc setBytes:&wp length:sizeof(wp) atIndex:4];
            go(enc, p_wino_out, (NSUInteger)((rows * C + 255) / 256), 1, 256);
        }
    }

    id<MTLBuffer> encode_embed(Sched& sc, int B, int N, const float* mask, int S, int Fw, int stage,
                               int convs_per_slice) {
        const int T = fbank_frames(N);
        id<MTLBuffer> fb = ensure(b_fb, (size_t)B * T * MELS * 4);
        id<MTLBuffer> fmean = ensure(b_fmean, (size_t)B * MELS * 4);
        if (!fb || !fmean) return nil;
        id<MTLComputeCommandEncoder> enc = sc.enc;
        PdFbankParams fp{N, T, cfg.waveform_scale, cfg.preemphasis, cfg.log_floor};
        [enc setBuffer:b_wav.buf offset:0 atIndex:0];
        wbuf(enc, o_window, 1);
        wbuf(enc, o_twiddle, 2);
        wbuf(enc, o_mel, 3);
        wbuf(enc, o_mel_range, 4);
        [enc setBuffer:fb offset:0 atIndex:5];
        [enc setBytes:&fp length:sizeof(fp) atIndex:6];
        go(enc, p_fbank, (NSUInteger)T, (NSUInteger)B, 256);
        if (stage == STAGE_FEATURES) return fb;
        PdMeanParams mp{T};
        [enc setBuffer:fb offset:0 atIndex:0];
        [enc setBuffer:fmean offset:0 atIndex:1];
        [enc setBytes:&mp length:sizeof(mp) atIndex:2];
        go(enc, p_fbank_mean, (NSUInteger)B, 1, 128);

        // Three rotating activation buffers sized for stage 1 (+ slack for odd-width rounding);
        // the stride-2 block of later stages keeps conv1 output and shortcut in one buffer.
        const size_t act_bytes = act_item_bytes(T) * (size_t)B;
        id<MTLBuffer> act[3] = {ensure(b_act[0], act_bytes), ensure(b_act[1], act_bytes), ensure(b_act[2], act_bytes)};
        if (!act[0] || !act[1] || !act[2]) return nil;
        for (Buf& planes : b_planes)
            if (!ensure(planes, (size_t)36 * WINO_STRIP * 4)) return nil;
        PdStemParams stp{MELS, T};
        [enc setBuffer:fb offset:0 atIndex:0];
        [enc setBuffer:fmean offset:0 atIndex:1];
        wbuf(enc, o_stem_w, 2);
        wbuf(enc, o_stem_b, 3);
        [enc setBuffer:act[0] offset:0 atIndex:4];
        [enc setBytes:&stp length:sizeof(stp) atIndex:5];
        go(enc, p_stem, (NSUInteger)((MELS * T + 255) / 256), (NSUInteger)B, 256);

        int xi = 0, H = MELS, W = T, convs = 0;
        for (const BlockOffs& bo : blocks) {
            const int mi = (xi + 1) % 3, oi = (xi + 2) % 3;
            const int Ho = (H - 1) / bo.stride + 1, Wo = (W - 1) / bo.stride + 1;
            const size_t mid_bytes = ((size_t)B * Ho * Wo * bo.cout * 4 + 255) / 256 * 256;
            if (bo.g1 >= 0)
                winograd(sc, act[xi], act[mi], nil, 0, bo.g1, bo.c1b, B, H, W, bo.cout);
            else
                conv(sc, act[xi], 0, act[mi], 0, nil, 0, bo.c1w, bo.c1b, B, H, W, bo.cin, bo.cout, 3, bo.stride, true);
            id<MTLBuffer> R = act[xi];
            NSUInteger r_off = 0;
            if (bo.has_short) {
                conv(sc, act[xi], 0, act[mi], mid_bytes, nil, 0, bo.sw, bo.sb, B, H, W, bo.cin, bo.cout, 1,
                     bo.stride, false);
                R = act[mi];
                r_off = mid_bytes;
            }
            if (bo.g2 >= 0)
                winograd(sc, act[mi], act[oi], R, r_off, bo.g2, bo.c2b, B, Ho, Wo, bo.cout);
            else
                conv(sc, act[mi], 0, act[oi], 0, R, r_off, bo.c2w, bo.c2b, B, Ho, Wo, bo.cout, bo.cout, 3, 1, true);
            convs += bo.has_short ? 3 : 2;
            if (convs_per_slice > 0 && convs >= convs_per_slice) {
                sc.cut();
                convs = 0;
            }
            xi = oi;
            H = Ho;
            W = Wo;
        }

        const int Tp = W;
        const int has_w = mask ? 1 : 0;
        const int Sx = mask ? S : 1;
        id<MTLBuffer> mb = ensure(b_mask, mask ? (size_t)B * S * Fw * 4 : 256);
        id<MTLBuffer> ib = ensure(b_widx, (size_t)Tp * 4);
        id<MTLBuffer> out = ensure(b_out, (size_t)B * Sx * EMB * 4);
        if (!mb || !ib || !out) return nil;
        std::vector<int> idx;
        if (mask) {
            nearest_index(Fw, Tp, idx);
            std::memcpy([ib contents], idx.data(), (size_t)Tp * 4);
        }
        PdPoolParams pp{Tp, mask ? Fw : 1, Sx, has_w};
        enc = sc.enc;
        [enc setBuffer:act[xi] offset:0 atIndex:0];
        [enc setBuffer:mb offset:0 atIndex:1];
        [enc setBuffer:ib offset:0 atIndex:2];
        wbuf(enc, o_seg1_w, 3);
        wbuf(enc, o_seg1_b, 4);
        [enc setBuffer:out offset:0 atIndex:5];
        [enc setBytes:&pp length:sizeof(pp) atIndex:6];
        go(enc, p_tstp, (NSUInteger)Sx, (NSUInteger)B, 1024);
        return out;
    }

    int embed(const float* wav, int B, int N, const float* mask, int S, int Fw, int stage, int mode,
              float* out, double* ms) {
        auto t0 = std::chrono::steady_clock::now();
        if (cfg.family != FAMILY_WESPEAKER) {
            g_last_error = "tf_pd_embed_f32 needs a WeSpeaker (embedding) .tfw";
            return -1;
        }
        const int T = fbank_frames(N);
        const int Tp = halve(halve(halve(T > 0 ? T : 1)));
        if (!wav || !out || B <= 0 || N < cfg.min_num_samples || (size_t)N > MAX_SAMPLES || Tp > POOL_TMAX ||
            (mask && (S < 1 || S > MAX_SPEAKERS || Fw < 1 || (size_t)Fw > MAX_SAMPLES)) ||
            (stage != STAGE_OUTPUT && stage != STAGE_FEATURES) ||
            (mode != MODE_THROUGHPUT && mode != MODE_UI_GUARD)) {
            g_last_error = "Invalid tf_pd_embed_f32 arguments (B > 0, 400 <= N, pooled frames <= 2048, 1 <= S <= 64, stage 0-1, mode 0 or -2)";
            return -1;
        }
        const int Sx = mask ? S : 1;
        const size_t per = stage == STAGE_FEATURES ? (size_t)T * MELS : (size_t)Sx * EMB;
        const bool guard = mode == MODE_UI_GUARD;
        const int sub = guard ? 1 : (int)std::clamp<size_t>(ACT_BUDGET / act_item_bytes(T), 1, (size_t)B);
        @autoreleasepool {
            for (int b0 = 0; b0 < B; b0 += sub) {
                const int nb = std::min(sub, B - b0);
                id<MTLBuffer> wb = ensure(b_wav, (size_t)nb * (size_t)N * 4);
                if (!wb) {
                    g_last_error = "Failed to allocate the waveform buffer";
                    return -1;
                }
                std::memcpy([wb contents], wav + (size_t)b0 * N, (size_t)nb * N * 4);
                const float* msub = mask ? mask + (size_t)b0 * S * Fw : nullptr;
                if (msub) {
                    id<MTLBuffer> mb = ensure(b_mask, (size_t)nb * S * Fw * 4);
                    if (!mb) {
                        g_last_error = "Failed to allocate the mask buffer";
                        return -1;
                    }
                    std::memcpy([mb contents], msub, (size_t)nb * S * Fw * 4);
                }
                Sched sc(ctx.queue, guard);
                id<MTLBuffer> res = encode_embed(sc, nb, N, msub, S, Fw, stage, guard ? 6 : 0);
                if (!res) {
                    [sc.enc endEncoding];
                    g_last_error = "Failed to allocate embedding workspace";
                    return -1;
                }
                if (!sc.finish(g_last_error)) return -1;
                std::memcpy(out + (size_t)b0 * per, [res contents], (size_t)nb * per * 4);
            }
        }
        if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }
};

}  // namespace

extern "C" {

const char* tf_pd_last_error() { return g_last_error.c_str(); }

void tf_pd_destroy(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        auto* eng = static_cast<Engine*>(handle);
        tfmetal::unmap_weights(eng->weights);
        tfmetal::destroy_context(eng->ctx);
        delete eng;
    }
}

void* tf_pd_create(const char* msl_path, const char* tfw_path) {
    @autoreleasepool {
        if (!tfw_path || tfw_path[0] == '\0') {
            g_last_error = "Invalid .tfw path passed to tf_pd_create";
            return nullptr;
        }
        std::string p_msl = tfmetal::resolve_shader_path(msl_path, "tf_pyannote_diar.metal", "pyannote_diar");
        std::string msl;
        if (!tfmetal::read_text_file(p_msl, msl, g_last_error)) return nullptr;
        auto* eng = new Engine();
        if (!parse_manifest(std::string(tfw_path) + ".json", eng->cfg, eng->offsets, eng->sizes, g_last_error) ||
            !config_supported(eng->cfg, g_last_error)) {
            delete eng;
            return nullptr;
        }
        char archive_buf[96];
        snprintf(archive_buf, sizeof(archive_buf), "pyannote_diar_%016llx.metallib",
                 (unsigned long long)fnv1a64(msl));
        if (!tfmetal::init_context(eng->ctx, msl, tfmetal::archive_cache_path(archive_buf))) {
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
        bool ok = eng->cfg.family == FAMILY_PYANNET ? eng->bind_pyannet() : eng->bind_wespeaker();
        if (!ok) {
            g_last_error = !eng->missing_key.empty() ? "Missing tensor in .tfw manifest: " + eng->missing_key
                         : !eng->bounds_err.empty() ? eng->bounds_err
                         : eng->ctx.last_error;
            tf_pd_destroy(eng);
            return nullptr;
        }
        tfmetal::save_archive(eng->ctx);
        return eng;
    }
}

int tf_pd_get_info(void* handle, PyannoteDiarInfo* info) {
    if (!handle || !info) {
        g_last_error = "Null engine handle or info pointer";
        return -1;
    }
    const auto* eng = static_cast<const Engine*>(handle);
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
        info->lstm_kreg = 64;
        info->feat_dim = CONV_CP;
    } else {
        info->embed_dim = c.embed_dim;
        info->min_num_samples = c.min_num_samples;
        info->feat_dim = MELS;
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
    int f = eng->cfg.family == FAMILY_PYANNET ? seg_dims(n_samples).F : fbank_frames(n_samples);
    return f > 0 ? f : -1;
}

int tf_pd_segment_f32(void* handle, const float* wav, int B, int N, int stage, int mode, float* out,
                      double* out_ms) {
    if (!handle) {
        g_last_error = "Null engine handle";
        return -1;
    }
    return static_cast<Engine*>(handle)->segment(wav, B, N, stage, mode, out, out_ms);
}

int tf_pd_embed_f32(void* handle, const float* wav, int B, int N, const float* weights, int S, int Fw,
                    int stage, int mode, float* out, double* out_ms) {
    if (!handle) {
        g_last_error = "Null engine handle";
        return -1;
    }
    return static_cast<Engine*>(handle)->embed(wav, B, N, weights, S, Fw, stage, mode, out, out_ms);
}

}  // extern "C"
