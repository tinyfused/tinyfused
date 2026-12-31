// SPDX-License-Identifier: MIT
#import "tf_metal_core.h"
#include "tf_vieneu_pipeline.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

static thread_local std::string g_last_error;

struct Metal {
    struct View {
        id<MTLBuffer> buffer = nil;
        size_t start = 0;
        explicit operator bool() const { return buffer != nil; }
    };

    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    tfmetal::MappedWeights mapped;
    std::mutex mutex;
    std::unordered_map<std::string, size_t> offsets, lengths;
    std::unordered_map<std::string, int> settings;
    std::unordered_map<std::string, id<MTLComputePipelineState>> kernels;
    id<MTLComputePipelineState> gemm_no_bias, gemm_bias, codec_gemm_no_bias, codec_gemm_bias;
    id<MTLComputePipelineState> gemv_kernels[3][2];
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> encoder;
    std::vector<id<MTLCommandBuffer>> earlier;
    bool interactive = false;
    bool bf12_disabled = false;

    ~Metal() {
        abort();
        m4.destroy();
        tfmetal::unmap_weights(mapped);
        tfmetal::destroy_context(ctx);
    }

    void init(const char* common, const char* engine, const char* path) {
        std::string base, own, err;
        if (!tfmetal::read_text_file(tfmetal::resolve_shader_path(common, "tf_metal_common.metal"), base, err) ||
            !tfmetal::read_text_file(tfmetal::resolve_shader_path(engine, "tf_vieneu_tts.metal", "vieneu_tts"), own, err))
            throw std::runtime_error(err);
        if (!tfmetal::init_context(ctx, base + "\n" + own, tfmetal::archive_cache_path("vieneu_tts.metalarc")))
            throw std::runtime_error(ctx.last_error);
        if (!tfmetal::mmap_weights(ctx, path, mapped))
            throw std::runtime_error(ctx.last_error);
        const std::string manifest = std::string(path) + ".json";
        NSData* data = [NSData dataWithContentsOfFile:@(manifest.c_str())];
        NSError* error = nil;
        NSDictionary* json = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:&error] : nil;
        if (![json isKindOfClass:[NSDictionary class]] || ![json[@"format"] isEqual:@"tfw_vieneu_tts"])
            throw std::runtime_error("Invalid VieNeu weight manifest");
        for (NSString* key in @[@"acoustic_layers", @"speaker", @"codec_channels"]) {
            NSNumber* value = json[key];
            if (![value isKindOfClass:[NSNumber class]] || value.doubleValue != value.intValue)
                throw std::runtime_error("Invalid VieNeu manifest setting");
            settings.emplace(key.UTF8String, value.intValue);
        }
        NSDictionary* entries = json[@"tensors"];
        if (![entries isKindOfClass:[NSDictionary class]]) throw std::runtime_error("Missing tensor spans");
        for (NSString* key in entries) {
            NSDictionary* entry = entries[key];
            if (![entry isKindOfClass:[NSDictionary class]] ||
                ![entry[@"offset"] isKindOfClass:[NSNumber class]] ||
                ![entry[@"nbytes"] isKindOfClass:[NSNumber class]])
                throw std::runtime_error("Malformed tensor span");
            offsets.emplace(key.UTF8String, [entry[@"offset"] unsignedLongLongValue]);
            lengths.emplace(key.UTF8String, [entry[@"nbytes"] unsignedLongLongValue]);
        }
        const int float_output = 5;
        const bool bias = true, no_bias = false;
        gemm_no_bias = tfmetal::make_pipeline(ctx, @"gemm_sg_f16_16x32", &float_output, 1, &no_bias, 1, 1, 0);
        gemm_bias = tfmetal::make_pipeline(ctx, @"gemm_sg_f16_16x32", &float_output, 1, &bias, 1, 1, 0);
        codec_gemm_no_bias = tfmetal::make_pipeline(ctx, @"vt_codec_gemm_tile", &float_output, 1, &no_bias, 1, 1, 0);
        codec_gemm_bias = tfmetal::make_pipeline(ctx, @"vt_codec_gemm_tile", &float_output, 1, &bias, 1, 1, 0);
        if (!gemm_no_bias || !gemm_bias || !codec_gemm_no_bias || !codec_gemm_bias) throw std::runtime_error(ctx.last_error);
        const char* disable = std::getenv("TF_METAL_DISABLE_BF12");
        bf12_disabled = disable && std::strcmp(disable, "1") == 0;
        for (int format = 0; format < 3; ++format) {
            for (int epi = 0; epi < 2; ++epi) {
                int constants[] = {format, epi};
                auto kernel = tfmetal::make_pipeline(ctx, @"vt_gemv", constants, 2, nullptr, 0, 0, 40);
                if (!kernel) throw std::runtime_error(ctx.last_error);
                gemv_kernels[format][epi] = kernel;
            }
        }
        for (const char* name : {"vt_cast", "vt_embed", "vt_slot", "vt_norm", "vt_qkv", "vt_residual",
                                "vt_act", "vt_dequant", "vt_patch", "vt_mono", "vt_advance", "vt_sample",
                                "vt_attend_decode", "vt_attend_prefill", "vt_codec_qkv", "vt_codec_gelu", "vt_codec_attend"}) {
            auto kernel = tfmetal::make_pipeline(ctx, @(name));
            if (!kernel) throw std::runtime_error(ctx.last_error);
            kernels.emplace(name, kernel);
        }
        m4.init(ctx);
        tfmetal::save_archive(ctx);
    }

    int setting(const char* name) const { return settings.at(name); }
    View blob() const { return {mapped.buf, 0}; }
    size_t offset(View v) const { return v.start; }
    View sub(View v, size_t start) const { return {v.buffer, v.start + start}; }

    View weight(const std::string& name, size_t bytes) const {
        std::string missing;
        size_t start = tfmetal::tfw_require(offsets, name, missing);
        if (!missing.empty() || (start & 255) || lengths.at(name) != bytes ||
            !tfmetal::tfw_range_ok(mapped, start, bytes))
            throw std::runtime_error("Invalid weight tensor " + name);
        return {mapped.buf, start};
    }

    size_t validate_escapes(View ptr, int rows, int cols, const std::string& name) const {
        const auto* p = reinterpret_cast<const int*>(static_cast<const char*>(mapped.ptr) + ptr.start);
        if (p[0] != 0) throw std::runtime_error("Invalid escape pointer for " + name);
        for (int i = 0; i < rows; ++i)
            if (p[i + 1] < p[i] || p[i + 1] - p[i] > cols)
                throw std::runtime_error("Invalid escape pointer for " + name);
        const size_t count = size_t(p[rows]);
        const View col = weight(name + ".ec", 2 * std::max<size_t>(1, count));
        const auto* values = reinterpret_cast<const uint16_t*>(static_cast<const char*>(mapped.ptr) + col.start);
        if (std::any_of(values, values + count, [cols](uint16_t c) { return c >= cols; }))
            throw std::runtime_error("Invalid escape column for " + name);
        return std::max<size_t>(1, count);
    }

    View alloc(size_t size) {
        auto buffer = [ctx.device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!buffer) throw std::runtime_error("Metal allocation failed");
        return {buffer, 0};
    }

    void release(View& view) { view = {}; }
    void upload(View v, const void* src, size_t n) { std::memcpy(static_cast<char*>(v.buffer.contents) + v.start, src, n); }
    void download(View v, void* dst, size_t n) { std::memcpy(dst, static_cast<char*>(v.buffer.contents) + v.start, n); }

    void begin(bool paced) { interactive = paced; }
    void open() {
        if (encoder) return;
        cb = [ctx.queue commandBuffer];
        encoder = [cb computeCommandEncoder];
        if (!encoder) throw std::runtime_error("Could not encode Metal command buffer");
    }
    void submit() {
        [encoder endEncoding];
        encoder = nil;
        [cb commit];
    }
    void slice() {
        if (!interactive || !encoder) return;
        submit();
        // Keep only one buffer in flight in interactive mode.
        tfmetal::wait_until_done(cb);
        std::string error;
        if (tfmetal::cb_failed(cb, error)) throw std::runtime_error(error);
        cb = nil;
    }
    void finish() {
        if (encoder) submit();
        if (cb) {
            tfmetal::wait_until_done(cb);
            std::string error;
            if (tfmetal::cb_chain_failed(cb, earlier, error)) throw std::runtime_error(error);
        }
        cb = nil;
    }
    void abort() noexcept {
        if (encoder) { [encoder endEncoding]; encoder = nil; }
        cb = nil;
        earlier.clear();
    }

    void arg(unsigned index, View v) { [encoder setBuffer:v.buffer offset:v.start atIndex:index]; }
    template <typename T>
    void arg(unsigned index, const T& v) { [encoder setBytes:&v length:sizeof(T) atIndex:index]; }

    template <typename... Args>
    void dispatch(id<MTLComputePipelineState> state, MTLSize grid, int threads, const Args&... args) {
        open();
        [encoder setComputePipelineState:state];
        unsigned index = 0;
        (arg(index++, args), ...);
        [encoder dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }

    template <typename... Args>
    void launch(const char* name, int groups, int threads, const Args&... args) {
        dispatch(kernels.at(name), MTLSizeMake(groups, 1, 1), threads, args...);
    }

    void gemm(View x, View weight, View y, int rows, int n, int k, View bias, bool fp32) {
        if (!fp32 && m4.ready) {
            open();
            if (m4.encode(encoder, x.buffer, x.start, weight.buffer, weight.start,
                          bias ? bias.buffer : nil, bias ? bias.start : 0, (bool)bias,
                          y.buffer, y.start, rows, n, k, tfmetal::M4_EPI_FLOAT)) {
                return;
            }
        }
        struct { int m, n, k; float scale; } p{rows, n, k, 1.0f};
        auto kernel = fp32 ? (bias ? codec_gemm_bias : codec_gemm_no_bias) : (bias ? gemm_bias : gemm_no_bias);
        dispatch(kernel, MTLSizeMake((n + 31) / 32, (rows + 15) / 16, 1),
                 64, x, weight, bias ? bias : x, y, p);
    }
    void gemv(View x, const vieneu::Matrix<View>& w, View y, vieneu::Gemv p) {
        if (p.format == 2 && bf12_disabled) p.format = 0;
        const View a = p.format == 0 ? w.f : p.format == 1 ? w.q : w.hi;
        const View b = p.format == 1 ? w.scale : p.format == 2 ? w.lo : w.f;
        dispatch(gemv_kernels[p.format][p.epi], MTLSizeMake((p.n + 3) / 4, 1, 1), 128,
                 x, a, b, w.ptr, w.col, w.val, y, p);
    }

    void attention(View q, View k, View v, View out, View position, const vieneu::Attend& p, bool fp32) {
        if (fp32) {
            dispatch(kernels.at("vt_codec_attend"), MTLSizeMake((p.rows + 15) / 16, p.heads, 1),
                     64, q, k, v, out, p);
        } else if (p.rows == 1) {
            launch("vt_attend_decode", p.heads, 128, q, k, v, out, position, p);
        } else {
            dispatch(kernels.at("vt_attend_prefill"), MTLSizeMake((p.rows + 31) / 32, p.heads, 1),
                     128, q, k, v, out, p);
        }
    }

    template <typename F>
    void replay(bool, int, F&& f) { f(); }
};

using Engine = vieneu::Pipeline<Metal>;
}  // namespace

extern "C" void* tf_vieneu_tts_create(const char* common, const char* engine, const char* path) {
    @autoreleasepool {
        try {
            if (!path) throw std::invalid_argument("Missing weights path");
            auto e = std::make_unique<Engine>();
            e->gpu.init(common, engine, path);
            e->bind();
            return e.release();
        } catch (const std::exception& error) {
            g_last_error = error.what();
            return nullptr;
        }
    }
}

extern "C" void tf_vieneu_tts_destroy(void* handle) {
    @autoreleasepool { delete static_cast<Engine*>(handle); }
}

#define VT_CALL_GUARD(e) const std::lock_guard<std::mutex> guard((e)->gpu.mutex)
#include "tf_vieneu_api.h"
