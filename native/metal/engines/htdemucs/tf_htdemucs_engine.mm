// SPDX-License-Identifier: MIT
#import "tf_metal_core.h"
#include "engines/tf_htdemucs_forward.h"
#include "engines/tf_acestep_htdemucs_flash.h"
#include "tf_tfw_format.h"

#include <cstring>
#include <memory>
#include <mutex>

namespace {

using namespace htdemucs;
thread_local std::string last_error;

uint64_t unsigned_int(id item) {
    if (![item isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)item) == CFBooleanGetTypeID())
        throw std::runtime_error("Expected an integer in HTDemucs manifest");
    NSNumber* value = item;
    if ([value compare:@0] == NSOrderedAscending ||
        !std::strchr("cCsSiIlLqQ", *value.objCType))
        throw std::runtime_error("Expected a nonnegative integer in HTDemucs manifest");
    return [value unsignedLongLongValue];
}

class MetalEngine {
public:
    Config cfg{};
    std::mutex mutex;

    ~MetalEngine() {
        m4.destroy();
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        if (device != 0) throw std::runtime_error("Metal HTDemucs uses the system default GPU");
        NSString* sidecar = [NSString stringWithUTF8String:(std::string(path) + ".json").c_str()];
        NSData* data = [NSData dataWithContentsOfFile:sidecar];
        if (!data) throw std::runtime_error("Unable to read HTDemucs manifest");
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![root isKindOfClass:NSDictionary.class])
            throw std::runtime_error("Invalid HTDemucs manifest");
        NSDictionary* json = root;
        NSArray* sources = json[@"source_names"];
        if (![json[@"format"] isEqual:@"tfw_htdemucs"] || unsigned_int(json[@"version"]) != 1 ||
            ![json[@"config"] isKindOfClass:NSDictionary.class] ||
            ![json[@"tensors"] isKindOfClass:NSDictionary.class] ||
            ![json[@"offsets"] isKindOfClass:NSDictionary.class] ||
            ![sources isKindOfClass:NSArray.class] || sources.count != 4)
            throw std::runtime_error("Invalid HTDemucs manifest");
        for (int i = 0; i < 4; ++i) {
            if (![sources[i] isEqual:[NSString stringWithUTF8String:source_names[i]]])
                throw std::runtime_error("Invalid HTDemucs source order");
        }
        NSDictionary* config = json[@"config"];
        cfg = Config::read([&](const char* key, int lo, int hi) {
            uint64_t value = unsigned_int(config[[NSString stringWithUTF8String:key]]);
            if (value < uint64_t(lo) || value > uint64_t(hi))
                throw std::runtime_error(std::string("Invalid HTDemucs ") + key);
            return int(value);
        });

        std::string msl, err;
        std::string source = tfmetal::resolve_shader_path(shader, "tf_htdemucs.metal", "htdemucs");
        if (source.empty() || !tfmetal::read_text_file(source, msl, err))
            throw std::runtime_error(err.empty() ? "Unable to resolve tf_htdemucs.metal" : err);
        msl.insert(0, tfaudio::metal4_flash);
        auto archive = "htdemucs_" + std::to_string(tfcommon::tfw_fnv1a64(msl)) + ".metallib";
        if (!tfmetal::init_context(ctx, msl, tfmetal::archive_cache_path(archive)))
            throw std::runtime_error(ctx.last_error);
        if (!tfmetal::mmap_weights(ctx, path, weights))
            throw std::runtime_error(ctx.last_error);
        if (unsigned_int(json[@"total_bytes"]) != weights.raw_size)
            throw std::runtime_error("HTDemucs weight file size does not match manifest");

        NSDictionary* tensors = json[@"tensors"], *offsets = json[@"offsets"];
        if (tensors.count != offsets.count)
            throw std::runtime_error("Invalid HTDemucs offset table");
        for (NSString* key in tensors) {
            NSDictionary* tensor = tensors[key];
            if (![tensor isKindOfClass:NSDictionary.class] ||
                ![tensor[@"shape"] isKindOfClass:NSArray.class] ||
                ![tensor[@"dtype"] isKindOfClass:NSString.class])
                throw std::runtime_error("Invalid HTDemucs tensor descriptor");
            uint64_t off = unsigned_int(tensor[@"offset"]), bytes = unsigned_int(tensor[@"nbytes"]);
            if (!bytes || off % 256 || !tfmetal::tfw_range_ok(weights, off, bytes) ||
                unsigned_int(offsets[key]) != off)
                throw std::runtime_error("Invalid HTDemucs tensor span");
            TensorSpec spec{size_t(off), size_t(bytes), {}, [tensor[@"dtype"] UTF8String]};
            for (id dim in tensor[@"shape"]) {
                uint64_t size = unsigned_int(dim);
                if (!size || size > INT32_MAX) throw std::runtime_error("Invalid HTDemucs tensor shape");
                spec.shape.push_back(int(size));
            }
            manifest.emplace(key.UTF8String, std::move(spec));
        }
        validate_spans(manifest);
        graph = std::make_unique<Graph>(cfg, 1, manifest);
        for (size_t i = 0; i < kernel_names.size(); ++i) {
            std::string name = kernel_names[i];
            if (i == size_t(Kernel::Attention)) {
                int tile = 8;
                while (tile < cfg.bottom_channels / cfg.t_heads) tile *= 2;
                name += "_" + std::to_string(tile);
            }
            pipes[i] = tfmetal::make_pipeline(ctx, [NSString stringWithUTF8String:name.c_str()]);
            if (!pipes[i]) throw std::runtime_error(ctx.last_error);
        }
        if (supports_float_decoder(cfg, cfg.segment_samples)) {
            auto load = [&](NSString* name) {
                auto pipeline = tfmetal::make_pipeline(ctx, name);
                if (!pipeline) throw std::runtime_error(ctx.last_error);
                if (pipeline.maxTotalThreadsPerThreadgroup < threads)
                    throw std::runtime_error("The GPU cannot run the outer level of HTDemucs");
                return pipeline;
            };
            pipes[size_t(Kernel::OuterIn)] = load(@"ht_outer_in");
            pipes[size_t(Kernel::OuterOut)] = load(@"ht_outer_out");
            pipes[size_t(Kernel::OuterTranspose)] = load(@"ht_outer_transpose");
            const int enc = 2 * cfg.context_enc + 1, dec = 2 * cfg.context + 1;
            for (ConvShape s : {ConvShape{4, 8, 1}, {2, 1, 8}, {48, enc, enc}, {48, 1, enc},
                                {48, dec, dec}, {48, 1, dec}})
                if (!outer_conv[s])
                    outer_conv[s] = load([NSString stringWithFormat:@"ht_outer_conv_%d_%dx%d", s[0], s[1], s[2]]);
        }
        token_norm = tfmetal::make_pipeline(ctx, @"ht_norm_tokens");
        dconv_48 = tfmetal::make_pipeline(ctx, @"ht_dconv_48");
        dconv_96 = tfmetal::make_pipeline(ctx, @"ht_dconv_96");
        dconv_out_48 = tfmetal::make_pipeline(ctx, @"ht_dconv_out_48");
        dconv_out_96 = tfmetal::make_pipeline(ctx, @"ht_dconv_out_96");
        if (token_norm.threadExecutionWidth != 32 || token_norm.maxTotalThreadsPerThreadgroup < 128)
            token_norm = nil;
        m4.init(ctx);
        if (m4.ready && cfg.bottom_channels / cfg.t_heads == 64) {
            attention_m4 = tfmetal::make_pipeline(ctx, @"ht_attention_m4");
            if (!attention_m4) throw std::runtime_error(ctx.last_error);
        }
        tfmetal::save_archive(ctx);
    }

    void run(const float* audio, int length, float* stems, bool interactive) {
        if (graph->samples != length) {
            const bool fused = m4.ready &&
                dconv_48.maxTotalThreadsPerThreadgroup >= 128 && dconv_96.maxTotalThreadsPerThreadgroup >= 128 &&
                dconv_out_48.maxTotalThreadsPerThreadgroup >= 256 &&
                dconv_out_96.maxTotalThreadsPerThreadgroup >= 256;
            const auto path = fused ? DispatchPath::Metal4 : DispatchPath::Portable;
            graph = std::make_unique<Graph>(cfg, length, manifest, path, Precision::FloatOuter);
        }
        size_t in_bytes = size_t(length) * 2 * sizeof(float);
        size_t out_bytes = size_t(length) * cfg.sources * 2 * sizeof(float);
        reserve(input, in_bytes, MTLResourceStorageModeShared);
        reserve(output, out_bytes, MTLResourceStorageModeShared);
        reserve(arena, graph->arena_bytes, MTLResourceStorageModePrivate);
        std::memcpy(input.contents, audio, in_bytes);
        pacer.reset(interactive);
        try {
            for (auto op : graph->operations) {
                if (op.kernel == Kernel::Attention) {
                    const bool fused = attention_m4 && !interactive;
                    op.groups = ceil_div(op.p.m, fused ? 32 : 8) * op.p.k;
                    op.lanes = fused ? 128 : 32;
                }
                if (use_token_norm(op.kernel, op.p)) {
                    op.groups = ceil_div(op.groups, 4);
                    op.lanes = 128;
                }
                if (op.kernel == Kernel::Gemm) {
                    gemm(op);
                    continue;
                }
                int slice = pacer.groups(op);
                for (int first = 0; first < op.groups; first += slice) {
                    int groups = std::min(slice, op.groups - first);
                    pacer.queue(Pacer::dispatch_cost(op, groups), [&] { finish(); });
                    Params p = op.p;
                    p.base = first;
                    dispatch(op.kernel, groups, op.lanes, p, op.args);
                }
            }
            finish();
        } catch (...) {
            if (encoder) [encoder endEncoding];
            encoder = nil;
            command = nil;
            throw;
        }
        if (m4.m4_ctx.archive_dirty) m4.save_archive();
        std::memcpy(stems, output.contents, out_bytes);
    }

private:
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    tfmetal::MappedWeights weights;
    Manifest manifest;
    std::unique_ptr<Graph> graph;
    std::array<id<MTLComputePipelineState>, size_t(Kernel::Count)> pipes{};
    using ConvShape = std::array<int, 3>;  // Input channels, frequency taps and time taps.
    std::map<ConvShape, id<MTLComputePipelineState>> outer_conv;
    id<MTLComputePipelineState> token_norm = nil, attention_m4 = nil;
    id<MTLComputePipelineState> dconv_48 = nil, dconv_96 = nil;
    id<MTLComputePipelineState> dconv_out_48 = nil, dconv_out_96 = nil;
    id<MTLBuffer> input = nil, output = nil, arena = nil;
    id<MTLCommandBuffer> command = nil;
    id<MTLComputeCommandEncoder> encoder = nil;
    Pacer pacer;

    void reserve(id<MTLBuffer> __strong& buffer, size_t bytes, MTLResourceOptions options) {
        if (buffer.length >= bytes) return;
        id<MTLBuffer> fresh = [ctx.device newBufferWithLength:bytes options:options];
        if (!fresh) throw std::runtime_error("Could not allocate HTDemucs Metal scratch");
        buffer = fresh;
    }

    id<MTLBuffer> buffer(Ref ref) const {
        switch (ref.location) {
            case Ref::Input: return input;
            case Ref::Output: return output;
            case Ref::Arena: return arena;
            default: return weights.buf;
        }
    }

    void start() {
        if (encoder) return;
        command = [ctx.queue commandBuffer];
        encoder = [command computeCommandEncoder];
        if (!encoder) throw std::runtime_error("Could not create HTDemucs Metal encoder");
    }

    void finish() {
        if (!command) return;
        [encoder endEncoding];
        encoder = nil;
        auto submitted = command;
        command = nil;
        [submitted commit];
        tfmetal::wait_until_done(submitted);
        std::string err;
        if (tfmetal::cb_failed(submitted, err)) throw std::runtime_error(err);
    }

    void dispatch(Kernel kernel, int groups, int lanes, Params p, const std::array<Ref, 8>& args) {
        start();
        auto pipeline = use_token_norm(kernel, p) ? token_norm : pipes[size_t(kernel)];
        if (kernel == Kernel::Attention && lanes == 128) pipeline = attention_m4;
        if (kernel == Kernel::OuterConv) pipeline = outer_conv.at({p.c, p.kf, p.kt});
        if (kernel == Kernel::Unfold && p.mode == DConvProjection) pipeline = p.c == 48 ? dconv_48 : dconv_96;
        if (kernel == Kernel::Unfold && p.mode == DConvOutput)
            pipeline = p.c == 48 ? dconv_out_48 : dconv_out_96;
        [encoder setComputePipelineState:pipeline];
        for (size_t i = 0; i < 7; ++i)  // only CUDA kernels take an eighth buffer
            [encoder setBuffer:buffer(args[i]) offset:args[i].off atIndex:i];
        [encoder setBytes:&p length:sizeof(p) atIndex:7];
        [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(lanes, 1, 1)];
    }

    bool use_token_norm(Kernel kernel, const Params& p) const {
        return kernel == Kernel::Norm && p.k == Token && p.c % 4 == 0 && token_norm;
    }

    void gemm(const Dispatch& op) {
        int slice = pacer.rows(op);
        for (int first = 0; first < op.p.m; first += slice) {
            Params p = op.p;
            p.m = std::min(slice, op.p.m - first);
            pacer.queue(Pacer::gemm_cost(p, p.m), [&] { finish(); });
            start();
            auto args = op.args;
            args[0] = args[0].shifted(size_t(first) * p.k * 2);
            args[3] = args[3].shifted(size_t(first) * p.n * (p.mode == Residual || p.mode == StoreFloat ? 4 : 2));
            Ref x = args[0], w = args[1], b = args[2], y = args[3];
            p.fp32 = b.location != Ref::Unused;
            int epi = p.mode == Residual ? tfmetal::M4_EPI_RESIDUAL
                : p.mode == Gelu ? tfmetal::M4_EPI_GELU_EXACT
                : p.mode == PairedGlu ? tfmetal::M4_EPI_GLU
                : p.mode == StoreFloat ? tfmetal::M4_EPI_FLOAT : tfmetal::M4_EPI_STORE;
            if (m4.encode(encoder, buffer(x), x.off, buffer(w), w.off, buffer(b), b.off,
                          p.fp32, buffer(y), y.off, p.m, p.n, p.k, epi))
                continue;
            if (p.mode == PairedGlu) {
                Ref expanded = args[4];
                args[3] = expanded;
                p.n *= 2;
                p.mode = Store;
                dispatch(Kernel::Gemm, ceil_div(p.m, 32) * ceil_div(p.n, 64), threads, p, args);
                Params point{};
                point.f = 1;
                point.t = p.m;
                point.c = p.n / 2;
                point.mode = Glu;
                dispatch(Kernel::Point, ceil_div(point.t * point.c, threads), threads, point,
                         {expanded, {}, y});
            } else {
                dispatch(Kernel::Gemm, ceil_div(p.m, 32) * ceil_div(p.n, 64), threads, p, args);
            }
        }
    }
};

} // namespace

extern "C" {

const char* tf_htdemucs_last_error() { return last_error.c_str(); }

void* tf_htdemucs_create(const char* path, const char* shader, int device) {
    @autoreleasepool {
        try {
            last_error.clear();
            if (!path || !*path) throw std::runtime_error("Missing HTDemucs weight path");
            auto engine = std::make_unique<MetalEngine>();
            engine->init(path, shader, device);
            return engine.release();
        } catch (const std::exception& e) {
            last_error = e.what();
            return nullptr;
        }
    }
}

void tf_htdemucs_destroy(void* handle) {
    @autoreleasepool {
        delete static_cast<MetalEngine*>(handle);
    }
}

int tf_htdemucs_separate(void* handle, const float* audio, int length, int mode, float* stems) {
    @autoreleasepool {
        try {
            last_error.clear();
            if (!handle || !audio || !stems || length <= 0 ||
                !std::all_of(audio, audio + size_t(2) * length, [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("Expected nonempty finite stereo PCM for HTDemucs");
            auto& engine = *static_cast<MetalEngine*>(handle);
            std::lock_guard<std::mutex> guard(engine.mutex);
            separate_track(engine.cfg, audio, length, stems, [&](const float* in, int n, float* out) {
                engine.run(in, n, out, mode != 0);
            });
            return 0;
        } catch (const std::exception& e) {
            last_error = e.what();
            return -1;
        }
    }
}

} // extern "C"
