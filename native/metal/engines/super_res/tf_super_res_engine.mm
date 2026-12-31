// SPDX-License-Identifier: MIT
#import "tf_metal_core.h"
#include "engines/tf_super_res_manifest.h"
#include "engines/tf_super_res_winograd.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

namespace {

using namespace super_res;
thread_local std::string last_error;

size_t as_size(id value, const std::string& field) {
    require([value isKindOfClass:NSNumber.class] &&
            CFGetTypeID((__bridge CFTypeRef)value) == CFNumberGetTypeID() &&
            !CFNumberIsFloatType((__bridge CFNumberRef)value) && [value compare:@0] != NSOrderedAscending,
            "Expected a nonnegative integer for " + field);
    return [value unsignedLongLongValue];
}

float as_float(id value, const std::string& field) {
    require([value isKindOfClass:NSNumber.class] &&
            CFGetTypeID((__bridge CFTypeRef)value) == CFNumberGetTypeID(),
            "Expected a number for " + field);
    return [value floatValue];
}

class Manifest {
public:
    explicit Manifest(const char* path) {
        NSString* sidecar = [NSString stringWithUTF8String:(std::string(path) + ".json").c_str()];
        NSData* data = [NSData dataWithContentsOfFile:sidecar];
        require(data != nil, "Unable to read super_res manifest");
        id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        require([parsed isKindOfClass:NSDictionary.class], "Invalid super_res manifest JSON");
        json = parsed;
        require([json[@"tensors"] isKindOfClass:NSDictionary.class], "Invalid super_res tensor table");
        tensors = json[@"tensors"];
        if (has("offsets")) {
            require([json[@"offsets"] isKindOfClass:NSDictionary.class], "Invalid super_res offsets");
            offsets = json[@"offsets"];
            require(offsets.count == tensors.count, "Unexpected super_res offsets");
        }
    }

    bool has(const char* key) const { return get(key) != nil; }
    size_t bytes(const char* key) const { return as_size(get(key), key); }
    int integer(const char* key) const {
        const auto n = bytes(key);
        require(n <= size_t(INT32_MAX), std::string("Invalid super_res ") + key);
        return int(n);
    }
    int opt_int(const char* key, int fallback) const { return has(key) ? integer(key) : fallback; }
    float number(const char* key) const { return as_float(get(key), key); }
    std::string str(const char* key) const {
        id value = get(key);
        require([value isKindOfClass:NSString.class], std::string("Missing or invalid ") + key);
        const char* text = [value UTF8String];
        return std::string(text, [value lengthOfBytesUsingEncoding:NSUTF8StringEncoding]);
    }
    std::array<float, 3> rgb_mean() const {
        id v = get("rgb_mean");
        require([v isKindOfClass:NSArray.class] && [v count] == 3, "Invalid super_res RGB mean");
        NSArray* values = v;
        return {as_float(values[0], "rgb_mean"), as_float(values[1], "rgb_mean"),
                as_float(values[2], "rgb_mean")};
    }
    size_t tensor_count() const { return tensors.count; }

    size_t tensor(const std::string& name, int rows, int cols, size_t nbytes) const {
        NSString* key = [NSString stringWithUTF8String:name.c_str()];
        id value = tensors[key];
        require([value isKindOfClass:NSDictionary.class], "Missing or malformed tensor " + name);
        NSDictionary* entry = value;
        id shape = entry[@"shape"];
        require([entry[@"dtype"] isEqual:(cols ? @"float16" : @"float32")] &&
                as_size(entry[@"nbytes"], name) == nbytes && [shape isKindOfClass:NSArray.class] &&
                [shape count] == (cols ? 2u : 1u) && as_size(shape[0], name) == size_t(rows) &&
                (!cols || as_size(shape[1], name) == size_t(cols)), "Invalid tensor metadata for " + name);
        const size_t offset = as_size(entry[@"offset"], name);
        if (offsets) require(as_size(offsets[key], name) == offset, "Inconsistent offset for " + name);
        return offset;
    }

private:
    NSDictionary* json = nil;
    NSDictionary* tensors = nil;
    NSDictionary* offsets = nil;
    id get(const char* key) const { return json[[NSString stringWithUTF8String:key]]; }
};

enum Kernel {
    Prepare, Pack, Pointwise, Columns, Gemm, Epilogue, Direct, WinogradInput,
    WinogradInput48, WinogradMatrix, WinogradOutput,
    Winograd4Input, Winograd4Input48, Winograd4Float, Winograd4Half, Winograd4Half48, KernelCount
};
constexpr const char* names[] = {
    "sr_prepare", "sr_pack", "sr_point", "sr_columns", "sr_gemm", "sr_epilogue", "sr_direct",
    "sr_winograd_input", "sr_winograd_input48", "sr_winograd_matrix", "sr_winograd_output",
    "sr_winograd4_input", "sr_winograd4_input48", "sr_winograd4_output_float",
    "sr_winograd4_output_half", "sr_winograd4_output_half48"
};
static_assert(sizeof(names) / sizeof(*names) == KernelCount);

// SR80 specializes the 6-block anime RRDBNet at 256x256. Keep its extra
// pipelines and paired RGB projection out of all other inference plans.
struct SR80 {
    using Pipeline = id<MTLComputePipelineState>;
    Pipeline input, output, body32, body64, rgb, nearest_in, nearest_mm, nearest_out;
    id<MTLBuffer> pair_buffer;

    explicit SR80(tfmetal::Context& ctx, const Plan& plan, const tfmetal::MappedWeights& weights) {
        auto compile = [&](NSString* name) {
            auto kernel = tfmetal::make_pipeline(ctx, name);
            require(kernel != nil, ctx.last_error);
            return kernel;
        };
        input = compile(@"sr80_input");
        output = compile(@"sr80_output");
        body32 = compile(@"sr80_body32");
        body64 = compile(@"sr80_body64");
        rgb = compile(@"sr80_rgb");
        nearest_in = compile(@"sr_nearest_input");
        nearest_mm = compile(@"sr_nearest_m4");
        nearest_out = compile(@"sr_nearest_output");
        // Combine two neighboring R,G,B,0 rows as eight outputs. Each
        // spatial filter reads three of four vertically adjacent pixels.
        const auto& last = plan.layers.back();
        require(last.in == 64 && last.out == 3 && last.kernel == 3 && !plan.cfg.span,
                "The paired projection requires a 64-to-RGB RRDBNet");
        constexpr size_t original = 8*576, paired = 8*768;
        pair_buffer = [ctx.device newBufferWithLength:2*(original+paired)
                             options:MTLResourceStorageModeShared];
        require(pair_buffer != nil, "Unable to allocate RGB weights");
        auto* original_weights = static_cast<const uint8_t*>(weights.ptr) + last.weight;
        auto* target = static_cast<uint16_t*>(pair_buffer.contents);
        std::memcpy(target, original_weights, original*2);
        std::memset(target+original, 0, paired*2);
        for (int j=0; j<2; ++j)
            for (int c=0; c<3; ++c)
                std::memcpy(target + original + (j*4+c)*768 + j*192,
                            target + c*576, 576*2);

    }

    static bool supports(const Config& cfg) {
        return !cfg.span && cfg.blocks == 6 && cfg.channels == 64 && cfg.growth == 32 &&
               cfg.scale == 4 && cfg.unshuffle == 1;
    }

    // Only the two nearest upsampling layers and the following HR convolution
    // use short strips. Workspace offsets are relative to the strip.
    static bool split(const WinogradParams& batch) {
        const auto& c = batch.conv;
        if (c.up != 2 && c.iw != 1024) return false;
        require(batch.rows == 16384 && batch.first == 0 && batch.tile == 4 &&
                batch.stride == 64 && c.ic == 64 && c.oc == 64 && c.n == 64 &&
                c.iw == c.ih && c.is == 64 && c.os == 64 && c.oo == 0 &&
                c.ker == 3 && c.act == Leaky && batch.start % batch.rows == 0 &&
                ((c.up == 2 && (c.iw == 256 || c.iw == 512)) || (c.up == 1 && c.iw == 1024)),
                "Unexpected SR80 strip geometry");
        return true;
    }

    void nearest(id<MTLComputeCommandEncoder> enc, const WinogradParams& p,
                 id<MTLBuffer> src, id<MTLBuffer> columns, id<MTLBuffer> accum,
                 id<MTLBuffer> transformed, size_t coeff, id<MTLBuffer> weights,
                 size_t bias, id<MTLBuffer> dst) {
        const MTLSize work = MTLSizeMake(512 * 16, 1, 1);
        [enc setComputePipelineState:nearest_in];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:columns offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreads:work threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:nearest_mm];
        [enc setBuffer:columns offset:0 atIndex:0];
        [enc setBuffer:transformed offset:coeff atIndex:1];
        [enc setBuffer:accum offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 8, 25)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:nearest_out];
        [enc setBuffer:accum offset:0 atIndex:0];
        [enc setBuffer:weights offset:bias atIndex:1];
        [enc setBuffer:dst offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreads:work threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
};

class MetalEngine {
public:
    std::mutex mutex;
    std::unique_ptr<Plan> plan;

    ~MetalEngine() {
        m4.destroy();
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        require(device == 0, "Metal super_res uses the system default GPU");
        std::string msl, error;
        auto source = tfmetal::resolve_shader_path(shader, "tf_super_res.metal", "super_res");
        require(!source.empty(), "Unable to resolve tf_super_res.metal");
        require(tfmetal::read_text_file(source, msl, error), error);
        uint64_t hash = 14695981039346656037ull;
        for (unsigned char c : msl) hash = (hash ^ c) * 1099511628211ull;
        const auto archive = tfmetal::archive_cache_path("super_res_" + std::to_string(hash) + ".metallib");
        if (!tfmetal::init_context(ctx, msl, archive)) throw std::runtime_error(ctx.last_error);
        if (!tfmetal::mmap_weights(ctx, path, weights)) throw std::runtime_error(ctx.last_error);
        plan = std::make_unique<Plan>(bind_manifest(Manifest(path), weights.raw_size, [&](size_t off, size_t n) {
            return tfmetal::tfw_range_ok(weights, off, n);
        }));
        for (int i = 0; i < KernelCount; ++i) {
            kernels[i] = tfmetal::make_pipeline(ctx, [NSString stringWithUTF8String:names[i]]);
            if (!kernels[i]) throw std::runtime_error(ctx.last_error);
        }
        f4 = winograd_f4_enabled(true);
        const char* disable = std::getenv("TF_METAL_DISABLE_M4");
        if (ctx.has_metal4 && (!disable || std::strcmp(disable, "1") != 0)) {
            winograd_fused_m4 = tfmetal::make_pipeline(ctx, @"sr_winograd_fused_m4_32x32");
            winograd_span_m4 = tfmetal::make_pipeline(ctx, @"sr_winograd_fused_m4_32x48");
            span_projection_m4 = tfmetal::make_pipeline(ctx, @"sr_span_projection_m4");
            require(winograd_fused_m4 && winograd_span_m4 && span_projection_m4, ctx.last_error);
            if (f4) {
                winograd4_m4_32 = tfmetal::make_pipeline(ctx, @"sr_winograd4_m4_32x32");
                winograd4_rows = plan->cfg.span ? 32 : 64;
                winograd4_m4_64 = tfmetal::make_pipeline(ctx, winograd4_rows == 64 ?
                                      @"sr_winograd4_m4_64x64" : @"sr_winograd4_m4_32x64");
                require(winograd4_m4_32 && winograd4_m4_64, ctx.last_error);
            }
        }
        if (const size_t bytes = layout_winograd_weights(*plan, f4, false)) {
            winograd_weights = [ctx.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            require(winograd_weights != nil, "Unable to allocate super_res Winograd weights");
            auto* target = static_cast<uint8_t*>(winograd_weights.contents);
            auto* source_weights = static_cast<const uint8_t*>(weights.ptr);
            for (const auto& layer : plan->layers) {
                if (layer.winograd_weight[0] >= bytes) continue;
                for (int tile = 2; tile <= (f4 ? 4 : 2); tile += 2)
                    store_winograd_weights(layer, reinterpret_cast<const _Float16*>(source_weights + layer.weight),
                                          tile, target + layer.winograd_weight[tile == 4]);
            }
        }
        m4.init(ctx);
        tfmetal::save_archive(ctx);
    }

    bool run(const void* input, int h, int w, int dtype, bool interactive, void* output,
             bool request_sr80 = false) {
        use_sr80 = request_sr80 && h == 256 && w == 256 && dtype == 2 && !interactive &&
                   winograd4_m4_32 && winograd4_m4_64 && SR80::supports(plan->cfg);
        if (use_sr80 && !sr80) sr80 = std::make_unique<SR80>(ctx, *plan, weights);

        validate_image(input, h, w, dtype, output, plan->cfg.scale);
        const size_t input_bytes = size_t(h) * w * 3 * (dtype ? 4 : 1);
        const size_t output_bytes = input_bytes * plan->cfg.scale * plan->cfg.scale;
        reserve(Slot::Image, input_bytes, MTLResourceStorageModeShared);
        reserve(Slot::Result, output_bytes, MTLResourceStorageModeShared);
        std::memcpy(buffer(Slot::Image).contents, input, input_bytes);
        ImageParams previous{};
        for_tiles(plan->cfg, w, h, dtype, interactive, [&](ImageParams p) {
            @autoreleasepool {
                const bool reuse = same_region(previous, p);
                int u = p.unshuffle;
                if (!reuse) {
                    WinogradScratch scratch(plan->cfg);
                    scratch.fused_f2 = winograd_fused_m4 != nil;
                    scratch.f4 = f4;
                    scratch.reserve(Slot::Input, size_t(p.tw) * p.th * pad8(3 * u * u) * 2);
                    plan->forward(scratch, p.tw, p.th);
                    for (size_t i = 0; i < slot(Slot::Image); ++i)
                        reserve(static_cast<Slot>(i), scratch.bytes[i], MTLResourceStorageModePrivate);
                }

                id<MTLCommandBuffer> command = [ctx.queue commandBuffer];
                enc = [command computeCommandEncoder];
                require(enc != nil, "Unable to create super_res Metal encoder");
                if (!reuse) {
                    items(Prepare, p.tw * p.th * pad8(3 * u * u), p, {Slot::Image, Slot::Input});
                    plan->forward(*this, p.tw, p.th);
                    previous = p;
                }
                if (plan->cfg.span) p.unshuffle = 0;
                items(Pack, p.cw * p.ch * 3, p, {Slot::Mixed, Slot::Result});
                [enc endEncoding];
                enc = nil;
                [command commit];
                tfmetal::wait_until_done(command);
                std::string error;
                if (tfmetal::cb_failed(command, error)) throw std::runtime_error(error);
            }
        }, use_sr80 ? 256 : 128);
        std::memcpy(output, buffer(Slot::Result).contents, output_bytes);
        m4.save_archive();
        return use_sr80;
    }

    void point(PointParams p, Slot a, Slot b, Slot c, Slot d, Slot out) {
        winograd_cache.clear();
        items(Pointwise, p.rows * (p.mode == Concat ? p.offset : p.stride / 4), p, {a, b, c, d, out});
    }

    bool project_span(const Conv& layer, ConvParams p, Slot a, Slot b, Slot c, Slot d) {
        if (!span_projection_m4 || p.oc != 48) return false;
        [enc setComputePipelineState:span_projection_m4];
        [enc setBuffer:buffer(a) offset:0 atIndex:0];
        [enc setBuffer:buffer(b) offset:0 atIndex:1];
        [enc setBuffer:buffer(c) offset:0 atIndex:2];
        [enc setBuffer:buffer(d) offset:0 atIndex:3];
        [enc setBuffer:weights.buf offset:layer.weight atIndex:4];
        [enc setBuffer:weights.buf offset:layer.bias atIndex:5];
        [enc setBuffer:buffer(Slot::Head) offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((p.iw * p.ih + 31) / 32, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }

    void conv(const Conv& layer, Slot input, Slot output, ConvParams p, Slot skip) {
        if (use_winograd(p)) {
            winograd_cache.encode(p, input, winograd_tile_size(p, f4), [&](const WinogradParams& batch) {
                const Slot residual = skip == Slot::Count ? input : skip;
                if (!use_sr80 || !SR80::split(batch))
                    return winograd(layer, input, output, residual, batch);
                auto strip = batch;
                strip.rows = 512;
                for (int i = 0; i < batch.rows; i += strip.rows) {
                    strip.start = batch.start + i;
                    winograd(layer, input, output, residual, strip);
                }
            });
            return;
        }
        winograd_cache.clear();
        const int rows = p.iw * p.ih * p.up * p.up;
        for (p.start = 0; p.start < rows; p.start += p.rows) {
            p.rows = std::min(gemm_rows, rows - p.start);
            // The direct tile is faster for the aligned SPAN and RRDB shapes.
            const bool use_direct = p.ker == 3 && p.ic % 16 == 0 && p.rows >= 256;
            const Slot matrix = p.ker == 1 || use_direct ? input : Slot::Columns;
            const size_t x_offset = p.ker == 1 ? size_t(p.start) * p.k * 2 : 0;
            if (p.ker == 3 && !use_direct) items(Columns, p.rows * (p.k / 8), p, {input, matrix});

            const bool contiguous = p.oo == 0 && p.os == p.n;
            const bool fused = contiguous && p.act <= Silu;
            const auto temp = fused ? output : Slot::Accum;
            const auto tmp_offset = fused ? size_t(p.start) * p.n * 2 : 0;
            const int epi = !fused ? tfmetal::M4_EPI_FLOAT :
                            p.act == Silu ? tfmetal::M4_EPI_SILU : tfmetal::M4_EPI_STORE;
            const Slot base = skip == Slot::Count ? input : skip;
            if (!use_direct && p.rows >= 2048 &&
                m4.encode(enc, buffer(matrix), x_offset, weights.buf, layer.weight,
                          weights.buf, layer.bias, true, buffer(temp), tmp_offset,
                          p.rows, p.n, p.k, epi, 1.0f, false, false)) {
                if (!fused)
                    items(Epilogue, p.rows * (contiguous ? p.n : p.oc), p, {temp, base, output});
                continue;
            }
            bind_conv(use_direct ? Direct : Gemm, layer, matrix, output, x_offset, p);
            [enc setBuffer:buffer(base) offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((p.n + 31) / 32, (p.rows + 31) / 32, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

private:
    bool use_sr80 = false;
    std::unique_ptr<SR80> sr80;
    tfmetal::Context ctx;
    tfmetal::MappedWeights weights;
    tfmetal::M4Gemm m4;
    id<MTLBuffer> winograd_weights = nil;
    id<MTLComputePipelineState> winograd_fused_m4 = nil;
    id<MTLComputePipelineState> winograd_span_m4 = nil;
    id<MTLComputePipelineState> winograd4_m4_32 = nil;
    id<MTLComputePipelineState> winograd4_m4_64 = nil;
    id<MTLComputePipelineState> span_projection_m4 = nil;
    WinogradCache winograd_cache;
    bool f4 = false;
    int winograd4_rows = 32;
    std::array<id<MTLComputePipelineState>, KernelCount> kernels{};
    std::array<id<MTLBuffer>, slot(Slot::Count)> buffers{};
    id<MTLComputeCommandEncoder> enc = nil;

    id<MTLBuffer> buffer(Slot s) { return buffers[slot(s)]; }

    void winograd(const Conv& layer, Slot input, Slot output, Slot skip, const WinogradParams& p) {
        const bool large = p.tile == 4;
        const bool input48 = p.conv.ic == 48 && p.conv.is == 48 && p.first == 0;
        const bool span48 = p.conv.ic == 48 && p.conv.n == 48;
        const size_t coeff = layer.winograd_weight[large];
        if (use_sr80 && p.conv.up == 2) {
            sr80->nearest(enc, p, buffer(input), buffer(Slot::Columns), buffer(Slot::Accum),
                          winograd_weights, coeff, weights.buf, layer.bias, buffer(output));
            return;
        }
        items(large ? (input48 ? Winograd4Input48 : Winograd4Input) :
                      (input48 ? WinogradInput48 : WinogradInput),
              p.rows * ((p.conv.ic - p.first) / 4), p, {input, Slot::Columns});
        if (!large && winograd_fused_m4) {
            [enc setComputePipelineState:span48 ? winograd_span_m4 : winograd_fused_m4];
            [enc setBuffer:buffer(Slot::Columns) offset:0 atIndex:0];
            [enc setBuffer:winograd_weights offset:coeff atIndex:1];
            [enc setBuffer:weights.buf offset:layer.bias atIndex:2];
            [enc setBuffer:buffer(output) offset:0 atIndex:3];
            [enc setBuffer:buffer(skip) offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(span48 ? 1 : (p.conv.n + 31) / 32, (p.rows + 31) / 32, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        const bool m4_batch = large && winograd4_m4_32;
        const int cols = m4_batch ? (p.conv.n <= 32 ? 32 : 64) : 16;
        const int rows = cols == 64 ? winograd4_rows : 32;
        auto product = cols == 32 ? winograd4_m4_32 : winograd4_m4_64;
        if (use_sr80) product = cols == 32 ? sr80->body32 : sr80->body64;
        [enc setComputePipelineState:m4_batch ? product : kernels[WinogradMatrix]];
        [enc setBuffer:buffer(Slot::Columns) offset:0 atIndex:0];
        [enc setBuffer:winograd_weights offset:coeff atIndex:1];
        [enc setBuffer:buffer(Slot::Accum) offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((p.conv.n + cols - 1) / cols, (p.rows + rows - 1) / rows,
                                             winograd_points(p.tile))
              threadsPerThreadgroup:MTLSizeMake(rows * 4, 1, 1)];

        const int channels = p.conv.oo || p.conv.os != p.conv.n ? p.conv.oc : p.conv.n;
        const auto output_kernel = large ?
            (m4_batch ? (channels == 48 ? Winograd4Half48 : Winograd4Half) : Winograd4Float) :
            WinogradOutput;
        [enc setComputePipelineState:use_sr80 && large ? sr80->output : kernels[output_kernel]];
        [enc setBuffer:buffer(Slot::Accum) offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:layer.bias atIndex:1];
        [enc setBuffer:buffer(output) offset:0 atIndex:2];
        [enc setBuffer:buffer(skip) offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(p.rows * channels / (large ? 4 : 1), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    void reserve(Slot s, size_t bytes, MTLResourceOptions mode) {
        auto& current = buffers[slot(s)];
        if (bytes <= current.length) return;
        id<MTLBuffer> fresh = [ctx.device newBufferWithLength:bytes options:mode];
        require(fresh != nil, "Unable to allocate super_res Metal scratch");
        current = fresh;
    }

    template<class P>
    void items(Kernel op, int work, const P& p, std::initializer_list<Slot> args) {
        [enc setComputePipelineState:use_sr80 && op == Winograd4Input ? sr80->input : kernels[op]];
        NSUInteger i = 0;
        for (Slot s : args) [enc setBuffer:buffer(s) offset:0 atIndex:i++];
        [enc setBytes:&p length:sizeof(p) atIndex:i];
        [enc dispatchThreads:MTLSizeMake(work, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void bind_conv(Kernel op, const Conv& layer, Slot input, Slot output, size_t offset, const ConvParams& p) {
        const bool pair = use_sr80 && op == Direct && &layer == &plan->layers.back();
        [enc setComputePipelineState:pair ? sr80->rgb : kernels[op]];
        [enc setBuffer:buffer(input) offset:offset atIndex:0];
        [enc setBuffer:pair ? sr80->pair_buffer : weights.buf offset:pair ? 0 : layer.weight atIndex:1];
        [enc setBuffer:weights.buf offset:layer.bias atIndex:2];
        [enc setBuffer:buffer(output) offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
    }
};

} // namespace

extern "C" {

const char* tf_super_res_last_error() { return last_error.c_str(); }

void* tf_super_res_create(const char* path, const char* shader, int device) {
    @autoreleasepool {
        try {
            require(path && *path, "Missing super_res weight path");
            auto engine = std::make_unique<MetalEngine>();
            engine->init(path, shader, device);
            return engine.release();
        } catch (const std::exception& e) {
            last_error = e.what();
            return nullptr;
        }
    }
}

void tf_super_res_destroy(void* handle) {
    @autoreleasepool { delete static_cast<MetalEngine*>(handle); }
}

// dtype: 0 = RGB uint8, 1 = clamped float32, 2 = raw float32 output.
int tf_super_res_upscale_plan(void* handle, const void* input, int h, int w, int dtype,
                         int interactive, void* output, int* sr80) {
    @autoreleasepool {
        try {
            require(handle != nullptr, "Missing super_res engine");
            auto* engine = static_cast<MetalEngine*>(handle);
            std::lock_guard<std::mutex> guard(engine->mutex);
            const bool used = engine->run(input, h, w, dtype, interactive != 0, output, sr80 != nullptr);
            if (sr80) *sr80 = used;
            return 0;
        } catch (const std::exception& e) {
            last_error = e.what();
            return -1;
        }
    }
}

// Retain the original ABI and execution plan for direct callers.
int tf_super_res_upscale(void* handle, const void* input, int h, int w, int dtype,
                         int interactive, void* output) {
    return tf_super_res_upscale_plan(handle, input, h, w, dtype, interactive, output, nullptr);
}

} // extern "C"
