// SPDX-License-Identifier: MIT
#import "tf_metal_core.h"
#include "engines/tf_tabicl_forward.h"

#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>

namespace {

using namespace tabicl;
thread_local std::string last_error;

bool is_number(id value) {
    return [value isKindOfClass:NSNumber.class] &&
           CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID();
}

size_t unsigned_value(id value, const std::string& field) {
    if (!is_number(value) || CFNumberIsFloatType((__bridge CFNumberRef)value) ||
        [value compare:@0] == NSOrderedAscending)
        throw std::runtime_error("Invalid TabICL integer field " + field);
    return [value unsignedLongLongValue];
}

class MetalEngine {
public:
    Schedule schedule;
    std::mutex mutex;
    std::atomic<uint64_t> fp32_completions{0};

    ~MetalEngine() {
        m4.destroy();
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        if (device != 0) throw std::runtime_error("Metal TabICL uses the system default GPU");
        const auto sidecar = tfcommon::tfw_sidecar_path(path);
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:sidecar.c_str()]];
        id root = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
        if (![root isKindOfClass:NSDictionary.class])
            throw std::runtime_error("Invalid TabICL manifest");
        NSDictionary* json = root;
        if (![json[@"format"] isEqual:@"tfw_tabicl"] || json[@"offsets"] ||
            ![json[@"config"] isKindOfClass:NSDictionary.class] ||
            ![json[@"tensors"] isKindOfClass:NSDictionary.class])
            throw std::runtime_error("Invalid TabICL manifest");
        NSDictionary* config = json[@"config"];
        schedule.cfg.read([&](const char* name, int fallback) {
            id v = config[@(name)];
            if (!v) return fallback;
            const size_t n = unsigned_value(v, name);
            if (n > size_t(INT32_MAX)) throw std::runtime_error("Invalid TabICL integer field " + std::string(name));
            return int(n);
        }, [&](const char* name, float fallback) {
            id v = config[@(name)];
            if (!v) return fallback;
            if (!is_number(v)) throw std::runtime_error("Invalid TabICL numeric field " + std::string(name));
            return [v floatValue];
        });

        const auto bits = config[@"projection_bits"]
            ? unsigned_value(config[@"projection_bits"], "projection_bits") : 16;
        if (bits != 16 && bits != 32) throw std::runtime_error("Invalid TabICL projection precision");
        schedule.fp32 = bits == 32;
        const auto& cfg = schedule.cfg;
        if (schedule.fp32 && std::max({cfg.embed_dim/cfg.col_nhead, cfg.embed_dim/cfg.row_nhead,
                                       cfg.icl_dim/cfg.icl_nhead}) > 128)
            throw std::runtime_error("Unsupported FP32 TabICL head width");

        std::string source, error;
        auto file = tfmetal::resolve_shader_path(shader, "tf_tabicl.metal", "tabicl");
        if (file.empty()) throw std::runtime_error("Unable to resolve tf_tabicl.metal");
        if (!tfmetal::read_text_file(file, source, error)) throw std::runtime_error(error);
        if (schedule.fp32) source.insert(0, "#define TF_TABICL_FP32 1\n");
        const auto archive = "tabicl_" + std::to_string(tfcommon::tfw_fnv1a64(source)) + ".metallib";
        if (!tfmetal::init_context(ctx, source, tfmetal::archive_cache_path(archive)))
            throw std::runtime_error(ctx.last_error);
        if (!tfmetal::mmap_weights(ctx, path, weights))
            throw std::runtime_error(ctx.last_error);
        if (unsigned_value(json[@"total_bytes"], "total_bytes") != weights.raw_size)
            throw std::runtime_error("TabICL manifest size does not match the weight file");

        std::unordered_map<std::string, Tensor> manifest;
        NSDictionary* tensors = json[@"tensors"];
        for (NSString* key in tensors) {
            id t = tensors[key];
            if (![t isKindOfClass:NSDictionary.class] || ![t[@"shape"] isKindOfClass:NSArray.class] ||
                ![t[@"dtype"] isKindOfClass:NSString.class])
                throw std::runtime_error("Invalid TabICL tensor descriptor");
            std::string name([key UTF8String], [key lengthOfBytesUsingEncoding:NSUTF8StringEncoding]);
            NSString* dtype = t[@"dtype"];
            std::string type([dtype UTF8String], [dtype lengthOfBytesUsingEncoding:NSUTF8StringEncoding]);
            Tensor entry{unsigned_value(t[@"offset"], name), unsigned_value(t[@"nbytes"], name),
                         {}, std::move(type)};
            for (id dim in t[@"shape"]) {
                const size_t value = unsigned_value(dim, name);
                if (!value || value > size_t(INT32_MAX)) throw std::runtime_error("Invalid TabICL tensor shape");
                entry.shape.push_back(int(value));
            }
            if (!tfmetal::tfw_range_ok(weights, entry.offset, entry.bytes))
                throw std::runtime_error("TabICL tensor out of bounds: " + name);
            manifest.emplace(name, std::move(entry));
        }
        TensorTable table(std::move(manifest), weights.raw_size);
        schedule.bind(table);
        for (size_t j = 0; j < pipes.size(); ++j) {
            if (j != size_t(Kernel::Epi)) pipes[j] = pipeline(kernel_names[j]);
        }
        fallback = pipeline("tabicl_gemm");
        if (schedule.fp32) compactor = pipeline("tabicl_compact");
        else m4.init(ctx);
        const char* disable_m4 = std::getenv("TF_METAL_DISABLE_M4");
        if (ctx.has_metal4 && !(disable_m4 && std::strcmp(disable_m4, "1") == 0)) {
            if (schedule.fp32) float_gemm = pipeline("tabicl_float_m4");
            flash_m4 = pipeline("tabicl_flash_m4");
            context_m4_32 = pipeline("tabicl_context_m4_32");
            context_m4_128 = pipeline("tabicl_context_m4_128");
        }
        tfmetal::save_archive(ctx);
    }

    Reserve reserve(InputShape s) {
        std::array<size_t, Slots> sizes, held{};
        try {
            sizes = schedule.scratch(s);
        } catch (const SizeError&) {
            buffers.fill(nil);
            return Reserve::TooLarge;
        }
        sizes[GemmTemp] = 0;
        for (int j = Input; j < Slots; ++j) held[j] = [buffers[j] length];
        const size_t growth = Schedule::growth(sizes, held);
        if (!growth) return Reserve::Ready;
        // Past the working set Metal pages or fails in the middle of a command buffer.
        const size_t used = [ctx.device currentAllocatedSize], room = [ctx.device recommendedMaxWorkingSetSize];
        bool ready = *std::max_element(sizes.begin(), sizes.end()) <= [ctx.device maxBufferLength] &&
                     used <= room && growth <= room - used;
        for (int j = Input; ready && j < Slots; ++j) {
            if (sizes[j] <= held[j]) continue;
            const bool host = j == Input || j == Labels || j == Output;
            auto buffer = [ctx.device newBufferWithLength:sizes[j]
                                                   options:host ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
            if (buffer) buffers[j] = buffer;
            else ready = false;
        }
        if (!ready) buffers.fill(nil);
        return ready ? Reserve::Ready : Reserve::NoMemory;
    }

    void run(const float* x, const void* y, InputShape s, int dtype, bool interactive, float* out) {
        const auto sizes = schedule.scratch(s);
        if (reserve(s) != Reserve::Ready) throw std::runtime_error("Could not allocate TabICL Metal workspace");
        std::memcpy([buffers[Input] contents], x, sizes[Input]);
        std::memcpy([buffers[Labels] contents], y, sizes[Labels]);
        pacer.start(interactive);
        try {
            if (schedule.fp32 && schedule.cfg.embed_dim % 4 == 0)
                schedule.forward<true>(*this, s, dtype);
            else
                schedule.forward(*this, s, dtype);
            flush();
        } catch (...) {
            if (encoder) [encoder endEncoding];
            encoder = nil;
            command = nil;
            throw;
        }
        if (!schedule.fp32) m4.save_archive();
        std::memcpy(out, [buffers[Output] contents], sizes[Output]);
    }

    void items(Kernel op, int count, Params p, std::initializer_list<Ref> args) {
        group(op, (count+127)/128, 128, p, args);
    }

    void group(Kernel op, int count, int threads, Params p, std::initializer_list<Ref> args) {
        const auto cost = group_cost(op, threads, p);
        const int slice = pacer.slice(count, cost);
        for (int first = 0; first < count; first += slice) {
            const int work = std::min(slice, count-first);
            p.base = first * (elementwise(op) ? threads : 1);
            pacer.queue(work*cost, [&] { flush(); });
            launch(pipes[size_t(op)], work, threads, p, args);
        }
    }

    void attention(int batches, Params p, std::initializer_list<Ref> args) {
        const int width = p.d / p.heads;
        const auto bytes = schedule.projection_bytes();
        // Full-width FP32 tiles exceed threadgroup memory. The direct
        // context kernel masks the tail and needs no staging tile.
        const bool direct_context = !p.mode && p.keys >= 32 &&
                                    (schedule.fp32 || p.keys % 32 == 0);
        const bool fits = schedule.fp32 ? width <= 32 || (width == 128 && direct_context)
                                        : width <= 128;
        if (flash_m4 && fits) {
            constexpr int tile = 32;
            const int pitch = (width + tile - 1) / tile * tile;
            const auto direct = direct_context
                                    ? (width == 32 ? context_m4_32 : width == 128 ? context_m4_128 : nil)
                                    : nil;
            const size_t memory = direct ? 0 : 3 * tile * pitch * bytes +
                                                tile * tile * (sizeof(float) + bytes);
            p.rows = tile;
            const int groups = batches * p.heads * ((p.seq + tile - 1) / tile);
            const auto cost = group_cost(Kernel::Flash, 128, p);
            const int slice = pacer.slice(groups, cost);
            for (int first = 0; first < groups; first += slice) {
                const int work = std::min(slice, groups - first);
                p.base = first;
                pacer.queue(work * cost, [&] { flush(); });
                launch(direct ? direct : flash_m4, work, 128, p, args, memory);
            }
            return;
        }
        constexpr int queries = 8, keys = 16;
        const int hpad = (p.d/p.heads+7)/8*8;
        const size_t memory = (queries+2*keys)*hpad*bytes + queries*keys*(4+bytes) +
                              queries*hpad*4 + queries*8*4;
        p.rows = queries;
        const auto cost = group_cost(Kernel::Flash, 32, p);
        const int groups = batches*p.heads*((p.seq+queries-1)/queries);
        const int slice = pacer.slice(groups, cost);
        for (int first = 0; first < groups; first += slice) {
            const int work = std::min(slice, groups-first);
            p.base = first;
            pacer.queue(work*cost, [&] { flush(); });
            launch(pipes[size_t(Kernel::Flash)], work, 32, p, args, memory);
        }
    }

    void gemm(int m, int n, int k, Ref x, Linear linear, Ref out, Epi epi) {
        const int64_t cost = 2LL*n*k;
        const int slice = pacer.slice(m, cost, 32);
        const size_t element = (epi == Epi::Residual || epi == Epi::Float) ? 4 : schedule.projection_bytes();
        for (int first = 0; first < m; first += slice) {
            const int rows = std::min(slice, m-first);
            pacer.queue(rows*cost, [&] { flush(); });
            const Ref a = x.bytes(size_t(first)*k*schedule.projection_bytes()), z = out.bytes(size_t(first)*n*element);
            constexpr int epilogues[]{tfmetal::M4_EPI_STORE, tfmetal::M4_EPI_GELU_EXACT,
                                      tfmetal::M4_EPI_RESIDUAL, tfmetal::M4_EPI_FLOAT};
            begin();
            if (!schedule.fp32 && m4.encode(encoder, buffer(a), a.off, buffer(linear.weight), linear.weight.off,
                          buffer(linear.bias), linear.bias.off, true, buffer(z), z.off, rows,
                          n, k, epilogues[int(epi)]))
                continue;
            Params p;
            p.rows = rows;
            p.d = n;
            p.k = k;
            p.mode = int(epi);
            if (float_gemm && k >= 32 && n >= 32)
                launch(float_gemm, ((rows+63)/64)*((n+63)/64), 256, p, {a, linear.weight, linear.bias, z});
            else
                launch(fallback, ((rows+31)/32)*((n+31)/32), 128, p, {a, linear.weight, linear.bias, z});
        }
    }

    void compact(int batches, int seq, int d, int cls) {
        Params p;
        p.cls=cls; p.seq=seq; p.d=d; p.rows=batches*cls*(d/4);
        // Query and KeyValue are no longer live after attention. Their
        // existing FP32 workspace covers the full set of row tokens.
        launch(compactor,(p.rows+127)/128,128,p,{{Row},{Attention},{Query},{KeyValue}});
    }

    void attention_output(int rows, int d, Linear linear, Norm norm, Ref residual,
                          Ref attended = {Attention}) {
        gemm(rows, d, d, attended, linear, {AttnProjection}, Epi::Float);
        Params p;
        p.d = d;
        group(Kernel::ResidualNorm, rows, 32, p,
              {{AttnProjection}, linear.bias, norm.weight, norm.bias, residual, {NormQ}});
    }

private:
    tfmetal::Context ctx;
    tfmetal::MappedWeights weights;
    tfmetal::M4Gemm m4;
    id<MTLComputePipelineState> float_gemm = nil, compactor = nil;
    Pacer pacer;
    std::array<id<MTLBuffer>, Slots> buffers{};
    std::array<id<MTLComputePipelineState>, size_t(Kernel::Count)> pipes{};
    id<MTLComputePipelineState> fallback = nil;
    id<MTLComputePipelineState> flash_m4 = nil;
    id<MTLComputePipelineState> context_m4_32 = nil, context_m4_128 = nil;
    id<MTLCommandBuffer> command = nil;
    id<MTLComputeCommandEncoder> encoder = nil;

    id<MTLBuffer> buffer(Ref r) const { return r.slot == Weights ? weights.buf : buffers[r.slot]; }

    id<MTLComputePipelineState> pipeline(const char* name) {
        auto p = tfmetal::make_pipeline(ctx, @(name));
        if (!p) throw std::runtime_error(ctx.last_error);
        return p;
    }

    void begin() {
        if (encoder) return;
        if (!command) command = [ctx.queue commandBuffer];
        encoder = [command computeCommandEncoder];
        if (!encoder) throw std::runtime_error("Could not create TabICL Metal compute encoder");
    }

    void launch(id<MTLComputePipelineState> pso, int count, int threads, Params p,
                std::initializer_list<Ref> args, size_t memory = 0) {
        begin();
        [encoder setComputePipelineState:pso];
        int i = 0;
        for (Ref r : args) [encoder setBuffer:buffer(r) offset:r.off atIndex:i++];
        [encoder setBytes:&p length:sizeof(p) atIndex:9];
        if (memory) [encoder setThreadgroupMemoryLength:memory atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }

    void flush() {
        if (!encoder) return;
        [encoder endEncoding];
        encoder = nil;
        [command commit];
        tfmetal::wait_until_done(command);
        std::string error;
        if (tfmetal::cb_failed(command, error)) throw std::runtime_error(error);
        command = nil;
    }
};

} // namespace

extern "C" {

const char* tf_tabicl_last_error() { return last_error.c_str(); }

void* tf_tabicl_create(const char* path, const char* shader, int device) {
    @autoreleasepool {
        try {
            last_error.clear();
            if (!path || !*path) throw std::runtime_error("Missing TabICL weight path");
            auto engine = std::make_unique<MetalEngine>();
            engine->init(path, shader, device);
            return engine.release();
        } catch (const std::exception& e) {
            last_error = e.what();
            return nullptr;
        }
    }
}

uint64_t tf_tabicl_fp32_calls(void* handle) {
    return handle ? static_cast<MetalEngine*>(handle)->fp32_completions.load() : 0;
}

void tf_tabicl_destroy(void* handle) {
    @autoreleasepool { delete static_cast<MetalEngine*>(handle); }
}

int tf_tabicl_reserve(void* handle, int train, int test, int features, int) {
    @autoreleasepool {
        try {
            last_error.clear();
            if (!handle || train <= 0 || test <= 0 || features <= 0 ||
                train > std::numeric_limits<int>::max() - test)
                throw std::runtime_error("Invalid TabICL table shape");
            auto& engine = *static_cast<MetalEngine*>(handle);
            std::lock_guard<std::mutex> lock(engine.mutex);
            return int(engine.reserve({train, test, features}));
        } catch (const std::exception& e) {
            last_error = e.what();
            return -1;
        }
    }
}

int tf_tabicl_predict(void* handle, const float* x, const void* y, int train, int test,
                      int features, int dtype, int interactive, float* out) {
    @autoreleasepool {
        try {
            last_error.clear();
            if (!handle) throw std::runtime_error("Missing TabICL engine");
            auto& engine = *static_cast<MetalEngine*>(handle);
            std::lock_guard<std::mutex> lock(engine.mutex);
            auto s = validate_input(x, y, train, test, features, dtype, interactive, out,
                                    engine.schedule.cfg.max_classes);
            engine.run(x, y, s, dtype, interactive != 0, out);
            if (engine.schedule.fp32) ++engine.fp32_completions;
            return 0;
        } catch (const std::exception& e) {
            last_error = e.what();
            return -1;
        }
    }
}

} // extern "C"
