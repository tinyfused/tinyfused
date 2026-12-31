// SPDX-License-Identifier: MIT
#include "tf_metal_core.h"
#include "engines/tf_acestep_api.h"
#include "engines/tf_acestep_htdemucs_flash.h"

#include <chrono>
#include <cstring>
#include <thread>

namespace {
using namespace acestep;
using Clock = std::chrono::steady_clock;

struct Json {
    id value;
    Json at(const char* key) const {
        if (![value isKindOfClass:NSDictionary.class]) return {nil};
        return {value[[NSString stringWithUTF8String:key]]};
    }
    Json index(size_t i) const { return {value[i]}; }
    std::string str() const {
        return [value isKindOfClass:NSString.class] ? [value UTF8String] : "";
    }
    double number() const {
        if (![value isKindOfClass:NSNumber.class] ||
            CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID())
            throw std::runtime_error("Expected a numeric ACE-Step manifest value");
        return [value doubleValue];
    }
    uint64_t integer() const {
        double n = number();
        if (CFNumberIsFloatType((__bridge CFNumberRef)value) ||
            n < 0 || n >= 9007199254740992.0 || n != std::floor(n))
            throw std::runtime_error("Expected an unsigned ACE-Step manifest integer");
        return [value unsignedLongLongValue];
    }
    bool present() const { return value && value != NSNull.null; }
    size_t length() const {
        if (![value isKindOfClass:NSArray.class])
            throw std::runtime_error("Expected an ACE-Step manifest array");
        return [value count];
    }
    size_t members() const {
        if (![value isKindOfClass:NSDictionary.class])
            throw std::runtime_error("Expected an ACE-Step manifest object");
        return [value count];
    }
};

class Metal {
public:
    static constexpr int query_tile = 8;

    ~Metal() {
        m4.destroy();
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    void init(Schedule& schedule, const char* path, const char* shader, int device) {
        if (device != 0) throw std::runtime_error("ACE-Step Metal uses the default GPU");
        NSString* sidecar = [NSString stringWithUTF8String:(std::string(path) + ".json").c_str()];
        NSData* manifest = [NSData dataWithContentsOfFile:sidecar];
        if (!manifest) throw std::runtime_error("Unable to read ACE-Step manifest");
        id json = [NSJSONSerialization JSONObjectWithData:manifest options:0 error:nil];

        std::string source = tfmetal::resolve_shader_path(shader, "tf_acestep.metal", "acestep");
        std::string msl, error;
        if (source.empty()) throw std::runtime_error("Unable to resolve tf_acestep.metal");
        if (!tfmetal::read_text_file(source, msl, error)) throw std::runtime_error(error);
        msl.insert(0, tfaudio::metal4_flash);
        std::string archive = "acestep-" + std::to_string(tfcommon::tfw_fnv1a64(msl)) + ".metallib";
        if (!tfmetal::init_context(ctx, msl, tfmetal::archive_cache_path(archive)))
            throw std::runtime_error(ctx.last_error);
        if (!tfmetal::mmap_weights(ctx, path, weights)) throw std::runtime_error(ctx.last_error);
        schedule.bind(Json{json}, weights.raw_size, [&](size_t offset, size_t bytes) {
            return tfmetal::tfw_range_ok(weights, offset, bytes);
        });
        for (size_t i = 0; i < kernels.size(); ++i) pipes[i] = pipeline(kernels[i]);
        fallback = pipeline("ace_gemm");
        m4.init(ctx);
        if (m4.ready) flash_m4 = pipeline("ace_flash_m4");
        if (m4.ready && int8_requested()) {
            quantize = pipeline("ace_quantize_rows");
            int8_gemm = pipeline("ace_int8_gemm");
            schedule.pack_int8([&](size_t offset, int rows, int width) {
                size_t bytes = size_t(rows) * width;
                id<MTLBuffer> packed = [ctx.device newBufferWithLength:bytes + size_t(rows) * sizeof(float)
                                                               options:MTLResourceStorageModePrivate];
                if (!packed) throw std::runtime_error("Unable to allocate ACE-Step INT8 weights");
                quant_weights.emplace(offset, packed);
                encode_quantize(weights.buf, offset, packed, packed, bytes, rows, width);
            });
            flush();
        }
        tfmetal::save_archive(ctx);
    }

    bool int8_enabled() const { return !quant_weights.empty(); }

    void start(const Sizes& size, bool interactive) {
        paced = interactive;
        deadline = Clock::now();
        work = 0;
        for (int i = X; i < Slots; ++i) {
            if (i == Control || (i == GemmScratch && m4.ready)) continue;
            allocate(Slot(i), size[i]);
        }
    }

    void upload(Slot slot, const float* data, size_t bytes) {
        std::memcpy([buffers[slot] contents], data, bytes);
    }

    void control(const std::array<float, 3>& step) { step_values = step; }

    template<class Encode>
    void step(int, int, int, bool velocity, Encode encode) { encode(!velocity); }

    void download(float* out, size_t bytes) {
        flush();
        std::memcpy(out, [buffers[Output] contents], bytes);
        m4.save_archive();
    }

    void abort() {
        if (encoder) [encoder endEncoding];
        encoder = nil;
        command = nil;
    }

    void boundary() {
        // Split large steps at block boundaries to bound uninterrupted GPU work.
        if (paced && (work >= interactive_work_budget || Clock::now() >= deadline + frame_period)) {
            flush();
            std::this_thread::yield();
            work = 0;
        }
    }

    void step_end() {
        if (!paced) return;
        flush();
        work = 0;
        deadline += frame_period;
        std::this_thread::sleep_until(deadline);
        deadline = std::max(deadline, Clock::now());
    }

    void items(Kernel op, int work_items, Params p, std::initializer_list<Ref> args) {
        groups(op, (work_items - 1) / (128 * items_per_thread(op, p)) + 1, 128, p, args);
    }

    void groups(Kernel op, int count, int threads, Params p, std::initializer_list<Ref> args) {
        if (op == Kernel::Flash && flash_m4 && !paced && p.width == 64) {
            const int tiles = (p.rows + 31) / 32;
            launch(flash_m4, tiles * p.heads * p.batches, 128, p, args);
            return;
        }
        if (op == Kernel::Ada || op == Kernel::Residual || op == Kernel::QK) {
            const int groups_per_threadgroup = 128 / threads;
            count = (count + groups_per_threadgroup - 1) / groups_per_threadgroup;
            threads = 128;
        }
        size_t scratch = op == Kernel::Flash ? attention_scratch_size(p.width, query_tile) : 0;
        if (op == Kernel::Flash && p.other == 32 && p.width == 64 && p.rows % query_tile == 0)
            scratch = query_tile * (p.other * sizeof(uint16_t) + p.width * sizeof(float));
        uint64_t cost = paced ? attention_cost(op, p, query_tile) : 0;
        int slice = cost ? int(std::min<uint64_t>(count, std::max<uint64_t>(1, interactive_work_budget / cost))) : count;
        for (int first = 0; first < count; first += slice) {
            int batch = std::min(slice, count - first);
            if (cost) p.base = first;
            launch(pipes[size_t(op)], batch, threads, p, args, scratch);
            work += cost * batch;
            if (cost) boundary();
        }
    }

    void gemm(int m, int n, int k, Ref a, Linear b, Ref out, Epi epi = Epi::Store) {
        int cols = epi == Epi::SwiGLU ? 2 * n : n;
        int step = matmul_slice(m, cols, k, paced);
        int out_halves = epi == Epi::Float || epi == Epi::Residual ? 2 : 1;
        for (int first = 0; first < m; first += step) {
            int rows = std::min(step, m - first);
            encode_gemm(rows, n, k, a.half_at(size_t(first) * k), b,
                        out.half_at(size_t(first) * n * out_halves), epi);
            work += uint64_t(rows) * cols * k * 2;
            boundary();
        }
    }

private:
    void encode_quantize(id<MTLBuffer> source, size_t offset, id<MTLBuffer> values,
                         id<MTLBuffer> scales, size_t scale_offset, int rows, int width) {
        make_encoder();
        Params p{rows, width};
        [encoder setComputePipelineState:quantize];
        [encoder setBuffer:source offset:offset atIndex:0];
        [encoder setBuffer:values offset:0 atIndex:1];
        [encoder setBuffer:scales offset:scale_offset atIndex:2];
        [encoder setBytes:&p length:sizeof(p) atIndex:4];
        [encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    bool encode_int8(int m, int n, int k, Ref a, Linear b, Ref out, Epi epi) {
        if (m < 128 || paced || quant_weights.empty()) return false;
        auto found = quant_weights.find(b.weight.off);
        if (found == quant_weights.end()) return false;
        int cols = epi == Epi::SwiGLU ? 2 * n : n;
        auto packed = found->second;
        encode_quantize(buffer(a), a.off, buffers[Int8Input], buffers[Int8Scale], 0, m, k);
        Params p{m, n, k};
        p.mode = int(epi);
        [encoder setComputePipelineState:int8_gemm];
        [encoder setBuffer:buffers[Int8Input] offset:0 atIndex:0];
        [encoder setBuffer:packed offset:0 atIndex:1];
        [encoder setBuffer:buffers[Int8Scale] offset:0 atIndex:2];
        [encoder setBuffer:packed offset:size_t(cols) * k atIndex:3];
        [encoder setBytes:&p length:sizeof(p) atIndex:4];
        [encoder setBuffer:buffer(b.bias) offset:b.bias.off atIndex:5];
        [encoder setBuffer:buffer(out) offset:out.off atIndex:6];
        [encoder dispatchThreadgroups:MTLSizeMake((n + 63) / 64, (m + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }

    void encode_gemm(int m, int n, int k, Ref a, Linear b, Ref out, Epi epi) {
        static constexpr int epilogues[] = {
            tfmetal::M4_EPI_STORE, tfmetal::M4_EPI_SILU,
            tfmetal::M4_EPI_SWIGLU, tfmetal::M4_EPI_RESIDUAL, tfmetal::M4_EPI_FLOAT,
        };
        bool paired = epi == Epi::SwiGLU;
        int cols = paired ? 2 * n : n;
        if (encode_int8(m, n, k, a, b, out, epi)) return;
        make_encoder();
        // A single wide GEMM uses larger matrix tiles for bulk gate/value projections.
        if (m4.ready && !paced && paired && m >= 256 && n >= 128 && k >= 128) {
            allocate(GemmScratch, size_t(m) * cols * sizeof(float));
            if (m4.encode(encoder, buffer(a), a.off, buffer(b.weight), b.weight.off,
                          nil, 0, false, buffers[GemmScratch], 0,
                          m, cols, k, tfmetal::M4_EPI_FLOAT)) {
                items(Kernel::Epilogue, m * n, {m, n, 0, 0, 0, 0, int(epi)},
                      {{GemmScratch}, b.bias, out});
                return;
            }
        }
        if (m4.encode(encoder, buffer(a), a.off, buffer(b.weight), b.weight.off,
                      buffer(b.bias), b.bias.off, true, buffer(out), out.off,
                      m, n, k, epilogues[int(epi)]))
            return;

        allocate(GemmScratch, size_t(m) * cols * sizeof(float));
        launch(fallback, ((m + 31) / 32) * ((cols + 31) / 32), 128, {m, cols, k},
               {a, b.weight, {GemmScratch}});
        items(Kernel::Epilogue, m * n, {m, n, 0, 0, 0, 0, int(epi)},
              {{GemmScratch}, b.bias, out});
    }

    tfmetal::Context ctx;
    tfmetal::MappedWeights weights;
    tfmetal::M4Gemm m4;
    std::array<id<MTLBuffer>, Slots> buffers{};
    std::array<id<MTLComputePipelineState>, size_t(Kernel::Count)> pipes{};
    id<MTLComputePipelineState> fallback = nil;
    id<MTLComputePipelineState> flash_m4 = nil;
    id<MTLComputePipelineState> quantize = nil, int8_gemm = nil;
    std::unordered_map<size_t, id<MTLBuffer>> quant_weights;
    id<MTLCommandBuffer> command = nil;
    id<MTLComputeCommandEncoder> encoder = nil;
    std::array<float, 3> step_values{};
    bool paced = false;
    uint64_t work = 0;
    Clock::time_point deadline;
    static constexpr auto frame_period = std::chrono::nanoseconds(16666667);

    id<MTLBuffer> buffer(Ref ref) const {
        return ref.slot == Weights ? weights.buf : buffers[ref.slot];
    }

    void allocate(Slot slot, size_t bytes) {
        if (bytes <= [buffers[slot] length]) return;
        bool shared = slot == X || slot == Condition || slot == Uncondition || slot == Output;
        buffers[slot] = [ctx.device newBufferWithLength:bytes options:shared ?
                        MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
        if (!buffers[slot]) throw std::runtime_error("Unable to allocate ACE-Step Metal scratch");
    }

    id<MTLComputePipelineState> pipeline(const char* name) {
        auto pipe = tfmetal::make_pipeline(ctx, [NSString stringWithUTF8String:name]);
        if (!pipe) throw std::runtime_error(ctx.last_error);
        return pipe;
    }

    void make_encoder() {
        if (encoder) return;
        if (!command) command = [ctx.queue commandBuffer];
        encoder = [command computeCommandEncoder];
        if (!encoder) throw std::runtime_error("Unable to create ACE-Step Metal compute encoder");
    }

    void launch(id<MTLComputePipelineState> pipe, int count, int threads, Params p,
                std::initializer_list<Ref> args, size_t scratch = 0) {
        make_encoder();
        [encoder setComputePipelineState:pipe];
        NSUInteger i = 0;
        for (Ref ref : args) {
            if (i == 4) ++i; // Index 4 holds Params.
            if (ref.slot == Control) {
                [encoder setBytes:step_values.data() length:sizeof(step_values) atIndex:i++];
            } else {
                // Inactive optional arguments still need a valid shader binding.
                id<MTLBuffer> buf = buffer(ref);
                [encoder setBuffer:buf ?: buffers[X] offset:ref.off atIndex:i++];
            }
        }
        while (i < 4) [encoder setBuffer:buffers[X] offset:0 atIndex:i++];
        [encoder setBytes:&p length:sizeof(p) atIndex:4];
        if (scratch) [encoder setThreadgroupMemoryLength:scratch atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }

    void flush() {
        if (!encoder) return;
        [encoder endEncoding];
        [command commit];
        tfmetal::wait_until_done(command);
        std::string error;
        bool failed = tfmetal::cb_failed(command, error);
        encoder = nil;
        command = nil;
        if (failed) throw std::runtime_error(error);
    }
};
} // namespace

TF_ACESTEP_EXPORTS(Metal, @autoreleasepool)
