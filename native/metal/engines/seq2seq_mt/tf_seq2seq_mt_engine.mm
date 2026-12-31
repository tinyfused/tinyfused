// SPDX-License-Identifier: MIT
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "tf_metal_core.h"
#include "engines/tf_seq2seq_mt_model.h"

#include <cstring>
#include <memory>
#include <mutex>
#include <sys/stat.h>

namespace {
using namespace tfmt;
thread_local std::string last_error;

class Manifest {
    NSDictionary* root;
    NSDictionary* tensors;

    static size_t uint_value(id value, const std::string& field) {
        if (![value isKindOfClass:[NSNumber class]])
            throw std::runtime_error("Expected unsigned integer for " + field);
        NSNumber* n = value;
        CFTypeRef cf = (__bridge CFTypeRef)n;
        if (CFGetTypeID(cf) == CFBooleanGetTypeID() ||
            CFNumberIsFloatType((__bridge CFNumberRef)n) || [n compare:@0] == NSOrderedAscending)
            throw std::runtime_error("Expected unsigned integer for " + field);
        return [n unsignedLongLongValue];
    }

public:
    explicit Manifest(const std::string& path) {
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
        if (!data) throw std::runtime_error("Cannot read seq2seq_mt manifest");
        root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![root isKindOfClass:[NSDictionary class]])
            throw std::runtime_error("Invalid seq2seq_mt JSON manifest");
        tensors = root[@"tensors"];
        if (![tensors isKindOfClass:[NSDictionary class]] || root[@"offsets"])
            throw std::runtime_error("Expected a single seq2seq_mt tensors table");
    }
    std::string string(const char* field) const {
        id value = root[@(field)];
        if (![value isKindOfClass:[NSString class]])
            throw std::runtime_error(std::string("Expected string for ") + field);
        return [value UTF8String];
    }
    size_t integer(const char* field) const { return uint_value(root[@(field)], field); }
    bool boolean(const char* field) const {
        id value = root[@(field)];
        if (!value || CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID())
            throw std::runtime_error(std::string("Expected boolean for ") + field);
        return [value boolValue];
    }
    float number(const char* field) const {
        id value = root[@(field)];
        if (![value isKindOfClass:[NSNumber class]] ||
            CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID())
            throw std::runtime_error(std::string("Expected number for ") + field);
        return [value floatValue];
    }
    size_t tensor_count() const { return tensors.count; }
    std::pair<size_t, size_t> span(const std::string& name) const {
        id entry = tensors[@(name.c_str())];
        if (![entry isKindOfClass:[NSDictionary class]])
            throw std::runtime_error("Missing or malformed tensor " + name);
        NSDictionary* record = entry;
        return {uint_value(record[@"offset"], name), uint_value(record[@"nbytes"], name)};
    }
};

size_t size_of(const std::string& path) {
    struct stat status {};
    if (stat(path.c_str(), &status) != 0 || !S_ISREG(status.st_mode) || status.st_size <= 0)
        throw std::runtime_error("Cannot read seq2seq_mt .tfw file");
    return size_t(status.st_size);
}

class Engine {
    tfmetal::Context ctx;
    tfmetal::MappedWeights weights;
    tfmetal::M4Gemm m4;
    tfmetal::Bf12Pool bf12;
    Model model;
    std::array<id<MTLBuffer>, SlotCount> buffers{};
    std::array<id<MTLComputePipelineState>, OpCount> pipes{};
    id<MTLCommandBuffer> command = nil;
    id<MTLComputeCommandEncoder> encoder = nil;
    std::vector<id<MTLCommandBuffer>> submitted;
    bool paced = false;
    double longest_ms = 0;
    int accelerated_gemms = 0;

    id<MTLBuffer> buffer(Ref ref) const {
        switch (ref.slot) {
            case Weight: return weights.buf;
            case BfHi: return bf12.b_hi8;
            case BfLo: return bf12.b_lo4;
            case BfRows: return bf12.b_esc_ptr;
            case BfCols: return bf12.b_esc_col;
            case BfValues: return bf12.b_esc_val;
            default: return buffers[ref.slot];
        }
    }

    void pack_bf12() {
        std::vector<tfmetal::Bf12Spec> specs;
        std::vector<Linear*> matrices;
        const auto* raw = static_cast<const uint8_t*>(weights.ptr);
        model.pack_decoder([&](Linear& linear, int n, int k) {
            const auto* bits = reinterpret_cast<const uint16_t*>(raw + linear.weight.off);
            const auto cap = bf12_escape_limit(n, k);
            size_t escapes = 0;
            for (size_t i = 0, count = size_t(n) * k; i < count; ++i)
                if (bf12_escape(bits[i]) && ++escapes > cap) return;
            specs.push_back({linear.weight.off, n, k});
            matrices.push_back(&linear);
        });
        if (specs.empty()) return;
        auto pack = tfmetal::make_pipeline(ctx, @"mt_pack_bf12");
        if (!pack || !tfmetal::pack_bf12_pool(ctx, pack, weights.buf, specs, tfmetal::Bf12Policy::Rounded, bf12))
            throw std::runtime_error("Could not pack seq2seq_mt BF12 weights");
        for (size_t i = 0; i < matrices.size(); ++i) {
            const auto& packed = bf12.mats[i];
            if (!packed.valid) continue;
            auto& linear = *matrices[i];
            linear.bf12 = true;
            linear.escapes = packed.n_esc != 0;
            linear.hi = {BfHi, packed.hi8_off};
            linear.lo = {BfLo, packed.lo4_off};
            if (linear.escapes) {
                if (!bf12.b_esc_ptr || !bf12.b_esc_col || !bf12.b_esc_val)
                    throw std::runtime_error("Could not allocate seq2seq_mt BF12 escapes");
                linear.row_ptr = {BfRows, packed.esc_ptr_off};
                linear.cols = {BfCols, packed.esc_col_off};
                linear.values = {BfValues, packed.esc_val_off};
            }
        }
    }

    id<MTLComputeCommandEncoder> compute() {
        if (!encoder) {
            command = [ctx.queue commandBuffer];
            encoder = [command computeCommandEncoder];
            if (!encoder) throw std::runtime_error("Could not create seq2seq_mt command encoder");
        }
        return encoder;
    }

    void commit() {
        if (!encoder) return;
        [encoder endEncoding];
        [command commit];
        submitted.push_back(command);
        encoder = nil;
        command = nil;
    }

    void finish_front() {
        id<MTLCommandBuffer> first = submitted.front();
        tfmetal::wait_until_done(first);
        submitted.erase(submitted.begin());
        std::string error;
        if (tfmetal::cb_failed(first, error)) throw std::runtime_error(error);
        longest_ms = std::max(longest_ms, 1000.0 * (first.GPUEndTime - first.GPUStartTime));
    }

    void wait() {
        commit();
        while (!submitted.empty()) finish_front();
    }

    void pace() {
        if (!paced) return;
        // Bound the queue to two short submissions so interactive graphics can interleave.
        commit();
        if (submitted.size() >= 2) finish_front();
    }

    static bool host_visible(size_t slot) {
        switch (slot) {
            case Source: case Tokens: case Control: case Logits: case BeamTokens: case BeamTable:
            case BeamRows: case BeamSource: case BeamOut: return true;
            default: return false;
        }
    }

    void ensure_buffers(State s) { ensure(buffer_sizes(model, s)); }

public:
    void ensure(const std::array<size_t, SlotCount>& sizes) {
        for (size_t i = Source; i < sizes.size(); ++i) {
            if (i == Projection || i == AttentionParts) continue;
            if (buffers[i].length >= sizes[i]) continue;
            auto mode = host_visible(i) ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
            buffers[i] = [ctx.device newBufferWithLength:sizes[i] options:mode];
            if (!buffers[i]) throw std::runtime_error("Could not allocate seq2seq_mt GPU buffer");
        }
    }

    // Host-visible slots only; the queue is idle between finish() and the next encode.
    void write(Slot slot, const void* data, size_t bytes) {
        std::memcpy(buffers[slot].contents, data, bytes);
    }
    void read(Slot slot, void* data, size_t bytes) const {
        std::memcpy(data, buffers[slot].contents, bytes);
    }
    void finish() { wait(); }

private:
    int group_slice(Op op, int groups, Params p) const {
        if (!paced) return groups;
        const int weight_bytes = p.quant == Fp16 || p.quant == Bf12 ? 2 : 1;
        if (op == Head) return std::max(1, (12 * 1024 * 1024) / (p.rows * p.k * weight_bytes));
        if (op == Gemv) return std::max(1, (12 * 1024 * 1024) / (4 * p.k * weight_bytes));
        if (op == EncoderAttention) return std::max(1, 2000000 / (p.rows * (p.d / p.heads)));
        return 2048;
    }

public:
    std::mutex mutex;

    int bf12_matrix_count() const {
        return int(std::count_if(bf12.mats.begin(), bf12.mats.end(),
                                 [](const auto& matrix) { return matrix.valid; }));
    }

    ~Engine() {
        discard();
        m4.destroy();
        tfmetal::destroy_bf12_pool(bf12);
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    void discard() {
        if (encoder) [encoder endEncoding];
        encoder = nil;
        command = nil;
        for (id<MTLCommandBuffer> cb : submitted) tfmetal::wait_until_done(cb);
        submitted.clear();
    }

    void init(const char* path, const char* shader) {
        const size_t size = size_of(path);
        tfmetal::MappedWeights span;
        span.raw_size = size;
        model = read_model(Manifest(std::string(path) + ".json"), size,
                           [&](size_t off, size_t bytes) { return tfmetal::tfw_range_ok(span, off, bytes); });
        std::string source, error;
        const auto shader_path = tfmetal::resolve_shader_path(shader, "tf_seq2seq_mt.metal", "seq2seq_mt");
        if (!tfmetal::read_text_file(shader_path, source, error)) throw std::runtime_error(error);
        if (!tfmetal::init_context(ctx, source, tfmetal::archive_cache_path("seq2seq_mt.binarchive")) ||
            !tfmetal::mmap_weights(ctx, path, weights))
            throw std::runtime_error(ctx.last_error);
        if (weights.raw_size != size) throw std::runtime_error("seq2seq_mt weight file changed during load");
        for (size_t i = 0; i < OpCount; ++i) {
            if (i > GemmFallback && i < BeamEmbed) continue; // CUDA-only kernels
            pipes[i] = tfmetal::make_pipeline(ctx, @(kernel_names[i]));
            if (!pipes[i]) throw std::runtime_error(ctx.last_error);
        }
        if (model.quant == Bf12) pack_bf12();
        tfmetal::save_archive(ctx);
        m4.init(ctx);
    }

    void launch(Op op, int groups, int threads, Params p, std::initializer_list<Ref> args) {
        int slice = group_slice(op, groups, p);
        for (int first = 0; first < groups; first += slice) {
            auto enc = compute();
            [enc setComputePipelineState:pipes[op]];
            int i = 0;
            for (Ref ref : args) [enc setBuffer:buffer(ref) offset:ref.off atIndex:i++];
            p.base = first;
            if (op != Advance) [enc setBytes:&p length:sizeof(p) atIndex:11];
            if (op == Gemv || op == Head) {
                const size_t memory = p.k >= 512 ? size_t(p.k) * sizeof(uint16_t) : 16;
                [enc setThreadgroupMemoryLength:memory atIndex:0];
            }
            [enc dispatchThreadgroups:MTLSizeMake(std::min(slice, groups - first), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            pace();
        }
    }

    void encoder_attention(Params p) {
        launch(EncoderAttention, p.rows * p.heads, 128, p, {{Qkv}, {Source}, {Attended}});
    }

    void decode_attention(Params p, Ref cache) {
        launch(DecoderAttention, p.heads, 128, p, {{Qkv}, cache, {Source}, {Control}, {Attended}});
    }

    void gemm(const Linear& l, Ref input, Ref output, Params p) {
        static constexpr tfmetal::M4Epi epilogues[] = {
            tfmetal::M4_EPI_STORE, tfmetal::M4_EPI_SILU, tfmetal::M4_EPI_GELU_EXACT,
            tfmetal::M4_EPI_RELU, tfmetal::M4_EPI_RESIDUAL_F16,
        };
        int slice = p.rows;
        if (paced) {
            int rows = int(64000000LL / (int64_t(p.n) * p.k));
            slice = std::min(p.rows, std::max(8, rows / 8 * 8));
        }
        for (int first = 0; first < p.rows; first += slice) {
            Params part = p;
            part.rows = std::min(slice, p.rows - first);
            Ref x{input.slot, input.off + size_t(first) * p.k * 2};
            Ref y{output.slot, output.off + size_t(first) * p.n * 2};
            if (m4.ready && m4.encode(compute(), buffer(x), x.off, weights.buf, l.weight.off,
                                      weights.buf, l.bias.off, true, buffer(y), y.off,
                                      part.rows, p.n, p.k, epilogues[p.epi], 1.0f, false, false)) {
                ++accelerated_gemms;
                pace();
            } else {
                int groups = ((part.rows + 15) / 16) * ((p.n + 31) / 32);
                launch(GemmFallback, groups, 128, part, {x, w(l.weight), w(l.bias), y});
            }
        }
    }

    // FP32 logits with the bias added, from the Metal 4 GEMM or the fallback tiles.
    bool logits(const Linear& l, Ref input, Ref output, Params p) {
        if (m4.ready && m4.encode(compute(), buffer(input), input.off, weights.buf, l.weight.off,
                                  weights.buf, l.bias.off, true, buffer(output), output.off,
                                  p.rows, p.n, p.k, tfmetal::M4_EPI_FLOAT, 1.0f, false, false)) {
            ++accelerated_gemms;
            return true;
        }
        p.epi = 5;
        launch(GemmFallback, ((p.rows + 15) / 16) * ((p.n + 31) / 32), 128, p,
               {input, w(l.weight), w(l.bias), output});
        return true;
    }

    int translate_beams(const BeamRequest& r, double* stats) {
        paced = false;
        longest_ms = 0;
        accelerated_gemms = 0;
        double times[2];
        const int steps = tfmt::translate_beams(*this, model, r, times);
        m4.save_archive();
        if (stats) {
            stats[0] = times[0];
            stats[1] = times[1];
            stats[2] = longest_ms;
            stats[3] = accelerated_gemms;
            stats[4] = 0;
            stats[5] = steps;
        }
        return 0;
    }

    int translate(const Request& r) {
        const State initial = validate_request(model, r);
        ensure_buffers(initial);
        auto source = source_tokens(model, r);
        std::memcpy(buffers[Source].contents, source.data(), source.size() * sizeof(SourceToken));
        std::memcpy(buffers[Control].contents, &initial, sizeof(State));
        auto* tokens = static_cast<int*>(buffers[Tokens].contents);
        if (r.prefix_len) std::copy_n(r.prefix, r.prefix_len, tokens);
        else tokens[0] = model.start;

        paced = r.interactive;
        longest_ms = 0;
        accelerated_gemms = 0;
        Forward<Engine> forward(*this, model, initial);
        auto start = Clock::now();
        forward.encode();
        wait();
        auto encoded = Clock::now();
        for (int i = 1; i < initial.prefix_len; ++i) forward.step(true);
        const auto* state = static_cast<const State*>(buffers[Control].contents);
        int batch = paced ? 1 : steps_per_batch;
        for (int i = 0; i < r.limit; i += batch) {
            for (int j = 0; j < std::min(batch, r.limit - i); ++j) forward.step();
            wait();
            if (state->done) break;
        }
        auto decoded = Clock::now();
        m4.save_archive();
        std::copy_n(tokens + initial.prefix_len, state->count, r.output);
        if (r.logits) std::memcpy(r.logits, buffers[Logits].contents,
                                  size_t(state->count) * model.vocab * sizeof(float));
        if (r.stats) {
            r.stats[0] = ms(start, encoded);
            r.stats[1] = ms(encoded, decoded);
            r.stats[2] = longest_ms;
            r.stats[3] = accelerated_gemms;
            r.stats[4] = 0;
        }
        return state->count;
    }
};
} // namespace

extern "C" {
const char* tf_seq2seq_mt_last_error() { return last_error.c_str(); }
int tf_seq2seq_mt_bf12_matrix_count(void* engine) {
    return engine ? static_cast<Engine*>(engine)->bf12_matrix_count() : 0;
}
void* tf_seq2seq_mt_create(const char* path, const char* shader) {
    @autoreleasepool {
        try {
            last_error.clear();
            if (!path || !*path) throw std::runtime_error("Missing seq2seq_mt weights path");
            auto engine = std::make_unique<Engine>();
            engine->init(path, shader);
            return engine.release();
        } catch (const std::exception& e) {
            last_error = e.what();
            return nullptr;
        }
    }
}
void tf_seq2seq_mt_destroy(void* engine) {
    @autoreleasepool { delete static_cast<Engine*>(engine); }
}
int tf_seq2seq_mt_translate(
    void* handle, const int* source, int source_len, int bos, const int* prefix, int prefix_len,
    int limit, int interactive, int* output, int output_cap, double* stats,
    float* logits, size_t logits_cap) {
    @autoreleasepool {
        last_error.clear();
        if (!handle) { last_error = "Invalid seq2seq_mt handle"; return -1; }
        auto* engine = static_cast<Engine*>(handle);
        std::lock_guard<std::mutex> guard(engine->mutex);
        try {
            return engine->translate({source, source_len, bos, prefix, prefix_len, limit,
                                      interactive != 0, output, output_cap, stats, logits, logits_cap});
        } catch (const std::exception& e) {
            engine->discard();
            last_error = e.what();
            return -1;
        }
    }
}
int tf_seq2seq_mt_max_beams() { return max_beams; }
int tf_seq2seq_mt_max_beam_rows() { return max_beam_rows; }
int tf_seq2seq_mt_translate_beams(
    void* handle, const int* sources, const int* source_lens, int batch, int beams, int limit,
    double length_penalty, int early_stopping, int forced_eos, int renormalize, int suppressed,
    int* output, int output_cap, int* output_lens, float* scores, double* stats) {
    @autoreleasepool {
        last_error.clear();
        if (!handle) { last_error = "Invalid seq2seq_mt handle"; return -1; }
        auto* engine = static_cast<Engine*>(handle);
        std::lock_guard<std::mutex> guard(engine->mutex);
        try {
            return engine->translate_beams({sources, source_lens, batch, beams, limit, length_penalty,
                                            early_stopping, forced_eos, renormalize, suppressed,
                                            output, output_cap, output_lens, scores}, stats);
        } catch (const std::exception& e) {
            engine->discard();
            last_error = e.what();
            return -1;
        }
    }
}
} // extern "C"
