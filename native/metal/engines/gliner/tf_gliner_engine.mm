// SPDX-License-Identifier: Apache-2.0
#import "tf_metal_core.h"
#include "engines/tf_gliner_model.h"

#include <cstring>
#include <limits>
#include <memory>
#include <mutex>

namespace {

using namespace gliner;
thread_local std::string last_error;

bool is_number(id x) {
    return [x isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)x) != CFBooleanGetTypeID();
}

size_t unsigned_value(id x) {
    if (!is_number(x) || CFNumberIsFloatType((__bridge CFNumberRef)x) || [x compare:@0] == NSOrderedAscending)
        throw std::runtime_error("Expected unsigned integer in GLiNER manifest");
    return [x unsignedLongLongValue];
}

int integer_value(id x) {
    size_t value = unsigned_value(x);
    if (value > size_t(std::numeric_limits<int>::max())) throw std::runtime_error("GLiNER manifest integer too large");
    return int(value);
}

std::string string_value(id x) {
    if (![x isKindOfClass:NSString.class]) throw std::runtime_error("Expected string in GLiNER manifest");
    const char* value = [x UTF8String];
    if (!value || std::strlen(value) != [x lengthOfBytesUsingEncoding:NSUTF8StringEncoding])
        throw std::runtime_error("Invalid string in GLiNER manifest");
    return value;
}

class MetalEngine {
public:
    Model model;
    std::mutex mutex;

    ~MetalEngine() {
        m4.destroy();
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        if (device != 0) throw std::runtime_error("Metal GLiNER uses the system default GPU");
        std::string source, err;
        if (!tfmetal::read_text_file(tfmetal::resolve_shader_path(shader, "tf_gliner.metal", "gliner"), source, err))
            throw std::runtime_error(err);

        NSString* sidecar = [NSString stringWithUTF8String:(std::string(path) + ".json").c_str()];
        NSData* data = [NSData dataWithContentsOfFile:sidecar];
        id root = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
        if (![root isKindOfClass:NSDictionary.class]) throw std::runtime_error("Invalid GLiNER manifest");
        NSDictionary* json = root;
        NSDictionary* table = json[@"tensors"];
        if (![table isKindOfClass:NSDictionary.class]) throw std::runtime_error("Invalid GLiNER tensor table");
        Tensors tensors;
        for (NSString* key in table) {
            NSDictionary* t = table[key];
            if (![t isKindOfClass:NSDictionary.class] || ![t[@"shape"] isKindOfClass:NSArray.class])
                throw std::runtime_error("Invalid GLiNER tensor descriptor");
            std::vector<int> shape;
            for (id d in t[@"shape"]) shape.push_back(integer_value(d));
            tensors.emplace(string_value(key), Tensor{unsigned_value(t[@"offset"]), unsigned_value(t[@"nbytes"]),
                                                       string_value(t[@"dtype"]), std::move(shape)});
        }
        const bool fp32 = [json[@"precision"] isEqual:@"fp32"];
        const char* quant = std::getenv("TF_GLINER_QUANT");
        if (fp32) {
            if (quant && std::strcmp(quant, "int8") == 0)
                throw std::runtime_error("GLiNER FP32 cannot use INT8");
            if (source.find("#ifdef TF_GLINER_FP32") == std::string::npos)
                throw std::runtime_error("GLiNER FP32 requires the matching shader");
            source.insert(0, "#define TF_GLINER_FP32 1\n");
        }
        const auto archive = tfmetal::archive_cache_path(fp32 ? "gliner_fp32_precise.metallib" : "gliner.metallib");
        if (!tfmetal::init_context(ctx, source, archive, fp32 ? tfmetal::MathMode::Precise : tfmetal::MathMode::Fast) ||
            !tfmetal::mmap_weights(ctx, path, weights))
            throw std::runtime_error(ctx.last_error);
        model.bind([&](const std::string& k) { return integer_value(json[@(k.c_str())]); },
                   [&](const std::string& k) {
                       id val = json[@(k.c_str())];
                       if (!is_number(val)) throw std::runtime_error("Invalid GLiNER epsilon");
                       return [val floatValue];
                   },
                   string_value(json[@"format"]), unsigned_value(json[@"total_bytes"]), weights.raw_size, tensors,
                   [&](size_t off, size_t bytes) { return tfmetal::tfw_range_ok(weights, off, bytes); }, fp32);

        const size_t span_pitch = size_t(model.hidden) * model.scalar_bytes;
        const size_t span_bytes = span_pitch * model.span.width;
        buffers[SpanWeights] = [ctx.device newBufferWithLength:2 * span_bytes
                                                        options:MTLResourceStorageModeShared];
        if (!buffers[SpanWeights]) throw std::runtime_error("Could not allocate GLiNER span weights");
        auto* span_dst = static_cast<uint8_t*>([buffers[SpanWeights] contents]);
        const auto* span_src = static_cast<const uint8_t*>(weights.ptr) + model.span.in.w.off;
        for (int i = 0; i < model.span.width; ++i) {
            std::memcpy(span_dst + i * span_pitch, span_src + 2 * i * span_pitch, span_pitch);
            std::memcpy(span_dst + span_bytes + i * span_pitch, span_src + (2 * i + 1) * span_pitch, span_pitch);
        }

        const size_t count = fp32 ? size_t(Kernel::Mask) + 1 : kernel_names.size();
        for (size_t i = 0; i < count; ++i)
            if (Kernel(i) != Kernel::Epilogue && Kernel(i) != Kernel::Dequantize)
                pipes[i] = pipeline(kernel_names[i]);
        product = pipeline("gliner_gemm");
        few_outputs = pipeline("gliner_dot");
        if (fp32) heads = pipeline("gliner_heads");
        if (!fp32) m4.init(ctx);
        const char* disable_m4 = std::getenv("TF_METAL_DISABLE_M4");
        if (!fp32 && ctx.has_metal4 && !(disable_m4 && std::strcmp(disable_m4, "1") == 0)) {
            flash_m4 = pipeline("gliner_flash_m4");
            if (quant && std::strcmp(quant, "int8") == 0) init_quantized_weights();
        }
        tfmetal::save_archive(ctx);
    }

    void run(const Input& x, bool interactive, float* out) {
        model.validate(x);
        auto sizes = model.scratch(x);
        quantized.scratch(sizes);
        // Products and attention read whole blocks of 8 input rows. A row holds up to queries, keys and values.
        const size_t slack = 7 * model.scalar_bytes * std::max({3 * model.text.d, model.text.feed, 3 * model.label.d,
            model.label.feed, model.hidden, model.start.width, model.end.width, model.span.width, model.prompt.width});
        for (int i = Tokens; i < Slots; ++i) {
            if ((i >= RawGemm && i != RelativeQkv) || !sizes[i] || sizes[i] + slack <= [buffers[i] length]) continue;
            MTLResourceOptions mode = i <= Output ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
            id<MTLBuffer> buf = [ctx.device newBufferWithLength:sizes[i] + slack options:mode];
            if (!buf) throw std::runtime_error("Could not allocate GLiNER Metal scratch");
            buffers[i] = buf;
        }
        std::memcpy([buffers[Tokens] contents], x.tokens, sizes[Tokens]);
        std::memcpy([buffers[WordIndex] contents], x.word_indices, sizes[WordIndex]);
        Slot labels = model.bi ? LabelTokens : LabelIndex;
        std::memcpy([buffers[labels] contents], x.labels, sizes[labels]);
        paced = interactive;
        try {
            if (sizes[RelativeQkv]) model.prepare_relative_cache(*this);
            model.forward(*this, x, paced);
            submit();
            wait_pending();
            if (model.scalar_bytes == 2) m4.save_archive();
        } catch (...) {
            if (encoder) [encoder endEncoding];
            encoder = nil;
            command = nil;
            tfmetal::wait_until_done(pending);
            pending = nil;
            throw;
        }
        std::memcpy(out, [buffers[Output] contents], sizes[Output]);
    }

    void items(Kernel op, int work, Params p, std::initializer_list<Ref> args) {
        launch(op, (work + threads - 1) / threads, threads, p, args);
    }

    void finish_relative_cache() {
        submit();
        wait_pending();
    }

    void group(Kernel op, int groups, Params p, std::initializer_list<Ref> args) {
        if (op != Kernel::Lstm) return launch(op, groups, 1, p, args);
        const int steps = p.span;
        for (; p.seq < steps; ++p.seq)
            encode(pipes[size_t(op)], MTLSizeMake(groups * ((p.d / 2 + 31) / 32), 1, 1), p, args, threads);
        if (paced) submit();
    }

    void attention(Params p, Ref relative, Ref tokens) {
        const int width = p.d / p.heads;
        if (heads && width % 8 == 0 && p.seq <= 768) {
            const int tiles = (p.seq + 7) / 8, groups = (p.rows / p.seq) * p.heads * tiles;
            const int slice = paced ? std::max(1, std::min(256, 20000000 /
                (p.seq * width * 8 * (p.span ? 3 : 1)))) : groups;
            for (int first = 0; first < groups; first += slice) {
                p.base = first;
                dispatch(heads, MTLSizeMake(std::min(slice, groups - first), 1, 1), p,
                         {{Qkv}, relative, tokens, {Attended}}, 256, 8 * tiles * 8 * sizeof(float));
            }
        } else if (flash_m4 && p.seq >= 32 && width <= 128) {
            constexpr int tile = 32;
            const int pitch = (width + tile - 1) / tile * tile;
            const size_t memory = 3 * tile * pitch * sizeof(uint16_t) +
                                  tile * tile * (sizeof(float) + sizeof(uint16_t));
            const int groups = (p.rows / p.seq) * p.heads * ((p.seq + tile - 1) / tile);
            const int slice = paced ? std::max(1, std::min(256, 20000000 /
                (p.seq * width * tile * (p.span ? 3 : 1)))) : groups;
            for (int first = 0; first < groups; first += slice) {
                p.base = first;
                dispatch(flash_m4, MTLSizeMake(std::min(slice, groups - first), 1, 1), p,
                         {{Qkv}, tokens, {Attended}, relative}, threads, memory);
            }
        } else if (model.scalar_bytes == 2 && !p.span && p.seq >= 32 && width <= 256 && width % 4 == 0) {
            constexpr int queries = 8, keys = 16;
            const int pitch = (width + 7) / 8 * 8, tiles = (p.seq + queries - 1) / queries;
            const size_t memory = (queries + 2*keys)*pitch*2 + queries*keys*8 +
                                  queries*pitch*4 + queries*8*4;
            launch(Kernel::Flash, (p.rows / p.seq) * p.heads * tiles, 1, p,
                   {{Qkv}, tokens, {Attended}}, memory);
        } else {
            group(Kernel::Attention, p.rows * p.heads, p, {{Qkv}, relative, tokens, {Attended}});
        }
    }

    void residual_norm(int k, Ref x, Linear linear, Norm norm, Params p, Ref tokens) {
        gemm(p.rows, p.d, k, x, linear.w, linear.b, {Residual}, ResidualAdd);
        group(Kernel::Norm, p.rows, p, {{Residual}, norm.w, norm.b, {State}, tokens});
    }

    void launch(Kernel op, int groups, int stride, Params p, std::initializer_list<Ref> args,
                size_t shared_bytes = 0) {
        int slice = paced ? 256 : groups;
        if (paced && (op == Kernel::Attention || op == Kernel::Flash))
            slice = std::min(slice, std::max(1, 20000000 /
                (p.seq * (p.d / p.heads) * (op == Kernel::Flash ? 8 : p.span ? 3 : 1))));
        for (int first = 0; first < groups; first += slice) {
            p.base = first * stride;
            dispatch(pipes[size_t(op)], MTLSizeMake(std::min(slice, groups - first), 1, 1),
                     p, args, op == Kernel::Norm || op == Kernel::Flash ? 32 : threads, shared_bytes);
        }
    }

    void gemm(int m, int n, int k, Ref a, Ref b, Ref bias, Ref out, int epi) {
        // Keep interactive submissions short to leave room for the display queue.
        int slice = paced ? std::min(m, std::max(32, int(80000000LL / (2LL * n * k)) / 32 * 32)) : m;
        bool has_bias = bias.slot != Absent;
        for (int first = 0; first < m; first += slice) {
            int rows = std::min(slice, m - first);
            Ref lhs = a.offset(size_t(first) * k * model.scalar_bytes);
            Ref dst = out.offset(size_t(first) * n * ((epi == Float || epi == ResidualAdd) ? 4 : model.scalar_bytes));
            if (quantized_gemm(rows, n, k, lhs, b, bias, dst, epi)) continue;
            if (model.scalar_bytes == 2 && m4.encode(get_encoder(), buffer(lhs), lhs.off, buffer(b), b.off, buffer(bias), bias.off,
                          has_bias, buffer(dst), dst.off, rows, n, k, metal_epilogue(epi))) {
                if (paced) submit();
            } else {
                Params p;
                p.rows = rows;
                p.d = n;
                p.seq = k;
                p.mode = epi;
                p.heads = has_bias;
                if (n < 16)
                    dispatch(few_outputs, MTLSizeMake((rows * n + threads - 1) / threads, 1, 1), p, {lhs, b, bias, dst});
                else
                    dispatch(product, MTLSizeMake((n + 15) / 16, (rows + 31) / 32, 1), p, {lhs, b, bias, dst}, 32);
            }
        }
    }

private:
    static tfmetal::M4Epi metal_epilogue(int epi) {
        switch (epi) {
            case ResidualAdd: return tfmetal::M4_EPI_RESIDUAL;
            case Float: return tfmetal::M4_EPI_FLOAT;
            case Relu: return tfmetal::M4_EPI_RELU;
            case Gelu: return tfmetal::M4_EPI_GELU_EXACT;
            case GeluTanh: return tfmetal::M4_EPI_GELU_TANH;
            default: return tfmetal::M4_EPI_STORE;
        }
    }

    tfmetal::Context ctx;
    tfmetal::MappedWeights weights;
    tfmetal::M4Gemm m4;
    QuantWeightsLayout quantized;
    std::array<id<MTLBuffer>, Slots> buffers{};
    std::array<id<MTLComputePipelineState>, size_t(Kernel::Count)> pipes{};
    id<MTLComputePipelineState> product = nil, few_outputs = nil, heads = nil, flash_m4 = nil, int8_gemm = nil;
    id<MTLCommandBuffer> command = nil, pending = nil;
    id<MTLComputeCommandEncoder> encoder = nil;
    bool paced = false;

    void init_quantized_weights() {
        struct Projection { Ref source; int rows, width; size_t data, scale; };
        std::vector<Projection> projections;
        auto collect = [&](Ref source, int rows, int width, size_t data, size_t scale) {
            projections.push_back({source, rows, width, data, scale});
        };
        quantized.build(model.text, collect);
        if (model.bi) quantized.build(model.label, collect);
        if (!quantized.bytes) return;
        int8_gemm = pipeline("gliner_gemm_i8");
        buffers[QuantWeights] = [ctx.device newBufferWithLength:quantized.bytes
                                                         options:MTLResourceStorageModePrivate];
        if (!buffers[QuantWeights]) throw std::runtime_error("Could not allocate GLiNER INT8 weights");
        for (const auto& w : projections) {
            Params p;
            p.d = w.width;
            dispatch(pipes[size_t(Kernel::Quantize)], MTLSizeMake(w.rows, 1, 1), p,
                     {w.source, {QuantWeights, w.data}, {QuantWeights, w.scale}}, 32);
        }
        submit();
        wait_pending();
    }

    bool quantized_gemm(int m, int n, int k, Ref x, Ref w, Ref bias, Ref out, int epi) {
        if (w.slot != Weights) return false;
        const auto weight = quantized.offsets.find(w.off);
        if (weight == quantized.offsets.end()) return false;
        Params p;
        p.rows = m;
        p.d = k;
        dispatch(pipes[size_t(Kernel::Quantize)], MTLSizeMake(m, 1, 1), p,
                 {x, {QuantInput}, {QuantScale}}, 32);
        p.d = n;
        p.seq = k;
        p.mode = epi;
        const auto q = weight->second;
        dispatch(int8_gemm, MTLSizeMake((n + 31) / 32, (m + 31) / 32, 1), p,
                 {{QuantInput}, {QuantWeights, q.data}, {QuantScale}, {QuantWeights, q.scale}, bias, out});
        return true;
    }

    id<MTLComputePipelineState> pipeline(const char* name) {
        auto result = tfmetal::make_pipeline(ctx, @(name));
        if (!result) throw std::runtime_error(ctx.last_error);
        return result;
    }

    id<MTLBuffer> buffer(Ref ref) const {
        return ref.slot == Weights || !buffers[ref.slot] ? weights.buf : buffers[ref.slot];
    }

    id<MTLComputeCommandEncoder> get_encoder() {
        if (!encoder) {
            command = [ctx.queue commandBuffer];
            encoder = [command computeCommandEncoder];
            if (!encoder) throw std::runtime_error("Could not create GLiNER Metal encoder");
        }
        return encoder;
    }

    void wait_pending() {
        if (!pending) return;
        tfmetal::wait_until_done(pending);
        std::string err;
        bool failed = tfmetal::cb_failed(pending, err);
        pending = nil;
        if (failed) throw std::runtime_error(err);
    }

    void submit() {
        if (!command) return;
        wait_pending();
        [encoder endEncoding];
        [command commit];
        pending = command;
        encoder = nil;
        command = nil;
    }

    void dispatch(id<MTLComputePipelineState> pipe, MTLSize groups, Params p,
                  std::initializer_list<Ref> refs, int block_threads = threads, size_t shared_bytes = 0) {
        encode(pipe, groups, p, refs, block_threads, shared_bytes);
        if (paced) submit();
    }

    void encode(id<MTLComputePipelineState> pipe, MTLSize groups, Params p,
                std::initializer_list<Ref> refs, int block_threads, size_t shared_bytes = 0) {
        auto enc = get_encoder();
        [enc setComputePipelineState:pipe];
        int i = 0;
        for (Ref ref : refs) [enc setBuffer:buffer(ref) offset:ref.off atIndex:i++];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        if (shared_bytes) [enc setThreadgroupMemoryLength:shared_bytes atIndex:0];
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(block_threads, 1, 1)];
    }
};

} // namespace

extern "C" {

const char* tf_gliner_last_error() { return last_error.c_str(); }

void* tf_gliner_create(const char* path, const char* shader, int device) {
    @autoreleasepool {
        try {
            last_error.clear();
            if (!path || !*path) throw std::runtime_error("Missing GLiNER weight path");
            auto engine = std::make_unique<MetalEngine>();
            engine->init(path, shader, device);
            return engine.release();
        } catch (const std::exception& e) {
            last_error = e.what();
            return nullptr;
        }
    }
}

void tf_gliner_destroy(void* handle) {
    @autoreleasepool { delete static_cast<MetalEngine*>(handle); }
}

int tf_gliner_score_spans(void* handle, const int* tokens, const int* words, const int* labels,
                          int batch, int seq, int num_words, int classes, int label_seq,
                          int interactive, float* out) {
    @autoreleasepool {
        try {
            last_error.clear();
            if (!handle || !out) throw std::runtime_error("Missing GLiNER handle or output");
            auto* engine = static_cast<MetalEngine*>(handle);
            std::lock_guard<std::mutex> lock(engine->mutex);
            engine->run({tokens, words, labels, batch, seq, num_words, classes, label_seq}, interactive != 0, out);
            return 0;
        } catch (const std::exception& e) {
            last_error = e.what();
            return -1;
        }
    }
}

} // extern "C"
