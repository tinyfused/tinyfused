// SPDX-License-Identifier: MIT
#include "tf_metal_core.h"
#include "engines/tf_nemotron_parse_model.h"

#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <unordered_map>

namespace {
using namespace nemotron;
static thread_local std::string last_error;

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

struct Metal {
    static constexpr int query_tile = 32;
    static constexpr bool tiled_steps = false;
    static constexpr int vision_threads = 128;

    struct Buffer {
        id<MTLBuffer> data = nil;
        size_t offset = 0;
        Buffer at(size_t n) const { return {data, offset + n}; }
    };

    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    tfmetal::MappedWeights weights;
    std::unordered_map<std::string, size_t> offsets;
    id<MTLComputePipelineState> kernels[kernel_count]{};
    tfmetal::Bf12Pool bf12;
    bool bf_tried = false;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> encoder = nil;
    std::vector<id<MTLCommandBuffer>> pending;
    std::map<std::tuple<int, int, int, bool>, MPSMatrixMultiplication*> plans;

    ~Metal() {
        try { finish(); } catch (...) {}
        m4.destroy();
        tfmetal::destroy_bf12_pool(bf12);
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    Config open(const char* path, const char* shader) {
        std::string msl, err;
        std::string src = tfmetal::resolve_shader_path(shader, "tf_nemotron_parse.metal", "nemotron_parse");
        check(!src.empty(), "Nemotron Parse Metal shader is missing");
        bool read = tfmetal::read_text_file(src, msl, err);
        check(read, err);
        bool ready = tfmetal::init_context(ctx, msl, tfmetal::archive_cache_path("nemotron_parse.metallib"));
        check(ready, ctx.last_error);
        m4.init(ctx);
        bool mapped = tfmetal::mmap_weights(ctx, path, weights, false);
        check(mapped, ctx.last_error);
        NSString* manifest = [NSString stringWithUTF8String:(std::string(path) + ".json").c_str()];
        NSData* data = [NSData dataWithContentsOfFile:manifest];
        check(data != nil, "Cannot read Nemotron Parse manifest");
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        check([obj isKindOfClass:[NSDictionary class]] &&
                [obj[@"format"] isEqual:@"tfw_nemotron_parse"], "Wrong Nemotron Parse manifest format");
        NSDictionary* table = obj[@"offsets"];
        NSDictionary* config = obj[@"config"];
        check([table isKindOfClass:[NSDictionary class]] &&
                [config isKindOfClass:[NSDictionary class]], "Missing manifest configuration or offsets");
        for (NSString* key in table) {
            check([table[key] isKindOfClass:[NSNumber class]], "Invalid tensor offset");
            offsets.emplace([key UTF8String], [table[key] unsignedLongLongValue]);
        }
        auto i = [&](NSString* key) {
            id value = config[key];
            check([value isKindOfClass:[NSNumber class]], "Invalid Nemotron Parse geometry field");
            long long n = [value longLongValue];
            check(n >= 0 && n <= 1000000 && [value doubleValue] == double(n),
                    "Invalid integer in model geometry");
            return int(n);
        };
        for (unsigned k = 0; k < kernel_count; ++k) {
            kernels[k] = tfmetal::make_pipeline(ctx, [NSString stringWithUTF8String:kernel_names[k]]);
            check(kernels[k] != nil, std::string("Cannot build ") + kernel_names[k] + ": " + ctx.last_error);
        }
        tfmetal::save_archive(ctx);
        return {i(@"height"), i(@"width"), i(@"patch"), i(@"cls"), i(@"vision_dim"),
                i(@"vision_ffn"), i(@"vision_layers"), i(@"dim"), i(@"ffn"), i(@"layers"),
                i(@"heads"), i(@"vocab"), i(@"max_context"), i(@"eos"), i(@"start"), i(@"summary")};
    }

    size_t require(const std::string& name, size_t n) {
        std::string missing;
        size_t off = tfmetal::tfw_require(offsets, name, missing);
        check(missing.empty(), "Missing tensor " + name);
        check(off % 256 == 0 && tfmetal::tfw_range_ok(weights, off, n), "Invalid tensor span for " + name);
        return off;
    }

    Buffer allocate(size_t n, bool shared = false) {
        id<MTLBuffer> b = [ctx.device newBufferWithLength:n options:shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
        check(b != nil, "Cannot allocate Nemotron Parse Metal buffer");
        return {b, 0};
    }
    Buffer weight(size_t off) { return {weights.buf, off}; }

    void upload(Buffer buf, const void* src, size_t n) {
        std::memcpy(static_cast<char*>([buf.data contents]) + buf.offset, src, n);
    }
    void download(Buffer buf, void* dest, size_t n) {
        if (n) std::memcpy(dest, static_cast<const char*>([buf.data contents]) + buf.offset, n);
    }
    void clear(Buffer buf, size_t n) {
        end_encoder();
        auto b = [command() blitCommandEncoder];
        [b fillBuffer:buf.data range:NSMakeRange(buf.offset, n) value:0];
        [b endEncoding];
    }

    id<MTLCommandBuffer> command() {
        if (!cb) cb = [ctx.queue commandBuffer];
        check(cb != nil, "Cannot create Metal command buffer");
        return cb;
    }
    void end_encoder() {
        if (encoder) [encoder endEncoding];
        encoder = nil;
    }
    void yield() {
        if (!cb) return;
        end_encoder();
        [cb commit];
        pending.push_back(cb);
        cb = nil;
        if (pending.size() >= 2) {
            tfmetal::wait_until_done(pending.front());
            std::string err;
            bool failed = tfmetal::cb_failed(pending.front(), err);
            pending.erase(pending.begin());
            check(!failed, err);
        }
    }
    void finish() {
        end_encoder();
        if (cb) {
            [cb commit];
        } else if (!pending.empty()) {
            cb = pending.back();
            pending.pop_back();
        }
        if (!cb) return;
        tfmetal::wait_until_done(cb);
        std::string error;
        bool failed = tfmetal::cb_chain_failed(cb, pending, error);
        cb = nil;
        check(!failed, error);
    }

    void bind(unsigned index, const Buffer& b) {
        [encoder setBuffer:b.data offset:b.offset atIndex:index];
    }
    template<class P>
    void bind(unsigned index, const P& p) {
        [encoder setBytes:&p length:sizeof(P) atIndex:index];
    }

    template<class... Args>
    void run(Kernel k, unsigned gx, unsigned gy, unsigned tx, const Args&... args) {
        if (!encoder) encoder = [command() computeCommandEncoder];
        [encoder setComputePipelineState:kernels[k]];
        unsigned i = 0;
        (bind(i++, args), ...);
        [encoder dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
                 threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    static MPSMatrix* matrix(Buffer b, int rows, int columns, bool f32) {
        auto desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:columns
            rowBytes:size_t(columns) * (f32 ? 4 : 2) dataType:f32 ? MPSDataTypeFloat32 : MPSDataTypeFloat16];
        return [[MPSMatrix alloc] initWithBuffer:b.data offset:b.offset descriptor:desc];
    }
    void gemm(Buffer a, Buffer w, Buffer y, int rows, int n, int k, bool f32) {
        if (m4.ready && rows >= 4) {
            if (!encoder) encoder = [command() computeCommandEncoder];
            const auto epi = f32 ? tfmetal::M4_EPI_FLOAT : tfmetal::M4_EPI_STORE;
            if (m4.encode(encoder, a.data, a.offset, w.data, w.offset, nil, 0, false,
                          y.data, y.offset, rows, n, k, epi)) {
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                return;
            }
        }
        end_encoder();
        auto& op = plans[{rows, n, k, f32}];
        if (!op) op = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
            transposeLeft:false transposeRight:true resultRows:rows resultColumns:n
            interiorColumns:k alpha:1.0 beta:0.0];
        [op encodeToCommandBuffer:command() leftMatrix:matrix(a, rows, k, false)
                       rightMatrix:matrix(w, n, k, false) resultMatrix:matrix(y, rows, n, f32)];
    }

    void prepare_bf12(const std::vector<Linear*>& matrices) {
        if (bf_tried) return;
        bf_tried = true;
        std::vector<tfmetal::Bf12Spec> specs;
        for (auto m : matrices) specs.push_back({m->w, m->n, m->k});
        if (!tfmetal::pack_bf12_pool(ctx, kernels[pack_bf12], weights.buf, specs, tfmetal::Bf12Policy::Rounded, bf12)) return;
        for (size_t i = 0; i < matrices.size() && i < bf12.mats.size(); ++i)
            if (bf12.mats[i].valid) matrices[i]->bf = int(i);
    }

    void bf_buffers(int i, Buffer& a, Buffer& b, Buffer& ep, Buffer& ec, Buffer& ev, int& escapes) {
        const auto& m = bf12.mats[i];
        a = {bf12.b_hi8, m.hi8_off};
        b = {bf12.b_lo4, m.lo4_off};
        ep = {bf12.b_esc_ptr, m.esc_ptr_off};
        ec = {bf12.b_esc_col, m.esc_col_off};
        ev = {bf12.b_esc_val, m.esc_val_off};
        escapes = m.n_esc;
    }

    void resize(Buffer& b, size_t bytes, bool shared = false) { b = allocate(bytes, shared); }
    void reset_graphs() {}
    void flush_tuning() {}
    bool supports_graph() const { return false; }
    template<class Step> void replay(int, Step&& step) { step(); }
};

struct Engine {
    Metal gpu;
    std::unique_ptr<Model<Metal>> model;
    std::mutex lock;
};

template<class Call>
int invoke(void* ptr, Call&& call) {
    @autoreleasepool {
        if (!ptr) {
            last_error = "Invalid Nemotron Parse handle";
            return -1;
        }
        auto& eng = *static_cast<Engine*>(ptr);
        std::lock_guard<std::mutex> guard(eng.lock);
        try {
            return call(*eng.model);
        } catch (const std::exception& e) {
            last_error = e.what();
            try { eng.gpu.finish(); } catch (...) {}
            return -1;
        }
    }
}
}  // namespace

extern "C" {

const char* tf_np_last_error() { return last_error.c_str(); }

void* tf_np_create(const char* tfw, const char* shader, int context, int) {
    @autoreleasepool {
        try {
            check(tfw && *tfw, "Missing Nemotron Parse weights path");
            auto eng = std::make_unique<Engine>();
            Config config = eng->gpu.open(tfw, shader);
            eng->model = std::make_unique<Model<Metal>>(eng->gpu, config, context);
            eng->model->bind_weights();
            eng->model->allocate();
            return eng.release();
        } catch (const std::exception& e) {
            last_error = e.what();
            return nullptr;
        }
    }
}

void tf_np_destroy(void* engine) {
    @autoreleasepool { delete static_cast<Engine*>(engine); }
}

int tf_np_encode(void* engine, const float* image, float* out, int interactive) {
    return invoke(engine, [&](Model<Metal>& model) {
        check(image != nullptr, "Missing page pixels");
        model.encode_page(image, out, interactive != 0);
        return 0;
    });
}

int tf_np_decode(void* engine, const int* ids, int prefix, int count, float penalty,
                 int format, int interactive, int graph, int force_eos, int* out, float* logits) {
    return invoke(engine, [&](Model<Metal>& model) {
        return model.decode(ids, prefix, count, penalty, format, interactive != 0,
                            graph != 0, force_eos != 0, out, logits);
    });
}

}  // extern "C"
