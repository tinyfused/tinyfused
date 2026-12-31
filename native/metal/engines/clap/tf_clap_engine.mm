// SPDX-License-Identifier: MIT
#import "tf_metal_core.h"
#include "engines/tf_clap_forward.h"

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

using namespace clap;
static thread_local std::string last_error;

class MetalEngine {
public:
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    tfmetal::MappedWeights weights;
    Schedule schedule;
    std::mutex mutex;

    ~MetalEngine() {
        m4.destroy();
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        if (device != 0) throw std::runtime_error("Metal CLAP uses the system default GPU");
        std::string msl, err;
        std::string source = tfmetal::resolve_shader_path(shader, "tf_clap.metal", "clap");
        if (source.empty()) throw std::runtime_error("Unable to resolve tf_clap.metal");
        if (!tfmetal::read_text_file(source, msl, err)) throw std::runtime_error(err);
        if (!tfmetal::init_context(ctx, msl, tfmetal::archive_cache_path("clap.metallib")))
            throw std::runtime_error(ctx.last_error);
        if (!tfmetal::mmap_weights(ctx, path, weights))
            throw std::runtime_error(ctx.last_error);
        NSString* sidecar = [NSString stringWithUTF8String:(std::string(path) + ".json").c_str()];
        NSData* manifest = [NSData dataWithContentsOfFile:sidecar];
        if (!manifest) throw std::runtime_error("Unable to read CLAP manifest");
        NSDictionary* json = [NSJSONSerialization JSONObjectWithData:manifest options:0 error:nil];
        if (![json[@"format"] isEqual:@"tfw_clap"] ||
            ![json[@"tensors"] isKindOfClass:NSDictionary.class])
            throw std::runtime_error("Invalid CLAP manifest");
        NSDictionary* tensors = json[@"tensors"];
        std::unordered_map<std::string, size_t> offsets;
        for (NSString* key in tensors) {
            NSDictionary* tensor = tensors[key];
            if (![tensor isKindOfClass:NSDictionary.class] ||
                ![tensor[@"offset"] isKindOfClass:NSNumber.class])
                throw std::runtime_error("Invalid CLAP tensor descriptor");
            offsets.emplace([key UTF8String], [tensor[@"offset"] unsignedLongLongValue]);
        }
        schedule.bind([&](const std::string& name, size_t bytes) {
            std::string missing;
            size_t off = tfmetal::tfw_require(offsets, name, missing);
            if (!missing.empty()) throw std::runtime_error("Missing CLAP tensor " + name);
            NSString* key = [NSString stringWithUTF8String:name.c_str()];
            NSNumber* nbytes = tensors[key][@"nbytes"];
            if (![nbytes isKindOfClass:NSNumber.class] || [nbytes unsignedLongLongValue] != bytes ||
                off % 256 != 0 || !tfmetal::tfw_range_ok(weights, off, bytes))
                throw std::runtime_error("Invalid CLAP tensor span for " + name);
            return Ref{Weights, off};
        });
        for (size_t i = 0; i < kernel_names.size(); ++i)
            pipes[i] = pipeline(kernel_names[i]);
        gemm_pipe = pipeline("clap_gemm");
        norm_w1_768 = pipeline("clap_norm_w1_768");
        m4.init(ctx);
        tfmetal::save_archive(ctx);
    }

    void run(const void* input, const int* flags, float* out, int batch, int seq,
             bool fusion, bool interactive, __fp16* hidden_out = nullptr) {
        auto sizes = Schedule::scratch(batch, seq, fusion);
        for (int i = Input; i < Slots; ++i) {
            if (sizes[i] <= [buffers[i] length]) continue;
            const bool host_access = i == Input || i == Flags || i == Output;
            MTLResourceOptions options = host_access ? MTLResourceStorageModeShared
                                                     : MTLResourceStorageModePrivate;
            id<MTLBuffer> buffer = [ctx.device newBufferWithLength:sizes[i] options:options];
            if (!buffer) throw std::runtime_error("Could not allocate CLAP Metal scratch buffers");
            buffers[i] = buffer;
        }
        const size_t hidden_bytes = hidden_out
            ? size_t(batch) * size_t(seq ? seq : 64) * size_t(text_dim) * sizeof(__fp16)
            : 0;
        if (hidden_bytes > [hidden_stage length]) {
            hidden_stage = [ctx.device newBufferWithLength:hidden_bytes options:MTLResourceStorageModeShared];
            if (!hidden_stage) throw std::runtime_error("Could not allocate CLAP Metal hidden staging buffer");
        }
        std::memcpy([buffers[Input] contents], input, sizes[Input]);
        if (flags) std::memcpy([buffers[Flags] contents], flags, sizes[Flags]);
        paced = interactive;
        pending.valid = false;
        try {
            if (seq) schedule.text(*this, batch, seq);
            else schedule.audio(*this, batch, fusion);
            if (hidden_bytes) {
                flush_gemm();
                if (encoder) { [encoder endEncoding]; encoder = nil; }
                if (!command) command = [ctx.queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
                [blit copyFromBuffer:buffers[State] sourceOffset:0 toBuffer:hidden_stage destinationOffset:0 size:hidden_bytes];
                [blit endEncoding];
            }
            finish();
        } catch (...) {
            pending.valid = false;
            if (encoder) [encoder endEncoding];
            encoder = nil;
            command = nil;
            for (id<MTLCommandBuffer> pending : submitted) tfmetal::wait_until_done(pending);
            submitted.clear();
            throw;
        }
        std::memcpy(out, [buffers[Output] contents], sizes[Output]);
        if (hidden_bytes) std::memcpy(hidden_out, [hidden_stage contents], hidden_bytes);
    }

    void items(Kernel op, int work, Params p, std::initializer_list<Ref> args) {
        if (op == Kernel::BiasAct && pending.valid && m4.ready && !paced && args.size() == 3) {
            auto it = args.begin();
            Ref in_ref = *it++;
            Ref bias_ref = *it++;
            Ref res_ref = *it++;
            int epi = -1;
            Ref dst_ref = pending.c;
            if (p.mode == Identity) epi = tfmetal::M4_EPI_STORE;
            else if (p.mode == Gelu) epi = tfmetal::M4_EPI_GELU_EXACT;
            else if (p.mode == Relu) epi = tfmetal::M4_EPI_RELU;
            else if (p.mode == Add) { epi = tfmetal::M4_EPI_RESIDUAL_F16; dst_ref = res_ref; }
            if (epi >= 0 && in_ref.slot == pending.c.slot && in_ref.off == pending.c.off &&
                p.rows == pending.m && p.d == pending.n) {
                PendingGemm pg = pending;
                pending.valid = false;
                if (encode_m4(pg.m, pg.n, pg.k, pg.a, pg.b, bias_ref, true, dst_ref, epi)) return;
                run_gemm(pg.m, pg.n, pg.k, pg.a, pg.b, pg.c);
            }
        }
        flush_gemm();
        constexpr int threads = 128;
        int slice = paced ? 256 * threads : work;
        for (int first = 0; first < work; first += slice) {
            p.base = first;
            int n = std::min(slice, work - first);
            launch(pipes[size_t(op)], (n + threads - 1) / threads, threads, p, args);
        }
    }

    void group(Kernel op, int groups, int threads, Params p, std::initializer_list<Ref> args) {
        flush_gemm();
        if (op == Kernel::Norm && p.d == 768 && (p.mode == 0 || p.mode == 1 || p.mode == 2) &&
            norm_w1_768 != nil) {
            int n_blocks = (groups + 3) / 4;
            int slice = paced ? 64 : n_blocks;
            for (int first = 0; first < n_blocks; first += slice) {
                p.base = first;
                launch(norm_w1_768, std::min(n_blocks - first, slice), 128, p, args);
            }
            return;
        }
        int slice = paced ? 256 : groups;
        for (int first = 0; first < groups; first += slice) {
            p.base = first;
            launch(pipes[size_t(op)], std::min(groups - first, slice), threads, p, args);
        }
    }

    void audio_attention(Params p, std::initializer_list<Ref> args) {
        group(Kernel::AudioAttn, p.rows / 64 * (p.d / 24), 128, p, args);  // a window of a head each
    }

    void text_attention(Params p, std::initializer_list<Ref> args) {
        group(Kernel::TextAttn, p.batch * (p.d / 64) * ((p.seq + 31) / 32), 128, p, args);
    }

    void gemm(int m, int n, int k, Ref a, Ref b, Ref c) {
        flush_gemm();
        if (m4.ready && !paced) {
            pending = {true, m, n, k, a, b, c};
            return;
        }
        run_gemm(m, n, k, a, b, c);
    }

private:
    struct PendingGemm {
        bool valid = false;
        int m = 0, n = 0, k = 0;
        Ref a{}, b{}, c{};
    } pending;

    bool encode_m4(int m, int n, int k, Ref a, Ref b, Ref bias, bool has_bias, Ref out, int epi) {
        if (!encoder) {
            command = [ctx.queue commandBuffer];
            encoder = [command computeCommandEncoder];
            if (!encoder) throw std::runtime_error("Could not create CLAP Metal compute encoder");
        }
        id<MTLBuffer> buf_a = a.slot == Weights ? weights.buf : buffers[a.slot];
        id<MTLBuffer> buf_b = b.slot == Weights ? weights.buf : buffers[b.slot];
        id<MTLBuffer> buf_bias = has_bias ? (bias.slot == Weights ? weights.buf : buffers[bias.slot]) : nil;
        id<MTLBuffer> buf_out = out.slot == Weights ? weights.buf : buffers[out.slot];
        return m4.encode(encoder, buf_a, a.off, buf_b, b.off, buf_bias, has_bias ? bias.off : 0,
                         has_bias, buf_out, out.off, m, n, k, epi);
    }

    void flush_gemm() {
        if (!pending.valid) return;
        PendingGemm pg = pending;
        pending.valid = false;
        run_gemm(pg.m, pg.n, pg.k, pg.a, pg.b, pg.c);
    }

    void run_gemm(int m, int n, int k, Ref a, Ref b, Ref c) {
        int slice = m;
        if (paced) {
            // Keep each submission bounded by both compute and bandwidth.
            int rows = int(160000000LL / (2LL * n * k));
            slice = std::min(m, std::max(32, rows / 32 * 32));
        }
        for (int first = 0; first < m; first += slice) {
            int rows = std::min(slice, m - first);
            if (m4.ready) {
                if (!encoder) {
                    command = [ctx.queue commandBuffer];
                    encoder = [command computeCommandEncoder];
                    if (!encoder) throw std::runtime_error("Could not create CLAP Metal compute encoder");
                }
                id<MTLBuffer> buf_a = a.slot == Weights ? weights.buf : buffers[a.slot];
                id<MTLBuffer> buf_b = b.slot == Weights ? weights.buf : buffers[b.slot];
                id<MTLBuffer> buf_c = c.slot == Weights ? weights.buf : buffers[c.slot];
                if (m4.encode(encoder,
                              buf_a, a.off + (size_t)first * (size_t)k * sizeof(__fp16),
                              buf_b, b.off,
                              nil, 0, false,
                              buf_c, c.off + (size_t)first * (size_t)n * sizeof(__fp16),
                              rows, n, k, tfmetal::M4_EPI_STORE)) {
                    if (paced) {
                        id<MTLCommandBuffer> done = commit();
                        submitted.push_back(done);
                        if (submitted.size() == 2) {
                            id<MTLCommandBuffer> previous = submitted.front();
                            tfmetal::wait_until_done(previous);
                            std::string err;
                            if (tfmetal::cb_failed(previous, err)) throw std::runtime_error(err);
                            submitted.erase(submitted.begin());
                        }
                    }
                    continue;
                }
            }
            Params p{m, n, k};
            p.base = first;
            launch(gemm_pipe, ((rows + 31) / 32) * ((n + 63) / 64), 128, p, {a, b, c});
        }
    }

    std::array<id<MTLBuffer>, Slots> buffers{};
    id<MTLBuffer> hidden_stage = nil;
    std::array<id<MTLComputePipelineState>, size_t(Kernel::Count)> pipes{};
    id<MTLComputePipelineState> gemm_pipe = nil;
    id<MTLComputePipelineState> norm_w1_768 = nil;
    id<MTLCommandBuffer> command = nil;
    id<MTLComputeCommandEncoder> encoder = nil;
    std::vector<id<MTLCommandBuffer>> submitted;
    bool paced = false;

    id<MTLComputePipelineState> pipeline(const char* name) {
        id<MTLComputePipelineState> pso = tfmetal::make_pipeline(ctx, [NSString stringWithUTF8String:name]);
        if (!pso) throw std::runtime_error(ctx.last_error);
        return pso;
    }

    id<MTLCommandBuffer> commit() {
        if (!command) return nil;
        if (encoder) [encoder endEncoding];
        [command commit];
        id<MTLCommandBuffer> done = command;
        command = nil;
        encoder = nil;
        return done;
    }

    void launch(id<MTLComputePipelineState> pso, int count, int threads, Params p,
                std::initializer_list<Ref> args) {
        if (!encoder) {
            command = [ctx.queue commandBuffer];
            encoder = [command computeCommandEncoder];
            if (!encoder) throw std::runtime_error("Could not create CLAP Metal compute encoder");
        }
        [encoder setComputePipelineState:pso];
        int i = 0;
        for (Ref ref : args) {
            id<MTLBuffer> buf = ref.slot == Weights ? weights.buf : buffers[ref.slot];
            [encoder setBuffer:buf offset:ref.off atIndex:i++];
        }
        [encoder setBytes:&p length:sizeof(p) atIndex:7];
        [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        if (paced) {
            id<MTLCommandBuffer> done = commit();
            submitted.push_back(done);
            // Leave no more than one submission outstanding between dispatches.
            if (submitted.size() == 2) {
                id<MTLCommandBuffer> previous = submitted.front();
                tfmetal::wait_until_done(previous);
                std::string err;
                if (tfmetal::cb_failed(previous, err)) throw std::runtime_error(err);
                submitted.erase(submitted.begin());
            }
        }
    }

    void finish() {
        flush_gemm();
        id<MTLCommandBuffer> last = commit();
        if (!last && !submitted.empty()) {
            last = submitted.back();
            submitted.pop_back();
        }
        tfmetal::wait_until_done(last);
        std::string err;
        if (tfmetal::cb_chain_failed(last, submitted, err)) throw std::runtime_error(err);
    }
};

} // namespace

extern "C" {

const char* tf_clap_last_error() { return last_error.c_str(); }

void* tf_clap_create(const char* path, const char* shader, int device) {
    @autoreleasepool {
        try {
            if (!path || !*path) throw std::runtime_error("Missing CLAP weight path");
            std::unique_ptr<MetalEngine> engine(new MetalEngine());
            engine->init(path, shader, device);
            return engine.release();
        } catch (const std::exception& e) {
            last_error = e.what();
            return nullptr;
        }
    }
}

void tf_clap_destroy(void* handle) {
    @autoreleasepool {
        delete static_cast<MetalEngine*>(handle);
    }
}

int tf_clap_audio(void* handle, const float* mel, const int* flags, int batch, int mode, float* out) {
    @autoreleasepool {
        try {
            bool fusion = false;
            if (!handle || !out || !validate_audio(mel, flags, batch, fusion))
                throw std::runtime_error("Invalid CLAP audio arguments");
            auto& engine = *static_cast<MetalEngine*>(handle);
            std::lock_guard<std::mutex> guard(engine.mutex);
            engine.run(mel, flags, out, batch, 0, fusion, mode != 0);
            return 0;
        } catch (const std::exception& e) {
            last_error = e.what();
            return -1;
        }
    }
}

int tf_clap_audio_hidden(void* handle, const float* mel, const int* flags, int batch, int mode, float* out, __fp16* hidden_out) {
    @autoreleasepool {
        try {
            bool fusion = false;
            if (!handle || !out || !validate_audio(mel, flags, batch, fusion))
                throw std::runtime_error("Invalid CLAP audio arguments");
            auto& engine = *static_cast<MetalEngine*>(handle);
            std::lock_guard<std::mutex> guard(engine.mutex);
            engine.run(mel, flags, out, batch, 0, fusion, mode != 0, hidden_out);
            return 0;
        } catch (const std::exception& e) {
            last_error = e.what();
            return -1;
        }
    }
}

int tf_clap_text(void* handle, const int* tokens, int batch, int seq, int mode, float* out) {
    @autoreleasepool {
        try {
            if (!handle || !out || !validate_text(tokens, batch, seq))
                throw std::runtime_error("Invalid CLAP text arguments");
            auto& engine = *static_cast<MetalEngine*>(handle);
            std::lock_guard<std::mutex> guard(engine.mutex);
            engine.run(tokens, nullptr, out, batch, seq, false, mode != 0);
            return 0;
        } catch (const std::exception& e) {
            last_error = e.what();
            return -1;
        }
    }
}

int tf_clap_text_hidden(void* handle, const int* tokens, int batch, int seq, int mode, float* out, __fp16* hidden_out) {
    @autoreleasepool {
        try {
            if (!handle || !out || !validate_text(tokens, batch, seq))
                throw std::runtime_error("Invalid CLAP text arguments");
            auto& engine = *static_cast<MetalEngine*>(handle);
            std::lock_guard<std::mutex> guard(engine.mutex);
            engine.run(tokens, nullptr, out, batch, seq, false, mode != 0, hidden_out);
            return 0;
        } catch (const std::exception& e) {
            last_error = e.what();
            return -1;
        }
    }
}

} // extern "C"
