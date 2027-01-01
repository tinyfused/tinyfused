// SPDX-License-Identifier: MIT
// Shared Objective-C++ runtime helpers for Bare-Metal Plan-90 engines (tf_metal_p90_rt.h).
// Provides:
//   - Single-command-buffer MPSMatrixMultiplication cache (zero CPU sync between GEMMs and shaders!)
//   - Unified MSL shader concatenation + MTLBinaryArchive disk cache
//   - NSJSONSerialization .tfw.json parser + shared-memory MTLBuffer helpers
#pragma once

#import "tf_metal_core.h"
#include "tf_metal_step.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace tfp90 {

struct MmKey {
    int M, N, K, beta_i, w_trans;
    bool operator==(const MmKey& o) const { return M == o.M && N == o.N && K == o.K && beta_i == o.beta_i && w_trans == o.w_trans; }
};
struct MmHash {
    size_t operator()(const MmKey& k) const {
        return (((size_t)k.M * 1315423911u) ^ ((size_t)k.N * 2654435761u) ^ ((size_t)k.K * 97531u) ^ (size_t)(k.beta_i + 2 * k.w_trans));
    }
};

struct JsonMeta {
    NSDictionary* cfg = nil;
    std::unordered_map<std::string, NSUInteger> offsets;
};

inline bool parse_tfw_json(const std::string& json_path, JsonMeta& out, std::string& err) {
    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:json_path.c_str()]];
        if (!data) { err = "Cannot read " + json_path; return false; }
        NSError* jerr = nil;
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&jerr];
        if (![obj isKindOfClass:[NSDictionary class]]) {
            err = jerr ? std::string([[jerr localizedDescription] UTF8String]) : "Invalid JSON";
            return false;
        }
        NSDictionary* root = (NSDictionary*)obj;
        NSDictionary* c = root[@"config"];
        NSDictionary* t = root[@"tensors"];
        if (![c isKindOfClass:[NSDictionary class]] || ![t isKindOfClass:[NSDictionary class]]) {
            err = "Missing config/tensors in " + json_path;
            return false;
        }
        out.cfg = c;
        for (NSString* key in t) {
            id val = t[key];
            if ([val isKindOfClass:[NSNumber class]]) {
                out.offsets[std::string([key UTF8String])] = (NSUInteger)[val unsignedLongLongValue];
            } else if ([val isKindOfClass:[NSDictionary class]] && val[@"offset"]) {
                out.offsets[std::string([key UTF8String])] = (NSUInteger)[val[@"offset"] unsignedLongLongValue];
            }
        }
        return true;
    }
}

inline int j_int(NSDictionary* d, const char* k, int def = 0) {
    id v = d[[NSString stringWithUTF8String:k]];
    return (v && [v respondsToSelector:@selector(intValue)]) ? [v intValue] : def;
}
inline float j_float(NSDictionary* d, const char* k, float def = 0.0f) {
    id v = d[[NSString stringWithUTF8String:k]];
    return (v && [v respondsToSelector:@selector(floatValue)]) ? [v floatValue] : def;
}

struct Slice { id<MTLBuffer> buf = nil; NSUInteger off = 0; };

using tfmetal::StepAttnParams;
using tfmetal::TiledAttnParams;

struct MetalBase : tfmetal::Room {
    tfmetal::Context ctx;
    tfmetal::MappedWeights weights;
    std::unordered_map<std::string, NSUInteger> offsets;
    std::unordered_map<MmKey, MPSMatrixMultiplication*, MmHash> mm_cache;
    tfmetal::TiledAttention attn;
    tfmetal::StepAttention step;
    std::unordered_map<void*, id<MTLComputePipelineState>> by4;
    std::unordered_map<NSUInteger, id<MTLBuffer>> dw_weights;
    id<MTLComputePipelineState> p_im2col[3] = {nil, nil, nil}, p_gn[2] = {nil, nil};
    id<MTLBuffer> dummy = nil; // 64-byte dummy buffer for optional nil bindings in MSL
    mutable std::string missing_key;

    // Active command buffer / compute encoder during a forward pass
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;

    NSUInteger off(const std::string& k) const { return tfmetal::tfw_require(offsets, k, missing_key); }
    NSUInteger off_opt(const std::string& k) const { return tfmetal::tfw_optional(offsets, k); }
    bool has_key(const std::string& k) const { return offsets.find(k) != offsets.end(); }

    bool init(const char* shader_path_arg, const char* shader_file, const char* subdir,
              const char* archive_name, const std::vector<const char*>& core_files,
              const char* tfw_path, JsonMeta& meta, std::string& err)
    {
        if (!tfw_path || !tfw_path[0]) { err = "tfw_path is null or empty"; return false; }
        std::string tfw_s(tfw_path);
        if (!parse_tfw_json(tfw_s + ".json", meta, err)) return false;
        offsets = meta.offsets;

        std::string combined;
        for (const char* cf : core_files) {
            std::string cp = tfmetal::resolve_shader_path(nullptr, cf, nullptr);
            if (cp.empty()) { err = std::string("Cannot find core shader ") + cf; return false; }
            std::string part;
            if (!tfmetal::read_text_file(cp, part, err)) return false;
            combined += part + "\n";
        }
        if (shader_file && shader_file[0]) {
            std::string sp = tfmetal::resolve_shader_path(shader_path_arg, shader_file, subdir);
            if (sp.empty()) { err = std::string("Cannot find shader ") + shader_file; return false; }
            std::string part;
            if (!tfmetal::read_text_file(sp, part, err)) return false;
            // Strip duplicate #include <metal_stdlib> / using namespace metal; if already in core_files
            if (!core_files.empty()) {
                for (const char* tok : {"#include <metal_stdlib>", "using namespace metal;"}) {
                    size_t pos = 0;
                    while ((pos = part.find(tok, pos)) != std::string::npos) {
                        part.replace(pos, std::strlen(tok), "");
                    }
                }
            }
            combined += part + "\n";
        }

        std::string arch = tfmetal::archive_cache_path(archive_name);
        if (!tfmetal::init_context(ctx, combined, arch)) { err = ctx.last_error; return false; }
        if (!tfmetal::mmap_weights(ctx, tfw_s, weights)) { err = ctx.last_error; return false; }
        dummy = alloc(256);
        return has_room(err);
    }

    id<MTLComputePipelineState> pso(const char* name) {
        return tfmetal::make_pipeline(ctx, [NSString stringWithUTF8String:name]);
    }
    // `name` plus `name`_by4, which takes four channels per thread. disp_threads_1d and disp_threads_2d pick that one when
    // the first grid size is a multiple of four.
    id<MTLComputePipelineState> pso_by4(const char* name) {
        id<MTLComputePipelineState> p = pso(name);
        if (p) by4[(__bridge void*)p] = pso((std::string(name) + "_by4").c_str());
        return p;
    }
    void use_by4(id<MTLComputePipelineState> __strong &p, int& n) const {
        auto it = n % 4 == 0 ? by4.find((__bridge void*)p) : by4.end();
        if (it != by4.end() && it->second) { p = it->second; n /= 4; }
    }

    id<MTLBuffer> alloc(size_t bytes) {
        return kept([ctx.device newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModeShared]);
    }
    id<MTLBuffer> alloc_private(size_t bytes) {
        return kept([ctx.device newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModePrivate]);
    }
    void ensure_buf(__strong id<MTLBuffer>& buf, size_t& cap, size_t need) {
        if (cap >= need && buf != nil) return;
        size_t sz = std::max<size_t>(need, 256);
        buf = alloc(sz);
        cap = buf ? sz : 0;
    }

    struct Want { __strong id<MTLBuffer>* buf; size_t bytes; bool host = false; };
    // Makes every buffer at least as large as wanted before a pass begins. false: the GPU has no room for all of them, and those
    // that are there stay as they are.
    bool reserve(const std::vector<Want>& wants) {
        size_t growth = 0, largest = 0;
        for (const Want& w : wants) {
            if ([*w.buf length] >= w.bytes) continue;
            growth += w.bytes - [*w.buf length];
            largest = std::max(largest, w.bytes);
        }
        if (!growth) return true;
        // Past the working set Metal pages, or fails in the middle of a command buffer.
        const size_t used = [ctx.device currentAllocatedSize], room = [ctx.device recommendedMaxWorkingSetSize];
        if (largest > [ctx.device maxBufferLength] || used + growth > room) return false;
        for (const Want& w : wants) {
            if ([*w.buf length] >= w.bytes) continue;
            *w.buf = nil;
            *w.buf = [ctx.device newBufferWithLength:std::max<size_t>(w.bytes, 256)
                                             options:w.host ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
            if (!*w.buf) return false;
        }
        return true;
    }

    void begin_pass() {
        cb = [ctx.queue commandBuffer];
        enc = nil;
    }

    id<MTLComputeCommandEncoder> cenc() {
        if (!enc) enc = [cb computeCommandEncoder];
        return enc;
    }

    void end_cenc() {
        if (enc) { [enc endEncoding]; enc = nil; }
    }

    // Forget a pass that has not been committed.
    void drop_pass() {
        end_cenc();
        cb = nil;
    }

    // A pass in which a buffer was refused never reaches the GPU.
    bool finish_pass(std::string& err) {
        end_cenc();
        if (refused) cb = nil;
        if (!has_room(err)) return false;
        [cb commit];
        tfmetal::wait_until_done(cb);
        bool bad = tfmetal::cb_failed(cb, err);
        cb = nil;
        return !bad;
    }

    // A search, one command buffer for each step. The next step is queued before the last one is read, so the GPU never waits for
    // the host and at most one step runs too many. encode(step) fills the pass, ended() looks at the flags the steps leave in
    // shared memory. A step only ever sets them, so it does no harm that the next one may be at work already.
    // Returns the number of steps that have run, or -1.
    template <class Encode, class Ended>
    int run_steps(int n, Encode encode, Ended ended, std::string& err) {
        id<MTLCommandBuffer> before = nil;
        for (int step = 0; step < n; ++step) {
            begin_pass();
            encode(step);
            end_cenc();
            id<MTLCommandBuffer> mine = cb;
            cb = nil;
            if (refused) {
                if (before) tfmetal::wait_until_done(before);
                has_room(err);
                return -1;
            }
            [mine commit];
            if (before) {
                tfmetal::wait_until_done(before);
                const bool bad = tfmetal::cb_failed(before, err);
                if (bad || ended()) {
                    tfmetal::wait_until_done(mine);
                    return bad || tfmetal::cb_failed(mine, err) ? -1 : step + 1;
                }
            }
            before = mine;
        }
        tfmetal::wait_until_done(before);
        return tfmetal::cb_failed(before, err) ? -1 : n;
    }

    // C[M, N] = A[M, K] @ W[N, K]^T + beta * C
    void gemm_nt(id<MTLBuffer> A, NSUInteger a_off, id<MTLBuffer> W, NSUInteger w_off, id<MTLBuffer> C, NSUInteger c_off,
                 int M, int N, int K, bool out_f32, float beta = 0.0f) {
        gemm(A, a_off, W, w_off, C, c_off, M, N, K, out_f32, beta, true);
    }
    // C[M, N] = A[M, K] @ W[K, N]
    void gemm_nn(id<MTLBuffer> A, NSUInteger a_off, id<MTLBuffer> W, NSUInteger w_off, id<MTLBuffer> C, NSUInteger c_off,
                 int M, int N, int K, bool out_f32) {
        gemm(A, a_off, W, w_off, C, c_off, M, N, K, out_f32, 0.0f, false);
    }

    void gemm(id<MTLBuffer> A, NSUInteger a_off,
              id<MTLBuffer> W, NSUInteger w_off,
              id<MTLBuffer> C, NSUInteger c_off,
              int M, int N, int K, bool out_f32, float beta, bool w_trans)
    {
        end_cenc();
        int bi = (beta != 0.0f) ? 1 : 0;
        MmKey key { M, N, K, bi, w_trans ? 1 : 0 };
        auto it = mm_cache.find(key);
        MPSMatrixMultiplication* mm = nil;
        if (it != mm_cache.end()) {
            mm = it->second;
        } else {
            mm = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
                                                   transposeLeft:NO
                                                  transposeRight:(w_trans ? YES : NO)
                                                      resultRows:(NSUInteger)M
                                                   resultColumns:(NSUInteger)N
                                                 interiorColumns:(NSUInteger)K
                                                           alpha:1.0
                                                            beta:(double)beta];
            mm_cache[key] = mm;
        }
        MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)M
                                                                        columns:(NSUInteger)K
                                                                       rowBytes:(NSUInteger)K * 2
                                                                       dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* dW = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)(w_trans ? N : K)
                                                                        columns:(NSUInteger)(w_trans ? K : N)
                                                                       rowBytes:(NSUInteger)(w_trans ? K : N) * 2
                                                                       dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)M
                                                                        columns:(NSUInteger)N
                                                                       rowBytes:(NSUInteger)N * (out_f32 ? 4 : 2)
                                                                       dataType:(out_f32 ? MPSDataTypeFloat32 : MPSDataTypeFloat16)];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:A offset:a_off descriptor:dA];
        MPSMatrix* mW = [[MPSMatrix alloc] initWithBuffer:W offset:w_off descriptor:dW];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:C offset:c_off descriptor:dC];
        [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mW resultMatrix:mC];
    }

    // Standard dispatch helpers
    void disp_threads_1d(id<MTLComputePipelineState> p, int n, int tg = 256) {
        use_by4(p, n);
        [cenc() setComputePipelineState:p];
        [cenc() dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1)
          threadsPerThreadgroup:MTLSizeMake((NSUInteger)std::min(n, tg), 1, 1)];
    }
    void disp_threads_2d(id<MTLComputePipelineState> p, int nx, int ny, int tx = 32, int ty = 8) {
        use_by4(p, nx);
        [cenc() setComputePipelineState:p];
        [cenc() dispatchThreads:MTLSizeMake((NSUInteger)nx, (NSUInteger)ny, 1)
          threadsPerThreadgroup:MTLSizeMake((NSUInteger)std::min(nx, tx), (NSUInteger)std::min(ny, ty), 1)];
    }
    // The weights of a depthwise convolution of C channels with taps weights each. The file has them as [C][taps]; the kernels want
    // the weights of neighbouring channels side by side, so the first call makes a [taps][C] copy.
    id<MTLBuffer> dw_taps(NSUInteger w_off, int C, int taps) {
        id<MTLBuffer> __strong& w = dw_weights[w_off];
        if (!w) {
            w = alloc((size_t)C * taps * 4);
            if (!w) return nil; // and the pass will not run
            const float* from = reinterpret_cast<const float*>((const char*)[weights.buf contents] + w_off);
            float* to = (float*)[w contents];
            for (int c = 0; c < C; ++c)
                for (int t = 0; t < taps; ++t) to[(size_t)t * C + c] = from[(size_t)c * taps + t];
        }
        return w;
    }
    // The other buffers are bound.
    void disp_dwconv(id<MTLComputePipelineState> p, NSUInteger w_off, int C, int taps, int M) {
        [cenc() setBuffer:dw_taps(w_off, C, taps) offset:0 atIndex:1];
        disp_threads_2d(p, C, M);
    }
    void init_groupnorm() { p_gn[0] = pso("cnn_groupnorm_act_f32"); p_gn[1] = pso("cnn_groupnorm4_act_f32"); }
    void disp_groupnorm(int B, int C, int G) { disp_groups(p_gn[C % (4 * G) == 0 ? 1 : 0], B, G, 1, 256); }

    // Windows of a 2D convolution as rows of K = Kh * Kw * C_in values (tf_metal_cnn_core.metal). The buffers are bound.
    void init_im2col() {
        const char* names[] = {"cnn_im2col_f32_to_f16", "cnn_im2col4_f32_to_f16", "cnn_im2col16_f32_to_f16"};
        for (int i = 0; i < 3; ++i) p_im2col[i] = pso(names[i]);
    }
    void disp_im2col(int K, int M, int C_in) {
        const int wide = C_in % 16 == 0 ? 16 : C_in % 4 == 0 ? 4 : 1;
        disp_threads_2d(p_im2col[wide == 16 ? 2 : wide == 4 ? 1 : 0], K / wide, M);
    }

    // Whether tiled_attn has a kernel for heads of Dh channels and the options of ap.
    bool takes_attn(int Dh, const TiledAttnParams& ap) { return tfmetal::TiledAttention::takes(ctx, Dh, ap.S_q) && attn.pipeline(ctx, Dh, ap); }
    // Attention of many queries at once. false: no such kernel here, and the engine's own must run.
    bool tiled_attn(int Dh, const TiledAttnParams& ap, Slice q, Slice k, Slice v, Slice out, Slice rel = {}, Slice gate = {}, Slice bias = {}, Slice mask = {}) {
        if (!takes_attn(Dh, ap)) return false;
        auto at = [](const Slice& x) { return tfmetal::Bound{x.buf, x.off}; };
        tfmetal::TiledAttention::encode(cenc(), attn.pipeline(ctx, Dh, ap), Dh, ap, at(q), at(k), at(v), at(out), dummy, at(rel), at(gate), at(bias), at(mask));
        return true;
    }

    void init_step_attn() { step.attn = pso("step_attn_hd64_f16"); step.merge = pso("step_attn_merge_f16"); }
    // Attention of a few queries over caches laid out as [b][head / kv_share][position], for heads of 64 channels.
    // false: no such kernel here, and the engine's own must run.
    bool step_attn(int Dh, const StepAttnParams& sp, Slice q, Slice k, Slice v, Slice out, Slice rel = {}, Slice mask = {}, Slice done = {}) {
        auto at = [](const Slice& x) { return tfmetal::Bound{x.buf, x.off}; };
        return Dh == 64 && step.encode(cenc(), sp, dummy, at(q), at(k), at(v), at(out), at(rel), at(mask), at(done));
    }

    void disp_groups(id<MTLComputePipelineState> p, int gx, int gy, int gz, int tx, int ty = 1, int tz = 1) {
        [cenc() setComputePipelineState:p];
        [cenc() dispatchThreadgroups:MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, (NSUInteger)gz)
               threadsPerThreadgroup:MTLSizeMake((NSUInteger)tx, (NSUInteger)ty, (NSUInteger)tz)];
    }

    ~MetalBase() {
        mm_cache.clear();
        attn.made.clear();
        by4.clear();
        dw_weights.clear();
        dummy = nil;
        tfmetal::save_archive(ctx);
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }
};

} // namespace tfp90
