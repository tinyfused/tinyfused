// SPDX-License-Identifier: MIT
#import "tf_metal_core.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "engines/tf_qwen3_asr_host.h"

#include <cstring>
#include <memory>
#include <map>
#include <optional>
#include <tuple>
#include <unordered_map>

namespace {
using namespace qwen3_asr;

class MetalBackend {
public:
    struct Buffer { id<MTLBuffer> buf = nil; };
    struct View { id<MTLBuffer> buf; size_t off; };
    struct Planes { int format, escapes; View w0, w1, ep, ec, ev; };
    static constexpr int query_tile = 16;
    static constexpr bool packs_dense = false;

    tfmetal::Context ctx;
    tfmetal::MappedWeights weights;

    ~MetalBackend() {
        abort();
        m4.destroy();
        tfmetal::destroy_bf12_pool(bf12);
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }

    Config open(const char* shader, const char* path) {
        const std::string source_path = tfmetal::resolve_shader_path(shader, "tf_qwen3_asr.metal", "qwen3_asr");
        std::string source, error;
        bool read = tfmetal::read_text_file(source_path, source, error);
        require(read, error);
        bool ready = tfmetal::init_context(ctx, source);
        require(ready, ctx.last_error);
        bool mapped = tfmetal::mmap_weights(ctx, path, weights);
        require(mapped, ctx.last_error);
        NSString* manifest = [NSString stringWithUTF8String:(std::string(path) + ".json").c_str()];
        NSData* data = [NSData dataWithContentsOfFile:manifest];
        require(data != nil, "Cannot read Qwen3-ASR manifest");
        NSError* json_error = nil;
        id raw = [NSJSONSerialization JSONObjectWithData:data options:0 error:&json_error];
        require([raw isKindOfClass:[NSDictionary class]], "Invalid Qwen3-ASR manifest");
        NSDictionary* root = raw;
        require([root[@"format"] isEqual:@"tfw_qwen3_asr"], "Unexpected Qwen3-ASR manifest format");
        NSDictionary* config = root[@"config"];
        NSDictionary* table = root[@"offsets"];
        require([config isKindOfClass:[NSDictionary class]] && [table isKindOfClass:[NSDictionary class]],
                "Invalid Qwen3-ASR manifest tables");
        for (NSString* key in table) {
            NSNumber* value = table[key];
            require([value isKindOfClass:[NSNumber class]], "Invalid Qwen3-ASR tensor offset");
            offsets.emplace([key UTF8String], [value unsignedLongLongValue]);
        }
        auto get = [&](const char* name) {
            id value = config[[NSString stringWithUTF8String:name]];
            require([value isKindOfClass:[NSNumber class]], "Invalid Qwen3-ASR manifest integer");
            double number = [value doubleValue];
            require(number >= 0 && number <= 262144 && number == std::floor(number),
                    "Qwen3-ASR manifest integer is outside its range");
            return int(number);
        };
        id eps = config[@"rms_eps"];
        require([eps isKindOfClass:[NSNumber class]], "Invalid RMSNorm epsilon");
        Config result = config_from(get, [eps floatValue]);
        for (size_t i = 0; i < kernels.size(); ++i) {
            kernels[i] = pipeline(kernel_names[i]);
        }
        for (int format = 0; format < 4; ++format) {
            for (int epi = 0; epi < 3; ++epi) gemv_kernels[format][epi] = gemv_pipeline(format, epi);
        }
        m4.init(ctx);
        return result;
    }

    size_t offset(const std::string& name, size_t bytes) {
        std::string missing;
        size_t off = tfmetal::tfw_require(offsets, name, missing);
        require(missing.empty(), "Missing tensor " + name);
        require(off % 256 == 0 && tfmetal::tfw_range_ok(weights, off, bytes),
                "Invalid tensor range for " + name);
        return off;
    }

    void reserve(Buffer& b, size_t bytes) {
        if ([b.buf length] >= bytes) return;
        b.buf = [ctx.device newBufferWithLength:std::max(size_t(256), bytes)
                                   options:MTLResourceStorageModeShared];
        require(b.buf != nil, "Metal workspace allocation failed");
    }
    View view(const Buffer& b, size_t off) { return {b.buf, off}; }
    View weight(size_t off) { return {weights.buf, off}; }

    void begin(bool interactive) { paced = interactive; }
    void pace() {
        if (paced) flush_gemm();
        if (!paced || !cb) return;
        commit();
        tfmetal::wait_until_done(sent.back());
        std::string error;
        bool failed = tfmetal::cb_failed(sent.back(), error);
        require(!failed, error);
        sent.clear();
    }
    void finish() {
        flush_gemm();
        if (cb) commit();
        if (!sent.empty()) {
            id<MTLCommandBuffer> last = sent.back();
            sent.pop_back();
            tfmetal::wait_until_done(last);
            std::string error;
            bool failed = tfmetal::cb_chain_failed(last, sent, error);
            require(!failed, error);
        }
        for (const auto& read : reads) {
            std::memcpy(read.dst, static_cast<const char*>(read.src.buf.contents) + read.src.off, read.bytes);
        }
        reads.clear();
    }
    void abort() noexcept {
        pending_gemm.reset();
        swiglu_output = {nil, 0};
        if (enc) [enc endEncoding];
        enc = nil;
        cb = nil;
        for (auto buffer : sent) tfmetal::wait_until_done(buffer);
        sent.clear();
        reads.clear();
    }
    void flush_cache() {}
    void upload(View dst, const void* src, size_t bytes) {
        std::memcpy(static_cast<char*>(dst.buf.contents) + dst.off, src, bytes);
    }
    void download(void* dst, View src, size_t bytes) { reads.push_back({dst, src, bytes}); }

    template <typename... Args>
    void run(Kernel kernel, DispatchSize groups, DispatchSize block, Args... args) {
        if (pending_gemm && fuse_epilogue(kernel, args...)) return;
        flush_gemm();
        dispatch(kernels[static_cast<size_t>(kernel)], groups, block, args...);
    }
    template <typename... Args>
    void run_gemv(int format, int epi, DispatchSize groups, DispatchSize block, Args... args) {
        flush_gemm();
        dispatch(gemv_kernels[format][epi], groups, block, args...);
    }
    template <typename F>
    void replay(bool, int, int count, F&& next) {
        for (int i = 0; i < count; ++i) { next(); pace(); }
    }

    void gemm(View a, View weight_matrix, View out, int m, int n, int k, bool fp32, bool add, float alpha) {
        flush_gemm();
        if (same_view(a, swiglu_output)) alpha = 1.0f;
        swiglu_output = {nil, 0};
        Gemm op{a, weight_matrix, out, m, n, k, fp32, add, alpha};
        if (m4.ready) {
            // The common host emits the projection before its bias or activation.
            // Look ahead one dispatch so the Metal backend can fuse that epilogue.
            pending_gemm = op;
        } else {
            encode_mps(op);
        }
    }

    void build_bf12(const std::vector<Matrix*>& mats) {
        std::vector<tfmetal::Bf12Spec> specs;
        for (Matrix* m : mats) specs.push_back({m->f16, m->rows, m->cols});
        if (!tfmetal::pack_bf12_pool(ctx, kernels[static_cast<size_t>(Kernel::pack_bf12)],
                                     weights.buf, specs, tfmetal::Bf12Policy::Rounded, bf12)) return;
        for (size_t i = 0; i < mats.size(); ++i) {
            if (i < bf12.mats.size() && bf12.mats[i].valid) mats[i]->bf12 = int(i);
        }
    }

    Planes planes(const Matrix& m, int format) {
        View empty = weight(0);
        if (format == 2 && m.bf12 >= 0) {
            const auto& b = bf12.mats[m.bf12];
            return {2, b.n_esc, {bf12.b_hi8, b.hi8_off}, {bf12.b_lo4, b.lo4_off},
                    {bf12.b_esc_ptr, b.esc_ptr_off}, {bf12.b_esc_col, b.esc_col_off},
                    {bf12.b_esc_val, b.esc_val_off}};
        }
        if (format == 1) return {1, 0, weight(m.q8), weight(m.s8), empty, empty, empty};
        if (format == 3) return {3, 0, weight(m.q4), weight(m.s4), empty, empty, empty};
        return {0, 0, weight(m.f16), empty, empty, empty, empty};
    }

private:
    struct Gemm {
        View x, w, out;
        int m, n, k;
        bool fp32, add;
        float alpha;
    };
    tfmetal::M4Gemm m4;
    std::optional<Gemm> pending_gemm;
    View swiglu_output{nil, 0};
    struct Read { void* dst; View src; size_t bytes; };
    std::vector<Read> reads;
    std::vector<id<MTLCommandBuffer>> sent;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    bool paced = false;
    std::map<std::tuple<int, int, int, bool, float>, MPSMatrixMultiplication*> gemms;
    std::unordered_map<std::string, size_t> offsets;
    std::array<id<MTLComputePipelineState>, static_cast<size_t>(Kernel::count)> kernels{};
    id<MTLComputePipelineState> gemv_kernels[4][3]{};
    tfmetal::Bf12Pool bf12;

    static bool same_view(View a, View b) {
        return a.buf == b.buf && a.off == b.off;
    }

    bool encode_m4(const Gemm& g, tfmetal::M4Epi epi, View bias, View out, int n) {
        return m4.encode(compute_encoder(), g.x.buf, g.x.off, g.w.buf, g.w.off,
                         bias.buf, bias.off, bias.buf != nil, out.buf, out.off,
                         g.m, n, g.k, epi, g.alpha);
    }

    bool encode_fused(tfmetal::M4Epi epi, View bias, View out, int n) {
        if (!encode_m4(*pending_gemm, epi, bias, out, n)) return false;
        pending_gemm.reset();
        return true;
    }

    template <typename... Args>
    bool fuse_epilogue(Kernel, const Args&...) { return false; }

    bool fuse_epilogue(Kernel kernel, View out, View bias, const AsrBias& p) {
        const auto& g = *pending_gemm;
        return kernel == Kernel::bias_float && g.fp32 && g.m == p.rows && g.n == p.dim &&
            same_view(g.out, out) && (!g.add || g.alpha == 1.0f) &&
            encode_fused(g.add ? tfmetal::M4_EPI_RESIDUAL : tfmetal::M4_EPI_FLOAT, bias, out, p.dim);
    }

    bool fuse_epilogue(Kernel kernel, View in, View bias, View out, const AsrBias& p) {
        const auto& g = *pending_gemm;
        return kernel == Kernel::bias_half && p.gelu && g.fp32 && !g.add &&
            g.m == p.rows && g.n == p.dim && same_view(g.out, in) &&
            encode_fused(tfmetal::M4_EPI_GELU_EXACT, bias, out, p.dim);
    }

    bool fuse_epilogue(Kernel kernel, View in, View out, const AsrActParams& p) {
        const auto& g = *pending_gemm;
        if (kernel != Kernel::swiglu_f16 || g.fp32 || g.add || g.m != p.M ||
            g.n != 2 * p.F || p.out_scale != swiglu_scale || !same_view(g.out, in)) return false;
        // The shared dispatcher's narrow paired tiles are unreliable in these row ranges.
        if (p.F <= 512 && ((g.m > 8 && g.m <= 50) || (g.m > 190 && g.m <= 2000))) return false;
        if (!encode_fused(tfmetal::M4_EPI_SWIGLU, {nil, 0}, out, p.F)) return false;
        // The fused epilogue stores unscaled activations, so the down projection
        // uses unit scale instead of undoing the common host's FP16 scaling.
        swiglu_output = out;
        return true;
    }

    void flush_gemm() {
        if (!pending_gemm) return;
        Gemm g = *pending_gemm;
        pending_gemm.reset();
        tfmetal::M4Epi epi = g.add ? tfmetal::M4_EPI_RESIDUAL
                                  : (g.fp32 ? tfmetal::M4_EPI_FLOAT : tfmetal::M4_EPI_STORE);
        if (!encode_m4(g, epi, {nil, 0}, g.out, g.n)) encode_mps(g);
    }

    void encode_mps(const Gemm& gemm) {
        const auto& [a, weight_matrix, out, m, n, k, fp32, add, alpha] = gemm;
        const auto key = std::make_tuple(m, n, k, add, alpha);
        auto& op = gemms[key];
        if (!op) {
            op = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
                 transposeLeft:NO transposeRight:YES resultRows:m resultColumns:n interiorColumns:k
                 alpha:alpha beta:(add ? 1 : 0)];
        }
        end_encoder();
        auto ma = matrix(a, m, k, MPSDataTypeFloat16);
        auto mw = matrix(weight_matrix, n, k, MPSDataTypeFloat16);
        auto mc = matrix(out, m, n, fp32 ? MPSDataTypeFloat32 : MPSDataTypeFloat16);
        [op encodeToCommandBuffer:command_buffer() leftMatrix:ma rightMatrix:mw resultMatrix:mc];
    }

    id<MTLCommandBuffer> command_buffer() {
        if (!cb) cb = [ctx.queue commandBuffer];
        require(cb != nil, "Metal command buffer allocation failed");
        return cb;
    }
    void end_encoder() {
        if (enc) [enc endEncoding];
        enc = nil;
    }
    void commit() {
        end_encoder();
        sent.push_back(cb);
        [cb commit];
        cb = nil;
    }
    id<MTLComputePipelineState> pipeline(const char* name) {
        auto p = tfmetal::make_pipeline(ctx, [NSString stringWithUTF8String:name]);
        require(p != nil, ctx.last_error);
        return p;
    }
    id<MTLComputePipelineState> gemv_pipeline(int fmt, int epi) {
        MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
        bool normed = epi != 1;
        [values setConstantValue:&fmt type:MTLDataTypeInt atIndex:40];
        [values setConstantValue:&epi type:MTLDataTypeInt atIndex:41];
        [values setConstantValue:&normed type:MTLDataTypeBool atIndex:42];
        NSError* error = nil;
        id<MTLFunction> f = [ctx.lib newFunctionWithName:@"asr_dec_gemv" constantValues:values error:&error];
        require(f != nil, error ? [[error localizedDescription] UTF8String] : "Cannot specialize GEMV");
        auto p = [ctx.device newComputePipelineStateWithFunction:f error:&error];
        require(p != nil, error ? [[error localizedDescription] UTF8String] : "Cannot build GEMV pipeline");
        return p;
    }
    static MPSMatrix* matrix(View b, int rows, int cols, MPSDataType type) {
        size_t item_size = type == MPSDataTypeFloat32 ? 4 : 2;
        auto desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols
                                                rowBytes:size_t(cols) * item_size dataType:type];
        return [[MPSMatrix alloc] initWithBuffer:b.buf offset:b.off descriptor:desc];
    }
    void set_arg(int index, View arg) { [enc setBuffer:arg.buf offset:arg.off atIndex:index]; }
    template <typename T>
    void set_arg(int index, const T& arg) { [enc setBytes:&arg length:sizeof(T) atIndex:index]; }
    id<MTLComputeCommandEncoder> compute_encoder() {
        if (!enc) enc = [command_buffer() computeCommandEncoder];
        require(enc != nil, "Metal compute encoder allocation failed");
        return enc;
    }
    template <typename... Args>
    void dispatch(id<MTLComputePipelineState> p, DispatchSize groups, DispatchSize block, Args... args) {
        compute_encoder();
        [enc setComputePipelineState:p];
        int i = 0;
        (set_arg(i++, args), ...);
        [enc dispatchThreadgroups:MTLSizeMake(groups.x, groups.y, groups.z)
            threadsPerThreadgroup:MTLSizeMake(block.x, block.y, block.z)];
    }
};

using NativeBackend = MetalBackend;
}  // namespace

#include "engines/tf_qwen3_asr_api.h"
