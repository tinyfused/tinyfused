// SPDX-License-Identifier: MIT
#include "tf_cuda_core.h"
#include "engines/tf_super_res_manifest.h"

#include <cuda_fp16.h>
#include "tf_super_res_rrdb.h"
#include "tf_super_res_winograd_lt.h"
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sys/stat.h>

namespace {

using namespace super_res;
using Json = tfcuda::JsonVal;
thread_local std::string last_error;

size_t as_size(const Json& value, const std::string& field) {
    require(value.type == Json::J_NUM && value.is_int_literal && value.has_u64 &&
            value.uval <= std::numeric_limits<size_t>::max(),
            "Expected a nonnegative integer for " + field);
    return size_t(value.uval);
}

float as_float(const Json& value, const std::string& field) {
    require(value.type == Json::J_NUM, "Expected a number for " + field);
    return float(value.as_double());
}

class Manifest {
public:
    explicit Manifest(const char* path) {
        std::string error;
        if (!tfcuda::parse_json_file(std::string(path) + ".json", json, error))
            throw std::runtime_error(error);
        const auto& tensors = json.at("tensors");
        require(tensors.type == Json::J_OBJ, "Invalid super_res tensor table");
        if (has("offsets")) {
            const auto& offsets = json.at("offsets");
            require(offsets.type == Json::J_OBJ && offsets.oval.size() == tensors.oval.size(),
                    "Invalid super_res offsets");
        }
    }

    bool has(const char* key) const { return json.has(key); }
    size_t bytes(const char* key) const { return as_size(json.at(key), key); }
    int integer(const char* key) const {
        const auto n = bytes(key);
        require(n <= size_t(INT32_MAX), std::string("Invalid super_res ") + key);
        return int(n);
    }
    int opt_int(const char* key, int fallback) const { return has(key) ? integer(key) : fallback; }
    float number(const char* key) const { return as_float(json.at(key), key); }
    std::string str(const char* key) const {
        const auto& value = json.at(key);
        require(value.type == Json::J_STR, std::string("Missing or invalid ") + key);
        return value.sval;
    }
    std::array<float, 3> rgb_mean() const {
        const auto& v = json.at("rgb_mean");
        require(v.type == Json::J_ARR && v.aval.size() == 3, "Invalid super_res RGB mean");
        return {as_float(v.aval[0], "rgb_mean"), as_float(v.aval[1], "rgb_mean"),
                as_float(v.aval[2], "rgb_mean")};
    }
    size_t tensor_count() const { return json.at("tensors").oval.size(); }

    size_t tensor(const std::string& name, int rows, int cols, size_t nbytes) const {
        const auto& entry = json.at("tensors").at(name);
        require(entry.type == Json::J_OBJ, "Missing or malformed tensor " + name);
        const auto& shape = entry.at("shape");
        require(entry.get_str("dtype") == (cols ? "float16" : "float32") &&
                as_size(entry.at("nbytes"), name) == nbytes && shape.type == Json::J_ARR &&
                shape.aval.size() == (cols ? 2u : 1u) && as_size(shape.aval[0], name) == size_t(rows) &&
                (!cols || as_size(shape.aval[1], name) == size_t(cols)), "Invalid tensor metadata for " + name);
        const size_t offset = as_size(entry.at("offset"), name);
        if (has("offsets"))
            require(as_size(json.at("offsets").at(name), name) == offset, "Inconsistent offset for " + name);
        return offset;
    }

private:
    Json json;
};

enum Kernel {
    Prepare, Pack, Pointwise, Columns, Epilogue, Direct16, Direct32, WinogradInput,
    WinogradOutput, WinogradOutputPair, WinogradOutputHalf, WinogradFused48,
    SpanProjection, Winograd4Input, Winograd4Float, Winograd4Half, Winograd2Quantize,
    Winograd4Quantize, WinogradInt8,
    RrdbWeights, RrdbFirst, RrdbInputState, RrdbInputGrowth, RrdbGrowth, RrdbDense, RrdbOuter,
    TailInput, TailOutput, TailBody, TailLast, KernelCount
};
constexpr const char* names[] = {
    "sr_prepare", "sr_pack", "sr_point", "sr_columns", "sr_epilogue", "sr_direct16", "sr_direct32",
    "sr_winograd_input", "sr_winograd_output", "sr_winograd_output_pair", "sr_winograd_output_half",
    "sr_winograd_fused48", "sr_span_projection", "sr_winograd4_input", "sr_winograd4_output_float",
    "sr_winograd4_output_half", "sr_winograd2_quantize", "sr_winograd4_quantize", "sr_winograd_output_int8",
    "sr_rrdb_weights", "sr_rrdb_first", "sr_rrdb_input_state", "sr_rrdb_input_growth", "sr_rrdb_growth", "sr_rrdb_dense",
    "sr_rrdb_outer", "sr_tail_input", "sr_tail_output", "sr_tail_body", "sr_tail_rgb"
};
static_assert(sizeof(names) / sizeof(*names) == KernelCount);

class CudaEngine {
public:
    tfcuda::Context ctx;
    std::unique_ptr<Plan> plan;

    ~CudaEngine() {
        if (!ctx.cu_ctx) return;
        cudaSetDevice(ctx.device_id);
        tfcuda::graph_clear(ctx);
        winograd_plans.clear();
        if (winograd_weights) cudaFree(winograd_weights);
        for (auto* ptr : buffers) if (ptr) cudaFree(ptr);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        struct stat st{};
        require(stat(path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0,
                "Invalid super_res weight file");
        const size_t size = size_t(st.st_size);
        plan = std::make_unique<Plan>(bind_manifest(Manifest(path), size, [&](size_t off, size_t n) {
            return off <= size && n <= size - off;
        }));

        // The tuner is on by default. Without it Real-ESRGAN x4plus took 6% longer for 256 x 256 pixels
        // and 5% longer for 480 x 640 on an A10G.
        ctx.autotune_default = true;
        if (!tfcuda::init_context(ctx, device)) throw std::runtime_error(ctx.last_error);
        auto source = shader && *shader ? shader : tfcuda::resolve_shader_path("tf_super_res.cu", "super_res");
        auto cuda = tfcuda::read_text_file_str(source);
        require(!cuda.empty(), "Unable to read tf_super_res.cu");
        auto module = tfcuda::compile_or_load_module(ctx, "super_res", cuda);
        if (!module) throw std::runtime_error(ctx.last_error);
        for (int i = 0; i < KernelCount; ++i) {
            kernels[i] = tfcuda::get_kernel(ctx, module, names[i]);
            if (!kernels[i]) throw std::runtime_error(ctx.last_error);
        }
        if (!tfcuda::load_tfw_raw(ctx, path, weights)) throw std::runtime_error(ctx.last_error);
        for (const auto& layer : plan->layers) {
            require(weights.range_ok(layer.weight, size_t(layer.n()) * layer.k() * 2) &&
                    weights.range_ok(layer.bias, size_t(layer.n()) * 4),
                    "super_res tensor range exceeds uploaded weights");
        }
        // INT8 products need the image-sized schedule. On other cards the
        // blocks are not measured, and their L2 caches are smaller.
        const auto& cfg = plan->cfg;
        int8 = (ctx.sm_arch == 86 || ctx.sm_arch == 89) && winograd_int8_enabled();
        rrdb_blocks = ctx.sm_arch == 89 && !int8 && !cfg.span && cfg.channels == 64 && cfg.growth == 32;
        winograd_enabled = ctx.sm_arch == 86 || int8;
        if (rrdb_blocks) {
            init_rrdb_weights();
        } else if (winograd_enabled) {
            f4 = winograd_f4_enabled(!(int8 && plan->cfg.span && plan->cfg.input_range > 1));
            const char* compute = std::getenv("TF_SUPER_RES_CUDA_COMPUTE");
            half_compute = compute ? std::strcmp(compute, "16") == 0 : plan->cfg.span;
            init_winograd_weights(path);
        }
        const char* disable = std::getenv("TF_SUPER_RES_CUDA_DISABLE_GRAPHS");
        use_graph = !disable || std::strcmp(disable, "1") != 0;

    }

    void run(const void* input, int h, int w, int dtype, bool interactive, void* output) {
        validate_image(input, h, w, dtype, output, plan->cfg.scale);
        const size_t input_bytes = size_t(h) * w * 3 * (dtype ? 4 : 1);
        const size_t output_bytes = input_bytes * plan->cfg.scale * plan->cfg.scale;
        reserve(Slot::Image, input_bytes);
        reserve(Slot::Result, output_bytes);
        try {
            check(cudaMemcpyAsync(buffer(Slot::Image), input, input_bytes, cudaMemcpyHostToDevice, ctx.stream),
                  "upload super_res input");
            ImageParams previous{};
            for_tiles(plan->cfg, w, h, dtype, interactive, [&](ImageParams p) {
                if (same_region(previous, p)) {
                    if (in_blocks(p)) rrdb_tail(rrdb_schedule(p), p);
                    else pack(p);
                } else if (in_blocks(p)) {
                    reserve_rrdb(p);
                    if (use_graph && !interactive) replay(p);
                    else execute(p);
                    previous = p;
                } else {
                    WinogradScratch scratch(plan->cfg);
                    scratch.enabled = winograd_enabled;
                    scratch.f4 = f4;
                    scratch.int8 = int8;
                    int u = p.unshuffle;
                    scratch.reserve(Slot::Input, size_t(p.tw) * p.th * pad8(3 * u * u) * 2);
                    plan->forward(scratch, p.tw, p.th);
                    for (size_t i = 0; i < slot(Slot::Image); ++i)
                        reserve(static_cast<Slot>(i), scratch.bytes[i]);

                    if (use_graph && !interactive) replay(p);
                    else execute(p);
                    previous = p;
                }
                if (interactive) check(cudaStreamSynchronize(ctx.stream), "complete super_res tile");
            }, plan->cfg.span ? 0 : rrdb_core(w, h));
            check(cudaMemcpyAsync(output, buffer(Slot::Result), output_bytes, cudaMemcpyDeviceToHost, ctx.stream),
                  "download super_res output");
            check(cudaStreamSynchronize(ctx.stream), "synchronize super_res inference");
            tfcuda::flush_autotune_cache(ctx);
        } catch (...) {
            cudaStreamSynchronize(ctx.stream);
            throw;
        }
    }

    void point(PointParams p, Slot a, Slot b, Slot c, Slot d, Slot out) {
        winograd_cache.clear();
        items(Pointwise, p.rows * (p.mode == Concat ? p.offset : p.stride / 2), p,
              {buffer(a), buffer(b), buffer(c), buffer(d), buffer(out)});
    }

    bool project_span(const Conv& layer, ConvParams p, Slot a, Slot b, Slot c, Slot d) {
        const int rows = p.iw * p.ih;
        if (ctx.sm_arch != 86 || p.oc != 48 || rows % 64) return false;
        void* args[] = {buffer(a), buffer(b), buffer(c), buffer(d),
                        weights.ptr_at(layer.weight), weights.ptr_at(layer.bias), buffer(Slot::Head)};
        void* launch[] = {&args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6]};
        if (!tfcuda::launch_kernel(ctx, kernels[SpanProjection], rows / 64, 1, 1, 128, 1, 1, 0, launch))
            throw std::runtime_error(ctx.last_error);
        return true;
    }

    void conv(const Conv& layer, Slot input, Slot output, ConvParams p, Slot skip) {
        if (winograd_enabled && use_winograd(p)) {
            bool completed = true;
            winograd_cache.encode(p, input, winograd_tile_size(p, f4), [&](const WinogradParams& batch) {
                if (completed) completed = winograd(layer, input, output, skip == Slot::Count ? input : skip, batch);
            });
            if (completed) return;
            // The spatial convolution rewrites the entire destination, including
            // any tiles already produced. Dense appends preserve the input channels.
        }
        winograd_cache.clear();
        const int rows = p.iw * p.ih * p.up * p.up;
        for (p.start = 0; p.start < rows; p.start += p.rows) {
            p.rows = std::min(gemm_rows, rows - p.start);
            // The sm_86 measurements favor direct convolution for the aligned
            // SPAN channels and the five RRDB dense input widths.
            const bool span48 = p.ic == 48 && p.n == 48;
            if (ctx.sm_arch == 86 && p.ker == 3 && p.rows >= 64 &&
                (span48 || (p.ic % 32 == 0 && p.ic <= 192))) {
                void* args[] = {buffer(input), weights.ptr_at(layer.weight), weights.ptr_at(layer.bias),
                                buffer(output), buffer(skip == Slot::Count ? input : skip)};
                void* launch[] = {&args[0], &args[1], &args[2], &args[3], &args[4], &p};
                const int cols = (p.n + 31) / 32;
                if (!tfcuda::launch_kernel(ctx, kernels[span48 ? Direct16 : Direct32],
                                           cols, (p.rows + 63) / 64,
                                           1, 128, 1, 1, 0, launch))
                    throw std::runtime_error(ctx.last_error);
                continue;
            }
            auto* matrix = p.ker == 1 ? buffer(input) + size_t(p.start) * p.k * 2 : buffer(Slot::Columns);
            if (p.ker == 3) items(Columns, p.rows * (p.k / 8), p, {buffer(input), matrix});
            auto* accum = buffer(Slot::Accum);
            auto* bias = weights.ptr_at(layer.bias);
            // Keep the FP32 bias in the Lt epilogue for the tuned SPAN head.
            int fused_bias = ctx.sm_arch == 86 && p.ker == 1 && p.n >= 32 ? 1 : 0;
            if (!tfcuda::lt_gemm_nt(ctx, p.rows, p.n, p.k, CUDA_R_16F, matrix,
                                   CUDA_R_16F, weights.at(layer.weight), CUDA_R_32F, accum, 1, 0,
                                   fused_bias ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT,
                                   fused_bias ? bias : nullptr))
                throw std::runtime_error(ctx.last_error);
            const int stride = p.oo != 0 || p.os != p.n ? p.oc : p.n;
            const int threads = 128;
            const int work = p.rows * ((stride | p.oo) % 2 == 0 ? stride / 2 : stride);
            void* args[] = {accum, bias, buffer(output), buffer(skip == Slot::Count ? input : skip)};
            void* launch[] = {&args[0], &args[1], &args[2], &args[3], &p, &fused_bias};
            if (!tfcuda::launch_kernel(ctx, kernels[Epilogue], (unsigned(work) + threads - 1) / threads,
                                       1, 1, threads, 1, 1, 0, launch))
                throw std::runtime_error(ctx.last_error);
        }
    }

private:
    tfcuda::DeviceWeights weights;
    uint8_t* winograd_weights = nullptr;
    std::vector<size_t> rrdb_offsets;
    bool rrdb_blocks = false;
    WinogradCache winograd_cache;
    std::map<std::pair<std::array<int, 7>, WinogradAlignment>, std::unique_ptr<WinogradMatmul>> winograd_plans;
    std::array<CUfunction, KernelCount> kernels{};
    std::array<uint8_t*, slot(Slot::Count)> buffers{};
    std::array<size_t, slot(Slot::Count)> capacities{};
    bool use_graph = true;
    bool winograd_enabled = false;
    bool f4 = false, half_compute = false, int8 = false;

    static constexpr int64_t graph_pixels = 1 << 20;
    using Geometry = std::array<int, 7>;
    std::map<Geometry, uint64_t> tile_graphs;
    std::set<Geometry> seen;

    void init_winograd_weights(const char* path) {
        const size_t bytes = layout_winograd_weights(*plan, f4, int8);
        if (bytes == 0) return;
        std::ifstream file(path, std::ios::binary);
        std::vector<__half> source;
        std::vector<uint8_t> transformed(bytes);
        for (const auto& layer : plan->layers) {
            if (layer.winograd_weight[0] >= bytes) continue;
            source.resize(size_t(layer.n()) * layer.k());
            file.seekg(layer.weight);
            file.read(reinterpret_cast<char*>(source.data()), source.size() * sizeof(__half));
            require(bool(file), "Unable to read super_res convolution weights");
            for (int tile = 2; tile <= (f4 ? 4 : 2); tile += 2) {
                const bool large = tile == 4;
                const bool quantized = layer.winograd_quant_weight[large] < bytes;
                store_winograd_weights(layer, source.data(), tile,
                    transformed.data() + layer.winograd_weight[large],
                    quantized ? transformed.data() + layer.winograd_quant_weight[large] : nullptr,
                    quantized ? transformed.data() + layer.winograd_quant_scale[large] : nullptr);
            }
        }
        check(cudaMalloc(&winograd_weights, bytes), "allocate super_res Winograd weights");
        check(tfcuda::upload(ctx, winograd_weights, transformed.data(), bytes),
              "upload super_res Winograd weights");
    }

    // Input rows of consecutive transform points are `input_rows` apart.
    std::unique_ptr<WinogradMatmul>& matmul(const WinogradParams& p, const void* coeff, const void* transformed,
                                            void* accum, WinogradPrecision precision, int input_rows) {
        const auto alignment = winograd_alignment(p, coeff, transformed, accum, precision, input_rows);
        const auto key = std::make_pair(
            std::array<int, 7>{p.rows, p.conv.n, p.conv.ic, p.stride, p.tile, int(precision), input_rows}, alignment);
        auto it = winograd_plans.find(key);
        if (it == winograd_plans.end()) {
            auto gemm = std::make_unique<WinogradMatmul>();
            if (!gemm->init(ctx, p, coeff, transformed, accum, precision, alignment, input_rows)) gemm.reset();
            it = winograd_plans.emplace(key, std::move(gemm)).first;
        }
        return it->second;
    }

    void init_rrdb_weights() {
        size_t bytes = 0;
        rrdb_offsets.assign(plan->layers.size(), 0);
        auto trunk = [&](auto&& visit) {
            for (size_t i = 1; i + 1 < plan->layers.size(); ++i) visit(i, plan->layers[i]);
        };
        trunk([&](size_t i, const Conv& layer) {
            rrdb_offsets[i] = bytes;
            bytes += size_t(winograd_points(rrdb_tile(i))) * layer.n() * layer.in * 2;
        });
        check(cudaMalloc(&winograd_weights, bytes), "allocate super_res Winograd weights");
        trunk([&](size_t i, const Conv& layer) {
            items(RrdbWeights, layer.n() * layer.in, WeightParams{layer.n(), layer.in, layer.k(), rrdb_tile(i)},
                  {weights.ptr_at(layer.weight), winograd_weights + rrdb_offsets[i]});
        });
        check(cudaStreamSynchronize(ctx.stream), "transform super_res Winograd weights");
    }

    // The dense blocks use F(4,3). The rounding of later convolutions reaches
    // the image directly, so they use the more accurate F(2,3).
    int rrdb_tile(size_t layer) const { return layer <= size_t(plan->cfg.blocks) * 15 ? 4 : 2; }
    int upsamplings() const { return plan->cfg.scale * plan->cfg.unshuffle == 4 ? 2 : 1; }

    void rrdb_multiply(size_t layer, int rows, int k, int stride, int input_rows) {
        WinogradParams p{};
        p.conv.n = plan->layers[layer].n();
        p.conv.ic = k;
        p.rows = rows;
        p.stride = stride;
        p.tile = rrdb_tile(layer);
        const auto* coeff = winograd_weights + rrdb_offsets[layer];
        // Products of the dense blocks are accumulated in FP32 and stored in
        // FP16. Half the traffic keeps more of a block in the L2 cache.
        const auto precision = p.tile == 4 ? WinogradPrecision::FloatToHalf : WinogradPrecision::Float;
        auto& gemm = matmul(p, coeff, buffer(Slot::Columns), buffer(Slot::Accum), precision, input_rows);
        require(gemm && gemm->run(ctx, coeff, buffer(Slot::Columns), buffer(Slot::Accum)),
                "No cuBLASLt algorithm for super_res Winograd products");
    }

    void rrdb_residual(Kernel op, size_t layer, RrdbBlock b, int rows, Slot base, Slot outer, Slot out) {
        b.rows = rows;
        b.tiles = b.inner();
        items(op, b.tiles * 32, b, {buffer(Slot::Accum), weights.ptr_at(plan->layers[layer].bias),
                                    buffer(base), buffer(outer), buffer(out)});
    }

    // Slot::First holds the growth channels of the current block.
    void rrdb_dense(const RrdbSchedule& s, size_t layer, Slot state, Slot outer, Slot out) {
        for (RrdbBlock b : s.body) {
            b.rows = s.all;
            b.tiles = b.all();
            items(RrdbInputState, b.tiles * 32, b, {buffer(state), buffer(Slot::Columns)});
            for (int k = 0; k < 4; ++k) {
                rrdb_multiply(layer + k, s.all, 64 + 32 * k, 192, s.all);
                items(RrdbGrowth, b.tiles * 16, b, {buffer(Slot::Accum),
                      weights.ptr_at(plan->layers[layer + k].bias), buffer(Slot::First)});
                b.offset = 64 + 32 * k;
                items(RrdbInputGrowth, b.tiles * 16, b, {buffer(Slot::First), buffer(Slot::Columns)});
            }
            rrdb_multiply(layer + 4, s.inner, 192, 192, s.all);
            rrdb_residual(outer == Slot::Count ? RrdbDense : RrdbOuter, layer + 4, b, s.inner, state,
                          outer == Slot::Count ? state : outer, out);
        }
    }

    void rrdb_body(const RrdbSchedule& s, const ImageParams& p) {
        const auto& first = plan->layers[0];
        items(RrdbFirst, p.tw * p.th * 64, FirstParams{p.tw, p.th, first.in, pad8(first.in), first.k()},
              {buffer(Slot::Input), weights.ptr_at(first.weight), weights.ptr_at(first.bias), buffer(Slot::Early)});
        size_t layer = 1;
        Slot state = Slot::Early;
        for (int i = 0; i < plan->cfg.blocks; ++i, layer += 15) {
            rrdb_dense(s, layer, state, Slot::Count, Slot::State1);
            rrdb_dense(s, layer + 5, Slot::State1, Slot::Count, Slot::State2);
            rrdb_dense(s, layer + 10, Slot::State2, state, Slot::State0);
            state = Slot::State0;
        }
        const Region image{0, 0, s.w, s.h};
        for (const auto& b : s.body)
            tail_conv(layer, state, image, Slot::State1, image, s.w, s.h, 0,
                      {4 * b.tx, 4 * b.ty, std::min(4 * (b.tx + b.iw), s.w), std::min(4 * (b.ty + b.ih), s.h)}, true);
    }

    // Slot::Early is the residual of the first of these convolutions.
    void tail_conv(size_t layer, Slot in, Region from, Slot out, Region to, int w, int h, int up,
                   Region part, bool residual = false) {
        const int tw = (part.width() + 1) / 2, tiles = tw * ((part.height() + 1) / 2);
        const int batches = (tiles + rrdb_tail_tiles - 1) / rrdb_tail_tiles;
        const int rows = std::min(rrdb_tail_tiles, (tiles / batches + 512) / 512 * 512);
        auto* bias = weights.ptr_at(plan->layers[layer].bias);
        for (int start = 0; start < tiles; start += rows) {
            const TailConv p{w, h, up, part.x0, part.y0, tw, start, std::min(rows, tiles - start), rows,
                             from.x0, from.y0, from.width(), to.x0, to.y0, to.width()};
            items(TailInput, p.tiles * 32, p, {buffer(in), buffer(Slot::Columns)});
            rrdb_multiply(layer, rows, 64, 64, rows);
            if (residual)
                items(TailBody, p.tiles * 32, p, {buffer(Slot::Accum), bias, buffer(Slot::Early), buffer(out)});
            else
                items(TailOutput, p.tiles * 32, p, {buffer(Slot::Accum), bias, buffer(out)});
        }
    }

    void rrdb_tail(const RrdbSchedule& s, const ImageParams& p) {
        constexpr Slot ups[] = {Slot::Second, Slot::Block};
        const int levels = upsamplings();
        const size_t first = size_t(plan->cfg.blocks) * 15 + 2;
        for (const auto& part : s.tail) {
            const TailRegions r(part, s.w, s.h, levels);
            Slot in = Slot::State1;
            Region from{0, 0, s.w, s.h};
            for (int i = 0; i < levels; ++i) {
                tail_conv(first + i, in, from, ups[i], r.up[i], s.w << (i + 1), s.h << (i + 1), 1, r.up[i]);
                in = ups[i];
                from = r.up[i];
            }
            const int w = s.w << levels, h = s.h << levels;
            tail_conv(first + levels, in, from, Slot::Head, r.hr, w, h, 0, r.hr);
            const auto& last = plan->layers.back();
            items(TailLast, r.rgb.area(),
                  TailRgb{w, h, r.rgb.x0, r.rgb.y0, r.rgb.width(), r.rgb.height(), r.hr.x0, r.hr.y0, r.hr.width(),
                          p.tx * p.net, p.ty * p.net, p.cx, p.cy, p.cw, p.ch, p.ow, last.k(), p.is_float},
                  {buffer(Slot::Head), weights.ptr_at(last.weight), weights.ptr_at(last.bias), buffer(Slot::Result)});
        }
    }

    // On thumbnails the launches dominate, and the spatial path has fewer.
    bool in_blocks(const ImageParams& p) const { return rrdb_blocks && p.tw * p.th >= 512; }

    static RrdbSchedule rrdb_schedule(const ImageParams& p) {
        const int x = p.cx / p.net - p.tx, y = p.cy / p.net - p.ty;
        return {p.tw, p.th, {x, y, x + (p.cw + p.net - 1) / p.net, y + (p.ch + p.net - 1) / p.net}};
    }

    // Each RRDBNet tile needs a border of 15 pixels per block, 350 in total
    // for 23 blocks, so tiles repeat most of the work. Split an image only
    // when its features would take over half of the free memory.
    int rrdb_core(int w, int h) {
        const auto& cfg = plan->cfg;
        const int64_t bw = (w + cfg.unshuffle - 1) / cfg.unshuffle, bh = (h + cfg.unshuffle - 1) / cfg.unshuffle;
        const int64_t scale = cfg.scale * cfg.unshuffle, dense = pad8(cfg.channels + 4 * cfg.growth);
        // Four states and, on the image-sized schedule, three upscaled images.
        const int64_t bytes = rrdb_blocks ? 4 * int64_t(rrdb_state_bytes)
                                          : 8 * dense + 4 * scale * scale * (pad8(cfg.channels) + 4);
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total), "query super_res GPU memory");
        for (size_t i = 0; i < slot(Slot::Image); ++i) free += capacities[i];
        // The kernels index features with 32 bits.
        const int64_t limit = rrdb_blocks ? INT32_MAX / 128 : 1 << 20;
        const int64_t pixels = std::min<int64_t>(limit, int64_t(free) / 2 / bytes);
        if (bw * bh <= pixels) return int(std::max(bw, bh));
        const int side = int(std::sqrt(double(pixels))) - 2 * (15 * cfg.blocks + 5);
        return std::max(128, side / 64 * 64);
    }

    void reserve_rrdb(const ImageParams& p) {
        const RrdbScratch need(rrdb_schedule(p), upsamplings());
        reserve(Slot::Input, size_t(p.tw) * p.th * pad8(3 * p.unshuffle * p.unshuffle) * 2);
        for (auto s : {Slot::Early, Slot::State0, Slot::State1, Slot::State2}) reserve(s, need.state);
        reserve(Slot::First, need.growth);
        reserve(Slot::Columns, need.features);
        reserve(Slot::Accum, need.products);
        reserve(Slot::Second, need.up[0]);
        reserve(Slot::Block, need.up[1]);
        reserve(Slot::Head, need.hr);
    }

    bool winograd(const Conv& layer, Slot input, Slot output, Slot skip, WinogradParams p) {
        auto* transformed = buffer(Slot::Columns);
        auto* accum = buffer(Slot::Accum);
        const bool large = p.tile == 4;
        const bool quantized = int8 && quantize_winograd(plan->cfg, p.conv);
        auto* coeff = winograd_weights + (quantized ? layer.winograd_quant_weight[large] : layer.winograd_weight[large]);
        if (quantized) {
            void* args[] = {buffer(input), transformed, buffer(Slot::Quantized), buffer(Slot::QuantScale)};
            void* launch[] = {&args[0], &args[1], &args[2], &args[3], &p};
            const bool warp = p.conv.ic <= 64 && p.first == 0;
            const size_t shared = warp ? 0 : size_t(winograd_points(p.tile)) * p.conv.ic * sizeof(__half);
            const int blocks = warp ? (p.rows + 3) / 4 : p.rows;
            if (!tfcuda::launch_kernel(ctx, kernels[large ? Winograd4Quantize : Winograd2Quantize],
                                       blocks, 1, 1, 128, 1, 1, shared, launch))
                throw std::runtime_error(ctx.last_error);
            transformed = buffer(Slot::Quantized);
        } else {
            items(large ? Winograd4Input : WinogradInput, p.rows * ((p.conv.ic - p.first) / 2), p,
                  {buffer(input), transformed});
        }
        if (!large && !quantized && plan->cfg.span && p.conv.ic == 48 && p.conv.n == 48 && p.rows % 16 == 0) {
            void* args[] = {transformed, coeff, weights.ptr_at(layer.bias), buffer(output), buffer(skip)};
            void* launch[] = {&args[0], &args[1], &args[2], &args[3], &args[4], &p};
            if (!tfcuda::launch_kernel(ctx, kernels[WinogradFused48],
                                       p.rows / 16, 1, 1, 128, 1, 1, 0, launch))
                throw std::runtime_error(ctx.last_error);
            return true;
        }
        const int channels = p.conv.oo || p.conv.os != p.conv.n ? p.conv.oc : p.conv.n;
        const bool pair = (channels | p.conv.oo) % 2 == 0;
        const bool half_output = pair && (!plan->cfg.span || (large && half_compute));
        const auto precision = quantized ? WinogradPrecision::Int8 :
                               large && half_compute ? WinogradPrecision::Half :
                               half_output ? WinogradPrecision::FloatToHalf : WinogradPrecision::Float;
        auto& gemm = matmul(p, coeff, transformed, accum, precision, p.rows);
        if (!gemm) return false;
        if (!gemm->run(ctx, coeff, transformed, accum)) {
            gemm.reset();
            return false;
        }
        if (quantized) {
            items(WinogradInt8, p.rows * channels / 2, p,
                  {accum, weights.ptr_at(layer.bias), buffer(output), buffer(skip),
                   winograd_weights + layer.winograd_quant_scale[large], buffer(Slot::QuantScale)});
            return true;
        }
        const Kernel op = large ? (half_output ? Winograd4Half : Winograd4Float) :
                          half_output ? WinogradOutputHalf : pair ? WinogradOutputPair : WinogradOutput;
        items(op, p.rows * channels / (pair ? 2 : 1), p,
              {accum, weights.ptr_at(layer.bias), buffer(output), buffer(skip)});
        return true;
    }

    void pack(ImageParams p) {
        if (plan->cfg.span) p.unshuffle = 0;
        items(Pack, p.cw * p.ch * 3, p, {buffer(Slot::Mixed), buffer(Slot::Result)});
    }

    void execute(const ImageParams& p) {
        const int channels = pad8(3 * p.unshuffle * p.unshuffle);
        items(Prepare, p.tw * p.th * channels, p, {buffer(Slot::Image), buffer(Slot::Input)});
        if (in_blocks(p)) {
            const auto schedule = rrdb_schedule(p);
            rrdb_body(schedule, p);
            rrdb_tail(schedule, p);
            return;
        }
        plan->forward(*this, p.tw, p.th);
        pack(p);
    }

    void clear_graphs() {
        tfcuda::graph_clear(ctx);
        tile_graphs.clear();
    }

    void replay(const ImageParams& p) {
        // For unpaced tiling the image shape and the core's origin and size determine
        // the halo, crop and all shader constants. The free memory of a call limits
        // the size. Buffer growth invalidates them.
        const Geometry geometry{p.iw, p.ih, p.cx, p.cy, p.cw, p.ch, p.is_float};
        auto it = tile_graphs.find(geometry);
        if (it != tile_graphs.end()) {
            if (!tfcuda::graph_launch(ctx, it->second)) throw std::runtime_error(ctx.last_error);
            return;
        }

        // This also warms up every cuBLASLt shape. A capture costs more than a
        // replay saves until the same geometry has returned many times, so
        // wait for the second call, and leave out large images altogether.
        execute(p);
        if (int64_t(p.tw) * p.th > graph_pixels) return;
        if (seen.size() >= 256) seen.clear();
        if (seen.insert(geometry).second) return;
        // Complete any submitted tiles before capturing addresses and fixed
        // convolution parameters.
        check(cudaStreamSynchronize(ctx.stream), "warm up super_res CUDA graph");
        if (tile_graphs.size() >= 16) clear_graphs();
        const uint64_t key = tile_graphs.size();
        tfcuda::GraphCaptureGuard capture(ctx);
        if (!capture.begin()) throw std::runtime_error(ctx.last_error);
        execute(p);
        if (!capture.end(key)) throw std::runtime_error(ctx.last_error);
        tile_graphs.emplace(geometry, key);
    }

    uint8_t* buffer(Slot s) { return buffers[slot(s)]; }
    void reserve(Slot s, size_t bytes) {
        const auto i = slot(s);
        if (bytes <= capacities[i]) return;
        uint8_t* fresh = nullptr;
        check(cudaMalloc(&fresh, bytes), "allocate super_res CUDA scratch");
        if (buffers[i]) {
            // Prior tiles can still be using these addresses in the unpaced path.
            if (auto status = cudaStreamSynchronize(ctx.stream); status != cudaSuccess) {
                cudaFree(fresh);
                check(status, "complete pending super_res tiles");
            }
            clear_graphs();
            cudaFree(buffers[i]);
        }
        buffers[i] = fresh;
        capacities[i] = bytes;
    }

    template<class P>
    void items(Kernel op, int work, P p, std::initializer_list<void*> args) {
        constexpr unsigned threads = 128;
        void* pointers[6]{};
        void* launch[7]{};
        size_t i = 0;
        for (auto* ptr : args) {
            pointers[i] = ptr;
            launch[i] = &pointers[i];
            ++i;
        }
        launch[i] = &p;
        if (!tfcuda::launch_kernel(ctx, kernels[op], (unsigned(work) + threads - 1) / threads,
                                  1, 1, threads, 1, 1, 0, launch))
            throw std::runtime_error(ctx.last_error);
    }

    static void check(cudaError_t status, const char* action) {
        if (status != cudaSuccess)
            throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
    }
};

} // namespace

extern "C" {

const char* tf_super_res_last_error() { return last_error.c_str(); }

void* tf_super_res_create(const char* path, const char* shader, int device) {
    try {
        require(path && *path, "Missing super_res weight path");
        auto engine = std::make_unique<CudaEngine>();
        engine->init(path, shader, device);
        return engine.release();
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

void tf_super_res_destroy(void* handle) { delete static_cast<CudaEngine*>(handle); }

// dtype: 0 = RGB uint8, 1 = clamped float32, 2 = raw float32 output.
int tf_super_res_upscale(void* handle, const void* input, int h, int w, int dtype,
                         int interactive, void* output) {
    try {
        require(handle != nullptr, "Missing super_res engine");
        auto* engine = static_cast<CudaEngine*>(handle);
        TFCUDA_GUARD_CALL(engine, last_error, -1);
        engine->run(input, h, w, dtype, interactive != 0, output);
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}

} // extern "C"
