// SPDX-License-Identifier: Apache-2.0
#include "tf_cuda_core.h"
#include "tf_cuda_persistent.h"
#include "engines/tf_gliner_model.h"
#include "engines/tf_tabicl_gliner_lt.h"

#include <memory>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace {

using namespace gliner;
thread_local std::string last_error;

size_t unsigned_value(const tfcuda::JsonVal& v) {
    if (v.type != tfcuda::JsonVal::J_NUM || !v.is_int_literal || !v.has_u64 || v.uval > SIZE_MAX)
        throw std::runtime_error("Expected unsigned integer in GLiNER manifest");
    return size_t(v.uval);
}

int integer_value(const tfcuda::JsonVal& v) {
    unsigned_value(v);
    int value;
    if (!v.try_int(value)) throw std::runtime_error("GLiNER manifest integer too large");
    return value;
}

class CudaEngine {
public:
    tfcuda::Context ctx;
    Model model;

    ~CudaEngine() {
        if (!ctx.cu_ctx) return;
        cudaSetDevice(ctx.device_id);
        tfcuda::graph_clear(ctx);
        for (auto* ptr : buffers) if (ptr) cudaFree(ptr);
        persistent_lstm.release();
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        tfcuda::JsonVal json;
        std::string error;
        if (!tfcuda::parse_json_file(std::string(path) + ".json", json, error))
            throw std::runtime_error(error);
        const auto& table = json.at("tensors");
        if (json.get_str("format") != "tfw_gliner" || table.type != tfcuda::JsonVal::J_OBJ)
            throw std::runtime_error("Invalid GLiNER manifest");

        Tensors tensors;
        for (const auto& entry : table.oval) {
            const auto& t = *entry.second;
            if (t.at("shape").type != tfcuda::JsonVal::J_ARR)
                throw std::runtime_error("Invalid GLiNER tensor shape");
            std::vector<int> shape;
            for (const auto& d : t.at("shape").aval) shape.push_back(integer_value(d));
            tensors.emplace(entry.first, Tensor{unsigned_value(t.at("offset")), unsigned_value(t.at("nbytes")),
                                                 t.get_str("dtype"), std::move(shape)});
        }
        if (!tfcuda::init_context(ctx, device) || !tfcuda::load_tfw_raw(ctx, path, weights))
            throw std::runtime_error(ctx.last_error);
        const bool fp32 = json.get_str("precision") == "fp32";
        const char* quant = std::getenv("TF_GLINER_QUANT");
        if (fp32 && quant && std::string_view(quant) == "int8")
            throw std::runtime_error("GLiNER FP32 cannot use INT8");
        model.bind([&](const std::string& k) { return integer_value(json.at(k)); },
                   [&](const std::string& k) { return json.get_float(k); },
                   json.get_str("format"), unsigned_value(json.at("total_bytes")), weights.size_bytes, tensors,
                   [&](size_t off, size_t bytes) { return weights.range_ok(off, bytes); }, fp32);

        const std::string source = shader && *shader ? shader : tfcuda::resolve_shader_path("tf_gliner.cu", "gliner");
        std::string cuda = tfcuda::read_text_file_str(source);
        if (cuda.empty()) throw std::runtime_error("Unable to read tf_gliner.cu");
        if (fp32 && cuda.find("#ifdef TF_GLINER_FP32") == std::string::npos)
            throw std::runtime_error("GLiNER FP32 requires the matching shader");
        CUmodule module = fp32
            ? tfcuda::compile_or_load_module(ctx, "gliner_cuda_fp32", cuda, {"-DTF_GLINER_FP32=1"})
            : tfcuda::compile_or_load_module(ctx, "gliner_cuda", cuda);
        if (!module) throw std::runtime_error(ctx.last_error);
        for (size_t i = 0; i < kernel_names.size(); ++i) {
            kernels[i] = tfcuda::get_kernel(ctx, module, kernel_names[i]);
            if (!kernels[i]) throw std::runtime_error(ctx.last_error);
        }
        if (model.rnn && model.hidden == 512) // else the loop of gliner_lstm
            persistent_lstm.load(ctx, module, "gliner_lstm_persistent", lstm_blocks, lstm_threads);
        const size_t span_pitch = size_t(model.hidden) * model.scalar_bytes;
        const size_t span_bytes = span_pitch * model.span.width;
        auto* span_src = static_cast<uint8_t*>(buffer(model.span.in.w));
        check(cudaMalloc(&buffers[SpanWeights], 2 * span_bytes), "allocate GLiNER span weights");
        for (int side = 0; side < 2; ++side)
            check(cudaMemcpy2DAsync(buffers[SpanWeights] + side * span_bytes, span_pitch,
                                   span_src + side * span_pitch, 2 * span_pitch, span_pitch,
                                   model.span.width, cudaMemcpyDeviceToDevice, ctx.stream),
                  "split GLiNER span projection");
        if (ctx.sm_arch >= 80 && quant && std::string_view(quant) == "int8") init_quantized_weights();
        check(cudaStreamSynchronize(ctx.stream), "prepare GLiNER weights");
        if (!fp32 && ctx.sm_arch >= 80) {
            std::ifstream file(path, std::ios::binary);
            auto prepare = [&](const Encoder& enc) {
                for (const auto& block : enc.blocks) {
                    lt.add_bias(ctx, file, block.qkv.b.off, 3 * enc.d);
                    lt.add_bias(ctx, file, block.up.b.off, enc.feed);
                }
                if (enc.d != model.hidden) lt.add_bias(ctx, file, enc.project.b.off, model.hidden);
            };
            auto mlp = [&](const MlpWeights& weights) {
                lt.add_bias(ctx, file, weights.in.b.off, weights.width);
                lt.add_bias(ctx, file, weights.out.b.off, model.hidden);
            };
            prepare(model.text);
            if (model.bi) prepare(model.label);
            mlp(model.start);
            mlp(model.end);
            mlp(model.span);
            mlp(model.prompt);
        }
    }

    void invalidate_graphs() {
        tfcuda::graph_clear(ctx);
        warmed_shapes.clear();
        capture_failures.clear();
    }

    void release_relative_cache(const std::array<size_t, Slots>& sizes) {
        invalidate_graphs();
        // Release undersized scratch before retrying so a replacement does
        // not temporarily need both the cached and uncached allocations.
        for (int i = Tokens; i < Slots; ++i) {
            if (!buffers[i] || (i != RelativeQkv && sizes[i] <= capacities[i])) continue;
            check(cudaFree(buffers[i]), "release GLiNER scratch");
            buffers[i] = nullptr;
            capacities[i] = 0;
        }
    }

    bool reserve_scratch(std::array<size_t, Slots>& sizes) {
        quantized.scratch(sizes);
        for (int i = Tokens; i < Slots; ++i) {
            if (sizes[i] <= capacities[i]) continue;
            uint8_t* fresh = nullptr;
            auto status = cudaMalloc(&fresh, sizes[i]);
            if (status == cudaErrorMemoryAllocation && sizes[RelativeQkv] &&
                (i == RelativeQkv || buffers[RelativeQkv])) {
                // Consume only the recoverable allocation error before retry.
                auto pending = cudaGetLastError();
                if (pending != cudaErrorMemoryAllocation) check(pending, "allocate GLiNER scratch");
                return false;
            }
            check(status, "allocate GLiNER scratch");
            if (buffers[i]) {
                invalidate_graphs();
                cudaFree(buffers[i]);
            }
            buffers[i] = fresh;
            capacities[i] = sizes[i];
        }
        return true;
    }

    void run(const Input& x, bool interactive, float* out) {
        model.validate(x);
        auto sizes = model.allocate_scratch(*this, x);
        paced = interactive;
        try {
            // Fixed-size cache survives scratch growth and graph eviction.
            // Prepare it before the first graph capture or trace.
            if (sizes[RelativeQkv]) model.prepare_relative_cache(*this);
            auto upload = [&](Slot slot, const int* ptr) {
                check(cudaMemcpyAsync(buffers[slot], ptr, sizes[slot], cudaMemcpyHostToDevice, ctx.stream),
                      "upload GLiNER input");
            };
            upload(Tokens, x.tokens);
            upload(WordIndex, x.word_indices);
            upload(model.bi ? LabelTokens : LabelIndex, x.labels);
            forward(x);
            check(cudaMemcpyAsync(out, buffers[Output], sizes[Output], cudaMemcpyDeviceToHost, ctx.stream),
                  "download GLiNER output");
            check(cudaStreamSynchronize(ctx.stream), "synchronize GLiNER inference");
            tfcuda::flush_autotune_cache(ctx);
        } catch (...) {
            cudaStreamSynchronize(ctx.stream);
            throw;
        }
    }

    void finish_relative_cache() {
        check(cudaStreamSynchronize(ctx.stream), "prepare GLiNER relative projections");
    }

    void items(Kernel op, int work, Params p, std::initializer_list<Ref> args) {
        launch(op, (work + threads - 1) / threads, threads, p, args);
    }

    void group(Kernel op, int groups, Params p, std::initializer_list<Ref> args) {
        if (op == Kernel::Lstm && persistent_lstm && !paced && groups <= 2 * lstm_rows) {
            void* ptrs[7] = {};
            void* abi[] = {&ptrs[0], &ptrs[1], &ptrs[2], &ptrs[3], &ptrs[4], &ptrs[5], &ptrs[6], &p};
            size_t i = 0;
            for (Ref ref : args) ptrs[i++] = buffer(ref);
            ptrs[i] = persistent_lstm.arrived;
            p.classes = groups / 2; // sentences
            persistent_lstm.launch(ctx, abi);
            return;
        }
        launch(op, groups, 1, p, args, op == Kernel::Norm ? 32 : threads);
    }

    void attention(Params p, Ref relative, Ref tokens) {
        const int width = p.d / p.heads;
        if (model.scalar_bytes == 2 && ctx.sm_arch >= 70 && width <= 256 && p.seq >= 16) {
            const int tiles = (p.seq + 15) / 16, pitch = (width + 15) / 16 * 16;
            const size_t bytes = 16 * pitch * (3 * sizeof(uint16_t) + sizeof(float)) +
                                 16 * 16 * (2 * sizeof(float) + 2 * sizeof(uint16_t));
            launch(Kernel::Flash, (p.rows / p.seq) * p.heads * tiles, 1, p,
                   {{Qkv}, tokens, {Attended}, relative}, 32, bytes);
        } else {
            group(Kernel::Attention, p.rows * p.heads, p, {{Qkv}, relative, tokens, {Attended}});
        }
    }

    cudaDataType_t operand_type() const {
        return model.scalar_bytes == 4 ? CUDA_R_32F : CUDA_R_16F;
    }

    void residual_norm(int k, Ref x, Linear linear, Norm norm, Params p, Ref tokens) {
        const int rows = p.rows;
        const int slice = paced ? std::min(rows, std::max(32, int(80000000LL / (2LL * p.d * k)) / 32 * 32)) : rows;
        p.mode |= 16;
        for (int first = 0; first < rows; first += slice) {
            p.rows = std::min(slice, rows - first);
            const auto residual = Ref{Residual, size_t(first) * p.d * 4};
            const auto state = Ref{State, size_t(first) * p.d * model.scalar_bytes};
            const auto lhs = x.offset(size_t(first) * k * model.scalar_bytes);
            if (quantized_gemm(p.rows, p.d, k, lhs, linear.w, linear.b, residual, ResidualAdd)) {
                Params finish = p;
                finish.mode &= ~16;
                group(Kernel::Norm, p.rows, finish, {residual, norm.w, norm.b, state, tokens});
                continue;
            }
            if (!tfcuda::lt_gemm_nt(ctx, p.rows, p.d, k, operand_type(),
                                   buffer(lhs),
                                   operand_type(), buffer(linear.w), CUDA_R_32F, buffers[RawGemm]))
                throw std::runtime_error(ctx.last_error);
            group(Kernel::Norm, p.rows, p,
                  {residual, norm.w, norm.b, state, tokens, {RawGemm}, linear.b});
        }
    }

    void gemm(int m, int n, int k, Ref a, Ref b, Ref bias, Ref out, int epi) {
        const bool bias_present = bias.slot != Absent;
        // Autotuned cuBLASLt plans can require 16-byte aligned operands.
        const bool direct = epi == Float && !bias_present && out.off % 16 == 0;
        // Preserve the original half path for ordinary packs. The FP32
        // path keeps projections and their epilogues in FP32.
        int slice = paced ? std::min(m, std::max(32, int(80000000LL / (2LL * n * k)) / 32 * 32)) : m;
        for (int first = 0; first < m; first += slice) {
            int rows = std::min(slice, m - first);
            Ref lhs = a.offset(size_t(first) * k * model.scalar_bytes);
            Ref dst = out.offset(size_t(first) * n * ((epi == Float || epi == ResidualAdd) ? 4 : model.scalar_bytes));
            if (quantized_gemm(rows, n, k, lhs, b, bias, dst, epi)) continue;
            if (lhs.off % 16) {
                check(cudaMemcpyAsync(buffers[AlignedInput], buffer(lhs), size_t(rows) * k * model.scalar_bytes,
                                      cudaMemcpyDeviceToDevice, ctx.stream), "align GLiNER GEMM input");
                lhs = {AlignedInput};
            }
            if (model.scalar_bytes == 2 && bias_present && (epi == Store || epi == Relu || epi == Gelu || epi == GeluTanh)) {
                const auto fused = epi == Store ? CUBLASLT_EPILOGUE_BIAS :
                                   epi == Relu ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_GELU_BIAS;
                if (lt.half(ctx, rows, n, k, buffer(lhs), buffer(b), bias.off, buffer(dst), fused)) {
                    if (paced) check(cudaStreamSynchronize(ctx.stream), "pace GLiNER GEMM");
                    continue;
                }
            }
            Ref raw = direct ? dst : Ref{RawGemm};
            if (!tfcuda::lt_gemm_nt(ctx, rows, n, k, operand_type(), buffer(lhs), operand_type(), buffer(b),
                                   CUDA_R_32F, buffer(raw)))
                throw std::runtime_error(ctx.last_error);
            if (!direct) {
                Params p;
                p.rows = rows;
                p.d = n;
                p.heads = bias_present;
                p.mode = epi;
                items(Kernel::Epilogue, rows * n, p, {raw, bias, dst});
            } else if (paced) {
                check(cudaStreamSynchronize(ctx.stream), "pace GLiNER GEMM");
            }
        }
    }

private:
    tftext::LtTextGemm lt;
    QuantWeightsLayout quantized;
    tfcuda::DeviceWeights weights;
    std::array<CUfunction, size_t(Kernel::Count)> kernels{};
    static constexpr int lstm_blocks = 64, lstm_threads = 256, lstm_rows = 8; // as in gliner_lstm_persistent
    tfcuda::PersistentKernel persistent_lstm;
    std::array<uint8_t*, Slots> buffers{};
    std::array<size_t, Slots> capacities{};
    bool paced = false;
    std::unordered_set<uint64_t> warmed_shapes;
    std::unordered_map<uint64_t, int> capture_failures;

    void init_quantized_weights() {
        struct Projection { Ref source; int rows, width; size_t data, scale; };
        std::vector<Projection> projections;
        auto collect = [&](Ref source, int rows, int width, size_t data, size_t scale) {
            projections.push_back({source, rows, width, data, scale});
        };
        quantized.build(model.text, collect);
        if (model.bi) quantized.build(model.label, collect);
        if (!quantized.bytes) return;
        check(cudaMalloc(&buffers[QuantWeights], quantized.bytes), "allocate GLiNER INT8 weights");
        for (const auto& w : projections) {
            Params p;
            p.d = w.width;
            launch(Kernel::Quantize, w.rows, 1, p,
                   {w.source, {QuantWeights, w.data}, {QuantWeights, w.scale}}, 32);
        }
    }

    bool quantized_gemm(int m, int n, int k, Ref x, Ref w, Ref bias, Ref out, int epi) {
        if (w.slot != Weights) return false;
        const auto weight = quantized.offsets.find(w.off);
        if (weight == quantized.offsets.end()) return false;
        Params p;
        p.rows = m;
        p.d = k;
        launch(Kernel::Quantize, m, 1, p, {x, {QuantInput}, {QuantScale}}, 32);
        const auto q = weight->second;
        if (!lt.integer(ctx, m, n, k, buffers[QuantInput], buffer({QuantWeights, q.data}),
                        buffers[RawGemm])) return false;
        p.d = n;
        p.mode = epi;
        items(Kernel::Dequantize, m * n, p, {{RawGemm}, {QuantScale}, {QuantWeights, q.scale}, bias, out});
        return true;
    }

    void forward(const Input& x) {
        if (paced) {
            model.forward(*this, x, true);
            return;
        }
        // Dimensions are bounded by Model::validate. Weights and architecture
        // are fixed per engine, while inputs are uploaded before graph launch.
        const uint64_t key = (uint64_t(x.batch) << 48) | (uint64_t(x.seq) << 36) |
                             (uint64_t(x.words) << 24) | (uint64_t(x.classes) << 12) |
                             uint64_t(x.label_seq);
        if (tfcuda::graph_has(ctx, key)) {
            if (!tfcuda::graph_launch(ctx, key)) throw std::runtime_error(ctx.last_error);
            return;
        }
        if (warmed_shapes.count(key) && capture_failures[key] < tfcuda::kCaptureTries) {
            tfcuda::graph_evict_if_over(ctx, 7);
            if (capture(x, key)) {
                if (!tfcuda::graph_launch(ctx, key)) throw std::runtime_error(ctx.last_error);
                return;
            }
            ++capture_failures[key];
        }
        model.forward(*this, x, false);
        if (warmed_shapes.size() >= 16) {
            warmed_shapes.clear();
            capture_failures.clear();
        }
        warmed_shapes.insert(key);
    }

    bool capture(const Input& x, uint64_t key) {
        tfcuda::GraphCaptureGuard capture(ctx);
        if (!capture.begin()) return false;
        try {
            model.forward(*this, x, false);
        } catch (const std::runtime_error&) {
            return false;
        }
        return capture.end(key);
    }

    void launch(Kernel op, int groups, int stride, Params p, std::initializer_list<Ref> args,
                int block_threads = threads, size_t shared_bytes = 0) {
        void* ptrs[7] = {};
        void* abi[] = {&ptrs[0], &ptrs[1], &ptrs[2], &ptrs[3], &ptrs[4], &ptrs[5], &ptrs[6], &p};
        size_t i = 0;
        for (Ref ref : args) ptrs[i++] = buffer(ref);
        int slice = paced ? 256 : groups;
        if (paced && (op == Kernel::Attention || op == Kernel::Flash))
            slice = std::min(slice, std::max(1, 20000000 /
                (p.seq * (p.d / p.heads) * (op == Kernel::Flash ? 16 : p.span ? 3 : 1))));
        for (int first = 0; first < groups; first += slice) {
            p.base = first * stride;
            if (!tfcuda::launch_kernel(ctx, kernels[size_t(op)], std::min(slice, groups - first), 1, 1,
                                       block_threads, 1, 1, shared_bytes, abi))
                throw std::runtime_error(ctx.last_error);
            if (paced) check(cudaStreamSynchronize(ctx.stream), "pace GLiNER kernel");
        }
    }

    void* buffer(Ref ref) const {
        return ref.slot == Absent ? nullptr : ref.slot == Weights ? weights.ptr_at(ref.off)
             : buffers[ref.slot] ? buffers[ref.slot] + ref.off : nullptr;
    }

    static void check(cudaError_t status, const char* action) {
        if (status != cudaSuccess)
            throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
    }
};

} // namespace

extern "C" {

const char* tf_gliner_last_error() { return last_error.c_str(); }

void* tf_gliner_create(const char* path, const char* shader, int device) {
    try {
        last_error.clear();
        if (!path || !*path) throw std::runtime_error("Missing GLiNER weight path");
        auto engine = std::make_unique<CudaEngine>();
        engine->init(path, shader, device);
        return engine.release();
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

void tf_gliner_destroy(void* handle) { delete static_cast<CudaEngine*>(handle); }

int tf_gliner_score_spans(void* handle, const int* tokens, const int* words, const int* labels,
                          int batch, int seq, int num_words, int classes, int label_seq,
                          int interactive, float* out) {
    try {
        last_error.clear();
        if (!handle || !out) throw std::runtime_error("Missing GLiNER handle or output");
        auto* engine = static_cast<CudaEngine*>(handle);
        TFCUDA_GUARD_CALL(engine, last_error, -1);
        engine->run({tokens, words, labels, batch, seq, num_words, classes, label_seq}, interactive != 0, out);
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}

} // extern "C"
