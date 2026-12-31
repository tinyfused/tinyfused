// SPDX-License-Identifier: MIT
#include "tf_cuda_core.h"
#include "engines/tf_tabicl_forward.h"
#include "engines/tf_tabicl_gliner_lt.h"

#include <atomic>
#include <filesystem>
#include <memory>

namespace {

using namespace tabicl;
using Json = tfcuda::JsonVal;
thread_local std::string last_error;

// The original runs after a failure here, and PyTorch reads the error that CUDA keeps for this
// thread after its own kernels. A refused allocation would then stop the original.
struct ClearCudaError {
    ~ClearCudaError() { cudaGetLastError(); }
};

size_t unsigned_value(const Json& value, const std::string& field) {
    if (!value.has_u64 || value.uval > SIZE_MAX)
        throw std::runtime_error("Invalid TabICL integer field " + field);
    return size_t(value.uval);
}

class CudaEngine {
public:
    Schedule schedule;
    std::atomic<uint64_t> fp32_completions{0};

    cudaDataType_t projection_type() const {
        return schedule.fp32 ? CUDA_R_32F : CUDA_R_16F;
    }
    std::mutex mutex;

    ~CudaEngine() {
        if (!ctx.cu_ctx) return;
        cudaSetDevice(ctx.device_id);
        tfcuda::graph_clear(ctx);
        for (auto ptr : buffers) if (ptr) cudaFree(ptr);
        if (attention_workspace) cudaFree(attention_workspace);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        Json json;
        std::string error;
        if (!tfcuda::parse_json_file(tfcommon::tfw_sidecar_path(path), json, error))
            throw std::runtime_error(error);
        const auto& config = json.at("config");
        const auto& tensors = json.at("tensors");
        if (json.get_str("format") != "tfw_tabicl" || json.has("offsets") ||
            config.type != Json::J_OBJ || tensors.type != Json::J_OBJ)
            throw std::runtime_error("Invalid TabICL manifest");
        schedule.cfg.read([&](const char* name, int fallback) {
            int value;
            if (!config.get_opt_int(name, fallback, value))
                throw std::runtime_error("Invalid TabICL integer field " + std::string(name));
            return value;
        }, [&](const char* name, float fallback) {
            const auto* v = config.get(name);
            if (!v) return fallback;
            if (v->type != Json::J_NUM)
                throw std::runtime_error("Invalid TabICL numeric field " + std::string(name));
            return float(v->as_double());
        });

        int bits;
        if (!config.get_opt_int("projection_bits", 16, bits) || (bits != 16 && bits != 32))
            throw std::runtime_error("Invalid TabICL projection precision");
        schedule.fp32 = bits == 32;
        const auto size = std::filesystem::file_size(path);
        if (unsigned_value(json.at("total_bytes"), "total_bytes") != size)
            throw std::runtime_error("TabICL manifest size does not match the weight file");
        std::unordered_map<std::string, Tensor> manifest;
        for (const auto& entry : tensors.oval) {
            const auto& t = *entry.second;
            const auto& dims = t.at("shape");
            if (dims.type != Json::J_ARR || t.at("dtype").type != Json::J_STR)
                throw std::runtime_error("Invalid TabICL tensor descriptor");
            Tensor tensor{unsigned_value(t.at("offset"), entry.first),
                          unsigned_value(t.at("nbytes"), entry.first), {}, t.get_str("dtype")};
            for (const auto& dim : dims.aval) {
                int value;
                if (!dim.try_int(value) || value <= 0)
                    throw std::runtime_error("Invalid TabICL tensor shape");
                tensor.shape.push_back(value);
            }
            manifest.emplace(entry.first, std::move(tensor));
        }
        TensorTable table(std::move(manifest), size);
        schedule.bind(table);

        // The tuner is on by default. Without it a small table took 8% longer on an A10G.
        ctx.autotune_default = true;
        if (!tfcuda::init_context(ctx, device)) throw std::runtime_error(ctx.last_error);
        const auto file = shader && *shader ? shader : tfcuda::resolve_shader_path("tf_tabicl.cu", "tabicl");
        auto source = tfcuda::read_text_file_str(file);
        if (source.empty()) throw std::runtime_error("Unable to read tf_tabicl.cu");
        if (schedule.fp32) source.insert(0, "#define TF_TABICL_FP32 1\n");
        auto module = tfcuda::compile_or_load_module(ctx, "tabicl_cuda", source, {}, false);
        if (!module) throw std::runtime_error(ctx.last_error);
        for (size_t j = 0; j < kernels.size(); ++j) {
            kernels[j] = tfcuda::get_kernel(ctx, module, kernel_names[j]);
            if (!kernels[j]) throw std::runtime_error(ctx.last_error);
        }
        if (!schedule.fp32 && ctx.sm_arch >= 70) {
            flash_rope = tfcuda::get_kernel(ctx, module, "tabicl_flash_rope");
            row_flash = tfcuda::get_kernel(ctx, module, "tabicl_row_flash");
            if (!flash_rope || !row_flash) throw std::runtime_error(ctx.last_error);
        }
        if (schedule.fp32) {
            flash_16 = tfcuda::get_kernel(ctx, module, "tabicl_flash_16");
            flash_32 = tfcuda::get_kernel(ctx, module, "tabicl_flash_32");
            if (!flash_16 || !flash_32) throw std::runtime_error(ctx.last_error);
        }
        if (schedule.fp32 || ctx.sm_arch >= 80) {
            softmax = tfcuda::get_kernel(ctx, module, "tabicl_softmax");
            if (!softmax) throw std::runtime_error(ctx.last_error);
        }
        if (!tfcuda::load_tfw_raw(ctx, path, weights)) throw std::runtime_error(ctx.last_error);
        if (weights.size_bytes != size) throw std::runtime_error("TabICL weight file changed during load");
        if (!schedule.fp32 && ctx.sm_arch >= 80) {
            std::ifstream file(path, std::ios::binary);
            auto prepare = [&](const Block& b, int d, bool row) {
                if (row) {
                    lt.add_bias(ctx, file, b.qkv.bias.off, 3 * d);
                } else {
                    lt.add_bias(ctx, file, b.qkv.bias.off, d);
                    lt.add_bias(ctx, file, b.qkv.slice(d, d, schedule.projection_bytes()).bias.off, 2 * d);
                }
                lt.add_bias(ctx, file, b.up.bias.off, d * schedule.cfg.ff_factor);
            };
            const auto& cfg = schedule.cfg;
            for (const auto& isab : schedule.col_blocks) {
                prepare(isab.to_inducing, cfg.embed_dim, false);
                prepare(isab.to_rows, cfg.embed_dim, false);
            }
            for (const auto& b : schedule.row_blocks) prepare(b, cfg.embed_dim, true);
            for (const auto& b : schedule.icl_blocks) prepare(b, cfg.icl_dim, false);
            lt.add_bias(ctx, file, schedule.decode_up.bias.off, 2 * cfg.icl_dim);
        }
    }

    Reserve reserve(InputShape s, bool interactive) {
        check(cudaSetDevice(ctx.device_id), "select TabICL CUDA device");
        std::array<size_t, Slots> sizes;
        try {
            sizes = schedule.scratch(s);
        } catch (const SizeError&) {
            release();
            return Reserve::TooLarge;
        }
        sizes[AttnProjection] = 0;
        if (const size_t growth = Schedule::growth(sizes, capacity)) {
            size_t free = 0, total = 0;
            check(cudaMemGetInfo(&free, &total), "read free CUDA memory");
            if (growth > free) {
                release();
                return Reserve::NoMemory;
            }
        }
        for (int j = Input; j < Slots; ++j) {
            if (sizes[j] <= capacity[j]) continue;
            uint8_t* fresh = nullptr;
            const auto status = cudaMalloc(&fresh, sizes[j]);
            if (status == cudaErrorMemoryAllocation) {
                release();
                return Reserve::NoMemory;
            }
            check(status, "allocate TabICL CUDA workspace");
            reset_graph();
            if (buffers[j]) cudaFree(buffers[j]);
            buffers[j] = fresh;
            capacity[j] = sizes[j];
        }
        // Without this one the attention streams its scores.
        const size_t attention_bytes = score_bytes() *
            dense_attention_size(s.rows(), s.train, schedule.cfg.icl_nhead, schedule.cfg.icl_dim);
        if (!interactive && attention_bytes > attention_capacity) {
            uint8_t* fresh = nullptr;
            if (cudaMalloc(&fresh, attention_bytes) == cudaSuccess) {
                reset_graph();
                if (attention_workspace) cudaFree(attention_workspace);
                attention_workspace = fresh;
                attention_capacity = attention_bytes;
            }
        }
        return Reserve::Ready;
    }

    void run(const float* x, const void* y, InputShape s, int dtype, bool interactive, float* out) {
        const auto sizes = schedule.scratch(s);
        if (reserve(s, interactive) != Reserve::Ready)
            throw std::runtime_error("allocate TabICL CUDA workspace: out of memory");
        const std::array<int, 4> shape{s.train, s.test, s.cols, dtype};
        if (shape != last_shape) {
            reset_graph();
            last_shape = shape;
            dense_attention_supported = true;
        }
        pacer.start(interactive);
        try {
            check(cudaMemcpyAsync(buffers[Input], x, sizes[Input], cudaMemcpyHostToDevice, ctx.stream),
                  "upload TabICL input");
            check(cudaMemcpyAsync(buffers[Labels], y, sizes[Labels], cudaMemcpyHostToDevice, ctx.stream),
                  "upload TabICL labels");
            forward(s, dtype);
            check(cudaMemcpyAsync(out, buffers[Output], sizes[Output], cudaMemcpyDeviceToHost, ctx.stream),
                  "download TabICL logits");
            sync();
            tfcuda::flush_autotune_cache(ctx);
        } catch (...) {
            cudaStreamSynchronize(ctx.stream);
            throw;
        }
    }

    void items(Kernel op, int count, Params p, std::initializer_list<Ref> args) {
        group(op, (count+127)/128, 128, p, args);
    }

    void group(Kernel op, int count, int threads, Params p, std::initializer_list<Ref> args,
               size_t memory = 0) {
        const auto cost = group_cost(op, threads, p);
        const int slice = pacer.slice(count, cost);
        void* pointers[9]{};
        size_t j = 0;
        for (Ref r : args) pointers[j++] = buffer(r);
        void* launch_args[10];
        for (j = 0; j < 9; ++j) launch_args[j] = &pointers[j];
        launch_args[9] = &p;
        for (int first = 0; first < count; first += slice) {
            const int work = std::min(slice, count-first);
            p.base = first * (elementwise(op) ? threads : 1);
            pacer.queue(work*cost, [&] { sync(); });
            auto kernel = kernels[size_t(op)];
            if (op == Kernel::Flash && p.mode && flash_rope)
                kernel = p.rows == 32 ? row_flash : flash_rope;
            else if (op == Kernel::Flash && threads == 32 && schedule.fp32)
                kernel = p.d / p.heads == 16 ? flash_16 : flash_32;
            if (!tfcuda::launch_kernel(ctx, kernel, work, 1, 1, threads, 1, 1, memory,
                                      launch_args))
                throw std::runtime_error(ctx.last_error);
        }
    }

    void attention(int batches, Params p, std::initializer_list<Ref> args) {
        if (row_flash && p.mode && p.seq == p.keys && p.seq <= 32 && p.d / p.heads == 16) {
            p.rows = 32;
            group(Kernel::Flash, batches * p.heads, 32, p, args);
            return;
        }
        if (!pacer.enabled && batches == 1 && !p.mode && dense_attention_supported &&
            dense_attention(p, args))
            return;
        if (!schedule.fp32 && ctx.sm_arch >= 70) {
            constexpr int tile = 16;
            const int hpad = (p.d/p.heads+15)/16*16;
            const size_t memory = 3*tile*hpad*2 + tile*tile*6 + tile*hpad*4 + tile*tile*4;
            p.rows = tile;
            group(Kernel::Flash, batches*p.heads*((p.seq+tile-1)/tile), 32, p, args, memory);
        } else if (schedule.fp32 && (p.d / p.heads == 16 || p.d / p.heads == 32)) {
            p.rows = 32;
            group(Kernel::Flash, batches*p.heads*((p.seq+31)/32), 32, p, args);
        } else {
            p.rows = 4;
            group(Kernel::Flash, batches*p.heads*((p.seq+3)/4), 128, p, args);
        }
    }

    void gemm(int m, int n, int k, Ref x, Linear linear, Ref out, Epi epi) {
        const int64_t cost = 2LL*n*k;
        const int slice = pacer.slice(m, cost, 32);
        const size_t element = (epi == Epi::Residual || epi == Epi::Float) ? 4 : schedule.projection_bytes();
        for (int first = 0; first < m; first += slice) {
            const int rows = std::min(slice, m-first);
            pacer.queue(rows*cost, [&] { sync(); });
            const auto* lhs = buffer(x.bytes(size_t(first)*k*schedule.projection_bytes()));
            const auto dst = out.bytes(size_t(first)*n*element);
            if (!schedule.fp32 && (epi == Epi::Store || epi == Epi::Gelu) &&
                lt.half(ctx, rows, n, k, lhs, buffer(linear.weight), linear.bias.off, buffer(dst),
                        epi == Epi::Store ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_GELU_BIAS))
                continue;
            if (!tfcuda::lt_gemm_nt(ctx, rows, n, k, projection_type(), lhs,
                                   projection_type(), buffer(linear.weight), CUDA_R_32F, buffers[GemmTemp]))
                throw std::runtime_error(ctx.last_error);
            Params p;
            p.rows = rows*n;
            p.d = n;
            p.mode = int(epi);
            items(Kernel::Epi, p.rows, p, {{GemmTemp}, linear.bias, dst});
        }
    }

    void attention_output(int rows, int d, Linear linear, Norm norm, Ref residual) {
        const int64_t cost = 2LL*d*d;
        const int slice = pacer.slice(rows, cost, 32);
        for (int first = 0; first < rows; first += slice) {
            const int count = std::min(slice, rows - first);
            pacer.queue(count*cost, [&] { sync(); });
            if (!tfcuda::lt_gemm_nt(ctx, count, d, d, projection_type(), buffer({Attention, size_t(first)*d*schedule.projection_bytes()}),
                                   projection_type(), buffer(linear.weight), CUDA_R_32F, buffers[GemmTemp]))
                throw std::runtime_error(ctx.last_error);
            Params p;
            p.d = d;
            group(Kernel::ResidualNorm, count, 32, p,
                  {{GemmTemp}, linear.bias, norm.weight, norm.bias,
                   residual.bytes(size_t(first)*d*4), {NormQ, size_t(first)*d*schedule.projection_bytes()}});
        }
    }

private:
    tfcuda::Context ctx;
    tftext::LtTextGemm lt;
    CUfunction flash_rope = nullptr;
    CUfunction row_flash = nullptr;
    CUfunction flash_16 = nullptr, flash_32 = nullptr;
    CUfunction softmax = nullptr;
    tfcuda::DeviceWeights weights;
    Pacer pacer;
    std::array<CUfunction, size_t(Kernel::Count)> kernels{};
    std::array<uint8_t*, Slots> buffers{};
    std::array<size_t, Slots> capacity{};
    std::array<int, 4> last_shape{};
    bool warmed = false;
    int capture_failures = 0;
    bool dense_attention_supported = true;
    uint8_t* attention_workspace = nullptr;
    size_t attention_capacity = 0;
    static constexpr uint64_t graph_key = 1;

    void* buffer(Ref r) const { return r.slot == Weights ? weights.ptr_at(r.off) : buffers[r.slot]+r.off; }

    size_t dense_attention_size(int queries, int keys, int heads, int d) const {
        const size_t count = size_t(queries) * keys * heads;
        // Bound the temporary score matrix. Larger contexts keep streaming tiles.
        if (schedule.fp32) return count <= 16 * 1024 * 1024 ? count : 0;
        if (!softmax || keys < 128 || keys % 8 || d / heads % 8) return 0;
        return count <= 2 * 1024 * 1024 ? count : 0;
    }

    // FP32 probabilities replace their scores. Half ones follow them.
    size_t score_bytes() const { return sizeof(float) + (schedule.fp32 ? 0 : sizeof(uint16_t)); }

    bool dense_attention(Params p, std::initializer_list<Ref> args) {
        const size_t count = dense_attention_size(p.seq, p.keys, p.heads, p.d);
        if (!count || count * score_bytes() > attention_capacity) return false;
        const int width = p.d / p.heads;
        const auto type = projection_type();
        auto* scores = reinterpret_cast<float*>(attention_workspace);
        void* probs = schedule.fp32 ? scores : scores + count;
        const auto& refs = args.begin();
        const Ref values = refs[1].bytes(p.d * schedule.projection_bytes());
        constexpr auto epilogue = CUBLASLT_EPILOGUE_DEFAULT;
        if (!tfcuda::lt_gemm(ctx, p.seq, p.keys, width, false, true,
                type, buffer(refs[0]), p.q_stride, type, buffer(refs[1]), p.kv_stride,
                CUDA_R_32F, scores, p.keys, 1.0f / std::sqrt(float(width)), 0.0f,
                epilogue, nullptr, CUDA_R_32F, p.heads, width, width, int64_t(p.seq) * p.keys)) {
            dense_attention_supported = false;
            return false;
        }
        void* launch_args[] = {&scores, &probs, &p.keys};
        if (!tfcuda::launch_kernel(ctx, softmax, p.seq * p.heads, 1, 1, 32, 1, 1, 0, launch_args))
            throw std::runtime_error(ctx.last_error);
        if (!tfcuda::lt_gemm(ctx, p.seq, width, p.keys, false, false,
                type, probs, p.keys, type, buffer(values), p.kv_stride,
                type, buffer(refs[3]), p.d, 1.0f, 0.0f, epilogue, nullptr, CUDA_R_32F,
                p.heads, int64_t(p.seq) * p.keys, width, width)) {
            dense_attention_supported = false;
            return false;
        }
        return true;
    }

    void release() {
        reset_graph();
        for (auto& ptr : buffers) if (ptr) cudaFree(std::exchange(ptr, nullptr));
        capacity.fill(0);
        if (attention_workspace) cudaFree(std::exchange(attention_workspace, nullptr));
        attention_capacity = 0;
    }

    void reset_graph() {
        tfcuda::graph_clear(ctx);
        warmed = false;
        capture_failures = 0;
    }

    bool capture(InputShape s, int dtype) {
        tfcuda::GraphCaptureGuard capture(ctx);
        if (!capture.begin()) return false;
        try {
            schedule.forward(*this, s, dtype);
        } catch (const std::runtime_error&) {
            return false;
        }
        return capture.end(graph_key);
    }

    void forward(InputShape s, int dtype) {
        if (pacer.enabled || capture_failures == tfcuda::kCaptureTries) {
            schedule.forward(*this, s, dtype);
            return;
        }
        if (!warmed) {
            schedule.forward(*this, s, dtype);
            sync();
            warmed = true;
            return;
        }
        const bool dense = dense_attention_supported;
        if (!tfcuda::graph_has(ctx, graph_key) && !capture(s, dtype)) {
            ++capture_failures;
            dense_attention_supported = dense;  // a product of a lost capture fails on any shape
            schedule.forward(*this, s, dtype);
            return;
        }
        if (!tfcuda::graph_launch(ctx, graph_key)) throw std::runtime_error(ctx.last_error);
    }

    void sync() { check(cudaStreamSynchronize(ctx.stream), "synchronize TabICL CUDA stream"); }

    static void check(cudaError_t status, const char* action) {
        if (status != cudaSuccess)
            throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
    }
};

} // namespace

extern "C" {

const char* tf_tabicl_last_error() { return last_error.c_str(); }

void* tf_tabicl_create(const char* path, const char* shader, int device) {
    ClearCudaError clear;
    try {
        last_error.clear();
        if (!path || !*path) throw std::runtime_error("Missing TabICL weight path");
        auto engine = std::make_unique<CudaEngine>();
        engine->init(path, shader, device);
        return engine.release();
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

uint64_t tf_tabicl_fp32_calls(void* handle) {
    return handle ? static_cast<CudaEngine*>(handle)->fp32_completions.load() : 0;
}

void tf_tabicl_destroy(void* handle) {
    ClearCudaError clear;
    delete static_cast<CudaEngine*>(handle);
}

int tf_tabicl_reserve(void* handle, int train, int test, int features, int interactive) {
    ClearCudaError clear;
    try {
        last_error.clear();
        if (!handle || train <= 0 || test <= 0 || features <= 0 ||
            train > std::numeric_limits<int>::max() - test)
            throw std::runtime_error("Invalid TabICL table shape");
        auto& engine = *static_cast<CudaEngine*>(handle);
        std::lock_guard<std::mutex> lock(engine.mutex);
        return int(engine.reserve({train, test, features}, interactive != 0));
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}

int tf_tabicl_predict(void* handle, const float* x, const void* y, int train, int test,
                      int features, int dtype, int interactive, float* out) {
    ClearCudaError clear;
    try {
        last_error.clear();
        if (!handle) throw std::runtime_error("Missing TabICL engine");
        auto& engine = *static_cast<CudaEngine*>(handle);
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

} // extern "C"
