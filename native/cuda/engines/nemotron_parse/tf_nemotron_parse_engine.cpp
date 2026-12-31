// SPDX-License-Identifier: MIT
#include "tf_cuda_core.h"
#include "engines/tf_nemotron_parse_model.h"

#include <memory>
#include <unordered_map>

namespace {
using namespace nemotron;
static thread_local std::string last_error;

struct Table { int vocab, dim; float scale, eps; };
struct Project { int n, k, op; };
struct Keys { int dim, count, chunk, splits; };
enum StepKernel : unsigned { retile, step_embed, step_norm, project, attend, step_head, step_advance, step_kernel_count };
constexpr const char* step_kernel_names[step_kernel_count] = {
    "np_retile", "np_step_embed", "np_step_norm", "np_project", "np_attend", "np_step_head", "np_step_advance",
};

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Cuda {
    static constexpr int query_tile = 128;
    static constexpr int vision_threads = 256;
    static constexpr bool tiled_steps = true;

    struct Buffer {
        uint8_t* data = nullptr;
        Buffer at(size_t n) const { return {data + n}; }
    };

    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    std::unordered_map<std::string, size_t> offsets;
    CUfunction kernels[kernel_count]{}, step_kernels[step_kernel_count]{};
    bool bf_tried = false;
    tfcuda::Bf12Pool bf12;
    std::vector<uint8_t*> buffers;
    bool in_tiles = false; // the decoder's FP16 matrices, instead of in rows
    Buffer embedding_tail{}, arrivals{}, choices{};

    ~Cuda() {
        if (ctx.cu_ctx) cudaSetDevice(ctx.device_id);
        if (ctx.stream) cudaStreamSynchronize(ctx.stream);
        tfcuda::graph_clear(ctx);
        bf12.destroy();
        for (auto buffer : buffers) cudaFree(buffer);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    Config open(const char* path, const char* shader, int device) {
        std::string src = shader && *shader ? shader :
            tfcuda::resolve_shader_path("tf_nemotron_parse_cuda.cuh", "nemotron_parse");
        std::string source;
        check(!src.empty() && tfcuda::read_text_file(src, source), "Cannot read Nemotron Parse CUDA shader");
        check(tfcuda::init_context(ctx, device, 32), ctx.last_error);
        check(ctx.sm_arch >= 80, "Nemotron Parse requires CUDA compute capability 8.0 or higher");

        tfcuda::JsonVal root;
        std::string err;
        check(tfcuda::parse_json_file(std::string(path) + ".json", root, err), err);
        check(root.get_str("format") == "tfw_nemotron_parse", "Wrong Nemotron Parse manifest format");
        const auto& config = root.at("config");
        const auto& table = root.at("offsets");
        check(config.type == tfcuda::JsonVal::J_OBJ && table.type == tfcuda::JsonVal::J_OBJ,
              "Missing manifest configuration or offsets");
        for (const auto& entry : table.oval) {
            check(entry.second->type == tfcuda::JsonVal::J_NUM && entry.second->is_int && entry.second->ival >= 0,
                  "Invalid tensor offset");
            offsets.emplace(entry.first, entry.second->uval);
        }
        auto i = [&](const char* key) {
            const auto& value = config.at(key);
            check(value.type == tfcuda::JsonVal::J_NUM && value.is_int && value.ival >= 0 && value.ival <= 1000000,
                  std::string("Invalid geometry field ") + key);
            return int(value.ival);
        };

        CUmodule mod = tfcuda::compile_or_load_module(ctx, "tf_nemotron_parse", source);
        check(mod != nullptr, ctx.last_error);
        for (unsigned k = 0; k < kernel_count; ++k) {
            kernels[k] = tfcuda::get_kernel(ctx, mod, kernel_names[k]);
            check(kernels[k] != nullptr, ctx.last_error);
        }
        for (unsigned k = 0; k < step_kernel_count; ++k) {
            step_kernels[k] = tfcuda::get_kernel(ctx, mod, step_kernel_names[k]);
            check(step_kernels[k] != nullptr, ctx.last_error);
        }
        check(tfcuda::load_tfw_raw(ctx, path, weights), ctx.last_error);
        return {i("height"), i("width"), i("patch"), i("cls"), i("vision_dim"),
                i("vision_ffn"), i("vision_layers"), i("dim"), i("ffn"), i("layers"),
                i("heads"), i("vocab"), i("max_context"), i("eos"), i("start"), i("summary")};
    }

    size_t require(const std::string& name, size_t n) {
        std::string missing;
        size_t off = tfcuda::tfw_require(offsets, name, missing);
        check(missing.empty(), "Missing tensor " + name);
        check(off % 256 == 0 && weights.range_ok(off, n), "Invalid tensor span for " + name);
        return off;
    }

    Buffer allocate(size_t n, bool = false) {
        uint8_t*& buffer = buffers.emplace_back(nullptr);
        cuda_check(cudaMalloc(&buffer, n));
        return {buffer};
    }

    Buffer weight(size_t off) { return {weights.ptr_at(off)}; }

    void upload(Buffer buf, const void* src, size_t n) {
        cuda_check(cudaMemcpyAsync(buf.data, src, n, cudaMemcpyHostToDevice, ctx.stream));
    }
    void download(Buffer buf, void* dest, size_t n) {
        if (n) {
            cuda_check(cudaMemcpyAsync(dest, buf.data, n, cudaMemcpyDeviceToHost, ctx.stream));
            finish();
        }
    }
    void clear(Buffer buf, size_t n) {
        cuda_check(cudaMemsetAsync(buf.data, 0, n, ctx.stream));
    }
    void finish() { cuda_check(cudaStreamSynchronize(ctx.stream)); }
    void yield() {}
    void flush_tuning() { tfcuda::flush_autotune_cache(ctx); }

    template<class P> static void* argument(P& value) { return &value; }
    static void* argument(Buffer& buffer) { return &buffer.data; }

    template<class... Args>
    void launch(CUfunction kernel, unsigned gx, unsigned gy, unsigned tx, Args... args) {
        void* argv[] = {argument(args)...};
        check(tfcuda::launch_kernel(ctx, kernel, gx, gy, 1, tx, 1, 1, 0, argv), ctx.last_error);
    }
    template<class... Args>
    void run(Kernel k, unsigned gx, unsigned gy, unsigned tx, Args... args) { launch(kernels[k], gx, gy, tx, args...); }

    // Puts the decoder's matrices in the layout that decoding in this format reads: tiles for FP16 when the kernels take the
    // geometry, else rows. The layers of the encoder are free as scratch.
    void arrange(Model<Cuda>& m, int format) {
        const Config& c = m.c;
        const size_t scratch = size_t(c.sequence()) * 3 * c.vision_dim * 4;
        const bool tiles = format == 0 && c.dim % 256 == 0 && c.ffn % 256 == 0 && scratch >= size_t(32) * std::max(c.dim, c.ffn);
        if (tiles && !arrivals.data) {
            embedding_tail = allocate(size_t(16) * c.dim * 2);
            choices = allocate(size_t(div_up(c.vocab, 16)) * 8);
            arrivals = allocate(size_t(c.heads) * 4);
        }
        if (tiles) clear(arrivals, size_t(c.heads) * 4);
        if (tiles == in_tiles) return;
        for (const Linear* w : m.quant_matrices())
            cuda_check(tfcuda::retile_in_place(ctx, step_kernels[retile], weights.ptr_at(w->w), embedding_tail.data, w->n, w->k, tiles, m.qkv.data, scratch));
        in_tiles = tiles;
    }

    // Queues a step on matrices in tiles; false if they are in rows. Without `token` the prompt goes on after it.
    bool step(Model<Cuda>& m, bool token) {
        if (!in_tiles) return false;
        const Config& c = m.c;
        const int d = c.dim, n = c.encoded();
        auto normalize = [&](const LayerNorm& ln) {
            launch(step_kernels[step_norm], 1, 1, 128, m.state, m.x, m.weight(ln.w), m.weight(ln.b), m.xn, Norm{1, d, 0, 0, 1e-5f});
        };
        auto multiply = [&](const Linear& w, Buffer in, Buffer out, int op, Buffer kv = {}) {
            launch(step_kernels[project], div_up(w.n, 16), 1, w.k / 8, m.state, in, m.weight(w.w), m.weight(w.b), out, kv, Project{w.n, w.k, op});
        };
        auto look = [&](Buffer kv, int count, int most) {
            const int splits = int(div_up(most, 256)), chunk = count ? int(div_up(count, splits)) : 256;
            launch(step_kernels[attend], splits, c.heads, 256, m.state, m.q, kv, m.partial, arrivals, m.xn, Keys{d, count, chunk, splits});
        };
        launch(step_kernels[step_embed], 1, 1, 128, m.state, m.prompt, m.weight(m.embedding.w), embedding_tail, m.weight(m.emb_norm.w),
               m.weight(m.emb_norm.b), m.seen, m.x, Table{c.vocab, d, std::sqrt(float(d)), 1e-5f});
        for (int i = 0; i < c.layers; ++i) {
            const TextLayer& layer = m.text[i];
            Buffer self = m.self_cache.at(size_t(i) * m.capacity * 2 * d * 2), cross = m.cross_cache.at(size_t(i) * n * 2 * d * 2);
            normalize(layer.ln1);
            multiply(layer.qkv, m.xn, m.q, 3, self);
            look(self, 0, m.capacity);
            multiply(layer.self_out, m.xn, m.x, 1);
            normalize(layer.ln2);
            multiply(layer.cross_q, m.xn, m.q, 0);
            look(cross, n, n);
            multiply(layer.cross_out, m.xn, m.x, 1);
            normalize(layer.ln3);
            multiply(layer.up, m.xn, m.f, 2);
            multiply(layer.down, m.f, m.x, 1);
        }
        if (token) {
            normalize(m.final_norm);
            launch(step_kernels[step_head], div_up(c.vocab, 16), 1, d / 8, m.state, m.xn, m.weight(m.embedding.w), embedding_tail,
                   m.seen, m.logits, choices, Project{c.vocab, d, 0});
        }
        launch(step_kernels[step_advance], 1, 1, 512, m.state, choices, m.tokens, Sample{c.vocab});
        return true;
    }

    void gemm(Buffer a, Buffer w, Buffer y, int rows, int n, int k, bool f32) {
        check(tfcuda::lt_gemm_nt(ctx, rows, n, k, CUDA_R_16F, a.data, CUDA_R_16F,
                                 w.data, f32 ? CUDA_R_32F : CUDA_R_16F, y.data), ctx.last_error);
    }

    void prepare_bf12(const std::vector<Linear*>& matrices) {
        if (bf_tried) return;
        bf_tried = true;
        std::vector<tfcuda::Bf12Spec> specs;
        for (auto m : matrices) specs.push_back({m->w, m->n, m->k});
        if (!bf12.build(ctx, kernels[pack_bf12], weights, specs)) return;
        for (size_t i = 0; i < matrices.size() && i < bf12.mats.size(); ++i)
            if (bf12.mats[i].valid) matrices[i]->bf = int(i);
    }

    void bf_buffers(int i, Buffer& a, Buffer& b, Buffer& ep, Buffer& ec, Buffer& ev, int& escapes) {
        const auto& m = bf12.mats[i];
        a = {bf12.d_hi8 + m.hi8_off};
        b = {bf12.d_lo4 + m.lo4_off};
        ep = {bf12.d_esc_ptr + m.esc_ptr_off};
        ec = {bf12.d_esc_col + m.esc_col_off};
        ev = {bf12.d_esc_val + m.esc_val_off};
        escapes = m.n_esc;
    }

    void resize(Buffer& b, size_t bytes, bool shared = false) {
        Buffer next = allocate(bytes, shared);
        const auto old = std::find(buffers.begin(), buffers.end(), b.data);
        if (old != buffers.end()) {
            cuda_check(cudaFree(*old));
            buffers.erase(old);
        }
        b = next;
    }

    void reset_graphs() { tfcuda::graph_clear(ctx); }
    bool supports_graph() const { return true; }
    template<class Step>
    void replay(int format, Step&& step) {
        uint64_t key = static_cast<uint64_t>(format);
        if (!tfcuda::graph_has(ctx, key)) {
            tfcuda::GraphCaptureGuard capture(ctx);
            check(capture.begin(), ctx.last_error);
            step();
            check(capture.end(key), ctx.last_error);
        }
        check(tfcuda::graph_launch(ctx, key), ctx.last_error);
    }
};

struct Engine : Cuda {
    std::unique_ptr<Model<Cuda>> model;
};

template<class Call>
int invoke(void* ptr, Call&& call) {
    if (!ptr) {
        last_error = "Invalid Nemotron Parse handle";
        return -1;
    }
    auto* eng = static_cast<Engine*>(ptr);
    TFCUDA_GUARD_CALL(eng, last_error, -1)
    try {
        return call(*eng->model);
    } catch (const std::exception& e) {
        last_error = e.what();
        cudaStreamSynchronize(eng->ctx.stream);
        return -1;
    }
}
}  // namespace

extern "C" {

const char* tf_np_last_error() { return last_error.c_str(); }

void* tf_np_create(const char* tfw, const char* shader, int context, int device) {
    try {
        check(tfw && *tfw, "Missing Nemotron Parse weights path");
        auto eng = std::make_unique<Engine>();
        Config config = eng->open(tfw, shader, device);
        eng->model = std::make_unique<Model<Cuda>>(*eng, config, context);
        eng->model->bind_weights();
        eng->model->allocate();
        return eng.release();
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

void tf_np_destroy(void* engine) { delete static_cast<Engine*>(engine); }

int tf_np_encode(void* engine, const float* image, float* out, int interactive) {
    return invoke(engine, [&](Model<Cuda>& model) {
        check(image != nullptr, "Missing page pixels");
        model.encode_page(image, out, interactive != 0);
        return 0;
    });
}

int tf_np_decode(void* engine, const int* ids, int prefix, int count, float penalty,
                 int format, int interactive, int graph, int force_eos, int* out, float* logits) {
    return invoke(engine, [&](Model<Cuda>& model) {
        return model.decode(ids, prefix, count, penalty, format, interactive != 0,
                            graph != 0, force_eos != 0, out, logits);
    });
}

}  // extern "C"
