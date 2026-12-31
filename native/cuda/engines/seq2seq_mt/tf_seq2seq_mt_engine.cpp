// SPDX-License-Identifier: MIT
#include "tf_cuda_core.h"
#include "engines/tf_seq2seq_mt_model.h"

#include <memory>
#include <sys/stat.h>

namespace {
using namespace tfmt;
thread_local std::string last_error;

class Manifest {
    tfcuda::JsonVal root;

    static size_t uint_value(const tfcuda::JsonVal& value, const std::string& field) {
        if (value.type != tfcuda::JsonVal::J_NUM || !value.is_int_literal || !value.has_u64)
            throw std::runtime_error("Expected unsigned integer for " + field);
        return value.uval;
    }

public:
    explicit Manifest(const std::string& path) {
        std::string error;
        if (!tfcuda::parse_json_file(path, root, error)) throw std::runtime_error(error);
        if (root.at("tensors").type != tfcuda::JsonVal::J_OBJ || root.has("offsets"))
            throw std::runtime_error("Expected a single seq2seq_mt tensors table");
    }
    std::string string(const char* field) const { return root.at(field).as_str(); }
    size_t integer(const char* field) const { return uint_value(root.at(field), field); }
    bool boolean(const char* field) const {
        const auto& value = root.at(field);
        if (value.type != tfcuda::JsonVal::J_BOOL)
            throw std::runtime_error(std::string("Expected boolean for ") + field);
        return value.bval;
    }
    float number(const char* field) const { return root.at(field).as_float(); }
    size_t tensor_count() const { return root.at("tensors").oval.size(); }
    std::pair<size_t, size_t> span(const std::string& name) const {
        const auto& entry = root.at("tensors").at(name);
        return {uint_value(entry.at("offset"), name), uint_value(entry.at("nbytes"), name)};
    }
};

size_t size_of(const std::string& path) {
    struct stat status {};
    if (stat(path.c_str(), &status) != 0 || !S_ISREG(status.st_mode) || status.st_size <= 0)
        throw std::runtime_error("Cannot read seq2seq_mt .tfw file");
    return size_t(status.st_size);
}

void check(cudaError_t status, const char* message) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(status));
}

constexpr int fused_head_rows = 64; // vocabulary entries that one block of the fused head scores

class Engine {
    tfcuda::DeviceWeights weights;
    struct PackedMatrix {
        uint8_t* data = nullptr;
        std::array<size_t, 5> offsets{};
    };
    std::vector<PackedMatrix> bf12;
    std::array<void*, SlotCount> buffers{};
    std::array<size_t, SlotCount> capacities{};
    std::array<CUfunction, OpCount> kernels{};
    CUfunction attend = nullptr;
    CUfunction project_d = nullptr, project_ff = nullptr, pick = nullptr; // FP16 decoders of common widths
    unsigned* arrivals = nullptr; // finished blocks per head and of the vocabulary, zero between launches
    struct Span { cudaEvent_t start = nullptr, end = nullptr; } spans[2]; // of the last batches of steps
    int batches = 0;
    State* host_state = nullptr;
    Model model;
    int graph_replays = 0, gemms = 0;
    double longest_ms = 0;

    void* ptr(Ref ref) const {
        if (ref.slot >= BfHi) {
            const auto& packed = bf12[ref.off];
            return packed.data + packed.offsets[ref.slot - BfHi];
        }
        void* base = ref.slot == Weight ? weights.d_ptr : buffers[ref.slot];
        return static_cast<unsigned char*>(base) + ref.off;
    }

    void pack_bf12(Linear& linear, int n, int k) {
        const auto* source = static_cast<const uint16_t*>(ptr(w(linear.weight)));
        const size_t count = size_t(n) * k, cap = bf12_escape_limit(n, k);
        std::vector<uint16_t> chunk(std::min<size_t>(count, 65536));
        size_t escapes = 0;
        auto read = [&](size_t offset) {
            const size_t size = std::min(chunk.size(), count - offset);
            check(cudaMemcpy(chunk.data(), source + offset, size * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                  "Could not read seq2seq_mt BF12 weights");
            return size;
        };
        for (size_t offset = 0; offset < count; offset += chunk.size()) {
            const auto size = read(offset);
            escapes += std::count_if(chunk.begin(), chunk.begin() + size, bf12_escape);
            if (escapes > cap) return;
        }

        const size_t index = bf12.size();
        auto& packed = bf12.emplace_back();
        auto& offsets = packed.offsets;
        offsets[1] = count;
        offsets[2] = count + count / 2;
        size_t bytes = offsets[2];
        std::vector<int> row_ptr;
        std::vector<uint16_t> cols, values;
        if (escapes) {
            row_ptr.resize(size_t(n) + 1);
            cols.reserve(escapes);
            values.reserve(escapes);
            offsets[3] = bytes + row_ptr.size() * sizeof(int);
            offsets[4] = offsets[3] + escapes * sizeof(uint16_t);
            bytes = offsets[4] + escapes * sizeof(uint16_t);
        }
        check(cudaMalloc(&packed.data, bytes), "Could not allocate seq2seq_mt BF12 weights");
        auto copy = [&](size_t offset, const void* data, size_t size) {
            check(tfcuda::upload(ctx, packed.data + offset, data, size),
                  "Could not upload seq2seq_mt BF12 weights");
        };
        std::vector<uint8_t> hi(chunk.size()), lo(chunk.size() / 2);
        for (size_t offset = 0; offset < count; offset += chunk.size()) {
            const auto size = read(offset);
            for (size_t j = 0; j < size; ++j) {
                uint16_t bits = chunk[j];
                if (bf12_escape(bits)) {
                    ++row_ptr[(offset + j) / k + 1];
                    cols.push_back((offset + j) % k);
                    values.push_back(bits);
                    bits = 0x8000u;
                }
                hi[j] = ((bits & 0x8000u) >> 8) | ((bits >> 7) & 127u);
                const uint8_t nibble = (bits >> 3) & 15u;
                if (j % 2 == 0) lo[j / 2] = nibble;
                else lo[j / 2] |= nibble << 4;
            }
            copy(offset, hi.data(), size);
            copy(offsets[1] + offset / 2, lo.data(), size / 2);
        }
        if (escapes) {
            for (size_t i = 1; i < row_ptr.size(); ++i) row_ptr[i] += row_ptr[i - 1];
            copy(offsets[2], row_ptr.data(), row_ptr.size() * sizeof(int));
            copy(offsets[3], cols.data(), cols.size() * sizeof(uint16_t));
            copy(offsets[4], values.data(), values.size() * sizeof(uint16_t));
            linear.row_ptr = {BfRows, index};
            linear.cols = {BfCols, index};
            linear.values = {BfValues, index};
            linear.escapes = true;
        }
        linear.hi = {BfHi, index};
        linear.lo = {BfLo, index};
        linear.bf12 = true;
    }

    // Eight-byte loads per lane that a fused kernel keeps in flight for a row of k weights.
    static int row_loads(int k) { return k % 2048 == 0 ? 16 : k % 1024 == 0 ? 8 : k % 512 == 0 ? 4 : 0; }

    CUfunction kernel(CUmodule module, const std::string& name) {
        CUfunction function = tfcuda::get_kernel(ctx, module, name.c_str());
        if (!function) throw std::runtime_error(ctx.last_error);
        return function;
    }

    void ensure_buffers(State s) { ensure(buffer_sizes(model, s)); }

public:
    // Growing a slot frees the old allocation, so every captured graph is dropped.
    void ensure(const std::array<size_t, SlotCount>& sizes) {
        for (size_t i = Source; i < sizes.size(); ++i) {
            if (capacities[i] >= sizes[i]) continue;
            void* allocation = nullptr;
            check(cudaMalloc(&allocation, sizes[i]), "Could not allocate seq2seq_mt GPU buffer");
            tfcuda::graph_clear(ctx);
            if (buffers[i]) cudaFree(buffers[i]);
            buffers[i] = allocation;
            capacities[i] = sizes[i];
        }
    }

    void write(Slot slot, const void* data, size_t bytes) { upload(slot, data, bytes); }
    void read(Slot slot, void* data, size_t bytes) {
        check(cudaMemcpyAsync(data, buffers[slot], bytes, cudaMemcpyDeviceToHost, ctx.stream),
              "seq2seq_mt readback failed");
        sync();
    }
    void finish() { sync(); }

private:
    void upload(Slot slot, const void* data, size_t bytes) {
        check(cudaMemcpyAsync(buffers[slot], data, bytes, cudaMemcpyHostToDevice, ctx.stream),
              "seq2seq_mt input upload failed");
    }

    void sync() {
        check(cudaStreamSynchronize(ctx.stream), "seq2seq_mt execution failed");
    }

    // Queues a decoder step and the copy of the state after it.
    void batch(Forward<Engine>& forward, State state) {
        // Captured parameters include cache strides and the address of every scratch buffer.
        // Position, EOS and selected tokens are read from device state on each graph replay.
        uint64_t key = (uint64_t(state.source_len) << 32) | uint64_t(state.prefix_len + state.limit - 1);
        if (!tfcuda::graph_has(ctx, key)) {
            tfcuda::graph_evict_if_over(ctx, 7);
            tfcuda::GraphCaptureGuard capture(ctx);
            if (capture.begin()) {
                step(forward, state);
                capture.end(key);
            }
        }
        Span& span = spans[batches % 2];
        if (batches >= 2) note_duration(span);
        ++batches;
        check(cudaEventRecord(span.start, ctx.stream), "Could not record decode start");
        if (tfcuda::graph_has(ctx, key)) {
            if (!tfcuda::graph_launch(ctx, key)) throw std::runtime_error(ctx.last_error);
            ++graph_replays;
        } else {
            step(forward, state);
        }
        check(cudaEventRecord(span.end, ctx.stream), "Could not record decode end");
        check(cudaMemcpyAsync(host_state, buffers[Control], sizeof(State), cudaMemcpyDeviceToHost, ctx.stream),
              "seq2seq_mt EOS state readback failed");
    }

    void note_duration(const Span& span) {
        float duration = 0;
        check(cudaEventElapsedTime(&duration, span.start, span.end), "Could not time decode batch");
        longest_ms = std::max(longest_ms, double(duration));
    }

public:
    tfcuda::Context ctx;

    int bf12_matrix_count() const { return int(bf12.size()); }

    ~Engine() {
        if (ctx.stream) {
            cudaSetDevice(ctx.device_id);
            cudaStreamSynchronize(ctx.stream);
        }
        tfcuda::graph_clear(ctx);
        for (void* buf : buffers) if (buf) cudaFree(buf);
        for (const auto& packed : bf12) if (packed.data) cudaFree(packed.data);
        if (arrivals) cudaFree(arrivals);
        if (host_state) cudaFreeHost(host_state);
        for (Span& span : spans) {
            if (span.start) cudaEventDestroy(span.start);
            if (span.end) cudaEventDestroy(span.end);
        }
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    void init(const char* path, const char* shader) {
        const size_t size = size_of(path);
        tfcuda::DeviceWeights span;
        span.size_bytes = size;
        model = read_model(Manifest(std::string(path) + ".json"), size,
                           [&](size_t off, size_t bytes) { return span.range_ok(off, bytes); });
        std::string file = shader && *shader ? shader
            : tfcuda::resolve_shader_path("tf_seq2seq_mt.cu", "seq2seq_mt");
        std::string source;
        if (!tfcuda::read_text_file(file, source))
            throw std::runtime_error("Cannot read tf_seq2seq_mt.cu");
        if (!tfcuda::init_context(ctx) || !tfcuda::load_tfw_raw(ctx, path, weights))
            throw std::runtime_error(ctx.last_error);
        if (weights.size_bytes != size) throw std::runtime_error("seq2seq_mt weight file changed during load");
        if (model.quant == Bf12)
            model.pack_decoder([&](Linear& linear, int n, int k) { pack_bf12(linear, n, k); });
        CUmodule module = tfcuda::compile_or_load_module(ctx, "tf_seq2seq_mt", source);
        if (!module) throw std::runtime_error(ctx.last_error);
        for (size_t i = 0; i < OpCount; ++i) {
            if (i == GemmFallback || i == DecoderAttention) continue; // not in the CUDA module
            kernels[i] = kernel(module, kernel_names[i]);
        }
        attend = kernel(module, "mt_attend_" + std::to_string(attention_columns(model)));
        const int d_loads = row_loads(model.d), ff_loads = row_loads(model.dec_ff);
        if (model.quant == Fp16 && d_loads && ff_loads) {
            project_d = kernel(module, "mt_project_" + std::to_string(d_loads));
            project_ff = kernel(module, "mt_project_" + std::to_string(ff_loads));
            pick = kernel(module, "mt_pick_" + std::to_string(d_loads));
        }
        const size_t arrival_bytes = (model.dec_heads + 1) * sizeof(unsigned);
        check(cudaMalloc(&arrivals, arrival_bytes), "Could not allocate seq2seq_mt arrival counters");
        check(cudaMemsetAsync(arrivals, 0, arrival_bytes, ctx.stream), "Could not clear seq2seq_mt arrival counters");
        check(cudaMallocHost(reinterpret_cast<void**>(&host_state), sizeof(State)),
              "Could not allocate seq2seq_mt pinned state");
        for (Span& span : spans) {
            check(cudaEventCreate(&span.start), "Could not create CUDA timing event");
            check(cudaEventCreate(&span.end), "Could not create CUDA timing event");
        }
    }

    void launch(Op op, int groups, int threads, Params p, std::initializer_list<Ref> args,
                size_t shared_bytes = 0) {
        std::array<void*, 10> values{};
        std::array<void*, 11> parameters{};
        size_t i = 0;
        for (Ref ref : args) {
            values[i] = ptr(ref);
            parameters[i] = &values[i];
            ++i;
        }
        parameters[i] = &p;
        if ((op == Gemv || op == Head) && p.k >= 512) shared_bytes = size_t(p.k) * sizeof(uint16_t);
        if (!tfcuda::launch_kernel(ctx, kernels[op], groups, 1, 1, threads, 1, 1, shared_bytes, parameters.data()))
            throw std::runtime_error(ctx.last_error);
    }

    void encoder_attention(Params p) {
        // Short sources get more parallelism from one CTA per query and head.
        if (ctx.sm_arch >= 70 && p.rows >= 128) {
            const int tiles = (p.rows + 15) / 16, pitch = (p.d / p.heads + 15) / 16 * 16;
            const size_t bytes = 16 * pitch * (3 * sizeof(uint16_t) + sizeof(float)) +
                                 16 * 16 * (2 * sizeof(float) + 2 * sizeof(uint16_t));
            launch(EncoderFlash, tiles * p.heads, 32, p, {{Qkv}, {Source}, {Attended}}, bytes);
        } else {
            launch(EncoderAttention, p.rows * p.heads, 128, p, {{Qkv}, {Source}, {Attended}});
        }
    }

    template<size_t N>
    void launch(CUfunction function, int blocks, int threads, Params p, std::array<void*, N> args,
                size_t shared_bytes = 0) {
        std::array<void*, N + 1> parameters;
        for (size_t i = 0; i < N; ++i) parameters[i] = &args[i];
        parameters[N] = &p;
        if (!tfcuda::launch_kernel(ctx, function, blocks, 1, 1, threads, 1, 1, shared_bytes, parameters.data()))
            throw std::runtime_error(ctx.last_error);
    }

    void decode_attention(Params p, Ref cache) {
        p.parts = (p.capacity + attention_keys - 1) / attention_keys;
        launch<7>(attend, p.heads * p.parts, 256, p,
                  {ptr({Qkv}), ptr(cache), ptr({Source}), ptr({Control}), ptr({Attended}),
                   ptr({AttentionParts}), arrivals});
    }

    // Forward::step for the kernels that fold norms, residuals and cache writes into the products.
    void fused_step(const State& state, bool prefill) {
        const int d = model.d, self_capacity = state.prefix_len + state.limit - 1;
        void *x = ptr({X}), *kept = ptr({Normalized});
        Params p;
        p.rows = 1;
        p.d = d;
        p.eps = model.eps;
        p.heads = model.dec_heads;
        auto embedding = p;
        embedding.pad = model.pad;
        embedding.mode = model.pre ? 2 : 1;
        embedding.scale = model.scale;
        launch(Embed, (d + 127) / 128, 128, embedding,
               {w(model.target_embed), w(model.positions), {Source}, {Tokens}, {Control}, {X}});

        const NormWeights* pending = nullptr; // Marian normalizes a residual sum after it is formed
        void* residual = x;
        auto project = [&](const Linear& l, void* input, void* output, int n, int k, Epi epi,
                           const NormWeights* norm = nullptr, void* cache = nullptr) {
            auto q = p;
            q.n = n;
            q.k = k;
            q.epi = epi;
            q.capacity = self_capacity;
            const bool keep = norm && !model.pre;
            launch<10>(k == d ? project_d : project_ff, n / 4, 128, q,
                       {input, ptr(w(l.weight)), ptr(w(l.bias)), norm ? ptr(w(norm->weight)) : nullptr,
                        norm ? ptr(w(norm->bias)) : nullptr, residual, keep ? kept : nullptr, cache,
                        ptr({Control}), output}, size_t(k) * sizeof(uint16_t));
            if (keep) residual = kept;
        };
        auto attention = [&](int mode, int capacity, Ref cache) {
            auto q = p;
            q.mode = mode;
            q.capacity = capacity;
            q.pad = model.pad;
            q.scale = 1.0f / std::sqrt(float(d / q.heads));
            decode_attention(q, cache);
        };
        for (size_t i = 0; i < model.dec.size(); ++i) {
            const auto& layer = model.dec[i];
            const Ref self{SelfCache, i * self_capacity * 2 * d * 2}, cross{CrossCache, i * state.source_len * 2 * d * 2};
            auto before = [&](const NormWeights& own) { return model.pre ? &own : pending; };
            project(layer.qkv, x, ptr({Qkv}), 3 * d, d, Store, before(layer.self_norm), ptr(self));
            attention(0, self_capacity, self);
            project(layer.out, ptr({Attended}), x, d, d, Residual);
            pending = &layer.self_norm;
            project(layer.query, x, ptr({Qkv}), d, d, Store, before(layer.cross_norm));
            attention(1, state.source_len, cross);
            project(layer.cross_out, ptr({Attended}), x, d, d, Residual);
            pending = &layer.cross_norm;
            project(layer.fc1, x, ptr({Ffn}), model.dec_ff, d, model.activation, before(layer.ffn_norm));
            project(layer.fc2, ptr({Ffn}), x, d, model.dec_ff, Residual);
            pending = &layer.ffn_norm;
        }
        if (prefill) {
            launch(Advance, 1, 1, p, {{Control}});
            return;
        }
        const NormWeights& last = model.pre ? model.dec_norm : *pending;
        p.n = model.vocab;
        p.k = d;
        p.pad = model.suppress;
        p.mode = model.eos;
        p.rows = fused_head_rows;
        p.parts = (model.vocab + p.rows - 1) / p.rows;
        launch<10>(pick, p.parts, 128, p,
                   {x, ptr(w(model.head.weight)), ptr(w(model.head.bias)), ptr(w(last.weight)), ptr(w(last.bias)),
                    ptr({Control}), ptr({Candidates}), ptr({Tokens}), ptr({Logits}), arrivals + model.dec_heads},
                   size_t(d) * sizeof(uint16_t));
    }

    void step(Forward<Engine>& forward, const State& state, bool prefill = false) {
        if (pick) fused_step(state, prefill);
        else forward.step(prefill);
    }

    void gemm(const Linear& l, Ref x, Ref y, Params p) {
        if (!tfcuda::lt_gemm_nt(ctx, p.rows, p.n, p.k, CUDA_R_16F, ptr(x),
                                CUDA_R_16F, ptr(w(l.weight)), CUDA_R_32F, ptr({Projection})))
            throw std::runtime_error(ctx.last_error);
        ++gemms;
        launch(ApplyEpi, (p.rows * p.n + 127) / 128, 128, p, {{Projection}, w(l.bias), y});
    }

    // FP32 logits without the bias; the scoring kernel adds it.
    bool logits(const Linear& l, Ref x, Ref y, Params p) {
        if (!tfcuda::lt_gemm_nt(ctx, p.rows, p.n, p.k, CUDA_R_16F, ptr(x),
                                CUDA_R_16F, ptr(w(l.weight)), CUDA_R_32F, ptr(y)))
            throw std::runtime_error(ctx.last_error);
        ++gemms;
        return false;
    }

    int translate_beams(const BeamRequest& r, double* stats) {
        graph_replays = gemms = 0;
        longest_ms = 0;
        double times[2];
        const int steps = tfmt::translate_beams(*this, model, r, times);
        if (stats) {
            stats[0] = times[0];
            stats[1] = times[1];
            stats[2] = longest_ms;
            stats[3] = gemms;
            stats[4] = graph_replays;
            stats[5] = steps;
        }
        return 0;
    }

    void discard() {
        if (ctx.stream) cudaStreamSynchronize(ctx.stream);
    }

    int translate(const Request& r) {
        State initial = validate_request(model, r);
        ensure_buffers(initial);
        auto source = source_tokens(model, r);
        upload(Source, source.data(), source.size() * sizeof(SourceToken));
        upload(Control, &initial, sizeof(State));
        upload(Tokens, r.prefix_len ? r.prefix : &model.start, initial.prefix_len * sizeof(int));

        graph_replays = gemms = 0;
        longest_ms = 0;
        Forward<Engine> forward(*this, model, initial);
        auto start = Clock::now();
        forward.encode();
        sync();
        auto encoded = Clock::now();
        for (int i = 1; i < initial.prefix_len; ++i) step(forward, initial, true);
        batches = 0;
        check(tfcuda::run_batches(ctx, r.limit, [&] {
            batch(forward, initial);
            return cudaSuccess;
        }, [&] { return host_state->done != 0; }), "seq2seq_mt decode failed");
        for (int i = 0; i < std::min(batches, 2); ++i) note_duration(spans[i]);
        auto decoded = Clock::now();
        int count = host_state->count;
        check(cudaMemcpyAsync(r.output, ptr({Tokens, size_t(initial.prefix_len) * sizeof(int)}),
                              count * sizeof(int), cudaMemcpyDeviceToHost, ctx.stream),
              "seq2seq_mt token readback failed");
        if (r.logits) check(cudaMemcpyAsync(r.logits, ptr({Logits}), size_t(count) * model.vocab * sizeof(float),
                                           cudaMemcpyDeviceToHost, ctx.stream), "seq2seq_mt logits readback failed");
        sync();
        if (r.stats) {
            r.stats[0] = ms(start, encoded);
            r.stats[1] = ms(encoded, decoded);
            r.stats[2] = longest_ms;
            r.stats[3] = gemms;
            r.stats[4] = graph_replays;
        }
        return count;
    }
};
} // namespace

extern "C" {
const char* tf_seq2seq_mt_last_error() { return last_error.c_str(); }
int tf_seq2seq_mt_bf12_matrix_count(void* engine) {
    return engine ? static_cast<Engine*>(engine)->bf12_matrix_count() : 0;
}
void* tf_seq2seq_mt_create(const char* path, const char* shader) {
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
void tf_seq2seq_mt_destroy(void* engine) { delete static_cast<Engine*>(engine); }
int tf_seq2seq_mt_translate(
    void* handle, const int* source, int source_len, int bos, const int* prefix, int prefix_len,
    int limit, int interactive, int* output, int output_cap, double* stats,
    float* logits, size_t logits_cap) {
    last_error.clear();
    if (!handle) { last_error = "Invalid seq2seq_mt handle"; return -1; }
    auto* engine = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(engine, last_error, -1);
    try {
        return engine->translate({source, source_len, bos, prefix, prefix_len, limit,
                                  interactive != 0, output, output_cap, stats, logits, logits_cap});
    } catch (const std::exception& e) {
        engine->discard();
        last_error = e.what();
        return -1;
    }
}
int tf_seq2seq_mt_max_beams() { return max_beams; }
int tf_seq2seq_mt_max_beam_rows() { return max_beam_rows; }
int tf_seq2seq_mt_translate_beams(
    void* handle, const int* sources, const int* source_lens, int batch, int beams, int limit,
    double length_penalty, int early_stopping, int forced_eos, int renormalize, int suppressed,
    int* output, int output_cap, int* output_lens, float* scores, double* stats) {
    last_error.clear();
    if (!handle) { last_error = "Invalid seq2seq_mt handle"; return -1; }
    auto* engine = static_cast<Engine*>(handle);
    TFCUDA_GUARD_CALL(engine, last_error, -1);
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
} // extern "C"
