// SPDX-License-Identifier: MIT
#include "tf_cuda_core.h"
#include "engines/tf_clap_forward.h"
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using namespace clap;
static thread_local std::string last_error;

class CudaEngine {
public:
    // The norm kernel can take the sum, and the patch merge, that come before it.
    static constexpr bool fuses_sums = true;
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    Schedule schedule;

    ~CudaEngine() {
        if (!ctx.cu_ctx) return;
        cudaSetDevice(ctx.device_id);
        if (ev_caller) cudaEventDestroy(ev_caller);
        if (ev_done) cudaEventDestroy(ev_done);
        tfcuda::graph_clear(ctx);
        for (auto* ptr : buffers) if (ptr) cudaFree(ptr);
        if (d_exact) cudaFree(d_exact);
        if (d_pcm) cudaFree(d_pcm);
        if (d_lens) cudaFree(d_lens);
        if (d_mel_fb) cudaFree(d_mel_fb);
        if (d_mel_lo) cudaFree(d_mel_lo);
        if (d_mel_hi) cudaFree(d_mel_hi);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    void init(const char* path, const char* shader, int device) {
        tfcuda::JsonVal manifest;
        std::string error;
        if (!tfcuda::parse_json_file(std::string(path) + ".json", manifest, error))
            throw std::runtime_error(error);
        const auto& tensors = manifest.at("tensors");
        if (manifest.get_str("format") != "tfw_clap" || tensors.type != tfcuda::JsonVal::J_OBJ)
            throw std::runtime_error("Invalid CLAP manifest");

        if (!tfcuda::init_context(ctx, device)) throw std::runtime_error(ctx.last_error);
        if (ctx.sm_arch < 75) throw std::runtime_error("CLAP requires CUDA compute capability 7.5 or newer");
        std::string source = shader && *shader ? shader
            : tfcuda::resolve_shader_path("tf_clap_cuda.cuh", "clap");
        std::string cuda = tfcuda::read_text_file_str(source);
        if (cuda.empty()) throw std::runtime_error("Unable to read tf_clap_cuda.cuh");
        CUmodule mod = tfcuda::compile_or_load_module(ctx, "clap_cuda", cuda, {}, false);
        if (!mod) throw std::runtime_error(ctx.last_error);
        for (size_t i = 0; i < kernel_names.size(); ++i) {
            if (Kernel(i) == Kernel::Merge) continue; // Part of the norm kernel here.
            kernels[i] = tfcuda::get_kernel(ctx, mod, kernel_names[i]);
            if (!kernels[i]) throw std::runtime_error(ctx.last_error);
        }
        fn_pcm_to_mel = tfcuda::get_kernel(ctx, mod, "clap_pcm_to_mel");
        fn_prep_tokens = tfcuda::get_kernel(ctx, mod, "clap_prep_tokens");
        fn_prep_audio = tfcuda::get_kernel(ctx, mod, "clap_prep_audio");
        fn_prep_flags = tfcuda::get_kernel(ctx, mod, "clap_prep_flags");
        fn_cast_f32_to_f16 = tfcuda::get_kernel(ctx, mod, "clap_cast_f32_to_f16");
        fn_cast_f16_to_f32 = tfcuda::get_kernel(ctx, mod, "clap_cast_f16_to_f32");
        fn_norm_w1_768 = tfcuda::get_kernel(ctx, mod, "clap_norm_w1_768");
        const char* exact[] = {"clap_exact_embed", "clap_exact_split", "clap_exact_act", "clap_exact_norm", "clap_exact_attn",
                               "clap_exact_normalize"};
        for (size_t i = 0; i < exact_kernels.size(); ++i) {
            exact_kernels[i] = tfcuda::get_kernel(ctx, mod, exact[i]);
            if (!exact_kernels[i]) throw std::runtime_error(ctx.last_error);
        }
        if (!fn_pcm_to_mel || !fn_prep_tokens || !fn_prep_audio || !fn_prep_flags ||
            !fn_cast_f32_to_f16 || !fn_cast_f16_to_f32 || !fn_norm_w1_768)
            throw std::runtime_error(ctx.last_error);
        check(cudaEventCreateWithFlags(&ev_caller, cudaEventDisableTiming), "create ev_caller");
        check(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming), "create ev_done");
        init_mel_filterbank();
        if (!tfcuda::load_tfw_raw(ctx, path, weights)) throw std::runtime_error(ctx.last_error);

        std::unordered_map<std::string, uint64_t> offsets;
        for (const auto& entry : tensors.oval)
            offsets.emplace(entry.first, entry.second->at("offset").as_u64());
        schedule.bind([&](const std::string& name, size_t bytes) {
            std::string missing;
            uint64_t offset = tfcuda::tfw_require(offsets, name, missing);
            if (!missing.empty()) throw std::runtime_error("Missing CLAP tensor " + name);
            const auto& tensor = tensors.at(name);
            if (!tensor.has("offset") || tensor.at("nbytes").as_u64() != bytes ||
                offset % 256 != 0 || !weights.range_ok(offset, bytes))
                throw std::runtime_error("Invalid CLAP tensor span for " + name);
            return Ref{Weights, size_t(offset)};
        });
        for (size_t s = 0; s < depths.size(); ++s)
            for (int l = 0; l < depths[s]; ++l) halve(schedule.audio_layers[s][l].qkv.b, 3 * (96 << s));
        for (const Layer& layer : schedule.text_layers) halve(layer.qkv.b, 3 * text_dim);
    }

    void run(const void* input, const int* flags, float* out, int batch, int seq,
             bool fusion, bool graph) {
        auto sizes = Schedule::scratch(batch, seq, fusion);
        for (int i = Input; i < Slots; ++i) {
            if (sizes[i] <= capacities[i]) continue;
            uint8_t* fresh = nullptr;
            check(cudaMalloc(&fresh, sizes[i]), "allocate CLAP scratch");
            tfcuda::graph_clear(ctx);
            if (buffers[i]) cudaFree(buffers[i]);
            buffers[i] = fresh;
            capacities[i] = sizes[i];
        }

        auto forward = [&] {
            if (seq) {
                schedule.text(*this, batch, seq);
            } else {
                // HTSAT audio is sensitive to per-tensor dynamic FP8 (cos=0.879 on L4); keep FP16
                // unless explicitly opted in via TF_CLAP_AUDIO_FP8=1.
                const char* af = std::getenv("TF_CLAP_AUDIO_FP8");
                const bool allow_audio_fp8 = af && af[0] == '1';
                tfcuda::ScopedFp8Auto fp8_guard(ctx, allow_audio_fp8);
                schedule.audio(*this, batch, fusion);
            }
        };
        try {
            if (last_stream != nullptr && last_stream != ctx.stream) {
                check(cudaEventRecord(ev_done, last_stream), "record CLAP last_stream");
                check(cudaStreamWaitEvent(ctx.stream, ev_done, 0), "wait CLAP last_stream");
            }
            last_stream = ctx.stream;
            if (seq) {
                check(cudaMemcpyAsync(buffers[Input], input, sizes[Input], cudaMemcpyHostToDevice, ctx.stream),
                      "upload CLAP input");
            } else {
                // The three crops behind the full clip are read only for clips that are fused.
                const size_t clip = sizes[Input] / batch;
                for (int b = 0; b < batch; ++b)
                    check(cudaMemcpyAsync(buffers[Input] + b * clip, static_cast<const uint8_t*>(input) + b * clip,
                                          flags[b] ? clip : clip / 4, cudaMemcpyHostToDevice, ctx.stream),
                          "upload CLAP input");
            }
            if (flags)
                check(cudaMemcpyAsync(buffers[Flags], flags, sizes[Flags], cudaMemcpyHostToDevice, ctx.stream),
                      "upload CLAP flags");
            // Include the fusion branch in audio keys. Text sequence lengths occupy disjoint keys.
            const uint64_t key = (uint64_t(batch) << 16) | (uint64_t(seq) << 1) | uint64_t(fusion);
            replay(graph, key, forward);
            check(cudaMemcpyAsync(out, buffers[Output], sizes[Output], cudaMemcpyDeviceToHost, ctx.stream),
                  "download CLAP output");
            check(cudaStreamSynchronize(ctx.stream), "synchronize CLAP inference");
            tfcuda::flush_autotune_cache(ctx);
        } catch (...) {
            // Complete any queued host-memory transfers before releasing Python's buffers.
            cudaStreamSynchronize(ctx.stream);
            throw;
        }
    }

    void run_pcm(const float* pcm, const int* lengths, int max_len, float* out, int batch, bool graph) {
        auto sizes = Schedule::scratch(batch, 0, false);
        for (int i = Input; i < Slots; ++i) {
            if (sizes[i] <= capacities[i]) continue;
            uint8_t* fresh = nullptr;
            check(cudaMalloc(&fresh, sizes[i]), "allocate CLAP scratch");
            tfcuda::graph_clear(ctx);
            if (buffers[i]) cudaFree(buffers[i]);
            buffers[i] = fresh;
            capacities[i] = sizes[i];
        }
        const size_t pcm_bytes = (size_t)batch * (size_t)max_len * sizeof(float);
        if (pcm_bytes > cap_pcm) {
            float* fresh = nullptr;
            check(cudaMalloc(&fresh, pcm_bytes), "allocate CLAP PCM buffer");
            if (d_pcm) cudaFree(d_pcm);
            d_pcm = fresh;
            cap_pcm = pcm_bytes;
        }
        const size_t len_bytes = (size_t)batch * sizeof(int);
        if (len_bytes > cap_lens) {
            int* fresh = nullptr;
            check(cudaMalloc(&fresh, len_bytes), "allocate CLAP lengths buffer");
            if (d_lens) cudaFree(d_lens);
            d_lens = fresh;
            cap_lens = len_bytes;
        }
        auto forward_audio = [&] {
            const char* af = std::getenv("TF_CLAP_AUDIO_FP8");
            const bool allow_audio_fp8 = af && af[0] == '1';
            tfcuda::ScopedFp8Auto fp8_guard(ctx, allow_audio_fp8);
            schedule.audio(*this, batch, false);
        };
        try {
            if (last_stream != nullptr && last_stream != ctx.stream) {
                check(cudaEventRecord(ev_done, last_stream), "record CLAP last_stream");
                check(cudaStreamWaitEvent(ctx.stream, ev_done, 0), "wait CLAP last_stream");
            }
            last_stream = ctx.stream;
            check(cudaMemcpyAsync(d_pcm, pcm, pcm_bytes, cudaMemcpyHostToDevice, ctx.stream),
                  "upload CLAP PCM");
            check(cudaMemcpyAsync(d_lens, lengths, len_bytes, cudaMemcpyHostToDevice, ctx.stream),
                  "upload CLAP lengths");
            check(cudaMemsetAsync(buffers[Flags], 0, sizes[Flags], ctx.stream),
                  "clear CLAP flags");
            void* out_mel = buffers[Input];
            void* margs[] = {&d_pcm, &d_lens, &d_mel_fb, &d_mel_lo, &d_mel_hi, &out_mel, &max_len};
            if (!tfcuda::launch_kernel(ctx, fn_pcm_to_mel, (unsigned)mel_frames, (unsigned)batch, 1,
                                       256, 1, 1, 0, margs))
                throw std::runtime_error(ctx.last_error);
            const uint64_t key = (uint64_t(batch) << 16);
            replay(graph, key, forward_audio);
            check(cudaMemcpyAsync(out, buffers[Output], sizes[Output], cudaMemcpyDeviceToHost, ctx.stream),
                  "download CLAP output");
            check(cudaStreamSynchronize(ctx.stream), "synchronize CLAP PCM inference");
            tfcuda::flush_autotune_cache(ctx);
        } catch (...) {
            cudaStreamSynchronize(ctx.stream);
            throw;
        }
    }

    // The first pass of a shape runs without a graph and plans its products. The second one records the graph for all later ones, so a
    // batch or a text length that comes once is not computed twice. 64 graphs: batches of 1 to 32 clips, with and without fusion.
    template <class Pass>
    void replay(bool graph, uint64_t key, const Pass& pass) {
        if (graph && !tfcuda::graph_has(ctx, key)) {
            if (planned.insert(key).second) { pass(); return; }
            tfcuda::GraphCaptureGuard capture(ctx);
            if (!capture.begin()) throw std::runtime_error(ctx.last_error);
            pass();
            if (!capture.end(key)) throw std::runtime_error(ctx.last_error);
            tfcuda::graph_evict_if_over(ctx, 64);
        }
        if (!graph) pass();
        else if (!tfcuda::graph_launch(ctx, key)) throw std::runtime_error(ctx.last_error);
    }

    void ensure_scratch(int batch, int seq, bool fusion) {
        auto sizes = Schedule::scratch(batch, seq, fusion);
        for (int i = Input; i < Slots; ++i) {
            if (sizes[i] <= capacities[i]) continue;
            uint8_t* fresh = nullptr;
            check(cudaMalloc(&fresh, sizes[i]), "allocate CLAP scratch");
            tfcuda::graph_clear(ctx);
            if (buffers[i]) cudaFree(buffers[i]);
            buffers[i] = fresh;
            capacities[i] = sizes[i];
        }
    }

    // Tokens of all texts together for which the text half can stay in FP32. It takes 2 to 3 times as long as in FP16,
    // which must stay short next to the clips, and 43 kB of buffers a token.
    static constexpr int exact_rows = 512;

    // Schedule::text with every value in FP32, see clap_exact_split.
    void exact_text(int batch, int seq) {
        constexpr int d = text_dim;
        const int rows = batch * seq;
        const tfcuda::ScopedFp8Auto no_fp8(ctx, false);
        auto* at = reinterpret_cast<float*>(d_exact);
        const auto take = [&](size_t width) { float* p = at; at += exact_rows * width; return p; };
        float *state = take(d), *x = take(d), *hidden = take(4 * d), *qkv = take(3 * d), *high = take(2 * d), *low = take(2 * d);
        const auto launch = [&](Exact op, int blocks, Params p, std::array<const void*, 7> args) {
            void* list[8];
            for (int i = 0; i < 7; ++i) list[i] = &args[i];
            list[7] = &p;
            if (!tfcuda::launch_kernel(ctx, exact_kernels[size_t(op)], blocks, 1, 1, 128, 1, 1, 0, list))
                throw std::runtime_error(ctx.last_error);
        };
        const auto weight = [&](Ref ref) { return static_cast<const void*>(buffer(ref)); };
        const auto product = [&](int m, int n, int k, const float* from, Ref w, float* to, int step = 1) {
            launch(Exact::Split, (m * k + 1023) / 1024, {m, k, step}, {from, high, low});
            for (const float* half : {high, low})
                if (!tfcuda::lt_gemm_nt(ctx, m, n, k, CUDA_R_16F, half, CUDA_R_16F, weight(w), CUDA_R_32F, to, 1.0f, half == low ? 1.0f : 0.0f))
                    throw std::runtime_error(ctx.last_error);
        };
        const auto activate = [&](int m, int n, float* values, Ref bias, Activation act) {
            launch(Exact::Act, (m * n + 1023) / 1024, {m, n, 0, 0, 0, 0, 0, act}, {values, weight(bias)});
        };
        const auto norm = [&](const Affine& to, Ref bias) {
            launch(Exact::Norm, rows, {rows, d, 0, 0, 0, 0, 0, 0, 0, 1e-12f}, {x, state, weight(to.w), weight(to.b), weight(bias)});
        };
        const Schedule& s = schedule;
        launch(Exact::Embed, rows, {rows, d, 0, 0, 0, 0, 0, 0, 0, 1e-12f},
               {buffers[Input], weight(s.word), weight(s.pos), weight(s.type), weight(s.emb_norm.w), weight(s.emb_norm.b), state});
        for (const auto& w : s.text_layers) {
            product(rows, 3 * d, d, state, w.qkv.w, qkv);
            launch(Exact::Attn, rows * (d / 64), {rows, d, 0, 0, 0, batch, seq}, {qkv, weight(w.qkv.b), buffers[Input], hidden});
            product(rows, d, d, hidden, w.out.w, x);
            norm(w.norm_a, w.out.b);
            product(rows, 4 * d, d, state, w.up.w, hidden);
            activate(rows, 4 * d, hidden, w.up.b, Gelu);
            product(rows, d, 4 * d, hidden, w.down.w, x);
            norm(w.norm_f, w.down.b);
        }
        product(batch, d, d, state, s.pool.w, x, seq);
        activate(batch, d, x, s.pool.b, Tanh);
        product(batch, embed_dim, d, x, s.text_up.w, hidden);
        activate(batch, embed_dim, hidden, s.text_up.b, Relu);
        product(batch, embed_dim, embed_dim, hidden, s.text_down.w, x);
        launch(Exact::Normalize, batch, {batch, embed_dim}, {x, weight(s.text_down.b), buffers[Output]});
    }

    void run_device_body(
        int batch, int seq, bool fusion, bool graph, bool exact,
        void* d_out, int out_is_f16,
        void* d_hidden, int hidden_is_f16,
        cudaStream_t caller,
        const std::function<void()>& stage_inputs)
    {
        ensure_scratch(batch, seq, fusion);
        exact = exact && seq && !d_hidden && batch * seq <= exact_rows;
        if (exact && !d_exact) check(cudaMalloc(&d_exact, size_t(exact_rows) * 14 * text_dim * sizeof(float)), "allocate CLAP FP32 scratch");
        const uint64_t key = (uint64_t(batch) << 16) | (uint64_t(exact) << 15) | (uint64_t(seq) << 1) | uint64_t(fusion);
        const bool graphed = graph && tfcuda::graph_has(ctx, key);
        cudaStream_t saved_stream = ctx.stream;
        cudaStream_t run_stream = graphed ? caller : ctx.stream;
        if (last_stream != nullptr && last_stream != named(run_stream)) {
            check(cudaEventRecord(ev_done, last_stream), "record CLAP cross-stream");
            check(cudaStreamWaitEvent(run_stream, ev_done, 0), "wait CLAP cross-stream");
        }
        if (!graphed && caller != ctx.stream) {
            check(cudaEventRecord(ev_caller, caller), "record CLAP caller");
            check(cudaStreamWaitEvent(ctx.stream, ev_caller, 0), "wait CLAP caller");
        }
        auto forward = [&] {
            if (exact) {
                exact_text(batch, seq);
            } else if (seq) {
                schedule.text(*this, batch, seq);
            } else {
                const char* af = std::getenv("TF_CLAP_AUDIO_FP8");
                const bool allow_audio_fp8 = af && af[0] == '1';
                tfcuda::ScopedFp8Auto fp8_guard(ctx, allow_audio_fp8);
                schedule.audio(*this, batch, fusion);
            }
        };
        ctx.stream = run_stream;
        try {
            stage_inputs();
            replay(graph, key, forward);
            if (!graphed) tfcuda::flush_autotune_cache(ctx);
            if (out_is_f16) {
                const int n_vec4 = (batch * embed_dim) / 4;
                const void* src = buffers[Output];
                void* a[] = {&src, &d_out, (void*)&n_vec4};
                if (!tfcuda::launch_kernel(ctx, fn_cast_f32_to_f16, (unsigned)((n_vec4 + 255) / 256), 1, 1, 256, 1, 1, 0, a))
                    throw std::runtime_error(ctx.last_error);
            } else {
                check(cudaMemcpyAsync(d_out, buffers[Output], (size_t)batch * embed_dim * sizeof(float),
                                      cudaMemcpyDeviceToDevice, ctx.stream),
                      "copy CLAP output");
            }
            if (d_hidden) {
                const size_t rows = (size_t)batch * (size_t)(seq ? seq : 64);
                const size_t elems = rows * (size_t)text_dim;
                if (hidden_is_f16) {
                    check(cudaMemcpyAsync(d_hidden, buffers[State], elems * sizeof(__half),
                                          cudaMemcpyDeviceToDevice, ctx.stream),
                          "copy CLAP hidden");
                } else {
                    const int n_vec4 = (int)(elems / 4);
                    const void* src = buffers[State];
                    void* a[] = {&src, &d_hidden, (void*)&n_vec4};
                    if (!tfcuda::launch_kernel(ctx, fn_cast_f16_to_f32, (unsigned)((n_vec4 + 255) / 256), 1, 1, 256, 1, 1, 0, a))
                        throw std::runtime_error(ctx.last_error);
                }
            }
        } catch (...) {
            ctx.stream = saved_stream;
            throw;
        }
        ctx.stream = saved_stream;
        last_stream = named(run_stream);
        if (!graphed && caller != ctx.stream) {
            check(cudaEventRecord(ev_done, ctx.stream), "record CLAP handback");
            check(cudaStreamWaitEvent(caller, ev_done, 0), "wait CLAP handback");
        }
    }

    void run_audio_device(
        const void* d_mel, int mel_crops, int mel_is_f16,
        const void* d_flags, int flags_elem_bytes,
        int batch, bool fusion, bool graph,
        void* d_out, int out_is_f16,
        void* d_hidden, int hidden_is_f16,
        cudaStream_t caller)
    {
        if (batch < 1 || batch > max_batch) throw std::runtime_error("Invalid CLAP batch");
        if (mel_crops != 4 && (fusion || mel_crops != 1))
            throw std::runtime_error("Invalid CLAP mel crops");
        std::string verr;
        tfcuda::DeviceSpan mel_sp, fl_sp, out_sp, hid_sp;
        const size_t mel_elem = mel_is_f16 ? 2u : 4u;
        const size_t mel_bytes = (size_t)batch * (size_t)mel_crops * mel_frames * mel_bins * mel_elem;
        if (!tfcuda::make_device_span((uintptr_t)d_mel, mel_bytes, mel_elem, (uintptr_t)caller, ctx.device_id, mel_sp, verr))
            throw std::runtime_error(verr);
        if (d_flags && flags_elem_bytes > 0) {
            if (!tfcuda::make_device_span((uintptr_t)d_flags, (size_t)batch * (size_t)flags_elem_bytes,
                                          (size_t)flags_elem_bytes, (uintptr_t)caller, ctx.device_id, fl_sp, verr))
                throw std::runtime_error(verr);
        }
        const size_t out_elem = out_is_f16 ? 2u : 4u;
        if (!tfcuda::make_device_span((uintptr_t)d_out, (size_t)batch * embed_dim * out_elem, out_elem,
                                      (uintptr_t)caller, ctx.device_id, out_sp, verr))
            throw std::runtime_error(verr);
        if (d_hidden) {
            const size_t hid_elem = hidden_is_f16 ? 2u : 4u;
            if (!tfcuda::make_device_span((uintptr_t)d_hidden, (size_t)batch * 64u * text_dim * hid_elem, hid_elem,
                                          (uintptr_t)caller, ctx.device_id, hid_sp, verr))
                throw std::runtime_error(verr);
        }
        run_device_body(batch, 0, fusion, graph, false, out_sp.ptr, out_is_f16,
                        d_hidden ? hid_sp.ptr : nullptr, hidden_is_f16, caller, [&] {
            const void* mp = mel_sp.ptr;
            void* dst_mel = buffers[Input];
            int fus_i = fusion ? 1 : 0;
            const int total_vec4 = batch * (fusion ? 4 : 1) * ((mel_frames * mel_bins) / 4);
            void* a_mel[] = {&mp, &dst_mel, &batch, &mel_crops, &mel_is_f16, &fus_i};
            if (!tfcuda::launch_kernel(ctx, fn_prep_audio, (unsigned)((total_vec4 + 255) / 256), 1, 1, 256, 1, 1, 0, a_mel))
                throw std::runtime_error(ctx.last_error);
            const void* fp = (d_flags && flags_elem_bytes > 0) ? fl_sp.ptr : nullptr;
            void* dst_fl = buffers[Flags];
            void* a_fl[] = {&fp, &dst_fl, &batch, &flags_elem_bytes};
            if (!tfcuda::launch_kernel(ctx, fn_prep_flags, 1, 1, 1, 32, 1, 1, 0, a_fl))
                throw std::runtime_error(ctx.last_error);
        });
    }

    void run_text_device(
        const void* d_ids, int ids_is_i64,
        const void* d_mask, int mask_elem_bytes,
        int batch, int seq, bool graph, bool exact,
        void* d_out, int out_is_f16,
        void* d_hidden, int hidden_is_f16,
        cudaStream_t caller)
    {
        if (batch < 1 || batch > max_batch || seq < 1 || seq > text_limit)
            throw std::runtime_error("Invalid CLAP text dimensions");
        std::string verr;
        tfcuda::DeviceSpan id_sp, mask_sp, out_sp, hid_sp;
        const size_t id_elem = ids_is_i64 ? 8u : 4u;
        if (!tfcuda::make_device_span((uintptr_t)d_ids, (size_t)batch * (size_t)seq * id_elem, id_elem,
                                      (uintptr_t)caller, ctx.device_id, id_sp, verr))
            throw std::runtime_error(verr);
        if (d_mask && mask_elem_bytes > 0) {
            if (!tfcuda::make_device_span((uintptr_t)d_mask, (size_t)batch * (size_t)seq * (size_t)mask_elem_bytes,
                                          (size_t)mask_elem_bytes, (uintptr_t)caller, ctx.device_id, mask_sp, verr))
                throw std::runtime_error(verr);
        }
        const size_t out_elem = out_is_f16 ? 2u : 4u;
        if (!tfcuda::make_device_span((uintptr_t)d_out, (size_t)batch * embed_dim * out_elem, out_elem,
                                      (uintptr_t)caller, ctx.device_id, out_sp, verr))
            throw std::runtime_error(verr);
        if (d_hidden) {
            const size_t hid_elem = hidden_is_f16 ? 2u : 4u;
            if (!tfcuda::make_device_span((uintptr_t)d_hidden, (size_t)batch * (size_t)seq * text_dim * hid_elem, hid_elem,
                                          (uintptr_t)caller, ctx.device_id, hid_sp, verr))
                throw std::runtime_error(verr);
        }
        run_device_body(batch, seq, false, graph, exact, out_sp.ptr, out_is_f16,
                        d_hidden ? hid_sp.ptr : nullptr, hidden_is_f16, caller, [&] {
            const void* ip = id_sp.ptr;
            const void* mp = (d_mask && mask_elem_bytes > 0) ? mask_sp.ptr : nullptr;
            void* dst_tok = buffers[Input];
            void* a[] = {&ip, &mp, &dst_tok, &seq, &ids_is_i64, &mask_elem_bytes};
            if (!tfcuda::launch_kernel(ctx, fn_prep_tokens, (unsigned)batch, 1, 1, 512, 1, 1, 0, a))
                throw std::runtime_error(ctx.last_error);
        });
    }

    void items(Kernel op, int work, Params p, std::initializer_list<Ref> args) {
        constexpr int threads = 128;
        const int block = op == Kernel::BiasAct ? 16 * threads : threads;
        group(op, (work + block - 1) / block, threads, p, args);
    }

    void group(Kernel op, int groups, int threads, Params p, std::initializer_list<Ref> args) {
        void* ptrs[7] = {};
        void* launch_args[8] = {
            &ptrs[0], &ptrs[1], &ptrs[2], &ptrs[3], &ptrs[4], &ptrs[5], &ptrs[6], &p
        };
        size_t i = 0;
        for (Ref ref : args) ptrs[i++] = buffer(ref);
        if (op == Kernel::Norm && p.d == 768 && p.mode == 2 && fn_norm_w1_768) {
            if (!tfcuda::launch_kernel(ctx, fn_norm_w1_768, (unsigned)((p.rows + 3) / 4), 1, 1, 128, 1, 1, 0,
                                      launch_args))
                throw std::runtime_error(ctx.last_error);
            return;
        }
        if (!tfcuda::launch_kernel(ctx, kernels[size_t(op)], groups, 1, 1, threads, 1, 1, 0,
                                  launch_args))
            throw std::runtime_error(ctx.last_error);
    }

    void audio_attention(Params p, std::initializer_list<Ref> args) {
        group(Kernel::AudioAttn, p.rows / 64 * (p.d / 24), 128, p, args);
    }

    void text_attention(Params p, std::initializer_list<Ref> args) {
        group(Kernel::TextAttn, p.batch * (p.d / 64) * ((p.seq + 63) / 64), 128, p, args);
    }

    void gemm(int m, int n, int k, Ref a, Ref b, Ref c) {
        if (!tfcuda::lt_gemm_nt(ctx, m, n, k, CUDA_R_16F, buffer(a), CUDA_R_16F, buffer(b),
                              CUDA_R_16F, buffer(c)))
            throw std::runtime_error(ctx.last_error);
    }

    // c = a * b + bias, rounded once.
    void affine(int m, int n, int k, Ref a, const Affine& linear, Ref c) {
        if (!tfcuda::lt_gemm_nt(ctx, m, n, k, CUDA_R_16F, buffer(a), CUDA_R_16F, buffer(linear.w),
                              CUDA_R_16F, buffer(c), 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, buffer(linear.b), CUDA_R_16F))
            throw std::runtime_error(ctx.last_error);
    }

private:
    std::array<CUfunction, size_t(Kernel::Count)> kernels{};
    CUfunction fn_pcm_to_mel = nullptr;
    CUfunction fn_prep_tokens = nullptr;
    CUfunction fn_prep_audio = nullptr;
    CUfunction fn_prep_flags = nullptr;
    CUfunction fn_cast_f32_to_f16 = nullptr;
    CUfunction fn_cast_f16_to_f32 = nullptr;
    CUfunction fn_norm_w1_768 = nullptr;
    enum class Exact { Embed, Split, Act, Norm, Attn, Normalize, Count };
    std::array<CUfunction, size_t(Exact::Count)> exact_kernels{};
    uint8_t* d_exact = nullptr;
    cudaEvent_t ev_caller = nullptr;
    cudaEvent_t ev_done = nullptr;
    cudaStream_t last_stream = nullptr;  // null: no pass is under way
    std::unordered_set<uint64_t> planned;  // shapes that have run
    // PyTorch's default stream has the handle 0, which here would read as no stream.
    static cudaStream_t named(cudaStream_t stream) { return stream ? stream : cudaStreamLegacy; }
    std::array<uint8_t*, Slots> buffers{};
    std::array<size_t, Slots> capacities{};
    float* d_pcm = nullptr;
    size_t cap_pcm = 0;
    int* d_lens = nullptr;
    size_t cap_lens = 0;
    float* d_mel_fb = nullptr;
    int* d_mel_lo = nullptr;
    int* d_mel_hi = nullptr;

    void init_mel_filterbank() {
        // Exact HTK mel triangular filterbank matching clap.py:_mel_filterbank() (50..14000 Hz, 64 bins, 513 FFT bins).
        const double m0 = 2595.0 * std::log10(1.0 + 50.0 / 700.0);
        const double m1 = 2595.0 * std::log10(1.0 + 14000.0 / 700.0);
        double edges[66];
        for (int i = 0; i < 66; ++i) {
            double m = m0 + (m1 - m0) * (double)i / 65.0;
            edges[i] = 700.0 * (std::pow(10.0, m / 2595.0) - 1.0);
        }
        std::vector<float> fb(64 * 513, 0.0f);
        std::vector<int> lo(64, 512), hi(64, 0);
        for (int f = 0; f < 64; ++f) {
            const double span_l = edges[f + 1] - edges[f];
            const double span_r = edges[f + 2] - edges[f + 1];
            for (int k = 0; k < 513; ++k) {
                const double freq = 24000.0 * (double)k / 512.0;
                const double w = std::max(0.0, std::min((freq - edges[f]) / span_l, (edges[f + 2] - freq) / span_r));
                fb[f * 513 + k] = (float)w;
                if (w > 0.0) {
                    lo[f] = std::min(lo[f], k);
                    hi[f] = std::max(hi[f], k);
                }
            }
            if (lo[f] > hi[f]) { lo[f] = 0; hi[f] = 0; }
        }
        check(cudaMalloc(&d_mel_fb, fb.size() * sizeof(float)), "alloc CLAP mel_fb");
        check(cudaMalloc(&d_mel_lo, lo.size() * sizeof(int)), "alloc CLAP mel_lo");
        check(cudaMalloc(&d_mel_hi, hi.size() * sizeof(int)), "alloc CLAP mel_hi");
        check(tfcuda::upload(ctx, d_mel_fb, fb.data(), fb.size() * sizeof(float)), "upload mel_fb");
        check(tfcuda::upload(ctx, d_mel_lo, lo.data(), lo.size() * sizeof(int)), "upload mel_lo");
        check(tfcuda::upload(ctx, d_mel_hi, hi.data(), hi.size() * sizeof(int)), "upload mel_hi");
    }

    // A matmul with FP16 output takes its bias as FP16 as well. The rounded copy replaces the FP32 one.
    void halve(Ref bias, int n) {
        std::vector<float> full(n);
        std::vector<__half> rounded(n);
        check(cudaMemcpy(full.data(), buffer(bias), n * sizeof(float), cudaMemcpyDeviceToHost), "read CLAP bias");
        for (int i = 0; i < n; ++i) rounded[i] = __float2half_rn(full[i]);
        check(tfcuda::upload(ctx, buffer(bias), rounded.data(), n * sizeof(__half)), "write CLAP bias");
    }

    void* buffer(Ref ref) const {
        return ref.slot == Weights ? weights.ptr_at(ref.off) : buffers[ref.slot] + ref.off;
    }

    static void check(cudaError_t status, const char* action) {
        if (status != cudaSuccess)
            throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
    }
};

} // namespace

extern "C" {

const char* tf_clap_last_error() { return last_error.c_str(); }

void* tf_clap_create(const char* path, const char* shader, int device) {
    try {
        if (!path || !*path) throw std::runtime_error("Missing CLAP weight path");
        std::unique_ptr<CudaEngine> engine(new CudaEngine());
        engine->init(path, shader, device);
        return engine.release();
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

void tf_clap_destroy(void* handle) {
    delete static_cast<CudaEngine*>(handle);
}

int tf_clap_audio(void* handle, const float* mel, const int* flags, int batch, int mode, float* out) {
    try {
        bool fusion = false;
        if (!handle || !out || !validate_audio(mel, flags, batch, fusion))
            throw std::runtime_error("Invalid CLAP audio arguments");
        auto* engine = static_cast<CudaEngine*>(handle);
        TFCUDA_GUARD_CALL(engine, last_error, -1);
        engine->run(mel, flags, out, batch, 0, fusion, mode != 0);
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}

int tf_clap_audio_pcm(void* handle, const float* pcm, const int* lengths, int max_len, int batch, int mode, float* out) {
    try {
        if (!handle || !pcm || !lengths || !out || batch < 1 || batch > max_batch || max_len < 1 || max_len > 480000)
            throw std::runtime_error("Invalid CLAP PCM arguments");
        for (int b = 0; b < batch; ++b) {
            if (lengths[b] < 1 || lengths[b] > max_len)
                throw std::runtime_error("Invalid CLAP PCM length");
        }
        auto* engine = static_cast<CudaEngine*>(handle);
        TFCUDA_GUARD_CALL(engine, last_error, -1);
        engine->run_pcm(pcm, lengths, max_len, out, batch, mode != 0);
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}

int tf_clap_text(void* handle, const int* tokens, int batch, int seq, int mode, float* out) {
    try {
        if (!handle || !out || !validate_text(tokens, batch, seq))
            throw std::runtime_error("Invalid CLAP text arguments");
        auto* engine = static_cast<CudaEngine*>(handle);
        TFCUDA_GUARD_CALL(engine, last_error, -1);
        engine->run(tokens, nullptr, out, batch, seq, false, mode != 0);
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}

int tf_clap_audio_device(
    void* handle,
    const void* d_mel, int mel_crops, int mel_is_f16,
    const void* d_flags, int flags_elem_bytes,
    int batch, int fusion, int mode,
    void* d_out, int out_is_f16,
    void* d_hidden, int hidden_is_f16,
    void* stream_handle)
{
    try {
        if (!handle || !d_mel || !d_out)
            throw std::runtime_error("Invalid CLAP device audio arguments");
        auto* engine = static_cast<CudaEngine*>(handle);
        TFCUDA_GUARD_CALL(engine, last_error, -1);
        engine->run_audio_device(
            d_mel, mel_crops, mel_is_f16, d_flags, flags_elem_bytes,
            batch, fusion != 0, mode != 0,
            d_out, out_is_f16, d_hidden, hidden_is_f16,
            static_cast<cudaStream_t>(stream_handle));
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}

int tf_clap_text_device(
    void* handle,
    const void* d_ids, int ids_is_i64,
    const void* d_mask, int mask_elem_bytes,
    int batch, int seq, int mode,
    void* d_out, int out_is_f16,
    void* d_hidden, int hidden_is_f16,
    void* stream_handle)
{
    try {
        if (!handle || !d_ids || !d_out)
            throw std::runtime_error("Invalid CLAP device text arguments");
        auto* engine = static_cast<CudaEngine*>(handle);
        TFCUDA_GUARD_CALL(engine, last_error, -1);
        engine->run_text_device(
            d_ids, ids_is_i64, d_mask, mask_elem_bytes,
            batch, seq, (mode & 1) != 0, (mode & 2) != 0,
            d_out, out_is_f16, d_hidden, hidden_is_f16,
            static_cast<cudaStream_t>(stream_handle));
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}

} // extern "C"
