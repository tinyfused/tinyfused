// SPDX-License-Identifier: MIT
#pragma once

#include "tf_surya_rec2_fused.h"

#include <cstdlib>
#include <cstring>

namespace {
constexpr char kRecCudaPreamble[] = R"CUDA(
#define SR_FN __device__ __forceinline__
#define SR_RW
#define SR_RO const
#define SR_INF __int_as_float(0x7f800000)
#define SR_BITS(v) __float_as_uint(v)
#define SR_MAX fmaxf
#define SR_EXP expf
#define SR_SUM sr_warp_sum
#define SR_ERF erff
#define SR_GELU_TANH sr_fast_gelu
SR_FN float sr_warp_sum(float v) {
    for (int delta = 16; delta > 0; delta >>= 1) v += __shfl_xor_sync(0xffffffffu, v, delta);
    return v;
}
SR_FN float sr_fast_gelu(float x) {
    return 0.5f * x * (1.0f + tf_tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
)CUDA";

constexpr char kRecCudaEntry[] = R"CUDA(
extern "C" __global__ void surya_rec_rows(char* a, const char* w, RecOp p) {
    sr_rows(a, w, p, int(blockIdx.x * blockDim.x + threadIdx.x));
}
extern "C" __global__ void surya_rec_attention(char* a, const char* w, RecOp p, const int* pos) {
    sr_attention(a, w, p, int(blockIdx.x), int(threadIdx.x), pos ? *pos : 0, -1, 0);
}
extern "C" __global__ void surya_rec_cast(const float* x, half* y, int count) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) y[i] = __float2half_rn(x[i]);
}

// The shared multirow scatter takes a launch-time position. This one-row
// launcher reads the position from the device so its graph can be replayed.
extern "C" __global__ void surya_rec_step_scatter(char* a, RecOp p, const int* position) {
    const int pos = *position, d = p.dim, h = int(blockIdx.x), line = int(blockIdx.y), i = int(threadIdx.x);
    if (i >= d || pos < 0 || pos >= p.cap) return;
    const half* x = reinterpret_cast<const half*>(a + p.x) + (line * (p.hq + 2 * p.hkv) + h) * d;
    if (h >= p.hq + p.hkv) {
        half* v = reinterpret_cast<half*>(a + p.b) + ((line * p.hkv + h - p.hq - p.hkv) * p.cap + pos) * d;
        v[i] = x[i];
        return;
    }
    const int half_d = d / 2;
    if (i >= half_d) return;
    half* y = h < p.hq ? reinterpret_cast<half*>(a + p.dst) + (line * p.hq + h) * d
                       : reinterpret_cast<half*>(a + p.r) + ((line * p.hkv + h - p.hq) * p.cap + pos) * d;
    const float2 cs = tf_rope_cs(float(pos), i, d, p.alpha);
    const float lo = float(x[i]), hi = float(x[i + half_d]);
    y[i] = __float2half_rn(lo * cs.x - hi * cs.y);
    y[i + half_d] = __float2half_rn(hi * cs.x + lo * cs.y);
}

SR_FN int sr_live_keys(RecOp p, const int* position) {
    return (p.flags & 1) && position ? *position + 1 : p.keys;
}

extern "C" __global__ void surya_rec_split(char* a, RecOp p, const int* position) {
    const int keys = sr_live_keys(p, position);
    const int chunks = (keys + 127) / 128;
    const int max_chunks = (p.cap + 127) / 128 + 1;
    if (int(blockIdx.x) >= chunks) return;
    float* partial = reinterpret_cast<float*>(a + p.workspace);
    float2* moments = reinterpret_cast<float2*>(partial + p.batch * p.hq * max_chunks * 64);
    GqaDecodeParams params{p.batch, p.hq, p.hkv, keys, p.cap, chunks, 128, p.alpha * 1.4426950408889634f};
    tf_dec_gqa_decode_impl<64>(reinterpret_cast<const half*>(a + p.x), reinterpret_cast<const half*>(a + p.r),
        reinterpret_cast<const half*>(a + p.b), reinterpret_cast<half*>(a + p.dst), partial, moments, params);
}
extern "C" __global__ void surya_rec_merge(char* a, RecOp p, const int* position) {
    const int head = int(blockIdx.x), dim = int(threadIdx.x);
    const int chunks = (sr_live_keys(p, position) + 127) / 128;
    if (chunks <= 1) return;
    const int max_chunks = (p.cap + 127) / 128 + 1;
    const float* part = reinterpret_cast<const float*>(a + p.workspace);
    const float2* ml = reinterpret_cast<const float2*>(part + p.batch * p.hq * max_chunks * 64) + head * chunks;
    float peak = -SR_INF, den = 0.0f, num = 0.0f;
    for (int s = 0; s < chunks; ++s) peak = fmaxf(peak, ml[s].x);
    for (int s = 0; s < chunks; ++s) {
        if (!(ml[s].y <= 0.0f)) {
            const float m = tf_ex2_ftz(ml[s].x - peak);
            den = fmaf(ml[s].y, m, den);
            num = fmaf(part[(head * chunks + s) * 64 + dim], m, num);
        }
    }
    reinterpret_cast<half*>(a + p.dst)[head * 64 + dim] = __float2half_rn(den == 0 ? 0.0f : num / den);
}
)CUDA";

struct Recognition {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    char* arena = nullptr;
    float* zero = nullptr;
    int* device_pos = nullptr;
    CUfunction rows = nullptr, attention = nullptr, split = nullptr, merge = nullptr;
    CUfunction add_layer_norm = nullptr, add_rms_norm = nullptr, swin = nullptr, dense_64 = nullptr, dense_80 = nullptr;
    CUfunction layer_norm = nullptr, rms_norm = nullptr, scatter = nullptr, step_scatter = nullptr, cast = nullptr;
    size_t arena_bytes = 0, zero_bytes = 0;
    int capacity = 0, vocab = 0, position = 0, batch = 0;
    bool use_graph = false, graph_ready = false;
    std::vector<RecOp> step_plan;  // the last step that ran, which the graph replays
    // The last plan of every mode with its fused steps.
    struct { std::vector<RecOp> plan; std::vector<RecTask> tasks; } fused[3];
    static constexpr uint64_t kStepGraph = 1;

    ~Recognition() {
        if (ctx.cu_ctx) cudaSetDevice(ctx.device_id);
        tfcuda::graph_clear(ctx);
        if (arena) cudaFree(arena);
        if (zero) cudaFree(zero);
        if (device_pos) cudaFree(device_pos);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    bool init(const char* path, const char* shader) {
        std::string source;
        if (!tfcuda::read_text_file(shader, source)) { error = "Missing shared CUDA decoder source"; return false; }
        if (!tfcuda::init_context(ctx, 0, 32) || !tfcuda::load_tfw_raw(ctx, path, weights)) {
            error = ctx.last_error;
            return false;
        }
        std::vector<std::string> opts = {"-DTF_CUDA_CORE_FUSED_NORM=1"};
        if (const char* strict = std::getenv("TF_CUDA_STRICT_IEEE"); strict && std::strcmp(strict, "1") == 0)
            opts.emplace_back("-DTF_CUDA_STRICT_IEEE=1");
        auto module = tfcuda::compile_or_load_module(ctx, "surya_rec2",
            source + "\n" + kRecCudaPreamble + kSuryaRecTypes + kSuryaRecShaders + kRecCudaEntry +
                kRecFusedTypes + kRecFusedKernels, opts, false);
        if (!module) { error = ctx.last_error; return false; }
        auto kernel = [&](const char* name) { return tfcuda::get_kernel(ctx, module, name); };
        rows = kernel("surya_rec_rows"); attention = kernel("surya_rec_attention");
        split = kernel("surya_rec_split"); merge = kernel("surya_rec_merge"); cast = kernel("surya_rec_cast");
        layer_norm = kernel("tf_core_fused_residual_layernorm_f16"); rms_norm = kernel("tf_core_fused_residual_rmsnorm_f16");
        scatter = kernel("tf_dec_qkv_rope_kv_scatter"); step_scatter = kernel("surya_rec_step_scatter");
        add_layer_norm = kernel("surya_rec_add_layer_norm"); add_rms_norm = kernel("surya_rec_add_rms_norm");
        swin = kernel("surya_rec_swin"); dense_64 = kernel("surya_rec_dense_64"); dense_80 = kernel("surya_rec_dense_80");
        if (!rows || !attention || !split || !merge || !layer_norm || !rms_norm || !scatter || !step_scatter || !cast ||
            !add_layer_norm || !add_rms_norm || !swin || !dense_64 || !dense_80) {
            error = ctx.last_error;
            return false;
        }
        if (!reserve(arena_bytes, zero_bytes) || cudaMalloc((void**)&device_pos, sizeof(int)) != cudaSuccess) {
            error = "CUDA Surya recognition scratch allocation failed";
            return false;
        }
        return true;
    }

    // Leaves the engine as it was when the card has no room.
    bool reserve(size_t bytes, size_t zeros) {
        char* scratch = nullptr;
        float* residual = nullptr;
        if (cudaMalloc((void**)&scratch, bytes) != cudaSuccess ||
            cudaMalloc((void**)&residual, zeros) != cudaSuccess ||
            cudaMemsetAsync(residual, 0, zeros, ctx.stream) != cudaSuccess ||
            cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
            if (scratch) cudaFree(scratch);
            if (residual) cudaFree(residual);
            cudaGetLastError();
            error = "CUDA Surya recognition scratch allocation failed";
            return false;
        }
        tfcuda::graph_clear(ctx);
        step_plan.clear();
        for (auto& f : fused) { f.plan.clear(); f.tasks.clear(); }
        graph_ready = false;
        position = 0;
        if (arena) cudaFree(arena);
        if (zero) cudaFree(zero);
        arena = scratch; arena_bytes = bytes;
        zero = residual; zero_bytes = zeros;
        return true;
    }

    bool launch(CUfunction kernel, int gx, int gy, int block, void** args, int shared = 0, int gz = 1) {
        return tfcuda::launch_kernel(ctx, kernel, gx, gy, gz, block, 1, 1, shared, args);
    }

    bool encode(RecOp p, int* pos) {
        char* x = p.x < 0 ? nullptr : arena + p.x;
        char* y = arena + p.dst;
        const void* w = weights.at(0);
        switch (p.code) {
            case RecGemm:
                return tfcuda::lt_gemm_nt(ctx, rec_rows(p), p.cols, p.inner, CUDA_R_16F, x, CUDA_R_16F,
                    weights.at(p.w), p.flags ? CUDA_R_32F : CUDA_R_16F, y);
            case RecLayerNorm:
            case RecRmsNorm: {
                const bool bias = p.code == RecLayerNorm;
                const tfcuda::FusedNormParams params{rec_rows(p), p.cols, p.alpha, bias};
                return tfcuda::launch_fused_residual_norm(bias ? layer_norm : rms_norm,
                    reinterpret_cast<const float*>(x), zero, static_cast<const float*>(weights.at(p.w)),
                    bias ? static_cast<const float*>(weights.at(p.b)) : nullptr, reinterpret_cast<float*>(x),
                    y, params, p.cols >= 768 ? 256 : 128, ctx.stream, ctx.last_error);
            }
            case RecCast: {
                void* args[] = {&x, &y, &p.count};
                return launch(cast, (p.count + 127) / 128, 1, 128, args);
            }
            case RecScatter: {
                if (pos) {
                    void* args[] = {&arena, &p, &pos};
                    return launch(step_scatter, p.hq + 2 * p.hkv, p.batch, 128, args);
                }
                const tfcuda::QkvRopeParams params{p.batch, p.rows, p.hq, p.hkv, p.dim, p.dim, p.cap, 0, 0, p.alpha};
                return tfcuda::launch_qkv_rope_scatter(scatter, x, y, arena + p.r, arena + p.b,
                                                       params, ctx.stream, ctx.last_error);
            }
            case RecAttention:
                if (rec_split_attention(p)) {
                    const int groups = p.hq / p.hkv;
                    const int chunks = ((p.flags & 1 && pos ? p.cap : p.keys) + 127) / 128;
                    const int shared = 64 * (2 * 64 + 8) * 2 + groups * (64 + 64) * 4;
                    void* args[] = {&arena, &p, &pos};
                    return launch(split, chunks, p.hkv, 32 * groups, args, shared, p.batch) &&
                           (chunks == 1 || launch(merge, p.batch * p.hq, 1, 64, args));
                }
                [[fallthrough]];
            case RecSwinAttn: {
                void* args[] = {&arena, &w, &p, &pos};
                return launch(attention, p.count, 1, 32, args);
            }
            default: {
                void* args[] = {&arena, &w, &p};
                return launch(rows, (p.count + 127) / 128, 1, 128, args);
            }
        }
    }

    bool encode(const RecTask& t, int* pos) {
        const auto weight = [&](int offset) { return offset < 0 ? nullptr : weights.at(offset); };
        const RecOp& p = t.op;
        char* x = arena + t.x;
        char* out = arena + t.out;
        switch (t.kind) {
            case RecTask::AddNorm: {
                char* residual = t.residual < 0 ? nullptr : arena + t.residual;
                const void *bias = weight(t.bias), *gain = weight(p.w);
                const void* offset = p.code == RecLayerNorm ? weight(p.b) : nullptr;
                const int quads = p.cols / 4;
                void* args[] = {&x, &residual, &bias, &gain, &offset, &out, const_cast<RecNormParams*>(&t.norm)};
                return launch(p.code == RecLayerNorm ? add_layer_norm : add_rms_norm, p.rows, 1,
                              quads <= 128 ? quads : quads % 128 ? 64 : 128, args);
            }
            case RecTask::Swin: {
                const void *bias = weight(t.bias), *relative = weight(p.w);
                void* args[] = {&x, &bias, &relative, &out, const_cast<RecSwinParams*>(&t.swin)};
                return launch(swin, p.count / 64, 1, 128, args);
            }
            case RecTask::Dense: {
                char *k = arena + p.r, *v = arena + p.b;
                void* args[] = {&x, &k, &v, &out, const_cast<RecDenseParams*>(&t.dense)};
                return launch(p.dim == 64 ? dense_64 : dense_80, (p.rows + 63) / 64 * p.hq, 1, 128, args);
            }
            default: return encode(p, pos);
        }
    }

    bool issue(int mode, const RecOp* plan, int count, int* pos) {
        auto& f = fused[mode];
        if (f.plan.size() != size_t(count) || std::memcmp(f.plan.data(), plan, count * sizeof(RecOp))) {
            f.tasks = rec_fuse(plan, count);
            f.plan.assign(plan, plan + count);
        }
        for (const RecTask& t : f.tasks) if (!encode(t, pos)) return false;
        return true;
    }

    bool issue_step(const RecOp* plan, int count) {
        if (!use_graph) return issue(RecStep, plan, count, device_pos);
        const bool repeated = step_plan.size() == size_t(count) &&
                              !std::memcmp(step_plan.data(), plan, count * sizeof(RecOp));
        if (repeated && !graph_ready) {
            tfcuda::GraphCaptureGuard capture(ctx);
            graph_ready = capture.begin() && issue(RecStep, plan, count, device_pos) && capture.end(kStepGraph);
        }
        if (repeated && graph_ready) return tfcuda::graph_launch(ctx, kStepGraph);
        graph_ready = false;
        step_plan.clear();
        if (!issue(RecStep, plan, count, device_pos)) return false;
        step_plan.assign(plan, plan + count);
        return true;
    }

    bool run(int mode, const RecOp* plan, int count, const RecIo& io, const void* input,
             const float* context, float* output) {
        int pos = 0;
        if (!rec_check_forward(mode, plan, count, io, input, context, output, capacity, vocab, position, batch,
                               arena_bytes, weights.size_bytes, zero_bytes, pos, error)) return false;
        if (mode != RecLine) position = 0;
        bool ok = cudaMemcpyAsync(arena + io.input, input, size_t(io.input_count) * 4,
                                  cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess;
        if (io.context_count) ok = ok && cudaMemcpyAsync(arena + io.context, context, size_t(io.context_count) * 4,
                                                          cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess;
        if (mode == RecStep) {
            ok = ok && cudaMemcpyAsync(device_pos, &pos, sizeof(pos), cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess;
            ok = ok && issue_step(plan, count);
        } else {
            ok = ok && issue(mode, plan, count, nullptr);
        }
        // The caller may ask for the logits in its own device memory.
        ok = ok && cudaMemcpyAsync(output, arena + io.output, size_t(io.output_count) * 4,
                                   cudaMemcpyDefault, ctx.stream) == cudaSuccess;
        const auto status = cudaStreamSynchronize(ctx.stream);
        if (status != cudaSuccess || !ok) {
            error = status != cudaSuccess ? cudaGetErrorString(status) : ctx.last_error;
            if (error.empty()) error = "Surya recognition dispatch or transfer failed";
            return false;
        }
        if (mode != RecLine) { position = pos + io.input_count / io.batch; batch = io.batch; }
        return true;
    }
};
}

extern "C" {
void* tf_surya_rec_create(const char* path, const char* shader, size_t bytes, size_t zero_bytes,
                          int capacity, int vocab, int use_graph) {
    try {
        if (!rec_check_create(path, shader, bytes, zero_bytes, capacity, vocab, error)) return nullptr;
        auto e = std::make_unique<Recognition>();
        e->arena_bytes = bytes; e->zero_bytes = zero_bytes;
        e->capacity = capacity; e->vocab = vocab; e->use_graph = use_graph != 0;
        return e->init(path, shader) ? e.release() : nullptr;
    } catch (const std::exception& e) { error = e.what(); return nullptr; }
}

int tf_surya_rec_forward(void* engine, int mode, const RecOp* plan, int count, const RecIo* io,
                         const void* input, const float* context, float* output) {
    auto* e = static_cast<Recognition*>(engine);
    if (!e || !io) { error = "Missing Surya recognition engine or I/O"; return -1; }
    TFCUDA_GUARD_CALL(e, error, -1)
    try { return e->run(mode, plan, count, *io, input, context, output) ? 0 : -1; }
    catch (const std::exception& ex) { if (mode != RecLine) e->position = 0; error = ex.what(); return -1; }
}

int tf_surya_rec_reserve(void* engine, size_t bytes, size_t zero_bytes) {
    auto* e = static_cast<Recognition*>(engine);
    if (!e || !rec_check_scratch(bytes, zero_bytes)) { error = "Invalid Surya recognition workspace"; return -1; }
    TFCUDA_GUARD_CALL(e, error, -1)
    return e->reserve(bytes, zero_bytes) ? 0 : -1;
}

int tf_surya_rec_graph_active(void* engine) {
    auto* e = static_cast<Recognition*>(engine);
    return e && e->graph_ready;
}

void tf_surya_rec_destroy(void* engine) { delete static_cast<Recognition*>(engine); }
}
