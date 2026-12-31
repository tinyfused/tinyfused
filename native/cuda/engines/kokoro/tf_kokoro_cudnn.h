// SPDX-License-Identifier: MIT
// cuDNN 9 backend for the profiled F0 convolutions.
// No cuDNN symbols are linked or loaded for the ordinary CUDA engine.
#pragma once
#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifndef TF_WITHOUT_CUDNN
#include <cudnn.h>  // From nvidia-cudnn-cu12. TINYFUSED_CUDA_WITHOUT=cudnn builds without Kokoro's KModel.
#if CUDNN_MAJOR != 9
#error "Kokoro's KModel needs the headers of cuDNN 9"
#endif
#include <dlfcn.h>

namespace {

// Opt-in KModel shared LSTM. Keep both bias vectors through the recurrent
// update. The normal .tfw format has only their sum. The SDK pack binds
// the original parameters once, before the first timed call.
class PitchRnn {
    void* lib = nullptr;
    cudnnHandle_t handle = nullptr;
    cudnnRNNDescriptor_t desc = nullptr;
    cudnnDropoutDescriptor_t dropout = nullptr;
    cudnnTensorDescriptor_t state = nullptr, matrix = nullptr, bias = nullptr;
    cudnnRNNDataDescriptor_t input = nullptr, output = nullptr;
    void* weights = nullptr;
    void* work = nullptr;
    size_t weight_bytes = 0, capacity = 0;
    int frames = 0;
    bool ready = false;
    bool packed = false;
#define KK_RNN_API(F) decltype(&F) p_##F = nullptr
    KK_RNN_API(cudnnGetTensorNdDescriptor);
    KK_RNN_API(cudnnSetRNNDataDescriptor);
    KK_RNN_API(cudnnGetRNNTempSpaceSizes);
    KK_RNN_API(cudnnGetVersion);
    KK_RNN_API(cudnnCreate);
    KK_RNN_API(cudnnSetStream);
    KK_RNN_API(cudnnCreateDropoutDescriptor);
    KK_RNN_API(cudnnSetDropoutDescriptor);
    KK_RNN_API(cudnnCreateRNNDescriptor);
    KK_RNN_API(cudnnSetRNNDescriptor_v8);
    KK_RNN_API(cudnnCreateRNNDataDescriptor);
    KK_RNN_API(cudnnCreateTensorDescriptor);
    KK_RNN_API(cudnnSetTensorNdDescriptor);
    KK_RNN_API(cudnnGetRNNWeightSpaceSize);
    KK_RNN_API(cudnnGetRNNWeightParams);
    KK_RNN_API(cudnnRNNForward);
    KK_RNN_API(cudnnDestroyTensorDescriptor);
    KK_RNN_API(cudnnDestroyRNNDataDescriptor);
    KK_RNN_API(cudnnDestroyRNNDescriptor);
    KK_RNN_API(cudnnDestroyDropoutDescriptor);
    KK_RNN_API(cudnnDestroy);
#undef KK_RNN_API
    bool check(cudnnStatus_t rc, const char* stage) {
        if (rc == CUDNN_STATUS_SUCCESS) return true;
        error = std::string("cuDNN shared LSTM ") + stage + " failed, status " + std::to_string(int(rc));
        return false;
    }
    bool gpu(cudaError_t rc, const char* stage) {
        if (rc == cudaSuccess) return true;
        error = std::string("CUDA shared LSTM ") + stage + " failed: " + cudaGetErrorString(rc);
        return false;
    }
    bool copy_gate(cudaStream_t stream, void* dst, cudnnTensorDescriptor_t tensor, int width, const float* src) {
        int n = 0, dims[3] = {}, strides[3] = {};
        cudnnDataType_t dtype{};
        if (!check(p_cudnnGetTensorNdDescriptor(tensor, 3, &dtype, &n, dims, strides), "gate shape")) return false;
        size_t bytes = 256 * width * sizeof(float);
        size_t off = reinterpret_cast<uintptr_t>(dst) - reinterpret_cast<uintptr_t>(weights);
        if (!dst || bytes > weight_bytes || off > weight_bytes - bytes ||
            dtype != CUDNN_DATA_FLOAT || n != 3 || dims[0] != 1 || dims[1] != 256 ||
            dims[2] != width || strides[1] != width || strides[2] != 1) {
            error = "Unexpected cuDNN LSTM parameter layout: " + std::to_string(n) + "D " +
                std::to_string(dims[0]) + "x" + std::to_string(dims[1]) + "x" + std::to_string(dims[2]);
            return false;
        }
        return gpu(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream), "copy gate");
    }
    bool resize(int t) {
        frames = 0;
        size_t bytes = 0, reserve = 0;
        auto layout = packed ? CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED
                             : CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED;
        if (!check(p_cudnnSetRNNDataDescriptor(input, CUDNN_DATA_FLOAT, layout, t, 1, 640, &t, nullptr), "input")
            || !check(p_cudnnSetRNNDataDescriptor(output, CUDNN_DATA_FLOAT, layout, t, 1, 512, &t, nullptr), "output")
            || !check(p_cudnnGetRNNTempSpaceSizes(handle, desc, CUDNN_FWD_MODE_INFERENCE, input, &bytes, &reserve), "workspace"))
            return false;
        if (bytes > capacity) {
            if (work && !gpu(cudaFree(work), "release workspace")) return false;
            work = nullptr;
            capacity = 0;
            if (!gpu(cudaMalloc(&work, bytes), "allocate workspace")) return false;
            capacity = bytes;
        }
        frames = t;
        return true;
    }
public:
    std::string error;
    bool load(cudaStream_t stream, const float* src, int count, bool use_packed, bool allow_tf32) {
        constexpr int per_direction = 1024*(640+256+2);
        if (lib || !src || count != 2 * per_direction) {
            error = "Missing, duplicate or invalid LSTM weights";
            return false;
        }
        lib = dlopen("libcudnn.so.9", RTLD_NOW | RTLD_LOCAL);
        if (!lib) { error = "Missing cuDNN 9 for shared LSTM"; return false; }
#define KK_RNN_BIND(F) do { \
    p_##F = reinterpret_cast<decltype(&F)>(dlsym(lib, #F)); \
    if (!p_##F) { error = "Missing cuDNN RNN symbol " #F; return false; } \
} while (false)
        KK_RNN_BIND(cudnnGetTensorNdDescriptor);
        KK_RNN_BIND(cudnnSetRNNDataDescriptor);
        KK_RNN_BIND(cudnnGetRNNTempSpaceSizes);
        KK_RNN_BIND(cudnnGetVersion);
        KK_RNN_BIND(cudnnCreate);
        KK_RNN_BIND(cudnnSetStream);
        KK_RNN_BIND(cudnnCreateDropoutDescriptor);
        KK_RNN_BIND(cudnnSetDropoutDescriptor);
        KK_RNN_BIND(cudnnCreateRNNDescriptor);
        KK_RNN_BIND(cudnnSetRNNDescriptor_v8);
        KK_RNN_BIND(cudnnCreateRNNDataDescriptor);
        KK_RNN_BIND(cudnnCreateTensorDescriptor);
        KK_RNN_BIND(cudnnSetTensorNdDescriptor);
        KK_RNN_BIND(cudnnGetRNNWeightSpaceSize);
        KK_RNN_BIND(cudnnGetRNNWeightParams);
        KK_RNN_BIND(cudnnRNNForward);
        KK_RNN_BIND(cudnnDestroyTensorDescriptor);
        KK_RNN_BIND(cudnnDestroyRNNDataDescriptor);
        KK_RNN_BIND(cudnnDestroyRNNDescriptor);
        KK_RNN_BIND(cudnnDestroyDropoutDescriptor);
        KK_RNN_BIND(cudnnDestroy);
#undef KK_RNN_BIND
        if (p_cudnnGetVersion() / 10000 != 9) { error = "Kokoro recurrent layers need cuDNN 9"; return false; }
        if (!check(p_cudnnCreate(&handle), "handle") || !check(p_cudnnSetStream(handle, stream), "stream")
            || !check(p_cudnnCreateDropoutDescriptor(&dropout), "create dropout")
            || !check(p_cudnnSetDropoutDescriptor(dropout, handle, 0.f, nullptr, 0, 0), "disable dropout")
            || !check(p_cudnnCreateRNNDescriptor(&desc), "descriptor")
            || !check(p_cudnnSetRNNDescriptor_v8(desc, CUDNN_RNN_ALGO_STANDARD, CUDNN_LSTM, CUDNN_RNN_DOUBLE_BIAS,
                CUDNN_BIDIRECTIONAL, CUDNN_LINEAR_INPUT, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, allow_tf32 ? CUDNN_DEFAULT_MATH : CUDNN_FMA_MATH,
                640, 256, 256, 1, dropout, 0), "configure")
            || !check(p_cudnnCreateRNNDataDescriptor(&input), "input descriptor")
            || !check(p_cudnnCreateRNNDataDescriptor(&output), "output descriptor")
            || !check(p_cudnnCreateTensorDescriptor(&matrix), "matrix descriptor")
            || !check(p_cudnnCreateTensorDescriptor(&bias), "bias descriptor")
            || !check(p_cudnnCreateTensorDescriptor(&state), "state descriptor")) return false;
        int sizes[] = {2,1,256}, strides[] = {256,256,1};
        if (!check(p_cudnnSetTensorNdDescriptor(state, CUDNN_DATA_FLOAT, 3, sizes, strides), "state size")
            || !check(p_cudnnGetRNNWeightSpaceSize(handle, desc, &weight_bytes), "weight space")
            || !gpu(cudaMalloc(&weights, weight_bytes), "allocate weights")
            || !gpu(cudaMemsetAsync(weights, 0, weight_bytes, stream), "clear weights")) return false;
        for (int d = 0; d < 2; ++d) {
            const float* params = src + d * per_direction;
            for (int gate = 0; gate < 8; ++gate) {
                void* w = nullptr;
                void* b = nullptr;
                int width = gate < 4 ? 640 : 256;
                const float* base = params + (gate < 4 ? 0 : 1024*640);
                if (!check(p_cudnnGetRNNWeightParams(handle, desc, d, weight_bytes, weights, gate,
                        matrix, &w, bias, &b), "gate pointers")
                    || !copy_gate(stream, w, matrix, width, base + (gate % 4)*256*width)
                    || !copy_gate(stream, b, bias, 1, params + 1024*(640+256) + gate*256)) return false;
            }
        }
        if (!gpu(cudaStreamSynchronize(stream), "finish weight upload")) return false;
        packed = use_packed;
        ready = true;
        return true;
    }
    bool run(const void* x, void* y, int t) {
        if (!ready || t < 1) { error = "Uninitialized or empty shared LSTM"; return false; }
        if (frames != t && !resize(t)) return false;
        return check(p_cudnnRNNForward(handle, desc, CUDNN_FWD_MODE_INFERENCE, nullptr, input, x, output, y,
            state, nullptr, nullptr, state, nullptr, nullptr, weight_bytes, weights, capacity, work, 0, nullptr),
            "forward");
    }
    void close() {
        if (work) cudaFree(work);
        if (weights) cudaFree(weights);
        if (state) p_cudnnDestroyTensorDescriptor(state);
        if (matrix) p_cudnnDestroyTensorDescriptor(matrix);
        if (bias) p_cudnnDestroyTensorDescriptor(bias);
        if (input) p_cudnnDestroyRNNDataDescriptor(input);
        if (output) p_cudnnDestroyRNNDataDescriptor(output);
        if (desc) p_cudnnDestroyRNNDescriptor(desc);
        if (dropout) p_cudnnDestroyDropoutDescriptor(dropout);
        if (handle) p_cudnnDestroy(handle);
        if (lib) dlclose(lib);
        work = weights = lib = nullptr;
        state = matrix = bias = nullptr;
        input = output = nullptr;
        desc = nullptr;
        dropout = nullptr;
        handle = nullptr;
        ready = false;
        frames = 0;
        capacity = 0;
    }
};

class PitchDnn {
    void* lib = nullptr;
    cudnnHandle_t handle = nullptr;
    cudnnTensorDescriptor_t norm_io = nullptr, norm_params = nullptr;
    using Desc = cudnnBackendDescriptor_t;
#define KK_DNN_API(F) decltype(&F) p_##F = nullptr
    KK_DNN_API(cudnnGetVersion);
    KK_DNN_API(cudnnCreate);
    KK_DNN_API(cudnnDestroy);
    KK_DNN_API(cudnnSetStream);
    KK_DNN_API(cudnnBackendCreateDescriptor);
    KK_DNN_API(cudnnBackendSetAttribute);
    KK_DNN_API(cudnnBackendGetAttribute);
    KK_DNN_API(cudnnBackendFinalize);
    KK_DNN_API(cudnnBackendExecute);
    KK_DNN_API(cudnnBackendDestroyDescriptor);
    KK_DNN_API(cudnnCreateTensorDescriptor);
    KK_DNN_API(cudnnSetTensor4dDescriptor);
    KK_DNN_API(cudnnDestroyTensorDescriptor);
    KK_DNN_API(cudnnBatchNormalizationForwardTraining);
#undef KK_DNN_API

    struct Holder {
        PitchDnn& d;
        Desc value = nullptr;
        explicit Holder(PitchDnn& owner) : d(owner) {}
        ~Holder() { clear(); }
        Holder(const Holder&) = delete;
        Holder& operator=(const Holder&) = delete;
        void clear() {
            if (value) d.p_cudnnBackendDestroyDescriptor(value);
            value = nullptr;
        }
        bool create(cudnnBackendDescriptorType_t type) {
            clear();
            return d.check(d.p_cudnnBackendCreateDescriptor(type, &value), "create descriptor");
        }
        bool set(cudnnBackendAttributeName_t key, cudnnBackendAttributeType_t type,
                 const void* src, int64_t n = 1) {
            return d.check(d.p_cudnnBackendSetAttribute(value, key, type, n, src), "set attribute", key);
        }
        bool finish() { return d.check(d.p_cudnnBackendFinalize(value), "finalize descriptor"); }
    };

    bool check(cudnnStatus_t rc, const char* operation, int attr = -1) {
        if (rc == CUDNN_STATUS_SUCCESS) return true;
        error = std::string("cuDNN F0 ") + operation + " failed, status " + std::to_string(int(rc));
        if (attr >= 0) error += " attribute " + std::to_string(attr);
        return false;
    }

    bool tensor(Holder& d, int64_t uid, int64_t n, int64_t channels, int64_t width) {
        int64_t sizes[] = {n, channels, 1, width};
        int64_t strides[] = {channels*width, width, width, 1};
        int64_t alignment = allow_tf32 ? 16 : 32;
        cudnnDataType_t dtype = CUDNN_DATA_FLOAT;
        return d.create(CUDNN_BACKEND_TENSOR_DESCRIPTOR)
            && d.set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, &dtype)
            && d.set(CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, sizes, 4)
            && d.set(CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, strides, 4)
            && d.set(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, &uid)
            && d.set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, &alignment)
            && d.finish();
    }

    Holder plan{*this}, pack{*this};
    int cached_frames = 0;
    void* cached_storage = nullptr;
    void* extra_workspace = nullptr;
    size_t extra_capacity = 0;
    // The engine configurations that cuDNN proposes for this card, best first. PyTorch
    // asks the same question, so no table of cards and versions is needed here.
    using Configs = std::vector<std::unique_ptr<Holder>>;
    bool proposals(Holder& graph, Configs& configs) {
        Holder heuristic(*this);
        const cudnnBackendHeurMode_t mode = CUDNN_HEUR_MODE_INSTANT;
        int64_t count = 0;
        if (!heuristic.create(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR)
            || !heuristic.set(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, &graph.value)
            || !heuristic.set(CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, &mode)
            || !heuristic.finish()
            || !check(p_cudnnBackendGetAttribute(heuristic.value, CUDNN_ATTR_ENGINEHEUR_RESULTS,
                CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &count, nullptr), "count plans")) return false;
        std::vector<Desc> raw;
        for (int64_t i = 0; i < count; ++i) {
            configs.push_back(std::make_unique<Holder>(*this));
            if (!configs.back()->create(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR)) return false;
            raw.push_back(configs.back()->value);
        }
        if (raw.empty()) { error = "No cuDNN convolution plan"; return false; }
        return check(p_cudnnBackendGetAttribute(heuristic.value, CUDNN_ATTR_ENGINEHEUR_RESULTS,
            CUDNN_TYPE_BACKEND_DESCRIPTOR, count, &count, raw.data()), "select plans");
    }

    // PyTorch never takes a plan that rounds its inputs, and one with tensor cores
    // only if TF32 is allowed.
    bool allowed(Holder& cfg, bool& yes) {
        Holder engine(*this);
        int64_t count = 0;
        cudnnBackendNumericalNote_t notes[32]{};
        if (!engine.create(CUDNN_BACKEND_ENGINE_DESCRIPTOR)
            || !check(p_cudnnBackendGetAttribute(cfg.value, CUDNN_ATTR_ENGINECFG_ENGINE,
                CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &count, &engine.value), "read engine")
            || !check(p_cudnnBackendGetAttribute(engine.value, CUDNN_ATTR_ENGINE_NUMERICAL_NOTE,
                CUDNN_TYPE_NUMERICAL_NOTE, 32, &count, notes), "read numerical notes")) return false;
        yes = std::none_of(notes, notes + count, [&](auto note) {
            return note == CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS
                || (note == CUDNN_NUMERICAL_NOTE_TENSOR_CORE && !allow_tf32);
        });
        return true;
    }

    // Finalizing fails for a proposal that does not fit. Then the next one gets its turn.
    bool choose(Holder& graph) {
        Configs configs;
        if (!proposals(graph, configs)) return false;
        for (auto& cfg : configs) {
            bool yes = false;
            if (!allowed(*cfg, yes)) return false;
            if (yes && plan.create(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR)
                && plan.set(CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, &handle)
                && plan.set(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, &cfg->value)
                && plan.finish()) return true;
        }
        error = "cuDNN has no plan in full precision for the pitch convolution";
        return false;
    }

    bool build(int frames, void* x, void* w, void* y, void* scratch, size_t capacity) {
        cached_frames = 0;
        pack.clear();
        plan.clear();
        Holder input(*this), weight(*this), output(*this), conv(*this), op(*this), graph(*this);
        int64_t ids[] = {'x', 'w', 'y'};
        if (!tensor(input, ids[0], 1, ci, frames) || !tensor(weight, ids[1], co, ci, taps) ||
            !tensor(output, ids[2], 1, co, frames)) return false;
        int64_t ndim = 2, pad[] = {0, taps/2}, step[] = {1, 1};
        cudnnDataType_t dtype = CUDNN_DATA_FLOAT;
        cudnnConvolutionMode_t mode = CUDNN_CROSS_CORRELATION;
        if (!conv.create(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR)
            || !conv.set(CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, CUDNN_TYPE_INT64, &ndim)
            || !conv.set(CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, &dtype)
            || !conv.set(CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, &mode)
            || !conv.set(CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, CUDNN_TYPE_INT64, pad, 2)
            || !conv.set(CUDNN_ATTR_CONVOLUTION_POST_PADDINGS, CUDNN_TYPE_INT64, pad, 2)
            || !conv.set(CUDNN_ATTR_CONVOLUTION_DILATIONS, CUDNN_TYPE_INT64, step, 2)
            || !conv.set(CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, CUDNN_TYPE_INT64, step, 2)
            || !conv.finish()) return false;
        float alpha = 1.f, beta = 0.f;
        if (!op.create(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR)
            || !op.set(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, CUDNN_TYPE_BACKEND_DESCRIPTOR, &input.value)
            || !op.set(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W, CUDNN_TYPE_BACKEND_DESCRIPTOR, &weight.value)
            || !op.set(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y, CUDNN_TYPE_BACKEND_DESCRIPTOR, &output.value)
            || !op.set(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &conv.value)
            || !op.set(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA, CUDNN_TYPE_FLOAT, &alpha)
            || !op.set(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA, CUDNN_TYPE_FLOAT, &beta)
            || !op.finish() || !graph.create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR)
            || !graph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, &handle)
            || !graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, &op.value)
            || !graph.finish()) return false;
        if (!choose(graph)) return false;
        int64_t count = 0;
        int64_t bytes = -1;
        if (!check(p_cudnnBackendGetAttribute(plan.value, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                CUDNN_TYPE_INT64, 1, &count, &bytes), "get workspace size")) return false;
        if (count != 1 || bytes < 0) {
            error = "cuDNN F0 workspace requirement: " + std::to_string(bytes);
            return false;
        }
        if (static_cast<size_t>(bytes) > capacity) {
            if (static_cast<size_t>(bytes) > extra_capacity) {
                if (extra_workspace) cudaFree(extra_workspace);
                extra_workspace = nullptr;
                extra_capacity = 0;
                cudaError_t rc = cudaMalloc(&extra_workspace, static_cast<size_t>(bytes));
                if (rc != cudaSuccess) {
                    error = std::string("cuDNN workspace allocation failed: ") + cudaGetErrorString(rc);
                    return false;
                }
                extra_capacity = static_cast<size_t>(bytes);
            }
            scratch = extra_workspace;
        }
        workspace_bytes = bytes;
        void* buffers[] = {x, w, y};
        if (!pack.create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR)
            || !pack.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, ids, 3)
            || !pack.set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, buffers, 3)
            || !pack.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, &scratch)
            || !pack.finish()) return false;
        cached_storage = x;
        cached_frames = frames;
        return true;
    }

public:
    const int ci, co, taps;
    PitchDnn(int input=256, int output=256, int width=3)
        : ci(input), co(output), taps(width) {}
    std::string error;
    bool allow_tf32 = false;
    int version = 0;
    int64_t workspace_bytes = 0;
    bool init(cudaStream_t stream, bool with_norm, bool tf32) {
        allow_tf32 = tf32;
        lib = dlopen("libcudnn.so.9", RTLD_NOW | RTLD_LOCAL);
        if (!lib) { error = "Optional cuDNN 9 library unavailable"; return false; }
#define KK_DNN_BIND(F) do { \
    p_##F = reinterpret_cast<decltype(&F)>(dlsym(lib, #F)); \
    if (!p_##F) { error = "Missing cuDNN 9 symbol " #F; return false; } \
} while (false)
        KK_DNN_BIND(cudnnGetVersion);
        KK_DNN_BIND(cudnnCreate);
        KK_DNN_BIND(cudnnDestroy);
        KK_DNN_BIND(cudnnSetStream);
        KK_DNN_BIND(cudnnBackendCreateDescriptor);
        KK_DNN_BIND(cudnnBackendSetAttribute);
        KK_DNN_BIND(cudnnBackendGetAttribute);
        KK_DNN_BIND(cudnnBackendFinalize);
        KK_DNN_BIND(cudnnBackendExecute);
        KK_DNN_BIND(cudnnBackendDestroyDescriptor);
        if (with_norm) {
            KK_DNN_BIND(cudnnCreateTensorDescriptor);
            KK_DNN_BIND(cudnnSetTensor4dDescriptor);
            KK_DNN_BIND(cudnnDestroyTensorDescriptor);
            KK_DNN_BIND(cudnnBatchNormalizationForwardTraining);
        }
#undef KK_DNN_BIND
        version = static_cast<int>(p_cudnnGetVersion());
        if (version / 10000 != 9) { error = "Kokoro pitch needs cuDNN 9"; return false; }
        if (with_norm && (!check(p_cudnnCreateTensorDescriptor(&norm_io), "create norm tensor")
                       || !check(p_cudnnCreateTensorDescriptor(&norm_params), "create norm parameters")))
            return false;
        return check(p_cudnnCreate(&handle), "create handle") &&
               check(p_cudnnSetStream(handle, stream), "bind engine stream");
    }
    void close() {
        pack.clear();
        plan.clear();
        if (extra_workspace) cudaFree(extra_workspace);
        extra_workspace = nullptr;
        if (norm_io) p_cudnnDestroyTensorDescriptor(norm_io);
        if (norm_params) p_cudnnDestroyTensorDescriptor(norm_params);
        norm_io = norm_params = nullptr;
        if (handle) p_cudnnDestroy(handle);
        handle = nullptr;
        if (lib) dlclose(lib);
        lib = nullptr;
    }
    // B=1 with per-utterance statistics, matching KModel InstanceNorm1d.
    // No training state or running estimates are retained.
    bool normalize(int c, int t, float* x, float* y, float* ones, float* zeros) {
        const float one = 1.f, zero = 0.f;
        return norm_io && norm_params &&
            check(p_cudnnSetTensor4dDescriptor(norm_io, CUDNN_TENSOR_NCHW,
                CUDNN_DATA_FLOAT, 1, c, t, 1), "configure norm tensor") &&
            check(p_cudnnSetTensor4dDescriptor(norm_params, CUDNN_TENSOR_NCHW,
                CUDNN_DATA_FLOAT, 1, c, 1, 1), "configure norm parameters") &&
            check(p_cudnnBatchNormalizationForwardTraining(handle, CUDNN_BATCHNORM_SPATIAL,
                &one, &zero, norm_io, x, norm_io, y, norm_params, ones, zeros,
                0., nullptr, nullptr, 1.e-5, nullptr, nullptr), "normalize");
    }
    bool run(int frames, void* x, void* w, void* y, void* scratch, size_t capacity) {
        if ((frames != cached_frames || x != cached_storage) &&
            !build(frames, x, w, y, scratch, capacity)) return false;
        return check(p_cudnnBackendExecute(handle, plan.value, pack.value), "execute");
    }
};
} // namespace
#else
namespace {
constexpr const char* kNoCudnn = "this TinyFused library was built without cuDNN 9, which Kokoro's KModel needs";
struct PitchRnn {
    std::string error = kNoCudnn;
    bool load(cudaStream_t, const float*, int, bool, bool) { return false; }
    bool run(const void*, void*, int) { return false; }
    void close() {}
};
struct PitchDnn {
    const int ci, co, taps;
    PitchDnn(int input=256, int output=256, int width=3)
        : ci(input), co(output), taps(width) {}
    std::string error = kNoCudnn;
    bool allow_tf32 = false;
    int version = 0;
    int64_t workspace_bytes = 0;
    bool init(cudaStream_t, bool, bool) { return false; }
    bool normalize(int, int, float*, float*, float*, float*) { return false; }
    void close() {}
    bool run(int, void*, void*, void*, void*, size_t) { return false; }
};
} // namespace
#endif
