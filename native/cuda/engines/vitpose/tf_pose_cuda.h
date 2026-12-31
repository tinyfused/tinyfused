// SPDX-License-Identifier: MIT
#pragma once

// CUDA kernels for ViTPose plans. The generic interpreter keeps the pointwise operations.
namespace tfpose {
constexpr const char* shader = R"CUDA(
extern "C" __global__ void pose_norm(const float* x, const float* w, const float* b, float* out, Step s) {
    const int d = s.p[1], lane = threadIdx.x;
    x += blockIdx.x * d;
    out += blockIdx.x * d;
    const float shift = x[0];
    float mean = 0, square = 0;
    for (int j = lane; j < d; j += 32) {
        const float a = x[j] - shift;
        mean += a;
        square = fmaf(a, a, square);
    }
    mean = WARP_SUM(mean) / float(d);
    square = WARP_SUM(square) / float(d);
    const float inv = 1.0f / sqrtf(fmaf(-mean, mean, square) + AS_FLOAT(s.p[4]));
    for (int j = lane; j < d; j += 32) out[j] = fmaf(x[j] - shift, inv, -mean * inv) * w[j] + b[j];
}

// Each thread owns one query, so a dot product needs no shuffles. Blocks of 16 keys share
// one copy in shared memory and update the row softmax online.
template<int D>
GPU_FN void pose_attend(const float* q, const float* k, const float* v, float* out, const Step& s) {
    constexpr int queries = 32, tile = 16, vectors = D / 4;
    __shared__ __align__(16) float keys[tile * D], values[tile * D];
    const int rows = s.p[0], count = s.p[1], heads = s.p[2], shared_heads = s.p[3];
    const int lane = threadIdx.x, head = blockIdx.x % heads;
    const int query = blockIdx.x / heads * queries + lane;
    const bool live = query < rows;
    const int at = (query * heads + head) * D;
    k += head / (heads / shared_heads) * D;
    v += head / (heads / shared_heads) * D;
    const float scale = 1.0f / sqrtf(float(D));
    float x[D], sum[D];
    #pragma unroll
    for (int d = 0; d < D; ++d) {
        x[d] = live ? q[at + d] * scale : 0;
        sum[d] = 0;
    }
    float peak = -AS_FLOAT(0x7f800000), total = 0;
    for (int first = 0; first < count; first += tile) {
        for (int j = lane; j < tile * vectors; j += 32) {
            const int key = first + j / vectors;
            float4 a = make_float4(0, 0, 0, 0), b = a;
            if (key < count) {
                a = reinterpret_cast<const float4*>(k + key * shared_heads * D)[j % vectors];
                b = reinterpret_cast<const float4*>(v + key * shared_heads * D)[j % vectors];
            }
            reinterpret_cast<float4*>(keys)[j] = a;
            reinterpret_cast<float4*>(values)[j] = b;
        }
        __syncwarp();
        float scores[tile], next = peak;
        #pragma unroll
        for (int key = 0; key < tile; ++key) {
            float dot = 0;
            #pragma unroll
            for (int j = 0; j < vectors; ++j) {
                const float4 a = reinterpret_cast<const float4*>(keys)[key * vectors + j];
                dot += x[4*j] * a.x + x[4*j+1] * a.y + x[4*j+2] * a.z + x[4*j+3] * a.w;
            }
            scores[key] = first + key < count ? dot : -AS_FLOAT(0x7f800000);
            next = fmaxf(next, scores[key]);
        }
        const float past = expf(peak - next);
        total *= past;
        #pragma unroll
        for (int d = 0; d < D; ++d) sum[d] *= past;
        #pragma unroll
        for (int key = 0; key < tile; ++key) {
            const float p = expf(scores[key] - next);
            total += p;
            #pragma unroll
            for (int j = 0; j < vectors; ++j) {
                const float4 b = reinterpret_cast<const float4*>(values)[key * vectors + j];
                sum[4*j] += p * b.x;
                sum[4*j+1] += p * b.y;
                sum[4*j+2] += p * b.z;
                sum[4*j+3] += p * b.w;
            }
        }
        peak = next;
        __syncwarp();
    }
    if (!live) return;
    #pragma unroll
    for (int d = 0; d < D; ++d) out[at + d] = sum[d] / total;
}

extern "C" __global__ void pose_attention(const float* q, const float* k, const float* v, float* out, Step s) {
    if (s.p[4] == 32) pose_attend<32>(q, k, v, out, s);
    else pose_attend<64>(q, k, v, out, s);
}

GPU_FN void pose_store(void* out, int i, float4 v, int half_out) {
    if (half_out) {
        static_cast<__half2*>(out)[2*i] = __floats2half2_rn(v.x, v.y);
        static_cast<__half2*>(out)[2*i+1] = __floats2half2_rn(v.z, v.w);
    } else {
        static_cast<float4*>(out)[i] = v;
    }
}

// A 4x4 transposed convolution with stride 2 meets a 2x2 window of input pixels at every
// output. The other 12 taps are zero. One row of the GEMM is one window, shared by the
// filters of all four output parities.
extern "C" __global__ void pose_windows(const float4* x, void* out, Step s, int half_out) {
    const int h = s.p[0], w = s.p[1], c4 = s.p[4] / 4;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (h + 1) * (w + 1) * 4 * c4) return;
    const int window = i / (4 * c4), tap = i / c4 % 4;
    const int row = window / (w + 1) - 1 + tap / 2, col = window % (w + 1) - 1 + tap % 2;
    float4 v = make_float4(0, 0, 0, 0);
    if (unsigned(row) < unsigned(h) && unsigned(col) < unsigned(w)) v = x[(row * w + col) * c4 + i % c4];
    pose_store(out, i, v, half_out);
}

extern "C" __global__ void pose_filters(const float4* w, void* out, Step s, int half_out) {
    const int c4 = s.p[4] / 4, co = s.p[5];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 16 * co * c4) return;
    const int filter = i / (4 * c4), tap = i / c4 % 4, parity = filter / co;
    const int ky = 3 - parity / 2 - tap / 2 * 2, kx = 3 - parity % 2 - tap % 2 * 2;
    pose_store(out, i, w[(filter % co * 16 + ky * 4 + kx) * c4 + i % c4], half_out);
}

extern "C" __global__ void pose_scatter(const float4* product, const float4* bias, float4* out, Step s) {
    const int w = s.p[1], ow = s.p[3], c4 = s.p[5] / 4;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.p[2] * ow * c4) return;
    const int c = i % c4, col = i / c4 % ow, row = i / (c4 * ow);
    const int window = (row / 2 + row % 2) * (w + 1) + col / 2 + col % 2;
    const float4 v = product[(window * 4 + row % 2 * 2 + col % 2) * c4 + c], b = bias[c];
    out[i] = make_float4(v.x + b.x, v.y + b.y, v.z + b.z, v.w + b.w);
}
)CUDA";

class Kernels {
    tfcuda::Context& ctx;
    const bool half;
    CUfunction norm, attention, patches, bias, windows, filters, scatter;
    // Input rows, GEMM output and regrouped filters, the filters indexed by plan step.
    void *input = nullptr, *product = nullptr;
    std::vector<void*> regrouped;

    void launch(CUfunction fn, unsigned blocks, unsigned threads, void** args) {
        if (!tfcuda::launch_kernel(ctx, fn, blocks, 1, 1, threads, 1, 1, 0, args))
            throw std::runtime_error(ctx.last_error);
    }

    void items(CUfunction fn, int n, void** args) { launch(fn, (n + 127) / 128, 128, args); }

    static bool transposed(const v02::Step& s) {
        constexpr int shape[] = {4, 4, 2, 2, 1, 1, 1, 1};
        const auto* p = s.p;
        return s.op == 7 && std::equal(shape, shape + 8, p + 6) && p[2] == 2 * p[0] &&
               p[3] == 2 * p[1] && p[4] % 4 == 0 && p[5] % 4 == 0;
    }

    static bool dense(const v02::Step& s) {
        const auto g = v02::gemm_shape(s);
        return g.rows >= 16 && g.cols >= 16 && g.width >= 32;
    }

    void upsample(const float* x, void* w, const float* b, float* y, v02::Step s) {
        const auto* p = s.p;
        const int rows = (p[0] + 1) * (p[1] + 1), width = 4 * p[4], cols = 4 * p[5];
        const auto type = half ? CUDA_R_16F : CUDA_R_32F;
        int half_out = half;
        void* gather[] = {&x, &input, &s, &half_out};
        items(windows, rows * p[4], gather);
        if (!tfcuda::lt_gemm_nt(ctx, rows, cols, width, type, input, type, w, CUDA_R_32F, product))
            throw std::runtime_error(ctx.last_error);
        void* spread[] = {&product, &b, &y, &s};
        items(scatter, p[2] * p[3] * p[5] / 4, spread);
    }

    void multiply(const float* x, const float* w, const float* b, float* y, v02::Step s) {
        auto g = v02::gemm_shape(s);
        if (s.op == 7) {
            int offset = 0;
            s.count = g.rows * g.width;
            void* args[] = {&x, &input, &s, &offset};
            items(patches, s.count, args);
            x = static_cast<const float*>(input);
        }
        const bool fuse = ctx.sm_arch >= 80;
        if (!tfcuda::lt_gemm_nt(ctx, g.rows, g.cols, g.width, CUDA_R_32F, x, CUDA_R_32F, w,
                CUDA_R_32F, y, 1, 0, fuse ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT,
                fuse ? b : nullptr)) throw std::runtime_error(ctx.last_error);
        if (!fuse) {
            int n = g.rows * g.cols;
            void* args[] = {&y, &b, &n, &g.cols};
            items(bias, n, args);
        }
    }

    template<class Load>
    Kernels(tfcuda::Context& context, const v02::Plan& plan, bool mixed, Load load)
        : ctx(context), half(mixed), norm(load("pose_norm")), attention(load("pose_attention")),
          patches(load("v02_patches")), bias(load("v02_bias")), windows(load("pose_windows")),
          filters(load("pose_filters")), scatter(load("pose_scatter")), regrouped(plan.dispatches.size()) {}

public:
    // The delegated constructor completes the object, so an exception in this body still runs the
    // destructor, which frees the blocks allocated so far.
    template<class Load, class Source>
    Kernels(tfcuda::Context& context, const v02::Plan& plan, bool mixed, Load load, Source source)
        : Kernels(context, plan, mixed, load) {
        size_t in = 0, out = 0;
        const size_t element = half ? 2 : 4;
        for (size_t i = 0; i < plan.dispatches.size(); ++i) {
            const auto& op = plan.dispatches[i];
            auto s = op.step;
            const auto* p = s.p;
            if (transposed(s) && op.sources[1].weight) {
                const size_t rows = size_t(p[0] + 1) * (p[1] + 1), taps = 4 * size_t(p[4]);
                in = std::max(in, rows * taps * element);
                out = std::max(out, rows * 4 * p[5] * sizeof(float));
                allocate(&regrouped[i], 4 * p[5] * taps * element);
                const float* w = source(op.sources[1]);
                int half_out = half;
                void* args[] = {&w, &regrouped[i], &s, &half_out};
                items(filters, 4 * p[5] * p[4], args);
            } else if (!half && s.op == 7 && dense(s)) {
                const auto g = v02::gemm_shape(s);
                in = std::max(in, size_t(g.rows) * g.width * sizeof(float));
            }
        }
        if (in) allocate(&input, in);
        if (out) allocate(&product, out);
    }

    ~Kernels() {
        for (void* p : regrouped) if (p) cudaFree(p);
        if (input) cudaFree(input);
        if (product) cudaFree(product);
    }

    bool encode(size_t index, v02::Step s, const float** src, float* dst) {
        const auto* p = s.p;
        for (int j = 0; j < 3; ++j) if (uintptr_t(src[j]) & 15) return false;
        if (uintptr_t(dst) & 15) return false;
        if (regrouped[index]) {
            upsample(src[0], regrouped[index], src[2], dst, s);
        } else if (s.op == 9 && !p[5] && !p[6] && (p[4] == 32 || p[4] == 64)) {
            void* args[] = {src, src + 1, src + 2, &dst, &s};
            launch(attention, (p[0] + 31) / 32 * p[2], 32, args);
        } else if (!half && s.op == 4 && !p[2] && !p[3]) {
            void* args[] = {src, src + 1, src + 2, &dst, &s};
            launch(norm, p[0], 32, args);
        } else if (!half && dense(s)) {
            multiply(src[0], src[1], src[2], dst, s);
        } else {
            return false;
        }
        return true;
    }

private:
    void allocate(void** p, size_t bytes) {
        if (cudaMalloc(p, bytes) != cudaSuccess) throw std::runtime_error("ViTPose CUDA allocation failed");
    }
};
} // namespace tfpose
