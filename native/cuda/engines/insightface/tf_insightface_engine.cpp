// SPDX-License-Identifier: MIT
#define TF_PLAN_PREFIX tf_if
#define TF_PLAN_INSIGHTFACE

// Each thread packs three taps for four NHWC channels. Keep ky parallel
// so even the final 7x7x512 stage has 147 blocks of 128 threads.
// Before that it adds the shortcut, whose sum the middle tap stores, and scales or bends the value.
static constexpr const char* face_cuda = R"CUDA(
extern "C" __global__ void if_patches_3x3(const float4* x, void* out, Step s,
                                          unsigned first_row, int half_out, const float4* shortcut,
                                          float4* total, const float4* scale, const float4* shift) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= unsigned(s.count) / 12) return;
    const unsigned ci4 = unsigned(s.p[4]) / 4;
    const unsigned stripe = i / ci4, c = i % ci4;
    const unsigned row = first_row + stripe / 3, ky = stripe % 3;
    const unsigned h = s.p[0], w = s.p[1], ow = s.p[3];
    const unsigned iy = row / ow * s.p[8] + ky - 1;
    const unsigned x0 = row % ow * s.p[9];
    #pragma unroll
    for (unsigned kx = 0; kx < 3; ++kx) {
        const unsigned ix = x0 + kx - 1;
        float4 value = make_float4(0, 0, 0, 0);
        if (iy < h && ix < w) {
            const unsigned at = (iy * w + ix) * ci4 + c;
            value = x[at];
            if (shortcut) {
                const float4 r = shortcut[at];
                value = make_float4(value.x + r.x, value.y + r.y, value.z + r.z, value.w + r.w);
                if (ky == 1 && kx == 1) total[at] = value;
            }
            if (scale) {
                const float4 a = scale[c];
                if (shift) {
                    const float4 b = shift[c];
                    value = make_float4(fmaf(value.x, a.x, b.x), fmaf(value.y, a.y, b.y),
                                        fmaf(value.z, a.z, b.z), fmaf(value.w, a.w, b.w));
                } else {
                    value = make_float4(value.x < 0 ? value.x * a.x : value.x, value.y < 0 ? value.y * a.y : value.y,
                                        value.z < 0 ? value.z * a.z : value.z, value.w < 0 ? value.w * a.w : value.w);
                }
            }
        }
        const unsigned dst = (stripe * 3 + kx) * ci4 + c;
        if (half_out) static_cast<uint2*>(out)[dst] = tf_pack_float4_u2(value);
        else static_cast<float4*>(out)[dst] = value;
    }
}

// The embedding layer reads 25,088 weights per output. A block of 256 threads shares one row.
extern "C" __global__ void if_row_linear(const float4* x, const float4* w, const float* b, float* out, Step s) {
    const int width = s.p[1] / 4, col = blockIdx.x, row = blockIdx.y;
    __shared__ float part[8];
    x += row * width;
    w += col * width;
    float sum = 0;
    for (int k = threadIdx.x; k < width; k += 256) {
        const float4 a = x[k], c = w[k];
        sum += a.x * c.x + a.y * c.y + a.z * c.z + a.w * c.w;
    }
    sum = WARP_SUM(sum);
    if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x) return;
    for (int i = 1; i < 8; ++i) sum += part[i];
    out[row * s.p[2] + col] = sum + b[col];
}
)CUDA";

#include "../turn_detect/tf_turn_detect_engine.cpp"
