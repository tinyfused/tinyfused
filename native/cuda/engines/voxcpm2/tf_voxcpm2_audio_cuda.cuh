// SPDX-License-Identifier: MIT
// Stateless FP32 operations of the offline VoxCPM2 AudioVAE decoder on the SDK's
// contiguous [channel, time] tensors. A whole utterance starts with zero history.
// Each thread computes one output value.
struct AudioShape { int channels, frames, step; };

#define AUDIO_KERNEL extern "C" __global__ __launch_bounds__(256)
#define AUDIO_INDEX (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x))

// Two operands per output, in one signature so that one launcher serves every
// operation. The snake operation has no bias.
AUDIO_KERNEL void vox_audio_snake(const float* x, const float* alpha, const float*,
                                  float* y, AudioShape p) {
    int i = AUDIO_INDEX;
    if (i >= p.channels * p.frames) return;
    float a = alpha[i / p.frames];
    float s = sinf(a * x[i]);
    y[i] = x[i] + s * s / (a + 1e-9f);
}

// Causal depthwise convolution of width 7. step is the dilation.
AUDIO_KERNEL void vox_audio_depth(const float* x, const float* w, const float* bias,
                                  float* y, AudioShape p) {
    int i = AUDIO_INDEX;
    if (i >= p.channels * p.frames) return;
    int channel = i / p.frames, t = i % p.frames;
    float sum = bias[channel];
    for (int tap = 0; tap < 7; ++tap) {
        int lag = (6 - tap) * p.step;
        if (t >= lag) sum = fmaf(x[i - lag], w[channel * 7 + tap], sum);
    }
    y[i] = sum;
}

// Second half of a transposed convolution whose kernel spans two hops. x holds
// one row [channels][2 * step] per input frame, already multiplied by the weights.
// step is the stride. The final hop of the last row is trimmed.
AUDIO_KERNEL void vox_audio_overlap(const float* x, const float*, const float* bias,
                                    float* y, AudioShape p) {
    int i = AUDIO_INDEX;
    if (i >= p.channels * p.frames) return;
    int channel = i / p.frames, t = i % p.frames;
    int row = t / p.step, width = 2 * p.step * p.channels;
    int j = row * width + channel * 2 * p.step + t % p.step;
    float past = row ? x[j - width + p.step] : 0.0f;
    y[i] = x[j] + past + bias[channel];
}
