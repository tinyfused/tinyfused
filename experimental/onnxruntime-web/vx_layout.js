// SPDX-License-Identifier: MIT

// AudioVAE turns 64 latent channels per frame into 1,920 samples. The shared
// matrix kernel needs five rows. At 256 frames, about ten seconds, the largest
// activation still fits the default binding and dispatch limits of WebGPU.
export const channels = 64, samples = 1920;
export const minFrames = 5, maxFrames = 256;
export const strides = [8, 6, 5, 2, 2, 2];
export const dilations = [1, 3, 9];
export const taps = 7;

// Channels before upsampling stage i. Each stage halves them.
export const widthOf = (i) => 2048 >> i;

// sin(r) = r + r^3 (c0 + r^2 (c1 + ...)) for |r| <= pi/2, and pi in three
// parts. Small multiples of the first two parts are exact in FP32.
export const sine = [-1 / 6, 1 / 120, -1 / 5040, 1 / 362880, -1 / 39916800];
export const pi = [3.140625, 9.67502593994140625e-4, 1.509957990978376432e-7];

// Activations are rows of time, `rate` rows per latent frame. A step reads
// register `from` and writes register `to`. A transposed convolution of stride
// s has 2s taps, so each input row and its predecessor give s output rows:
// one matrix product over windows of two rows. The snake in front of it writes
// one leading row of zeros, the past of the first window.
function upsample(rate, width, { snake, up }, stride) {
  return [
    { op: 'snake', from: 'x', to: 'y', rate, width, lead: 1, ...snake },
    { op: 'linear', from: 'y', to: 'x', rate, width, span: 2, out: (stride * width) / 2, ...up },
  ];
}

function residual(rate, width, { first, conv, second, mix }, dilation) {
  return [
    { op: 'snake', from: 'x', to: 'y', rate, width, lead: 0, ...first },
    { op: 'depthwise', from: 'y', to: 'z', rate, width, dilation, ...conv },
    { op: 'snake', from: 'z', to: 'y', rate, width, lead: 0, ...second },
    { op: 'linear', from: 'y', to: 'z', rate, width, span: 1, out: width, ...mix },
    { op: 'add', from: 'z', to: 'x', rate, width },
  ];
}

export function program({ first, expand, stages, last, wave }) {
  const steps = [
    { op: 'depthwise', from: 'latent', to: 'y', rate: 1, width: channels, dilation: 1, ...first },
    { op: 'linear', from: 'y', to: 'x', rate: 1, width: channels, span: 1, out: widthOf(0), ...expand },
  ];
  let rate = 1;
  for (const [i, stage] of stages.entries()) {
    steps.push(...upsample(rate, widthOf(i), stage, strides[i]));
    rate *= strides[i];
    for (const [j, unit] of stage.units.entries())
      steps.push(...residual(rate, widthOf(i + 1), unit, dilations[j]));
  }
  const width = widthOf(strides.length);
  return [
    ...steps,
    { op: 'snake', from: 'x', to: 'y', rate, width, lead: 0, ...last },
    { op: 'depthwise', from: 'y', to: 'z', rate, width, dilation: 1, ...wave },
    { op: 'sum', from: 'z', to: 'pcm', rate, width, out: 1 },
  ];
}

// Values that one register must hold for a latent of `frames` frames.
export const capacity = (steps, frames) =>
  Math.max(...steps.map(({ rate, width, out = width, lead = 0 }) => (frames * rate + lead) * out));

// Replace the parameters of a step by handles into WASM or device memory.
export function placed(step, constant) {
  return Object.fromEntries(Object.entries(step).map(([key, value]) =>
    [key, value instanceof Float32Array ? constant(value, key, step) : value]));
}

// ORT stores a latent by channel, the kernels by frame.
export function byFrame(latent) {
  const frames = latent.length / channels, x = new Float32Array(latent.length);
  for (let c = 0; c < channels; c++)
    for (let t = 0; t < frames; t++) x[t * channels + c] = latent[c * frames + t];
  return x;
}
