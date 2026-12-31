// SPDX-License-Identifier: MIT
import { gelu } from '../moon_ref.js';

// Convert ONNX filters [out, in, time] to [time * in, out] once at load.
export function kernel(weights, channels, taps) {
  const outputs = weights.length / (channels * taps);
  const matrix = new Float32Array(weights.length);
  for (let o = 0; o < outputs; o++)
    for (let c = 0; c < channels; c++)
      for (let t = 0; t < taps; t++)
        matrix[(t * channels + c) * outputs + o] = weights[(o * channels + c) * taps + t];
  return matrix;
}
export function windows(x, channels, taps, stride) {
  const count = 1 + Math.floor((x.length / channels - taps) / stride);
  const width = channels * taps;
  const out = new Float32Array(count * width);
  for (let i = 0; i < count; i++) {
    const start = i * stride * channels;
    out.set(x.subarray(start, start + width), i * width);
  }
  return out;
}
// InstanceNormalization sees [channel,time], even though the next SIMD
// projection consumes [time,channel]. Match the measured FP32 reduction
// order of each SDK backend. Use centered variance for low-energy clips.
function average(x, channels, lanes, center) {
  const rows = x.length / channels;
  const sums = new Float32Array(lanes);
  for (let c = 0, i = 0; c < channels; c++)
    for (let row = 0; row < rows; row++, i++) {
      const v = x[row * channels + c];
      if (center === undefined) sums[i % lanes] += v;
      else {
        const delta = Math.fround(v - center);
        sums[i % lanes] += Math.fround(delta * delta);
      }
    }
  return Math.fround(sums.reduce((a, b) => Math.fround(a + b), 0) / x.length);
}
export function normalize(x, scale, bias, lanes) {
  const mean = average(x, scale.length, lanes);
  const variance = average(x, scale.length, lanes, mean);
  const f = Math.fround;
  const inv = f(1 / f(Math.sqrt(f(variance + 1e-5))));
  for (let i = 0; i < x.length; i++) {
    const channel = i % scale.length;
    x[i] = (x[i] - mean) * inv * scale[channel] + bias[channel];
  }
}
export function stem(project, w, pcm, lanes) {
  function convolve(x, { channels, taps, stride, matrix, bias }, fn) {
    const rows = windows(x, channels, taps, stride);
    const k = channels * taps;
    const y = project(rows, rows.length / k, k, matrix, matrix.length / k, bias);
    for (let i = 0; i < y.length; i++) y[i] = fn(y[i]);
    return y;
  }
  const first = convolve(pcm, w.conv1, Math.tanh);
  normalize(first, w.scale, w.bias, lanes);
  const second = convolve(first, w.conv2, gelu);
  return convolve(second, w.conv3, gelu);
}
