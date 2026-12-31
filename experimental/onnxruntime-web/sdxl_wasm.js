// SPDX-License-Identifier: MIT
import { simdGraph } from './simd_graph.js';
import { encoder } from './simd_encoder.js';
import { builder } from './sr_wasm.js';
import { layout, lower } from './sdxl.js';

export function postQuant(m, src, dst, [w, b]) {
  for (let row = 0; row < 256; row++)
    for (let c = 0; c < 4; c++) {
      let value = b[c];
      for (let k = 0; k < 4; k++) value += m[src + k * 256 + row] * w[c * 4 + k];
      m[dst + row * 4 + c] = value;
    }
}

function moments(m, src, count, channels) {
  const mean = new Float64Array(32), inv = new Float64Array(32);
  const width = channels / 32, size = count / 32;
  for (let row = src; row < src + count; row += channels)
    for (let g = 0; g < 32; g++) {
      const start = row + g * width;
      for (let j = start; j < start + width; j++) {
        const value = m[j];
        mean[g] += value;
        inv[g] += value * value;
      }
    }
  for (let g = 0; g < 32; g++) {
    mean[g] /= size;
    inv[g] = 1 / Math.sqrt(inv[g] / size - mean[g] * mean[g] + 1e-6);
  }
  return { mean, inv };
}

export function normalize(m, src, dst, count, [w, b], activate) {
  const c = w.length, width = c / 32;
  const { mean, inv } = moments(m, src, count, c);
  for (let i = 0; i < count; i += c)
    for (let j = 0; j < c; j++) {
      const group = Math.floor(j / width);
      const value = (m[src + i + j] - mean[group]) * inv[group] * w[j] + b[j];
      m[dst + i + j] = activate ? value / (1 + Math.exp(-value)) : value;
    }
}

export function compile(bytes) {
  return simdGraph((f, allocate, steps) => {
    const ops = builder(f, allocate, steps);
    ops.post = (dst, src, params) => steps.push((m) => postQuant(m, src, dst, params));
    ops.norm = (dst, src, params, act) =>
      steps.push((m) => normalize(m, src.handle, dst.handle, dst.count, params, act));
    return lower(bytes, ops, encoder(f, allocate, steps, layout));
  });
}
