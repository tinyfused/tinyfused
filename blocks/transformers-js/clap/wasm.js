// SPDX-License-Identifier: MIT
import { createProjection } from '../vit_projection.js';
import { layerNormRows, geluRef } from '../vit_ref.js';
import { attention } from '../seq2seq/attention.js';
import { merge, attendWindows, windowLayout } from './windows.js';

export async function wasm() {
  const product = await createProjection();
  const ops = {
    input: (x) => x,
    norm: (x, [w, b], eps = 1e-5) => layerNormRows(x, x.length / w.length, w.length, w, b, eps),
    linear(x, [w, b], residual, activation) {
      const k = w.length / b.length;
      const out = product(x, x.length / k, k, w, b.length, b);
      if (residual) for (let i = 0; i < out.length; i++) out[i] += residual[i];
      if (activation === 'gelu') return out.map(geluRef);
      if (activation === 'relu') return out.map((n) => Math.max(0, n));
      return out;
    },
    textAttention(q, k, v) {
      const length = q.length / 768;
      return attention(q, k, v, new Float32Array(length * length * 12), 12, 0.125);
    },
    windows: (q, k, v, bias, size, shift) =>
      attendWindows(q, k, v, bias, windowLayout(size, shift)),
    merge,
    tanh: (x) => x.map(Math.tanh),
    first: (x) => x.slice(0, 768),
    mean(x) {
      const out = new Float32Array(768);
      for (let i = 0; i < x.length; i++) out[i % 768] += x[i] / 64;
      return out;
    },
  };
  return { run: async (build) => build(ops), dispose() {} };
}
