// SPDX-License-Identifier: MIT
import { createProjection } from '../vit_projection.js';
import { createOrderedGemv } from '../webgpu_core/wasm/ordered_gemv.mjs';

function norm(x, w) {
  const out = new Float32Array(x.length);
  for (let row = 0; row < x.length; row += 512) {
    let sum = 0;
    for (let j = 0; j < 512; j++) sum += x[row + j] ** 2;
    const scale = 1 / Math.sqrt(sum / 512 + 1e-6);
    for (let j = 0; j < 512; j++) out[row + j] = x[row + j] * scale * w[j];
  }
  return out;
}

import { attention } from '../seq2seq/attention.js';
export { attention };
function append(past, next) {
  const out = new Float32Array(past.length + next.length);
  out.set(past);
  out.set(next, past.length);
  return out;
}

export async function wasm(table) {
  const project = await createProjection();
  const gemv = await createOrderedGemv({ split: true });
  if (gemv.path !== 'simd128') throw Error('T5 requires SIMD128');
  const readout = gemv.prepare(table, 32128, 512);
  const ops = {
    norm,
    attention,
    append,
    input: (x) => x,
    linear: (x, w, k) => project(x, x.length / k, k, w, w.length / k),
    relu: (x) => x.map((value) => Math.max(0, value)),
    add: (x, y) => x.map((value, i) => value + y[i]),
    head: (x) => readout(x.map((v) => (v * Math.SQRT1_2) / 16)).slice(),
  };
  return { run: async (build) => build(ops), dispose() {} };
}
