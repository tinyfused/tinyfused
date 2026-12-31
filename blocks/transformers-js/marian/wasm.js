// SPDX-License-Identifier: MIT
import { attention } from '../seq2seq/attention.js';
import { projections } from '../seq2seq/projections.js';
import { layerNormRows } from '../vit_ref.js';

export async function wasm(table) {
  const { gemv, project, relaxed } = await projections();
  const projectLogits = gemv.prepare(table, table.length / 512, 512);
  const ops = {
    input: (x) => x,
    attention: (q, k, v, mask) => attention(q, k, v, mask, 8, 0.125),
    norm: (x, [w, b]) => layerNormRows(x, x.length / 512, 512, w, b, 1e-5),
    linear(x, [w, b], kind, residual) {
      const n = b.length,
        k = w.length / n;
      const out = project(x, x.length / k, k, w, n, b);
      if (kind === 'silu') return out.map((v) => v / (1 + Math.exp(-v)));
      if (residual) for (let i = 0; i < out.length; i++) out[i] += residual[i];
      return out;
    },
    append(past, next) {
      const out = new Float32Array(past.length + next.length);
      out.set(past);
      out.set(next, past.length);
      return out;
    },
    head: (x, _, bias) => projectLogits(x).map((v, i) => v + bias[i]),
  };
  return { relaxed, run: async (build) => build(ops), dispose() {} };
}
