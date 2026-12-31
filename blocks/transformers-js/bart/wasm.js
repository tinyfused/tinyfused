// SPDX-License-Identifier: MIT
import { createProjection, usesFma } from '../vit_projection.js';
import { arithmetic } from './arithmetic.js';

function projections(project, width) {
  const cache = new WeakMap();
  // ORT packs each K panel independently, then adds the partial products
  // in order. Retain the same panel views for the WASM tile's weight cache.
  return (x, [w, bias]) => {
    const n = bias.length,
      k = w.length / n,
      rows = x.length / k;
    if (!cache.has(w)) {
      cache.set(
        w,
        Array.from({ length: k / width }, (_, i) => w.subarray(i * width * n, (i + 1) * width * n)),
      );
    }
    const input = new Float32Array(rows * width);
    const out = new Float32Array(rows * n);
    for (const [i, panel] of cache.get(w).entries()) {
      for (let r = 0; r < rows; r++) {
        const offset = r * k + i * width;
        input.set(x.subarray(offset, offset + width), r * width);
      }
      const y = project(input, rows, width, panel, n);
      for (let j = 0; j < out.length; j++) out[j] += y[j];
    }
    for (let j = 0; j < out.length; j++) out[j] += bias[j % n];
    return out;
  };
}

function attention({ madd, softmax }) {
  return (q, k, v, mask) => {
    const out = new Float32Array(q.length);
    const n = k.length / 1024,
      p = new Float32Array(n);
    for (let row = 0; row < n; row++) {
      for (let h = 0; h < 16; h++) {
        const off = row * 1024 + h * 64;
        for (let t = 0; t < n; t++) {
          const key = t * 1024 + h * 64;
          let sum = 0;
          for (let j = 0; j < 64; j++) sum = madd(q[off + j], k[key + j], sum);
          p[t] = sum * 0.125 + mask[(row * n + t) * 16 + h];
        }
        softmax(p);
        for (let j = 0; j < 64; j++) {
          let sum = 0;
          for (let t = 0; t < n; t++) sum = madd(p[t], v[t * 1024 + h * 64 + j], sum);
          out[off + j] = sum;
        }
      }
    }
    return out;
  };
}

export async function wasm(fused = false) {
  const matrix = await createProjection({ relaxed: fused });
  if (fused && !usesFma(matrix)) throw Error('BART ARM64 needs fused SIMD');
  const math = arithmetic(fused);
  const project = projections(matrix, math.panel);
  const ops = {
    input: (x) => x,
    norm: math.norm,
    attention: attention(math),
    linear(x, weights, kind, residual) {
      const out = project(x, weights);
      if (kind === 'gelu') return out.map(math.gelu);
      if (residual) for (let i = 0; i < out.length; i++) out[i] += residual[i];
      return out;
    },
    // Gemm takes the last row, uses transposed weights and seeds the
    // accumulator with the bias. Only the hidden projection uses tanh.
    head(x, [w, bias]) {
      const row = x.subarray(-1024);
      const out = bias.slice();
      for (let i = 0; i < out.length; i++) {
        for (let k = 0; k < 1024; k += math.panel) {
          let sum = 0;
          for (let j = k; j < k + math.panel; j++) sum = math.madd(row[j], w[i * 1024 + j], sum);
          out[i] += sum;
        }
      }
      return out.length === 3 ? out : out.map(math.tanh);
    },
  };
  return { run: async (build) => build(ops), dispose() {} };
}
