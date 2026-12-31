// SPDX-License-Identifier: MIT
import { createProjection } from './vit_projection.js';
import { gridFor, vitForwardRef } from './vit_ref.js';

export { createProjection };

function patchProjector(weights, project) {
  const { E, patch: { C, P, w, b } } = weights;
  const k = C * P * P;
  const wt = new Float32Array(k * E);
  for (let i = 0; i < wt.length; i++) wt[i] = w[(i % E) * k + Math.floor(i / E)];
  return (_, pixels, height, width) => {
    const patches = new Float32Array(pixels.length);
    let offset = 0;
    for (let y = 0; y < height; y += P) for (let x = 0; x < width; x += P) {
      for (let c = 0; c < C; c++) for (let r = 0; r < P; r++) {
        const start = ((c * height + y + r) * width + x);
        patches.set(pixels.subarray(start, start + P), offset);
        offset += P;
      }
    }
    return project(patches, pixels.length / k, k, wt, E, b);
  };
}

function probabilities(scores, rows, padded, scale) {
  const probs = new Float32Array(rows * rows);
  for (let i = 0; i < rows; ++i) {
    const row = scores.subarray(i * padded, i * padded + rows);
    let max = -Infinity, sum = 0;
    for (const value of row) max = Math.max(value, max);
    for (let j = 0; j < rows; ++j) {
      const value = Math.exp((row[j] - max) * scale);
      probs[i * rows + j] = value;
      sum += value;
    }
    for (let j = 0; j < rows; ++j) probs[i * rows + j] /= sum;
  }
  return probs;
}

function head(qkv, rows, width, d, offset) {
  const padded = Math.ceil(rows / 16) * 16;
  const q = new Float32Array(rows*d), v = new Float32Array(rows*d);
  const k = new Float32Array(d*padded);
  for (let r = 0; r < rows; ++r) {
    const start = r*3*width + offset;
    q.set(qkv.subarray(start, start + d), r*d);
    v.set(qkv.subarray(start + 2*width, start + 2*width + d), r*d);
    for (let j = 0; j < d; ++j) k[j*padded + r] = qkv[start + width + j];
  }
  return { q, k, v, padded };
}

function attention(project, qkv, rows, width, heads, scale) {
  const d = width / heads;
  const output = new Float32Array(rows * width);
  for (let offset = 0; offset < width; offset += d) {
    const { q, k, v, padded } = head(qkv, rows, width, d, offset);
    const scores = project(q, rows, d, k, padded);
    const context = project(probabilities(scores, rows, padded, scale), rows, rows, v, d);
    for (let r = 0; r < rows; ++r) {
      output.set(context.subarray(r*d, (r+1)*d), r*width + offset);
    }
  }
  return output;
}

export async function createVitWasm(weights) {
  const project = await createProjection();
  const ops = { project, attend: attention.bind(null, project), patch: patchProjector(weights, project) };
  return {
    forward(pixels, batch, height, width) {
      const length = height * width * weights.patch.C;
      if (pixels.length !== length * batch) throw new RangeError('ViT input shape');
      const grid = gridFor(weights, height, width);
      if (grid.reason) throw new RangeError(grid.reason);
      const S = 1 + grid.gh * grid.gw;
      const last = new Float32Array(batch * S * weights.E);
      for (let i = 0; i < batch; ++i) {
        const image = pixels.subarray(i * length, (i + 1) * length);
        last.set(vitForwardRef(weights, image, height, width, ops).last, i * S * weights.E);
      }
      return { S, last };
    },
  };
}
