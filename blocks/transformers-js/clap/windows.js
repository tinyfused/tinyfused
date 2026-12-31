// SPDX-License-Identifier: MIT
import { softmax } from '../seq2seq/attention.js';

// Swin alternates regular and shifted 8x8 windows. Mark the wrapped
// quadrants separately so a query never sees the opposite image edge.
export function windowLayout(size, shifted) {
  const offset = shifted && size > 8 ? 4 : 0;
  const indices = new Uint32Array(size * size),
    regions = new Uint32Array(size * size);
  for (let i = 0; i < indices.length; i++) {
    const win = i >> 6;
    const row = Math.floor(win / (size / 8)) * 8 + ((i >> 3) & 7) + offset;
    const col = ((win * 8) % size) + (i & 7) + offset;
    indices[i] = (row % size) * size + (col % size);
    regions[i] = Number(row >= size) * 2 + Number(col >= size);
  }
  return { indices, regions };
}

export function merge(x, size, d) {
  const out = new Float32Array(x.length);
  for (let i = 0; i < size * size; i++) {
    const group = i >> 2,
      row = Math.floor(group / (size / 2)) * 2 + (i & 1);
    const col = 2 * (group % (size / 2)) + ((i >> 1) & 1);
    const first = (row * size + col) * d;
    out.set(x.subarray(first, first + d), i * d);
  }
  return out;
}

function distribution(q, k, bias, layout, i, head, d, p) {
  const { indices, regions } = layout;
  const query = indices[i] * d + 24 * head;
  const start = i & ~63;
  const table = head * 4096 + (i & 63) * 64;
  for (let j = 0; j < 64; j++) {
    const key = indices[start + j] * d + 24 * head;
    let dot = 0;
    for (let n = 0; n < 24; n++) dot += q[query + n] * k[key + n];
    const mask = regions[i] === regions[start + j] ? 0 : -100;
    p[j] = dot / Math.sqrt(24) + bias[table + j] + mask;
  }
  softmax(p);
}

export function attendWindows(q, k, v, bias, layout) {
  const { indices } = layout,
    d = q.length / indices.length;
  const out = new Float32Array(q.length),
    p = new Float32Array(64);
  for (let i = 0; i < indices.length; i++)
    for (let h = 0; h < d / 24; h++) {
      distribution(q, k, bias, layout, i, h, d, p);
      const dst = indices[i] * d + h * 24;
      for (let j = 0; j < 64; j++) {
        const src = indices[(i & ~63) + j] * d + h * 24;
        for (let n = 0; n < 24; n++) out[dst + n] += p[j] * v[src + n];
      }
    }
  return out;
}
