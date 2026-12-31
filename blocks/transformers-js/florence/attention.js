// SPDX-License-Identifier: MIT
import { softmax } from '../seq2seq/attention.js';

// DaViT uses 32 channels per head and 12 x 12 spatial windows.
// Channel attention transposes Q and V instead of K.
export function transpose(x, rows, width) {
  const y = new Float32Array(x.length);
  for (let r = 0; r < rows; r++) {
    for (let j = 0; j !== width; j++) y[j * rows + r] = x[r * width + j];
  }
  return y;
}

function head(project, qkv, offsets, width, scale, channel, h) {
  const n = offsets.length;
  const q = new Float32Array(n * 32);
  const k = new Float32Array(n * 32);
  const v = new Float32Array(n * 32);
  for (const i of offsets.keys()) {
    const pos = offsets[i] * 3 + h;
    for (let j = 0; j !== 32; j++) {
      q[i * 32 + j] = qkv[pos + j] * scale;
      k[i * 32 + j] = qkv[pos + width + j];
      v[i * 32 + j] = qkv[pos + 2 * width + j];
    }
  }
  const scores = channel
    ? project(transpose(q, n, 32), 32, n, k, 32)
    : project(q, n, 32, transpose(k, n, 32), n);
  const size = channel ? 32 : n;
  for (let row = 0; row !== size; row++) {
    const start = row * size;
    softmax(scores.subarray(start, start + size));
  }
  return channel ? project(v, n, 32, transpose(scores, 32, 32), 32) : project(scores, n, n, v, 32);
}

export function attention(project, qkv, side, width, channel, scale) {
  const out = new Float32Array(side * side * width);
  const span = channel ? side : 12;
  const offsets = new Uint32Array(span * span);
  for (let row = 0; row < side; row += span) {
    for (let col = 0; col < side; col += span) {
      for (const i of offsets.keys()) {
        const pos = (row + Math.floor(i / span)) * side + col + (i % span);
        offsets[i] = pos * width;
      }
      for (let h = 0; h < width; h += 32) {
        const values = head(project, qkv, offsets, width, scale, channel, h);
        for (const i of offsets.keys()) out.set(values.subarray(i * 32, i * 32 + 32), offsets[i] + h);
      }
    }
  }
  return out;
}
