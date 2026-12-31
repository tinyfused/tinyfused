// SPDX-License-Identifier: MIT
// Packed five-row speech attention. Only one tile of scores is live.
// Time is padded to 16 keys and each value head to 16 channels.
import { moduleBytes } from '../webgpu_core/wasm/encoder.mjs';
import { tile } from '../vit_projection.js';
import { softmax } from './speech_softmax.js';

const rows = 5,
  panel = 16;
const roundUp = (n, m) => Math.ceil(n / m) * m;
function layout(steps, d) {
  const count = roundUp(steps, rows);
  const padded = roundUp(steps, panel);
  const channels = roundUp(d, panel);
  const key = 0,
    value = padded * d,
    query = value + padded * channels;
  const scores = query + count * d,
    context = scores + rows * padded;
  const zero = context + count * channels;
  return {
    key,
    value,
    query,
    scores,
    context,
    zero,
    steps,
    d,
    padded,
    channels,
    size: zero + Math.max(padded, channels),
  };
}
function pack(heap, shape, offset, q, k, v) {
  const { key, value, query, steps, d, padded } = shape;
  for (let t = 0; t < steps; t++) {
    const start = t * 8 * d + offset;
    heap.set(q.subarray(start, start + d), query + t * d);
    const block = (t - (t % panel)) * d + (t % panel);
    for (let j = 0; j < d; j++) heap[key + block + j * panel] = k[start + j];
    for (let j = 0; j < d; j += panel) {
      heap.set(v.subarray(start + j, start + Math.min(j + panel, d)), value + j * padded + t * panel);
    }
  }
}

function computeHead(wasm, heap, shape) {
  const { key, value, query, scores, context, zero, steps, d, padded, channels } = shape;
  function product(a, w, y, k, n) {
    for (let j = 0; j < n; j += panel) wasm.tile(4 * a, 4 * (w + j * k), 4 * zero, 4 * (y + j), k, n);
  }
  for (let r = 0; r < steps; r += rows) {
    product(query + r * d, key, scores, d, padded);
    for (let j = 0; j < rows; j++) {
      const row = scores + j * padded;
      heap.fill(-Infinity, row + steps, row + padded);
      wasm.softmax(4 * row, 4 * padded);
    }
    product(scores, value, context + r * channels, padded, channels);
  }
}

export async function createAttention({ relaxed, headWidth: d = 64 }) {
  const { instance } = await WebAssembly.instantiate(moduleBytes([tile({ relaxed }), softmax(d)]));
  const { memory } = instance.exports;
  return function attend(q, k, v) {
    const steps = q.length / (8 * d);
    if (
      !Number.isInteger(steps) ||
      steps < 1 ||
      steps > 1500 ||
      k.length !== q.length ||
      v.length !== q.length
    )
      throw RangeError('Speech attention shape');
    const shape = layout(steps, d);
    const missing = shape.size * 4 - memory.buffer.byteLength;
    if (missing > 0) memory.grow(Math.ceil(missing / 65536));
    const heap = new Float32Array(memory.buffer, 0, shape.size);
    // The recording length may have changed. Clear the tail lanes and bias.
    heap.fill(0);
    const out = new Float32Array(q.length);
    for (let h = 0; h < 8 * d; h += d) {
      pack(heap, shape, h, q, k, v);
      computeHead(instance.exports, heap, shape);
      for (let r = 0; r < steps; r++) {
        const start = shape.context + r * shape.channels;
        out.set(heap.subarray(start, start + d), r * 8 * d + h);
      }
    }
    return out;
  };
}
