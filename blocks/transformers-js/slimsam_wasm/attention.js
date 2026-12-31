// SPDX-License-Identifier: MIT
// 12 heads of width 14. Both 14x14 and 64x64 attention fit the same
// 5-query SIMD workspace. No materialized 4096 x 4096 score matrix.
import { tile } from '../vit_projection.js';
import { softmax } from '../seq2seq/speech_softmax.js';
import { moduleBytes } from '../webgpu_core/wasm/encoder.mjs';

const width = 14, hidden = 168, stride = 3 * hidden, max = 4096;
const K = 0, V = max * width, Q = V + max * 16;
const scores = Q + 5 * width, output = scores + 5 * max, zero = output + 5 * 16;

// Window padding happens BEFORE qkv. Outside the image the key and value
// vectors equal the projection biases and still contribute to softmax.
function positions(size, top, left) {
  const pos = new Int32Array(size * size);
  for (let t = 0; t < pos.length; t++) {
    const x = left + t % size, y = top + Math.floor(t / size);
    pos[t] = x < 64 && y < 64 ? y * 64 + x : -1;
  }
  return pos;
}

function pack(heap, qkv, bias, pos, head) {
  for (let t = 0; t < pos.length; t++) {
    const src = pos[t] < 0 ? bias : qkv;
    const base = Math.max(0, pos[t]) * stride + head + hidden;
    const panel = Math.floor(t / 16) * 16 * width + t % 16;
    for (let j = 0; j < width; j++) {
      heap[K + panel + 16 * j] = src[base + j];
      heap[V + 16 * t + j] = src[base + hidden + j];
    }
  }
}

function relative(heap, q, table, index, size, out) {
  for (let k = 0; k < size; k++) {
    const offset = (index - k + size - 1) * width;
    let value = 0;
    for (let j = 0; j < width; j++) value += heap[q + j] * table[offset + j];
    out[k] = value;
  }
}

function addPosition(heap, at, size, h, w) {
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      heap[at] = heap[at] / Math.sqrt(width) + h[y] + w[x];
      at++;
    }
  }
}

export async function createSpatialAttention() {
  const { instance } = await WebAssembly.instantiate(moduleBytes([tile(), softmax(1)]));
  const wasm = instance.exports;
  wasm.memory.grow(Math.ceil((zero + max) * 4 / 65536));
  const heap = new Float32Array(wasm.memory.buffer);
  const h = new Float32Array(64), w = new Float32Array(64);
  function attend(size, pos, qkv, bias, rh, rw, result, head) {
    const padded = Math.ceil(pos.length / 16) * 16;
    pack(heap, qkv, bias, pos, head);
    for (let first = 0; first < pos.length; first += 5) {
      const rows = Math.min(5, pos.length - first);
      for (let r = 0; r < rows; r++) {
        const base = Math.max(0, pos[first + r]) * stride + head;
        heap.set(qkv.subarray(base, base + width), Q + r * width);
      }
      for (let j = 0; j < padded; j += 16) {
        wasm.tile(4 * Q, 4 * (K + j * width), 4 * zero, 4 * (scores + j), width, padded);
      }
      for (let r = 0; r < rows; r++) {
        const at = scores + r * padded, q = Q + r * width;
        relative(heap, q, rh, Math.floor((first + r) / size), size, h);
        relative(heap, q, rw, (first + r) % size, size, w);
        addPosition(heap, at, size, h, w);
        heap.fill(-Infinity, at + pos.length, at + padded);
        wasm.softmax(4 * at, 4 * padded);
      }
      wasm.tile(4 * scores, 4 * V, 4 * zero, 4 * output, padded, 16);
      for (let r = 0; r < rows; r++) {
        const index = pos[first + r];
        if (index >= 0) result.set(heap.subarray(output + r * 16, output + r * 16 + width), index * hidden + head);
      }
    }
  }
  return (qkv, bias, rh, rw) => {
    const size = rh.length === 127 * width ? 64 : 14;
    const result = new Float32Array(max * hidden);
    for (let top = 0; top < 64; top += size) {
      for (let left = 0; left < 64; left += size) {
        const pos = positions(size, top, left);
        for (let head = 0; head < hidden; head += width) attend(size, pos, qkv, bias, rh, rw, result, head);
      }
    }
    return result;
  };
}
