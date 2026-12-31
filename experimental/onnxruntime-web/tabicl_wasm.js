// SPDX-License-Identifier: MIT
import { lower } from './tabicl.js';
import { heads, normalization } from './simd_encoder.js';
import { projection, softmax } from './simd_linear.js';
import { simdGraph } from './simd_graph.js';

function builder(f, allocate, steps) {
  const constant = (data) => allocate(data.length, data);
  function emit(count, run) {
    const out = allocate(count);
    steps.push((m) => run(m, out));
    return out;
  }
  function map(count, fn) {
    return emit(count, (m, out) => {
      for (let i = 0; i < count; i++) m[out + i] = fn(m, i);
    });
  }
  return {
    allocate,
    constant,
    linear: projection(f, constant, emit),
    add: (x, y, n) => map(n, (m, i) => m[x + i] + m[y + i]),
    norm: normalization(emit, 1e-5),
    slice(x, batches, stride, size, offset) {
      return emit(batches * size, (m, out) => {
        for (let i = 0; i < batches; i++) {
          const start = x + i * stride + offset;
          m.copyWithin(out + i * size, start, start + size);
        }
      });
    },
    embed(input, [w, b]) {
      return map(1920 * 128, (m, i) => {
        const j = i >> 7;
        return m[input + Math.floor(j / 160) + (j % 160) * 12] * w[i % 128] + b[i % 128];
      });
    },
    rows(input, w, b, cls) {
      return map(160 * 2048, (m, i) => {
        const j = i % 2048;
        if (j < 512) return cls[j];
        const r = i >> 11,
          c = (j >> 7) - 4;
        const pos = (c * 160 + r) * 128 + (i % 128);
        return m[input + r * 12 + c] * m[w + pos] + m[b + pos];
      });
    },
    rotate(x, angles) {
      return map(160 * 2048, (m, i) => {
        const j = ((i >> 7) % 16) * 16 + (i & 14);
        return m[x + i] * angles[j] + (i % 2 ? 1 : -1) * m[x + (i ^ 1)] * angles[j + 1];
      });
    },
    attention(q, k, v, { batches, queries, keys, width, depth }) {
      const run = heads(f, allocate, { tokens: keys, queries, width, depth });
      return emit(batches * queries * width, (m, out) => {
        for (let b = 0; b < batches; b++) {
          const i = b * queries * width,
            j = b * keys * width;
          run(m, q + i, k + j, v + j, out + i);
        }
      });
    },
    label(input, x, labels, bias) {
      return emit(160 * 512, (m, out) => {
        m.copyWithin(out, x, x + 160 * 512);
        for (let i = 0; i < 128 * 512; i++)
          m[out + i] += labels[m[input + 1920 + (i >> 9)] * 512 + (i % 512)] + bias[i % 512];
      });
    },
    probabilities(x) {
      return emit(96, (m, out) => {
        for (let i = 0; i < 32; i++) {
          const row = m.subarray(out + i * 3, out + i * 3 + 3);
          for (let j = 0; j < 3; j++) row[j] = m[x + i * 16 + j] / 0.9;
          softmax(row);
        }
      });
    },
  };
}

export function compile(bytes) {
  return simdGraph((...args) => lower(bytes, builder(...args)));
}
