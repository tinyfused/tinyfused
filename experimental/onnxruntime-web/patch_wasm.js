// SPDX-License-Identifier: MIT
// W12 uses the same 5x16 SIMD product for projections and attention.
// Pad each 43-key head to three panels. Padded values remain zero.
import { lower } from './patch.js';
import { simdGraph } from './simd_graph.js';
import { projection, softmax } from './simd_linear.js';

function pack(m, src, keys, values) {
  for (let t = 0; t < 43; t++) {
    for (let d = 0; d < 8; d++) {
      const row = src + 384 * t + d;
      m[keys + (t & ~15) * 8 + 16 * d + (t & 15)] = m[row + 128] / Math.sqrt(8);
      m[values + 16 * t + d] = m[row + 256];
    }
  }
}

export function attention(f, allocate, steps, x, queries) {
  const keys = allocate(8 * 48),
    values = allocate(48 * 16);
  const zero = allocate(48),
    scores = allocate(5 * 48),
    context = allocate(5 * 16);
  const y = allocate(7 * queries * 128);
  function head(m, src, dst) {
    pack(m, src, keys, values);
    for (let i = 0; i < queries; i += 5) {
      // The final block needs only CLS. Its unused queries are valid patch rows.
      const row = Math.min(i, 38);
      f.gemm(4 * (src + row * 384), 4 * keys, 4 * zero, 4 * scores, 8, 3, 1536, 192);
      const count = Math.min(queries, 5);
      for (let j = 0; j < count; j++)
        softmax(m.subarray(scores + j * 48, scores + j * 48 + 43));
      f.gemm(4 * scores, 4 * values, 4 * zero, 4 * context, 48, 1, 192, 64);
      for (let j = 0; j < count; j++)
        for (let d = 0; d < 8; d++) m[dst + (row + j) * 128 + d] = m[context + j * 16 + d];
    }
  }
  steps.push((m) => {
    for (let c = 0; c < 7; c++)
      for (let h = 0; h < 128; h += 8) head(m, x + c * 43 * 384 + h, y + c * queries * 128 + h);
  });
  return y;
}

function statistics(m, input, out) {
  for (let c = 0; c < 7; c++) {
    let mean = 0,
      variance = 0;
    for (let i = 0; i < 512; i++) mean += m[input + i * 7 + c];
    mean /= 512;
    for (let i = 0; i < 512; i++) variance += (m[input + i * 7 + c] - mean) ** 2;
    m[out + c] = mean;
    m[out + c + 7] = Math.sqrt(variance / 512 + 1e-5);
  }
}

function builder(f, allocate, steps) {
  function emit(count, run) {
    const out = allocate(count);
    steps.push((m) => run(m, out));
    return out;
  }
  function map(count, value) {
    return emit(count, (m, out) => {
      for (let i = 0; i < count; i++) m[out + i] = value(m, i);
    });
  }
  return {
    allocate,
    linear: projection(f, (data) => allocate(data.length, data), emit),
    attention: (x, queries) => attention(f, allocate, steps, x, queries),
    statistics: (input) => emit(14, (m, out) => statistics(m, input, out)),
    windows(input, stats) {
      return map(7 * 504, (m, i) => {
        const c = Math.floor(i / 504);
        return (m[input + (8 + (i % 504)) * 7 + c] - m[stats + c]) / m[stats + 7 + c];
      });
    },
    tokens(embed, cls, positions) {
      return map(301 * 128, (m, i) => {
        const j = i % 5504;
        if (j < 128) return cls[j];
        return positions[j - 128] + m[embed + Math.floor(i / 5504) * 5376 + j - 128];
      });
    },
    add(x, skip, rows, stride) {
      return map(
        rows * 128,
        (m, i) => m[x + i] + m[skip + Math.floor(i / 128) * stride * 128 + (i % 128)],
      );
    },
    forecast(pred, stats) {
      return map(672, (m, i) => {
        const c = i % 7;
        return m[stats + c] + m[stats + 7 + c] * m[pred + 96 * c + Math.floor(i / 7)];
      });
    },
  };
}

export function compile(bytes) {
  return simdGraph((...args) => lower(bytes, builder(...args)));
}
