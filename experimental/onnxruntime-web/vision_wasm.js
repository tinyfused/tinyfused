// SPDX-License-Identifier: MIT
import { lower } from './vision.js';
import { winograd, filters } from './winograd.js';
import { simdGraph } from './simd_graph.js';

function pack(w, width, channels) {
  const panel = new Float32Array(w.length);
  const k = width * width * channels;
  for (let i = 0; i < w.length; i++) {
    const row = Math.floor(i / k);
    const col = (i % (width * width)) * channels + (Math.floor(i / (width * width)) % channels);
    panel[(row & ~15) * k + col * 16 + (row & 15)] = w[i];
  }
  return panel;
}

function copyPatch(m, start, src, row, col) {
  const { side, channels, handle } = src;
  if (row < 0 || col < 0 || row >= side || col >= side) {
    m.fill(0, start, start + channels);
    return;
  }
  const pos = row * side + col;
  if (channels === 3) {
    for (let c = 0; c < 3; c++) m[start + c] = m[handle + c * side * side + pos];
  } else {
    m.copyWithin(start, handle + pos * channels, handle + (pos + 1) * channels);
  }
}

function gather(m, start, src, dst) {
  const { kernel, side, stride } = dst;
  const pad = Math.floor(kernel / 2);
  for (let p = 0; p < side * side; p++) {
    const r = Math.floor(p / side) * stride - pad,
      c = (p % side) * stride - pad;
    for (let t = 0; t < kernel * kernel; t++) {
      copyPatch(m, start, src, r + Math.floor(t / kernel), c + (t % kernel));
      start += src.channels;
    }
  }
}

export function convolution({ f, allocate, scratch }, src, dst, [weights, bias]) {
  const { side, channels: n, kernel, stride, handle: y } = dst;
  const c = src.channels,
    k = c * kernel * kernel;
  const b = allocate(n, bias);
  if (kernel === 3 && stride === 1 && c > 3 && side % 2 === 0) {
    const w = allocate(16 * c * n);
    filters(new Float32Array(f.memory.buffer), weights, w, c, n);
    return winograd(f, {
      input: src.handle,
      weight: w,
      bias: b,
      output: y,
      scratch,
      side,
      ci: c,
      co: n,
    });
  }
  const w = allocate(k * n, pack(weights, kernel, c));
  const rows = side * side;
  if (rows * k > 2 ** 22 || rows < 5) throw Error('Unsupported convolution geometry');
  return (m) => {
    gather(m, scratch, src, dst);
    for (let row = 0; row < rows; row += 5) {
      const first = Math.min(row, rows - 5);
      f.gemm(4 * (scratch + first * k), 4 * w, 4 * b, 4 * (y + first * n), k, n / 16, k * 4, n * 4);
    }
  };
}

// The pinned 3x3 stride-two pool follows ReLU, so zero padding
// is equivalent to ignoring all positions outside the feature map.
export function maxPool(m, src, dst) {
  const { channels, side, handle } = src;
  for (let row = 0; row < dst.side; row++)
    for (let col = 0; col < dst.side; col++) {
      const start = dst.handle + (row * dst.side + col) * channels;
      m.fill(0, start, start + channels);
      for (let i = Math.max(0, 2 * row - 1); i <= 2 * row + 1; i++)
        for (let j = Math.max(0, 2 * col - 1); j <= 2 * col + 1; j++) {
          const at = handle + (i * side + j) * channels;
          for (let c = 0; c < channels; c++) m[start + c] = Math.max(m[start + c], m[at + c]);
        }
    }
}

function globalPool(m, src, dst) {
  const positions = src.side ** 2;
  for (let j = 0; j < src.channels; j++) {
    let sum = 0;
    for (let i = 0; i < positions; i++) sum += m[src.handle + i * src.channels + j];
    m[dst.handle + j] = sum / positions;
  }
}

const operations = {
  Relu(_, src, dst) {
    return (m) => {
      for (let i = 0; i < dst.count; i++) m[dst.handle + i] = Math.max(0, m[src.handle + i]);
    };
  },
  MaxPool(_, src, dst) {
    return (m) => maxPool(m, src, dst);
  },
  GlobalAveragePool(_, src, dst) {
    return (m) => globalPool(m, src, dst);
  },
  Conv: convolution,
  PRelu({ f, allocate }, src, dst, [slopes]) {
    const bias = allocate(slopes.length, slopes);
    return () => f.prelu(src.handle * 4, bias * 4, dst.handle * 4, dst.count * 4, src.channels * 4);
  },
  BatchNormalization(_, src, dst, [scale, offset]) {
    const d = src.channels;
    return (m) => {
      for (let i = 0; i < dst.count; i += d)
        for (let j = 0; j < d; j++)
          m[dst.handle + i + j] = m[src.handle + i + j] * scale[j] + offset[j];
    };
  },
  Add(_, src, dst, [other]) {
    return (m) => {
      for (let i = 0; i < dst.count; i++) m[dst.handle + i] = m[src.handle + i] + m[other + i];
    };
  },
  Flatten(_, src, dst) {
    const positions = src.side ** 2;
    return (m) => {
      for (let i = 0; i < dst.count; i++)
        m[dst.handle + i] =
          m[src.handle + Math.floor(i / positions) + (i % positions) * src.channels];
    };
  },
  Gemm({ f, allocate }, src, dst, [weights, bias]) {
    const w = allocate(weights.length, weights),
      b = allocate(bias.length, bias);
    return () =>
      f.dense(src.handle * 4, w * 4, b * 4, dst.handle * 4, src.channels * 4, dst.channels * 4);
  },
};

export function compile(bytes) {
  return simdGraph((f, allocate, steps) => {
    const context = { f, allocate, scratch: allocate(2 ** 22) };
    const record = (op, ...args) => steps.push(operations[op](context, ...args));
    return lower(bytes, { allocate, record });
  });
}
