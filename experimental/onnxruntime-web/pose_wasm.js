// SPDX-License-Identifier: MIT
import { encoder } from './simd_encoder.js';
import { simdGraph } from './simd_graph.js';
import { layout, lower } from './pose.js';

// The checkpoint uses kernel and stride 16 with two pixels of top/left padding.
export function patches(m, x, y) {
  for (let j = 0; j < 192; j++) {
    for (let i = 0; i < 768; i++) {
      const row = Math.floor(j / 12) * 16 + Math.floor(i / 48) - 2;
      const col = (j % 12) * 16 + Math.floor((i % 48) / 3) - 2;
      m[y + 768 * j + i] = row < 0 || col < 0 ? 0 : m[x + (row * 192 + col) * 3 + (i % 3)];
    }
  }
}

function accumulate(m, taps, dest, row, col, h, w) {
  for (let dy = (row + 1) % 2; dy < 4; dy += 2) {
    const y = (row + 1 - dy) / 2;
    if (y < 0 || y >= h) continue;
    for (let dx = (col + 1) % 2; dx < 4; dx += 2) {
      const x = (col + 1 - dx) / 2;
      if (x < 0 || x >= w) continue;
      const src = taps + ((y * w + x) * 16 + dy * 4 + dx) * 256;
      for (let d = 0; d < 256; d++) m[dest + d] += m[src + d];
    }
  }
}

export function scatter(m, taps, bias, h, w, out) {
  for (let row = 0; row < 2 * h; row++) {
    for (let col = 0; col < 2 * w; col++) {
      const dest = out + (row * 2 * w + col) * 256;
      m.set(bias, dest);
      accumulate(m, taps, dest, row, col, h, w);
      for (let d = 0; d < 256; d++) m[dest + d] = Math.max(0, m[dest + d]);
    }
  }
}

function builder(f, allocate, steps) {
  const ops = encoder(f, allocate, steps, layout);
  const { emit } = ops;
  return {
    ...ops,
    patches: (x) => emit(192 * 768, (m, y) => patches(m, x, y)),
    scatter: (x, b, h, w) => emit(4 * h * w * 256, (m, y) => scatter(m, x, b, h, w, y)),
    heatmaps(x) {
      return emit(3072 * 17, (m, y) => {
        for (let i = 0; i < 3072; i++) m.copyWithin(y + 17 * i, x + 32 * i, x + 32 * i + 17);
      });
    },
  };
}

export function compile(bytes) {
  return simdGraph((...args) => lower(bytes, builder(...args)));
}
