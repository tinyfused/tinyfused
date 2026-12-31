// SPDX-License-Identifier: MIT
import { decode, layout, parts, rows, snapshot } from './ac_block.js';
import { encoder } from './simd_encoder.js';
import { simdSession } from './simd_graph.js';
import { binary } from './vg_kernel.js';

const { tokens, width } = layout, size = tokens * width;

function build(f, reserve, steps, weights) {
  const input = reserve(rows * width), ops = encoder(f, reserve, steps, layout);
  const modulated = {
    slice: (x, start) => x + start,
    plus: (a, b) => ops.emit(parts * width, (m, out) => {
      for (let i = 0; i < parts * width; i++) m[out + i] = m[a + i] + m[b + i];
    }),
    moved: (x, rows, part) => ops.emit(size, (m, out) => {
      const shift = rows + part * width, scale = shift + width;
      for (let i = 0; i < size; i++) m[out + i] = m[x + i] * (1 + m[scale + (i % width)]) + m[shift + (i % width)];
    }),
    gated: (x, y, rows, part) => ops.emit(size, (m, out) => {
      const gate = rows + part * width;
      for (let i = 0; i < size; i++) m[out + i] = m[x + i] + m[y + i] * m[gate + (i % width)];
    }),
  };
  return { input, output: decode({ ...ops, ...modulated }, input, weights), count: size };
}

export const block = simdSession(build, snapshot, binary);
