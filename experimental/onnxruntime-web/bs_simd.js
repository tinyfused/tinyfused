// SPDX-License-Identifier: MIT
import { decode, layout, size, snapshot } from './bs_layout.js';
import { recycled } from './recycled.js';
import { encoder } from './simd_encoder.js';
import { simdSession } from './simd_graph.js';
import { binary } from './vg_kernel.js';

function build(f, reserve, steps, weights) {
  const { allocate, repeat } = recycled(reserve);
  const ops = encoder(f, allocate, steps, layout);
  const input = reserve(size);
  return { input, output: decode(ops, repeat, input, weights), count: size };
}

export const group = simdSession(build, snapshot, binary);
