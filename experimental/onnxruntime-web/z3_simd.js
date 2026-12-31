// SPDX-License-Identifier: MIT
import { recycled } from './recycled.js';
import { encoder } from './simd_encoder.js';
import { simdSession } from './simd_graph.js';
import { binary } from './vg_kernel.js';
import { decode, shapes, snapshot } from './z3_layout.js';

function build(f, reserve, steps, stages) {
  const input = reserve(shapes.x[0] * shapes.x[1]);
  const output = decode((layout) => {
    const { allocate, repeat } = recycled(reserve);
    return { ...encoder(f, allocate, steps, layout), repeat };
  }, input, stages);
  return { input, output, count: shapes.y[0] * shapes.y[1] };
}

export const codec = simdSession(build, snapshot, binary);
