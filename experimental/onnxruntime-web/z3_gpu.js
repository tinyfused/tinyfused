// SPDX-License-Identifier: MIT
import { encoder } from './gpu_encoder.js';
import { matrixSession } from './gpu_session.js';
import { recycled } from './recycled.js';
import { decode, shapes, snapshot } from './z3_layout.js';

function build(ctx, stages) {
  const input = ctx.allocate(shapes.x[0] * shapes.x[1]);
  const output = decode((layout) => {
    const { allocate, repeat } = recycled(ctx.allocate);
    return { ...encoder({ ...ctx, allocate }, layout), repeat };
  }, input, stages);
  return { input, output };
}

export const codec = matrixSession(build, snapshot);
