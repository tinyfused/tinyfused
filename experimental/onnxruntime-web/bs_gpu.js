// SPDX-License-Identifier: MIT
import { decode, layout, size, snapshot } from './bs_layout.js';
import { encoder } from './gpu_encoder.js';
import { matrixSession } from './gpu_session.js';
import { recycled } from './recycled.js';

function build(ctx, weights) {
  const { allocate, repeat } = recycled(ctx.allocate);
  const ops = encoder({ ...ctx, allocate }, layout);
  const input = ctx.allocate(size);
  return { input, output: decode(ops, repeat, input, weights) };
}

export const group = matrixSession(build, snapshot);
