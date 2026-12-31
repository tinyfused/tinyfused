// SPDX-License-Identifier: MIT
import { encoder } from './gpu_encoder.js';
import { matrixSession } from './gpu_session.js';
import { layout, patch, snapshot, tower } from './qv_layout.js';
import { recycled } from './recycled.js';

function build(ctx, { cos, sin, ...weights }) {
  const { allocate, repeat } = recycled(ctx.allocate);
  const ops = encoder({ ...ctx, allocate }, layout);
  const tables = [cos, sin].map(ctx.constant);
  const input = ctx.allocate(layout.tokens * patch);
  const rotate = x => ops.rotary(x, tables);
  return { input, output: tower({ ...ops, rotary: rotate }, repeat, input, weights) };
}

export const vision = matrixSession(build, snapshot);
