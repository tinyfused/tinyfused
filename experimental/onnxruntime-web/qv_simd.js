// SPDX-License-Identifier: MIT
import { arena } from './arena.js';
import { layout, patch, shapes, snapshot, tower } from './qv_layout.js';
import { recycled } from './recycled.js';
import { encoder } from './simd_encoder.js';
import { binary } from './vg_kernel.js';

export async function vision({ pos, cos, sin, ...weights }) {
  const { instance } = await WebAssembly.instantiate(binary);
  const f = instance.exports, steps = [], reserve = arena(f.memory);
  const input = reserve(layout.tokens * patch), position = reserve(pos.length, pos);
  const { allocate, repeat } = recycled(reserve);
  const ops = encoder(f, allocate, steps, layout);
  const tables = [cos, sin].map(ops.constant);
  const rotate = x => ops.rotary(x, tables);
  const y = tower({ ...ops, rotary: rotate }, repeat, input, { ...weights, pos: position });
  const m = new Float32Array(f.memory.buffer);
  return {
    predict(x) {
      m.set(snapshot(x), input);
      for (const step of steps) step(m);
      return m.slice(y, y + shapes.y[0] * shapes.y[1]);
    },
  };
}
