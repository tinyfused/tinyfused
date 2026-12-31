// SPDX-License-Identifier: MIT
import { snapshots } from './encoder_layout.js';

// The codec decodes 28 frames in five causal stages. Each stage after the
// first has twice the rows of the one before. The checkpoint limits attention
// to 150 frames or more, so no row here has a key outside its window.
export const frames = 28;
export const layouts = [1280, 768, 768, 768, 768].map((width, i) => ({
  tokens: frames << i, width, depth: 64, causal: true, epsilon: 1e-5,
}));
export const shapes = { x: [frames, 1024], y: [layouts.at(-1).tokens, layouts.at(-1).width] };

export const snapshot = snapshots(frames * shapes.x[1], 'ZONOS3 codec');

// `operations` supplies the backend's operations for one stage layout.
// Doubling the rows needs no work: the weights of the previous stage already
// leave the channels of both new rows next to each other.
export function decode(operations, x, stages) {
  return stages.reduce((input, { enter, cos, sin, layers, leave }, i) => {
    const { tokens } = layouts[i];
    const { repeat, ...ops } = operations(layouts[i]);
    const project = (a, pair, act) => ops.linear(a, pair, tokens, act);
    const tables = [cos, sin].map(ops.constant);
    const y = repeat(layers, project(input, enter), (state, layer) => {
      const z = ops.norm(state, layer.first, tokens);
      const q = ops.rotary(project(z, layer.q), tables), k = ops.rotary(project(z, layer.k), tables);
      const residual = ops.add(state, project(ops.attention(q, k, project(z, layer.v)), layer.out));
      const hidden = project(ops.norm(residual, layer.second, tokens), layer.expand, 'gelu');
      return ops.add(residual, project(hidden, layer.reduce));
    });
    return leave ? project(y, leave) : y;
  }, x);
}
