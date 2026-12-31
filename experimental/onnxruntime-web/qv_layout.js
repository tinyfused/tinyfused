// SPDX-License-Identifier: MIT
import { snapshots } from './encoder_layout.js';

// One 256 by 256 image gives a 16 by 16 grid of patches. The ONNX export
// orders them so that every four consecutive patches merge into one token.
export const layout = { tokens: 256, width: 768, depth: 64, epsilon: 1e-6 };
export const patch = 1536;
export const merged = { rows: 64, width: 3072 };
export const shapes = { x: [layout.tokens, patch], y: [merged.rows, 1024] };

const size = layout.tokens * patch;

export const snapshot = snapshots(size, 'Qwen3.5 image');

// The backends supply the operations. Rotary positions apply to Q and K
// between the projections and attention.
export function tower(ops, repeat, x, { patch: embed, pos, layers, final, merge1, merge2 }) {
  const { tokens } = layout;
  const project = (a, pair, act) => ops.linear(a, pair, tokens, act);
  const embedded = ops.add(project(x, embed), pos);
  const encoded = repeat(layers, embedded, (state, layer) => {
    const z = ops.norm(state, layer.first, tokens);
    const q = ops.rotary(project(z, layer.q)), k = ops.rotary(project(z, layer.k));
    const attended = ops.attention(q, k, project(z, layer.v));
    const residual = ops.add(state, project(attended, layer.out));
    const hidden = project(ops.norm(residual, layer.second, tokens), layer.expand, 'smoothGelu');
    return ops.add(residual, project(hidden, layer.reduce));
  });
  const features = ops.linear(ops.norm(encoded, final, tokens), merge1, merged.rows, 'gelu');
  return ops.linear(features, merge2, merged.rows);
}
