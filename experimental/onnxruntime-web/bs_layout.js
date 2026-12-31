// SPDX-License-Identifier: MIT
import { snapshots } from './encoder_layout.js';

// One prompt of 128 tokens. Twelve query heads share two key and value heads.
export const layout = {
  tokens: 128, width: 1536, depth: 128, keyWidth: 256, causal: true, epsilon: 1e-6, cacheBytes: 1.5 * 2 ** 20,
};
export const inner = 8960;
export const size = layout.tokens * layout.width;

export const snapshot = snapshots(size, 'Basal');

// The backends supply the operations. Every layer rotates by the same tables.
export function decode(ops, repeat, x, { cos, sin, layers }) {
  const { tokens, keyWidth } = layout;
  const project = (a, pair) => ops.linear(a, pair, tokens);
  const tables = [cos, sin].map(ops.constant);
  return repeat(layers, x, (state, layer) => {
    const z = ops.rms(state, layer.first, tokens);
    const [q, k, v] = [layer.q, layer.k, layer.v].map((pair) => project(z, pair));
    const attended = ops.attention(ops.rotary(q, tables), ops.rotary(k, tables, keyWidth), v);
    const residual = ops.add(state, project(attended, layer.out));
    const hidden = ops.rms(residual, layer.second, tokens);
    const gated = ops.swiglu(project(hidden, layer.gate), project(hidden, layer.up), inner);
    return ops.add(residual, project(gated, layer.down));
  });
}
