// SPDX-License-Identifier: MIT
import { snapshots } from './encoder_layout.js';
import { encoder } from './gpu_encoder.js';
import { matrixSession } from './gpu_session.js';
import { recycled } from './recycled.js';

const layout = { tokens: 96, width: 896, depth: 64, epsilon: 1e-5 };
const size = layout.tokens * layout.width;

function build(ctx, { layers, final, proj1, proj2 }) {
  const { allocate, repeat } = recycled(ctx.allocate);
  const ops = encoder({ ...ctx, allocate }, layout);
  const norm = (x, pair) => ops.norm(x, pair, layout.tokens);
  const project = (x, pair, activation) => ops.linear(x, pair, layout.tokens, activation);
  const input = ctx.allocate(size);
  const encoded = repeat(layers, input, (x, layer) => {
    const z = norm(x, layer.first);
    const values = ops.attention(project(z, layer.q), project(z, layer.k), project(z, layer.v));
    const residual = ops.add(x, project(values, layer.out));
    const hidden = project(norm(residual, layer.second), layer.expand, 'gelu');
    return ops.add(residual, project(hidden, layer.reduce));
  });
  const features = project(norm(encoded, final), proj1, 'gelu');
  return { input, output: project(features, proj2) };
}

export const audio = matrixSession(build, snapshots(size, 'Qwen3 ASR audio'));
