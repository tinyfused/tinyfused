// SPDX-License-Identifier: MIT
import { inner, layout } from './bs_layout.js';
import { matrixFamily } from './matrix_plan.js';
import { linearWeights, reader, withConstants } from './onnx.js';

const { tokens, width, depth, keyWidth } = layout;

// Both layers of a graph rotate by the same tables. The exporter repeats them.
export function groupWeights(graph) {
  const read = reader(withConstants(graph));
  const { weights } = linearWeights(graph.node);
  const table = (i) => read(`/layers.0/self_attn/Constant_${i}_output_0`, 1, 1, tokens, depth);
  const layers = [0, 1].map((i) => {
    const key = `layers.${i}.`;
    const gain = (name) => read(key + name + '_layernorm.weight', width);
    const affine = (name, k, n) => {
      const bias = key + name + '_proj.bias';
      return [read(weights.get(bias), k, n), read(bias, n)];
    };
    return {
      first: gain('input'), second: gain('post_attention'),
      q: affine('self_attn.q', width, width), k: affine('self_attn.k', width, keyWidth),
      v: affine('self_attn.v', width, keyWidth), out: affine('self_attn.o', width, width),
      gate: affine('mlp.gate', width, inner), up: affine('mlp.up', width, inner),
      down: affine('mlp.down', inner, width),
    };
  });
  return { cos: table(3), sin: table(12), layers };
}

const shape = [1, tokens, width];

export const { plan, compile } = matrixFamily('Basal', {
  group: {
    input: shape, output: shape, limit: 32768, weights: groupWeights,
    wasm: async () => (await import('./bs_simd.js')).group,
    webgpu: async () => (await import('./bs_gpu.js')).group,
  },
});
