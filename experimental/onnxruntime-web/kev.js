// SPDX-License-Identifier: MIT
import { decoderWeights } from './gd_weights.js';
import { model } from './kv_layout.js';
import { matrixFamily } from './matrix_plan.js';

const { tokens } = model.layout;

export function groupWeights(graph) {
  const { read, delta, attention, tables } = decoderWeights(graph, model, '/block/');
  const angles = (i) => read(`/block/Constant_${i}_output_0`, 1, tokens, 64);
  const layers = ['', '_1', '_2'].map((nth, i) => delta(i, nth, `block.layers.${i}.linear_attn.`));
  return { ...tables(angles(173), angles(174)), layers, last: attention('_3') };
}

const shape = [tokens, model.width];

export const { plan, compile } = matrixFamily('Kev', {
  group: {
    input: shape, output: shape, limit: 1024, weights: groupWeights,
    wasm: async () => (await import('./kv_simd.js')).group,
    webgpu: async () => (await import('./kv_gpu.js')).group,
  },
});
