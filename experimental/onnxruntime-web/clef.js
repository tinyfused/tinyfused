// SPDX-License-Identifier: MIT
import { model } from './cf_layout.js';
import { decoderWeights } from './gd_weights.js';
import { matrixFamily } from './matrix_plan.js';

export const weights = {
  recurrent: (graph, sizes = model) => decoderWeights(graph, sizes, '/').delta(0, '', 'layer.linear_attn.'),
  attention(graph, sizes = model) {
    const { read, tables, attention } = decoderWeights(graph, sizes, '/');
    const angles = (name) => read(name, 1, sizes.layout.tokens, 64);
    return { ...tables(angles('cos'), angles('sin')), ...attention('') };
  },
};

const shape = [model.layout.tokens, model.width];

const layer = (kind) => ({
  input: shape, output: shape, limit: 1024, weights: weights[kind],
  wasm: async () => (await import('./cf_simd.js'))[kind],
  webgpu: async () => (await import('./cf_gpu.js'))[kind],
});

export const { plan, compile } = matrixFamily('Clef', {
  recurrent: layer('recurrent'), attention: layer('attention'),
});
