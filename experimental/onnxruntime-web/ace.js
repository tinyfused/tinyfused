// SPDX-License-Identifier: MIT
import { blockWeights, layout as transformer, rows } from './ac_block.js';
import { latent, layout as decoder, soundWeights } from './ac_sound.js';
import { matrixFamily } from './matrix_plan.js';

const { tokens, width } = transformer;
const samples = decoder.strides.reduce((n, stride) => n * stride, decoder.frames);

export const { plan, compile } = matrixFamily('ACE-Step', {
  block: {
    input: [1, rows, width], output: [1, tokens, width], limit: 65536, weights: blockWeights,
    wasm: async () => (await import('./ac_block_simd.js')).block,
    // No WebGPU kernel. Over eight steps its errors grew beyond those of ORT.
  },
  sound: {
    input: [1, decoder.frames, latent], output: [1, 2, samples], limit: 64, weights: (graph) => soundWeights(graph),
    wasm: async () => (await import('./ac_sound_simd.js')).sound,
    webgpu: async () => (await import('./ac_sound_gpu.js')).sound,
  },
});
