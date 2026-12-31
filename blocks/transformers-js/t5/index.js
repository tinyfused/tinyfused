// SPDX-License-Identifier: MIT
import * as T from '@huggingface/transformers';
import { load } from '../seq2seq/load.js';
import { loadStack } from './weights.js';
import { cached } from '../seq2seq/cache.js';
import { attach } from './route.js';

const revision = '4e0d91096b13cb313b43a14f35fdbb311a6d9728';
async function prepare(id, opts) {
  const load = async (file) => loadStack(file, await cached(T.env, id, file, opts.revision ?? 'main'));
  const encoder = await load('encoder_model');
  const decoder = await load('decoder_model_merged');
  const device = opts.device === 'webgpu' ? 'webgpu' : 'wasm';
  const backend =
    device === 'webgpu'
      ? await (await import('./gpu.js')).gpu()
      : await (await import('./wasm.js')).wasm(decoder.table);
  return { device, backend, weights: { encoder, decoder } };
}
// Timed in Chrome on an M3 Pro with 0.1.0: 0.8 to 1.05 times as fast as the original on WebGPU.
const pending = 'the original is as fast for T5 (set tinyfused.accelerate to true for the kernels)';
export async function t5Pipeline(task, id, options) {
  return load(T, task, id, options, { name: 'T5', revision, prepare, attach, pending });
}
