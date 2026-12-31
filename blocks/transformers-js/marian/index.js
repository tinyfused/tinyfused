// SPDX-License-Identifier: MIT
import * as T from '@huggingface/transformers';
import { load } from '../seq2seq/load.js';
import { cached } from '../seq2seq/cache.js';
import { loadStack } from './weights.js';
import { attach } from './route.js';

const revision = '1ca130c44c4c5441ef16d48aae521a424ab644f7';
async function prepare(id, opts) {
  const stack = async (file) =>
    loadStack(file, await cached(T.env, id, file, opts.revision ?? 'main'));
  const encoder = await stack('encoder_model');
  const decoder = await stack('decoder_model_merged');
  const device = opts.device === 'webgpu' ? 'webgpu' : 'wasm';
  const backend =
    device === 'webgpu'
      ? await (await import('./gpu.js')).gpu()
      : await (await import('./wasm.js')).wasm(decoder.table);
  return { device, backend, weights: { encoder, decoder } };
}

// Timed in Chrome on an M3 Pro with 0.1.0: 0.84 to 0.94 times as fast as the original on WebGPU.
const pending = 'the original is faster for MarianMT (set tinyfused.accelerate to true for the kernels)';
export function marianPipeline(task, id, options) {
  return load(T, task, id, options, { name: 'MarianMT', revision, prepare, attach, pending });
}
