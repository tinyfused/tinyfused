// SPDX-License-Identifier: MIT
import * as T from '@huggingface/transformers';
import { load } from '../seq2seq/load.js';
import { cached, observe } from '../seq2seq/cache.js';
import { readWeights } from './weights.js';
import { attach } from './route.js';
import { wasm } from './wasm.js';

async function prepare(id, opts, source) {
  const bytes = (await source?.graph()) ?? (await cached(T.env, id, 'model', opts.revision ?? 'main'));
  const weights = await readWeights(bytes);
  if (opts.device === 'webgpu') {
    const { gpu } = await import('./gpu.js');
    return { backend: await gpu(), weights, device: 'webgpu' };
  }
  return { backend: await wasm(), weights, device: 'wasm' };
}

export function clapPipeline(task, id, options) {
  return load(T, task, id, options, {
    name: 'CLAP',
    revision: 'c28f2883575e590e04d3146ff0713c2448d691ba',
    prepare,
    attach,
    observe,
    pending: 'CLAP is experimental. Set tinyfused.accelerate to true to opt in.',
  });
}
