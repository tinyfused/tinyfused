// SPDX-License-Identifier: MIT
import * as T from '@huggingface/transformers';
import { bartDeviceReason } from '../tf_status.js';
import { load } from '../seq2seq/load.js';
import { cached, observe } from '../seq2seq/cache.js';
import { readWeights } from './weights.js';
import { attach } from './route.js';

const revision = '71a9d2a7c389b1a812afc3cc1668f8c877681b00';

async function prepare(id, opts, source) {
  const reason = bartDeviceReason(opts.device);
  if (reason) throw Error(reason);
  const bytes = await source?.graph();
  const weights = await readWeights(
    bytes ?? (await cached(T.env, id, 'model', opts.revision ?? 'main')),
  );
  const device = opts.device === 'webgpu' ? 'webgpu' : 'wasm';
  const backend =
    device === 'webgpu'
      ? await (await import('./gpu.js')).gpu()
      : await (await import('./wasm.js')).wasm(opts.device === 'cpu');
  return { weights, backend, device };
}

// In Chrome the process passed 8.8 GB while it loaded, against 7.2 GB with the original alone. The speed was not timed.
const pending = 'the kernels for BART need more memory than the original (set tinyfused.accelerate to true for them)';
export async function bartPipeline(task, id, options) {
  return load(T, task, id, options, {
    name: 'BART',
    revision,
    prepare,
    attach,
    observe,
    pending,
  });
}
