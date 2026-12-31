// SPDX-License-Identifier: MIT
import * as T from '@huggingface/transformers';
import { load } from '../seq2seq/load.js';
import { cached } from '../seq2seq/cache.js';
import { projections } from '../seq2seq/projections.js';
import { createAttention } from '../seq2seq/speech_attention.js';
import { weights } from './weights.js';
import { attach } from './route.js';

const revision = '27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c';
async function prepare(id, opts) {
  const read = async (name) => weights(name, await cached(T.env, id, name, opts.revision ?? 'main'));
  const encoder = await read('encoder_model');
  const decoder = await read('decoder_model_merged');
  const { gemv, project, relaxed } = await projections();
  const backend = {
    linear(x, { matrix, bias }) {
      const n = bias?.length ?? 512,
        k = matrix.length / n;
      return project(x, x.length / k, k, matrix, n, bias);
    },
    relaxed,
    attend: await createAttention({ relaxed }),
    head: gemv.prepare(decoder.table, 51865, 512),
    dispose() {},
  };
  return { device: 'wasm', backend, weights: { encoder, decoder } };
}
export function whisperPipeline(task, id, options) {
  return load(T, task, id, options, {
    name: 'Whisper Base',
    revision,
    prepare,
    attach,
    pending: 'Whisper Base WASM performance pending. Set tinyfused.accelerate to true for experiments.',
  });
}
