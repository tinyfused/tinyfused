// SPDX-License-Identifier: MIT
import * as T from '@huggingface/transformers';
import { cpuDevice } from '../tf_status.js';
import { load } from '../seq2seq/load.js';
import { cached } from '../seq2seq/cache.js';
import { createAttention } from '../seq2seq/speech_attention.js';
import { projections } from '../seq2seq/projections.js';
import { BASE, TINY } from '../moonshine_models.js';
import { CFG } from '../moon_ref.js';
import { attach } from './route.js';
import { graphs, unpack } from './weights.js';
const snapshots = {
  [BASE.repo]: {
    revision: BASE.rev,
    config: { ...CFG },
    encoder_model: '153e128e7abd64a74ee47f2c3f585c3171c4d46cbb368b032827934c4e01e779',
    decoder_model_merged: '58778763ca8438963190244d6b26572bdca2cedec56a4b91e828f3f2d69ef3c5',
  },
  [TINY.repo]: {
    revision: TINY.rev,
    config: { ...CFG, H: 288, HD: 36, FF: 1152, L: 6 },
    encoder_model: 'cbbf580f703b2af2137e0f6d14cd87f31cc67bd858bfd8715403a9489982d1a5',
    decoder_model_merged: '4131cef00b62942e9cdef691101f2cc7dbbcd828d71eee8c6c46c28fd051d6cb',
  },
};

async function prepare(id, opts) {
  const snapshot = snapshots[id];
  const { config } = snapshot;
  const { project, gemv, relaxed } = await projections({ panel: true });
  async function read(name) {
    const bytes = await cached(T.env, id, name, opts.revision ?? 'main');
    const graph = await graphs(name, bytes, snapshot[name]);
    return unpack(graph, name === 'decoder_model_merged', config, gemv);
  }
  const encoder = await read('encoder_model');
  const decoder = await read('decoder_model_merged');

  // Measured with ORT Web single-threaded and ORT Node on Apple Silicon.
  const lanes = cpuDevice(T) === 'wasm' ? 1 : 8;
  const backend = {
    project,
    config,
    relaxed,
    lanes,
    attend: await createAttention({ relaxed, headWidth: config.HD }),
    linear(x, { token, matrix, bias, cols }) {
      if (token) return token(x);
      const k = matrix.length / cols;
      return project(x, x.length / k, k, matrix, cols, bias);
    },
    head: gemv.prepare(decoder.table, config.V, config.H),
    dispose() {},
  };
  return { backend, weights: { encoder, decoder }, device: 'wasm' };
}

export function moonshinePipeline(task, id, options) {
  return load(T, task, id, options, {
    name: 'Moonshine',
    revision: snapshots[id].revision,
    prepare,
    attach,
    pending: 'Moonshine WASM performance pending. Set tinyfused.accelerate to true for experiments.',
  });
}
