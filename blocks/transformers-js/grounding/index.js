// SPDX-License-Identifier: MIT
import * as T from '@huggingface/transformers';
import { cached, observe } from '../seq2seq/cache.js';
import { loaderReasons } from '../stock_load.js';
import { cpuDevice, fallbackStatus, groundingDeviceReason, setStatus, short, tfOptions, transformersDisableReason } from '../tf_status.js';
import { optimize } from './graph.js';
import { attach } from './route.js';

const revision = 'ff690b0a8050566c290287545bd059350f3e9096';

function qualify(opts, settings) {
  const disabled = transformersDisableReason();
  if (disabled) return [disabled];
  const reasons = loaderReasons(T, opts, { browserRevision: revision });
  if (settings.accelerate === false) reasons.push('tinyfused.accelerate is false');
  if (opts.dtype !== 'fp32') reasons.push('Grounding DINO requires explicit fp32');
  const reason = groundingDeviceReason(T);
  if (reason) reasons.push(reason);
  const sdk = cpuDevice(T);
  if (!sdk || (opts.device !== sdk && !(sdk === 'wasm' && opts.device === 'webgpu')))
    reasons.push('Grounding DINO device');
  const allowed = ['device', 'dtype', 'revision', 'subfolder', 'progress_callback'];
  for (const key of Object.keys(opts)) if (!allowed.includes(key)) reasons.push(key);
  // Timed in Chrome on an M3 Pro with 0.1.0: 1.00 to 1.01 times as fast as the original, with a second session in memory.
  if (settings.accelerate !== true) reasons.push('the original is as fast for Grounding DINO (set tinyfused.accelerate to true for the smaller graph)');
  return reasons;
}

export async function groundingPipeline(task, id, options) {
  const { opts, tinyfused } = tfOptions(options);
  const reasons = qualify(opts, tinyfused);
  // Supplying a callback where the application omitted it triggers an extra
  // metadata request per file in SDK 4.3.2. In that case use only its cache.
  const source = !reasons.length && opts.progress_callback && observe(T.env, id, opts);
  const pipe = await T.pipeline(task, id, source?.options ?? opts);
  if (!reasons.length) {
    let optimized;
    try {
      const session = pipe.model.sessions.model;
      const bytes = await source?.graph() ?? await cached(T.env, id, 'model', opts.revision ?? 'main');
      const graph = await optimize(bytes);
      optimized = await session.constructor.create(graph, {
        executionProviders: [opts.device], logSeverityLevel: 3,
      });
      attach(T.Tensor, pipe, optimized, opts.device, tinyfused);
      return pipe;
    } catch (error) {
      await optimized?.release();
      reasons.push('Grounding DINO graph: ' + short(error));
    }
  }
  setStatus(pipe, fallbackStatus(reasons));
  return pipe;
}
