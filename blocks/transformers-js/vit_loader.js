// SPDX-License-Identifier: MIT
import * as T from '@huggingface/transformers';
import { stockBytes, stockFile } from './stock_load.js';
import { cpuDevice, modelGuards, short } from './tf_status.js';

// Xenova/dinov2-small at c2bb04a51fab207c420665f1946016107bffc701
const SHA256 = '83141175ec78b4ff9a2bb58a4c7c264ba0054d1c2e122e5a8114b79a8d4179ea';

export function wasmVision(id, opts) {
  if (id !== 'Xenova/dinov2-small' || opts.dtype !== 'fp32') return false;
  const device = cpuDevice(T);
  return device !== null && (opts.device === device || opts.device === undefined);
}

async function imageWorker() {
  if (typeof Worker !== 'undefined') {
    return new Worker(new URL('./vit_worker.js', import.meta.url), { type: 'module' });
  }
  const name = 'worker_threads';
  const node = await import(/* webpackIgnore: true */ /* @vite-ignore */ `node:${name}`);
  return new node.Worker(new URL(import.meta.resolve('./vit_worker.js')), { execArgv: [] });
}

async function open(bytes) {
  const { launchWorker } = await import('./encoder_worker.js');
  const worker = await imageWorker();
  const instance = await launchWorker(worker, async call => {
    const { width } = await call({ cmd: 'init', bytes }, [bytes.buffer]);
    if (width !== 384) throw new Error('DINOv2 worker width mismatch');
    return { E: width };
  });
  return {
    W: instance.ready,
    lost: instance.lost,
    destroy: instance.dispose,
    forward: (pixels, batch, height, width) => instance.call({ cmd: 'image', pixels, batch, height, width }),
  };
}

export async function loadVitWasm(id, opts, reasons) {
  reasons.push(...modelGuards(T, opts));
  if (reasons.length) return null;
  try {
    const { file, precision, data } = await stockFile(T, id, opts);
    if (precision !== 'f32' || data.length) throw new Error('expected single FP32 file');
    const config = await T.AutoConfig.from_pretrained(id, opts);
    const { bytes, cached } = await stockBytes(T, id, file);
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
    const hash = Array.from(digest, v => v.toString(16).padStart(2, '0')).join('');
    if (hash !== SHA256) throw new Error('unverified DINOv2 export');
    const engine = await open(bytes);
    return { engine, backend: 'wasm', config, file, precision, cached };
  } catch (error) {
    reasons.push('tinyfused load failed: ' + short(error));
    return null;
  }
}
