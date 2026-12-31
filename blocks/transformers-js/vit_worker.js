// SPDX-License-Identifier: MIT
// Worker-only module. Keep parsing, weight storage and all image operations
// off the application's event loop. One worker owns one checkpoint.
import { readModel } from './onnx_graph.js';
import { extractVit } from './vit_weights.js';
import { createVitWasm } from './vit_wasm.js';

let engine;

async function execute({ cmd, bytes, pixels, batch, height, width }) {
  if (cmd === 'init') {
    const weights = extractVit(readModel(bytes));
    engine = await createVitWasm(weights);
    return { width: weights.E };
  }
  if (cmd === 'stop') { engine = undefined; return {}; }
  if (cmd !== 'image') throw new Error('unexpected image worker command');
  return engine.forward(pixels, batch, height, width);
}

async function receive(data, send) {
  try {
    const result = await execute(data);
    send(result, result.last ? [result.last.buffer] : []);
  } catch (error) {
    send({ error: String(error.message || error) });
  }
}

if (typeof self === 'undefined') {
  const name = 'worker_threads';
  const { parentPort } = await import(/* webpackIgnore: true */ /* @vite-ignore */ `node:${name}`);
  parentPort.on('message', data => receive(data, parentPort.postMessage.bind(parentPort)));
} else {
  self.onmessage = event => receive(event.data, self.postMessage.bind(self));
}
