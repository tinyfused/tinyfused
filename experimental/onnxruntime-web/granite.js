// SPDX-License-Identifier: MIT
import { bounded, read, tensor, validSlot } from './cpu_tensors.js';
import proto from 'onnx-proto';
import { decoderWeights, visionWeights } from './gr_weights.js';

const kv = [60, 3, 352, 64];
const stepShapes = {
  x: [1],
  cos: [1, 1, 64],
  sin: [1, 1, 64],
  past: kv,
  mask: [352],
  slot: [352, 1],
};

export function tileInput(feeds) {
  const row = read(feeds, { x: [1, 3, 512, 512] });
  if (row && bounded(row.x, 1)) return row.x;
}

function supported({ cos, sin, past, mask, slot }) {
  if (!validSlot({ mask, slot })) return false;
  // Keep the fused FP32 softmax and value reduction in the tested range.
  return bounded(cos, 1) && bounded(sin, 1) && bounded(past, 1024);
}

export function stepInputs(feeds) {
  const state = read(feeds, stepShapes, 'x');
  if (!state || !supported(state)) return;
  const { x, ...rest } = state;
  if (x[0] >= 0 && x[0] < 100352) return { id: x[0], ...rest };
}

export function stepPlan(backend, kernel) {
  return {
    backend,
    readInputs: stepInputs,
    dispose: kernel.dispose,
    async run(state) {
      const { logits, present } = await kernel.predict(state);
      return {
        logits: tensor('Granite logits', logits, [1, 100352]),
        present: tensor('Granite present', present, kv),
      };
    },
  };
}

function visionPlan(backend, kernel) {
  return {
    backend,
    readInputs: tileInput,
    dispose: kernel.dispose,
    async run(tile) {
      return { y: tensor('Granite tile', await kernel.predict(tile), [1, 1024, 768]) };
    },
  };
}

export async function compile(name, bytes, backend, env) {
  const { graph } = proto.onnx.ModelProto.decode(bytes);
  const gpu = backend === 'webgpu';
  const device = gpu ? await env.webgpu.device : undefined;
  if (name === 'vision') {
    const module = gpu ? await import('./gr_gpu.js') : await import('./gr_simd.js');
    return visionPlan(backend, await module.vision(visionWeights(graph), device));
  }
  const module = gpu ? await import('./gr_step_gpu.js') : await import('./gr_step_simd.js');
  return stepPlan(backend, await module.decoder(decoderWeights(graph), device));
}
