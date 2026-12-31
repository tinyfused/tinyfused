// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';
import { reader, linearWeights } from './onnx.js';
import { bounded, read, tensor, validSlot } from './cpu_tensors.js';

const past = [16, 8, 64, 128];
const cross = [16, 8, 128, 128];
const shapes = { token: [1], pos: [1, 1024], cross, past, mask: [64], slot: [64, 1] };

export function crossInput(feeds) {
  const values = read(feeds, { x: [1, 128, 1024] });
  if (values && bounded(values.x, 1024)) return values.x;
}

export function stepInputs(feeds) {
  const state = read(feeds, shapes, 'token');
  if (!state || !validSlot(state)) return;
  const token = state.token[0];
  if (token < 0 || token >= 16384) return;
  if (!bounded(state.pos, 1) || !bounded(state.cross, 1024) || !bounded(state.past, 1024)) return;
  return { ...state, token };
}

function pairs(graph) {
  const { weights } = linearWeights(graph.node);
  const get = reader(graph);
  return Array.from({ length: 16 }, (_, i) => {
    const prefix = 'layers.' + (i >> 1) + '.encoder_attn.';
    const bias = prefix + (i % 2 ? 'v' : 'k') + '_proj.bias';
    return [get(weights.get(bias), 1024, 1024), get(bias, 1024)];
  });
}

export function stepPlan(backend, kernel) {
  return {
    backend,
    readInputs: stepInputs,
    dispose: kernel.dispose,
    async run(state) {
      const { logits, present } = await kernel.predict(state);
      return {
        logits: tensor('Canary logits', logits, [1, 16384]),
        present: tensor('Canary present', present, past),
      };
    },
  };
}

export function crossPlan(backend, kernel) {
  return {
    backend,
    readInputs: crossInput,
    dispose: kernel.dispose,
    async run(x) {
      return { y: tensor('Canary cross', await kernel.predict(x), cross) };
    },
  };
}

export async function compile(name, bytes, backend, env) {
  const { graph } = proto.onnx.ModelProto.decode(bytes);
  const gpu = backend === 'webgpu';
  const device = gpu ? await env.webgpu.device : undefined;
  if (name === 'cross') {
    const module = await import('./cn_cross.js');
    const build = gpu ? module.gpu : module.simd;
    return crossPlan(backend, await build(pairs(graph), device));
  }
  const module = gpu ? await import('./cn_step_gpu.js') : await import('./cn_step_simd.js');
  return stepPlan(backend, await module.decoder(reader(graph), device));
}
