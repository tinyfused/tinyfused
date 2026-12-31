// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';
import { Tensor, env } from 'onnxruntime-web';
import { speechPlan, styleInputs } from './speech_sessions.js';
import { binary } from './kitten_kernel.js';
import { fusedProducts } from './rf_encoder.js';
import { albert } from './kitten_albert.js';
import { encoded, remaining } from './kitten_graph.js';

export const readInputs = (feeds) => styleInputs(feeds, [5, 64], [1, 1]);

function predict(encode) {
  return async ({ prefix }, feeds) => {
    const ids = feeds.input_ids.data;
    const values = await encode(ids);
    if (!values.every(Number.isFinite)) throw Error('Non-finite Kitten embedding');
    const hidden = new Tensor('float32', values, [1, ids.length, 192]);
    try {
      return await prefix.run({ ...feeds, [encoded]: hidden });
    } finally {
      hidden.dispose();
    }
  };
}

async function wasmEncoder(graph) {
  const { instance } = await WebAssembly.instantiate(binary);
  const wasm = instance.exports;
  if (!fusedProducts(wasm)) return;
  wasm.memory.grow(180);
  return { encode: albert(graph, wasm) };
}

async function encoderFor(graph, backend) {
  if (backend === 'wasm') return wasmEncoder(graph);
  if (backend !== 'webgpu') return;
  const { gpuAlbert } = await import('./kitten_gpu.js');
  return gpuAlbert(await env.webgpu.device, graph);
}

export async function compile(bytes, session, backend) {
  const model = proto.onnx.ModelProto.decode(bytes);
  const encoder = await encoderFor(model.graph, backend);
  if (!encoder) return;
  try {
    const plan = await speechPlan({
      backend,
      stages: ['prefix'],
      part: () => remaining(model),
      readInputs,
      predict: predict(encoder.encode),
    });
    return withEncoder(plan, encoder);
  } catch (error) {
    encoder.dispose?.();
    throw error;
  }
}

function withEncoder(plan, encoder) {
  return {
    ...plan,
    async dispose() {
      try {
        await plan.dispose();
      } finally {
        encoder.dispose?.();
      }
    },
  };
}
