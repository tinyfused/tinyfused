// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';
import { floats } from './onnx.js';
import { arena } from './arena.js';
import { matrices } from './ph_linear.js';
import { binary } from './ph_kernel.js';

export function snapshot(data) {
  const input = data instanceof Float32Array && new Float32Array(data);
  if (!input || input.length !== 512 || !input.every(Number.isFinite))
    throw new Error('Surya input must be a finite Float32Array[512]');
  return input;
}

export async function projection(weights) {
  const { instance } = await WebAssembly.instantiate(binary);
  const f = instance.exports;
  const linear = matrices(f, arena(f.memory));
  const run = linear(weights, null, 512, 65792, 1);
  // SIMD scratch is reused. Each ORT Tensor must own its logits.
  return { predict: data => run(snapshot(data)).slice() };
}

function weightsOf(bytes) {
  const [weight] = proto.onnx.ModelProto.decode(bytes).graph.initializer;
  return floats(weight);
}

export const wasm = { compile: bytes => projection(weightsOf(bytes)) };
export const webgpu = {
  async compile(bytes, device) {
    const { project } = await import('./surya_gpu.js');
    return project(weightsOf(bytes), device);
  },
};
