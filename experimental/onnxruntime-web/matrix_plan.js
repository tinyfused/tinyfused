// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';
import { bounded, read, tensor } from './tensor_data.js';

// Sessions with one FP32 matrix `x` in and one `y` out. Any other feed, or a
// value beyond `limit`, stays with ORT.
export function matrixPlan(Tensor, label, { input, output, limit }, backend, kernel) {
  return {
    backend,
    dispose: kernel.dispose,
    readInputs(feeds) {
      const copy = read(Tensor, feeds, { x: input });
      if (copy && bounded(copy.x, limit)) return copy.x;
    },
    async run(x) {
      return { y: tensor(Tensor, label, await kernel.predict(x), output) };
    },
  };
}

// A table describes the stages of one model: its matrix contract, how to read
// its weights and the kernel loader of each provider. Kernels load on first use.
// A stage without a loader for the provider stays with ORT.
export function matrixFamily(label, stages) {
  const plan = (Tensor, name, backend, kernel) =>
    matrixPlan(Tensor, label + ' ' + name, stages[name], backend, kernel);
  async function compile(name, bytes, backend, env, Tensor) {
    const { weights, [backend]: load } = stages[name];
    if (!load) return;
    const device = backend === 'webgpu' ? await env.webgpu.device : undefined;
    const build = await load();
    const { graph } = proto.onnx.ModelProto.decode(bytes);
    return plan(Tensor, name, backend, await build(weights(graph), device));
  }
  return { plan, compile };
}
