// SPDX-License-Identifier: MIT
import * as ort from 'onnxruntime-web';
import { decode, layers, parameters, stemBytes } from './vg_weights.js';

const tokens = [2, 192, 1024];
const pyramid = [1, 2, 192, 2048];
const image = [1, 2, 154, 238, 3];
const dense = [1, 2, 154, 238];

function inputShape(key) {
  if (key === 'rgb') return image;
  if (key.startsWith('f')) return pyramid;
  return tokens;
}

function outputShape(key) {
  if (key === 'depth') return [...dense, 1];
  if (key === 'world_points') return [...dense, 3];
  if (key.endsWith('_conf')) return dense;
  return inputShape(key);
}

function snapshot(tensor, shape) {
  if (!(tensor instanceof ort.Tensor) || tensor.location !== 'cpu' || tensor.type !== 'float32')
    return;
  if (tensor.dims.join() !== shape.join() || !(tensor.data instanceof Float32Array)) return;
  const data = new Float32Array(tensor.data);
  if (data.length === shape.reduce((a, b) => a * b) && data.every(Number.isFinite)) return data;
}

export function read(feeds, names) {
  if (
    !feeds ||
    Object.getPrototypeOf(feeds) !== Object.prototype ||
    Reflect.ownKeys(feeds).length !== names.length
  )
    return;
  const values = names.map((name) =>
    snapshot(Object.getOwnPropertyDescriptor(feeds, name)?.value, inputShape(name)),
  );
  if (values.every(Boolean)) return values;
}

function pack(keys, outputs) {
  const values = keys.map((key) => outputs[key]?.array);
  for (const [i, key] of keys.entries()) {
    const data = values[i],
      dims = outputShape(key);
    if (
      !(data instanceof Float32Array) ||
      data.length !== dims.reduce((a, b) => a * b) ||
      !data.every(Number.isFinite)
    )
      throw Error('VGGT invalid ' + key);
  }
  return Object.fromEntries(
    keys.map((key, i) => [key, new ort.Tensor('float32', values[i], outputShape(key).slice())]),
  );
}

async function patch(stem, data) {
  const rgb = new ort.Tensor('float32', data, image.slice());
  let result;
  try {
    result = await stem.run({ rgb });
    const output = snapshot(result[stem.outputNames[0]], tokens);
    if (!output) throw Error('VGGT invalid patch tokens');
    return output;
  } finally {
    rgb.dispose();
    for (const tensor of Object.values(result ?? {})) tensor.dispose();
  }
}

export function plan(session, backend, kernel, stem) {
  const inputs = session.inputNames.slice(),
    outputs = session.outputNames.slice();
  async function run(values) {
    if (inputs.length === 4) return pack(outputs, await kernel.predict(values));
    const input = stem ? await patch(stem, values[0]) : values[0];
    const { x, features } = await kernel.predict(input);
    return pack(outputs, { [outputs[0]]: { array: x }, [outputs[1]]: { array: features } });
  }
  return {
    backend,
    readInputs: (feeds) => read(feeds, inputs),
    run,
    async dispose() {
      try {
        await kernel.dispose?.();
      } finally {
        await stem?.release();
      }
    },
  };
}

async function projection(model, backend) {
  const options = { executionProviders: [backend] };
  if (backend === 'webgpu') options.extra = { session: { disable_cpu_ep_fallback: '1' } };
  return ort.InferenceSession.create(stemBytes(model), options);
}

async function compute(model, name, backend, env) {
  const gpu = backend === 'webgpu';
  const device = gpu ? await env.webgpu.device : undefined;
  if (name === 'depth' || name === 'points') {
    const module = gpu ? await import('./vg_depth.js') : await import('./vg_spatial.js');
    return module.head(parameters(model.graph), device);
  }
  const module = gpu ? await import('./vg_gpu.js') : await import('./vg_simd.js');
  return module.transformer(layers(model.graph, name), device);
}

export async function compile(name, bytes, session, backend, env) {
  const model = decode(bytes);
  const kernel = await compute(model, name, backend, env);
  try {
    const stem = name === 'dino8' ? await projection(model, backend) : undefined;
    return plan(session, backend, kernel, stem);
  } catch (error) {
    await kernel.dispose?.();
    throw error;
  }
}
