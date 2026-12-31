// SPDX-License-Identifier: MIT
import { queue } from './speech_queue.js';
import * as ort from 'onnxruntime-web';

export function cpuInput(feeds, key, type) {
  const tensor = Object.getOwnPropertyDescriptor(feeds, key)?.value;
  if (tensor instanceof ort.Tensor && tensor.type === type && tensor.location === 'cpu')
    return tensor;
}

// A plain object with nothing but the three inputs that these speech models take.
export function threeInputs(feeds) {
  return (
    feeds &&
    Object.getPrototypeOf(feeds) === Object.prototype &&
    Reflect.ownKeys(feeds).length === 3
  );
}

// `tokens` and `rates` are the smallest and the largest accepted value.
export function styleInputs(feeds, tokens, rates) {
  if (!threeInputs(feeds)) return;
  const ids = cpuInput(feeds, 'input_ids', 'int64');
  const style = cpuInput(feeds, 'style', 'float32');
  const speed = cpuInput(feeds, 'speed', 'float32');
  const length = rowWidth(ids, ...tokens);
  if (!length || !rowWidth(style, 256, 256)) return;
  if (!speed || speed.dims.length !== 1 || speed.dims[0] !== 1) return;
  return snapshot(ids, style, speed, length, rates);
}

function rowWidth(tensor, min, max) {
  const shape = tensor?.dims;
  if (!shape || shape.length !== 2 || shape[0] !== 1) return;
  const width = shape[1];
  if (width >= min && width <= max) return width;
}

function copy(tensor, Type, size) {
  const data = tensor.data;
  if (data.length !== size) return;
  const values = new Type(data);
  if (values.length === size) return values;
}

function snapshot(ids, style, speed, length, [slowest, fastest]) {
  // Reject resized buffers before allocating copies. Validate the copies
  // as well, since these are the values that the queue will consume.
  const tokens = copy(ids, BigInt64Array, length);
  const vector = copy(style, Float32Array, 256);
  const rate = copy(speed, Float32Array, 1);
  if (!tokens || !vector || !rate) return;
  if (!(rate[0] >= slowest && rate[0] <= fastest)) return;
  if (!tokens.every((x) => x >= 0n && x < 178n)) return;
  if (!vector.every((x) => Math.abs(x) <= 2)) return;
  return {
    input_ids: new ort.Tensor('int64', tokens, [1, tokens.length]),
    style: new ort.Tensor('float32', vector, [1, 256]),
    speed: new ort.Tensor('float32', rate, [1]),
  };
}

// Each original session owns the subgraphs and one workspace. Serialise
// synthesis without keeping its output alive or poisoning the queue.
export async function speechPlan({ stages, part, readInputs, predict, backend = 'wasm' }) {
  const sessions = {};
  const dispose = () => Promise.all(Object.values(sessions).map((s) => s.release()));
  try {
    for (const name of stages) {
      sessions[name] = await ort.InferenceSession.create(part(name), {
        executionProviders: [backend],
      });
    }
  } catch (error) {
    await dispose();
    throw error;
  }
  // The graph factory may reference the full decoded protobuf. Keep only
  // the live sessions, execution state and packed weights after creation.
  return queue(sessions, dispose, readInputs, predict, backend);
}
