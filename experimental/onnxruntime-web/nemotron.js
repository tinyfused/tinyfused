// SPDX-License-Identifier: MIT
// One token of the Nemotron Parse 2.0 decoder with its vocabulary scores.
import proto from 'onnx-proto';
import { resident } from './gpu_tensor.js';
import { reader } from './onnx.js';
import { borrowed, bounded, snapshot, tensor } from './tensor_data.js';

export const shape = { layers: 10, page: 3329, inner: 4096, columns: 18064, parts: 4 };
export const width = 1024, heads = 16, depth = width / heads;
export const embedding = 32; // The model scales its token embeddings by sqrt(width).
// One masked row, a task prefix of six tokens and 2,048 new ones.
export const longest = 2055;
// The weights are finite in FP32. Up to these limits no square or product of
// an input overflows, which ORT and WGSL may treat differently.
const limits = { x: 1e6, mask: 1e9 };

const same = (a, b) => a.length === b.length && a.every((n, i) => n === b[i]);
const elements = (dims) => dims.reduce((a, b) => a * b);

function own(feeds, key) {
  const entry = Object.getOwnPropertyDescriptor(feeds, key);
  if (entry?.enumerable) return entry.value;
}

// The application owns these buffers. One may be longer than its tensor, so
// that a history grows in place.
function deviceBuffer(Tensor, x, dims) {
  if (!(x instanceof Tensor) || x.location !== 'gpu-buffer' || x.type !== 'float32' || !same(x.dims, dims)) return;
  const { gpuBuffer } = x;
  if (gpuBuffer.size >= 4 * elements(dims) && gpuBuffer.usage & GPUBufferUsage.STORAGE) return gpuBuffer;
}

function largeShapes({ layers, page }, rows) {
  const shapes = { past: [rows, 2 * layers, width] };
  for (let i = 0; i < layers; i++) Object.assign(shapes, { ['k' + i]: [heads, depth, page], ['v' + i]: [heads, page, depth] });
  return shapes;
}

function large(Tensor, feeds, shapes, access) {
  const named = {};
  for (const [name, dims] of Object.entries(shapes)) {
    named[name] = access(Tensor, own(feeds, name), dims);
    if (!named[name]) return;
  }
  return named;
}

function values(Tensor, feeds, key, dims) {
  const data = snapshot(Tensor, own(feeds, key), dims);
  if (data && bounded(data, limits[key])) return data;
}

function length(past) {
  const rows = past?.dims?.[0];
  if (Number.isInteger(rows) && rows > 0 && rows <= longest) return rows;
}

// The kernel gets copies of the small inputs and the caller's own storage for
// the large ones. ORT runs every call that differs from the usual one.
function stepReader(Tensor, model, access) {
  return (feeds) => {
    if (!feeds || Object.getPrototypeOf(feeds) !== Object.prototype) return;
    const rows = length(own(feeds, 'past'));
    if (!rows || Reflect.ownKeys(feeds).length !== 3 + 2 * model.layers) return;
    const x = values(Tensor, feeds, 'x', [1, width]), mask = values(Tensor, feeds, 'mask', [1, 1, rows + 1]);
    const named = x && mask && large(Tensor, feeds, largeShapes(model, rows), access);
    if (named) return { x, mask, named };
  };
}

// `access` admits a large input. `history` wraps the new row for the caller.
function stepPlan(Tensor, kernel, model, { backend, access, history }) {
  const { layers, columns, parts } = model;
  return {
    backend,
    dispose: kernel.dispose,
    readInputs: stepReader(Tensor, model, access),
    async run(inputs) {
      const { logits, y, row } = await kernel.predict(inputs);
      return {
        logits: tensor(Tensor, 'Nemotron logits', logits, [1, parts * columns]),
        y: tensor(Tensor, 'Nemotron state', y, [1, width]),
        row: history(row, [1, 2 * layers, width]),
      };
    },
  };
}

export const devicePlan = (Tensor, device, kernel, model = shape) => stepPlan(Tensor, kernel, model, {
  backend: 'webgpu', access: deviceBuffer, history: (row, dims) => resident(Tensor, device, row, dims),
});

export const hostPlan = (Tensor, kernel, model = shape) => stepPlan(Tensor, kernel, model, {
  backend: 'wasm', access: borrowed, history: (row, dims) => tensor(Tensor, 'Nemotron history', row, dims),
});

export async function compile(bytes, session, backend, env, Tensor) {
  const get = reader(proto.onnx.ModelProto.decode(bytes).graph);
  if (backend === 'wasm') {
    const { decoder } = await import('./nm_simd.js');
    return hostPlan(Tensor, await decoder(get, shape));
  }
  const device = await env.webgpu.device;
  const { decoder } = await import('./nm_gpu.js');
  return devicePlan(Tensor, device, await decoder(get, shape, device));
}
