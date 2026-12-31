// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';
import { Tensor } from 'onnxruntime-web';
import { floats } from './onnx.js';
import { cpuInput, speechPlan } from './speech_sessions.js';

const features = { feat_erb: [1, 1, 64, 32], feat_spec: [1, 2, 64, 96] };

function check(condition) {
  if (!condition) throw Error('Unexpected DeepFilterNet3 convolution layout');
}

// Two equal groups followed by a dense pointwise projection. Each output
// sees both halves of the input. Accumulate in FP64 before packing once.
export function compose(spatial, pointwise, channels) {
  const width = spatial.length / channels;
  const rows = pointwise.length / channels;
  const out = new Float64Array(rows * width * 2);
  for (const [index, scale] of pointwise.entries()) {
    const channel = index % channels;
    const row = 2 * Math.floor(index / channels) + Number(channel >= channels / 2);
    for (let k = 0; k < width; k++)
      out[row * width + k] += scale * spatial[channel * width + k];
  }
  return Float32Array.from(out);
}

function weights(graph, name) {
  const tensor = graph.initializer.find((t) => t.name === name);
  check(tensor?.dataType === 1 && tensor.dims.length === 4);
  return tensor;
}

// The pinned encoder has no bias or activation
// between these convolutions. Keep the second bias and the first padding.
export function rewrite(graph) {
  const stem = '/df_conv0/1/Conv',
    projection = '/df_conv0/2/Conv';
  const first = graph.node.find((n) => n.name === stem);
  const last = graph.node.find((n) => n.name === projection);
  check(first?.opType === 'Conv' && last?.opType === 'Conv');
  check(first.input.length === 2 && last.input.length === 3);
  const wire = first.output[0];
  check(last.input[0] === wire && graph.node.filter((n) => n.input.includes(wire)).length === 1);
  const group = first.attribute.find((a) => a.name === 'group');
  check(Number(group?.i) === 2);
  const a = weights(graph, first.input[1]),
    b = weights(graph, last.input[1]);
  const [channels, width, h, w] = a.dims.map(Number);
  const rows = Number(b.dims[0]);
  check(b.dims.join() === [rows, channels, 1, 1].join());
  const data = compose(floats(a), floats(b), channels);
  group.i = 1;
  last.attribute = first.attribute;
  last.input[0] = first.input[0];
  graph.node = graph.node.filter((n) => n !== first);
  graph.initializer = graph.initializer.filter((t) => t !== a && t !== b);
  graph.initializer.push({
    name: b.name,
    dataType: 1,
    dims: [rows, width * 2, h, w],
    rawData: new Uint8Array(data.buffer),
  });
}

function snapshot(tensor, shape) {
  if (!tensor) return;
  const dims = tensor.dims;
  if (dims.length !== shape.length || !shape.every((n, i) => n === dims[i])) return;
  const data = tensor.data;
  if (!(data instanceof Float32Array) || data.length !== shape.reduce((a, b) => a * b)) return;
  const copy = new Float32Array(data);
  if (copy.every((x) => Math.abs(x) <= 32)) return copy;
}

export function inputs(feeds) {
  if (!feeds || Object.getPrototypeOf(feeds) !== Object.prototype) return;
  if (Reflect.ownKeys(feeds).length !== 2) return;
  const arrays = [];
  for (const [name, shape] of Object.entries(features)) {
    const data = snapshot(cpuInput(feeds, name, 'float32'), shape);
    if (!data) return;
    arrays.push([name, data, shape]);
  }
  return Object.fromEntries(
    arrays.map(([name, data, shape]) => [name, new Tensor('float32', data, shape.slice())]),
  );
}

export async function compile(bytes, _session, backend) {
  const model = proto.onnx.ModelProto.decode(bytes);
  rewrite(model.graph);
  return speechPlan({
    backend,
    stages: ['net'],
    part: () => proto.onnx.ModelProto.encode(model).finish(),
    readInputs: inputs,
    predict: ({ net }, feeds) => net.run(feeds),
  });
}
