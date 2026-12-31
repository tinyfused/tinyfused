// SPDX-License-Identifier: MIT
import { fixedGraph } from './fixed_graph.js';
import { floats } from './onnx.js';
import { imageNetCrop } from './plans.js';

function check(value) {
  if (!value) throw Error('Unexpected SAM 2.1 projection layout');
}

// The high-resolution skip connections have no activation or other users
// between the two 1x1 projections. Compose both affine maps once in FP64.
export function compose([a, b], [q, t]) {
  const width = a.length / b.length;
  const w = new Float64Array(t.length * width), bias = Float64Array.from(t);
  for (let j = 0; j < t.length; j++)
    for (let k = 0; k < b.length; k++) {
      const scale = q[j * b.length + k];
      bias[j] += scale * b[k];
      for (let i = 0; i < width; i++) w[j * width + i] += scale * a[k * width + i];
    }
  return [Float32Array.from(w), Float32Array.from(bias)];
}

function pointwise(node) {
  check(node?.opType === 'Conv');
  const attrs = new Map(node.attribute.map((a) => [a.name, a]));
  check(Number(attrs.get('group')?.i) === 1);
  check(attrs.get('pads')?.ints.join() === '0,0,0,0');
  for (const attr of ['kernel_shape', 'strides', 'dilations'])
    check(attrs.get(attr)?.ints.join() === '1,1');
}

function exclusivelyUsed(graph, name) {
  check(!graph.output.some((output) => output.name === name));
  check(graph.node.filter((node) => node.input.includes(name)).length === 1);
}

function parameter(graph, name, dims) {
  exclusivelyUsed(graph, name);
  const t = graph.initializer.find((value) => value.name === name);
  check(t?.dataType === 1 && t.dims.join() === dims.join());
  const data = floats(t);
  check(data.length === dims.reduce((a, b) => a * b));
  return data;
}

function projection(graph, node, input, output) {
  return [
    parameter(graph, node.input[1], [output, input, 1, 1]),
    parameter(graph, node.input[2], [output]),
  ];
}

function tensor(name, dims, data) {
  return { name, dims, dataType: 1, rawData: new Uint8Array(data.buffer) };
}

export function fuse(graph, level, width, channels) {
  const find = (name) => graph.node.find((n) => n.name === name);
  const neck = find('/net/vision_encoder/neck/convs.' + (3 - level) + '/Conv');
  const mask = find('/net/conv_s' + level + '/Conv');
  pointwise(neck);
  pointwise(mask);
  check(mask.input[0] === neck.output[0]);
  exclusivelyUsed(graph, neck.output[0]);
  const first = projection(graph, neck, width, 256);
  const second = projection(graph, mask, 256, channels);
  const [w, b] = compose(first, second);
  const dead = new Set([...neck.input.slice(1), ...mask.input.slice(1)]);
  graph.node = graph.node.filter((n) => n !== neck);
  graph.initializer = graph.initializer.filter((t) => !dead.has(t.name));
  graph.initializer.push(tensor(mask.input[1], [channels, width, 1, 1], w));
  graph.initializer.push(tensor(mask.input[2], [channels], b));
  mask.input[0] = neck.input[0];
}

export function rewrite(graph) {
  check(graph.node.length === 3480 && graph.initializer.length === 290);
  fuse(graph, 0, 96, 32);
  fuse(graph, 1, 192, 64);
}

export const { compile } = fixedGraph({
  model: 'SAM 2.1', shape: [1, 3, 1024, 1024], resultShape: [1, 196611],
  accepts: imageNetCrop, rewrite,
});
