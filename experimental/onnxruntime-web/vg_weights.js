// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';
import { floats, prune } from './onnx.js';

export function decode(bytes) {
  return proto.onnx.ModelProto.decode(bytes);
}

export function stemBytes(model) {
  const { graph } = model;
  const first = graph.node.findIndex((node) => node.opType === 'LayerNormalization');
  if (first < 1) throw Error('Missing VGGT patch projection');
  // The token output of the first eight blocks has the same layout as
  // their input. Reuse its type and remove everything past the patch stem.
  graph.output[0].name = graph.node[first].input[0];
  graph.node.length = first;
  prune(graph);
  return proto.onnx.ModelProto.encode(model).finish();
}

export function parameters(graph) {
  const inits = Object.create(null);
  for (const tensor of graph.initializer) {
    if (tensor.dataType === 1)
      inits[tensor.name] = { f32: floats(tensor), dims: tensor.dims.map(Number) };
  }
  return { inits };
}

function projection({ f32, dims: [k, n] }, bias, j, name) {
  if (k !== (j === 3 ? 4096 : 1024) || n !== [3072, 1024, 4096, 1024][j] || bias.length !== n)
    throw Error('Unexpected VGGT matrix ' + name);
  return [f32, bias, k, n];
}

function layerFlags(dino, end, count, i) {
  return {
    dino,
    global: !dino && i % 2 === 1,
    first: dino && end === 8 && i === 0,
    last: dino && end === 24 && i === 7,
    frameOut: !dino && i === count - 2,
    globalOut: !dino && i === count - 1,
  };
}

function layer(inits, matrices, dino, end, count, i) {
  const prefix = dino ? 'layers.' + i + '.' : (i % 2 ? 'globals.' : 'frames.') + (i >> 1) + '.';
  const read = (name) => inits[name].f32;
  const norm = (key) => [read(prefix + key + '.weight'), read(prefix + key + '.bias')];
  return {
    ...layerFlags(dino, end, count, i),
    norm,
    matrix(j, key) {
      const name = prefix + key;
      return projection(matrices[i * 4 + j], read(name + '.bias'), j, name);
    },
    read,
    scale: (key) => read(prefix + key + '.gamma'),
  };
}

export function layers(graph, name) {
  const { inits } = parameters(graph);
  const matrices = graph.node
    .filter((n) => n.opType === 'MatMul' && inits[n.input[1]])
    .map((n) => inits[n.input[1]]);
  const dino = name.startsWith('dino');
  const end = Number(name.replace(/^\D+/, ''));
  const count = dino ? 8 : { 4: 10, 11: 14, 17: 12, 23: 12 }[end];
  if (matrices.length !== count * 4) throw Error('Unexpected VGGT layer count');
  return Array.from({ length: count }, (_, i) => layer(inits, matrices, dino, end, count, i));
}

export function rotary() {
  const cs = new Float32Array(192 * 64),
    sn = new Float32Array(cs.length);
  for (let i = 0; i < 192; i++)
    for (let d = 0; d < 64; d++) {
      const u = i < 5 ? 0 : 1 + (d < 32 ? Math.floor((i - 5) / 17) : (i - 5) % 17);
      const angle = Math.fround(u * Math.fround(1 / Math.fround(100 ** ((d % 16) / 16))));
      cs[i * 64 + d] = Math.cos(angle);
      sn[i * 64 + d] = (d % 32 < 16 ? -1 : 1) * Math.sin(angle);
    }
  return [cs, sn];
}
