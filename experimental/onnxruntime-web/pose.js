// SPDX-License-Identifier: MIT
// W12 ViTPose Plus Small, fixed expert 2 and classic deconvolution head.
import proto from 'onnx-proto';
import { batchNorm, floats, linearWeights } from './onnx.js';

export const layout = { width: 384, tokens: 192, depth: 32, epsilon: 1e-12 };

function parameters(bytes) {
  const { graph } = proto.onnx.ModelProto.decode(bytes);
  const { weights } = linearWeights(graph.node);
  const tensors = new Map(graph.initializer.map((t) => [t.name, t]));
  const read = (key) => floats(tensors.get(key));
  const get = (name) => read('net.' + name);
  const positions = read('onnx::Add_1836');
  const offset = read('onnx::Add_1841');
  for (let i = 0; i < positions.length; i++) positions[i] += offset[i % 384];
  return {
    positions,
    get,
    pair: (name) => [get(name + '.weight'), get(name + '.bias')],
    projection(name) {
      const bias = 'net.' + name + '.bias';
      return [read(weights.get(bias)), read(bias)];
    },
  };
}

// Concatenate the 288 shared and 96 expert output columns of each input row.
export function joinExpert([left, a], [right, b]) {
  const width = a.length + b.length;
  const rows = left.length / a.length;
  const w = new Float32Array(rows * width),
    bias = new Float32Array(width);
  bias.set(a);
  bias.set(b, a.length);
  for (let r = 0; r < rows; r++) {
    w.set(left.subarray(r * a.length, (r + 1) * a.length), r * width);
    w.set(right.subarray(r * b.length, (r + 1) * b.length), r * width + a.length);
  }
  return [w, bias];
}

function embedding(p) {
  const [filter, bias] = p.pair('backbone.embeddings.patch_embeddings.projection');
  const weights = new Float32Array(filter.length);
  for (let j = 0; j < 768; j++) {
    const index = (j % 3) * 256 + Math.floor(j / 3);
    for (let d = 0; d < 384; d++) weights[j * 384 + d] = filter[d * 768 + index];
  }
  return [weights, bias];
}

function block(g, p, x, i) {
  const prefix = 'backbone.encoder.layer.' + i + '.';
  const norm = (input, tag) => g.norm(input, p.pair(prefix + 'layernorm_' + tag), 192);
  const projection = (name) => p.projection(prefix + name);
  const a = norm(x, 'before');
  const project = (name) => g.linear(a, projection('attention.attention.' + name), 192);
  const context = g.attention(project('query'), project('key'), project('value'));
  const skip = g.add(x, g.linear(context, projection('attention.output.dense'), 192));
  const hidden = g.linear(norm(skip, 'after'), projection('mlp.fc1'), 192, 'gelu');
  const fc = joinExpert(projection('mlp.fc2'), projection('mlp.experts.2'));
  return g.add(skip, g.linear(hidden, fc, 192));
}

// Distribute each input over 16 taps. Fold the BatchNorm scale into
// [in, out, dy, dx] and add its shift just once after the taps overlap.
function decoder(p, stage) {
  const filter = p.get('head.deconv' + stage + '.weight');
  const prefix = 'head.batchnorm' + stage + '.';
  const { scale, shift: bias } = batchNorm(p.get, prefix);
  const weights = new Float32Array(filter.length);
  for (let i = 0; i < filter.length; i++) {
    const d = Math.floor(i / 16) % 256;
    weights[(i & ~4095) + (i % 16) * 256 + d] = filter[i] * scale[d];
  }
  return { weights, bias };
}

function upsample(g, p, x, stage, h, w) {
  const { weights, bias } = decoder(p, stage);
  const taps = g.linear(x, [weights, new Float32Array(4096)], h * w);
  return g.scatter(taps, bias, h, w);
}

function head(p) {
  const [weights, bias] = p.pair('head.conv');
  const w = new Float32Array(256 * 32),
    b = new Float32Array(32);
  for (let i = 0; i < 256; i++)
    for (let d = 0; d < 17; d++) w[i * 32 + d] = weights[d * 256 + i];
  b.set(bias);
  return [w, b];
}

export function lower(bytes, g) {
  const p = parameters(bytes);
  const input = g.allocate(256 * 192 * 3);
  const embed = g.linear(g.patches(input), embedding(p), 192);
  let x = g.add(embed, g.constant(p.positions));
  for (let i = 0; i < 12; i++) x = block(g, p, x, i);
  x = g.norm(x, p.pair('backbone.layernorm'), 192);
  x = upsample(g, p, x, 1, 16, 12);
  x = upsample(g, p, x, 2, 32, 24);
  const scores = g.linear(x, head(p), 64 * 48);
  return { input, output: g.heatmaps(scores), count: 64 * 48 * 17 };
}
