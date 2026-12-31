// SPDX-License-Identifier: MIT
// Pipecat Smart Turn v3.2.
// The SHA fixes node order, parameter layout and operator attributes.
import proto from 'onnx-proto';
import { floats, linearWeights } from './onnx.js';

export const layout = { width: 384, tokens: 400, depth: 64, epsilon: 1e-5 };

// The ONNX MatMul constants are already [in, out]. Convolution and classifier
// weights have their output dimension first. Keep each projection next to its bias.
// Bind by graph edges. Only the four key projections have no Add node.
// Their output names are fixed by the pinned ONNX export.
export function projectionWeights(nodes) {
  const { sources, weights: names } = linearWeights(nodes);
  for (const [i, out] of ['linear_1', 'linear_7', 'linear_13', 'linear_19'].entries()) {
    names.set('inner.encoder.layers.' + i + '.self_attn.k_proj.bias', sources.get(out));
  }
  return names;
}

function parameters(bytes) {
  const { graph } = proto.onnx.ModelProto.decode(bytes);
  const tensors = new Map(graph.initializer.map((t) => [t.name, t]));
  const names = projectionWeights(graph.node);
  const get = (name) => floats(tensors.get('inner.' + name));
  const pair = (key) => [get(key + '.weight'), get(key + '.bias')];
  function projection(key) {
    const bias = key.endsWith('k_proj') ? new Float32Array(384) : get(key + '.bias');
    const weight = names.get('inner.' + key + '.bias');
    return [floats(tensors.get(weight)), bias];
  }
  return { get, pair, projection };
}

function patches(filter, depth) {
  const weights = new Float32Array(filter.length);
  for (let i = 0; i < filter.length; i++) {
    const c = Math.floor(i / 3) % depth;
    const out = Math.floor(i / (3 * depth));
    weights[((i % 3) * depth + c) * 384 + out] = filter[i];
  }
  return weights;
}

function stem(g, p, input) {
  function conv(x, stride, depth) {
    const [w, b] = p.pair('encoder.conv' + stride);
    const cols = g.gather(x, stride, depth);
    return g.linear(cols, [patches(w, depth), b], 800 / stride, 'gelu');
  }
  const features = conv(conv(input, 1, 80), 2, 384);
  return g.add(features, g.constant(p.get('encoder.embed_positions.weight')));
}

function layer(g, p, x, i) {
  const prefix = 'encoder.layers.' + i + '.';
  const norm = (v, name) => g.norm(v, p.pair(prefix + name + '_layer_norm'), 400);
  const project = (v, name, activation) =>
    g.linear(v, p.projection(prefix + name), 400, activation);
  const a = norm(x, 'self_attn');
  const q = project(a, 'self_attn.q_proj');
  const k = project(a, 'self_attn.k_proj');
  const v = project(a, 'self_attn.v_proj');
  const context = g.attention(q, k, v);
  const skip = g.add(x, project(context, 'self_attn.out_proj'));
  const hidden = project(norm(skip, 'final'), 'fc1', 'gelu');
  return g.add(skip, project(hidden, 'fc2'));
}

function classify(g, p, enc) {
  const hidden = g.linear(enc, p.projection('pool_attention.0'), 400, 'tanh');
  const pooled = g.pool(enc, hidden, p.projection('pool_attention.2'));
  const logits = g.dense(pooled, p.pair('classifier.0'));
  const features = g.norm(logits, p.pair('classifier.1'), 1, 'gelu');
  const head = g.dense(features, p.pair('classifier.4'), 'gelu');
  return g.dense(head, p.pair('classifier.6'), 'sigmoid');
}

export function lower(bytes, g) {
  const p = parameters(bytes);
  const input = g.allocate(64000);
  let x = stem(g, p, input);
  for (let i = 0; i < 4; i++) x = layer(g, p, x, i);
  const encoded = g.norm(x, p.pair('encoder.layer_norm'), 400);
  return { input, output: classify(g, p, encoded) };
}
