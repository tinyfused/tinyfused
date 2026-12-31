// SPDX-License-Identifier: MIT
// Granite PatchTST, fixed W12 export. Each of seven series contributes a
// class token and 42 non-overlapping patches. Only class tokens reach the head.
import proto from 'onnx-proto';
import { batchNorm, floats, linearWeights } from './onnx.js';

// A BatchNorm in evaluation mode is affine. Fold it into the next projection
// once, before the backend packs the [input, output] matrix.
export function fold([w, b], { scale, shift }) {
  for (let col = 0; col < b.length; col++) {
    let v = b[col];
    for (let row = 0; row < scale.length; row++) {
      const i = row * b.length + col;
      v += w[i] * shift[row];
      w[i] *= scale[row];
    }
    b[col] = v;
  }
  return [w, b];
}

function projections(graph) {
  const { weights } = linearWeights(graph.node);
  const tensors = new Map(graph.initializer.map((t) => [t.name, t]));
  const get = (name) => floats(tensors.get(name));
  return {
    projection(name) {
      const bias = 'net.' + name + '.bias';
      return [get(weights.get(bias)), get(bias)];
    },
    norm: (name) => batchNorm(get, 'net.' + name + '.batchnorm.'),
    positions: get('onnx::Add_553'),
    cls: get('onnx::Expand_559'),
  };
}

function combinedQkv(p, prefix) {
  const norm = p.norm(prefix + 'norm_sublayer1');
  const w = new Float32Array(128 * 384);
  const b = new Float32Array(384);
  for (const [j, key] of ['q', 'k', 'v'].entries()) {
    const pair = p.projection(prefix + 'self_attn.' + key + '_proj');
    const [weight, bias] = fold(pair, norm);
    b.set(bias, 128 * j);
    for (let r = 0; r < 128; r++)
      w.set(weight.subarray(r * 128, r * 128 + 128), r * 384 + 128 * j);
  }
  return [w, b];
}

function block(g, p, x, layer) {
  const prefix = 'model.encoder.layers.' + layer + '.';
  const last = layer === 2;
  const queries = last ? 1 : 43;
  const rows = 7 * queries;
  const qkv = g.linear(x, combinedQkv(p, prefix), 301);
  const attended = g.attention(qkv, queries);
  const projected = g.linear(attended, p.projection(prefix + 'self_attn.out_proj'), rows);
  const skip = g.add(projected, x, rows, last ? 43 : 1);
  const wide = fold(p.projection(prefix + 'ff.0'), p.norm(prefix + 'norm_sublayer3'));
  const hidden = g.linear(skip, wide, rows, 'gelu');
  const out = g.linear(hidden, p.projection(prefix + 'ff.3'), rows);
  return g.add(out, skip, rows, 1);
}

export function lower(bytes, g) {
  const p = projections(proto.onnx.ModelProto.decode(bytes).graph);
  const input = g.allocate(512 * 7);
  const stats = g.statistics(input);
  const windows = g.windows(input, stats);
  const embed = g.linear(windows, p.projection('model.encoder.embedder.input_embedding'), 294);
  let x = g.tokens(embed, p.cls, p.positions);
  for (let i = 0; i < 3; i++) x = block(g, p, x, i);
  const prediction = g.linear(x, p.projection('head.projection'), 7);
  return { input, output: g.forecast(prediction, stats), count: 672 };
}
