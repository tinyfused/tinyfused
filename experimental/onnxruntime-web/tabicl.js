// SPDX-License-Identifier: MIT
// TabICL v1, single ensemble member. Q, K and V are exported either
// separately, as Q + KV, or in one matrix depending on the attention path.
import proto from 'onnx-proto';
import { floats, linearWeights } from './onnx.js';

export function split([w, b], width) {
  const parts = [];
  for (let offset = 0; offset < b.length; offset += width) {
    const matrix = new Float32Array(width * width);
    for (let i = 0; i < width; i++) {
      const start = i * b.length + offset;
      matrix.set(w.subarray(start, start + width), i * width);
    }
    parts.push([matrix, b.subarray(offset, offset + width)]);
  }
  return parts;
}

function bindings(graph) {
  const tensors = new Map(graph.initializer.map((t) => [t.name, t]));
  for (const node of graph.node)
    if (node.opType === 'Identity') tensors.set(node.output[0], tensors.get(node.input[0]));
  const get = (key) => floats(tensors.get(key));
  const { weights } = linearWeights(graph.node);
  const projection = (bias) => [get(weights.get(bias)), get(bias)];
  // The pinned graph ends each sequence of Q/K/V products with out_proj.
  const inputs = new Map();
  let group = [];
  for (const bias of weights.keys()) {
    if (bias.startsWith('onnx::Add_') || bias.endsWith('.in_proj_bias')) group.push(bias);
    if (bias.endsWith('.attn.out_proj.bias')) {
      inputs.set(bias, group);
      group = [];
    }
  }
  const cos = graph.node.find((n) => n.opType === 'Cos');
  const angles = floats(graph.node.find((n) => n.output[0] === cos.input[0]).attribute[0].t);
  return {
    get,
    rotation: angles.map((v, i) => (i % 2 ? Math.sin(v) : Math.cos(v))),
    norm: (name) => [get(name + '.weight'), get(name + '.bias')],
    linear: (name) => projection(name + '.bias'),
    projections: (name, d) =>
      inputs.get(name + 'attn.out_proj.bias').flatMap((key) => split(projection(key), d)),
  };
}

function block(g, p, name, query, context, layout) {
  const { batches, queries, keys, width, rotate } = layout;
  const rows = batches * queries;
  const count = rows * width;
  const [qw, kw, vw] = p.projections(name, width);
  const norm = p.norm(name + 'norm1');
  const x = g.norm(query, norm, rows);
  // In-context prediction reads K and V from the training prefix only.
  const source = query === context ? x : g.norm(context, norm, batches * keys);
  const q = g.linear(x, qw, rows);
  const k = g.linear(source, kw, batches * keys);
  const v = g.linear(source, vw, batches * keys);
  const position = (t) => (rotate ? g.rotate(t, p.rotation) : t);
  const z = g.attention(position(q), position(k), v, layout);
  const residual = g.add(query, g.linear(z, p.linear(name + 'attn.out_proj'), rows), count);
  const normalized = g.norm(residual, p.norm(name + 'norm2'), rows);
  const hidden = g.linear(normalized, p.linear(name + 'linear1'), rows, 'gelu');
  return g.add(residual, g.linear(hidden, p.linear(name + 'linear2'), rows), count);
}

function columns(g, p, input) {
  const name = 'net.col_embedder.';
  let x = g.embed(input, p.linear(name + 'in_linear'));
  const layout = { batches: 12, keys: 128, width: 128, depth: 32 };
  for (let i = 0; i < 3; i++) {
    const layer = name + 'tf_col.blocks.' + i + '.';
    const vectors = p.get(layer + 'ind_vectors');
    const repeated = new Float32Array(12 * vectors.length);
    for (let j = 0; j < 12; j++) repeated.set(vectors, j * vectors.length);
    const train = g.slice(x, 12, 160 * 128, 128 * 128, 0);
    const hidden = block(g, p, layer + 'multihead_attn1.', g.constant(repeated), train, {
      ...layout,
      queries: 128,
    });
    x = block(g, p, layer + 'multihead_attn2.', x, hidden, { ...layout, queries: 160 });
  }
  function factor(key) {
    const projected = g.linear(x, p.linear(name + 'out_' + key), 1920);
    return g.norm(projected, p.norm(name + 'ln_' + key), 1920);
  }
  return g.rows(input, factor('w'), factor('b'), p.get('net.row_interactor.cls_tokens'));
}

function rows(g, p, x) {
  const name = 'net.row_interactor.';
  const layout = { batches: 160, queries: 16, keys: 16, width: 128, depth: 16, rotate: true };
  for (let i = 0; i < 3; i++) x = block(g, p, name + 'tf_row.blocks.' + i + '.', x, x, layout);
  const cls = g.slice(x, 160, 16 * 128, 512, 0);
  return g.norm(cls, p.norm(name + 'out_ln'), 640);
}

export function padDecoder([w, b]) {
  const matrix = new Float32Array(1024 * 16);
  for (let i = 0; i < 1024; i++) matrix.set(w.subarray(i * 10, i * 10 + 10), i * 16);
  const bias = new Float32Array(16);
  bias.set(b);
  return [matrix, bias];
}

function predict(g, p, input, encoded) {
  const name = 'net.icl_predictor.';
  const labels = p.get('onnx::Gather_6030').slice(0, 3 * 512);
  const bias = p.get(name + 'y_encoder.bias');
  const layout = { batches: 1, queries: 160, keys: 128, width: 512, depth: 128 };
  let x = g.label(input, encoded, labels, bias);
  for (let i = 0; i < 12; i++) x = block(g, p, name + 'tf_icl.blocks.' + i + '.', x, x, layout);
  const test = g.slice(x, 1, 160 * 512, 32 * 512, 128 * 512);
  const norm = g.norm(test, p.norm(name + 'ln'), 32);
  const hidden = g.linear(norm, p.linear(name + 'decoder.0'), 32, 'gelu');
  const logits = g.linear(hidden, padDecoder(p.linear(name + 'decoder.2')), 32);
  return g.probabilities(logits);
}

export function lower(bytes, g) {
  const p = bindings(proto.onnx.ModelProto.decode(bytes).graph);
  const input = g.allocate(2048);
  const encoded = rows(g, p, columns(g, p, input));
  return { input, output: predict(g, p, input, encoded), count: 96 };
}
