// SPDX-License-Identifier: MIT
import { floats } from './onnx.js';
import { multiply, panel } from './simd_linear.js';
import { attention, attentionSpace } from './kitten_attention.js';
import { blockProjection } from './kitten_quant.js';
const f = Math.fround;
const width = { model: 384, hidden: 1024 };
const root = 'm.bert.encoder.albert_layer_groups.0.albert_layers.0.';

function lookup(graph, products) {
  const w = new Map(graph.initializer.map((t) => [t.name, t]));
  const get = (k) => floats(w.get(k));
  function signed(key) {
    const t = w.get(key + '_q');
    return new Int8Array(t.rawData.buffer, t.rawData.byteOffset, t.rawData.length);
  }
  function weight(key) {
    const raw = signed(key),
      s = get(key + '_scale');
    const dim = Number(w.get(key + '_q').dims[1]);
    const axis = Number(graph.node.find((n) => n.input[0] === key + '_q').attribute[0].i);
    return Float32Array.from(raw, (q, i) => q * s[axis ? i % dim : Math.floor(i / dim)]);
  }
  function quant(name, id) {
    const key = 'onnx::MatMul_' + id;
    const weights = Uint8Array.from(signed(key), (q) => q + 128);
    const bias = get(name + '.bias');
    return blockProjection(weights, get(key + '_scale'), bias, products?.(weights, bias.length));
  }
  return { get, weight, quant };
}

// The weights that all twelve layers share lie at the start of the memory.
function kernels(wasm) {
  const mem = new Float32Array(wasm.memory.buffer);
  let end = 0;
  function reserve(x) {
    const offset = end;
    mem.set(x, end);
    end += x.length;
    return offset;
  }
  const none = reserve(new Float32Array(width.hidden));

  // FP32 tiles of 128 match the reduction boundaries in the CPU backend.
  // Each tile is a product of its own and is then added to the others.
  function linear(mat, bias) {
    const n = bias.length,
      k = mat.length / n;
    const tiles = [];
    for (let i = 0; i < k; i += 128)
      tiles.push(reserve(panel(mat.subarray(i * n, (i + 128) * n), 128, n)));
    const b = reserve(bias);
    return (x, y, rows, free) => {
      multiply(wasm, x, tiles[0], none, y, rows, 128, n, k);
      for (let j = 1; j < tiles.length; j++) {
        multiply(wasm, x + 128 * j, tiles[j], none, free, rows, 128, n, k);
        wasm.add(4 * y, 4 * free, rows * n);
      }
      for (let r = 0; r < rows; r++) wasm.add(4 * (y + r * n), 4 * b, n);
    };
  }
  function normalize(weight, bias) {
    const w = reserve(weight),
      b = reserve(bias);
    return (x, rows) => wasm.normalize(4 * x, 4 * w, 4 * b, rows, 4 * weight.length);
  }
  // Integer products of the block quantization, exact in 32-bit floats.
  function blocks(weights, n) {
    const tiles = [];
    for (let i = 0; i < weights.length; i += 32 * n)
      tiles.push(reserve(panel(weights.subarray(i, i + 32 * n), 32, n)));
    return (q, rows, pos) => {
      const y = end + q.length;
      mem.set(q, end);
      multiply(wasm, end, tiles[pos / 32], none, y, rows, 32, n);
      return mem.subarray(y, y + rows * n);
    };
  }
  return { mem, linear, normalize, blocks, free: () => end };
}

function norm(w, b) {
  const n = w.length;
  return (x) => {
    for (let i = 0; i < x.length; i += n) {
      let mean = 0,
        squares = 0;
      for (let j = 0; j < n; j++) {
        const d = f(x[i + j] - mean);
        mean = f(mean + f(d / (j + 1)));
        squares = f(squares + d * f(x[i + j] - mean));
      }
      const std = f(Math.sqrt(f(f(squares / n) + 1e-12)));
      for (let j = 0; j < n; j++) x[i + j] = f(f(x[i + j] - mean) / std) * w[j] + b[j];
    }
    return x;
  };
}

function embedding({ get, weight, quant }) {
  const emb = 'm.bert.embeddings.';
  const words = weight(emb + 'word_embeddings.weight'),
    pos = weight(emb + 'position_embeddings.weight'),
    tok = get(emb + 'token_type_embeddings.weight');
  const input = norm(get(emb + 'LayerNorm.weight'), get(emb + 'LayerNorm.bias')),
    project = quant('m.bert.encoder.embedding_hidden_mapping_in', 5356);
  return (ids) => {
    const x = new Float32Array(ids.length * 128);
    for (let i = 0; i < x.length; i++)
      x[i] = f(words[Number(ids[i >> 7]) * 128 + (i % 128)] + tok[i % 128]) + pos[i];
    return project(input(x));
  };
}

// Pack the shared six projections once. Neither backend retains the protobuf.
export function layers(source, project, normalize, products) {
  const params = lookup(source, products);
  const get = (name) => params.get(root + name);
  const linear = (name, id, activate = false) =>
    project(params.weight('onnx::MatMul_' + id), get(name + '.bias'), activate);
  const norm = (name) => normalize(get(name + '.weight'), get(name + '.bias'));
  return {
    embed: embedding(params),
    finish: params.quant('m.bert_encoder', 5549),
    q: linear('attention.query', 5357),
    k: linear('attention.key', 5367),
    v: linear('attention.value', 5368),
    o: linear('attention.dense', 5370),
    post: norm('attention.LayerNorm'),
    a: linear('ffn', 5371, true),
    b: linear('ffn_output', 5372),
    final: norm('full_layer_layer_norm'),
  };
}

// Offsets of the values of one call after the weights. Four rows are
// normalized together, so each matrix has room for a multiple of four.
function workspace(start, n, limit) {
  const rows = Math.ceil(n / 4) * 4;
  let end = start;
  const matrix = (columns) => (end += rows * columns) - rows * columns;
  const [x, r, q, k, v, y] = Array.from({ length: 6 }, () => matrix(width.model));
  const hidden = matrix(width.hidden);
  if (end + Math.max(rows * width.hidden, attentionSpace(n)) > limit)
    throw Error('Kitten scratch exhausted');
  return { x, r, q, k, v, y, hidden, free: end };
}

export function albert(graph, wasm) {
  const { mem, linear, normalize, blocks, free } = kernels(wasm);
  const { embed, finish, q, k, v, o, post, a, b, final } = layers(graph, linear, normalize, blocks);
  return (ids) => {
    const n = ids.length,
      s = workspace(free(), n, mem.length);
    mem.set(embed(ids), s.x);
    for (let i = 0; i < 12; i++) {
      q(s.x, s.q, n, s.free);
      k(s.x, s.k, n, s.free);
      v(s.x, s.v, n, s.free);
      attention(wasm, mem, s, n);
      o(s.y, s.r, n, s.free);
      wasm.add(4 * s.r, 4 * s.x, n * width.model);
      post(s.r, n);
      a(s.r, s.hidden, n, s.free);
      wasm.gelu(4 * s.hidden, n * width.hidden);
      b(s.hidden, s.x, n, s.free);
      wasm.add(4 * s.x, 4 * s.r, n * width.model);
      final(s.x, n);
    }
    return finish(mem.slice(s.x, s.x + n * width.model));
  };
}
