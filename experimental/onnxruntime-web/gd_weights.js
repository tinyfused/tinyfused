// SPDX-License-Identifier: MIT
import { reader, withConstants } from './onnx.js';

const turned = 64; // Rotary positions turn a quarter of each attention head.

// Take columns of a [k, n] matrix in the given order.
function columns(matrix, n, order) {
  const out = new Float32Array(matrix.length / n * order.length);
  for (let i = 0; i < out.length; i++) out[i] = matrix[Math.floor(i / order.length) * n + order[i % order.length]];
  return out;
}

// The model turns channels j and j + 32 together, the shared rotary step j and
// j + 128. Attention sums over all channels of a head, so queries and keys can
// be reordered to match. The channels that never turn get an angle of zero.
const source = Array.from({ length: 256 }, (_, j) => {
  if (j < 32 || j >= 160) return j;
  return j < 128 ? j + 32 : j - 96;
});
const depth = source.length;

// Columns of all heads. `stride` is the distance from one head to the next.
const headwise = (n, stride, channel) =>
  Array.from({ length: n }, (_, j) => Math.floor(j / depth) * stride + channel(j % depth));

// Read decoder layers from an exported graph. The exporter names a module's
// nodes after its path below `root` and numbers repeated modules by `nth`.
export function decoderWeights(graph, { layout, width, inner, recurrent }, root) {
  const { tokens, width: channels, keyWidth } = layout;
  const { heads, mixed, taps: reach } = recurrent;
  const read = reader(withConstants(graph));
  const nodes = new Map(graph.node.map((n) => [n.name, n]));
  const operand = (name, ...dims) => read(nodes.get(root + name)?.input[1], ...dims);
  // The checkpoints have no biases. The shared projections add one.
  const linear = (name, k, n) => [operand(name + '/MatMul', k, n), new Float32Array(n)];
  const gain = (name, n) => operand(name + '/Mul_1', n);
  // The exporter splits the causal filter into one vector per tap.
  const filters = new Set(graph.initializer.filter((t) => t.dims.join() === String(mixed)).map((t) => t.name));
  const taps = graph.node.filter((n) => filters.has(n.input[1])).map((n) => read(n.input[1], mixed));

  function common(nth) {
    const mlp = (name, k, n) => linear(`mlp/${name}_proj${nth}`, k, n);
    return {
      first: gain('input_layernorm' + nth, width), second: gain('post_attention_layernorm' + nth, width),
      gate: mlp('gate', width, inner), up: mlp('up', width, inner), down: mlp('down', inner, width),
    };
  }

  return {
    read,
    // The stored sines carry the sign of the turn. The shared step applies it.
    tables(cos, sin) {
      const spread = (row, rest) => Float32Array.from({ length: tokens * depth }, (_, i) => {
        const j = source[i % depth];
        return j < turned ? row(Math.floor(i / depth) * turned + j, j) : rest;
      });
      return { cos: spread((i) => cos[i], 1), sin: spread((i, j) => (j < turned / 2 ? -sin[i] : sin[i]), 0) };
    },
    // `key` prefixes the parameters that the graph keeps by name.
    delta(i, nth, key) {
      const project = (name, n) => linear(`in_proj_${name}${nth}`, width, n);
      const filter = new Float32Array(reach * mixed);
      for (let j = 0; j < reach; j++) filter.set(taps[i * reach + j], j * mixed);
      return {
        ...common(nth), qkv: project('qkv', mixed), taps: filter, turn: project('z', channels),
        erase: [project('a', heads)[0], read(key + 'dt_bias', heads)], write: project('b', heads),
        rate: read(key + 'A_log', heads).map(Math.exp), norm: read(key + 'norm.weight', recurrent.depth),
        out: linear('out_proj' + nth, channels, width),
      };
    },
    attention(nth) {
      const [query] = linear('q_proj', width, 2 * channels), [key] = linear('k_proj', width, keyWidth);
      const pick = (matrix, n, order) => [columns(matrix, n, order), new Float32Array(order.length)];
      // Each query head is stored next to the gate of its output.
      return {
        ...common(nth), q: pick(query, 2 * channels, headwise(channels, 2 * depth, (j) => source[j])),
        open: pick(query, 2 * channels, headwise(channels, 2 * depth, (j) => depth + j)),
        k: pick(key, keyWidth, headwise(keyWidth, depth, (j) => source[j])), v: linear('v_proj', width, keyWidth),
        queryNorm: columns(gain('q_norm', depth), depth, source), keyNorm: columns(gain('k_norm', depth), depth, source),
        out: linear('o_proj', channels, width),
      };
    },
  };
}
