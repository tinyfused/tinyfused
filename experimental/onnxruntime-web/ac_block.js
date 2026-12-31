// SPDX-License-Identifier: MIT
// One ACE-Step transformer block. Its input rows are 128 music tokens, six
// rows of time modulation and 128 condition tokens.
import { snapshots } from './encoder_layout.js';
import { reader } from './onnx.js';

export const layout = {
  tokens: 128, width: 2048, depth: 128, keyWidth: 1024, epsilon: 1e-6, cacheBytes: 1.5 * 2 ** 20,
};
const { tokens, width, depth, keyWidth } = layout;
const inner = 6144;
export const parts = 6;
export const rows = tokens + parts + tokens;

export const snapshot = snapshots(rows * width, 'ACE-Step block');

// The exporter renames transposed matrices. Their nodes keep the module path.
export function blockWeights(graph) {
  const read = reader(graph), nodes = new Map(graph.node.map((n) => [n.name, n]));
  function constant(name, ...dims) {
    const node = nodes.get('/layer/' + name);
    if (!node) throw Error('ACE-Step node ' + name);
    return read(node.input[1], ...dims);
  }
  const gain = (name, n = width) => read(`layer.${name}.weight`, n);
  const matrix = (name, k, n) => [constant(name + '_proj/MatMul', k, n), new Float32Array(n)];
  const attention = (name) => ({
    norm: gain(name + '_norm'), qNorm: gain(name + '.q_norm', depth), kNorm: gain(name + '.k_norm', depth),
    q: matrix(name + '/q', width, width), k: matrix(name + '/k', width, keyWidth),
    v: matrix(name + '/v', width, keyWidth), out: matrix(name + '/o', width, width),
  });
  const table = (name) => constant('self_attn/' + name, 1, 1, tokens, depth);
  return {
    table: read('layer.scale_shift_table', 1, parts, width), tables: [table('Mul'), table('Mul_1')],
    self: attention('self_attn'), cross: attention('cross_attn'),
    mlp: {
      norm: gain('mlp_norm'), gate: matrix('mlp/gate', width, inner),
      up: matrix('mlp/up', width, inner), down: matrix('mlp/down', inner, width),
    },
  };
}

// The kernel supplies the operations. `moved` scales and shifts by two
// modulation rows, `gated` adds an update scaled by the third.
export function decode(ops, input, { table, tables, self, cross, mlp }) {
  const part = (first, count) => ops.slice(input, first * width, count * width);
  const music = part(0, tokens), conditions = part(tokens + parts, tokens);
  const modulation = ops.plus(part(tokens, parts), ops.constant(table));
  const project = (x, pair) => ops.linear(x, pair, tokens);
  const headed = (x, pair, gain) => {
    const y = project(x, pair);
    return ops.rms(y, gain, (tokens * pair[1].length) / depth);
  };
  function attend({ q, k, v, qNorm, kNorm, out }, x, source, turn = (y) => y) {
    const queries = turn(headed(x, q, qNorm), width), keys = turn(headed(source, k, kNorm), keyWidth);
    return project(ops.attention(queries, keys, project(source, v)), out);
  }
  const angles = tables.map(ops.constant), rotate = (x, n) => ops.rotary(x, angles, n);
  const own = ops.moved(ops.rms(music, self.norm, tokens), modulation, 0);
  const played = ops.gated(music, attend(self, own, own, rotate), modulation, 2);
  const guided = ops.add(played, attend(cross, ops.rms(played, cross.norm, tokens), conditions));
  const hidden = ops.moved(ops.rms(guided, mlp.norm, tokens), modulation, 3);
  const opened = ops.swiglu(project(hidden, mlp.gate), project(hidden, mlp.up), inner);
  return ops.gated(guided, project(opened, mlp.down), modulation, 5);
}
