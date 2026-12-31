// SPDX-License-Identifier: MIT
import { fixedGraph } from './fixed_graph.js';
import { prune } from './onnx.js';

export { prune };

export function history(data) {
  if (!data.every((x) => x >= -64 && x <= 64)) return false;
  const mean = data.reduce((a, x) => a + x, 0) / data.length;
  const variance = data.reduce((a, x) => a + (x - mean) ** 2, 0) / data.length;
  return variance >= 0.01;
}

function check(valid) {
  if (!valid) throw Error('Unexpected Chronos-2 graph layout');
}

function vector(constant, expected) {
  check(constant?.opType === 'Constant');
  const t = constant.attribute[0].t;
  check(t.dataType === 7 && t.dims.join() === String(expected.length));
  const { rawData } = t;
  const values = new DataView(rawData.buffer, rawData.byteOffset, rawData.byteLength);
  check(expected.every((n, i) => BigInt(n) === values.getBigInt64(i * 8, true)));
}

function projection(get, key, suffix) {
  const matrix = get(key + '/MatMul', 'MatMul');
  const shape = get('Constant' + suffix, 'Constant');
  vector(shape, [128, 1, 12, 64]);
  const reshape = get('Reshape' + suffix, 'Reshape');
  check(reshape.input[0] === matrix.output[0] && reshape.input[1] === shape.output[0]);
  return matrix;
}

// Only layer.1 operates across series. There is one series at each time
// position, so its finite softmax has one value, exactly 1. Bypass the
// head reshapes and mixing while retaining the learned V and O matrices.
export function simplifyGroup(nodes, prefix) {
  const get = (name, type) => {
    const node = nodes.get(prefix + name);
    check(node?.opType === type);
    return node;
  };
  const q = projection(get, 'q', '');
  const k = projection(get, 'k', '_1');
  const v = projection(get, 'v', '_2');
  check(q.input[0] === k.input[0] && q.input[0] === v.input[0]);
  const softmax = get('Softmax', 'Softmax');
  const axis = softmax.attribute.find((a) => a.name === 'axis');
  check(Number(axis?.i) === -1);
  check(get('MatMul_1', 'MatMul').input[0] === softmax.output[0]);
  const out = get('o/MatMul', 'MatMul');
  check(out.input[0] === get('Reshape_3', 'Reshape').output[0]);
  out.input[0] = v.output[0];
}

// After the last time attention, all remaining normalization, singleton
// mixing and feed-forward operations are independent across the 128 rows.
export function moveForecastSlice(nodes) {
  const at = nodes.findIndex((op) => op.name === '/Slice');
  check(at >= 4);
  const moved = nodes.splice(at - 4, 5);
  const slice = moved[4];
  check(slice.input[0] === '/encoder/final_layer_norm/Mul_1_output_0');
  for (const [i, value] of [-4, 9223372036854775807n, 1, 1].entries()) {
    const source = moved.find((op) => op.output[0] === slice.input[i + 1]);
    vector(source, [value]);
  }
  const last = nodes.findIndex((op) => op.name === '/encoder/block.11/layer.1/Transpose');
  check(nodes[last]?.input[0] === '/encoder/block.11/layer.0/Add_output_0');
  const uses = nodes.filter((op) => op.input[0] === slice.output[0]);
  check(uses.length === 2);
  for (const op of uses) op.input[0] = slice.input[0];
  slice.input[0] = nodes[last].input[0];
  nodes[last].input[0] = slice.output[0];
  nodes.splice(last, 0, ...moved);
}

export function rewrite(graph) {
  check(graph.node.length === 1541 && graph.initializer.length === 170);
  const nodes = new Map(graph.node.map((n) => [n.name, n]));
  for (let i = 0; i < 12; i++)
    simplifyGroup(nodes, '/encoder/block.' + i + '/layer.1/self_attention/');
  moveForecastSlice(graph.node);
  prune(graph);
  check(graph.initializer.length === 146);
  check(graph.node.filter((n) => n.opType === 'Softmax').length === 12);
}

export const { compile } = fixedGraph({
  model: 'Chronos-2', shape: [1, 1968], resultShape: [1, 21, 64], accepts: history, rewrite,
});
