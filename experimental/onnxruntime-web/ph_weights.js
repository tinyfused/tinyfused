// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';
import { floats } from './onnx.js';

// The pinned exporter transposes the transformer's bias-free MatMul weights.
// The flow head and EOS use Gemm with the original [out, in] orientation.
function transpose(tensor) {
  const [k, n] = tensor.dims.map(Number);
  const a = floats(tensor), b = new Float32Array(a.length);
  for (let i = 0; i < k; i++)
    for (let j = 0; j < n; j++) b[j * k + i] = a[i * n + j];
  return { data: b, k, n };
}

export function weights(bytes, matrix) {
  const model = proto.onnx.ModelProto.decode(bytes);
  const graph = model.graph;
  const constants = new Map();
  const tensors = new Map(graph.initializer.map(t => [t.name, t]));
  const products = new Map();
  for (const node of graph.node) {
    if (node.opType === 'Constant') constants.set(node.name, node.attribute[0].t);
    if (node.opType !== 'MatMul' || !tensors.has(node.input[1])) continue;
    const name = node.name.split('/').slice(1, -1).join('.');
    products.set('model.' + name, tensors.get(node.input[1]));
  }

  return parameters(matrix, tensors, products, constants);
}

function parameters(matrix, tensors, products, constants) {
  function linear(name, rows = 1) {
    if (products.has(name)) {
      const { data, k, n } = transpose(products.get(name));
      return matrix(data, undefined, k, n, rows);
    }
    const weight = tensors.get('net.' + name + '.weight');
    const [n, k] = weight.dims.map(Number);
    return matrix(floats(weight), get(name + '.bias'), k, n, rows);
  }

  function get(name) {
    if (name === 'flow_head.initial' || name === 'flow_head.time') name = name.slice(10);
    return floats(tensors.get('net.' + name) ?? tensors.get(name));
  }

  function rotation() {
    const table = new Float32Array(2 * 129 * 64);
    for (const [i, id] of [4, 13].entries()) {
      const tensor = constants.get('/layers.0/self_attn/Constant_' + id);
      table.set(floats(tensor), i * 129 * 64);
    }
    return table;
  }

  function release() {
    tensors.clear();
    products.clear();
    constants.clear();
  }

  return { get, linear, rotation, release };
}
