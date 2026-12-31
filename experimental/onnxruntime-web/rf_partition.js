// SPDX-License-Identifier: MIT
import { floats, linearWeights, prune } from './onnx.js';

// The portable export already stores patch and encoder matrices in [in, out]
// order. Recover anonymous MatMul names from the corresponding Add biases.
function parameters(graph) {
  const prefix = 'net.model.backbone.backbone.';
  const { weights } = linearWeights(graph.node);
  const names = new Map();
  for (const [bias, matrix] of weights)
    names.set(matrix, bias.replace(/\.bias$/, '.weight'));
  const values = new Map();
  for (const tensor of graph.initializer) {
    const name = names.get(tensor.name) ?? tensor.name;
    if (name.startsWith(prefix)) values.set(name.slice(prefix.length), floats(tensor));
  }
  // Each projection is packed once. Retaining those original matrices in
  // a captured lookup table would keep another 82 MiB alive per session.
  return name => {
    const value = values.get(name);
    if (!values.delete(name)) throw Error('Missing RF-DETR parameter ' + name);
    return value;
  };
}

export function partition(graph) {
  const get = parameters(graph);
  const taps = new Map();
  for (const i of [2, 5, 8, 11]) {
    const name = 'L' + i;
    taps.set('/net/model/backbone/backbone/encoder/layer.' + i + '/Add_1_output_0', name);
    const dim = [4, 145, 384].map(dimValue => ({ dimValue }));
    graph.input.push({ name, type: { tensorType: { elemType: 1, shape: { dim } } } });
  }
  for (const node of graph.node) node.input = node.input.map(key => taps.get(key) ?? key);
  prune(graph);
  return get;
}
