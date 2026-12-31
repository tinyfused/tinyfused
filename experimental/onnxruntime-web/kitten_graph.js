// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';
import { prune } from './onnx.js';
export const encoded = '/bert_encoder/Add_output_0';

// Keep the duration projection in ORT but make CPU block quantization
// explicit. The three boundary projections use signed groups of 32.
function roundDuration(graph, projection) {
  const x = projection.input[0];
  const nodes = [];
  const name = (k) => 'tinyfused/kitten/' + k;
  function constant(key, values, integer = false) {
    const id = name(key);
    graph.initializer.push({
      name: id,
      dataType: integer ? 7 : 1,
      dims: [values.length],
      ...(integer ? { int64Data: values } : { floatData: values }),
    });
    return id;
  }
  function op(opType, input, attribute = []) {
    const id = name(opType + nodes.length);
    nodes.push({ name: id, opType, input, attribute, output: [id] });
    return id;
  }
  const groups = op('Reshape', [x, constant('blocks', [-1, 32], true)]);
  const max = op('ReduceMax', [op('Abs', [groups])], [{ name: 'axes', type: 7, ints: [1] }]);
  const safe = op('Max', [max, constant('minimum', [1e-20])]);
  const bound = constant('bound', [127]);
  const scale = op('Div', [safe, bound]),
    inv = op('Div', [bound, safe]);
  const q = op('Round', [op('Mul', [groups, inv])]);
  projection.input[0] = op('Reshape', [op('Mul', [q, scale]), op('Shape', [x])]);
  graph.node.splice(graph.node.indexOf(projection), 0, ...nodes);
}

export function remaining(model) {
  const g = model.graph;
  g.node = g.node.filter((n) => !n.output.includes(encoded));
  const dim = [{ dimValue: 1 }, { dimParam: 'tokens' }, { dimValue: 192 }];
  g.input.push({ name: encoded, type: { tensorType: { elemType: 1, shape: { dim } } } });
  roundDuration(
    g,
    g.node.find((n) => n.name === '/duration_proj/linear_layer/MatMul'),
  );
  prune(g);
  return proto.onnx.ModelProto.encode(model).finish();
}
