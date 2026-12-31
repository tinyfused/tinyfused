// SPDX-License-Identifier: MIT
import { fixedGraph } from './fixed_graph.js';

const shape = [1, 23, 768];
const resultShape = [1, 14, 12, 3];
const span = '/span/span_rep_layer/';
const projection = 'span.span_rep_layer.out_project.';

function requireLayout(valid) {
  if (!valid) throw Error('Unexpected GLiNER graph layout');
}

function parameter(graph, name, dims) {
  const tensor = graph.initializer.find((value) => value.name === name);
  requireLayout(tensor?.dataType === 1 && tensor.dims.join() === dims.join());
  requireLayout(tensor.rawData.byteLength === dims.reduce((a, b) => a * b, 4));
  return tensor;
}

function emit(graph, opType, name, input, attribute = []) {
  const output = 'tinyfused/' + name;
  graph.node.push({ name: output, opType, input, output: [output], attribute });
  return output;
}

// ReLU commutes with the endpoint gather. Reuse 14 projected rows
// instead of repeating each projection over the 168 spans. Preserve the
// exported indices, including its zero indices for invalid endpoints.
function endpoint(graph, side, constant, weights) {
  const indices = constant.attribute[0].t;
  requireLayout(indices.dataType === 7 && indices.dims.join() === '1,168,1');
  const index = side + '_indices';
  const matrix = side + '_projection';
  graph.initializer.push(
    { name: index, dataType: 7, dims: [168], rawData: indices.rawData },
    { name: matrix, dataType: 1, dims: [512, 2048], rawData: weights },
  );
  const prefix = span + 'project_' + side;
  const input = prefix + '/project_' + side + '.3/Add_output_0';
  requireLayout(graph.node.some((op) => op.output[0] === input));
  const relu = emit(graph, 'Relu', side + '_positive', [input]);
  const rows = emit(graph, 'MatMul', side + '_rows', [relu, matrix]);
  return emit(graph, 'Gather', side, [rows, index], [{ name: 'axis', type: 2, i: 1 }]);
}

function spans(graph, tail) {
  const weight = parameter(graph, 'onnx::MatMul_3046', [1024, 2048]);
  const bias = parameter(graph, projection + '0.bias', [2048]);
  graph.initializer = graph.initializer.filter((t) => t !== weight);
  const bytes = weight.rawData, half = bytes.length / 2;
  const left = endpoint(graph, 'start', tail[0], bytes.subarray(0, half));
  const right = endpoint(graph, 'end', tail[10], bytes.subarray(half));
  const sum = emit(graph, 'Add', 'endpoints', [left, right]);
  const shifted = emit(graph, 'Add', 'shifted', [sum, bias.name]);
  return emit(graph, 'Relu', 'spans', [shifted]);
}

// Only the pinned opset-17 scorer has this 36-node suffix. Keep the
// full encoder, recurrent layers and both data-dependent prompt paths.
export function rewriteHead(graph) {
  requireLayout(graph.node.length === 908);
  const tail = graph.node.splice(-36);
  requireLayout(tail[0].name === 'Constant_1174' && tail[10].name === 'Constant_1184');
  requireLayout(tail[20].opType === 'Concat' && tail[21].opType === 'Relu');
  const [gather, transpose, score, dims, output] = tail.slice(-5);
  requireLayout(gather.opType === 'Gather' && transpose.opType === 'Transpose');
  requireLayout(score.input[1] === transpose.output[0] && output.output[0] === 'y');
  const x = spans(graph, tail);
  graph.node.push(gather, transpose);
  // (X W + b) P = X (W P) + b P. P depends on this invocation's labels.
  const prompt = transpose.output[0];
  const weight = parameter(graph, 'onnx::MatMul_3047', [2048, 512]);
  const bias = parameter(graph, projection + '3.bias', [512]);
  bias.dims = [1, 512];
  const labels = emit(graph, 'MatMul', 'labels', [weight.name, prompt]);
  const offset = emit(graph, 'MatMul', 'offset', [bias.name, prompt]);
  const scores = emit(graph, 'MatMul', 'scores', [x, labels]);
  output.input[0] = emit(graph, 'Add', 'logits', [scores, offset]);
  graph.node.push(dims, output);
}

export const { compile, checkOutput, plan } = fixedGraph({
  model: 'GLiNER', shape, resultShape, rewrite: rewriteHead,
  accepts: (data) => data.every((v) => v >= -2 && v <= 2),
});
