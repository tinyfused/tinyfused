// SPDX-License-Identifier: MIT
import { floats } from './onnx.js';

function check(ok) {
  if (!ok) throw Error('Unsupported temporal upsampling layout');
}

function parameter(graph, name, dims) {
  const tensor = graph.initializer.find((t) => t.name === name);
  check(tensor?.dataType === 1 && tensor.dims.join() === dims.join());
  check(graph.node.filter((n) => n.input.includes(name)).length === 1);
  const values = floats(tensor);
  check(values.length === dims.reduce((a, b) => a * b));
  return values;
}

function checkLayer(op) {
  check(op?.opType === 'ConvTranspose');
  check(op.input.length === 3 && op.output.length === 1);
}

function upsampling(op, stride) {
  checkLayer(op);
  const attrs = new Map(op.attribute.map((a) => [a.name, a]));
  check(Number(attrs.get('group')?.i ?? 1) === 1);
  check(attrs.get('strides')?.ints.join() === String(stride));
  const fields = { kernel_shape: [2 * stride], pads: [0, 0], dilations: [1], output_padding: [0] };
  for (const [name, expected] of Object.entries(fields)) {
    if (attrs.has(name)) check(attrs.get(name).ints.join() === expected.join());
  }
  check(!attrs.has('output_shape') && !attrs.has('auto_pad'));
}

// A kernel of width 2s contributes two adjacent groups of s samples.
// For group t the second half sees frame t-1, the first half sees t.
// Pack columns in phase-major order so each MatMul row contains all phases.
function pack([ci, co, stride], w, b) {
  const width = co * stride;
  const matrix = new Float32Array(w.length),
    bias = new Float32Array(width);
  for (let phase = 0; phase < stride; phase++) {
    bias.set(b, phase * co);
    for (let d = 0; d < ci; d++) {
      for (let o = 0; o < co; o++) {
        const src = (d * co + o) * 2 * stride + phase;
        const dst = d * width + phase * co + o;
        matrix[dst] = w[src + stride];
        matrix[dst + ci * width] = w[src];
      }
    }
  }
  return { matrix, bias };
}

function replacement([ci, co, s], op, { matrix, bias }, scope) {
  const prefix = 'tinyfused/' + scope + '/' + op.name + '/';
  const initializer = [],
    nodes = [];
  function constant(name, dims, data) {
    name = prefix + name;
    if (data instanceof Float32Array)
      initializer.push({ name, dataType: 1, dims, rawData: new Uint8Array(data.buffer) });
    else initializer.push({ name, dataType: 7, dims, int64Data: data });
    return name;
  }
  function emit(opType, name, input, attribute = [], output = prefix + name) {
    nodes.push({ name: prefix + name, opType, input, output: [output], attribute });
    return output;
  }
  const perm = (ints) => [{ name: 'perm', type: 7, ints }];
  const axis = (i) => [{ name: 'axis', type: 2, i }];
  const zero = constant('zero', [1, 1, ci], new Float32Array(ci));
  const weights = constant('weights', [2 * ci, s * co], matrix);
  const offset = constant('bias', [s * co], bias);
  const rows = emit('Transpose', 'frames', [op.input[0]], perm([0, 2, 1]));
  const past = emit('Concat', 'past', [zero, rows], axis(1));
  const next = emit('Concat', 'next', [rows, zero], axis(1));
  const both = emit('Concat', 'pairs', [past, next], axis(2));
  const product = emit('MatMul', 'project', [both, weights]);
  const sum = emit('Add', 'sum', [product, offset]);
  const groups = emit('Reshape', 'groups', [sum, constant('shape', [3], [1, -1, co])]);
  emit('Transpose', 'channels', [groups], perm([0, 2, 1]), op.output[0]);
  return { initializer, nodes };
}

export function projectFrames(graph, op, dims, scope) {
  const [ci, co, s] = dims;
  upsampling(op, s);
  const w = parameter(graph, op.input[1], [ci, co, 2 * s]);
  const b = parameter(graph, op.input[2], [co]);
  const { initializer, nodes } = replacement(dims, op, pack(dims, w, b), scope);
  graph.node.splice(graph.node.indexOf(op), 1, ...nodes);
  graph.initializer = graph.initializer.filter((t) => !op.input.slice(1).includes(t.name));
  graph.initializer.push(...initializer);
}
