// SPDX-License-Identifier: MIT
// Replaces 1x1 convolutions with stride two by matrix products, in any graph.
// Such a convolution reads every second row and column and nothing else, so the
// result is the same function for every batch and every image size.
import { Unsupported, defaultOpset, sources, tensorBytes } from './structure.js';

const last = 2 ** 31 - 1;
const plain = { kernel_shape: '1,1', strides: '2,2', pads: '0,0,0,0', dilations: '1,1', group: '1', auto_pad: 'NOTSET' };
const text = ({ type, i, s, ints }) => (type === 2 ? String(i) : type === 3 ? new TextDecoder().decode(s) : ints.join());

// Says what keeps a convolution from being one of these.
function obstacle(op, sizes) {
  if (op.domain && op.domain !== 'ai.onnx') return 'is not an ONNX operator';
  const other = op.attribute.find((a) => a.refAttrName || plain[a.name] !== text(a));
  if (other) return `has another value for ${other.name}`;
  // Without strides the convolution reads every position.
  if (!op.attribute.some(({ name }) => name === 'strides')) return 'has no strides';
  if (sizes.length !== 4) return 'is not a 2D convolution';
}

function floats(source, dims) {
  const { tensor } = source ?? {};
  if (tensor?.dataType !== 1 || tensor.dims.join() !== dims.join()) return;
  return tensorBytes(tensor);
}

function replacement(op, weights, unique) {
  const [co, ci] = weights.dims, prefix = unique(op), nodes = [], initializer = [];
  function tensor(key, dataType, dims, fields) {
    initializer.push({ name: prefix + key, dataType, dims, ...fields });
    return prefix + key;
  }
  const integers = (key, values) => tensor(key, 7, [values.length], { int64Data: values });
  function emit(opType, input, attribute = []) {
    const name = prefix + nodes.length;
    nodes.push({ name, opType, input, output: [name], attribute });
    return name;
  }
  const even = emit('Slice', [op.input[0], integers('start', [0, 0]), integers('end', [last, last]),
    integers('axes', [2, 3]), integers('step', [2, 2])]);
  // Zero keeps the batch size of the input.
  const pixels = emit('Reshape', [even, integers('pixels', [0, ci, -1])]);
  let result = emit('MatMul', [tensor('weight', 1, [co, ci], { rawData: weights.weight }), pixels]);
  if (weights.bias) result = emit('Add', [result, tensor('bias', 1, [co, 1], { rawData: weights.bias })]);
  const size = emit('Gather', [emit('Shape', [even]), integers('image', [2, 3])],
    [{ name: 'axis', type: 2, i: 0 }]);
  const shape = emit('Concat', [integers('channels', [0, co]), size], [{ name: 'axis', type: 2, i: 0 }]);
  emit('Reshape', [result, shape]);
  nodes.at(-1).output = [op.output[0]];
  return { nodes, initializer };
}

function read(op, values, [co, ci]) {
  const label = op.name || op.output[0];
  const why = obstacle(op, [co, ci, 1, 1]);
  if (why) throw new Unsupported(`the shortcut ${label} ${why}`);
  const weight = floats(values.get(op.input[1]), [co, ci, 1, 1]);
  const bias = op.input[2] ? floats(values.get(op.input[2]), [co]) : undefined;
  if (!weight || (op.input[2] && !bias)) throw new Unsupported(`the shortcut ${label} has other weights`);
  return { dims: [co, ci], weight, bias };
}

// Changes the decoded model. `shapes` lists [output, input] channels, and every
// one must occur exactly once. The kernels were only measured for this case.
export function replaceShortcuts(model, shapes) {
  const { graph } = model;
  if (defaultOpset(model) < 11) throw new Unsupported('its opset is older than 11');
  const values = sources(graph);
  const unique = (op) => `tinyfused/${op.output[0]}/`;
  if ([...values.keys()].some((name) => name.startsWith('tinyfused/')))
    throw new Unsupported('TinyFused has already changed it');
  const found = shapes.map((shape) => {
    const wanted = [...shape, 1, 1].join();
    const ops = graph.node.filter(({ opType, input }) =>
      opType === 'Conv' && values.get(input[1])?.tensor?.dims.join() === wanted);
    if (ops.length !== 1) throw new Unsupported(`it has ${ops.length} shortcuts with ${shape[0]} channels`);
    return { op: ops[0], weights: read(ops[0], values, shape) };
  });
  // Nothing is changed before every shortcut has passed.
  for (const { op, weights } of found) {
    const { nodes, initializer } = replacement(op, weights, unique);
    graph.node.splice(graph.node.indexOf(op), 1, ...nodes);
    graph.initializer.push(...initializer);
  }
  const used = new Set(graph.node.flatMap(({ input }) => input));
  const replaced = new Set(found.flatMap(({ op }) => op.input.slice(1)));
  graph.initializer = graph.initializer.filter(({ name }) => used.has(name) || !replaced.has(name));
}
