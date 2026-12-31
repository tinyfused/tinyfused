// SPDX-License-Identifier: MIT
import { fixedGraph } from './fixed_graph.js';
import { floats } from './onnx.js';

// The caller pins the complete graph digest. Locate projections by geometry
// instead of depending on the exporter's names for folded BatchNorm weights.
function projection(graph, dims, stride) {
  const weight = graph.initializer.find(t => t.dims.join() === dims.join());
  const op = graph.node.find(n => n.opType === 'Conv' && n.input[1] === weight?.name);
  if (op?.attribute.find(a => a.name === 'strides')?.ints.join() !== stride)
    throw Error('Missing pyannote projection');
  return { op, weight };
}

function substitute(graph, op, build) {
  const prefix = 'tinyfused/' + op.name + '/';
  const nodes = [];
  function sizes(key, values) {
    const name = prefix + key;
    graph.initializer.push({ name, dataType: 7, dims: [values.length], int64Data: values });
    return name;
  }
  function emit(opType, input, attribute) {
    const name = prefix + nodes.length;
    nodes.push({ name, opType, input, output: [name], attribute });
    return name;
  }
  build(emit, sizes);
  nodes.at(-1).output = op.output;
  graph.node.splice(graph.node.indexOf(op), 1, ...nodes);
}

// Each row holds one stride. Window t reads rows t..t+25. The final
// row contributes one sample, so the other nine coefficients are zero.
export function rewriteSinc(graph) {
  const { op, weight } = projection(graph, [80, 1, 251], '10');
  const taps = floats(weight);
  const padded = new Float32Array(80 * 260);
  for (let i = 80; i--; )
    padded.set(taps.subarray(i * 251, (i + 1) * 251), i * 260);
  weight.dims = [80, 1, 26, 10];
  weight.rawData = new Uint8Array(padded.buffer);
  weight.floatData = [];
  substitute(graph, op, (emit, sizes) => {
    const rows = emit('Reshape', [op.input[0], sizes('rows', [1, 1, 16000, 10])]);
    const result = emit('Conv', [rows, weight.name], [{ name: 'kernel_shape', type: 7, ints: [26, 10] }]);
    emit('Reshape', [result, sizes('wave', [1, 80, 15975])]);
  });
}

// A stride-two 1x1 shortcut only uses the even rows and columns. Keep NCHW
// order so one weight matrix serves every spatial position and every window.
function shortcut(graph, ci, height, width) {
  const co = 2 * ci;
  const { op, weight } = projection(graph, [co, ci, 1, 1], '2,2');
  const bias = graph.initializer.find(t => t.name === op.input[2]);
  weight.dims = [co, ci];
  bias.dims = [co, 1];
  substitute(graph, op, (emit, sizes) => {
    const even = emit('Slice', [op.input[0], sizes('start', [0, 0]), sizes('end', [height, width]),
      sizes('axes', [2, 3]), sizes('step', [2, 2])]);
    const pixels = emit('Reshape', [even, sizes('pixels', [3, ci, -1])]);
    const dot = emit('MatMul', [weight.name, pixels]);
    const sum = emit('Add', [dot, bias.name]);
    emit('Reshape', [sum, sizes('map', [3, co, height / 2, width / 2])]);
  });
}

export function rewriteShortcuts(graph) {
  shortcut(graph, 32, 80, 320);
  shortcut(graph, 64, 40, 160);
  shortcut(graph, 128, 20, 80);
}

export const waveform = x => x.every(v => Math.abs(v) <= 1);
export const filterbank = x => x.every(v => Math.abs(v) <= 64);

export const segmenter = fixedGraph({
  model: 'PyanNet', input: 'wav', output: 'logprobs',
  shape: [1, 1, 160000], resultShape: [1, 589, 7],
  accepts: waveform, rewrite: rewriteSinc,
});

export const embedder = fixedGraph({
  model: 'WeSpeaker', input: 'fbank', output: 'emb',
  shape: [3, 1, 80, 320], resultShape: [3, 256],
  accepts: filterbank, rewrite: rewriteShortcuts,
});
