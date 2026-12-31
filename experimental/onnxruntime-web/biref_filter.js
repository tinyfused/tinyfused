// SPDX-License-Identifier: MIT
import { floats } from './onnx.js';

function check(value) {
  if (!value) throw Error('Unexpected BiRefNet mask graph');
}

function values(graph, name, shape) {
  const weight = graph.initializer.find(t => t.name === name);
  check(weight?.dataType === 1 && weight.dims.join() === shape.join());
  return floats(weight);
}

function compose(weights, gains, width) {
  return Array.from({ length: width }, (_, i) => Math.fround(
    gains.reduce((sum, gain, channel) => sum + weights[channel * width + i] * gain, 0),
  ));
}

// The last 3x3 convolution feeds only a linear 192-to-1 projection.
// Contract that dimension at load time, including the 3x3 layer's bias.
export function rewriteMask(graph) {
  const [conv, project, resize] = graph.node.slice(-5);
  check(conv.opType === 'Conv' && project.opType === 'Conv' && resize.opType === 'Resize');
  check(project.input.length === 2 && project.input[0] === conv.output[0]);
  check(graph.node.filter(n => n.input.includes(conv.output[0])).length === 1);
  check(resize.input[0] === project.output[0]);
  const kernel = values(graph, conv.input[1], [192, 64, 3, 3]);
  const bias = values(graph, conv.input[2], [192]);
  const gains = values(graph, project.input[1], [1, 192, 1, 1]);
  conv.input = [conv.input[0], 'biref.mask.w', 'biref.mask.b'];
  conv.output = project.output;
  graph.node.splice(-4, 1);
  const used = new Set(graph.node.flatMap(n => n.input));
  graph.initializer = graph.initializer.filter(t => used.has(t.name));
  graph.initializer.push(
    { name: conv.input[1], dataType: 1, dims: [1, 64, 3, 3], floatData: compose(kernel, gains, 576) },
    { name: conv.input[2], dataType: 1, dims: [1], floatData: compose(bias, gains, 1) },
  );
}
