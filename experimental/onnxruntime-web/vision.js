// SPDX-License-Identifier: MIT
// Two pinned exports with square spatial layers, fused convolution biases
// and transposed dense weights. ORT retains the original graph.
import proto from 'onnx-proto';

import { floats } from './onnx.js';

function convolution(node, weights, shape) {
  const attr = (name) => Number(node.attribute.find((a) => a.name === name).ints[0]);
  const stride = attr('strides');
  const kernel = attr('kernel_shape');
  const channels = Number(weights.get(node.input[1]).dims[0]);
  return { kernel, stride, channels, side: shape.side / stride };
}

function outputShape(node, weights, shape) {
  if (node.opType === 'Conv') return convolution(node, weights, shape);
  if (node.opType === 'MaxPool') return { side: shape.side / 2, channels: shape.channels };
  if (node.opType === 'GlobalAveragePool') return { side: 1, channels: shape.channels };
  if (node.opType === 'Flatten') return { side: 1, channels: shape.channels * shape.side ** 2 };
  if (node.opType === 'Gemm')
    return { side: 1, channels: Number(weights.get(node.input[1]).dims[0]) };
  return { side: shape.side, channels: shape.channels };
}

function parameters(node, weights, tensors) {
  if (node.opType === 'Add') return [tensors.get(node.input[1]).handle];
  const values = node.input.slice(1).map((key) => floats(weights.get(key)));
  if (node.opType !== 'BatchNormalization') return values;
  const [scale, bias, mean, variance] = values;
  const eps = node.attribute.find((a) => a.name === 'epsilon').f;
  for (let i = 0; i < scale.length; i++) {
    scale[i] /= Math.sqrt(variance[i] + eps);
    bias[i] -= mean[i] * scale[i];
  }
  return [scale, bias];
}

// Handles are float offsets in WASM and GPUBuffer objects on WebGPU.
// Intermediate feature maps use NHWC, the SDK input and dense layer use NCHW.
export function lower(bytes, builder) {
  const { graph } = proto.onnx.ModelProto.decode(bytes);
  const weights = new Map(graph.initializer.map((t) => [t.name, t]));
  const side = Number(graph.input[0].type.tensorType.shape.dim[2].dimValue);
  const input = builder.allocate(3 * side * side);
  const tensors = new Map([[graph.input[0].name, { handle: input, side, channels: 3 }]]);
  for (const node of graph.node) {
    const source = tensors.get(node.input[0]);
    const shape = outputShape(node, weights, source);
    const count = shape.side ** 2 * shape.channels;
    const dest = { ...shape, count, handle: builder.allocate(count) };
    builder.record(node.opType, source, dest, parameters(node, weights, tensors));
    tensors.set(node.output[0], dest);
  }
  const result = tensors.get(graph.output[0].name);
  return { input, output: result.handle, count: result.count };
}
