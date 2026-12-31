// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';
import { transpose, reader } from './onnx.js';
import { bounded, read, tensor } from './tensor_data.js';
import { channels, maxFrames, minFrames, samples, strides, taps, widthOf } from './vx_layout.js';

const label = 'VoxCPM2 decoder';

function snakes(get) {
  return (name, width, gain, offset) => {
    const alpha = get(name + '.alpha', 1, width, 1);
    return {
      alpha,
      inverse: alpha.map((a) => 1 / Math.fround(a + 1e-9)),
      gain: gain ? get(gain, 1, width, 1) : new Float32Array(width).fill(1),
      offset: offset ? get(offset, 1, width, 1) : new Float32Array(width),
    };
  };
}

// ONNX keeps [channel, tap]. The kernels read all channels of one tap.
function depthwise(get, name, width) {
  const weight = transpose(get(name + '.weight', width, 1, taps), width, taps);
  return { weight, bias: get(name + '.bias', width) };
}

function mixing(get, name, input, output) {
  const weight = transpose(get(name + '.weight', output, input, 1), output, input);
  return { weight, bias: get(name + '.bias', output) };
}

// Kernel [input, output, 2s] as one matrix from [previous row, current row]
// to the s output rows between them. The previous row uses the later taps.
function transposed(get, name, width, stride) {
  const out = width / 2;
  const kernel = get(name + '.weight', width, out, 2 * stride), bias = get(name + '.bias', out);
  const weight = new Float32Array(kernel.length);
  for (const [half, shift] of [[0, stride], [1, 0]])
    for (let i = 0; i < width; i++)
      for (let p = 0; p < stride; p++)
        for (let o = 0; o < out; o++)
          weight[((half * width + i) * stride + p) * out + o] = kernel[(i * out + o) * 2 * stride + p + shift];
  return { weight, bias: Float32Array.from({ length: stride * out }, (_, i) => bias[i % out]) };
}

// The last convolution sums its channels, so one lane can hold the bias.
function waveform(get, name, width) {
  const weight = transpose(get(name + '.weight', 1, width, taps), width, taps);
  const bias = new Float32Array(width);
  bias.set(get(name + '.bias', 1));
  return { weight, bias };
}

export function decoderWeights(graph) {
  const get = reader(graph), snake = snakes(get);
  const unit = (name, width) => ({
    first: snake(name + '.block.0', width), conv: depthwise(get, name + '.block.1', width),
    second: snake(name + '.block.2', width), mix: mixing(get, name + '.block.3', width, width),
  });
  const stages = strides.map((stride, i) => {
    const name = `net.${i + 2}.block`, width = widthOf(i);
    return {
      snake: snake(name + '.0', width, 'gain' + (i + 2), 'offset' + (i + 2)),
      up: transposed(get, name + '.1', width, stride),
      units: [2, 3, 4].map((j) => unit(`${name}.${j}`, width / 2)),
    };
  });
  const width = widthOf(strides.length);
  return {
    first: depthwise(get, 'net.0', channels), expand: mixing(get, 'net.1', channels, widthOf(0)),
    stages, last: snake('net.8', width), wave: waveform(get, 'net.9', width),
  };
}

const supported = (frames) => Number.isInteger(frames) && frames >= minFrames && frames <= maxFrames;

// Frames of the feed without calling its accessors. `read` checks the rest.
const length = (feeds) => feeds && Object.getOwnPropertyDescriptor(feeds, 'x')?.value?.dims?.[2];

// Any whole latent within the supported length. ORT keeps all other calls.
export function plan(Tensor, backend, kernel) {
  return {
    backend,
    dispose: kernel.dispose,
    readInputs(feeds) {
      const frames = length(feeds);
      if (!supported(frames)) return;
      const copy = read(Tensor, feeds, { x: [1, channels, frames] });
      if (copy && bounded(copy.x, 32)) return copy.x;
    },
    async run(x) {
      const pcm = await kernel.predict(x);
      return { y: tensor(Tensor, label, pcm, [1, 1, x.length / channels * samples]) };
    },
  };
}

const kernels = {
  wasm: async () => (await import('./vx_simd.js')).decoder,
  webgpu: async () => (await import('./vx_gpu.js')).decoder,
};

export async function compile(name, bytes, backend, env, Tensor) {
  const device = backend === 'webgpu' ? await env.webgpu.device : undefined;
  const build = await kernels[backend]();
  const { graph } = proto.onnx.ModelProto.decode(bytes);
  return plan(Tensor, backend, await build(decoderWeights(graph), device));
}
