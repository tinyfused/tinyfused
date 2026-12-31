// SPDX-License-Identifier: MIT
// The Oobleck decoder turns 256 latent frames into 491,520 stereo samples.
import { snapshots } from './encoder_layout.js';
import { reader } from './onnx.js';

export const layout = { frames: 256, channels: [2048, 1024, 512, 256, 128, 128], strides: [10, 6, 4, 4, 2] };
export const latent = 64;
export const taps = 7;
export const dilations = [1, 3, 9];

// Frames before and after a song that the widest convolution can reach.
export const margin = (Math.max(...dilations) * (taps - 1)) / 2;

export const snapshot = (frames) => snapshots(frames * latent, 'ACE-Step decoder');

// x + sin(rate * x)^2 * gain. The checkpoint stores logarithms.
function snake(read, name, n) {
  const values = (part) => read(`${name}.${part}`, 1, n, 1);
  return {
    rate: values('alpha').map(Math.exp),
    gain: values('beta').map((v) => 1 / (Math.exp(v) + 1e-9)),
  };
}

// One matrix row per tap and input channel, one column per output channel. A
// window of consecutive frames is then one input row of a matrix product.
function windows(w, inputs, outputs, size) {
  const matrix = new Float32Array(w.length);
  for (let n = 0, from = 0; n < outputs; n++)
    for (let c = 0; c < inputs; c++)
      for (let tap = 0; tap < size; tap++) matrix[(tap * inputs + c) * outputs + n] = w[from++];
  return matrix;
}

function convolution(read, name, inputs, outputs, size = taps) {
  const w = read(name + '.weight', outputs, inputs, size);
  return [windows(w, inputs, outputs, size), read(name + '.bias', outputs)];
}

// A kernel of two strides joins two adjacent frames. The later half of the
// kernel meets the earlier frame. One row of output holds a whole stride.
function upsampling(read, name, inputs, outputs, stride) {
  const w = read(name + '.weight', inputs, outputs, 2 * stride), b = read(name + '.bias', outputs);
  const matrix = new Float32Array(w.length), columns = stride * outputs;
  for (let i = 0; i < w.length; i++) {
    const tap = i % (2 * stride), pair = Math.floor(i / (2 * stride));
    const half = tap < stride ? inputs : 0;
    matrix[(half + Math.floor(pair / outputs)) * columns + (tap % stride) * outputs + (pair % outputs)] = w[i];
  }
  return [matrix, Float32Array.from({ length: columns }, (_, i) => b[i % outputs])];
}

export function soundWeights(graph, { frames, channels, strides } = layout) {
  const get = reader(graph);
  const read = (name, ...dims) => get('decoder.' + name, ...dims);
  const last = channels.at(-1);
  const blocks = strides.map((stride, i) => {
    const key = `block.${i}.`, n = channels[i + 1];
    const units = dilations.map((dilation, j) => {
      const unit = `${key}res_unit${j + 1}.`;
      return {
        dilation,
        before: snake(read, unit + 'snake1', n), wide: convolution(read, unit + 'conv1', n, n),
        between: snake(read, unit + 'snake2', n), narrow: convolution(read, unit + 'conv2', n, n, 1),
      };
    });
    return { stride, before: snake(read, key + 'snake1', channels[i]), up: upsampling(read, key + 'conv_t1', channels[i], n, stride), units };
  });
  return {
    frames, first: convolution(read, 'conv1', latent, channels[0]), blocks,
    bend: snake(read, 'snake1', last), last: windows(read('conv2.weight', 2, last, taps), last, 2, taps),
  };
}
