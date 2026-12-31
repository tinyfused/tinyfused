// SPDX-License-Identifier: MIT
import { lower } from './vision.js';
import { graph } from './gpu_graph.js';
import { convolution, dense, pointwise } from './vision_shaders.js';

// OIHW -> [patch channel group, output channel, 4 adjacent patch values].
function pack(weights, src, dst) {
  const size = dst.kernel ** 2;
  const depth = src.channels * size;
  const packed = new Float32Array(Math.ceil(depth / 4) * 4 * dst.channels);
  for (let i = 0; i < weights.length; ++i) {
    const patch = (i % size) * src.channels + (Math.floor(i / size) % src.channels);
    const channel = Math.floor(i / depth);
    packed[(patch & ~3) * dst.channels + channel * 4 + (patch & 3)] = weights[i];
  }
  return packed;
}

export function convolutionPlan(src, dst, args) {
  args[0] = pack(args[0], src, dst);
  return [convolution(src, dst), Math.ceil(dst.channels / 32), Math.ceil(dst.side ** 2 / 32)];
}

function schedule(op, src, dst, args) {
  if (op === 'Conv') return convolutionPlan(src, dst, args);
  if (op === 'Gemm') return [dense(src.channels), dst.channels, 1];
  return [pointwise(op, src, dst), Math.ceil(dst.count / 128), 1];
}

export function compile(bytes, device) {
  return graph(device, ({ allocate, dispatch }) => {
    function record(op, src, dst, args) {
      const [code, x, y] = schedule(op, src, dst, args);
      dispatch(code, [src.handle, ...args, dst.handle], x, y);
    }
    return lower(bytes, { allocate, record });
  });
}
