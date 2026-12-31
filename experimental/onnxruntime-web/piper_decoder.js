// SPDX-License-Identifier: MIT
import { multiply, panel } from './simd_linear.js';
import { cookToom } from './cook_toom.js';
import { floats } from './onnx.js';

// A 192-row tile holds 48 groups of four for every dilation (1, 2, 3,
// 6 or 12). Read the real halo on both sides, even across tile boundaries.
const rows = 192,
  groups = 48,
  maxChannels = 128,
  maxTerms = 10;
const points = [0, 1, -1, 0.5, -0.5, 2, -2, 1.5, -1.5];

function pack(weight, c, k, G) {
  const filter = new Float32Array(G.length * c * c);
  const flat = new Float32Array(c * c);
  for (const [t, row] of G.entries()) {
    for (let i = 0; i < c; i++)
      for (let j = 0; j < c; j++) {
        let sum = 0;
        for (let q = 0; q < k; q++) sum += weight[(j * c + i) * k + q] * row[q];
        flat[i * c + j] = sum;
      }
    filter.set(panel(flat, c, c), t * c * c);
  }
  return filter;
}

function buffers() {
  let end = 0;
  const weights = [];
  function alloc(n, data) {
    const start = end;
    end += n;
    if (data) weights.push([start, data]);
    return start;
  }
  const store = (data) => alloc(data.length, data);
  function load(memory) {
    memory.grow(Math.ceil(end / 16384) - 1);
    const m = new Float32Array(memory.buffer);
    for (const [start, data] of weights) m.set(data, start);
    return m;
  }
  return { alloc, store, load };
}

export function prepare(f, graph) {
  const { alloc, store, load } = buffers();
  const initializers = new Map(graph.initializer.map((x) => [x.name, x]));
  function layer(block, part) {
    const name = 'dec.resblocks.' + block + '.convs.' + part;
    const tensor = initializers.get(name + '.weight');
    const [c, , k] = tensor.dims.map(Number);
    const d = (part ? [2, 6, 12] : [1, 2, 3])[block % 3];
    const [B, G, A] = cookToom(k, 4, points.slice(0, k + 2));
    return {
      d,
      k,
      c,
      terms: G.length,
      kernel: store(pack(floats(tensor), c, k, G)),
      bias: store(floats(initializers.get(name + '.bias'))),
      input: store(B.flat()),
      output: store(A.flat()),
    };
  }
  const blocks = Array.from({ length: 9 }, (_, i) => [layer(i, 0), layer(i, 1)]);
  const scratch = {
    x: alloc((rows + 2 * 36) * maxChannels),
    res: alloc(rows * maxChannels),
    y: alloc(rows * maxChannels),
    a: alloc(groups * maxChannels * maxTerms),
    b: alloc(groups * maxChannels * maxTerms),
    zero: alloc(maxChannels),
  };
  return { f, blocks, scratch, m: load(f.memory) };
}

function convolve({ f, m, scratch }, layer, signal, out) {
  const { x, res, y, a, b, zero } = scratch;
  const { c, k, d, input, output, terms, kernel, bias } = layer;
  const halo = (k >> 1) * d * c,
    tile = rows * c,
    plane = groups * c;
  for (let start = 0; start < signal.length; start += tile) {
    const count = Math.min(tile, signal.length - start);
    const left = Math.max(0, start - halo),
      right = Math.min(signal.length, start + tile + halo);
    m.fill(0, x, x + tile + 2 * halo);
    for (let i = left; i < right; i++) {
      const v = signal[i];
      m[x + i - start + halo] = v < 0 ? 0.1 * v : v;
    }
    m.set(signal.subarray(start, start + count), res);
    f.piperInput(x * 4, a * 4, input * 4, c * 4, d, terms, 0, 0);
    for (let t = 0; t < terms; t++)
      multiply(f, a + t * plane, kernel + t * c * c, zero, b + t * plane, groups, c, c);
    f.piperOutput(b * 4, y * 4, output * 4, c * 4, d, terms, bias * 4, res * 4);
    out.set(m.subarray(y, y + count), start);
  }
}

// One frame is 256 samples, 11.6 ms. The last stage has 32 channels for each sample,
// and four arrays of that size hold 1 GiB at this duration, 95 seconds.
export const mostFrames = 8192;

// The arrays for all stages of one call, given the shape of the first upsample. A
// stage uses the front of each array.
export function reserve([, c, t]) {
  if (t / 8 > mostFrames) return;
  try {
    return Array.from({ length: 4 }, () => new Float32Array(c * t * 8));
  } catch (error) {
    if (error instanceof RangeError) return;
    throw error;
  }
}

// ORT keeps one channel after the other, the kernels one row of channels after the
// other. Going through one tile of rows at a time keeps long arrays in the cache.
function interleave(channels, out, c, t) {
  for (let start = 0; start < t; start += rows) {
    const end = Math.min(t, start + rows);
    for (let j = 0; j < c; j++)
      for (let i = start; i < end; i++) out[i * c + j] = channels[j * t + i];
  }
}

function addInterleaved(samples, sum, c, t) {
  for (let start = 0; start < t; start += rows) {
    const end = Math.min(t, start + rows);
    for (let j = 0; j < c; j++)
      for (let i = start; i < end; i++) sum[j * t + i] += samples[i * c + j];
  }
}

export function mix(plan, stage, tensor, work) {
  const [, c, t] = tensor.dims;
  if (tensor.dims.length !== 3 || tensor.dims[0] !== 1 || c !== 128 >> stage || !t)
    throw Error('Unexpected Piper upsample shape');
  const [input, tmp, result, sum] = work.map((x) => x.subarray(0, c * t));
  interleave(tensor.data, input, c, t);
  sum.fill(0);
  for (let branch = 0; branch < 3; branch++) {
    const [a, b] = plan.blocks[3 * stage + branch];
    convolve(plan, a, input, tmp);
    convolve(plan, b, tmp, result);
    addInterleaved(result, sum, c, t);
  }
  for (let i = 0; i < sum.length; i++) sum[i] /= 3;
  return sum;
}
