// SPDX-License-Identifier: MIT
import { partition } from './rf_partition.js';
import { heads, geluInPlace } from './rf_attention.js';
import { normalize } from './rf_norm.js';
import { binary } from './rf_kernel.js';
import { multiply, panel } from './simd_linear.js';

const width = 384, rows = 580, size = rows * width;

// Relaxed SIMD permits either rounding. Probe both tile shapes before
// loading weights. (1+e)(1-e)-1 is zero if the multiply rounds first.
export function fusedProducts(f) {
  const data = new Float32Array(f.memory.buffer);
  data[0] = 1 + 2 ** -23;
  data.fill(1 - 2 ** -23, 16, 32);
  data.fill(-1, 32, 48);
  for (const kernel of [f.one, f.gemm]) {
    data[64] = 0;
    kernel(0, 64, 128, 256, 1, 1, 0, 64);
    if (data[64] !== -(2 ** -46)) return false;
  }
  return true;
}

function projection(f, alloc, get, name) {
  const weight = get(name + '.weight'), bias = get(name + '.bias');
  const n = bias.length, k = weight.length / n;
  const w = alloc(weight.length, panel(weight, k, n)), b = alloc(n, bias);
  return (input, count = rows) => {
    const output = alloc(count * n);
    multiply(f, input, w, b, output, count, k, n);
    return output;
  };
}

function patchify(data, offset, image) {
  for (let r = 0; r < 576; r++) {
    for (let j = 0; j < 768; j++) {
      const channel = j >> 8;
      const row = Math.floor(r / 24) * 16 + ((j >> 4) & 15);
      const column = (r % 24) * 16 + (j & 15);
      data[offset++] = image[(channel * width + row) * width + column];
    }
  }
}

function embedding({ data, alloc, linear, get }) {
  const project = linear('embeddings.patch_embeddings.projection');
  const cls = get('embeddings.cls_token'), position = get('embeddings.position_embeddings');
  return image => {
    const patches = alloc(576 * 768);
    patchify(data, patches, image);
    const z = project(patches, 576), out = alloc(size);
    for (let window = 0; window < 4; window++) {
      let dest = out + window * 145 * width;
      for (let j = 0; j < width; j++) data[dest++] = cls[j] + position[j];
      for (let r = 0; r < 144; r++) {
        const tile = (window >> 1) * 288 + (window & 1) * 12 + Math.floor(r / 12) * 24 + r % 12;
        const source = tile * width;
        for (let j = 0; j < width; j++)
          data[dest++] = data[z + source + j] + position[source + width + j];
      }
    }
    return out;
  };
}

function block({ data, alloc, linear, get, global, local }, index) {
  const prefix = 'encoder.layer.' + index + '.';
  const [q, k, v, out] = ['q', 'k', 'v', 'o'].map(key => linear(prefix + 'attention.' + key + '_proj'));
  const expand = linear(prefix + 'mlp.fc1'), contract = linear(prefix + 'mlp.fc2');
  const scales = [1, 2].map(n => get(prefix + 'layer_scale' + n + '.lambda1'));
  const norms = [1, 2].map(n => ['weight', 'bias'].map(key => get(prefix + 'norm' + n + '.' + key)));
  const attend = [3, 6, 9].includes(index) ? global : local;
  function add(x, delta, gain) {
    for (let j = 0; j < size; j++) data[x + j] += Math.fround(data[delta + j] * gain[j % width]);
  }
  return x => {
    const u = alloc(size), y = alloc(size);
    normalize(data, x, u, ...norms[0]);
    attend(data, q(u), k(u), v(u), y);
    add(x, out(y), scales[0]);
    normalize(data, x, u, ...norms[1]);
    const hidden = expand(u);
    geluInPlace(data, hidden, size * 4);
    add(x, contract(hidden), scales[1]);
  };
}

function windows(f, alloc) {
  const attend = heads(f, alloc, { tokens: 145 });
  return (data, q, k, v, y) => {
    for (let i = 0; i < size; i += 145 * width) attend(data, q + i, k + i, v + i, y + i);
  };
}

export async function encoder(graph) {
  const { instance } = await WebAssembly.instantiate(binary);
  const f = instance.exports;
  if (!fusedProducts(f)) throw Error('RF-DETR requires fused SIMD products');
  f.memory.grow(1663); // Start with just the probe page until SIMD is verified.
  const get = partition(graph);
  const data = new Float32Array(f.memory.buffer);
  let cursor = 0;
  function alloc(count, values) {
    const start = cursor;
    cursor += count;
    if (cursor > data.length) throw RangeError('RF-DETR workspace exhausted');
    if (values) data.set(values, start);
    return start;
  }
  const ops = {
    alloc, data, get, linear: name => projection(f, alloc, get, name),
    local: windows(f, alloc), global: heads(f, alloc, { tokens: rows }),
  };
  const embed = embedding(ops);
  const layers = Array.from({ length: 12 }, (_, i) => block(ops, i));
  const workspace = cursor;
  return pixels => {
    cursor = workspace;
    const x = embed(pixels), scratch = cursor;
    const features = {};
    for (const [i, layer] of layers.entries()) {
      cursor = scratch;
      layer(x);
      if (i % 3 === 2) features['L' + i] = data.slice(x, x + size);
    }
    return features;
  };
}
