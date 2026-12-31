// SPDX-License-Identifier: MIT
import { arena } from './arena.js';
import { recycled } from './recycled.js';
import { encoder } from './simd_encoder.js';
import { binary } from './vg_kernel.js';

const tokens = 96, width = 896, output = 1024;
const layout = { tokens, width, depth: 64, epsilon: 1e-5 };

// Only the small affine vectors remain outside WASM. Avoid retaining
// the original model bytes through subarray views.
function copyNorm(pair) {
  return pair.map(values => values.slice());
}

function block({ norm, linear, attention, add }, x, layer) {
  const z = norm(x, copyNorm(layer.first), tokens);
  const q = linear(z, layer.q, tokens);
  const k = linear(z, layer.k, tokens);
  const v = linear(z, layer.v, tokens);
  const residual = add(x, linear(attention(q, k, v), layer.out, tokens));
  const hidden = linear(norm(residual, copyNorm(layer.second), tokens), layer.expand, tokens, 'gelu');
  return add(residual, linear(hidden, layer.reduce, tokens));
}

function snapshot(input) {
  if (!(input instanceof Float32Array) || input.length !== tokens * width)
    throw Error('Qwen audio input shape');
  const copy = new Float32Array(input);
  if (copy.length !== tokens * width) throw Error('Qwen audio input storage');
  return copy;
}

export async function audio({ layers, final, proj1, proj2 }) {
  const { instance } = await WebAssembly.instantiate(binary);
  const f = instance.exports, steps = [];
  const reserve = arena(f.memory);
  const { allocate, repeat } = recycled(reserve);
  const ops = encoder(f, allocate, steps, layout);
  const input = reserve(tokens * width);
  const encoded = repeat(layers, input, (x, layer) => block(ops, x, layer));
  const projected = ops.linear(ops.norm(encoded, copyNorm(final), tokens), proj1, tokens, 'gelu');
  const y = ops.linear(projected, proj2, tokens);
  const memory = new Float32Array(f.memory.buffer);
  return {
    predict(data) {
      memory.set(snapshot(data), input);
      for (const step of steps) step(memory);
      return memory.slice(y, y + tokens * output);
    },
  };
}
