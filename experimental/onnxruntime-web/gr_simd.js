// SPDX-License-Identifier: MIT
import { arena } from './arena.js';
import { heads, normalization } from './simd_encoder.js';
import { multiply, panel, smoothGelu } from './simd_linear.js';
import { binary } from './vg_kernel.js';

const tokens = 1024, width = 768, size = tokens * width;
const normalize = normalization((_, run) => run, 1e-6);

// Affine parameters may be views into the original ONNX byte buffer.
function norm(x, [scale, bias]) {
  return normalize(x, [scale.slice(), bias.slice()], tokens);
}

function linear(f, alloc, [weight, bias]) {
  const n = bias.length, k = weight.length / n;
  const w = alloc(weight.length, panel(weight, k, n)), b = alloc(n, bias);
  // Keep one group of 16-column panels hot across all 1024 patches.
  // Both 768 x 384 and 3072 x 96 occupy 1152 KiB.
  const columns = k === width ? 384 : 96;
  return (input, output) => {
    for (let j = 0; j < n; j += columns)
      multiply(f, input, w + j * k, b + j, output + j, tokens, k, columns, k, n);
  };
}

function patches(m, dst, input) {
  if (!(input instanceof Float32Array) || input.length !== size) throw Error('Granite input shape');
  const pixels = new Float32Array(input);
  if (pixels.length !== size) throw Error('Granite input storage');
  // [C,512,512] to row-major 16x16 patches with C,Y,X inside each patch.
  for (let i = 0; i < tokens; i++) {
    const origin = (i >> 5) * 16 * 512 + (i & 31) * 16;
    for (let c = 0; c < 3; c++) {
      const start = c * 512 * 512 + origin;
      for (let y = start; y < start + 16 * 512; y += 512) {
        m.set(pixels.subarray(y, y + 16), dst);
        dst += 16;
      }
    }
  }
}

function add(m, dst, src) {
  for (let j = 0; j < size; j++) m[dst + j] += m[src + j];
}

function activate(m, hidden) {
  for (let i = hidden; i < hidden + 4 * size; i++) m[i] = smoothGelu(m[i]);
}

function block({ project, attend, x, tmp, hidden }, layer) {
  const first = norm(x, layer.first), second = norm(x, layer.second);
  const query = project(layer.q), key = project(layer.k), value = project(layer.v);
  const output = project(layer.out), expand = project(layer.expand), reduce = project(layer.reduce);
  // After attention, the MLP reuses the space for Q, K and V.
  const q = hidden, k = q + size, v = k + size;
  return m => {
    first(m, tmp);
    query(tmp, q);
    key(tmp, k);
    value(tmp, v);
    attend(m, q, k, v, tmp);
    output(tmp, q);
    add(m, x, q);
    second(m, tmp);
    expand(tmp, hidden);
    activate(m, hidden);
    reduce(hidden, tmp);
    add(m, x, tmp);
  };
}

export async function vision({ patch, pos, layers, final }) {
  const { instance } = await WebAssembly.instantiate(binary);
  const f = instance.exports, alloc = arena(f.memory);
  const x = alloc(size), tmp = alloc(size), hidden = alloc(4 * size);
  const project = pair => linear(f, alloc, pair);
  const embed = project(patch), position = alloc(size, pos);
  const attend = heads(f, alloc, { tokens, depth: 64, width });
  const steps = layers.map(layer => block({ project, attend, x, tmp, hidden }, layer));
  const finish = norm(x, final);
  const m = new Float32Array(f.memory.buffer);
  return {
    predict(input) {
      patches(m, tmp, input);
      embed(tmp, x);
      add(m, x, position);
      for (const step of steps) step(m);
      finish(m, tmp);
      return m.slice(tmp, tmp + size);
    },
  };
}
