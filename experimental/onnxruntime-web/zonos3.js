// SPDX-License-Identifier: MIT
import { matrixFamily } from './matrix_plan.js';
import { reader } from './onnx.js';
import { layouts, shapes } from './z3_layout.js';

const codebooks = 10, vocab = 4098, width = 1024;
const logits = codebooks * vocab, shard = Math.ceil(logits / 32) * 16;

// Copy a [rows, columns] matrix whose column j is `source(j)` of the original,
// optionally scaled. The kernels have no bias-free product, hence the zeros.
function select(w, columns, count, source, gain) {
  const rows = w.length / columns, out = new Float32Array(rows * count);
  const from = Array.from({ length: count }, (_, j) => source(j));
  for (let i = 0; i < rows; i++)
    for (let j = 0; j < count; j++) out[i * count + j] = w[i * columns + from[j]] * (gain ? gain[from[j]] : 1);
  return [out, new Float32Array(count)];
}

const same = (j) => j;
// Adjacent channels rotate together in the checkpoint. The kernels pair
// channel j of a head with j + 32.
const rotated = (j) => (j & ~63) + (j % 32) * 2 + (j >> 5 & 1);

function codecLayer(param, key, n) {
  const norm = (name) => [param(key + name + '.weight', n), param(key + name + '.bias', n)];
  const qkv = param(key + 'qkv', n, 3 * n);
  const part = (i, order) => select(qkv, 3 * n, n, (j) => i * n + order(j));
  const scaled = (name, rows, gain) => select(param(key + name, rows, n), n, n, same, param(key + gain, n));
  return {
    first: norm('norm1'), second: norm('norm2'),
    q: part(0, rotated), k: part(1, rotated), v: part(2, same),
    out: scaled('out', n, 'attention_scale'),
    expand: select(param(key + 'expand', n, 4 * n), 4 * n, 4 * n, same),
    reduce: scaled('reduce', 4 * n, 'ffn_scale'),
  };
}

// One angle per channel pair becomes one per channel of the head.
function table(values) {
  return Float32Array.from({ length: 2 * values.length }, (_, i) => values[(i >> 6) * 32 + i % 32]);
}

export function codecWeights(graph, depth = 2) {
  const param = reader(graph);
  let input = shapes.x[1];
  return layouts.map(({ tokens, width: n }, i) => {
    const key = `stages.${i}.`, last = i === layouts.length - 1;
    const enter = select(param(key + 'enter', input, n), n, n, same);
    // Even channels become the first new row, odd channels the second.
    const leave = last ? undefined
      : select(param(key + 'leave', n, n), n, n, (j) => j * 2 % n + Math.floor(j * 2 / n));
    input = n / 2;
    return {
      enter, leave, cos: table(param(key + 'cos', tokens, 32)), sin: table(param(key + 'sin', tokens, 32)),
      layers: Array.from({ length: depth }, (_, j) => codecLayer(param, `${key}layers.${j}.`, n)),
    };
  });
}

// The shared vocabulary kernel takes two shards of whole 16-column groups.
export function headShards(graph) {
  const w = reader(graph)('w', width, logits);
  return [0, 1].map((part) => {
    const out = new Float32Array(width * shard), start = part * shard;
    for (let i = 0; i < width; i++)
      out.set(w.subarray(i * logits + start, i * logits + Math.min(start + shard, logits)), i * shard);
    return out;
  });
}

// Drop the padding columns and apply the model's soft limit of 15.
export function capped(build) {
  return async (shards, device) => {
    const kernel = await build(shards, device);
    return {
      dispose: kernel.dispose,
      async predict(x) {
        const y = await kernel.predict(x);
        return y.slice(0, logits).map((v) => 15 * Math.tanh(v / 15));
      },
    };
  };
}

const vocabulary = async () => (await import('./qa_head.js')).vocabulary(shard, 2);

export const stages = {
  codec: {
    input: shapes.x, output: shapes.y, limit: 1024, weights: codecWeights,
    wasm: async () => (await import('./z3_simd.js')).codec,
    webgpu: async () => (await import('./z3_gpu.js')).codec,
  },
  head: {
    input: [1, width], output: [1, logits], limit: 1024, weights: headShards,
    wasm: async () => capped((await vocabulary()).simd),
    webgpu: async () => capped((await vocabulary()).gpu),
  },
};

export const { plan, compile } = matrixFamily('ZONOS3', stages);
