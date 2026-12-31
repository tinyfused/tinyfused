// SPDX-License-Identifier: MIT
import { arena } from './arena.js';
import { graph } from './gpu_graph.js';
import { managed } from './gpu_lifetime.js';
import { point } from './gpu_matrix.js';
import { multiply, panel } from './simd_linear.js';
import { dense } from './vg_gpu_shaders.js';
import { binary } from './vg_kernel.js';

const tokens = 128, width = 1024, depth = 128, projections = 16;
const size = tokens * width, columns = projections * width;

function snapshot(input) {
  const x = input instanceof Float32Array ? new Float32Array(input) : undefined;
  if (x?.length !== size) throw Error('Canary cross input shape');
  return x;
}

export async function simd(pairs) {
  const { instance } = await WebAssembly.instantiate(binary);
  const f = instance.exports, allocate = arena(f.memory);
  const x = allocate(size), y = allocate(tokens * columns);
  const packed = pairs.map(([w, b]) => [
    allocate(w.length, panel(w, width, width)), allocate(width, b),
  ]);
  const memory = new Float32Array(f.memory.buffer);
  return {
    predict(input) {
      memory.set(snapshot(input), x);
      // One head's 128 output columns form a contiguous [token, depth]
      // matrix. Write it in place, preserving the alternating K/V order.
      for (const [i, [w, b]] of packed.entries()) {
        for (let col = 0; col < width; col += depth) {
          const dst = y + i * size + col * tokens;
          multiply(f, x, w + col * width, b + col, dst, tokens, width, depth);
        }
      }
      return memory.slice(y, y + tokens * columns);
    },
  };
}

// Join the 16 matrices horizontally for a single tiled projection. Each
// group of eight adjacent heads belongs to one key or value projection.
function build({ allocate, dispatch }, pairs) {
  const matrix = new Float32Array(width * columns), bias = new Float32Array(columns);
  for (const [i, [w, b]] of pairs.entries()) {
    bias.set(b, i * width);
    for (let row = 0; row < width; row++)
      matrix.set(w.subarray(row * width, (row + 1) * width), row * columns + i * width);
  }
  const input = allocate(size), temp = allocate(tokens * columns), output = allocate(tokens * columns);
  dispatch(dense(width, columns, 0), [input, matrix, bias, temp], columns / 64, tokens / 64);
  const vectors = tokens * columns / 4;
  const transpose = point(['x'], vectors, `
    let token = i / ${columns / 4}u;
    let head = i / ${depth / 4}u % ${columns / depth}u;
    y[(head * ${tokens}u + token) * ${depth / 4}u + i % ${depth / 4}u] = x[i];`, true);
  dispatch(transpose, [temp, output], vectors / 64, 1);
  return { input, output };
}

export async function gpu(pairs, device) {
  return managed(device, async () => {
    const plan = await graph(device, ctx => build(ctx, pairs));
    pairs = undefined;
    return {
      predict: input => plan.predict(snapshot(input)),
      dispose: plan.dispose,
    };
  });
}
